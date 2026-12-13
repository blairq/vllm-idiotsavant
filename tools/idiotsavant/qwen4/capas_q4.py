"""Divergencia capa por capa del Qwen4: base BF16, W4 en torch y W4 servido por vLLM.

Las mismas ventanas pasan por cuatro versiones del modelo y se guarda, por capa, el
residuo de 4 streams que deja la capa y lo que escriben su atencion y su MoE:

    base32  base editada en BF16, cuentas en fp32           (la verdad de la base)
    w4_32   pesos W4 de datos/q4-w4 decuantizados, fp32     (la verdad del W4)
    w4_16   los mismos pesos W4, cuentas en bf16 de torch   (el piso del bf16)
    vllm    el W4 servido: Marlin, Triton del fork, TP=2    (lo que medimos)

Comparaciones: cuantizacion = w4_32 contra base32; piso = w4_16 contra w4_32;
kernels = vllm contra w4_32. Si los kernels quedan cerca del piso, la cuenta servida
es tan precisa como torch en bf16; si quedan muy arriba, algo pierde precision.

    python capas_q4.py todo       # los pasos que falten, con el panel de avance
    python capas_q4.py todo --fondo   # lo mismo, desprendido: se sigue con /testspane
    python capas_q4.py limpiar    # borra los estados (~30 GB)

``todo`` corre cada paso (captura en vLLM, las tres referencias, comparar) con el panel
comun (``panel_q4.py``) y un tope por paso; lo ya hecho se saltea. Cada paso deja su
registro en datos/t/capas/<paso>.log. Los pasos sueltos (``ref NOMBRE``, ``vllm``,
``comparar``) quedan para depurar.
"""

import argparse
import gc
import json
import os
import pathlib
import sys
import time

import numpy as np

AQUI = pathlib.Path(__file__).resolve().parent
# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import candado_gpu  # noqa: E402
DATOS = candado_gpu.datos()
TRABAJO = DATOS / "t" / "capas"
VENTANAS = DATOS / "calib.eval.npy"
N_VENTANAS, LARGO = 2, 2048
SUBS = ("attn", "mlp")

REFS = {
    "base32": ("bf16", "fp32"),
    "w4_32": ("w4", "fp32"),
    "w4_16": ("w4", "bf16"),
}


def ids_de_prueba() -> np.ndarray:
    return np.load(VENTANAS)[:N_VENTANAS, :LARGO].astype(np.int64)


# ------------------------------------------------------------------- referencia


def correr_ref(nombre: str) -> None:
    import torch
    from safetensors import safe_open

    sys.path.insert(0, str(AQUI))
    import referencia as ref
    import simular_w4a8 as sim

    variante, dtype = REFS[nombre]
    modelo = ref.Modelo(
        DATOS / "q4-bf16",
        DATOS / "q4-fp8",
        "cuda",
        dtype,
        DATOS / "q4-ediciones" / "yanauto" / "edit_basis.safetensors",
    )
    ckpt = DATOS / "q4-w4"
    mapa = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]

    class Capturar(ref.Observador):
        """Guarda la salida de la atencion y del MoE; con w4 pone los pesos W4."""

        def __init__(self, dir_: pathlib.Path, N: int, L: int, H: int):
            self.dir, self.N, self.L, self.H = dir_, N, L, H
            self.s0 = 0
            self.sub: dict[str, np.ndarray] = {}
            self.asas: list = []

        def al_cargar(self, paso, modulo) -> None:
            if paso.tipo != "capa":
                return
            i = paso.capa
            tipo = modulo.layer_type
            if variante == "w4":
                pref = f"{sim.PREF}layers.{i}."
                tens = {}
                por_archivo: dict[str, list[str]] = {}
                for k, f in mapa.items():
                    if k.startswith(pref) and ".weight_" in k:
                        por_archivo.setdefault(f, []).append(k)
                for f, ks in por_archivo.items():
                    with safe_open(str(ckpt / f), "pt") as sf:
                        for k in ks:
                            tens[k] = sf.get_tensor(k)
                nombres = sim.LINEALES[tipo] + sim.COMPARTIDO + sim.EXPERTOS
                for n, W in sim.pesos_efectivos(tens, i, nombres).items():
                    p = sim._peso(modulo, n)
                    if p.shape != W.shape:
                        raise ValueError(f"capa {i} {n}: {tuple(W.shape)} != {p.shape}")
                    p.data = W.to(p.device, p.dtype)
            self.sub = {s: np.zeros((self.N, self.L, self.H), np.float32) for s in SUBS}
            att = modulo.linear_attn if tipo == "linear_attention" else modulo.self_attn
            for s, m in (("attn", att), ("mlp", modulo.mlp)):
                self.asas.append(m.register_forward_hook(self._gancho(s)))

        def _gancho(self, s: str):
            def f(_m, _a, sal):
                y = sal[0] if isinstance(sal, tuple) else sal
                y = y.float().reshape(-1, self.L, self.H).cpu().numpy()
                self.sub[s][self.s0 : self.s0 + y.shape[0]] = y

            return f

        def lote(self, paso, s0, s1) -> None:
            self.s0 = s0

        def fin_paso(self, paso) -> None:
            if paso.tipo == "capa":
                np.savez(self.dir / f"sub_c{paso.capa:02d}.npz", **self.sub)
            for a in self.asas:
                a.remove()
            self.asas = []
            gc.collect()
            torch.cuda.empty_cache()
            gib = torch.cuda.memory_allocated() / 2**30
            print(f"   memoria en la placa {gib:.1f} GiB")

    ids = ids_de_prueba()
    dir_ = TRABAJO / nombre
    dir_.mkdir(parents=True, exist_ok=True)
    pasos = ref.plan_base(modelo.cfg.num_hidden_layers)
    obs = Capturar(dir_, *ids.shape, modelo.cfg.hidden_size)
    t0 = time.time()
    print(f"{nombre}: {variante} con cuentas en {dtype}, {ids.shape[0]}x{ids.shape[1]}")
    with torch.no_grad():
        ref.Corrida(
            modelo,
            ids,
            dir_,
            pasos,
            observadores=[obs],
            conservar=[p.nombre for p in pasos],
            etiqueta=f"capas_{nombre}",
        ).correr()
    print(f"{nombre} listo en {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------- vLLM


def correr_vllm() -> None:
    os.environ["PYTHONPATH"] = f"{AQUI}:{os.environ.get('PYTHONPATH', '')}"
    # q4-w4 sin VLLM_Q4_ROUTER_SK: el MoE va por el de vLLM (orden por atomicAdd, no
    # determinista), pedido a sabiendas (DECISIONES fila 41, COMO_PROBAR).
    os.environ["VLLM_Q4_MOE_GENERICO"] = "1"
    import torch

    from vllm import LLM, SamplingParams

    ids = ids_de_prueba()
    dir_ = TRABAJO / "vllm"
    dir_.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=str(DATOS / "q4-w4"),
        tokenizer=str(DATOS / "q4-tok-oficial"),
        trust_remote_code=True,
        tensor_parallel_size=2,
        max_model_len=8192,
        max_num_batched_tokens=4096,
        max_num_seqs=1,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        enforce_eager=True,
        compilation_config={"mode": 0},
        hf_overrides={"text_config": {"ple_en_ram": True}},
        worker_extension_cls="capas_q4_ext.Capas",
    )
    print("ganchos en los ranks", llm.collective_rpc("capas_enganchar"), flush=True)
    sp = SamplingParams(max_tokens=1, temperature=0)
    for s in range(ids.shape[0]):
        llm.generate([{"prompt_token_ids": ids[s].tolist()}], sp, use_tqdm=False)
        llm.collective_rpc("capas_volcar", args=(str(dir_ / f"crudo_{s}.pt"),))
        print(f"ventana {s} capturada", flush=True)
    L, H = ids.shape[1], 2048
    for i in range(40):
        res = np.zeros((ids.shape[0], L, 4 * H), np.float32)
        sub = {k: np.zeros((ids.shape[0], L, H), np.float32) for k in SUBS}
        for s in range(ids.shape[0]):
            crudo = torch.load(dir_ / f"crudo_{s}.pt")
            if len(crudo[("res", i)]) != 1:
                raise RuntimeError(f"capa {i}: {len(crudo[('res', i)])} pasadas")
            res[s] = crudo[("res", i)][0][:L].numpy()
            for k in SUBS:
                sub[k][s] = crudo[(k, i)][0][:L].numpy()
        np.save(dir_ / f"c{i:02d}p0.npy", res)
        np.savez(dir_ / f"sub_c{i:02d}.npz", **sub)
    for s in range(ids.shape[0]):
        (dir_ / f"crudo_{s}.pt").unlink()
    print("vllm listo")


# --------------------------------------------------------------------- comparar


def _leer_res(nombre: str, i: int) -> np.ndarray:
    x = np.load(TRABAJO / nombre / f"c{i:02d}p0.npy", mmap_mode="r")
    if x.dtype == np.int16:  # bf16 guardado como int16
        x = (x.astype(np.int32) << 16).view(np.float32)
    return np.asarray(x, np.float32)


def _metricas(a: np.ndarray, b: np.ndarray) -> dict:
    """Error de a contra la verdad b: relativo L2, coseno, maximo y por posicion."""
    d = (a - b).astype(np.float64)
    b64 = b.astype(np.float64)
    nb = np.sqrt((b64**2).sum(-1)) + 1e-12
    rel_tok = np.sqrt((d**2).sum(-1)) / nb
    cos = (a.astype(np.float64) * b64).sum(-1) / (
        np.sqrt((a.astype(np.float64) ** 2).sum(-1)) * nb + 1e-12
    )
    return {
        "rel": float(np.sqrt((d**2).sum()) / np.sqrt((b64**2).sum())),
        "rel_p50": float(np.median(rel_tok)),
        "rel_p99": float(np.quantile(rel_tok, 0.99)),
        "cos_min": float(cos.min()),
        "max_abs": float(np.abs(d).max()),
        "norma": float(np.sqrt((b64**2).sum(-1)).mean()),
        "_rel_tok": rel_tok,
    }


def comparar() -> None:
    import torch

    sys.path.insert(0, str(AQUI))
    import referencia as ref

    pares = {
        "cuantizacion": ("w4_32", "base32"),
        "piso_bf16": ("w4_16", "w4_32"),
        "kernels": ("vllm", "w4_32"),
        "total": ("vllm", "base32"),
    }
    hay = {n for n in ("base32", "w4_32", "w4_16", "vllm") if (TRABAJO / n).exists()}
    pares = {k: v for k, v in pares.items() if set(v) <= hay}
    modelo = ref.Modelo(
        DATOS / "q4-bf16",
        DATOS / "q4-fp8",
        "cuda",
        "fp32",
        DATOS / "q4-ediciones" / "yanauto" / "edit_basis.safetensors",
    )
    cfg = modelo.cfg
    H = cfg.hidden_size
    salida: dict = {
        "ventanas": [N_VENTANAS, LARGO],
        "capas": cfg.num_hidden_layers,
        "hc": cfg.hc_count,
        "tipos": list(cfg.layer_types),
        "ple": list(cfg.ple_layer_ids),
        "pares": {k: list(v) for k, v in pares.items()},
        "capa": [],
        "posicion": {},
        "final": {},
    }
    ultimo_tok = {}
    for i in range(cfg.num_hidden_layers):
        fila: dict = {"capa": i, "tipo": cfg.layer_types[i]}
        res = {n: _leer_res(n, i) for n in hay}
        sub = {n: dict(np.load(TRABAJO / n / f"sub_c{i:02d}.npz")) for n in hay}
        for par, (a, b) in pares.items():
            m = _metricas(res[a], res[b])
            rt = m.pop("_rel_tok")
            m["streams"] = [
                _metricas(
                    res[a][..., k * H : (k + 1) * H], res[b][..., k * H : (k + 1) * H]
                )["rel"]
                for k in range(cfg.hc_count)
            ]
            for s in SUBS:
                ms = _metricas(sub[a][s], sub[b][s])
                ms.pop("_rel_tok")
                m[s] = ms
            fila[par] = m
            if i == cfg.num_hidden_layers - 1:
                ultimo_tok[par] = rt
        salida["capa"].append(fila)
        print(f"capa {i:2d} " + "  ".join(
            f"{p} {fila[p]['rel']:.4f}" for p in pares), flush=True)

    trozos = 16
    for par, rt in ultimo_tok.items():
        cortes = np.array_split(rt.mean(0), trozos)
        salida["posicion"][par] = [float(c.mean()) for c in cortes]

    fin = modelo.final()
    ultimos = {n: _leer_res(n, cfg.num_hidden_layers - 1) for n in hay}
    kls: dict = {p: [] for p in pares}
    top1: dict = {p: [] for p in pares}
    with torch.no_grad():
        for s in range(N_VENTANAS):
            for p0 in range(0, LARGO, 256):
                lp = {
                    n: fin(torch.from_numpy(h[s, p0 : p0 + 256]).cuda())
                    .float()
                    .log_softmax(-1)
                    for n, h in ultimos.items()
                }
                for par, (a, b) in pares.items():
                    la, lb = lp[a], lp[b]
                    kls[par].append((lb.exp() * (lb - la)).sum(-1).cpu())
                    top1[par].append((la.argmax(-1) == lb.argmax(-1)).float().cpu())
    for par in pares:
        kl, t1 = torch.cat(kls[par]), torch.cat(top1[par])
        salida["final"][par] = {
            "kl": float(kl.mean()),
            "kl_p99": float(kl.quantile(0.99)),
            "top1": float(t1.mean()),
        }
        print(f"final {par}: KL {kl.mean():.5f}  top1 {t1.mean():.4f}", flush=True)
    (TRABAJO / "capas.json").write_text(json.dumps(salida, indent=1))
    print(f"escrito {TRABAJO / 'capas.json'}")


def hecho(paso: str) -> bool:
    if paso == "vllm":
        return (TRABAJO / "vllm" / "sub_c39.npz").exists()
    if paso == "comparar":
        return False
    estado = TRABAJO / paso / "estado.json"
    return estado.exists() and "c39p0" in json.loads(estado.read_text())["hechos"]


def todo() -> None:
    """Todos los pasos que falten, con el panel comun y un tope por paso."""
    from panel_q4 import Panel, correr_paso

    capa = r"^c\d\dp0 "
    pasos = [
        ("vllm", "captura en vLLM", 8 * 60, r"ganchos|ventana \d|listo"),
        ("w4_32", "referencia W4 fp32", 10 * 60, capa),
        ("base32", "referencia base fp32", 10 * 60, capa),
        ("w4_16", "referencia W4 bf16", 10 * 60, capa),
        ("comparar", "comparar", 5 * 60, r"^(capa|final) "),
    ]
    TRABAJO.mkdir(parents=True, exist_ok=True)
    panel = Panel("capas", TRABAJO / "avance.log")
    import candado_gpu

    espera = candado_gpu.espera_de_cola()
    candado_gpu.tomar_en_panel(panel, "capas_q4 todo", espera)
    candado_gpu.revisar_placas(panel, espera=min(espera, 120))
    import llaves_q4

    llaves_q4.revisar_vllm(panel)
    env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PATH": f"{AQUI.parents[2] / '.venv' / 'bin'}:/usr/local/cuda-12.8/bin:"
        + os.environ.get("PATH", ""),
    }
    try:
        for k, (paso, fase, tope, filas) in enumerate(pasos, 1):
            panel.prueba = f"paso {k}/{len(pasos)}: {fase}"
            if hecho(paso):
                panel.anotar(f"{fase}: ya estaba hecho")
                continue
            cmd = [sys.executable, __file__]
            cmd += ["ref", paso] if paso in REFS else [paso]
            log = TRABAJO / f"{paso}.log"
            correr_paso(panel, fase, cmd, log, tope, env, filas)
        panel.prueba = f"terminado: {TRABAJO / 'capas.json'}"
    finally:
        panel.cerrar()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("que", choices=["todo", "ref", "vllm", "comparar", "limpiar"])
    ap.add_argument("nombre", nargs="?", choices=list(REFS))
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    a = ap.parse_args()
    if a.que == "todo":
        import candado_gpu
        from panel_q4 import al_fondo

        if a.fondo:
            candado_gpu.antes_del_fondo(cola=True)
        al_fondo(TRABAJO / "avance.log")
        todo()
    elif a.que == "ref":
        if not a.nombre:
            ap.error("ref necesita base32, w4_32 o w4_16")
        correr_ref(a.nombre)
    elif a.que == "vllm":
        correr_vllm()
    elif a.que == "comparar":
        comparar()
    else:
        import shutil

        for n in list(REFS) + ["vllm"]:
            shutil.rmtree(TRABAJO / n, ignore_errors=True)


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
