"""Estudio A8 de Qwen4: int8 de activaciones y de la KV, con y sin Hadamard (offline).

Pregunta del dueño: para las activaciones int8 y la KV int8 de este modelo, ¿sirve
rotar con Hadamard e int8 por token (y por token-cabeza en la KV)? ¿Hay algo mejor que
entre en los kernels enteros de sm86?

Datos: los residuos de 4 streams que dejo la referencia base en fp32
(`datos/t/capas/base32/cXXp0.npy`, 2 ventanas x 2048 tokens de `calib.eval.npy`). Para
pocas capas se recalcula en CPU, en fp32 y con los pesos BF16 editados (los mismos de
base32), la capa i desde el residuo que dejo la i-1, colgando observadores
(`referencia.enganchar`) en la entrada de cada lineal y en la atencion (q, k, v despues
de norma y RoPE). La salida recalculada se compara con la guardada (`cXXp0`): sobre
TOPE_VALIDACION la fila dice MAL y sobre TOPE_CORTE el script corta. No carga el modelo
entero ni usa vLLM; cuda:1, si esta, solo para las multiplicaciones del error.

Ventana 0 calibra lo que necesita calibrar (escala estatica, recorte, SmoothQuant,
equalizacion de K); todo se mide en la ventana 1.

Por familia (las de `referencia.FAMILIAS`) y esquema: SQNR de la activacion (dB) y
error relativo de la salida de la lineal ||(x' - x) W^T|| / ||x W^T|| con los pesos W4
servidos (`datos/q4-w4`, decuantizados; la HC y el lm_head en BF16, como hoy). Por
capa QSA: error de los logits q.k, KL de la atencion, error de P.V y de la salida de la
subcapa (compuerta y o_proj) para K y V por separado y juntas, y la emulacion entera de
sk44 (`sk44_emu`) sobre un subconjunto de consultas.

    .venv/bin/python tools/idiotsavant/qwen4_looped/estudio_a8.py todo
    .venv/bin/python tools/idiotsavant/qwen4_looped/estudio_a8.py todo --fondo

Salida en datos/t/estudio_a8/: cap_cXX.pt (capturas, cache), lineales.tsv, kv.tsv,
validacion.tsv y avance.log.
"""

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

AQUI = pathlib.Path(__file__).resolve().parent
import candado_gpu  # noqa: E402
DATOS = candado_gpu.datos()
BASE32 = DATOS / "t" / "capas" / "base32"
SALIDA = DATOS / "t" / "estudio_a8"
EDICION = DATOS / "q4-ediciones" / "yanauto" / "edit_basis.safetensors"
CKPT_W4 = DATOS / "q4-w4"
CAPAS = (3, 4, 19, 20, 37, 39)  # QSA 3, 19, 39; GDN 4, 20, 37 (37: |x| de 13 mil)
CAL, EVAL = 0, 1
# Error relativo de la salida recalculada (CPU) contra base32 (placa, fp32): sobre
# TOPE_VALIDACION la fila dice MAL; sobre TOPE_CORTE la captura no vale y se corta.
TOPE_VALIDACION, TOPE_CORTE = 1e-4, 5e-2
FILAS_LM = 256  # filas de la ventana 1 para el lm_head (248 mil salidas por fila)
CONSULTAS_SK44 = 64  # consultas por capa en la emulacion entera (0,17 s cada una)

sys.path.insert(0, str(AQUI))


def dispositivo() -> torch.device:
    """La placa 1 (main deja visible solo esa) para las multiplicaciones del error."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


# ------------------------------------------------------------------- captura


def _ids() -> np.ndarray:
    import capas_q4

    return capas_q4.ids_de_prueba()


def _comprobar_base32(ids: np.ndarray) -> None:
    firma = json.loads((BASE32 / "estado.json").read_text())["firma"]
    sha = hashlib.sha256(np.ascontiguousarray(ids, np.int64).tobytes()).hexdigest()
    if firma["ventanas"][2] != sha or firma["dtype"] != "fp32":
        raise SystemExit("base32 no es de estas ventanas o no esta en fp32")


def capturar(i: int, panel=None) -> dict:
    """Entradas de cada familia de la capa i, recalculada en CPU desde base32."""
    ruta = SALIDA / f"cap_c{i:02d}.pt"
    if ruta.exists():
        return torch.load(ruta, weights_only=False)
    import medir_cresta
    import referencia as ref
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    ids = _ids()
    _comprobar_base32(ids)
    for p in (BASE32 / f"c{i - 1:02d}p0.npy", BASE32 / f"c{i:02d}p0.npy"):
        if not p.exists():
            raise SystemExit(f"falta {p}")
    entrada = np.load(BASE32 / f"c{i - 1:02d}p0.npy", mmap_mode="r")
    guardada = np.load(BASE32 / f"c{i:02d}p0.npy", mmap_mode="r")
    if entrada.dtype != np.float32:
        raise SystemExit(f"base32 en {entrada.dtype}, se esperaba float32")

    modelo = ref.Modelo(
        DATOS / "q4-bf16", DATOS / "q4-fp8", "cpu", "fp32", EDICION
    )
    rep = {v: k for k, v in medir_cresta.REPRESENTANTE.items()}
    cap: dict = {"fam": {}, "exp": [], "ruteo": [], "att": [], "puerta": []}

    class Mirar(ref.Observador):
        w = 0

        def entrada(self, paso, nombre, x, experto=None):
            if experto is not None:
                if nombre == "mlp.experts.down_proj":
                    cap["exp"].append((self.w, experto, x.detach().clone()))
                return None
            fam = rep.get(nombre)
            if fam is not None:
                x2 = x.detach().reshape(-1, x.shape[-1]).clone()
                cap["fam"].setdefault(fam, {})[self.w] = x2
            return None

        def ruteo(self, paso, indices, pesos):
            cap["ruteo"].append((self.w, indices.detach().clone()))

    mira = Mirar()

    def atencion(module, q, k, v, mascara, **kw):
        vis = None
        if mascara is not None:
            m = mascara[0, 0]
            vis = (m == 0) if m.dtype != torch.bool else m
        cap["att"].append((mira.w, q.detach().clone(), k.detach().clone(),
                           v.detach().clone(), vis))
        return sdpa_attention_forward(module, q, k, v, mascara, **kw)

    AttentionInterface.register("estudio_a8", atencion)
    modelo.cfg._attn_implementation = "estudio_a8"
    t0 = time.time()
    capa = modelo.capa(i)
    paso = ref.Paso(f"c{i:02d}p0", "capa", i, 0, ())
    asas = ref.enganchar(capa, paso, [mira])
    if capa.layer_type != "linear_attention":
        asas.append(capa.self_attn.q_proj.register_forward_hook(
            lambda _m, _a, s: cap["puerta"].append(s.detach().clone())))
    errores = []
    with torch.no_grad():
        for w in range(entrada.shape[0]):
            mira.w = w
            x = torch.from_numpy(np.array(entrada[w : w + 1]))
            y = capa(x, **modelo.contexto(ids[w : w + 1]))
            g = torch.from_numpy(np.array(guardada[w : w + 1]))
            errores.append(float((y - g).norm() / g.norm()))
    for a in asas:
        a.remove()
    cap["validacion"] = errores
    cap["tipo"] = capa.layer_type
    # Pesos BF16 (en fp32) de lo que no esta cuantizado: HC, router, o_proj de control.
    sueltos = ("mlp.gate.weight", "self_attn.o_proj.weight")
    sd = {k: v.detach().clone() for k, v in capa.state_dict().items()
          if "hyper_connection" in k or k in sueltos}
    cap["pesos_bf16"] = sd
    cap["segundos"] = time.time() - t0
    if panel is not None:
        malo = max(errores) > TOPE_VALIDACION
        panel.anotar(
            f"{'MAL' if malo else 'ok'} capa {i} ({capa.layer_type}) recalculada: "
            f"error contra base32 v0 {errores[0]:.2e} v1 {errores[-1]:.2e} "
            f"(tope {TOPE_VALIDACION:g}), "
            f"{cap['segundos']:.0f} s"
        )
    if max(errores) > TOPE_CORTE:
        raise SystemExit(f"capa {i}: la salida recalculada no coincide ({errores})")
    SALIDA.mkdir(parents=True, exist_ok=True)
    torch.save(cap, ruta)
    return cap


# ------------------------------------------------------------------- pesos W4


def pesos_w4(i: int, tipo: str) -> dict:
    """Pesos W4 servidos de la capa i, decuantizados (fp32, sin rotar)."""
    from safetensors import safe_open

    import simular_w4a8 as sim

    mapa = json.loads((CKPT_W4 / "model.safetensors.index.json").read_text())
    mapa = mapa["weight_map"]
    pref = f"{sim.PREF}layers.{i}."
    tens, por_archivo = {}, {}
    for k, f in mapa.items():
        if k.startswith(pref) and ".weight_" in k:
            por_archivo.setdefault(f, []).append(k)
    for f, ks in por_archivo.items():
        with safe_open(str(CKPT_W4 / f), "pt") as sf:
            for k in ks:
                tens[k] = sf.get_tensor(k)
    nombres = sim.LINEALES[tipo] + sim.COMPARTIDO + sim.EXPERTOS
    return {n: W.float() for n, W in sim.pesos_efectivos(tens, i, nombres).items()}


def pesos_finales() -> dict:
    import referencia as ref

    modelo = ref.Modelo(DATOS / "q4-bf16", DATOS / "q4-fp8", "cpu", "fp32", EDICION)
    fin = modelo.final()
    return {k: v.detach() for k, v in fin.state_dict().items()}


# ------------------------------------------------------------------- esquemas


def _f(x):
    return x.float()


def q_token(x, r=1.0, bits=8, partes=1):
    """int simetrico por fila (en `partes` trozos), escala r * max / qmax."""
    qmax = 2 ** (bits - 1) - 1
    xs = x.reshape(*x.shape[:-1], partes, -1)
    e = (r * xs.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    return ((xs / e).round().clamp(-qmax, qmax) * e).reshape(x.shape)


def q_estatica(x, amax):
    e = max(float(amax), 1e-12) / 127
    return (x / e).round().clamp(-127, 127) * e


def q_mulaw(x, mu=255.0):
    """Compansion mu-law por fila con 8 bits (informativo: no entra en mma s8)."""
    m = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    c = torch.sign(x) * torch.log1p(mu * x.abs() / m) / math.log1p(mu)
    c = (c * 127).round() / 127
    return torch.sign(c) * torch.expm1(c.abs() * math.log1p(mu)) / mu * m


def rotado(fn, x, b, sg):
    """fn en la base rotada (signos y Hadamard por bloques de b) y vuelta."""
    import cuant

    return cuant.desrotar(fn(cuant.rotar(x, b, sg)), b, sg)


def _mejor_recorte(fn_r, x):
    """Razon de recorte r que minimiza el error cuadratico de la activacion."""
    mejor = (float("inf"), 1.0)
    for r in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
        mejor = min(mejor, (float((fn_r(x, r) - x).square().sum()), r))
    return mejor[1]


def esquemas(fam: str, xc: torch.Tensor, n: int, W: torch.Tensor | None, plan):
    """[(nombre, funcion x -> x', nota)]. xc es la ventana de calibracion."""
    import cuant

    sg = cuant.signos(n)
    out = [
        ("bf16 (hoy)", lambda x: x.bfloat16().float(), "referencia actual"),
        ("tensor estatica", lambda x, a=float(xc.abs().max()): q_estatica(x, a),
         "escala fija calibrada en v0"),
        ("token", q_token, ""),
        ("token 2 partes", lambda x: q_token(x, partes=2), "2 escalas por fila"),
    ]
    for b in sorted({b for b in (128, 256, 512, n) if b <= n and n % b == 0}):
        nombre = f"token+H{b}" + (" (completa)" if b == n else "")
        out.append((nombre, lambda x, b=b: rotado(q_token, x, b, sg), "signos"))
    if plan is not None:
        bp, sgp = plan
        out.append((f"token+plan H{bp}{'' if sgp is None else ' s'}",
                    lambda x: rotado(q_token, x, bp, sgp), "rotacion de cuant.py"))
    r0 = _mejor_recorte(lambda x, r: q_token(x, r), xc)
    out.append((f"token recorte r={r0}", lambda x: q_token(x, r0), "r de v0"))
    r1 = _mejor_recorte(lambda x, r: rotado(lambda y: q_token(y, r), x, n, sg), xc)
    out.append((f"token+H{n} recorte r={r1}",
                lambda x: rotado(lambda y: q_token(y, r1), x, n, sg), "r de v0"))
    if n >= 4:
        out.append((f"token+H{n} 2 partes",
                    lambda x: rotado(lambda y: q_token(y, partes=2), x, n, sg), ""))
    if W is not None:
        ax = xc.abs().amax(0).clamp_min(1e-6)
        aw = W.abs().amax(0).cpu().clamp_min(1e-6)
        s = (ax.sqrt() / aw.sqrt()).clamp_min(1e-4)
        out.append(("SmoothQuant a=0,5 + token", lambda x: q_token(x / s) * s,
                    "s de v0; W*s sin recuantizar"))
    out.append(("mu-law 8 bits por token", q_mulaw, "no entra en mma s8"))
    out.append(("int16 por token", lambda x: q_token(x, bits=16), ""))
    return out


def sqnr(x, xq) -> float:
    num, den = float(x.square().sum()), float((xq - x).square().sum())
    return 10 * math.log10(num / den) if den > 0 else float("inf")


def err_salida(dev, x, xq, Ws) -> float:
    """||(x' - x) W^T|| / ||x W^T|| sumado sobre la lista de (filas, W)."""
    num = den = 0.0
    for filas, W in Ws:
        Wd = W.to(dev)
        xa = x[filas].to(dev)
        d = (xq[filas].to(dev) - xa) @ Wd.T
        y = xa @ Wd.T
        num += float(d.square().sum())
        den += float(y.square().sum())
    return math.sqrt(num / den) if den > 0 else float("nan")


# ------------------------------------------------------------------- lineales


def _cat(*Ws):
    return torch.cat([W for W in Ws], 0)


def familias_de_capa(i: int, cap: dict, w4: dict):
    """[(familia, x cal, x eval, [(filas, W)], plan, n_filas_eval)]."""
    import cuant

    pb = cap["pesos_bf16"]
    fam = cap["fam"]
    res = []

    def todas(n):
        return [(slice(None), n)]

    for lado in ("attn", "mlp"):
        h = f"{lado}_hyper_connection."
        xn = fam.get(f"xn_{lado}")
        if xn is not None:
            W = _cat(pb[h + "input_mix_weight_down.weight"],
                     pb[h + "block_inject_weight.weight"])
            res.append((f"xn_{lado}", xn[CAL], xn[EVAL], todas(W), None))
        up = fam.get(f"up_{lado}")
        if up is not None:
            W = pb[h + "input_mix_weight_up.weight"]
            res.append((f"up_{lado}", up[CAL], up[EVAL], todas(W), None))
    if cap["tipo"] == "linear_attention":
        W = _cat(*(w4[f"linear_attn.in_proj_{s}"] for s in ("qkv", "z", "a", "b")))
        x = fam["in_proj_qkvz"]
        res.append(("in_proj_qkvz", x[CAL], x[EVAL], todas(W),
                    cuant.rotacion_de("linear_attn.in_proj_qkv")))
        x = fam["out_proj"]
        res.append(("out_proj", x[CAL], x[EVAL], todas(w4["linear_attn.out_proj"]),
                    cuant.rotacion_de("linear_attn.out_proj")))
    else:
        W = _cat(*(w4[f"self_attn.{s}_proj"] for s in ("q", "k", "v")))
        x = fam["qkv_proj"]
        res.append(("qkv_proj", x[CAL], x[EVAL], todas(W),
                    cuant.rotacion_de("self_attn.q_proj")))
        x = fam["indexer"]
        res.append(("indexer", x[CAL], x[EVAL],
                    todas(w4["self_attn.indexer.index_qk_proj"]),
                    cuant.rotacion_de("self_attn.indexer.index_qk_proj")))
        x = fam["o_proj"]
        res.append(("o_proj", x[CAL], x[EVAL], todas(w4["self_attn.o_proj"]),
                    cuant.rotacion_de("self_attn.o_proj")))
    # MoE: gate_up de cada experto sobre sus filas, mas el compartido.
    x = fam["moe"]
    ruteo = [r for w, r in cap["ruteo"] if w == EVAL][0]
    gu = w4["mlp.experts.gate_up_proj"]
    Ws = [(slice(None), _cat(w4["mlp.shared_expert.gate_proj"],
                             w4["mlp.shared_expert.up_proj"]))]
    for e in torch.unique(ruteo).tolist():
        filas = torch.where((ruteo == e).any(-1))[0]
        Ws.append((filas, gu[e]))
    res.append(("moe", x[CAL], x[EVAL], Ws, cuant.rotacion_de("mlp.gate")))
    # down_proj de los expertos: filas de cada experto en la ventana de evaluacion.
    dn = w4["mlp.experts.down_proj"]
    xc = torch.cat([x for w, e, x in cap["exp"] if w == CAL])
    ev = [(e, x) for w, e, x in cap["exp"] if w == EVAL]
    xe = torch.cat([x for _, x in ev])
    Ws, o = [], 0
    for e, x in ev:
        Ws.append((slice(o, o + x.shape[0]), dn[e]))
        o += x.shape[0]
    res.append(("down_proj", xc, xe, Ws, cuant.rotacion_de("mlp.experts.down_proj")))
    x = fam["down_proj_comp"]
    res.append(("down_proj_comp", x[CAL], x[EVAL],
                todas(w4["mlp.shared_expert.down_proj"]),
                cuant.rotacion_de("mlp.shared_expert.down_proj")))
    return res


def medir_lineales(i, cap, w4, dev, filas_tsv, panel=None):
    for fam, xc, xe, Ws, plan in familias_de_capa(i, cap, w4):
        n = xe.shape[-1]
        Wcat = torch.cat([W for _, W in Ws], 0) if len(Ws) < 300 else None
        for nombre, fn, nota in esquemas(fam, xc, n, Wcat, plan):
            xq = fn(xe)
            filas_tsv.append({
                "capa": i, "familia": fam, "dim": n, "filas": xe.shape[0],
                "esquema": nombre, "sqnr_db": round(sqnr(xe, xq), 2),
                "err_salida": f"{err_salida(dev, xe, xq, Ws):.3e}", "nota": nota,
            })
        if panel is not None:
            fila = {f["esquema"]: f for f in filas_tsv if f["capa"] == i
                    and f["familia"] == fam}
            plan_f = [f for k, f in fila.items() if k.startswith("token+plan")]
            pl = plan_f[0]["err_salida"] if plan_f else "-"
            ok = xe.shape[0] > 0 and math.isfinite(fila["token"]["sqnr_db"])
            panel.anotar(
                f"{'ok' if ok else 'MAL'} c{i} {fam} ({xe.shape[0]} filas x {n}): "
                f"err salida bf16 {fila['bf16 (hoy)']['err_salida']}, token "
                f"{fila['token']['err_salida']}, plan {pl}"
            )


def medir_final(dev, filas_tsv, panel=None):
    """xn_final y lm_head desde el residuo final de base32 (c39p0)."""
    import referencia as ref

    ruta = SALIDA / "cap_final.pt"
    if ruta.exists():
        cap = torch.load(ruta, weights_only=False)
    else:
        modelo = ref.Modelo(DATOS / "q4-bf16", DATOS / "q4-fp8", "cpu", "fp32",
                            EDICION)
        fin = modelo.final()
        h = np.load(BASE32 / "c39p0.npy", mmap_mode="r")
        cap = {"fam": {}}

        class Mirar(ref.Observador):
            w = 0

            def entrada(self, paso, nombre, x, experto=None):
                if nombre in ("lm_head",
                              "hyper_connection_mixer.input_mix_weight_down"):
                    k = "lm_head" if nombre == "lm_head" else "xn_final"
                    x2 = x.detach().reshape(-1, x.shape[-1])[:FILAS_LM].clone()
                    cap["fam"].setdefault(k, {})[self.w] = x2

        mira = Mirar()
        ref.enganchar(fin, ref.Paso("final", "final", 40), [mira])
        with torch.no_grad():
            for w in range(2):
                mira.w = w
                fin(torch.from_numpy(np.array(h[w : w + 1])))
        mezcla = fin.hyper_connection_mixer
        cap["W"] = {
            "xn_final": mezcla.input_mix_weight_down.weight.detach(),
            "lm_head": fin.lm_head.weight.detach(),
        }
        torch.save(cap, ruta)
    for fam in ("xn_final", "lm_head"):
        xc, xe = cap["fam"][fam][CAL], cap["fam"][fam][EVAL]
        W = cap["W"][fam]
        n = xe.shape[-1]
        for nombre, fn, nota in esquemas(fam, xc, n, W, None):
            xq = fn(xe)
            filas_tsv.append({
                "capa": 40, "familia": fam, "dim": n, "filas": xe.shape[0],
                "esquema": nombre, "sqnr_db": round(sqnr(xe, xq), 2),
                "err_salida": f"{err_salida(dev, xe, xq, [(slice(None), W)]):.3e}",
                "nota": nota,
            })
        if panel is not None:
            panel.anotar(f"ok final {fam} ({xe.shape[0]} filas x {n})")


# ------------------------------------------------------------------- KV


def q_kv(x, modo, sg=None, s=None):
    """x [B, H, L, D] (K o V) despues del esquema; s: escala por canal (eq)."""
    import cuant

    if modo == "fp32":
        return x
    if modo == "bf16":
        return x.bfloat16().float()
    y = x if s is None else x / s
    if modo == "token":  # una escala para las 2 cabezas del token
        B, H, L, D = y.shape
        t = y.transpose(1, 2).reshape(B, L, H * D)
        y = q_token(t).reshape(B, L, H, D).transpose(1, 2)
    elif modo == "th":
        y = q_token(y)
    elif modo == "thH":
        y = cuant.desrotar(q_token(cuant.rotar(y, 256, sg)), 256, sg)
    else:
        raise ValueError(modo)
    return y if s is None else y * s


def eq_k(qc, kc):
    """Escala por canal de K (SmoothAttention, a=0,5) con los pares de RoPE atados.

    k' = k / s y q' = q * s dejan q.k igual; con s igual en (i, i+32), i < 32, conmuta
    con RoPE y se pliega en k_norm y q_norm. qc [1, 16, L, 256], kc [1, 2, L, 256].
    """
    G = qc.shape[1] // kc.shape[1]
    aq = qc.abs().amax(2).reshape(kc.shape[1], G, -1).amax(1)  # [2, 256]
    ak = kc.abs().amax(2)[0]  # [2, 256]
    s = (ak.clamp_min(1e-6) / aq.clamp_min(1e-6)).sqrt()
    par = torch.maximum(s[:, :32], s[:, 32:64])
    s[:, :32], s[:, 32:64] = par, par
    return s[None, :, None, :]


def _atencion(q, k, v, vis):
    G = q.shape[1] // k.shape[1]
    kk, vv = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
    s = (q @ kk.mT) / 16.0
    s = s.masked_fill(~vis, float("-inf"))
    p = s.softmax(-1)
    return s, p, p @ vv


def medir_kv(i, cap, filas_kv, panel=None):
    att = {w: (q, k, v, vis) for w, q, k, v, vis in cap["att"]}
    qc, kc, _, _ = att[CAL]
    q, k, v, vis = att[EVAL]
    return comparar_kv(i, q, k, v, vis, qc, kc, cap["puerta"][EVAL],
                       cap["pesos_bf16"]["self_attn.o_proj.weight"], filas_kv, panel)


def comparar_kv(i, q, k, v, vis, qc, kc, salida_qproj, Wo, filas_kv, panel=None):
    """Esquemas de KV sobre q [1, 16, L, 256], k/v [1, 2, L, 256] (tras norma y RoPE).

    qc/kc: ventana de calibracion (equalizacion de K). salida_qproj: la salida de
    q_proj, de donde sale la compuerta. Wo: o_proj [2048, 4096].
    """
    import sk44_emu as E

    L = q.shape[2]
    causal = torch.ones(L, L, dtype=torch.bool).tril()
    if vis is None:
        vis = causal
    dif = int((vis != causal).sum())
    sg = torch.from_numpy(E.signos_defecto()).to(torch.int8)
    s_eq = eq_k(qc, kc)
    puerta = salida_qproj.reshape(1, L, 16, 512)[..., 256:]
    puerta = torch.sigmoid(puerta.reshape(1, L, -1))

    s0, p0, o0 = _atencion(q, k, v, vis)
    m = vis.expand_as(s0)
    sv = s0[m]
    y0 = (o0.transpose(1, 2).reshape(1, L, -1) * puerta) @ Wo.T

    def medir(nombre, kq, vq, qq=None):
        qx = q if qq is None else qq
        s1, p1, o1 = _atencion(qx, kq, vq, vis)
        d = s1[m] - sv
        lp0 = torch.log(p0.clamp_min(1e-30))
        lp1 = torch.log(p1.clamp_min(1e-30))
        kl = float(((p0 * (lp0 - lp1)).masked_fill(~vis, 0).sum(-1)).mean())
        y1 = (o1.transpose(1, 2).reshape(1, L, -1) * puerta) @ Wo.T
        fila = {
            "capa": i, "esquema": nombre,
            "err_logits": f"{float(d.norm() / sv.norm()):.3e}",
            "dlogit_medio": f"{float(d.abs().mean()):.3e}",
            "dlogit_max": f"{float(d.abs().max()):.3e}",
            "kl_atencion": f"{kl:.3e}",
            "err_pv": f"{float((o1 - o0).norm() / o0.norm()):.3e}",
            "err_subcapa": f"{float((y1 - y0).norm() / y0.norm()):.3e}",
        }
        filas_kv.append(fila)
        return fila

    K = {
        "bf16": q_kv(k, "bf16"), "token": q_kv(k, "token"), "th": q_kv(k, "th"),
        "thH": q_kv(k, "thH", sg), "th+eq": q_kv(k, "th", s=s_eq),
        "thH+eq": q_kv(k, "thH", sg, s_eq),
    }
    V = {"bf16": q_kv(v, "bf16"), "token": q_kv(v, "token"), "th": q_kv(v, "th"),
         "thH": q_kv(v, "thH", sg)}
    for nk, kq in K.items():
        medir(f"K {nk} | V fp32", kq, v)
    for nv, vq in V.items():
        medir(f"K fp32 | V {nv}", k, vq)
    for nk, nv in (("bf16", "bf16"), ("token", "token"), ("th", "th"),
                   ("thH", "th"), ("thH", "thH"), ("thH+eq", "th")):
        medir(f"K {nk} | V {nv}", K[nk], V[nv])
    # q tambien int8 por fila en la base rotada, como sk18h_prep2 / sk44.
    q8 = q_kv(q, "thH", sg)
    f = medir("K thH | V th | q int8 rotada", K["thH"], V["th"], q8)
    # La escala de V de sk44 (svf, 11 bits relativos a 2^ev de la capa): misma V int8
    # con la escala redondeada a esa grilla, para aislar su efecto.
    sv_ = (v.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    ev = math.ceil(math.log2(float(v.abs().max()) / 127 * E.MARGEN))
    svf = (sv_ * 32767 / 2.0**ev).round().clamp(0, 2**E.VSH)
    v_svf = (v / sv_).round().clamp(-127, 127) * svf * 2.0**ev / 32767
    medir("K thH | V th escala svf de sk44", K["thH"], v_svf)

    # sk44 entero sobre un subconjunto de consultas (la emulacion bit a bit).
    filas = torch.linspace(L // 2, L - 1, CONSULTAS_SK44).long()
    ref44 = o0[0][:, filas].transpose(0, 1)  # [T, 16, 256]
    flo = _atencion(q8, K["thH"], V["th"], vis)[2][0][:, filas].transpose(0, 1)
    kb = k[0].transpose(0, 1).numpy()
    vb = v[0].transpose(0, 1).numpy()
    qb = q[0][:, filas].transpose(0, 1).numpy()
    refs = E.referencias(kb, vb)
    bs = 16
    blk = bs * E.NH * E.BYTES_TOKEN_CABEZA
    npag = -(-L // bs)
    pool = np.zeros(npag * blk, np.int8)
    E.escribir_kv(pool, kb, vb, np.arange(L), refs, bs, blk)
    _, _, skf, svf44 = E.cuantizar_kv(kb, vb, refs)
    q8e, mqb, dcap = E.preparar_q(qb, refs[0])
    idx = np.full((len(filas), E.NIDX), -1, np.int32)
    for j, p in enumerate(filas.tolist()):
        pos = torch.where(vis[p])[0].numpy()
        idx[j, : len(pos)] = pos
    bits = E.sk44_emu(q8e, mqb, dcap, pool, idx, np.zeros(len(filas), np.int32),
                      np.arange(npag, dtype=np.int32)[None], np.array(refs, np.int32),
                      bs, blk)
    o44 = torch.from_numpy(bits.view(np.float16).astype(np.float32))
    e44 = float((o44 - ref44).norm() / ref44.norm())
    efl = float((flo - ref44).norm() / ref44.norm())
    filas_kv.append({
        "capa": i, "esquema": f"sk44 entero ({CONSULTAS_SK44} consultas)",
        "err_logits": "-", "dlogit_medio": "-", "dlogit_max": "-",
        "kl_atencion": "-", "err_pv": f"{e44:.3e}",
        "err_subcapa": f"(float mismo esquema y filas: {efl:.3e})",
        "escalas_sk44": (f"skf p1/p50 {np.percentile(skf, 1):.0f}/"
                         f"{np.percentile(skf, 50):.0f}, svf p1/p50 "
                         f"{np.percentile(svf44, 1):.0f}/"
                         f"{np.percentile(svf44, 50):.0f}"),
    })
    if panel is not None:
        ok = dif == 0 and math.isfinite(e44)
        panel.anotar(
            f"{'ok' if ok else 'MAL'} c{i} KV: mascara = causal ({dif} distintas), "
            f"P.V con K thH|V th + q int8 {f['err_pv']}, sk44 {e44:.3e} "
            f"(float {efl:.3e})"
        )
    return dif


# ------------------------------------------------------------------- tablas


def escribir(ruta, filas):
    if not filas:
        return
    cols = list(dict.fromkeys(c for r in filas for c in r))
    with open(ruta, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in filas:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")


def crestas(cap) -> list[dict]:
    """Cresta p99 por familia en la ventana de evaluacion (para cruzar con B7)."""
    out = []
    for fam, d in cap["fam"].items():
        x = d[EVAL]
        c = x.abs().amax(-1) / x.square().mean(-1).sqrt().clamp_min(1e-12)
        out.append((fam, float(c.quantile(0.99))))
    return out


def todo(panel) -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    dev = dispositivo()
    lin, kv, val = [], [], []
    for i in CAPAS:
        panel.etapa(f"capa {i}: captura", 15 * 60)
        cap = capturar(i, panel)
        val.append({"capa": i, "tipo": cap["tipo"],
                    "err_vs_base32": " ".join(f"{e:.2e}" for e in cap["validacion"]),
                    "crestas_p99": " ".join(f"{f}={c:.1f}" for f, c in crestas(cap))})
        panel.etapa(f"capa {i}: lineales", 10 * 60)
        w4 = pesos_w4(i, cap["tipo"])
        medir_lineales(i, cap, w4, dev, lin, panel)
        del w4
        if cap["tipo"] != "linear_attention":
            panel.etapa(f"capa {i}: KV", 10 * 60)
            dif = medir_kv(i, cap, kv, panel)
            val[-1]["mascara_no_causal"] = dif
        escribir(SALIDA / "lineales.tsv", lin)
        escribir(SALIDA / "kv.tsv", kv)
        escribir(SALIDA / "validacion.tsv", val)
    panel.etapa("final: lm_head", 10 * 60)
    medir_final(dev, lin, panel)
    escribir(SALIDA / "lineales.tsv", lin)
    panel.prueba = f"terminado: {SALIDA}"


def extra(panel) -> None:
    """Sobre las capturas ya hechas (cap_cXX.pt), sin recalcular capas: H por placa
    en o_proj/out_proj, cresta real de K y V y una escala de V de sk44 mas fina."""
    import cuant
    import sk44_emu as E

    dev = dispositivo()
    filas = []
    sg = cuant.signos(2048)

    def por_placa(x):  # TP=2: cada placa rota su mitad (2048) y tiene su escala
        a, b = x.chunk(2, -1)
        return torch.cat([rotado(q_token, a, 2048, sg),
                          rotado(q_token, b, 2048, sg)], -1)

    for i in CAPAS:
        ruta = SALIDA / f"cap_c{i:02d}.pt"
        if not ruta.exists():
            raise SystemExit(f"falta {ruta}: correr antes estudio_a8.py todo")
        panel.etapa(f"extra capa {i}", 5 * 60)
        n0 = len(filas)
        cap = torch.load(ruta, weights_only=False)
        lineal = cap["tipo"] == "linear_attention"
        fam, nom = (("out_proj", "linear_attn.out_proj") if lineal
                    else ("o_proj", "self_attn.o_proj"))
        W = pesos_w4(i, cap["tipo"])[nom]
        xe = cap["fam"][fam][EVAL]
        for nombre, fn in (("token+H2048 por placa (2 escalas)", por_placa),
                           ("token por placa sin H (2 escalas)",
                            lambda x: q_token(x, partes=2))):
            xq = fn(xe)
            err = err_salida(dev, xe, xq, [(slice(None), W)])
            filas.append({"capa": i, "que": f"{fam} {nombre}",
                          "valor": f"sqnr {sqnr(xe, xq):.2f} dB, err salida {err:.3e}"})
        if not lineal:
            filas += _extra_kv(i, cap, E, cuant)
        for f in filas[n0:]:
            ok = "nan" not in f["valor"] and "inf" not in f["valor"]
            panel.anotar(f"{'ok' if ok else 'MAL'} c{i} {f['que']}: {f['valor']}")
        escribir(SALIDA / "extra.tsv", filas)
    panel.prueba = f"terminado: {SALIDA / 'extra.tsv'}"


def _extra_kv(i, cap, E, cuant) -> list[dict]:
    """Cresta real de K y V y la escala de V de sk44 con VSH 11 y 15 (K exacta)."""
    filas = []
    att = {w: (q, k, v) for w, q, k, v, _ in cap["att"]}
    q, k, v = att[EVAL]
    sgk = torch.from_numpy(E.signos_defecto()).to(torch.int8)
    for nombre, t in (("K", k), ("V", v)):
        for rot in (False, True):
            y = cuant.rotar(t, 256, sgk) if rot else t
            c = (y.abs().amax(-1) / y.square().mean(-1).sqrt()).flatten()
            filas.append({"capa": i, "que": f"cresta {nombre}"
                          f"{' rotada H256' if rot else ''} por token-cabeza",
                          "valor": f"p50 {c.median():.2f} p99 "
                                   f"{c.quantile(0.99):.2f} max {c.max():.2f}"})
    # Escala de V de sk44 hoy (VSH=11) y con 4 bits mas (VSH=15, svf <= 32767).
    vis = torch.ones(q.shape[2], q.shape[2], dtype=torch.bool).tril()
    o0 = _atencion(q, k, v, vis)[2]
    sv_ = (v.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    ev = math.ceil(math.log2(float(v.abs().max()) / 127 * E.MARGEN))
    for vsh in (11, 15):
        svf = (sv_ * 32767 * 2.0 ** (vsh - 11) / 2.0**ev).round()
        svf = svf.clamp(0, min(2**vsh, 32767))
        vq = ((v / sv_).round().clamp(-127, 127) * svf * 2.0**ev
              / 32767 / 2.0 ** (vsh - 11))
        o1 = _atencion(q, k, vq, vis)[2]
        filas.append({"capa": i, "que": f"P.V con V th y escala svf VSH={vsh}",
                      "valor": f"err {float((o1 - o0).norm() / o0.norm()):.3e}, "
                               f"svf p1/p50 {svf.quantile(0.01):.0f}/"
                               f"{svf.median():.0f}"})
    o1 = _atencion(q, k, (v / sv_).round().clamp(-127, 127) * sv_, vis)[2]
    filas.append({"capa": i, "que": "P.V con V th, escala exacta",
                  "valor": f"err {float((o1 - o0).norm() / o0.norm()):.3e}"})
    return filas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("que", choices=["todo", "extra"])
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    a = ap.parse_args()
    if a.que == "extra":
        from panel_q4 import Panel, al_fondo

        os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # la placa 0 es de otros trabajos
        al_fondo(SALIDA / "extra.log")
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
        panel = Panel("estudio_a8_extra", SALIDA / "extra.log")
        try:
            extra(panel)
        finally:
            panel.cerrar()
        return
    from panel_q4 import Panel, al_fondo

    os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # la placa 0 es de otros trabajos
    al_fondo(SALIDA / "avance.log")
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    panel = Panel("estudio_a8", SALIDA / "avance.log")
    try:
        todo(panel)
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
