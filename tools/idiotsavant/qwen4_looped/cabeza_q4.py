"""La cabeza de salida (lm_head) del Qwen4 cuantizada con rotacion y Hessiana, en CPU.

    hessiana   X^T X de la entrada del lm_head (la salida del mezclador final de la
               HC) sobre las ventanas de calibracion, desde el estado de la ultima capa
               que dejo `cuantizar_q4.py calibrar` (<trabajo>/corrida/c39p0.npy, leido
               por ventana con mmap). Es la del modelo de referencia (la calibracion
               pasa por el BF16, en el dtype de esa corrida) con la PLE FP8.
    cuantizar  las variantes de VARIANTES con esa Hessiana; cada una en
               <salida>/lm_head_<v>.safetensors (q y escalas) con su .json (metodo,
               huella de la Hessiana y de las ventanas, huella del peso fuente).
    todo       hessiana y despues cuantizar, en un solo proceso.

    Q=tools/idiotsavant/qwen4_looped/cabeza_q4.py
    D=../datos
    S=$D/q4-w4r368-cabeza
    .venv/bin/python $Q hessiana --modelo $D/q4-base --ple $D/q4-fp8 \\
        --calib $D/mezcla/calib.npy --trabajo $D/q4w-r368 --salida $S --fondo
    .venv/bin/python $Q cuantizar --modelo $D/q4-base --salida $S --fondo
    .venv/bin/python $Q todo --modelo $D/q4-base --ple $D/q4-fp8 \\
        --calib $D/mezcla/calib.npy --trabajo $D/q4w-r368 --salida $S --fondo

La simulacion las lee con `simular_w4a8.py --lm-head-variantes int8r ... --lm-head-pesos
DIR`; `peso_efectivo` es la cuenta del kernel (ver VARIANTES).

Variantes (R = la rotacion de entrada de A8: Hadamard del ancho entero con los signos de
`cuant.signos`, x' = x Rt, W' = W Rt):

    int8r   W' int8 RTN por fila (escala fp32 max/127); entrada x' int8 por token.
            Un GEMM W8A8 por canal (escala de fila por escala de token, acumulacion
            entera).
    int8rg  lo mismo con GPTQ sobre W' y la Hessiana rotada (R H Rt), escala por fila
            fijada sobre W' antes de corregir.
    int8g   GPTQ int8 por fila sin rotar; entrada en el dtype del modelo (W8A16: el peso
            se descuantiza al dtype del modelo).
    int4rg  W' int4 GPTQ g128 (`cuant.gptq`, la del tronco: escalas fp16 max/7,5) y las
            escalas pasadas a int16 por placa como Marlin W4A8 (`cuant.escalas_w4a8`:
            el lm_head se parte por filas de vocabulario entre las placas); entrada x'
            int8 por token. Es el camino que ya tiene kernel (Marlin W4A8 de PN139).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuant  # noqa: E402

LM_HEAD = "lm_head.weight"
HESS = "hess_lm_head.pt"
VERSION = 1


@dataclasses.dataclass(frozen=True)
class Variante:
    bits: int
    rotar: bool
    gptq: bool
    a8: bool


VARIANTES = {
    "int8r": Variante(8, True, False, True),
    "int8rg": Variante(8, True, True, True),
    "int8g": Variante(8, False, True, False),
    "int4rg": Variante(4, True, True, True),
}


def rotacion(k: int) -> tuple[int, torch.Tensor]:
    """(bloque, signos) de la rotacion de entrada del lm_head: la de A8 con k = 2048
    (Hadamard del ancho entero con los signos de la semilla del proyecto)."""
    return k, cuant.signos(k)


def huella(t: torch.Tensor) -> str:
    """sha256 de los bytes de un tensor (bf16 y fp16 como int16)."""
    t = t.contiguous().cpu()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def peso_fuente(modelo) -> torch.Tensor:
    """El lm_head del checkpoint en `modelo` (carpeta), en su dtype; atado al
    embedding si no hay lm_head.weight (como `referencia.Modelo.final`)."""
    import referencia

    P = referencia.Pesos(modelo)
    k = LM_HEAD if LM_HEAD in P.mapa else P.pref + "embed_tokens.weight"
    return P.get(k, "cpu")


# ------------------------------------------------------------------------ hessiana


@torch.no_grad()
def hessiana(corrida, mezcla, avisar=None, trozo: int = 1024):
    """(H fp64 [K, K] = suma de x^T x, tokens) de la salida de `mezcla` sobre el estado
    de la ultima capa de `corrida`, ventana por ventana y en fp32."""
    import referencia

    est = corrida.estado(corrida.pasos[-1].nombre)
    N, L = est.shape[:2]
    H, n = None, 0
    for s in range(N):
        Hs = None
        for p0 in range(0, L, trozo):
            h = corrida.a_torch(est[s, p0 : p0 + trozo]).float()
            x = mezcla(h)
            Hs = x.T @ x if Hs is None else Hs.addmm_(x.T, x)
            n += x.shape[0]
        H = Hs.double() if H is None else H.add_(Hs.double())
        referencia.soltar_filas(est, s, s + 1)
        if avisar is not None:
            avisar(s + 1, N)
    return H, n


def _hessiana(a, panel) -> None:
    import referencia

    salida = pathlib.Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    corrida_dir = pathlib.Path(a.trabajo) / "corrida"
    firma = json.loads((corrida_dir / "estado.json").read_text())["firma"]
    ids = np.load(a.calib)
    modelo = referencia.Modelo(pathlib.Path(a.modelo).resolve(),
                               pathlib.Path(a.ple).resolve(), "cpu", firma["dtype"])
    pasos = referencia.plan_base(modelo.cfg.num_hidden_layers)
    c = referencia.Corrida(modelo, ids, corrida_dir, pasos, etiqueta=firma["etiqueta"])
    mezcla = modelo.final().hyper_connection_mixer.float()
    anotar(panel, f"ok corrida {corrida_dir}: {firma['etiqueta']}, dtype "
                  f"{firma['dtype']}, modelo {firma['modelo']}, PLE {firma['ple']}, "
                  f"{ids.shape[0]} x {ids.shape[1]}")
    t0 = time.time()

    def avisar(s, n):
        if panel is not None:
            panel.prueba = f"hessiana: ventana {s}/{n}"
            panel.dibujar()

    H, n = hessiana(c, mezcla, avisar)
    H = (H / n).float()
    cuant.h_guardar(H, str(salida / HESS))
    meta = {
        "version": VERSION,
        "entrada": "hyper_connection_mixer final (entrada del lm_head)",
        "corrida": str(corrida_dir),
        "etiqueta": firma["etiqueta"],
        "modelo": firma["modelo"],
        "ple": firma["ple"],
        "dtype_corrida": firma["dtype"],
        "ventanas": firma["ventanas"],
        "tokens": n,
        "escala": "suma de x^T x / tokens",
        "huella": huella(H),
    }
    (salida / f"{HESS}.json").write_text(json.dumps(meta, indent=1))
    d = H.diagonal()
    anotar(panel, f"ok hessiana {n} tokens en {time.time() - t0:.0f} s: "
                  f"diag media {float(d.mean()):.4g}, max {float(d.max()):.4g}, "
                  f"huella {meta['huella'][:12]}")


# ----------------------------------------------------------------------- variantes


@torch.no_grad()
def cuantizar_variante(W: torch.Tensor, H: torch.Tensor, v: Variante,
                       trozo: int = 16384) -> dict:
    """{"q": int8 [V, K], "s": escalas} de la variante: s fp32 [V] por fila (bits 8)
    o fp16 [V, K/128] (bits 4). W [V, K] en su dtype; H [K, K] de la entrada sin
    rotar (solo se usa con gptq)."""
    K = W.shape[-1]
    if v.rotar:
        b, sg = rotacion(K)
        H = cuant.rotar_hessiana(H.double(), b, sg).float() if v.gptq else H
    qs, ss = [], []
    for r0 in range(0, W.shape[0], trozo):
        w = W[r0 : r0 + trozo].float()
        if v.rotar:
            w = cuant.rotar(w, *rotacion(K))
        if v.bits == 8:
            q, s = cuant.gptq_fila(w, H) if v.gptq else cuant.rtn_fila(w)
        else:
            q, s = cuant.gptq(w, H) if v.gptq else cuant.rtn(w)
        qs.append(q)
        ss.append(s)
    return {"q": torch.cat(qs), "s": torch.cat(ss)}


def peso_efectivo(t: dict, v: Variante, tp: int, dtype: torch.dtype) -> torch.Tensor:
    """El peso [V, K] fp32 que multiplica la entrada (ya rotada si v.rotar), con la
    cuenta del kernel: bits 8 con a8, q * escala fp32 de la fila (W8A8 por canal);
    bits 8 sin a8, q * escala en el dtype del modelo (W8A16); bits 4, escalas int16
    por placa de Marlin W4A8 (las filas de vocabulario se reparten entre las `tp`
    placas)."""
    q, s = t["q"], t["s"]
    if v.bits == 8:
        w = q.float() * s.float().unsqueeze(-1)
        return w if v.a8 else w.to(dtype).float()
    out = []
    for qp, sp in zip(q.chunk(tp, 0), s.chunk(tp, 0)):
        s16, f = cuant.escalas_w4a8(sp)
        out.append(cuant.decuant(qp, s16.float() * f))
    return torch.cat(out)


def errores(W: torch.Tensor, We: torch.Tensor, H: torch.Tensor,
            trozo: int = 16384) -> tuple[float, float]:
    """(||We - W|| / ||W||, ||X (We - W)^T|| / ||X W^T|| con H = X^T X), por trozos de
    filas en fp32 (`cuant.error_salida` en fp64 no entra con el vocabulario entero)."""
    nw = dw = ns = ds = 0.0
    for r0 in range(0, W.shape[0], trozo):
        w, d = W[r0 : r0 + trozo], We[r0 : r0 + trozo] - W[r0 : r0 + trozo]
        nw += float((d * d).sum())
        dw += float((w * w).sum())
        ns += float(((d @ H) * d).sum())
        ds += float(((w @ H) * w).sum())
    return (nw / dw) ** 0.5, (ns / ds) ** 0.5


def guardar_variante(salida: pathlib.Path, nombre: str, t: dict, meta: dict) -> None:
    save_file({k: v.contiguous() for k, v in t.items()},
              str(salida / f"lm_head_{nombre}.safetensors"))
    (salida / f"lm_head_{nombre}.json").write_text(json.dumps(meta, indent=1))


def cargar_variante(salida, nombre: str, fuente: str | None = None) -> dict:
    """Lee lm_head_<nombre>; con `fuente` (huella del peso del modelo) corta si los
    pesos son de otro lm_head."""
    salida = pathlib.Path(salida)
    ruta = salida / f"lm_head_{nombre}.safetensors"
    if not ruta.exists():
        raise SystemExit(f"falta {ruta}: correr antes cabeza_q4.py cuantizar")
    meta = json.loads((salida / f"lm_head_{nombre}.json").read_text())
    if fuente is not None and meta["fuente"] != fuente:
        raise SystemExit(f"{ruta} es de otro lm_head (huella {meta['fuente'][:12]}, "
                         f"el modelo {fuente[:12]})")
    with safe_open(str(ruta), "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118


def _cuantizar(a, panel) -> None:
    salida = pathlib.Path(a.salida)
    hmeta = json.loads((salida / f"{HESS}.json").read_text())
    H = cuant.h_cargar(str(salida / HESS))
    if huella(H) != hmeta["huella"]:
        raise SystemExit(f"{salida / HESS}: la huella no es la de su .json")
    W = peso_fuente(a.modelo)
    fuente = huella(W)
    anotar(panel, f"ok lm_head {tuple(W.shape)} {W.dtype} de {a.modelo}, huella "
                  f"{fuente[:12]}; hessiana {hmeta['huella'][:12]} ({hmeta['tokens']} "
                  "tokens)")
    for nombre in a.variantes:
        v = VARIANTES[nombre]
        if panel is not None:
            panel.prueba = f"cuantizando {nombre}"
            panel.dibujar()
        t0 = time.time()
        t = cuantizar_variante(W, H, v)
        We = peso_efectivo(t, v, a.tp, W.dtype)
        Wf = W.float()
        if v.rotar:
            We = cuant.desrotar(We, *rotacion(W.shape[-1]))
        err_w, err_s = errores(Wf, We, H)
        meta = {"version": VERSION, "variante": nombre, **dataclasses.asdict(v),
                "metodo": ("GPTQ" if v.gptq else "RTN")
                + (" rotado" if v.rotar else ""),
                "rotacion": "Hadamard 2048 con cuant.signos" if v.rotar else None,
                "fuente": fuente, "modelo": a.modelo, "tensor": LM_HEAD,
                "hessiana": hmeta["huella"], "ventanas": hmeta["ventanas"],
                "damp": cuant.DAMP, "error_pesos": err_w, "error_salida": err_s,
                "segundos": round(time.time() - t0)}
        guardar_variante(salida, nombre, t, meta)
        anotar(panel, fila_variante(nombre, err_w, err_s, meta["segundos"]))
        del t, We, Wf


def fila_variante(nombre: str, err_w: float, err_s: float, segundos: int) -> str:
    """La fila de una variante. Sin la palabra "error": el panel de pruebas del CLI
    (testspane) marca como fallida la prueba cuya ultima fila la tiene."""
    return (f"ok {nombre}: desvio de pesos {err_w:.4f}, de salida (por H) {err_s:.4f}"
            f", {segundos} s")


def anotar(panel, texto: str) -> None:
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(texto)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hessiana")
    c = sub.add_parser("cuantizar")
    todo = sub.add_parser("todo")
    for p in (h, todo):
        p.add_argument("--ple", required=True)
        p.add_argument("--calib", required=True, help="las ventanas de la calibracion")
        p.add_argument("--trabajo", required=True, help="el --trabajo de calibrar")
    for p in (c, todo):
        p.add_argument("--variantes", nargs="+", default=list(VARIANTES),
                       choices=list(VARIANTES))
        p.add_argument("--tp", type=int, default=2)
    for p in (h, c, todo):
        p.add_argument("--modelo", required=True)
        p.add_argument("--salida", required=True)
        p.add_argument("--fondo", action="store_true")
        p.add_argument("--exigir-limpio", action="store_true")
    a = ap.parse_args()
    import llaves_q4
    import panel_q4

    registro = pathlib.Path(a.salida).parent / "t" / f"avance_cabeza_{a.cmd}.log"
    if a.fondo:
        panel_q4.al_fondo(registro)
    panel = panel_q4.Panel(f"cabeza-{a.cmd}", registro)
    try:
        llaves_q4.revisar_codigo(panel, a.exigir_limpio)
        panel.etapa(a.cmd, None)
        torch.set_grad_enabled(False)
        if a.cmd in ("hessiana", "todo"):
            _hessiana(a, panel)
        if a.cmd in ("cuantizar", "todo"):
            _cuantizar(a, panel)
    except BaseException as e:
        panel.anotar(f"MAL {type(e).__name__}: {e}")
        raise
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
