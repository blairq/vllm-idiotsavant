"""Entrenador de la capa int8 de la cabeza del borrador (fuera del engine, CPU).

Lee una captura de un arranque con ``VLLM_Q4_VIVO_CABEZA`` (fragmentos con ``xq``,
``sx`` y ``cab_version`` de ``corrector_formato.CAMPOS_CABEZA``, mas ``cand``,
``emit`` y ``meta``), entrena la capa en punto flotante con paso directo en los
redondeos y exporta enteros (``cabeza_i8_formato``). La referencia es el DFlash2
original: sin capa (la ranura 0) contra la capa exportada, en las mismas
posiciones.

Por posicion verificada contra una propuesta (j < min(ns, nb)): la entrada de la
capa ``xq`` int8 [HS] y su escala ``sx`` (lo que salio de SK-42bf en el engine) y
el token real y = ``emit[j]``. La cadena emulada (la del engine, exacta):

    xq' = capa(xq)                                  (cabeza_i8_formato.emular)
    logit = bf16((fp32(xq' . q) * sx) * s)          (SK-56; q, s de lm_head_int8rg)

y el borrador elige los 16 mayores (``output_multiplier`` 1 y sin soft cap en el
DFlash2 del Qwen4: no cambian el orden).

Entrenamiento (sin la placa): la capa en float64 con los pesos en unidades enteras
(V y U redondeados con paso directo, multiplicadores con su corrimiento ya
cuantizados), asi que la pasada de entrenamiento da los mismos enteros que la
emulacion de lo exportado (se comprueba). La perdida: entropia cruzada contra y
sobre un subconjunto del vocabulario por posicion: los ``--frecuentes`` tokens mas
emitidos en lo de entrenar, los 16 candidatos y y.

Particion por tiempo: los pedidos mas recientes (``--apartar``, enteros, por su
ultima fila) quedan apartados. Sobre ellos, con el vocabulario entero y la cuenta
exacta, sin la capa y con la capa: «el de mayor puntaje es el token real» y «el
token real queda entre los 16». Antes, la fidelidad: en las filas servidas con la
ranura 0 (``cab_version`` 0), los 16 de la emulacion sin capa contra los ``cand``
capturados.

Salida: ``datos/t/borrador_vivo/cabeza_i8/<sello>/`` con ``cabeza_v<version>.
safetensors`` (para ``vivo_engine cabeza --archivo ... --usar``) y
``cabeza_i8.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

if __name__ == "__main__":
    _h = "4"
    for _i, _x in enumerate(sys.argv):
        if _x == "--hilos" and _i + 1 < len(sys.argv):
            _h = sys.argv[_i + 1]
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, _h)

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

RAIZ_REPO = pathlib.Path(__file__).resolve().parents[4]


def _cargar_modulo(nombre: str):
    """Un modulo de ``vllm/idiotsavant/vivo`` de ESTE arbol, por ruta (como
    ``corrector_vivo._cargar_formato``): el ``vllm`` instalado en el entorno puede
    ser el de otro arbol y no se arrastra el paquete entero. Si se corre desde la
    imagen Docker instalada (``/opt/vllm-idiotsavant``), cae a ``site-packages``."""
    import importlib.util

    ruta = RAIZ_REPO / "vllm" / "idiotsavant" / "vivo" / f"{nombre}.py"
    if not ruta.is_file():
        vspec = importlib.util.find_spec("vllm")
        if vspec and vspec.submodule_search_locations:
            ruta = pathlib.Path(vspec.submodule_search_locations[0]) / "idiotsavant" / "vivo" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CF = _cargar_modulo("cabeza_i8_formato")
FMT = _cargar_modulo("corrector_formato")

P, K, HS, R = FMT.P, FMT.K, CF.HS, CF.R
MODELO = "/home/usuario/Proyectos/hf/qwen4-35b-a3b-idiotsavant"


def _fila(texto: str) -> None:
    print(f"fila cabeza_i8 {texto}", flush=True)


# --- datos ---------------------------------------------------------------------------


def cargar(raiz: pathlib.Path) -> tuple[dict, dict]:
    """Posiciones verificadas de los fragmentos con los campos de la cabeza:
    ``xq`` int8 [M, HS], ``sx`` [M], ``y``, ``cand`` [M, K], ``pedido``,
    ``orden``, ``j``, ``cab_version``; y las cuentas."""
    c = cuentas_vacias()
    partes = []
    for d in FMT.fragmentos(raiz):
        p = leer_posiciones(d, c)
        if p is not None:
            partes.append(p)
    if not partes:
        return {}, c
    pos = juntar(partes)
    c["posiciones"] = int(len(pos["y"]))
    return pos, c


def cuentas_vacias() -> dict:
    return {"fragmentos": 0, "sin_cabeza": 0, "filas": 0, "posiciones": 0,
            "sin_pedido": 0, "y_sin_dato": 0}


def leer_posiciones(d: pathlib.Path, c: dict) -> dict | None:
    """Las posiciones verificadas de un fragmento cerrado (None si no se puede leer
    o no trae los campos de la cabeza; se cuenta en ``c``)."""
    try:
        fr = FMT.leer_fragmento(d, x_otra_version=True, cabeza=True)
    except (OSError, ValueError, EOFError):
        c["sin_cabeza"] += 1
        return None
    c["fragmentos"] += 1
    m = fr["meta"]
    c["filas"] += len(m)
    ver = FMT.verificadas(m)
    con = (m["pedido"] >= 0)[:, None]
    c["sin_pedido"] += int((ver & ~con).sum())
    ver &= con
    y = fr["emit"][:, :P].astype(np.int64)
    malo = ver & (y < 0)
    c["y_sin_dato"] += int(malo.sum())
    ver &= ~malo
    r, j = np.nonzero(ver)
    emit = fr["emit"].astype(np.int64)
    ns = m["ns"].astype(np.int64)
    ult = emit[np.arange(len(m)), np.clip(ns - 1, 0, emit.shape[1] - 1)]
    ult = np.where(ns >= 1, ult, -1)
    prev_ok_j = np.where(j >= 1, emit[r, np.maximum(j - 1, 0)] >= 0, False)
    if "tramo" in m.dtype.names:
        tr_raw = m["tramo"]
        tramo = (tr_raw[r, j] if tr_raw.ndim == 2 else tr_raw[r]).astype(np.int64)
    else:
        tramo = np.zeros(len(r), np.int64)
    lp = (np.asarray(fr["lp"][r, j], np.float32) if "lp" in fr
          else np.full((len(r), K), np.nan, np.float32))
    out = {
        "xq": np.asarray(fr["xq"][r, j], np.int8),
        "sx": np.asarray(fr["sx"][r, j], np.float32),
        "y": y[r, j], "cand": fr["cand"][r, j].astype(np.int64),
        "lp": lp, "tramo": tramo,
        "pedido": m["pedido"][r].astype(np.int64),
        "paso": m["paso"][r].astype(np.int64),
        "ult_emit": ult[r],
        "par_ok": prev_ok_j,
        "ancla": np.full(len(r), CF.NO_HAY, np.int64),
        "orden": int(d.name) * 100_000 + r.astype(np.int64),
        "j": j.astype(np.int64),
        "cab_version": np.asarray(fr["cab_version"][r], np.int64)}
    if "htq" in fr and "sht" in fr:
        out["htq"] = np.asarray(fr["htq"][r, j], np.int8)
        out["sht"] = np.asarray(fr["sht"][r, j], np.float32)
    return out


def enlazar_anclas(pos: dict) -> dict:
    """Reconstruye el token ``ancla`` (ultimo emitido del paso anterior del mismo
    pedido, o ``CF.NO_HAY`` si no hay) y marca ``par_ok`` (dos tokens consecutivos
    verificados de Qwen4) para cada posicion."""
    if not pos or not len(pos["y"]):
        return pos
    ped = pos["pedido"]
    paso = pos["paso"]
    ult = pos["ult_emit"]
    # una entrada por (pedido, paso) -> ultimo emitido de ese paso
    mapa: dict[tuple[int, int], int] = {}
    for p_i, s_i, u_i in zip(ped.tolist(), paso.tolist(), ult.tolist()):
        if u_i >= 0:
            mapa[(p_i, s_i)] = u_i
    ancla = np.empty(len(ped), np.int64)
    for i, (p_i, s_i) in enumerate(zip(ped.tolist(), paso.tolist())):
        ancla[i] = mapa.get((p_i, s_i - 1), CF.NO_HAY)
    pos["ancla"] = ancla
    pos["par_ok"] = pos["par_ok"] | ((pos["j"] == 0) & (ancla != CF.NO_HAY))
    return pos


def juntar(partes: list[dict]) -> dict:
    return enlazar_anclas({k: np.concatenate([p[k] for p in partes]) for k in partes[0]})


def apartar(pos: dict, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """(entrenar, apartadas): los pedidos mas recientes (por su ultima fila)
    enteros, como ``corrector_vivo._apartar_pedidos``."""
    ped = pos["pedido"]
    u, inv = np.unique(ped, return_inverse=True)
    if len(u) < 2:
        return np.zeros(len(ped), bool), np.ones(len(ped), bool)
    ultimo = np.zeros(len(u), np.int64)
    np.maximum.at(ultimo, inv, pos["orden"])
    k = max(1, int(round(frac * len(u))))
    ap = np.isin(ped, u[np.argsort(ultimo)[-k:]])
    return ~ap, ap


def cabeza_q4(carpeta: pathlib.Path):
    """(q int8 [V, HS], s fp32 [V]) de ``lm_head_int8rg.safetensors`` (Qwen4) o
    cuantizado por fila desde ``lm_head.weight`` en ``resto.safetensors`` /
    ``model.safetensors.index.json`` (27B)."""
    import torch
    from safetensors import safe_open

    carpeta = pathlib.Path(carpeta)
    p_i8 = carpeta / "lm_head_int8rg.safetensors"
    if p_i8.is_file():
        with safe_open(str(p_i8), "pt") as f:
            q, s = f.get_tensor("q"), f.get_tensor("s")
        if q.dim() != 2 or q.shape[1] % 64 != 0 or s.shape != (q.shape[0],):
            raise SystemExit(f"lm_head_int8rg: q {tuple(q.shape)} s {tuple(s.shape)}")
        return q, s.float()
    # Camino generico (27B): buscar lm_head.weight en index.json o resto.safetensors
    p_w = None
    idx_p = carpeta / "model.safetensors.index.json"
    if idx_p.is_file():
        wm = json.loads(idx_p.read_text()).get("weight_map") or {}
        if "lm_head.weight" in wm:
            p_w = carpeta / wm["lm_head.weight"]
    if p_w is None:
        for cand in ("resto.safetensors", "model.safetensors"):
            if (carpeta / cand).is_file():
                p_w = carpeta / cand
                break
    if p_w is None or not p_w.is_file():
        raise SystemExit(f"cabeza_q4: no encontre lm_head_int8rg ni lm_head.weight en {carpeta}")
    with safe_open(str(p_w), "pt") as f:
        w = f.get_tensor("lm_head.weight")
    V, hs = int(w.shape[0]), int(w.shape[1])
    q = torch.empty((V, hs), dtype=torch.int8)
    s = torch.empty((V,), dtype=torch.float32)
    for i in range(0, V, 16384):
        wf = w[i:i + 16384].float()
        sc = wf.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        s[i:i + 16384] = sc
        q[i:i + 16384] = (wf / sc[:, None]).round().clamp(-127, 127).to(torch.int8)
    del w
    return q, s


# --- la cadena exacta (vocabulario entero) ------------------------------------------


def elegir_dispositivo(disp: str = "auto", min_libres_mb: int = 900):
    """Elige ``torch.device``: ``cpu``, ``cuda:N``, o ``auto`` (la GPU con mas VRAM
    libre si tiene al menos ``min_libres_mb`` MiB libres; si no, CPU)."""
    import torch

    d = (disp or "cpu").strip().lower()
    if d == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if d != "auto":
        return torch.device(d)
    mejor_i, mejor_mb = None, 0.0
    for i in range(torch.cuda.device_count()):
        try:
            libre, _ = torch.cuda.mem_get_info(i)
            mb = libre / (1024 * 1024)
            if mb >= min_libres_mb and mb > mejor_mb:
                mejor_i, mejor_mb = i, mb
        except Exception:  # noqa: BLE001
            continue
    return torch.device(f"cuda:{mejor_i}") if mejor_i is not None else torch.device("cpu")


class Cadena:
    """Los logits bf16 de SK-56, bit a bit: el entero como dos productos fp32 de
    1024 columnas (cada uno exacto: |acc| <= 127^2 * 1024 < 2^24) sumados en
    float64, a fp32 al par, por ``sx`` y por ``s`` en fp32 y a bf16 al par.

    Si ``dev`` es CUDA, ``q`` int8 queda en RAM de CPU y se transmite por bloques
    de vocabulario (``vchunk=8192``) para usar < 200 MiB de VRAM."""

    def __init__(self, q, s, dev=None) -> None:
        import torch

        self.torch = torch
        self.dev = torch.device("cpu") if dev is None else torch.device(dev)
        self.hs = int(q.shape[1])
        self.s = s.float()
        self.q_cpu = q
        self.qa = self.qb = None

    def logits(self, xq: np.ndarray, sx: np.ndarray):
        torch = self.torch
        h2 = self.hs // 2
        x = torch.from_numpy(np.asarray(xq, np.float32))
        x_a, x_b = x[:, :h2], x[:, h2:]
        sx_t = torch.from_numpy(np.asarray(sx, np.float32))[:, None]
        V = self.q_cpu.shape[0]
        out = torch.empty((x.shape[0], V), dtype=torch.bfloat16)
        vchunk = 8192
        for v0 in range(0, V, vchunk):
            v1 = min(v0 + vchunk, V)
            qc = self.q_cpu[v0:v1].float()
            acc = (x_a @ qc[:, :h2].t()).double() + (x_b @ qc[:, h2:].t()).double()
            out[:, v0:v1] = (acc.float() * sx_t * self.s[None, v0:v1]).to(torch.bfloat16)
        return out

    def _medir_gpu(self, xq, sx, y, lote: int = 256, cand=None,
                   vchunk: int | None = None) -> dict:
        torch = self.torch
        dev = self.dev
        n = len(y)
        V = self.q_cpu.shape[0]
        h2 = self.hs // 2
        if vchunk is None:
            vchunk = 4096 if self.hs > 2048 else 8192
        top1 = np.zeros(n, bool)
        en16 = np.zeros(n, bool)
        ids16 = np.zeros((n, K), np.int64)
        logq = np.zeros(n, np.float64)
        fiel = np.zeros(n, bool)
        fiel_e = np.zeros(n, bool)
        with torch.no_grad():
            for i0 in range(0, n, lote):
                i1 = min(i0 + lote, n)
                m = i1 - i0
                x = torch.from_numpy(np.asarray(xq[i0:i1], np.float32)).to(dev)
                x_a = x[:, :h2]
                x_b = x[:, h2:]
                sx_t = torch.from_numpy(np.asarray(sx[i0:i1], np.float32)).to(dev)[:, None]
                y_t = torch.from_numpy(np.asarray(y[i0:i1], np.int64)).to(dev)
                c_t = (torch.from_numpy(np.asarray(cand[i0:i1], np.int64)).to(dev)
                       if cand is not None else None)

                best_v = torch.full((m, K), float("-inf"), device=dev, dtype=torch.float32)
                best_i = torch.zeros((m, K), device=dev, dtype=torch.int64)
                lse = torch.full((m,), float("-inf"), device=dev, dtype=torch.float64)
                ly = torch.zeros((m,), device=dev, dtype=torch.float64)
                vc_t = (torch.full((m, K), float("-inf"), device=dev, dtype=torch.float32)
                        if c_t is not None else None)
                # tambien guardamos el 17.o mejor para fidelidad exacta con empates
                for v0 in range(0, V, vchunk):
                    v1 = min(v0 + vchunk, V)
                    qc = self.q_cpu[v0:v1].to(dev, non_blocking=True).float()
                    sc = self.s[v0:v1].to(dev, non_blocking=True)
                    acc = (x_a @ qc[:, :h2].t()).double()
                    acc.add_((x_b @ qc[:, h2:].t()).double())
                    lg = (acc.float() * sx_t * sc[None, :]).to(torch.bfloat16).float()
                    lse = torch.logaddexp(lse, torch.logsumexp(lg.double(), dim=1))
                    m_y = (y_t >= v0) & (y_t < v1)
                    if m_y.any():
                        idx_r = torch.nonzero(m_y, as_tuple=False).squeeze(1)
                        ly[idx_r] = lg[idx_r, y_t[idx_r] - v0].double()
                    if c_t is not None:
                        mc = (c_t >= v0) & (c_t < v1)
                        if mc.any():
                            rr, cc = torch.nonzero(mc, as_tuple=True)
                            vc_t[rr, cc] = lg[rr, c_t[rr, cc] - v0]
                    kv, ki = torch.topk(lg, K, dim=1)
                    ki = ki + v0
                    comb_v = torch.cat([best_v, kv], dim=1)
                    comb_i = torch.cat([best_i, ki], dim=1)
                    best_v, sel = torch.topk(comb_v, K, dim=1)
                    best_i = comb_i.gather(1, sel)
                ids = best_i.cpu().numpy()
                yn = np.asarray(y[i0:i1], np.int64)
                top1[i0:i1] = ids[:, 0] == yn
                en16[i0:i1] = (ids == yn[:, None]).any(1)
                ids16[i0:i1] = ids
                logq[i0:i1] = (ly - lse).cpu().numpy()
                if cand is not None:
                    c_np = np.asarray(cand[i0:i1], np.int64)
                    fiel[i0:i1] = (np.sort(ids, 1) == np.sort(c_np, 1)).all(1)
                    v16 = best_v[:, K - 1:K]
                    ok_c = (vc_t >= v16).all(1).cpu().numpy()
                    # todo emulado estrictamente > v16 tiene que estar en cand
                    arriba_ids = best_i.cpu().numpy()
                    arriba_m = (best_v > v16).cpu().numpy()
                    ok_a = np.ones(m, bool)
                    for r_i in range(m):
                        if arriba_m[r_i].any():
                            s_c = set(c_np[r_i].tolist())
                            if not all(int(t) in s_c for t in arriba_ids[r_i][arriba_m[r_i]]):
                                ok_a[r_i] = False
                    fiel_e[i0:i1] = ok_c & ok_a
        torch.cuda.empty_cache()
        return {"top1": top1, "en16": en16, "ids16": ids16, "logq": logq,
                "fiel": fiel, "fiel_empates": fiel_e}

    def medir(self, xq, sx, y, lote: int = 256, cand=None) -> dict:
        """«el mayor es y» y «y entre los 16» (y, por fila, los 16), log q'(y) con
        el softmax del vocabulario entero (temperatura 1) y, con ``cand`` (los 16
        capturados), la fidelidad."""
        if self.dev.type == "cuda":
            return self._medir_gpu(xq, sx, y, lote=lote, cand=cand)
        torch = self.torch
        n = len(y)
        top1 = np.zeros(n, bool)
        en16 = np.zeros(n, bool)
        ids16 = np.zeros((n, K), np.int64)
        logq = np.zeros(n, np.float64)
        fiel = np.zeros(n, bool)
        fiel_e = np.zeros(n, bool)
        for i in range(0, n, lote):
            lg = self.logits(xq[i:i + lote], sx[i:i + lote]).float()
            v, ids = torch.topk(lg, K, dim=1)
            yy = torch.from_numpy(np.asarray(y[i:i + lote], np.int64))
            logq[i:i + lote] = (lg.gather(1, yy[:, None])[:, 0]
                                - torch.logsumexp(lg, 1)).double().numpy()
            ids = ids.numpy()
            yn = yy.numpy()
            top1[i:i + lote] = ids[:, 0] == yn
            en16[i:i + lote] = (ids == yn[:, None]).any(1)
            ids16[i:i + lote] = ids
            if cand is not None:
                c = np.asarray(cand[i:i + lote], np.int64)
                fiel[i:i + lote] = (np.sort(ids, 1) == np.sort(c, 1)).all(1)
                v16 = v[:, K - 1:K]
                arriba = lg > v16
                en_c = torch.zeros_like(arriba)
                en_c.scatter_(1, torch.from_numpy(c), True)
                ok_c = (lg.gather(1, torch.from_numpy(c)) >= v16).all(1)
                ok_a = ~(arriba & ~en_c).any(1)
                fiel_e[i:i + lote] = (ok_c & ok_a).numpy()
        return {"top1": top1, "en16": en16, "ids16": ids16, "logq": logq,
                "fiel": fiel, "fiel_empates": fiel_e}


def texto_fidelidad(m: dict, sel: np.ndarray) -> str:
    """La fidelidad de ``Cadena.medir`` en las posiciones ``sel`` (servidas con la
    version emulada): iguales como conjunto y salvo empates en el 16.o."""
    n = int(sel.sum())
    if not n:
        return "sin posiciones servidas con la version emulada"
    e, s = int(m["fiel_empates"][sel].sum()), int(m["fiel"][sel].sum())
    return (f"los 16 de la cadena emulada = los capturados salvo empates en el 16.o "
            f"en {e} de {n} ({100 * e / n:.2f} %); iguales exactos {s} "
            f"({100 * s / n:.2f} %; la diferencia son empates de bf16 en el 16.o, "
            "que el engine desempata con el top-k de cada rango)")


# --- la capa en float con los enteros exactos -----------------------------------------


def _ste_round(t):
    """floor(t + 0.5) (el redondeo del corrimiento: mitades hacia arriba) con el
    gradiente de la identidad (el valor es exactamente el redondeado: ``t -
    t.detach()`` es 0)."""
    return (t + 0.5).floor().detach() + (t - t.detach())


def _mult_corr(k):
    """(m, s) enteros con m / 2^s ~ k (k > 0): el mayor s <= S_MAX con m < 2^15."""
    k = np.asarray(k, np.float64)
    s = np.floor(np.log2((CF.M_MAX - 1) / np.maximum(k, 1e-300))).astype(np.int64)
    s = np.clip(s, 0, CF.S_MAX)
    m = np.clip(np.round(k * np.exp2(s)), 0, CF.M_MAX - 1).astype(np.int64)
    return m, s


class Capa:
    """Pesos de entrenamiento (unidades enteras para V y U; bv/Ep/Ea normalizados
    por la std inicial de a; log de las escalas)."""

    def __init__(self, x0: np.ndarray, semilla: int, dev=None) -> None:
        import torch

        self.torch = torch
        self.dev = torch.device("cpu") if dev is None else torch.device(dev)
        self.hs = int(x0.shape[1])
        dt = torch.float32 if self.dev.type == "cuda" else torch.float64
        self.dt = dt
        g = torch.Generator().manual_seed(semilla)
        Wv = torch.randn(R, self.hs, generator=g, dtype=dt) * 30
        with torch.no_grad():
            a = torch.from_numpy(np.asarray(x0, np.float64)).to(dt) @ _q127(Wv).t()
            esc = a.clamp(min=0).std(0).clamp(min=1.0)
        self.Wv = Wv.to(self.dev).requires_grad_()
        self.Wu = torch.zeros(self.hs, R, dtype=dt, device=self.dev, requires_grad=True)
        # bv, Ep (posicion j) y Ea (token ancla) en unidades de la std inicial de a
        self.esc_b = esc.detach().clone().to(self.dev)
        self.bv_n = torch.zeros(R, dtype=dt, device=self.dev, requires_grad=True)
        self.Ep_n = torch.zeros(CF.P_POS, R, dtype=dt, device=self.dev, requires_grad=True)
        self.Ea_n = torch.zeros(CF.N_ANC, R, dtype=dt, device=self.dev, requires_grad=True)
        # z tipico ~ 40 de 127; e ~ d / 256 al empezar
        self.lk = (torch.log(40.0 / esc)).to(self.dev).requires_grad_()
        self.ll = torch.full((self.hs,), float(np.log(1 / 256)), dtype=dt,
                             device=self.dev, requires_grad=True)

    def cargar_pesos(self, p: dict[str, np.ndarray]) -> None:
        """Inicializa la capa desde pesos enteros exportados (warm-start)."""
        torch = self.torch
        with torch.no_grad():
            esc = self.esc_b.detach().cpu().numpy().astype(np.float64)
            self.Wv.copy_(torch.from_numpy(p["V"].astype(np.float64)).to(self.dev, self.dt))
            self.Wu.copy_(torch.from_numpy(p["U"].astype(np.float64)).to(self.dev, self.dt))
            self.bv_n.copy_(torch.from_numpy(p["b"].astype(np.float64) / esc).to(self.dev, self.dt))
            self.Ep_n.copy_(torch.from_numpy(p["Ep"].astype(np.float64) / esc[None, :]).to(self.dev, self.dt))
            self.Ea_n.copy_(torch.from_numpy(p["Ea"].astype(np.float64) / esc[None, :]).to(self.dev, self.dt))
            kv = np.maximum(p["mv"].astype(np.float64) / np.exp2(p["sv"].astype(np.float64)), 1e-12)
            ku = np.maximum(p["mu"].astype(np.float64) / np.exp2(p["su"].astype(np.float64)), 1e-12)
            self.lk.copy_(torch.from_numpy(np.log(kv)).to(self.dev, self.dt))
            self.ll.copy_(torch.from_numpy(np.log(ku)).to(self.dev, self.dt))
        self.opt = None

    @property
    def bv(self):
        return self.torch.clamp(self.bv_n * self.esc_b, -CF.B_MAX + 1,
                                CF.B_MAX - 1)

    @property
    def Ep(self):
        return self.torch.clamp(self.Ep_n * self.esc_b[None, :], -CF.E_MAX + 1,
                                CF.E_MAX - 1)

    @property
    def Ea(self):
        return self.torch.clamp(self.Ea_n * self.esc_b[None, :], -CF.E_MAX + 1,
                                CF.E_MAX - 1)

    def parametros(self):
        return [self.Wv, self.bv_n, self.Ep_n, self.Ea_n, self.Wu, self.lk, self.ll]

    def grupos_opt(self, lr: float, wd: float = 2e-2) -> list[dict]:
        """Grupos de AdamW acordes a la escala de cada parametro:
        Wv y Wu en unidades enteras [-127, 127]; Ep_n/Ea_n con weight_decay fuerte
        para generalizar en ventanas chicas; bv_n, lk y ll sin weight_decay."""
        return [
            {"params": [self.Wv, self.Wu], "lr": lr * 2.0, "weight_decay": wd},
            {"params": [self.Ep_n, self.Ea_n], "lr": lr * 0.5, "weight_decay": wd * 2.0},
            {"params": [self.bv_n, self.lk, self.ll], "lr": lr, "weight_decay": 0.0},
        ]

    def clonar_estado(self) -> dict:
        with self.torch.no_grad():
            return {k: getattr(self, k).detach().clone()
                    for k in ("Wv", "bv_n", "Ep_n", "Ea_n", "Wu", "lk", "ll", "esc_b")}

    def restaurar_estado(self, est: dict) -> None:
        with self.torch.no_grad():
            for k, v in est.items():
                getattr(self, k).copy_(v)
        self.opt = None

    def _escalas(self):
        """kappa y lambda ya cuantizados a m / 2^s (paso directo)."""
        torch = self.torch
        k = torch.exp(self.lk)
        lam = torch.exp(self.ll)
        mk, sk = _mult_corr(k.detach().cpu().numpy())
        ml, sl = _mult_corr(lam.detach().cpu().numpy())
        kq = torch.from_numpy(mk / np.exp2(sk)).to(self.dev, self.dt)
        lq = torch.from_numpy(ml / np.exp2(sl)).to(self.dev, self.dt)
        # el valor es exactamente m / 2^s; el gradiente, el de k y lambda
        return kq + (k - k.detach()), lq + (lam - lam.detach())

    def adelante(self, x, pos_j=None, ancla=None, duro: bool = True):
        """xq' de x ([B, HS], enteros), posicion ``pos_j`` [B] y token ancla
        ``ancla`` [B]. Con ``duro=True``, redondeos enteros exactos (igual a
        ``CF.emular`` bit a bit); con ``duro=False``, QAT suave sin bloqueo."""
        torch = self.torch
        B = x.shape[0]
        if pos_j is None:
            jt = torch.arange(B, dtype=torch.long, device=self.dev) % CF.P_POS
        else:
            jt = torch.from_numpy(np.clip(np.asarray(pos_j, np.int64),
                                          0, CF.P_POS - 1)).to(self.dev)
        if ancla is None:
            ha_np = np.full(B, int(CF.hash_ancla(np.array([CF.NO_HAY]))[0]),
                            np.int64)
        else:
            ha_np = CF.hash_ancla(ancla)
        hat = torch.from_numpy(ha_np).to(self.dev)
        kq, lq = self._escalas()
        if duro:
            Wv_q = _q127(self.Wv)
            Wu_q = _q127(self.Wu)
            b_q = _ste_round(self.bv)
            ep_q = _ste_round(self.Ep)[jt]
            ea_q = _ste_round(self.Ea)[hat]
            a = x @ Wv_q.t() + b_q + ep_q + ea_q
            z = torch.clamp(_ste_round(torch.clamp(a, min=0) * kq), max=127)
            d = z @ Wu_q.t()
            e = _ste_round(d * lq)
            y = torch.clamp(x + e, -127, 127)
            return y + (torch.where(e == 0, x, y) - y).detach()
        # QAT suave: sin redondeo duro (evita gradiente muerto cuando Wu ~ 0)
        Wv_s = torch.clamp(self.Wv, -127, 127)
        Wu_s = torch.clamp(self.Wu, -127, 127)
        a = x @ Wv_s.t() + self.bv + self.Ep[jt] + self.Ea[hat]
        z = torch.clamp(torch.clamp(a, min=0) * kq, max=127)
        d = z @ Wu_s.t()
        e = d * lq
        return torch.clamp(x + e, -127, 127)

    def exportar(self) -> dict[str, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            mk, sk = _mult_corr(torch.exp(self.lk).cpu().numpy())
            ml, sl = _mult_corr(torch.exp(self.ll).cpu().numpy())
            p = {"V": _q127(self.Wv).cpu().numpy().astype(np.int8),
                 "b": np.clip(np.floor(self.bv.cpu().numpy() + 0.5), -CF.B_MAX + 1,
                              CF.B_MAX - 1).astype(np.int32),
                 "Ep": np.clip(np.floor(self.Ep.cpu().numpy() + 0.5), -CF.E_MAX + 1,
                               CF.E_MAX - 1).astype(np.int32),
                 "Ea": np.clip(np.floor(self.Ea.cpu().numpy() + 0.5), -CF.E_MAX + 1,
                               CF.E_MAX - 1).astype(np.int32),
                 "mv": mk.astype(np.int32), "sv": sk.astype(np.int32),
                 "U": _q127(self.Wu).cpu().numpy().astype(np.int8),
                 "mu": ml.astype(np.int32), "su": sl.astype(np.int32)}
        CF.validar_pesos(p)
        return p


def _q127(w):
    import torch

    return _ste_round(torch.clamp(w, -127, 127))


def _muestrear_balanceado(rng, idx: np.ndarray, tramos: np.ndarray | None,
                          n: int) -> np.ndarray:
    """Muestreo suavizado por tramo (``p_t ~ count_t^0.75``): levanta tramos
    minoritarios sin sobreajustarlos ni vaciar el tramo dominante."""
    if tramos is None or len(idx) <= n:
        return rng.choice(idx, size=min(n, len(idx)), replace=False)
    tr = tramos[idx]
    grupos = [idx[tr == t] for t in np.unique(tr)]
    grupos = [g for g in grupos if len(g)]
    if len(grupos) <= 1:
        return rng.choice(idx, size=min(n, len(idx)), replace=False)
    pesos = np.array([len(g) ** 0.75 for g in grupos], dtype=np.float64)
    pesos /= pesos.sum()
    cuotas = np.maximum(1, np.round(pesos * n).astype(int))
    sel = [rng.choice(g, size=min(int(c), len(g)), replace=False)
           for g, c in zip(grupos, cuotas)]
    out = np.concatenate(sel)
    if len(out) < n:
        resto = rng.choice(idx, size=n - len(out), replace=True)
        out = np.concatenate([out, resto])
    return out[:n]


def entrenar(capa: Capa, pos: dict, ent: np.ndarray, q, s, frec: np.ndarray,
             pasos: int, lote: int, lr: float, semilla: int,
             hasta: float | None = None, qf=None,
             negativos: int = 2048, pausa_ms: float = 3.0) -> list[float]:
    """AdamW + QAT progresivo + coseno sobre perdida orientada a top-16:
    1. Margen top-16 (``softplus(logit_16 - logit_y + 0.5)``) sobre
       ``{frecuentes} U {negativos aleatorios del resto del vocabulario} U {16} U {y}``
    2. Entropia cruzada (peso 0.25) para calibracion
    3. Destilacion KL contra las ``lp`` reales de Qwen4 en los 16 candidatos (peso 0.5)
    4. Refuerzo 2x en posiciones con 2 tokens consecutivos verificados de Qwen4
    5. Regularizacion L2 del residuo ``xq' - xq`` (1e-3) para no distorsionar fuera de
       los frecuentes."""
    import math

    import torch
    import torch.nn.functional as F

    dev = getattr(capa, "dev", torch.device("cpu"))
    es_gpu = dev.type == "cuda"
    dt = getattr(capa, "dt", torch.float64)
    rng = np.random.default_rng(semilla)
    idx = np.nonzero(ent)[0]
    # tope adaptativo de epocas (~2.5 pasadas) para no memorizar ventanas chicas
    pasos_eff = min(int(pasos), max(40, int(2.5 * len(idx) / max(lote, 1))))
    V_tot = q.shape[0]
    # Mantener q en int8 en RAM (evita copiar 5 GB en fp32 para HS=5120)
    if es_gpu:
        qF = q[torch.from_numpy(frec)].to(dev).float().t().contiguous()
        sF = s[torch.from_numpy(frec)].to(dev).float()
    else:
        qF = q[torch.from_numpy(frec)].float().t().contiguous()     # [HS, NF]
        sF = s[torch.from_numpy(frec)].double()
    en_f = np.zeros(V_tot, bool)
    en_f[frec] = True
    resto_vocab = np.nonzero(~en_f)[0]
    n_neg = min(int(negativos), len(resto_vocab))
    tramos = pos.get("tramo")
    pos_j_all = pos.get("j")
    ancla_all = pos.get("ancla")
    lp_all = pos.get("lp")
    par_all = pos.get("par_ok")

    opt = getattr(capa, "opt", None)
    if opt is None:
        opt = capa.opt = torch.optim.AdamW(capa.grupos_opt(lr))
    lrs_base = [g["lr"] for g in capa.grupos_opt(lr)]
    paso_duro = int(0.15 * pasos_eff)
    paso_ema = int(0.60 * pasos_eff)
    t_ini = time.time()
    t_duro = None if hasta is None else t_ini + 0.15 * max(hasta - t_ini, 0.0)
    t_ema = None if hasta is None else t_ini + 0.60 * max(hasta - t_ini, 0.0)
    ema = None
    ema_decay = 0.95

    hist = []
    capa.pasos_hechos = 0
    perdida = None
    for paso in range(pasos_eff):
        ahora = time.time()
        if hasta is not None and paso and ahora >= hasta:
            if perdida is not None:
                hist.append(round(float(perdida.detach()), 4))
            break
        if es_gpu and pausa_ms > 0 and paso > 0 and paso % 25 == 0:
            torch.cuda.synchronize(dev)
            time.sleep(pausa_ms / 1000.0)
        # decaimiento coseno dentro de la vuelta (1.0 -> 0.15)
        frac = paso / max(pasos_eff - 1, 1)
        esc_lr = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g_opt, lr0 in zip(opt.param_groups, lrs_base):
            g_opt["lr"] = lr0 * esc_lr

        b = _muestrear_balanceado(rng, idx, tramos, lote)
        x = torch.from_numpy(pos["xq"][b].astype(np.float32 if es_gpu else np.float64)).to(dev, dt)
        sx = torch.from_numpy(pos["sx"][b].astype(np.float32 if es_gpu else np.float64)).to(dev, dt)[:, None]
        y = pos["y"][b]
        pj = pos_j_all[b] if pos_j_all is not None else None
        anc = ancla_all[b] if ancla_all is not None else None
        extra = np.concatenate([pos["cand"][b], y[:, None]], 1)     # [B, K + 1]

        # QAT progresivo: suave al inicio, redondeo entero exacto en el tramo final
        duro = paso >= paso_duro or (t_duro is not None and ahora >= t_duro)
        xp_d = capa.adelante(x, pos_j=pj, ancla=anc, duro=duro)
        xp = xp_d.float()

        lf = (xp @ qF)
        lf = (lf if es_gpu else lf.double()) * sx * sF[None, :]     # [B, NF]
        bloques = [lf]
        # negativos aleatorios uniformes del resto del vocabulario (~240k)
        if n_neg > 0:
            neg = np.unique(resto_vocab[rng.integers(0, len(resto_vocab), n_neg)])
            neg_t = torch.from_numpy(neg)
            if es_gpu:
                qN = q[neg_t].to(dev, non_blocking=True).float().t().contiguous()
                sN = s[neg_t].to(dev, non_blocking=True).float()
                ln = (xp @ qN) * sx * sN[None, :]
            else:
                qN = q[neg_t].float().t().contiguous()
                sN = s[neg_t].double()
                ln = (xp @ qN).double() * sx * sN[None, :]          # [B, NN]
            bloques.append(ln)
            en_neg = np.zeros(V_tot, bool)
            en_neg[neg] = True
            dup = en_f[extra] | en_neg[extra]
        else:
            neg = np.empty(0, np.int64)
            en_neg = np.zeros(V_tot, bool)
            dup = en_f[extra]
        off_extra = sum(t.shape[1] for t in bloques)

        ex_t = torch.from_numpy(extra)
        if es_gpu:
            qe = q[ex_t].to(dev, non_blocking=True).float()
            se = s[ex_t].to(dev, non_blocking=True).float()
            le_raw = torch.einsum("bh,bkh->bk", xp, qe) * sx * se
        else:
            qe = q[ex_t].float()                                    # [B, K+1, HS]
            le_raw = torch.einsum("bh,bkh->bk", xp, qe).double() * sx * s[ex_t].double()
        rep = np.zeros_like(dup)
        for c in range(1, extra.shape[1]):
            rep[:, c] = (extra[:, :c] == extra[:, c:c + 1]).any(1)
        le = le_raw.masked_fill(torch.from_numpy(dup | rep).to(dev), float("-inf"))
        todo = torch.cat(bloques + [le], 1)

        # columna de y: en frecuentes, en negativos aleatorios, o su primera en extra
        primera = (extra == y[:, None]).argmax(1)
        col = np.where(
            en_f[y], np.searchsorted(frec, y),
            np.where(en_neg[y], len(frec) + np.searchsorted(neg, y),
                     off_extra + primera))
        col_t = torch.from_numpy(col).to(dev)

        # refuerzo 2x en pares de 2 tokens consecutivos verificados de Qwen4
        if par_all is not None:
            w_fila = torch.from_numpy(np.where(par_all[b], 2.0, 1.0)).to(dev, dt)
        else:
            w_fila = torch.ones(len(b), dtype=dt, device=dev)
        w_fila = w_fila / w_fila.mean()

        # 1. Perdida de margen top-16: empuja a y dentro de los 16 mayores
        ly = todo.gather(1, col_t[:, None])[:, 0]
        otros = todo.scatter(1, col_t[:, None], float("-inf"))
        k16 = min(K, otros.shape[1])
        top16_otros = torch.topk(otros, k16, dim=1).values[:, -1]
        loss_16 = (F.softplus(top16_otros - ly + 0.5) * w_fila).mean()

        # 2. Cross-entropy (calibracion)
        loss_ce = (F.cross_entropy(todo, col_t, reduction="none") * w_fila).mean()

        # 3. Destilacion suave con las lp reales de Qwen4 sobre los 16 candidatos
        loss_kl = todo.new_tensor(0.0)
        if lp_all is not None:
            lp_b = lp_all[b].astype(np.float32 if es_gpu else np.float64)
            val = np.isfinite(lp_b)
            ok_kl = val.sum(1) >= 2
            if ok_kl.any():
                val_t = torch.from_numpy(val[ok_kl]).to(dev)
                lp_t = torch.from_numpy(np.where(val[ok_kl], lp_b[ok_kl], -1e9)).to(dev, dt)
                p_qw = torch.softmax(lp_t, dim=-1)
                lc = le_raw[ok_kl, :K].masked_fill(~val_t, float("-inf"))
                lq_c = torch.log_softmax(lc, dim=-1)
                kl_fila = -(p_qw * torch.where(val_t, lq_c, 0.0)).sum(-1)
                loss_kl = (kl_fila * w_fila[ok_kl]).mean()

        # 4. Regularizacion residual L2 (mantiene xq' cerca de xq salvo ganancia real)
        loss_reg = ((xp_d - x) ** 2).mean()

        perdida = loss_ce + 0.5 * loss_16 + 0.3 * loss_kl + 1e-3 * loss_reg
        opt.zero_grad()
        perdida.backward()
        opt.step()
        if paso >= paso_ema or (t_ema is not None and ahora >= t_ema):
            with torch.no_grad():
                if ema is None:
                    ema = capa.clonar_estado()
                else:
                    for k in ("Wv", "bv_n", "Ep_n", "Ea_n", "Wu", "lk", "ll"):
                        ema[k].mul_(ema_decay).add_(
                            getattr(capa, k).detach(), alpha=1.0 - ema_decay)
        capa.pasos_hechos = paso + 1
        if paso % 50 == 0 or paso == pasos_eff - 1:
            hist.append(round(float(perdida.detach()), 4))
    if ema is not None:
        with torch.no_grad():
            for k, v in ema.items():
                getattr(capa, k).copy_(v)
    if es_gpu:
        del qF, sF
        torch.cuda.empty_cache()
    return hist


def medir_htarget(xq: np.ndarray, sx: np.ndarray,
                  htq: np.ndarray, sht: np.ndarray) -> dict[str, np.ndarray]:
    """Alineacion directa en el espacio oculto (sin emular lm_head):
    similitud coseno y -MSE normalizado entre ``xq * sx`` y ``htq * sht``."""
    hp = np.asarray(xq, np.float32) * np.asarray(sx, np.float32)[:, None]
    ht = np.asarray(htq, np.float32) * np.asarray(sht, np.float32)[:, None]
    dot = (hp * ht).sum(axis=1, dtype=np.float64)
    np_ = np.linalg.norm(hp, axis=1).astype(np.float64)
    nt_ = np.linalg.norm(ht, axis=1).astype(np.float64)
    cos = dot / np.maximum(np_ * nt_, 1e-8)
    mse = ((hp - ht) ** 2).mean(axis=1, dtype=np.float64) / np.maximum(
        (ht ** 2).mean(axis=1, dtype=np.float64), 1e-8)
    return {"cos": cos, "neg_mse": -mse}


def entrenar_htarget(capa: Capa, pos: dict, ent: np.ndarray,
                     pasos: int, lote: int, lr: float, semilla: int,
                     hasta: float | None = None) -> list[float]:
    """Entrena ``cabeza_i8`` directo contra ``h_target`` (``htq * sht``), sin
    cargar ni emular ``lm_head``: perdida coseno + 0.15 * MSE normalizado +
    regularizacion residual, refuerzo 2x en pares consecutivos, AdamW + QAT + EMA."""
    import math

    import torch
    import torch.nn.functional as F

    dev = getattr(capa, "dev", torch.device("cpu"))
    dt = getattr(capa, "dt", torch.float64)
    rng = np.random.default_rng(semilla)
    valido = ent & (pos["sht"] > 0)
    idx = np.nonzero(valido)[0]
    if not len(idx):
        capa.pasos_hechos = 0
        return []
    pasos_eff = min(int(pasos), max(40, int(3.0 * len(idx) / max(lote, 1))))
    tramos = pos.get("tramo")
    pos_j_all = pos.get("j")
    ancla_all = pos.get("ancla")
    par_all = pos.get("par_ok")

    opt = getattr(capa, "opt", None)
    if opt is None:
        opt = capa.opt = torch.optim.AdamW(capa.grupos_opt(lr))
    lrs_base = [g["lr"] for g in capa.grupos_opt(lr)]
    paso_duro = int(0.15 * pasos_eff)
    paso_ema = int(0.60 * pasos_eff)
    t_ini = time.time()
    t_duro = None if hasta is None else t_ini + 0.15 * max(hasta - t_ini, 0.0)
    t_ema = None if hasta is None else t_ini + 0.60 * max(hasta - t_ini, 0.0)
    ema = None
    ema_decay = 0.95

    hist = []
    capa.pasos_hechos = 0
    perdida = None
    for paso in range(pasos_eff):
        ahora = time.time()
        if hasta is not None and paso and ahora >= hasta:
            if perdida is not None:
                hist.append(round(float(perdida.detach()), 4))
            break
        frac = paso / max(pasos_eff - 1, 1)
        esc_lr = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g_opt, lr0 in zip(opt.param_groups, lrs_base):
            g_opt["lr"] = lr0 * esc_lr

        b = _muestrear_balanceado(rng, idx, tramos, lote)
        x = torch.from_numpy(pos["xq"][b].astype(np.float32)).to(dev, dt)
        sx = torch.from_numpy(pos["sx"][b].astype(np.float32)).to(dev, dt)[:, None]
        ht = (torch.from_numpy(pos["htq"][b].astype(np.float32)).to(dev, dt)
              * torch.from_numpy(pos["sht"][b].astype(np.float32)).to(dev, dt)[:, None])
        pj = pos_j_all[b] if pos_j_all is not None else None
        anc = ancla_all[b] if ancla_all is not None else None

        duro = paso >= paso_duro or (t_duro is not None and ahora >= t_duro)
        xp_d = capa.adelante(x, pos_j=pj, ancla=anc, duro=duro)
        hp = xp_d * sx

        if par_all is not None:
            w_fila = torch.from_numpy(np.where(par_all[b], 2.0, 1.0)).to(dev, dt)
        else:
            w_fila = torch.ones(len(b), dtype=dt, device=dev)
        w_fila = w_fila / w_fila.mean()

        cos = F.cosine_similarity(hp, ht, dim=-1, eps=1e-8)
        loss_cos = ((1.0 - cos) * w_fila).mean()
        mse_n = ((hp - ht) ** 2).mean(dim=-1) / ht.pow(2).mean(dim=-1).clamp(min=1e-8)
        loss_mse = (mse_n * w_fila).mean()
        loss_reg = ((xp_d - x) ** 2).mean()

        perdida = loss_cos + 0.15 * loss_mse + 1e-4 * loss_reg
        opt.zero_grad()
        perdida.backward()
        opt.step()
        if paso >= paso_ema or (t_ema is not None and ahora >= t_ema):
            with torch.no_grad():
                if ema is None:
                    ema = capa.clonar_estado()
                else:
                    for k in ("Wv", "bv_n", "Ep_n", "Ea_n", "Wu", "lk", "ll"):
                        ema[k].mul_(ema_decay).add_(
                            getattr(capa, k).detach(), alpha=1.0 - ema_decay)
        capa.pasos_hechos = paso + 1
        if paso % 50 == 0 or paso == pasos_eff - 1:
            hist.append(round(float(perdida.detach()), 4))
    if ema is not None:
        with torch.no_grad():
            for k, v in ema.items():
                getattr(capa, k).copy_(v)
    return hist


def principal(a) -> int:
    import torch

    torch.set_num_threads(a.hilos)
    if a.prioridad:
        os.nice(a.prioridad)
    import candado_gpu

    raiz = pathlib.Path(a.carpeta)
    salida = pathlib.Path(a.salida) if a.salida else (
        candado_gpu.datos() / "t" / "borrador_vivo" / "cabeza_i8"
        / time.strftime("%Y%m%d-%H%M%S"))
    salida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pos, c = cargar(raiz)
    _fila(f"datos {raiz}: fragmentos {c['fragmentos']} (sin los campos de la "
          f"cabeza {c['sin_cabeza']}), filas {c['filas']}, posiciones verificadas "
          f"{c['posiciones']} (sin pedido {c['sin_pedido']}, y sin dato "
          f"{c['y_sin_dato']}) ({time.time() - t0:.0f} s)")
    if not pos:
        _fila("MAL sin posiciones con xq (la captura no es de un arranque con "
              "VLLM_Q4_VIVO_CABEZA)")
        return 2
    vers = {int(v): int(n) for v, n in zip(*np.unique(pos["cab_version"],
                                                      return_counts=True))}
    ent, ap = apartar(pos, a.apartar)
    n_ped = len(np.unique(pos["pedido"]))
    n_ap = len(np.unique(pos["pedido"][ap]))
    _fila(f"particion por tiempo: {n_ped} pedidos, apartados los {n_ap} mas "
          f"recientes enteros ({int(ap.sum())} posiciones; entrenar {int(ent.sum())}); "
          "version de la capa servida por posicion "
          + ", ".join(f"v{v} {n}" for v, n in vers.items()))
    if n_ap < 5 or ent.sum() < 1000:
        _fila("MAL pocos datos (menos de 5 pedidos apartados o de 1000 posiciones "
              "para entrenar)")
        return 2
    t1 = time.time()
    q, s = cabeza_q4(pathlib.Path(a.cabeza_dir))
    cad = Cadena(q, s)
    _fila(f"cabeza {a.cabeza_dir}: q {tuple(q.shape)} int8, s {tuple(s.shape)} "
          f"({time.time() - t1:.0f} s)")
    # apartadas para medir (a lo sumo --medir, las primeras por orden: sin azar)
    ia = np.nonzero(ap)[0][:a.medir]
    # fidelidad: en las filas servidas con la ranura 0, los 16 emulados sin capa
    # contra los capturados
    t1 = time.time()
    sin = cad.medir(pos["xq"][ia], pos["sx"][ia], pos["y"][ia], cand=pos["cand"][ia])
    v0 = pos["cab_version"][ia] == 0
    fid = float(sin["fiel_empates"][v0].mean()) if v0.any() else None
    _fila(f"fidelidad {'ok ' if fid is not None and fid >= a.fidelidad else 'MAL'} "
          + texto_fidelidad(sin, v0) + f" ({time.time() - t1:.0f} s)")
    # frecuentes: los mas emitidos en lo de entrenar
    cuenta = np.bincount(pos["y"][ent], minlength=q.shape[0])
    frec = np.sort(np.argsort(-cuenta, kind="stable")[:a.frecuentes])
    t1 = time.time()
    capa = Capa(pos["xq"][np.nonzero(ent)[0][:4096]], a.semilla)
    hist = entrenar(capa, pos, ent, q, s, frec, a.pasos, a.lote, a.lr, a.semilla)
    seg = time.time() - t1
    _fila(f"entrenamiento {a.pasos} pasos, lote {a.lote}, lr {a.lr}, subconjunto "
          f"{len(frec)} frecuentes + 16 + y por posicion; perdida cada 50 pasos "
          f"{hist}; {seg:.0f} s ({1000 * seg / max(a.pasos, 1):.0f} ms por paso)")
    p = capa.exportar()
    # lo exportado en enteros contra la pasada de entrenamiento en las apartadas
    with torch.no_grad():
        xf = capa.adelante(torch.from_numpy(pos["xq"][ia].astype(np.float64)),
                           pos_j=pos["j"][ia], ancla=pos["ancla"][ia], duro=True)
    xe = CF.emular(pos["xq"][ia], p, pos_j=pos["j"][ia], ancla=pos["ancla"][ia])
    coinc = int((xf.numpy().astype(np.int64) == xe.astype(np.int64)).sum())
    tot = int(xe.size)
    _fila(f"exportacion {'ok ' if coinc == tot else 'MAL'} la emulacion entera de "
          f"lo exportado = la pasada de entrenamiento en {coinc} de {tot} valores; "
          f"valores cambiados por la capa {int((xe != pos['xq'][ia]).sum())}")
    con = cad.medir(xe, pos["sx"][ia], pos["y"][ia])
    filas = {}
    for nombre, r in (("sin capa (DFlash2 original, ranura 0)", sin),
                      ("con la capa int8", con)):
        filas[nombre] = {"mayor_es_real": float(r["top1"].mean()),
                         "real_entre_16": float(r["en16"].mean())}
    d1 = con["top1"].astype(np.float64) - sin["top1"]
    d16 = con["en16"].astype(np.float64) - sin["en16"]

    def ic(d):
        m = float(d.mean())
        e = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        return m, m - 1.96 * e, m + 1.96 * e

    for nombre, x in filas.items():
        _fila(f"apartadas {len(ia)} posiciones de {n_ap} pedidos, {nombre}: el de "
              f"mayor puntaje es el token real {100 * x['mayor_es_real']:.2f} %, el "
              f"token real entre los 16 {100 * x['real_entre_16']:.2f} %")
    m1, m16 = ic(d1), ic(d16)
    _fila(f"diferencia con la capa menos sin capa (pareada, IC95, apartadas): "
          f"mayor = real {100 * m1[0]:+.2f} [{100 * m1[1]:+.2f}, {100 * m1[2]:+.2f}] "
          f"puntos; real entre los 16 {100 * m16[0]:+.2f} [{100 * m16[1]:+.2f}, "
          f"{100 * m16[2]:+.2f}] puntos")
    version = int(time.time())
    ruta = salida / f"cabeza_v{version}.safetensors"
    sha = CF.escribir_pesos(ruta, p, version, {"captura": str(raiz),
                                               "pasos": a.pasos, "lote": a.lote})
    _fila(f"pesos {ruta} (version {version}, crc32 {CF.crc32(p)}, sha256 "
          f"{sha[:12]}): lanzar_q4.py herramienta vivo_engine --fondo -- cabeza "
          f"--archivo {ruta} --usar")
    (salida / "cabeza_i8.json").write_text(json.dumps({
        "carpeta": str(raiz), "cuentas": c, "versiones": vers,
        "pedidos": n_ped, "pedidos_apartados": n_ap, "medidas": len(ia),
        "fidelidad": fid, "filas": filas, "dif_mayor_real": m1, "dif_en_16": m16,
        "perdida": hist, "segundos_entrenar": round(seg, 1),
        "exportacion_coincide": [coinc, tot], "pesos": str(ruta),
        "version": version, "frecuentes": len(frec)}, indent=1))
    _fila(f"fin: {salida / 'cabeza_i8.json'} ({time.time() - t0:.0f} s)")
    return 0 if coinc == tot and fid is not None and fid >= a.fidelidad else 1


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("carpeta", help="captura de un arranque con VLLM_Q4_VIVO_CABEZA")
    ap.add_argument("--cabeza-dir", default=f"{MODELO}/cabeza",
                    help="carpeta de lm_head_int8rg.safetensors")
    ap.add_argument("--apartar", type=float, default=0.2)
    ap.add_argument("--medir", type=int, default=4000,
                    help="posiciones apartadas medidas con el vocabulario entero")
    ap.add_argument("--frecuentes", type=int, default=4096)
    ap.add_argument("--pasos", type=int, default=650)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--fidelidad", type=float, default=0.99,
                    help="minimo de posiciones con los 16 emulados = los capturados")
    ap.add_argument("--salida", default="")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--prioridad", type=int, default=10)
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(principal(argumentos()))
