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
    ser el de otro arbol y no se arrastra el paquete entero."""
    import importlib.util

    ruta = RAIZ_REPO / "vllm" / "idiotsavant" / "vivo" / f"{nombre}.py"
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
    return {
        "xq": np.asarray(fr["xq"][r, j], np.int8),
        "sx": np.asarray(fr["sx"][r, j], np.float32),
        "y": y[r, j], "cand": fr["cand"][r, j].astype(np.int64),
        "pedido": m["pedido"][r].astype(np.int64),
        "orden": int(d.name) * 100_000 + r.astype(np.int64),
        "j": j.astype(np.int64),
        "cab_version": np.asarray(fr["cab_version"][r], np.int64)}


def juntar(partes: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}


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
    """(q int8 [V, HS], s fp32 [V]) de ``lm_head_int8rg.safetensors`` (torch)."""
    from safetensors import safe_open

    with safe_open(str(carpeta / "lm_head_int8rg.safetensors"), "pt") as f:
        q, s = f.get_tensor("q"), f.get_tensor("s")
    if q.dim() != 2 or q.shape[1] != HS or s.shape != (q.shape[0],):
        raise SystemExit(f"lm_head_int8rg: q {tuple(q.shape)} s {tuple(s.shape)}")
    return q, s.float()


# --- la cadena exacta (vocabulario entero) ------------------------------------------


class Cadena:
    """Los logits bf16 de SK-56 en la CPU, bit a bit: el entero como dos productos
    fp32 de 1024 columnas (cada uno exacto: |acc| <= 127^2 * 1024 < 2^24) sumados
    en float64, a fp32 al par, por ``sx`` y por ``s`` en fp32 y a bf16 al par."""

    def __init__(self, q, s) -> None:
        import torch

        self.qa = q[:, :HS // 2].float().t().contiguous()
        self.qb = q[:, HS // 2:].float().t().contiguous()
        self.s = s.float()
        self.torch = torch

    def logits(self, xq: np.ndarray, sx: np.ndarray):
        torch = self.torch
        x = torch.from_numpy(np.asarray(xq, np.float32))
        acc = (x[:, :HS // 2] @ self.qa).double() + (x[:, HS // 2:] @ self.qb).double()
        f = acc.float() * torch.from_numpy(np.asarray(sx, np.float32))[:, None]
        return (f * self.s[None, :]).to(torch.bfloat16)

    def medir(self, xq, sx, y, lote: int = 256, cand=None) -> dict:
        """«el mayor es y» y «y entre los 16» (y, por fila, los 16), log q'(y) con
        el softmax del vocabulario entero (temperatura 1) y, con ``cand`` (los 16
        capturados), la fidelidad: ``fiel`` los 16 iguales como conjunto y
        ``fiel_empates`` iguales salvo empates en el 16.o (todo capturado tiene
        logit >= el 16.o emulado y todo emulado por encima del 16.o fue capturado:
        con logits bf16 el 16.o y el 17.o empatan seguido y el engine desempata con
        el top-k de cada rango y el de los 32 juntados, que no se emula)."""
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
    """Pesos de entrenamiento (unidades enteras para V y U; log de las escalas)."""

    def __init__(self, x0: np.ndarray, semilla: int) -> None:
        import torch

        self.torch = torch
        g = torch.Generator().manual_seed(semilla)
        dt = torch.float64
        self.Wv = (torch.randn(R, HS, generator=g, dtype=dt) * 30).requires_grad_()
        self.bv = torch.zeros(R, dtype=dt, requires_grad=True)
        self.Wu = torch.zeros(HS, R, dtype=dt, requires_grad=True)
        with torch.no_grad():
            a = torch.from_numpy(np.asarray(x0, np.float64)) @ _q127(self.Wv).t()
            esc = a.clamp(min=0).std(0).clamp(min=1.0)
        # z tipico ~ 40 de 127; e ~ d / 256 al empezar
        self.lk = (torch.log(40.0 / esc)).requires_grad_()
        self.ll = torch.full((HS,), float(np.log(1 / 256)), dtype=dt,
                             requires_grad=True)

    def parametros(self):
        return [self.Wv, self.bv, self.Wu, self.lk, self.ll]

    def _escalas(self):
        """kappa y lambda ya cuantizados a m / 2^s (paso directo)."""
        torch = self.torch
        k = torch.exp(self.lk)
        lam = torch.exp(self.ll)
        mk, sk = _mult_corr(k.detach().numpy())
        ml, sl = _mult_corr(lam.detach().numpy())
        kq = torch.from_numpy(mk / np.exp2(sk))
        lq = torch.from_numpy(ml / np.exp2(sl))
        # el valor es exactamente m / 2^s; el gradiente, el de k y lambda
        return kq + (k - k.detach()), lq + (lam - lam.detach())

    def adelante(self, x):
        """xq' (float64, valores enteros) de x (float64 [B, HS], enteros)."""
        torch = self.torch
        kq, lq = self._escalas()
        a = x @ _q127(self.Wv).t() + _ste_round(self.bv)
        z = torch.clamp(_ste_round(torch.clamp(a, min=0) * kq), max=127)
        d = z @ _q127(self.Wu).t()
        e = _ste_round(d * lq)
        return torch.clamp(x + e, -127, 127)

    def exportar(self) -> dict[str, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            mk, sk = _mult_corr(torch.exp(self.lk).numpy())
            ml, sl = _mult_corr(torch.exp(self.ll).numpy())
            p = {"V": _q127(self.Wv).numpy().astype(np.int8),
                 "b": np.clip(np.floor(self.bv.numpy() + 0.5), -CF.B_MAX + 1,
                              CF.B_MAX - 1).astype(np.int32),
                 "mv": mk.astype(np.int32), "sv": sk.astype(np.int32),
                 "U": _q127(self.Wu).numpy().astype(np.int8),
                 "mu": ml.astype(np.int32), "su": sl.astype(np.int32)}
        CF.validar_pesos(p)
        return p


def _q127(w):
    import torch

    return _ste_round(torch.clamp(w, -127, 127))


def entrenar(capa: Capa, pos: dict, ent: np.ndarray, q, s, frec: np.ndarray,
             pasos: int, lote: int, lr: float, semilla: int,
             hasta: float | None = None, qf=None) -> list[float]:
    """Adam sobre la entropia cruzada contra y en {frecuentes} U {16} U {y}. El
    estado de Adam queda en ``capa.opt`` (el modo en vivo sigue entrenando la misma
    candidata vuelta a vuelta); ``hasta`` (``time.time()``) corta antes de los
    ``pasos``; ``capa.pasos_hechos`` dice cuantos se hicieron. ``qf``: ``q`` en
    float32 ya convertido (se reusa entre vueltas)."""
    import torch

    rng = np.random.default_rng(semilla)
    idx = np.nonzero(ent)[0]
    qf = q.float() if qf is None else qf
    qF = qf[torch.from_numpy(frec)].t().contiguous()           # [HS, NF]
    sF = s[torch.from_numpy(frec)]
    en_f = np.zeros(q.shape[0], bool)
    en_f[frec] = True
    opt = getattr(capa, "opt", None)
    if opt is None:
        opt = capa.opt = torch.optim.Adam(capa.parametros(), lr=lr)
    hist = []
    capa.pasos_hechos = 0
    for paso in range(pasos):
        if hasta is not None and paso and time.time() >= hasta:
            hist.append(round(float(perdida), 4))
            break
        b = rng.choice(idx, size=min(lote, len(idx)), replace=False)
        x = torch.from_numpy(pos["xq"][b].astype(np.float64))
        sx = torch.from_numpy(pos["sx"][b].astype(np.float64))[:, None]
        y = pos["y"][b]
        extra = np.concatenate([pos["cand"][b], y[:, None]], 1)     # [B, K + 1]
        xp = capa.adelante(x).float()
        lf = (xp @ qF).double() * sx * sF.double()[None, :]          # [B, NF]
        qe = qf[torch.from_numpy(extra)]                               # [B, K+1, HS]
        le = torch.einsum("bh,bkh->bk", xp, qe).double() * sx * s[
            torch.from_numpy(extra)].double()
        # las de extra que ya estan en frecuentes, o repetidas en la fila, no
        # cuentan dos veces
        dup = en_f[extra]
        rep = np.zeros_like(dup)
        for c in range(1, extra.shape[1]):
            rep[:, c] = (extra[:, :c] == extra[:, c:c + 1]).any(1)
        le = le.masked_fill(torch.from_numpy(dup | rep), float("-inf"))
        todo = torch.cat([lf, le], 1)
        # y: su columna en frecuentes si esta; si no, su primera aparicion en extra
        # (un candidato o la ultima columna, que es y)
        primera = (extra == y[:, None]).argmax(1)
        col = np.where(en_f[y], np.searchsorted(frec, y), len(frec) + primera)
        perdida = torch.nn.functional.cross_entropy(todo, torch.from_numpy(col))
        opt.zero_grad()
        perdida.backward()
        opt.step()
        capa.pasos_hechos = paso + 1
        if paso % 50 == 0 or paso == pasos - 1:
            hist.append(round(float(perdida), 4))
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
        xf = capa.adelante(torch.from_numpy(pos["xq"][ia].astype(np.float64)))
    xe = CF.emular(pos["xq"][ia], p)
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
    ap.add_argument("--frecuentes", type=int, default=8192)
    ap.add_argument("--pasos", type=int, default=400)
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
