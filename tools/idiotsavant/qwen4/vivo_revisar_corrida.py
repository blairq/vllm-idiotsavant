"""Revision de una corrida del borrador vivo (formato de la seccion 4 de
BORRADOR_VIVO.md), en CPU, sin tocarla.

    lanzar_q4.py herramienta vivo_revisar_corrida --fondo -- CORRIDA [--max-filas N]
        [--recuperar]

Con ``--recuperar`` (unica opcion que escribe) cada ``.parcial`` de un corte abrupto se
cierra antes con ``captura.recuperar_parcial``.

Las formas y dtypes esperados estan escritos aca, desde el contrato, y no se toman del
codigo del servidor (asi la revision prueba el codigo contra el contrato). Filas:

* ``ficha``: ``ficha.json`` legible, formato 1, capturas con inicio y fin.
* ``frag NNNNNN``: por fragmento cerrado, cada arreglo con la forma y el dtype del
  contrato y la misma primera dimension; los ``.parcial`` se cuentan aparte (con las
  filas que dice su cabecera).
* ``union``: ``borr[:, :n_acept] == emit[:, :n_acept]`` en todas las filas (lo
  aceptado es lo propuesto) y ``n_acept = min(n_emit - 1, n_prop)``.
* ``objetivo``: el token emitido en cada posicion verificada esta entre los 16 de
  ``obj_ids`` de esa fila (por ciento; ok desde ``--min-obj``).
* ``tramo``: en filas seguidas de un mismo pedido (indice >= 0), el tramo de la
  siguiente es la transicion del de la anterior con sus tokens emitidos
  (``</think>`` -> respuesta, ``<tool_call>`` -> herramienta, ``</tool_call>`` ->
  respuesta, ``<think>`` -> pensamiento).
* ``h5``: los bits bf16 decodificados son finitos y de magnitud razonable.
* ``contador``: la suma de ``n_acept`` y las filas contra el delta de
  ``aceptados`` y ``pasos`` en ``serie/`` durante cada captura, con los descartes.
* ``bytes``: bytes por fila en disco (y de ``fc`` por fila de nivel 2).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

# P (posiciones del borrador) sale de ficha.json, de 1 a P_MAX; K y H son fijos.
P_MAX, K, H = 16, 16, 2048


def contrato(p: int) -> dict:
    nv = p + 1
    return {
        "h5": ((p, H), "<i2"), "cand": ((p, K), "<i4"), "unario": ((p, K), "<f2"),
        "pares": ((p, K, K), "<f2"), "punt": ((p, K), "<f4"), "borr": ((p,), "<i4"),
        # A2: lo que leen las penalizaciones del recorrido por candidato
        "pen_prompt": ((p, K), "|u1"), "pen_cuenta": ((p, K), "<i2"),
        "emit": ((nv,), "<i4"), "obj_ids": ((nv, K), "<i4"),
        "obj_logits": ((nv, K), "<f4"),
    }


def opcionales(p: int) -> dict:
    """Del muestreo por rechazo (logits procesados); faltan en capturas anteriores."""
    return {"obj_lse": ((p + 1,), "<f4"), "obj_emit": ((p + 1,), "<f4"),
            "obj_cand_lp": ((p, K), "<f4"), "bor_lse": ((p,), "<f4"),
            "rch_c": ((p,), "<f4"), "rch_r": ((p,), "<f4"), "rch_u": ((p,), "<f4")}


def opcionales_minp(p: int) -> dict:
    """Multiplicador del min_p del borrador por fila; falta en capturas anteriores."""
    return {"minp_m": ((p,), "<f4")}


def opcionales_memoria(p: int) -> dict:
    """Memoria corta del borrador (solo con VLLM_Q4_VIVO_MEMORIA_N): w sumado a cada
    candidato y, en capturas anteriores al cambio de costo, el 16.o valor sin
    empujon de cada posicion (``mem_umbral``, opcional)."""
    return {"mem_beta": ((p, K), "<f4"), "mem_umbral": ((p,), "<f4")}


def revisar_memoria(mb: np.ndarray, mu: np.ndarray | None, un: np.ndarray,
                    grupo: np.ndarray, npr: np.ndarray) -> dict[str, int]:
    """``mem_beta`` [N, P, K], ``mem_umbral`` [N, P] (o None) y ``unario`` [N, P, K]
    (el puntaje con el empujon ya sumado) en las posiciones propuestas. El empujon
    solo sube valores, asi que los 16 elegidos con empujon valen >= el 16.o sin
    empujon: ``unario`` >= ``mem_umbral`` en todos los candidatos (con w > 0 o sin
    el). Ademas w finito en [0, 8], umbral finito, y el grupo de control (1) con w
    todo 0. Informa candidatos con w > 0 y los que entraron por el empujon (unario -
    w < umbral; aproximado: el empujon se sumo sobre el logit bf16). Sin umbral, la
    cota del motor: unario - w < el 16.o unario (con empujon)."""
    p = mb.shape[1]
    pos = np.arange(p)[None, :] < np.asarray(npr)[:, None]
    ctl = np.asarray(grupo) == 1
    un = un.astype(np.float32)
    mb_mal = (~np.isfinite(mb) | (mb < 0) | (mb > 8)).any(axis=2)
    if mu is None:
        mu_mal = np.zeros_like(pos)
        debajo = np.zeros_like(un, bool)
        ref = un[..., -1]
    else:
        mu_mal = ~np.isfinite(mu)
        debajo = (un < mu[..., None]) & pos[..., None]
        ref = mu
    con_w = (mb > 0) & pos[..., None]
    with np.errstate(invalid="ignore"):
        entro = con_w & (un - mb < ref[..., None])
    return {"pos": int(pos.sum()),
            "fuera": int(((mb_mal | mu_mal) & pos).sum()),
            "debajo": int(debajo.sum()),
            "con_w": int(con_w.sum()),
            "entro": int(entro.sum()),
            "control_w": int((con_w & ctl[:, None, None]).sum()),
            "filas_control": int((ctl & (np.asarray(npr) > 0)).sum())}


def regla_rechazo(lse: np.ndarray, emi: np.ndarray, clp: np.ndarray,
                  verif: np.ndarray, greedy: np.ndarray,
                  n_prop: np.ndarray) -> dict[str, int]:
    """Regla de ``obj_lse``/``obj_emit``/``obj_cand_lp`` por fila, separando las
    filas greedy (temp 0: el rechazo no calcula lse ni q en las posiciones con
    borrador; solo la fila extra trae lse). En las emitidas: lse y logit finitos y
    logit <= lse; fuera de lo emitido, logit NaN; ``obj_cand_lp`` <= 0 donde es
    finita. Filas enteras en NaN: la verificacion no paso por el rechazo (``sin``).
    Devuelve posiciones y fuera de regla de las filas con sorteo y de las greedy,
    filas greedy, ``sin`` y filas con borrador verificado y ``obj_cand_lp`` todo
    en NaN (con sorteo y greedy)."""
    greedy = np.asarray(greedy, bool)
    sin = np.isnan(lse).all(axis=1)
    v = verif & ~sin[:, None]
    bien = np.isfinite(lse) & np.isfinite(emi) & (emi <= lse + 1e-3)
    mal = ((v & ~bien) | (~verif & ~sin[:, None] & ~np.isnan(emi))).sum(axis=1)
    mal = mal + (np.nan_to_num(clp, nan=-1.0) > 1e-4).sum(axis=(1, 2))
    pos = v.sum(axis=1)
    lp_nan = np.isnan(clp).all(axis=(1, 2)) & ~sin & (np.asarray(n_prop) > 0)
    s, g = ~greedy, greedy
    return {"pos": int(pos[s].sum()), "mal": int(mal[s].sum()),
            "pos_greedy": int(pos[g].sum()), "mal_greedy": int(mal[g].sum()),
            "filas_greedy": int((g & ~sin).sum()), "sin": int(sin.sum()),
            "lp_nan": int((lp_nan & s).sum()), "lp_nan_greedy": int((lp_nan & g).sum())}


def revisar_minp(mm: np.ndarray, grupo: np.ndarray) -> tuple[int, int, int]:
    """Filas de ``minp_m`` [N, P]: fuera de [1, 16] o no finitas, con algun
    multiplicador != 1, y de esas las del grupo de control (1; van 0)."""
    mal = int((~np.isfinite(mm) | (mm < 1) | (mm > 16)).any(axis=1).sum())
    no1 = (mm != 1).any(axis=1)
    return mal, int(no1.sum()), int((no1 & (np.asarray(grupo) == 1)).sum())


def aceptados_block(c: np.ndarray, r_res: np.ndarray, u: np.ndarray,
                    n_prop: np.ndarray) -> np.ndarray:
    """Aceptados por fila con la regla ``block`` de ``_rejection_kernel``, en float32
    como el kernel: L = el mayor i + 1 con u_i <= h_i; h_i = R / (R + 1 - r) con
    r = exp(c_i) (1 si el denominador no es positivo, 0 si R o r es NaN) y en el
    ultimo paso h = r."""
    n, p = c.shape
    L = np.zeros(n, np.int64)
    uno = np.float32(1)
    for i in range(p):
        r = np.exp(c[:, i].astype(np.float32))
        R = r_res[:, i].astype(np.float32)
        den = R + uno - r
        with np.errstate(all="ignore"):
            medio = np.where(~np.isnan(R) & ~np.isnan(r),
                             np.where(den > 0, R / den, uno), np.float32(0))
        h = np.where(i == n_prop - 1, np.where(np.isnan(r), np.float32(0), r), medio)
        L = np.where((i < n_prop) & (u[:, i].astype(np.float32) <= h), i + 1, L)
    return L


def candidatos_repetidos(cand: np.ndarray, n_prop: np.ndarray) -> np.ndarray:
    """[N] bool: alguna posicion verificada con ids repetidos entre los 16."""
    s = np.sort(cand, axis=-1)
    rep = (np.diff(s, axis=-1) == 0).any(axis=-1)
    return (rep & (np.arange(cand.shape[1])[None, :] < n_prop[:, None])).any(axis=1)


def meta_contrato(p: int) -> list:
    return [("t_ns", "<i8", ()), ("paso", "<i8", ()), ("pedido", "<i4", ()),
            ("tramo", "|u1", ()), ("grupo", "|u1", ()), ("ranura", "|u1", ()),
            ("alfa", "<f4", ()), ("tau", "<f4", (p,)), ("temp", "<f4", ()),
            ("top_k", "<i4", ()), ("top_p", "<f4", ()), ("min_p", "<f4", ()),
            ("rep", "<f4", ()), ("frec", "<f4", ()), ("pres", "<f4", ()),
            ("n_prop", "|u1", ()), ("n_acept", "|u1", ()), ("n_emit", "|u1", ())]
FC = {"fc": ((H,), "<i2"), "fc_idx": ((2,), "<i8")}
DESTINO = {248069: 1, 248058: 2, 248059: 1, 248068: 0}
TRAMOS = ("pensamiento", "respuesta", "herramienta")
# filas que el escritor recibio y no llegaron al disco
ESCRITOR = ("cola", "disco", "error")


def fila(texto: str) -> None:
    print(f"fila {texto}", flush=True)


def bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def transicion(tramo: int, toks) -> int:
    for t in toks:
        tramo = DESTINO.get(int(t), tramo)
    return tramo


def leer_fragmento(carpeta: pathlib.Path, p: int) -> tuple[dict, list[str]]:
    malos, a = [], {}
    for ruta in sorted(carpeta.glob("*.npy")):
        a[ruta.stem] = np.load(ruta, mmap_mode="r")
    m = a.get("meta")
    if m is None:
        return a, ["sin meta.npy"]
    esperado = np.dtype([(n, d, f) if f else (n, d) for n, d, f in meta_contrato(p)])
    if m.dtype != esperado:
        malos.append(f"meta dtype {m.dtype.descr}")
    n = m.shape[0]
    CONTRATO = contrato(p)
    for k, (forma, dt) in CONTRATO.items():
        x = a.get(k)
        if x is None:
            malos.append(f"falta {k}")
        elif x.shape != (n, *forma) or x.dtype != np.dtype(dt):
            malos.append(f"{k} {x.shape} {x.dtype} (va {(n, *forma)} {dt})")
    OPC = opcionales(p)
    if (OPC.keys() & a.keys()) and not OPC.keys() <= a.keys():
        malos.append(f"de {sorted(OPC)} falta uno")
    MEM = opcionales_memoria(p)
    if "mem_umbral" in a and "mem_beta" not in a:
        malos.append("mem_umbral sin mem_beta")
    OPC = {**OPC, **opcionales_minp(p), **MEM}
    for k, (forma, dt) in OPC.items():
        x = a.get(k)
        if x is not None and (x.shape != (n, *forma) or x.dtype != np.dtype(dt)):
            malos.append(f"{k} {x.shape} {x.dtype} (va {(n, *forma)} {dt})")
    if "fc" in a or "fc_idx" in a:
        mfc = a.get("fc", np.empty((0, H))).shape[0]
        for k, (forma, dt) in FC.items():
            x = a.get(k)
            if x is None or x.shape != (mfc, *forma) or x.dtype != np.dtype(dt):
                malos.append(f"{k} {None if x is None else (x.shape, x.dtype)} "
                             f"(va {(mfc, *forma)} {dt})")
    sobran = set(a) - set(CONTRATO) - set(OPC) - set(FC) - {"meta"}
    if sobran:
        malos.append(f"sobran {sorted(sobran)}")
    return a, malos


def serie(corrida: pathlib.Path) -> list[dict]:
    filas = []
    for ruta in sorted((corrida / "serie").glob("*.jsonl")):
        for linea in ruta.read_text().splitlines():
            if linea.strip():
                filas.append(json.loads(linea))
    return filas


def en(filas: list[dict], t: float, clave_: str) -> float:
    """El valor acumulado de ``clave_`` en la ultima fila de la serie hasta ``t``."""
    v = 0.0
    for f in filas:
        if f["t"] > t:
            break
        v = sum(x for k, x in f["valores"].items()
                if k == clave_ or k.startswith(clave_ + "{"))
    return v


def contador_ficha(filas: int, acept: int, cuentas: list[dict],
                   d_escritor: float) -> tuple[bool, str]:
    """Igualdad exacta con las cuentas por captura de ``ficha.json`` (el worker las
    cierra pedido por pedido con lo que conto el planificador, sin ventana de
    tiempo): cada paso contado con la captura prendida es una fila puesta al
    escritor, una fila perdida al parar (``retenida``) o una verificacion sin
    propuesta (``sin_propuesta``); las filas en disco son las puestas menos lo que
    perdio el escritor (``ESCRITOR``), y sin esas perdidas la suma de ``n_acept`` es
    la de las puestas. ``desalineadas`` (cuenta corrida por anillo) es MAL."""
    s = {k: sum(int(c.get(k, 0)) for c in cuentas)
         for k in ("pasos", "aceptados", "filas", "acept_filas", "retenida",
                   "sin_propuesta", "acept_sin_propuesta", "desalineadas")}
    ok = (s["pasos"] == s["filas"] + s["retenida"] + s["sin_propuesta"]
          and s["desalineadas"] == 0
          and filas + d_escritor == s["filas"]
          and (d_escritor > 0 or acept == s["acept_filas"]))
    texto = (f"filas {filas} (+ {d_escritor:.0f} perdidas del escritor) de "
             f"{s['filas']} puestas; pasos contados con la captura {s['pasos']} = "
             f"filas {s['filas']} + retenida {s['retenida']} + sin_propuesta "
             f"{s['sin_propuesta']}; n_acept {acept} de {s['acept_filas']} (aceptados "
             f"{s['aceptados']}, {s['acept_sin_propuesta']} sin propuesta); "
             f"desalineadas {s['desalineadas']}")
    return ok, texto


def cruce_por_pedido(ruta: pathlib.Path, caps: list,
                     filas_por_pedido: dict[int, tuple[int, int]]) -> list[str]:
    """Filas y ``n_acept`` de la captura por clase de pedido, contra
    ``pedidos.jsonl``: ``api`` (con indice, de /v1/chat/completions), ``sin indice``
    (-1: chequeos de salud y lo que no entra por chat) y ``otros`` (indice que no esta
    en ``pedidos.jsonl``). Cuenta los pedidos de cada clase que tocaron alguna
    ventana de captura y cuantos de esos tienen filas (los ``sin indice`` van todos
    juntos con -1, asi que solo se sabe si hay filas con -1). Informativa."""
    pedidos = []
    if ruta.is_file():
        for linea in ruta.read_text().splitlines():
            try:
                pedidos.append(json.loads(linea))
            except ValueError:
                continue

    def en_captura(x: dict) -> bool:
        e, f = x.get("entrada") or 0, x.get("fin") or 0
        return any(e <= (cp["fin"] or f) and f >= cp["inicio"] for cp in caps)

    tocan = [x for x in pedidos if en_captura(x)]
    api = [x for x in tocan if x.get("indice", -1) >= 0]
    salud = [x for x in tocan if x.get("indice", -1) < 0]
    con_filas = [x for x in api if filas_por_pedido.get(x["indice"], (0, 0))[0]]
    indices = {x.get("indice") for x in pedidos}
    otros = {i: v for i, v in filas_por_pedido.items() if i >= 0 and i not in indices}
    f_api = sum(filas_por_pedido.get(x["indice"], (0, 0))[0] for x in api)
    a_api = sum(filas_por_pedido.get(x["indice"], (0, 0))[1] for x in api)
    f_m1, a_m1 = filas_por_pedido.get(-1, (0, 0))
    sin = sorted(x["indice"] for x in api if x not in con_filas)
    return [
        f"pedidos api: {len(api)} tocaron la captura, {len(con_filas)} con filas; "
        f"{f_api} filas, {a_api} n_acept" + (f"; sin filas {sin[:10]}" if sin else ""),
        f"pedidos sin indice (salud y otros): {len(salud)} tocaron la captura ("
        + ", ".join(sorted({f"{x.get('tokens_prompt')}+{x.get('tokens_salida')} "
                            f"{x.get('motivo')}" for x in salud}))
        + f"); filas con pedido -1: {f_m1}, n_acept {a_m1}",
        f"pedidos otros (indice fuera de pedidos.jsonl): "
        f"{sum(v[0] for v in otros.values())} filas en {len(otros)} indices",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corrida", type=pathlib.Path)
    ap.add_argument("--max-filas", type=int, default=200_000,
                    help="filas que se leen por fragmento para las revisiones")
    ap.add_argument("--min-obj", type=float, default=95.0)
    ap.add_argument("--recuperar", action="store_true",
                    help="cierra cada .parcial con captura.recuperar_parcial (recorta "
                         "a filas completas y lo renombra) antes de revisar")
    a = ap.parse_args()
    c = a.corrida
    bien = True
    try:
        ficha = json.loads((c / "ficha.json").read_text())
        P = ficha.get("posiciones")
        ok = (ficha.get("formato") == 1 and ficha.get("oculto") == H
              and isinstance(P, int) and 1 <= P <= P_MAX
              and ficha.get("candidatos") == K)
        caps = ficha.get("capturas", [])
        fila(f"ficha {'ok ' if ok else 'MAL'} formato {ficha.get('formato')}, "
             f"commit {ficha.get('commit')} {ficha.get('rama')}, oculto "
             f"{ficha.get('oculto')}, posiciones {P}, candidatos "
             f"{ficha.get('candidatos')}, capturas "
             + "; ".join(f"nivel {x['nivel']} {x['inicio']:.0f}-"
                         f"{x['fin'] or 0:.0f}" for x in caps))
        bien &= ok
    except (OSError, ValueError, KeyError) as e:
        fila(f"ficha MAL {type(e).__name__}: {e}")
        raise SystemExit(1) from None
    if not ok:
        raise SystemExit(1)
    NV = P + 1
    base = c / "pasos"
    frags = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    if a.recuperar:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
        from vllm.idiotsavant.vivo import captura
        for p in [p for p in frags if p.name.endswith(".parcial")]:
            final = captura.recuperar_parcial(p)
            n = np.load(final / "meta.npy", mmap_mode="r").shape[0]
            fila(f"recuperado {p.name} -> {final.name}: {n} filas completas")
        frags = sorted(p for p in base.iterdir() if p.is_dir())
    cerrados = [p for p in frags if not p.name.endswith(".parcial")]
    parciales = [p for p in frags if p.name.endswith(".parcial")]
    for p in parciales:
        try:
            m = np.load(p / "meta.npy", mmap_mode="r")
            fila(f"parcial {p.name}: cabecera con {m.shape[0]} filas")
        except (OSError, ValueError) as e:
            fila(f"parcial {p.name}: ilegible ({type(e).__name__}: {e})")
    nums = [int(p.name.split(".")[0]) for p in frags]
    ok = len(nums) == len(set(nums))
    bien &= ok
    fila(f"fragmentos {'ok ' if ok else 'MAL'} {len(cerrados)} cerrados, "
         f"{len(parciales)} parciales, numeros {nums[:3]}...{nums[-3:]}")
    total = dict(filas=0, acept=0, pos_obj=0, pos_en_obj=0, union_mal=0,
                 nacept_mal=0, pares_tramo=0, tramo_mal=0, fc=0, bytes=0,
                 bytes_fc=0, con_transicion=0, rech_frag=0, rech_pos=0,
                 rech_mal=0, rech_sin=0, rech_lp_nan=0, rech_q=0, blk_filas=0,
                 blk_mal=0, cand_rep=0, dq_sin_rep=0.0, dq_con_rep=0.0,
                 blk_greedy=0, blk_sin_c=0, blk_menos_inf=0, blk_sin_borr=0,
                 rech_pos_greedy=0, rech_mal_greedy=0, rech_filas_greedy=0,
                 rech_lp_nan_greedy=0,
                 minp_frag=0, minp_filas=0, minp_mal=0, minp_no1=0,
                 minp_control_no1=0, mem_frag=0, mem_pos=0, mem_fuera=0,
                 mem_debajo=0, mem_con_w=0, mem_entro=0, mem_control_w=0,
                 mem_filas_control=0)
    por_tramo = np.zeros(3, np.int64)
    filas_por_pedido: dict[int, tuple[int, int]] = {}
    h5_abs, h5_max, h5_nofin = [], 0.0, 0
    for p in cerrados:
        arr, malos = leer_fragmento(p, P)
        n = arr["meta"].shape[0] if "meta" in arr else 0
        fila(f"frag {p.name} {'ok ' if not malos else 'MAL'} {n} filas"
             + (f", fc {arr['fc'].shape[0]}" if "fc" in arr else "")
             + (f": {'; '.join(malos)}" if malos else ""))
        bien &= not malos
        if malos or n == 0:
            continue
        for ruta in p.glob("*.npy"):
            b = ruta.stat().st_size
            total["bytes_fc" if ruta.stem.startswith("fc") else "bytes"] += b
        total["fc"] += arr["fc"].shape[0] if "fc" in arr else 0
        ped = np.asarray(arr["meta"]["pedido"])
        acp = np.asarray(arr["meta"]["n_acept"]).astype(np.int64)
        for idx in np.unique(ped):
            sel = ped == idx
            f0, a0 = filas_por_pedido.get(int(idx), (0, 0))
            filas_por_pedido[int(idx)] = (f0 + int(sel.sum()), a0 + int(acp[sel].sum()))
        k = min(n, a.max_filas)
        m = np.asarray(arr["meta"][:k])
        borr = np.asarray(arr["borr"][:k])
        emit = np.asarray(arr["emit"][:k])
        oid = np.asarray(arr["obj_ids"][:k])
        total["filas"] += n
        total["acept"] += int(np.asarray(arr["meta"]["n_acept"]).sum())
        na, ne, npr = (m["n_acept"].astype(int), m["n_emit"].astype(int),
                       m["n_prop"].astype(int))
        total["nacept_mal"] += int((na != np.clip(np.minimum(ne - 1, npr), 0,
                                                  None)).sum())
        cols = np.arange(P)[None, :]
        dentro = cols < na[:, None]
        total["union_mal"] += int(((borr != emit[:, :P]) & dentro).sum())
        verif = np.arange(NV)[None, :] < ne[:, None]
        en_obj = (oid == emit[:, :, None]).any(axis=2)
        total["pos_obj"] += int(verif.sum())
        total["pos_en_obj"] += int((en_obj & verif).sum())
        if "obj_lse" in arr:
            # emitidas: lse y logit finitos, logit <= lse; el resto, logit NaN.
            # Filas enteras en NaN: la verificacion no paso por el rechazo.
            lse = np.asarray(arr["obj_lse"][:k])
            emi = np.asarray(arr["obj_emit"][:k])
            clp = np.asarray(arr["obj_cand_lp"][:k])
            sin = np.isnan(lse).all(axis=1)
            r_ = regla_rechazo(lse, emi, clp, verif, m["temp"] == 0, npr)
            total["rech_frag"] += 1
            for c_, v_ in r_.items():
                total[f"rech_{c_}"] += v_
            con_borr = ~sin & (npr > 0)
            qlse = np.asarray(arr["bor_lse"][:k])
            total["rech_q"] += int(np.isfinite(qlse[:, 0][con_borr]).sum())
            # regla block con c, R y u del kernel contra n_acept (filas con c: no
            # greedy)
            rc = np.asarray(arr["rch_c"][:k])
            # c = -inf es valido (p = 0 en el token del borrador); NaN, no hay c
            con_c = con_borr & ~np.isnan(rc[:, 0])
            greedy = m["temp"] == 0
            total["blk_greedy"] += int((con_borr & ~con_c & greedy).sum())
            total["blk_sin_c"] += int((con_borr & ~con_c & ~greedy).sum())
            total["blk_menos_inf"] += int((con_c & np.isneginf(rc[:, 0])).sum())
            total["blk_sin_borr"] += int((~sin & (npr == 0)).sum())
            acep = aceptados_block(rc, np.asarray(arr["rch_r"][:k]),
                                   np.asarray(arr["rch_u"][:k]), npr)
            total["blk_filas"] += int(con_c.sum())
            total["blk_mal"] += int((con_c & (acep != na)).sum())
            # ids repetidos en cand y |bor_lse - lse(punt / T)| en lo verificado
            cnd = np.asarray(arr["cand"][:k])
            rep = candidatos_repetidos(cnd, npr)
            total["cand_rep"] += int((rep & con_borr).sum())
            T = m["temp"].astype(np.float64)
            pt = np.asarray(arr["punt"][:k]).astype(np.float64)
            with np.errstate(all="ignore"):
                z = pt / np.where(T > 0, T, np.nan)[:, None, None]
                mx = np.max(z, axis=-1, keepdims=True)
                lse_pt = (mx[..., 0] + np.log(np.exp(z - mx).sum(axis=-1)))
            dif = np.abs(qlse.astype(np.float64) - lse_pt)
            usar = (np.isfinite(dif) & (np.arange(P)[None, :] < npr[:, None])
                    & con_borr[:, None])
            for clave_, sel in (("dq_sin_rep", ~rep), ("dq_con_rep", rep)):
                d = dif[usar & sel[:, None]]
                if d.size:
                    total[clave_] = max(total[clave_], float(d.max()))
        if "minp_m" in arr:
            # multiplicador de min_p: finito en [1, 16]; el grupo de control en 1
            mm = np.asarray(arr["minp_m"][:k])
            total["minp_frag"] += 1
            total["minp_filas"] += len(mm)
            mal, no1, ctl = revisar_minp(mm, m["grupo"])
            total["minp_mal"] += mal
            total["minp_no1"] += no1
            total["minp_control_no1"] += ctl
        if "mem_beta" in arr:
            r_ = revisar_memoria(np.asarray(arr["mem_beta"][:k]),
                                 (np.asarray(arr["mem_umbral"][:k])
                                  if "mem_umbral" in arr else None),
                                 np.asarray(arr["unario"][:k]), m["grupo"], npr)
            total["mem_frag"] += 1
            for c_, v_ in r_.items():
                total[f"mem_{c_}"] += v_
        por_tramo += np.bincount(m["tramo"], minlength=3)[:3]
        orden = np.lexsort((m["paso"], m["pedido"]))
        for i0, i1 in zip(orden[:-1], orden[1:]):
            if m["pedido"][i0] < 0 or m["pedido"][i0] != m["pedido"][i1]:
                continue
            toks = emit[i0, :ne[i0]]
            if any(int(t) in DESTINO for t in toks):
                total["con_transicion"] += 1
            total["pares_tramo"] += 1
            if transicion(int(m["tramo"][i0]), toks) != int(m["tramo"][i1]):
                total["tramo_mal"] += 1
        h = bf16(np.asarray(arr["h5"][:min(k, 2000)]))
        fin = np.isfinite(h)
        h5_nofin += int((~fin).sum())
        if fin.any():
            h5_abs.append(float(np.abs(h[fin]).mean()))
            h5_max = max(h5_max, float(np.abs(h[fin]).max()))
        if "fc" in arr and arr["fc"].shape[0]:
            f = bf16(np.asarray(arr["fc"][:2000]))
            fila(f"fc {p.name} finitos {np.isfinite(f).mean() * 100:.2f} %, media "
                 f"|x| {np.abs(f[np.isfinite(f)]).mean():.3g}, pedidos "
                 f"{np.unique(np.asarray(arr['fc_idx'][:, 0])).size}")
    n = total["filas"]
    if n == 0:
        fila("filas MAL ningun fragmento cerrado con filas")
        raise SystemExit(1)
    ok = total["union_mal"] == 0 and total["nacept_mal"] == 0
    bien &= ok
    fila(f"union {'ok ' if ok else 'MAL'} {n} filas: borr != emit en lo aceptado "
         f"{total['union_mal']}, n_acept fuera de regla {total['nacept_mal']}")
    pct = 100 * total["pos_en_obj"] / max(total["pos_obj"], 1)
    ok = pct >= a.min_obj
    bien &= ok
    fila(f"objetivo {'ok ' if ok else 'MAL'} {pct:.2f} % de {total['pos_obj']} "
         f"posiciones verificadas con el emitido entre los 16 de obj_ids (min "
         f"{a.min_obj})")
    if total["rech_frag"]:
        ok = total["rech_mal"] == 0 and total["rech_pos"] > 0
        bien &= ok
        fila(f"rechazo {'ok ' if ok else 'MAL'} filas con sorteo: {total['rech_mal']} "
             f"fuera de regla de {total['rech_pos']} posiciones emitidas (obj_lse y "
             f"obj_emit finitos, obj_emit <= obj_lse, obj_cand_lp <= 0)")
        fila(f"rechazo ··· {total['rech_sin']} filas sin datos del rechazo, "
             f"{total['rech_lp_nan']} con sorteo con obj_cand_lp en NaN, "
             f"{total['rech_q']} con bor_lse; {total['rech_frag']} fragmentos")
        fila(f"rechazo ··· greedy aparte: {total['rech_filas_greedy']} filas, "
             f"{total['rech_mal_greedy']} de {total['rech_pos_greedy']} posiciones "
             f"sin lse (no lo calcula el rechazo greedy), "
             f"{total['rech_lp_nan_greedy']} con obj_cand_lp en NaN")
        # una fila con sorteo sin c es un hueco de la captura
        ok = (total["blk_mal"] == 0 and total["blk_filas"] > 0
              and total["blk_sin_c"] == 0)
        bien &= ok
        fila(f"block {'ok ' if ok else 'MAL'} {total['blk_filas']} filas con "
             f"rch_c no NaN (con borrador verificado y datos del rechazo; "
             f"{total['blk_menos_inf']} con c = -inf): la regla de _rejection_kernel "
             f"(L = mayor i con u_i <= h_i) da n_acept en todas salvo "
             f"{total['blk_mal']}; afuera: {total['blk_greedy']} greedy, "
             f"{total['blk_sin_c']} con sorteo y sin c, {total['blk_sin_borr']} sin "
             f"borrador")
        fila(f"candidatos ··· {total['cand_rep']} filas verificadas con ids "
             f"repetidos en cand; |bor_lse - lse(punt/T)| max "
             f"{total['dq_sin_rep']:.3g} sin repetidos, {total['dq_con_rep']:.3g} "
             f"con repetidos")
    else:
        fila("rechazo ··· sin obj_lse/obj_emit (captura anterior)")
    if total["minp_frag"]:
        ok = total["minp_mal"] == 0 and total["minp_control_no1"] == 0
        bien &= ok
        fila(f"minp {'ok ' if ok else 'MAL'} {total['minp_filas']} filas en "
             f"{total['minp_frag']} fragmentos: {total['minp_mal']} fuera de [1, 16] "
             f"o no finitas, {total['minp_no1']} con multiplicador != 1, "
             f"{total['minp_control_no1']} de ellas del grupo de control (van 0)")
    else:
        fila("minp ··· sin minp_m (captura anterior)")
    if total["mem_frag"]:
        ok = (total["mem_pos"] > 0 and total["mem_fuera"] == 0
              and total["mem_debajo"] == 0 and total["mem_control_w"] == 0)
        bien &= ok
        fila(f"memoria {'ok ' if ok else 'MAL'} {total['mem_pos']} posiciones "
             f"propuestas en {total['mem_frag']} fragmentos: {total['mem_fuera']} con "
             f"w fuera de [0, 8] o umbral no finito, {total['mem_debajo']} candidatos "
             f"con puntaje bajo el 16.o sin empujon (van 0), {total['mem_con_w']} "
             f"candidatos con w > 0 ({total['mem_entro']} entraron por el empujon), "
             f"{total['mem_control_w']} con w > 0 en {total['mem_filas_control']} "
             f"filas del grupo de control (van 0)")
    else:
        fila("memoria ··· sin mem_beta (memoria apagada o captura anterior)")
    pt = total["pares_tramo"]
    ok = pt > 0 and total["tramo_mal"] <= 0.01 * pt
    bien &= ok
    fila(f"tramo {'ok ' if ok else 'MAL'} {pt} pares seguidos de un pedido, "
         f"{total['con_transicion']} con token de cambio, {total['tramo_mal']} que no "
         f"siguen la regla; filas por tramo "
         + ", ".join(f"{t} {v}" for t, v in zip(TRAMOS, por_tramo.tolist())))
    media = float(np.mean(h5_abs)) if h5_abs else float("nan")
    ok = h5_nofin == 0 and 1e-3 < media < 1e3 and h5_max < 1e5
    bien &= ok
    fila(f"h5 {'ok ' if ok else 'MAL'} no finitos {h5_nofin}, media |x| {media:.3g}, "
         f"max |x| {h5_max:.3g}")
    fila(f"bytes {total['bytes'] / n:.0f} por fila ({total['bytes'] / 1e6:.1f} MB en "
         f"{n} filas)" + (f"; fc {total['bytes_fc'] / max(total['fc'], 1):.0f} por "
                          f"fila de fc ({total['fc']} filas, "
                          f"{total['bytes_fc'] / 1e6:.1f} MB)" if total["fc"] else ""))
    s = serie(c)
    if s and caps:
        d_acept = d_pasos = d_filas = d_desc = 0.0
        for x in caps:
            t0, t1 = x["inicio"], x["fin"] or s[-1]["t"]
            d_acept += en(s, t1 + 2, "aceptados") - en(s, t0, "aceptados")
            d_pasos += en(s, t1 + 2, "pasos") - en(s, t0, "pasos")
            d_filas += en(s, t1 + 2, "captura_filas") - en(s, t0, "captura_filas")
            d_desc += (en(s, t1 + 2, "captura_descartes")
                       - en(s, t0, "captura_descartes"))
        def motivo(m: str) -> float:
            k = f"captura_descartes{{motivo={m}}}"
            return sum(en(s, (x["fin"] or s[-1]["t"]) + 2, k) - en(s, x["inicio"], k)
                       for x in caps)

        d_tirado = motivo("tirado")
        d_escritor = sum(motivo(m) for m in ESCRITOR)
        # Informativa: la serie es por tiempo y su ventana no coincide con la de la
        # captura (pasos de pedidos en curso al prender o apagar, y las cuentas del
        # escritor llegan con las salidas de los pasos).
        fila(f"ventana  ··· por tiempo (serie): filas {n} (captura_filas "
             f"{d_filas:.0f}) de {d_pasos:.0f} pasos; n_acept {total['acept']} de "
             f"{d_acept:.0f} aceptados; tiradas {d_tirado:.0f}; descartes {d_desc:.0f}")
    else:
        d_escritor = 0.0
        fila("ventana  ··· sin serie")
    cuentas = [x.get("cuentas") for x in caps]
    if caps and all(cuentas):
        ok, texto = contador_ficha(n, total["acept"], cuentas, d_escritor)
        bien &= ok
        fila(f"contador {'ok ' if ok else 'MAL'} {texto}")
    else:
        bien = False
        fila(f"contador MAL la ficha no trae las cuentas de todas las capturas "
             f"({sum(bool(x) for x in cuentas)} de {len(caps)}; corrida anterior a "
             "las cuentas por captura, o captura sin cerrar)")
    for x in cruce_por_pedido(c / "pedidos.jsonl", caps, filas_por_pedido):
        fila(x)
    for nombre in ("pedidos.jsonl", "eventos.jsonl"):
        ruta = c / nombre
        k = len(ruta.read_text().splitlines()) if ruta.is_file() else 0
        fila(f"{nombre} {k} filas")
    if not bien:
        raise SystemExit("revision MAL")


def principal() -> None:
    """``main`` con una fila MAL y el motivo si algo revienta (no una salida muda)."""
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - la fila lo dice
        import traceback

        donde = traceback.extract_tb(e.__traceback__)[-1]
        fila(f"revision MAL excepcion {type(e).__name__}: {e} (linea {donde.lineno}, "
             f"{donde.name})")
        raise SystemExit("revision MAL") from e


if __name__ == "__main__":
    sys.exit(principal())
