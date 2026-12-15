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
        "emit": ((nv,), "<i4"), "obj_ids": ((nv, K), "<i4"),
        "obj_logits": ((nv, K), "<f4"),
    }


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
    if "fc" in a or "fc_idx" in a:
        mfc = a.get("fc", np.empty((0, H))).shape[0]
        for k, (forma, dt) in FC.items():
            x = a.get(k)
            if x is None or x.shape != (mfc, *forma) or x.dtype != np.dtype(dt):
                malos.append(f"{k} {None if x is None else (x.shape, x.dtype)} "
                             f"(va {(mfc, *forma)} {dt})")
    sobran = set(a) - set(CONTRATO) - set(FC) - {"meta"}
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
                 bytes_fc=0, con_transicion=0)
    por_tramo = np.zeros(3, np.int64)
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
        frac_f = n / d_pasos if d_pasos else 0
        frac_a = total["acept"] / d_acept if d_acept else 0
        # Con planificacion asincrona el paso que estaba en vuelo cuando un pedido
        # termino se verifica (y puede quedar como fila) pero el planificador lo
        # tira y el contador tampoco lo cuenta. Casi siempre vuelve sin muestra y no
        # se une: medido 2 filas de mas en 180 pedidos. Tope ajustado: 1 % de los
        # pedidos terminados en la ventana + 2. PROVISORIO: cuando la captura
        # excluya esas filas (pedido al paquete de actuadores, A2), volver a exigir
        # filas == pasos y n_acept == aceptados.
        terminados = 0
        ruta_p = c / "pedidos.jsonl"
        if ruta_p.is_file():
            for linea in ruta_p.read_text().splitlines():
                try:
                    fin_p = json.loads(linea).get("fin") or 0
                except ValueError:
                    continue
                terminados += any(x["inicio"] <= fin_p <= (x["fin"] or s[-1]["t"]) + 2
                                  for x in caps)
        de_mas = n - d_pasos
        acept_de_mas = total["acept"] - d_acept
        tope = int(0.01 * terminados) + 2
        ok = (d_filas == n and 0 <= de_mas <= tope
              and 0 <= acept_de_mas <= de_mas * P)
        bien &= ok
        fila(f"contador {'ok ' if ok else 'MAL'} filas {n} (captura_filas en la serie "
             f"{d_filas:.0f}) de {d_pasos:.0f} pasos ({100 * frac_f:.1f} %); "
             f"n_acept {total['acept']} de {d_acept:.0f} aceptados "
             f"({100 * frac_a:.1f} %); filas de mas {de_mas:.0f} (pasos en vuelo al "
             f"terminar, tope {tope}: 1 % de {terminados} pedidos terminados en la "
             f"ventana + 2, provisorio), "
             f"aceptados de mas {acept_de_mas:.0f}; descartes {d_desc:.0f}")
    else:
        fila("contador ··· sin serie o sin capturas en la ficha")
    for nombre in ("pedidos.jsonl", "eventos.jsonl"):
        ruta = c / nombre
        k = len(ruta.read_text().splitlines()) if ruta.is_file() else 0
        fila(f"{nombre} {k} filas")
    if not bien:
        raise SystemExit("revision MAL")


if __name__ == "__main__":
    sys.exit(main())
