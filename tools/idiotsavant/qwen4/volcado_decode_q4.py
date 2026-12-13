"""Diferencia por capa y a la salida, en decode, entre DOS arranques del modelo real
con los mismos tokens forzados (p. ej. sin y con ``--moe-entero``).

Cada arranque es una corrida de la bateria de KL en decode con el volcado prendido:

    A: pruebas_q4.py base --candidata --kl --kl-decode --volcado-decode --fondo
    B: lo mismo con --moe-entero

``--kl-decode`` fuerza los tokens de las ventanas por el trace replay (pasos de 1 fila)
y guarda el top-20 de cada paso en ``datos/t/kl/servido_CONFIG+decode.npz``;
``--volcado-decode`` (VLLM_Q4_VOLCADO_DECODE, vllm/idiotsavant/volcado_capas_q4.py)
guarda en la placa, por capa, lo que lee la atencion (``lect_att``), lo que lee el MoE
(``lect_moe``) y la salida del MoE despues de la suma entre placas (``moe``) de los
ultimos ``PASOS_DEC`` pasos de 1 fila. Al terminar la bateria, ``cerrar`` manda un
prefill (el servidor escribe los anillos en el primer paso de mas de una fila) y
comprueba que ``datos/t/adj/SELLO_decode/dec_r{0,1}.npz`` quedaron escritos con los
pasos esperados (fila ``volcado decode``).

Despues, sin placa:

    lanzar_q4.py herramienta comparar_decode --fondo -- SELLO_A SELLO_B
        [--salida NPZ_A NPZ_B]

Que mide (A es la referencia: "hoy"):

* ``fila decode alineacion``: los dos arranques anotaron la misma cantidad de pasos en
  cada (capa, etapa) y lo que lee la atencion de la capa 0 (no pasa por ningun MoE: es
  la entrada del token forzado) es igual bit a bit en todos los pasos comparados. Sin
  eso los pasos no son los mismos y la comparacion es MAL.
* ``fila decode rangos``: en cada arranque las dos placas anotaron lo mismo (las tres
  etapas son comunes a las dos); si no, se dice y se compara cada rango.
* ``fila decode cNN``: por capa y etapa, la mayor diferencia absoluta entre A y B en
  los pasos comparados y esa diferencia sobre el mayor valor absoluto de la etapa en A
  (``rel``). El detalle (tambien la norma de la diferencia sobre la norma de A y los
  pasos iguales bit a bit) va a un TSV en ``datos/t/adj``.
* ``fila decode capas``: la peor capa de cada etapa.
* ``fila decode salida`` (con ``--salida``): en todos los pasos de decode de todas
  las ventanas, en cuantos coincide el token elegido (el primero del top-20), la mayor
  diferencia del logprob del token forzado y del primero cuando coincide, y la KL
  recortada al top-20 de A contra B (media y maxima).

No hay umbral aprobado: ``ok`` dice que la medicion es valida (alineada, finita), no
que la diferencia sea aceptable. Lo comparado por capa son los ULTIMOS pasos de la
ultima ventana (el anillo guarda ``PASOS_DEC``); la salida cubre todos los pasos.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

TP = 2
# Los de vllm/idiotsavant/volcado_capas_q4.py (ETAPAS_DEC, PASOS_DEC): la prueba de CPU
# exige que sean iguales.
ETAPAS = ("lect_att", "lect_moe", "moe")
PASOS = 128
FLUSH_TOKENS = 1536
_CARGA = re.compile(r"Worker_TP(\d+).*?\[Q4 volcado decode\] (\d+) capas x (\S+), "
                    r"(\d+) pasos de 1 fila en la placa \((\d+) MB\), en (\S+)")


# ───────────── con el servidor arriba (pruebas_q4.py) ─────────────
def revisar_texto(texto: str) -> tuple[bool, str]:
    vistos = {int(r): (int(c), int(p), int(mb), d)
              for r, c, _, p, mb, d in _CARGA.findall(texto)}
    ok = sorted(vistos) == list(range(TP)) and len(set(vistos.values())) == 1
    partes = "; ".join(f"r{r}: {c} capas, {p} pasos, {mb} MB"
                       for r, (c, p, mb, _) in sorted(vistos.items()))
    destino = next(iter(vistos.values()), (0, 0, 0, "-"))[3]
    return ok, (f"llave volcado decode {'ok ' if ok else 'MAL'} "
                f"VLLM_Q4_VOLCADO_DECODE: {partes or 'sin la linea de carga'} en "
                f"{destino}")


def revisar(log: pathlib.Path, panel) -> None:
    import registro_servidor

    ok, fila = revisar_texto(registro_servidor.leer(log))
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_VOLCADO_DECODE no llego a los dos rangos: ver {log}")


def leer(ruta: pathlib.Path) -> dict:
    """{(capa, etapa): {"x": [n, ancho] fp32, "total": anotaciones}} de un dec_rR.npz
    (las n ultimas anotaciones, en orden)."""
    import numpy as np

    salida: dict = {}
    with np.load(ruta) as z:
        for k in z.files:
            partes = k.split("|")
            if len(partes) == 2:
                salida.setdefault((int(partes[0]), partes[1]), {})["x"] = z[k]
            elif len(partes) == 3 and partes[2] == "total":
                salida.setdefault((int(partes[0]), partes[1]), {})["total"] = int(z[k])
    return salida


def resumen_volcado(carpeta: pathlib.Path, pasos_minimos: int) -> tuple[bool, str]:
    """Los dos ``dec_rR.npz`` de una corrida: existen, traen las tres etapas de todas
    sus capas con la misma cantidad de anotaciones y al menos ``pasos_minimos``."""
    partes, ok = [], True
    for r in range(TP):
        ruta = carpeta / f"dec_r{r}.npz"
        if not ruta.is_file():
            partes.append(f"r{r}: falta {ruta.name}")
            ok = False
            continue
        d = leer(ruta)
        capas = sorted({c for c, _ in d})
        totales = {v["total"] for v in d.values()}
        completo = all((c, e) in d for c in capas for e in ETAPAS)
        bien = (bool(capas) and completo and len(totales) == 1
                and min(totales) >= pasos_minimos)
        ok &= bien
        guardados = min(len(v["x"]) for v in d.values()) if d else 0
        partes.append(f"r{r}: {len(capas)} capas, {sorted(totales)} anotaciones, "
                      f"{guardados} guardadas{'' if completo else ', faltan etapas'}")
    return ok, "; ".join(partes)


def cerrar(s, a, panel, ids: list[int], pasos_minimos: int) -> None:
    """Despues de la bateria de decode: un prefill de ``FLUSH_TOKENS`` ids (el servidor
    escribe los anillos en ese paso) y la fila ``volcado decode``."""
    carpeta = pathlib.Path(a.adjuntos) / f"{a.sello}_decode"
    panel.etapa("volcado decode", 300)
    t0 = time.perf_counter()
    s._post("/v1/completions", {
        "model": "q4", "prompt": [int(x) for x in ids[:FLUSH_TOKENS]],
        "max_tokens": 1, "temperature": 0,
    }, 240)
    ok, texto = resumen_volcado(carpeta, pasos_minimos)
    panel.anotar(f"volcado decode {'ok ' if ok else 'MAL'} {texto} (minimo "
                 f"{pasos_minimos}; {time.perf_counter() - t0:.1f} s) en {carpeta}")
    if not ok:
        raise SystemExit(f"volcado decode: no quedo escrito entero en {carpeta}")


# ───────────── comparar dos corridas (sin placa) ─────────────
def comparar_capas(a: dict, b: dict) -> tuple[dict, list[dict]]:
    """Dos volcados del mismo rango (A la referencia). Devuelve (alineacion, filas):
    alineacion = {"ok", "texto", "pasos"}; una fila por (capa, etapa) con ``max``,
    ``escala`` (mayor |A|), ``rel``, ``rel_norma`` e ``iguales`` (pasos bit a bit)."""
    import numpy as np

    claves = sorted(set(a) & set(b))
    solo = sorted(set(a) ^ set(b))
    distintos_tot = [k for k in claves if a[k]["total"] != b[k]["total"]]
    n = min((min(len(a[k]["x"]), len(b[k]["x"])) for k in claves), default=0)
    filas = []
    for k in claves:
        xa = a[k]["x"][len(a[k]["x"]) - n:].astype(np.float64)
        xb = b[k]["x"][len(b[k]["x"]) - n:].astype(np.float64)
        if xa.shape != xb.shape:
            distintos_tot.append(k)
            continue
        d = np.abs(xa - xb)
        escala = float(np.abs(xa).max()) if xa.size else 0.0
        na = float(np.linalg.norm(xa))
        filas.append({
            "capa": k[0], "etapa": k[1], "pasos": n,
            "max": float(d.max()) if d.size else 0.0, "escala": escala,
            "rel": float(d.max() / escala) if escala else 0.0,
            "rel_norma": float(np.linalg.norm(xa - xb) / na) if na else 0.0,
            "iguales": int((d.max(axis=1) == 0).sum()) if d.size else 0,
            "finito": bool(np.isfinite(xa).all() and np.isfinite(xb).all()),
        })
    cero = next((f for f in filas if (f["capa"], f["etapa"]) == (0, "lect_att")), None)
    ok = (n > 0 and not solo and not distintos_tot and cero is not None
          and cero["iguales"] == n and all(f["finito"] for f in filas))
    totales = "iguales" if not distintos_tot else f"DISTINTOS en {distintos_tot[:3]}"
    texto = (f"{n} pasos comparados; totales {totales}"
             f"; capa 0 lect_att igual bit a bit en "
             f"{cero['iguales'] if cero else '-'}/{n}"
             + (f"; solo en uno: {solo[:3]}" if solo else "")
             + ("" if all(f["finito"] for f in filas) else "; hay no finitos"))
    return {"ok": ok, "texto": texto, "pasos": n}, filas


def iguales_entre_rangos(r0: dict, r1: dict) -> bool:
    import numpy as np

    return set(r0) == set(r1) and all(
        r0[k]["total"] == r1[k]["total"] and np.array_equal(r0[k]["x"], r1[k]["x"])
        for k in r0)


def comparar_salida(za, zb) -> tuple[bool, str, dict]:
    """Dos ``servido_CONFIG+decode.npz`` (A la referencia): los pasos de decode (desde
    la clave ``desde``) de todas las ventanas. (valido, texto de la fila, cifras)."""
    import numpy as np

    import kl_servido_q4

    if not np.array_equal(za["ventanas"], zb["ventanas"]):
        return False, "las ventanas de las dos corridas no son las mismas", {}
    if ("desde" not in za.files or "desde" not in zb.files
            or int(za["desde"]) != int(zb["desde"])):
        return False, "no son dos .npz de decode con el mismo comienzo", {}
    desde, ev = int(za["desde"]), za["ventanas"]
    W = za["top_ids"].shape[0]
    ia, ib = za["top_ids"][:, desde:], zb["top_ids"][:, desde:]
    la, lb = za["top_lp"][:, desde:], zb["top_lp"][:, desde:]
    igual = ia[..., 0] == ib[..., 0]
    d_real = np.abs(za["lp_real"][:, desde:].astype(np.float64)
                    - zb["lp_real"][:, desde:].astype(np.float64))
    d_top = np.abs(la[..., 0].astype(np.float64) - lb[..., 0].astype(np.float64))
    kl = np.zeros(igual.shape, np.float32)
    for w in range(W):
        otro = {k: zb[k][w, desde:] for k in ("top_ids", "top_lp", "lp_real", "piso")}
        kl[w], _ = kl_servido_q4.kl_recortada(ia[w], la[w], otro,
                                              ev[w, 1:][desde:])
    finito = bool(np.isfinite(kl).all() and np.isfinite(d_real).all())
    n = igual.size
    cifras = {"pasos": n, "iguales": int(igual.sum()),
              "dif_forzado": float(d_real.max()), "kl_media": float(kl.mean()),
              "kl_max": float(kl.max())}
    return finito and n > 0, (
        f"{n} pasos de decode en {W} ventanas: token elegido igual en "
        f"{int(igual.sum())}/{n} ({100 * igual.mean():.3f} %); logprob del forzado "
        f"dif max {d_real.max():.3e}, del primero (cuando coincide) "
        f"{(d_top[igual].max() if igual.any() else float('nan')):.3e}; KL top-"
        f"{ia.shape[-1]} A||B media {kl.mean():.3e}, max {kl.max():.3e}"), cifras


def _carpeta(x: str, adj: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(x)
    if not p.is_dir():
        p = adj / (x if x.endswith("_decode") else f"{x}_decode")
    if not p.is_dir():
        raise SystemExit(f"no existe {p}")
    return p


def fila(texto: str) -> None:
    print(f"fila decode {texto}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", help="sello o carpeta SELLO_decode de la referencia (hoy)")
    ap.add_argument("b", help="sello o carpeta de la otra corrida")
    ap.add_argument("--salida", nargs=2, metavar="NPZ",
                    help="los dos servido_CONFIG+decode.npz (A y B)")
    arg = ap.parse_args()

    import numpy as np

    import candado_gpu

    adj = candado_gpu.datos() / "t" / "adj"
    ca, cb = _carpeta(arg.a, adj), _carpeta(arg.b, adj)
    fila(f"entradas A {ca} | B {cb}")
    mal = False
    por_rango = {}
    for r in range(TP):
        rutas = [c / f"dec_r{r}.npz" for c in (ca, cb)]
        faltan = [str(x) for x in rutas if not x.is_file()]
        if faltan:
            fila(f"alineacion MAL r{r}: falta {faltan}")
            print("fila comparar_decode MAL", flush=True)
            return 1
        por_rango[r] = [leer(x) for x in rutas]
    mismos = [iguales_entre_rangos(por_rango[0][i], por_rango[1][i]) for i in (0, 1)]
    fila(f"rangos {'ok ' if all(mismos) else 'AVISO'} las dos placas anotaron lo "
         f"mismo: A {'si' if mismos[0] else 'NO'}, B {'si' if mismos[1] else 'NO'}")
    detalle = ["rango\tcapa\tetapa\tpasos\tmax\tescala\trel\trel_norma\tiguales"]
    for r in (range(TP) if not all(mismos) else (0,)):
        alin, filas = comparar_capas(*por_rango[r])
        mal |= not alin["ok"]
        fila(f"alineacion {'ok ' if alin['ok'] else 'MAL'} r{r}: {alin['texto']}")
        por_capa: dict[int, dict[str, dict]] = {}
        for f in filas:
            por_capa.setdefault(f["capa"], {})[f["etapa"]] = f
            detalle.append(f"{r}\t{f['capa']}\t{f['etapa']}\t{f['pasos']}\t"
                           f"{f['max']:.6e}\t{f['escala']:.6e}\t{f['rel']:.6e}\t"
                           f"{f['rel_norma']:.6e}\t{f['iguales']}")
        for capa, d in sorted(por_capa.items()):
            fila(f"c{capa:02d} r{r} " + " | ".join(
                f"{e} max {d[e]['max']:.2e} rel {d[e]['rel']:.2e}"
                for e in ETAPAS if e in d))
        peores = []
        for e in ETAPAS:
            de = [f for f in filas if f["etapa"] == e]
            if de:
                p = max(de, key=lambda f: f["rel"])
                peores.append(f"{e} rel {p['rel']:.2e} (capa {p['capa']}, max "
                              f"{p['max']:.2e}, norma {p['rel_norma']:.2e})")
        fila(f"capas {'ok ' if alin['ok'] else 'MAL'} r{r} {len(por_capa)} capas, "
             f"{alin['pasos']} pasos; peor: " + "; ".join(peores))
    tsv = adj / f"decode_{ca.name}_contra_{cb.name}.tsv"
    tsv.write_text("\n".join(detalle) + "\n")
    fila(f"detalle en {tsv}")
    if arg.salida:
        rutas = [pathlib.Path(x) for x in arg.salida]
        if not all(x.is_file() for x in rutas):
            fila(f"salida MAL falta {[str(x) for x in rutas if not x.is_file()]}")
            print("fila comparar_decode MAL", flush=True)
            return 1
        with np.load(rutas[0]) as za, np.load(rutas[1]) as zb:
            ok, texto, _ = comparar_salida(za, zb)
        mal |= not ok
        fila(f"salida {'ok ' if ok else 'MAL'} {texto}")
    else:
        fila("salida sin medir (falta --salida NPZ_A NPZ_B)")
    print(f"fila comparar_decode {'MAL' if mal else 'ok'}", flush=True)
    return int(mal)


if __name__ == "__main__":
    sys.exit(main())
