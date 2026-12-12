"""Lo comun de las vueltas de DFlash2 (dflash2_rdsm_q4.py) y de su medicion
(``pruebas_q4.py dflash --banco-apartado``): el banco apartado de medicion, el resumen
de una medicion, la regla de adoptar o descartar y el informe de la vuelta.

Banco apartado (``medicion/banco.jsonl``, fijo desde el principio de la corrida y
nunca entrenado): una linea por pedido con ``id``, ``tipo`` (``agente``, ``codigo``,
``prosa`` o ``10k``), ``perfil`` de opencode y ``prompt`` (ids con la plantilla).

Regla (``decidir``), con los parametros en la fila y en el informe: se adopta el
candidato si el promedio de ``agente`` con el muestreo de opencode no baja mas de
``tol_agente`` tok/paso y el promedio de lo generico (la media de los promedios de
``prosa``, ``codigo`` y ``10k``, cada tipo con el mismo peso, con el muestreo de
opencode) sube al menos ``margen_generico``. Si a alguna de las dos mediciones le falta
un tipo, tiene menos de ``min_por_tipo`` pedidos medidos en uno, o tiene pedidos
``MAL``, no se decide: ``parar`` con el motivo (ante la duda, para).
"""

from __future__ import annotations

import json
import pathlib
import statistics

TIPOS = ("agente", "codigo", "prosa", "10k")
GENERICOS = ("prosa", "codigo", "10k")
MUESTREOS = ("greedy", "opencode")
# grupo del plan de captura -> tipo de la medicion
TIPO_DE_GRUPO = {"agente": "agente", "codigo_suelto": "codigo",
                 "prosa_chat": "prosa", "largo": "10k"}
TOKENS_MEDIR = 600
TOL_AGENTE, MARGEN_GENERICO, MIN_POR_TIPO = 0.10, 0.05, 2


def elegir_agente(items: list[dict], n: int) -> list[dict]:
    """``n`` pedidos de agente de distinto largo de prompt, repartidos del mas corto
    al mas largo (orden por largo y por id; determinista)."""
    items = sorted(items, key=lambda x: (len(x["prompt"]), x["id"]))
    if len(items) <= n:
        return items
    idx = sorted({round(k * (len(items) - 1) / (n - 1)) for k in range(n)})
    return [items[k] for k in idx]


def perfil_de(x: dict) -> str:
    p = x.get("perfil") or (x.get("muestreo") or {}).get("perfil")
    return p if p in ("coder", "primary") else "coder"


def banco_medicion(agente_plan: list[dict], genericos_plan: list[dict],
                   n_agente: int) -> list[dict]:
    """Las lineas del banco apartado: ``n_agente`` pedidos de agente apartados del
    plan de la corrida base y todos los genericos apartados (``vuelta`` 0)."""
    ag = [x for x in agente_plan if x.get("grupo") == "agente" and x.get("apartado")]
    out = [{"id": x["id"], "tipo": "agente", "perfil": perfil_de(x),
            "prompt": list(x["prompt"])} for x in elegir_agente(ag, n_agente)]
    for x in sorted(genericos_plan, key=lambda x: x["id"]):
        tipo = TIPO_DE_GRUPO.get(x.get("grupo"))
        if tipo is None or not x.get("apartado"):
            continue
        out.append({"id": x["id"], "tipo": tipo, "perfil": perfil_de(x),
                    "prompt": list(x["prompt"])})
    return out


def leer_banco(ruta: pathlib.Path) -> list[dict]:
    with open(ruta) as f:
        return [json.loads(x) for x in f if x.strip()]


def resumir(resultados: list[dict]) -> dict:
    """Las mediciones de cada pedido (``id``, ``tipo``, ``muestreo``, ``tpp``,
    ``ok``) -> promedio por muestreo y tipo (solo los ``ok``), cuantos por tipo y
    cuantos MAL."""
    prom: dict[str, dict[str, float]] = {m: {} for m in MUESTREOS}
    n: dict[str, dict[str, int]] = {m: {} for m in MUESTREOS}
    for m in MUESTREOS:
        for t in TIPOS:
            xs = [r["tpp"] for r in resultados
                  if r["muestreo"] == m and r["tipo"] == t and r["ok"]]
            n[m][t] = len(xs)
            if xs:
                prom[m][t] = round(statistics.fmean(xs), 4)
    return {"promedios": prom, "n": n,
            "malos": sum(1 for r in resultados if not r["ok"])}


def generico(prom: dict[str, float]) -> float | None:
    if any(t not in prom for t in GENERICOS):
        return None
    return statistics.fmean(prom[t] for t in GENERICOS)


def decidir(vigente: dict, candidato: dict, tol_agente: float = TOL_AGENTE,
            margen_generico: float = MARGEN_GENERICO,
            min_por_tipo: int = MIN_POR_TIPO) -> dict:
    """La regla escrita (arriba). Devuelve ``decision`` (``adoptar``,
    ``descartar`` o ``parar``), ``motivo``, las cifras y los parametros."""
    param = {"tol_agente": tol_agente, "margen_generico": margen_generico,
             "min_por_tipo": min_por_tipo, "muestreo": "opencode"}
    dudas = []
    for nombre, m in (("vigente", vigente), ("candidato", candidato)):
        if m.get("malos"):
            dudas.append(f"{nombre}: {m['malos']} pedidos MAL")
        for t in TIPOS:
            k = m.get("n", {}).get("opencode", {}).get(t, 0)
            if k < min_por_tipo:
                dudas.append(f"{nombre}: {k} pedidos de {t} con opencode "
                             f"(minimo {min_por_tipo})")
    if dudas:
        return {"decision": "parar", "motivo": "; ".join(dudas), "parametros": param}
    pv, pc = vigente["promedios"]["opencode"], candidato["promedios"]["opencode"]
    d_ag = pc["agente"] - pv["agente"]
    gv, gc = generico(pv), generico(pc)
    d_gen = gc - gv
    eps = 1e-9
    ag_bien = d_ag >= -tol_agente - eps
    gen_bien = d_gen >= margen_generico - eps
    cifras = {"agente_vigente": pv["agente"], "agente_candidato": pc["agente"],
              "delta_agente": round(d_ag, 4), "generico_vigente": round(gv, 4),
              "generico_candidato": round(gc, 4), "delta_generico": round(d_gen, 4)}
    motivo = (f"agente {pv['agente']:.2f} -> {pc['agente']:.2f} ({d_ag:+.2f}; "
              f"{'dentro de' if ag_bien else 'baja mas que'} -{tol_agente:g}); "
              f"generico {gv:.2f} -> {gc:.2f} ({d_gen:+.2f}; "
              f"{'llega a' if gen_bien else 'no llega a'} +{margen_generico:g})")
    return {"decision": "adoptar" if ag_bien and gen_bien else "descartar",
            "motivo": motivo, "cifras": cifras, "parametros": param}


def texto_regla(param: dict) -> str:
    return (f"adoptar si agente (opencode) baja como mucho {param['tol_agente']:g} "
            f"tok/paso y lo generico (opencode; media de prosa, codigo y 10k) sube al "
            f"menos {param['margen_generico']:g}; menos de {param['min_por_tipo']} "
            f"pedidos medidos en un tipo o algun MAL: parar")


def informe(vuelta: int, vigente_nombre: str, candidato_nombre: str, vig: dict,
            can: dict, dec: dict, datos: dict) -> str:
    """``vuelta_N.md``: datos de la vuelta, la tabla vigente/candidato por tipo y
    muestreo, la regla con sus parametros y la decision."""
    lineas = [f"# Vuelta {vuelta}", "",
              f"- Vigente: `{vigente_nombre}`", f"- Candidato: `{candidato_nombre}`"]
    for k, v in datos.items():
        lineas.append(f"- {k}: {v}")
    lineas += ["", "Tok/paso servido contra el rdsm, K 5, el mismo banco apartado y el "
               "mismo muestreo (semilla fija por pedido):", "",
               "| muestreo | tipo | n | vigente | candidato | diferencia |",
               "|---|---|---|---|---|---|"]
    for m in MUESTREOS:
        for t in TIPOS:
            a = vig.get("promedios", {}).get(m, {}).get(t)
            b = can.get("promedios", {}).get(m, {}).get(t)
            k = can.get("n", {}).get(m, {}).get(t, 0)
            dif = f"{b - a:+.2f}" if a is not None and b is not None else "-"
            lineas.append(f"| {m} | {t} | {k} | {_n(a)} | {_n(b)} | {dif} |")
    for m in MUESTREOS:
        a, b = generico(vig.get("promedios", {}).get(m, {})), generico(
            can.get("promedios", {}).get(m, {}))
        dif = f"{b - a:+.2f}" if a is not None and b is not None else "-"
        lineas.append(f"| {m} | generico (media) | - | {_n(a)} | {_n(b)} | {dif} |")
    lineas += ["", f"Regla: {texto_regla(dec['parametros'])}.", "",
               f"**Decision: {dec['decision']}** ({dec['motivo']}).", ""]
    if dec["decision"] != "adoptar":
        lineas += ["El candidato se descarta y la corrida termina; el vigente sigue "
                   f"siendo `{vigente_nombre}`.", ""]
    lineas += ["No reemplaza el borrador del repo HF ni el del engine: lo decide el "
               "dueno.", ""]
    return "\n".join(lineas)


def _n(x) -> str:
    return "-" if x is None else f"{x:.2f}"
