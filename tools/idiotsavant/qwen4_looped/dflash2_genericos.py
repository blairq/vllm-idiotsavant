"""Datos genericos para el borrador DFlash2 (dflash2_rdsm_q4.py, vueltas): codigo
suelto, prosa y documento largo, en ingles, que el modelo servido regenera sin
borrador (captura_dflash2_q4.py, fuente ``genericos``).

    lanzar_q4.py herramienta dflash2_genericos --fondo -- bajar [--seco]
    lanzar_q4.py herramienta dflash2_genericos --fondo -- armar --salida BANCO.jsonl

Fuentes (revisiones fijas; solo un archivo de cada una, a ``datos/hf-cache``):

* ``codigo_suelto``: ``nvidia/OpenCodeInstruct`` (CC-BY-4.0), la columna ``input`` del
  primer parquet (133,5 MB). Perfil de opencode ``coder``.
* ``prosa_chat``: el split ``chat`` de ``nvidia/Nemotron-Post-Training-Dataset-v2``
  (CC-BY-4.0; ``--prosa nemotron_v2``, por defecto), el primer mensaje del usuario
  del primer parquet (141,3 MB). Ese dataset tiene acceso restringido en HF (el dueno
  de la cuenta lo pide en su pagina; sin eso, 403). ``--prosa perfectblend``: las
  conversaciones de ``HuggingFaceH4/ultrachat_200k`` que trae
  ``mlabonne/open-perfectblend`` (Apache-2.0, sin restriccion, ya en la cache por la
  calibracion; 248,7 MB). El split ``chat`` de Nemotron v1 no sirve: trae vacio el
  mensaje del usuario. Perfil ``primary``.
* ``largo``: documentos de 8 a 12k tokens armados con los ``.md`` en ingles de
  ``docs/`` del fork (sin ``docs/idiotsavant``), con una pregunta fija al final.
  Perfil ``primary``.

``bajar``: cada archivo que no este en la cache, con ``hf_hub_download``; ``--seco``
no baja nada: dice si esta en la cache y el comando. ``armar``: elige con semilla fija
los pedidos de cada tipo, aparta los primeros ``--apartados-*`` de cada uno (el banco
de medicion de las vueltas: ``vuelta`` 0, nunca se entrenan) y reparte el resto entre
las vueltas (``vuelta`` 1..N, en rueda). Una linea por pedido: ``id``, ``tipo``,
``perfil``, ``fuente``, ``messages``, ``apartado``, ``vuelta``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import candado_gpu  # noqa: E402

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
SEMILLA = 20261212


@dataclasses.dataclass(frozen=True)
class Fuente:
    repo: str
    revision: str
    archivo: str
    bytes: int
    columna: str
    filtro: tuple[str, str] | None = None   # (columna, texto que tiene que contener)


FUENTES = {
    "opencodeinstruct": Fuente("nvidia/OpenCodeInstruct",
                               "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d",
                               "data/train-00000-of-00050.parquet", 133_476_478,
                               "input"),
    # con acceso restringido en HF: el dueno de la cuenta tiene que pedirlo en la
    # pagina del dataset; sin eso, 403
    "nemotron_v2": Fuente("nvidia/Nemotron-Post-Training-Dataset-v2",
                          "5c89e01dd720ae0f4058445ed49c5fb68a03c76e",
                          "data/chat-00000-of-00012.parquet", 141_322_814, "messages"),
    # sin restriccion y ya en la cache (la calibracion de mezcla_calib_q4 la uso): el
    # chat de HuggingFaceH4/ultrachat_200k que trae (columna source). El split chat
    # de Nemotron v1 no sirve: trae el mensaje del usuario vacio (visto el 12-12 en
    # las 93.328 filas de su primer parquet).
    "perfectblend": Fuente("mlabonne/open-perfectblend",
                           "af60f3c18201652a83a93f46fcfee1b646ba3df7",
                           "data/train-00000-of-00006.parquet", 248_696_008,
                           "conversations", ("source", "ultrachat")),
}
PROSA = ("nemotron_v2", "perfectblend")
TIPOS = ("codigo_suelto", "prosa_chat", "largo")
PERFIL = {"codigo_suelto": "coder", "prosa_chat": "primary", "largo": "primary"}
PREFIJO = {"codigo_suelto": "codigo", "prosa_chat": "prosa", "largo": "largo"}
LARGO_MIN, LARGO_MAX = 8000, 11500   # tokens del documento (la pregunta va aparte)
GRUPOS_MIN = 8
# prosa: sin pedidos de programar (el ultrachat trae algunos)
CODIGO_EN_PROSA = re.compile(
    r"```|\b(python|javascript|typescript|java|c\+\+|c#|sql|html|css|bash|code|"
    r"program|function|script|algorithm)\b", re.I)
PREGUNTAS = (
    "Summarize the documentation above in about 300 words, section by section.",
    "List every configuration option, flag or environment variable mentioned above "
    "and explain what each one does.",
    "Write a step-by-step tutorial for a new user based only on the documentation "
    "above.",
    "What are the main limitations, caveats or warnings described above? Quote the "
    "relevant parts.",
    "Write a FAQ with eight questions and answers that a reader of this documentation "
    "would ask.",
    "Explain how the components described above fit together, as if to a new engineer "
    "on the team.",
    "Write a short code example that uses the features described above, and explain "
    "each line.",
    "Compare the approaches or options described above in a table and recommend one "
    "for a small single-node deployment.",
)


def fila(texto: str) -> None:
    print(f"fila {texto}", flush=True)


def cache(datos: pathlib.Path) -> pathlib.Path:
    return datos / "hf-cache"


def en_cache(f: Fuente, datos: pathlib.Path) -> pathlib.Path | None:
    from huggingface_hub import try_to_load_from_cache

    r = try_to_load_from_cache(f.repo, f.archivo, cache_dir=str(cache(datos)),
                               revision=f.revision, repo_type="dataset")
    return pathlib.Path(r) if isinstance(r, str) and os.path.isfile(r) else None


def fuentes_de(prosa: str) -> dict[str, str]:
    """tipo -> nombre de la fuente en ``FUENTES`` (el largo sale de ``docs/``)."""
    if prosa not in PROSA:
        raise SystemExit(f"--prosa {prosa}: va {' o '.join(PROSA)}")
    return {"codigo_suelto": "opencodeinstruct", "prosa_chat": prosa}


def comando_bajar(prosa: str) -> str:
    return ("lanzar_q4.py herramienta dflash2_genericos --fondo -- bajar --prosa "
            f"{prosa}")


def bajar(a, datos: pathlib.Path) -> dict[str, pathlib.Path | None]:
    """El archivo de cada fuente de ``fuentes_de(a.prosa)``: de la cache o bajado
    (sin ``--seco``). Devuelve tipo -> ruta (None si falta)."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    out: dict[str, pathlib.Path | None] = {}
    motivos: list[str] = []
    elegidas = fuentes_de(a.prosa)
    total = sum(FUENTES[n].bytes for n in elegidas.values())
    for tipo, nombre in elegidas.items():
        f = FUENTES[nombre]
        ruta = en_cache(f, datos)
        motivo = ""
        if ruta is None and not a.seco:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import GatedRepoError

            try:
                ruta = pathlib.Path(hf_hub_download(
                    f.repo, f.archivo, repo_type="dataset", revision=f.revision,
                    cache_dir=str(cache(datos))))
            except GatedRepoError:
                motivo = (f"acceso restringido: el dueno de la cuenta de HF tiene "
                          f"que pedirlo en https://huggingface.co/datasets/{f.repo}"
                          f" (o --prosa perfectblend, sin restriccion)")
        bien = ruta is not None and ruta.stat().st_size == f.bytes
        estado = ("en cache" if ruta is not None else motivo or
                  f"no esta en la cache; se baja con {comando_bajar(a.prosa)}")
        marca = "ok " if bien else ("···" if a.seco and ruta is None else "MAL")
        fila(f"descarga     {marca} {tipo}: {f.repo}@"
             f"{f.revision[:8]} {f.archivo} ({f.bytes / 1e6:.1f} MB): {estado}"
             + ("" if ruta is None or bien else
                f"; tamano {ruta.stat().st_size} en vez de {f.bytes}"))
        out[tipo] = ruta if bien else None
        if not bien:
            motivos.append(f"{nombre}: {estado}")
    fila(f"descarga     total {total / 1e6:.1f} MB en {cache(datos)}")
    if not a.seco and motivos:
        raise SystemExit("descarga incompleta: " + "; ".join(motivos))
    return out


# ----------------------------------------------------------------- textos


def huella(texto: str) -> str:
    return hashlib.sha1(texto.encode()).hexdigest()[:10]


def ingles(texto: str, minimo: float = 0.97) -> bool:
    """Casi todas las letras ASCII (filtra los chats en otros idiomas)."""
    letras = [c for c in texto if c.isalpha()]
    if len(letras) < 20:
        return False
    return sum(c.isascii() for c in letras) / len(letras) >= minimo


def primer_usuario(mensajes) -> str | None:
    """El primer mensaje del usuario (``role``/``content`` o ``from``/``value``)."""
    for m in mensajes or []:
        if m.get("role") == "user" or m.get("from") == "human":
            return (m.get("content") or m.get("value") or "").strip() or None
    return None


def limpiar(texto: str) -> str:
    """Saca las marcas de razonamiento de la plantilla de origen (/think)."""
    return re.sub(r"\s*/(no_)?think\b", "", texto).strip()


def candidato(tipo: str, valor, minimo: int, maximo: int,
              motivos: dict[str, int] | None = None) -> str | None:
    """El texto del pedido, o None; ``motivos`` cuenta por que se descarto."""
    def no(m: str) -> None:
        if motivos is not None:
            motivos[m] = motivos.get(m, 0) + 1

    texto = primer_usuario(valor) if tipo == "prosa_chat" else valor
    if not isinstance(texto, str):
        if (tipo == "prosa_chat" and isinstance(valor, list) and motivos is not None
                and not any(k.startswith("ejemplo") for k in motivos)):
            no("ejemplo roles:largo " + "/".join(
                f"{m.get('role') or m.get('from')}:"
                f"{len(m.get('content') or m.get('value') or '')}" for m in valor[:3]))
        return no("sin texto")
    texto = limpiar(texto)
    if not minimo <= len(texto) <= maximo:
        return no("largo")
    if not ingles(texto):
        return no("no ingles")
    if tipo == "prosa_chat" and CODIGO_EN_PROSA.search(texto):
        return no("con codigo")     # prosa: sin pedidos de codigo pegado
    return texto


def de_parquet(tipo: str, f: Fuente, ruta: pathlib.Path, n: int, semilla: int,
               minimo: int = 60, maximo: int = 4000,
               motivos: dict[str, int] | None = None) -> list[tuple[str, str]]:
    """``n`` textos distintos (``(texto, fuente)``) de la columna de la fuente ``f``,
    de grupos de filas y filas en orden barajado con ``semilla`` (de a un grupo: no
    se carga el parquet entero). ``motivos``: los descartes por motivo y el tipo de
    la columna."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(ruta)
    for c in (f.columna, *(f.filtro[:1] if f.filtro else ())):
        if c not in pf.schema_arrow.names:
            raise SystemExit(f"{ruta.name}: sin la columna {c!r} "
                             f"(hay {pf.schema_arrow.names})")
    if motivos is not None:
        motivos[f"columna {pf.schema_arrow.field(f.columna).type}"] = 0
    rng = random.Random(semilla)
    grupos = list(range(pf.metadata.num_row_groups))
    rng.shuffle(grupos)
    out: list[tuple[str, str]] = []
    vistos: set[str] = set()
    columnas = [f.columna] + ([f.filtro[0]] if f.filtro else [])
    # repartidos en hasta GRUPOS_MIN grupos de filas (las filas vecinas se parecen)
    por_grupo = max(1, -(-n // min(len(grupos), GRUPOS_MIN)))
    for g in grupos:
        tabla = pf.read_row_group(g, columns=columnas)
        col = tabla.column(0).to_pylist()
        sirve = ([f.filtro[1] in str(x) for x in tabla.column(1).to_pylist()]
                 if f.filtro else [True] * len(col))
        filas = list(range(len(col)))
        rng.shuffle(filas)
        base = sum(pf.metadata.row_group(k).num_rows for k in range(g))
        del_grupo = 0
        for i in filas:
            if not sirve[i]:
                if motivos is not None:
                    motivos["filtro"] = motivos.get("filtro", 0) + 1
                continue
            texto = candidato(tipo, col[i], minimo, maximo, motivos)
            if texto is None:
                continue
            if huella(texto) in vistos:
                if motivos is not None:
                    motivos["repetido"] = motivos.get("repetido", 0) + 1
                continue
            vistos.add(huella(texto))
            out.append((texto, f"{f.repo}@{f.revision[:8]}:{f.archivo}#{base + i}"))
            del_grupo += 1
            if len(out) >= n:
                return out
            if del_grupo >= por_grupo:
                break
    return out


def archivos_docs(raiz: pathlib.Path) -> list[pathlib.Path]:
    """Los ``.md`` de ``docs/`` del fork, sin ``idiotsavant`` (en castellano y del
    proyecto), en orden fijo."""
    return sorted(p for p in raiz.rglob("*.md")
                  if "idiotsavant" not in p.relative_to(raiz).parts)


def documentos_largos(raiz: pathlib.Path, contar, cortar, n: int, semilla: int,
                      minimo: int = LARGO_MIN, maximo: int = LARGO_MAX
                      ) -> list[tuple[str, str, int]]:
    """Hasta ``n`` documentos ``(texto, fuente, tokens)`` de ``minimo`` a ``maximo``
    tokens, cada uno con archivos de ``docs/`` seguidos (orden barajado con
    ``semilla``; ninguno se repite entre documentos), con su ruta relativa de
    cabecera y una pregunta de ``PREGUNTAS``. ``contar(texto)`` da los tokens y
    ``cortar(texto, k)`` los primeros ``k``."""
    rng = random.Random(semilla)
    rutas = archivos_docs(raiz)
    rng.shuffle(rutas)
    out: list[tuple[str, str, int]] = []
    partes: list[str] = []
    nombres: list[str] = []
    tokens = 0
    for p in rutas:
        if len(out) >= n:
            break
        cuerpo = p.read_text(errors="replace").strip()
        if len(cuerpo) < 400 or not ingles(cuerpo, 0.99):
            continue
        rel = f"docs/{p.relative_to(raiz).as_posix()}"
        pieza = f"## File: {rel}\n\n{cuerpo}"
        t = contar(pieza)
        if tokens + t > maximo:
            pieza = cortar(pieza, maximo - tokens)
            t = contar(pieza)
        partes.append(pieza)
        nombres.append(rel)
        tokens += t
        if tokens >= minimo:
            pregunta = PREGUNTAS[rng.randrange(len(PREGUNTAS))]
            texto = ("Read the following documentation and answer the question at "
                     "the end.\n\n" + "\n\n".join(partes)
                     + f"\n\n---\n\nQuestion: {pregunta}")
            out.append((texto, "fork:" + ",".join(nombres), tokens))
            partes, nombres, tokens = [], [], 0
    return out


def repartir(textos: dict[str, list[tuple[str, str]]], apartados: dict[str, int],
             vueltas: int) -> list[dict]:
    """Las lineas del banco: por tipo, los primeros ``apartados[tipo]`` van apartados
    (vuelta 0) y el resto en rueda por las vueltas 1..``vueltas``."""
    out = []
    for tipo in TIPOS:
        for k, (texto, fuente) in enumerate(textos.get(tipo, [])):
            aparte = k < apartados[tipo]
            out.append({
                "id": f"gc-{PREFIJO[tipo]}-{huella(texto)}", "tipo": tipo,
                "perfil": PERFIL[tipo], "fuente": fuente,
                "messages": [{"role": "user", "content": texto}],
                "apartado": aparte,
                "vuelta": 0 if aparte else 1 + (k - apartados[tipo]) % vueltas})
    ids = [x["id"] for x in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("banco generico: ids repetidos")
    return out


def armar(a, datos: pathlib.Path) -> None:
    from transformers import AutoTokenizer

    rutas = bajar(argparse.Namespace(seco=True, prosa=a.prosa), datos)
    if not all(rutas.values()):
        raise SystemExit(f"faltan archivos en la cache: {comando_bajar(a.prosa)}")
    elegidas = fuentes_de(a.prosa)
    pedidos = {"codigo_suelto": a.n_codigo, "prosa_chat": a.n_prosa,
               "largo": a.n_largo}
    apartados = {"codigo_suelto": a.apartados_codigo, "prosa_chat": a.apartados_prosa,
                 "largo": a.apartados_largo}
    textos: dict[str, list[tuple[str, str]]] = {}
    descartes: dict[str, dict[str, int]] = {}
    for tipo in ("codigo_suelto", "prosa_chat"):
        descartes[tipo] = {}
        textos[tipo] = de_parquet(tipo, FUENTES[elegidas[tipo]], rutas[tipo],
                                  pedidos[tipo], a.semilla, motivos=descartes[tipo])
    tk = AutoTokenizer.from_pretrained(datos / "q4-tok-oficial",
                                       trust_remote_code=True)

    def contar(t: str) -> int:
        return len(tk(t, add_special_tokens=False)["input_ids"])

    def cortar(t: str, k: int) -> str:
        return tk.decode(tk(t, add_special_tokens=False)["input_ids"][:max(k, 0)])

    largos = documentos_largos(pathlib.Path(a.docs), contar, cortar, pedidos["largo"],
                               a.semilla)
    textos["largo"] = [(t, f) for t, f, _ in largos]
    malos = []
    for tipo in TIPOS:
        n = len(textos[tipo])
        bien = n >= (pedidos[tipo] if a.exacto else 0.8 * pedidos[tipo]) \
            and n > apartados[tipo]
        malos += [] if bien else [tipo]
        extra = ""
        if tipo == "largo" and largos:
            tok = [x[2] for x in largos]
            extra = f"; {min(tok):,}..{max(tok):,} tokens de documento"
        if tipo in descartes:
            extra = "; descartes " + ", ".join(
                f"{k} {v}" if v else k for k, v in descartes[tipo].items())[:300]
        fila(f"genericos    {'ok ' if bien else 'MAL'} {tipo}: {n} de {pedidos[tipo]}"
             f" ({apartados[tipo]} apartados, perfil {PERFIL[tipo]}){extra}")
    banco = repartir(textos, apartados, a.vueltas)
    salida = pathlib.Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tmp = salida.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in banco))
    os.replace(tmp, salida)
    from collections import Counter

    por = Counter((x["tipo"], x["vuelta"]) for x in banco)
    fila("reparto      " + "; ".join(
        f"{t} " + ", ".join(f"v{v} {por[(t, v)]}" for v in range(a.vueltas + 1))
        for t in TIPOS) + f" (v0 = apartados) en {salida}")
    if malos:
        raise SystemExit(f"genericos: pocos pedidos de {', '.join(malos)}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    comunes = argparse.ArgumentParser(add_help=False)
    comunes.add_argument("--prosa", choices=PROSA, default="nemotron_v2",
                         help="fuente de la prosa: el split chat de Nemotron v2 "
                         "(pedido del dueno; acceso restringido en HF) o el ultrachat "
                         "de open-perfectblend (en la cache)")
    b = sub.add_parser("bajar", parents=[comunes])
    b.add_argument("--seco", action="store_true",
                   help="no baja: dice si esta en la cache y el comando")
    r = sub.add_parser("armar", parents=[comunes])
    r.add_argument("--salida", required=True)
    r.add_argument("--vueltas", type=int, default=2)
    r.add_argument("--n-codigo", type=int, default=300)
    r.add_argument("--n-prosa", type=int, default=150)
    r.add_argument("--n-largo", type=int, default=50)
    r.add_argument("--apartados-codigo", type=int, default=6)
    r.add_argument("--apartados-prosa", type=int, default=6)
    r.add_argument("--apartados-largo", type=int, default=4)
    r.add_argument("--semilla", type=int, default=SEMILLA)
    r.add_argument("--docs", default=str(RAIZ / "docs"))
    r.add_argument("--exacto", action="store_true",
                   help="MAL con menos pedidos que los pedidos (por defecto, el 80 %%)")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    datos = candado_gpu.datos()
    if a.que == "bajar":
        bajar(a, datos)
    else:
        if a.vueltas < 1:
            raise SystemExit("--vueltas va de 1 en adelante")
        armar(a, datos)


if __name__ == "__main__":
    main()
