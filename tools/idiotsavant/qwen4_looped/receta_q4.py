"""Fila ``receta`` de pruebas_q4.py y perfil_q4.py con ``--candidata``: lo servido
contra lo decidido.

Lo decidido esta en ``llaves_q4.CANDIDATA`` (y, igual, en el bloque ``candidata`` de
docs/idiotsavant/qwen4_looped/DECISIONES.md: tests/idiotsavant/test_decisiones_q4.py
falla si se desincronizan). Con el servidor arriba se mira su registro, el checkpoint
servido y el entorno con que se levanto:

* lm_head: los dos rangos con la clase del Qwen4 (``ParallelLMHeadQ4Bf16``), peso bf16
  y sin PN139 (``[Q4 lm_head]`` de vllm/idiotsavant/lm_head_q4.py). PN139 o int4: MAL.
* HC: la receta de la lectura de 1 fila (``[HC int8] rango R: ... 1 fila por X``):
  ``w8fh`` (pesos int8, entrada en fp16) salvo que diga SK-81 con ``w8a8h16``.
* checkpoint: el que nombra la linea de argumentos de vLLM y su huella (config.json y
  las cabeceras de los safetensors) contra la anotada.
* KV: las capas QSA ligaron la KV int8 (``[Q4 KV int8] ... KV int8 N B por token``).
* tabla PLE: el formato en el checkpoint (por el dtype del primer trozo) y que leyo
  SK-51.
* llaves: las ``VLLM_Q4_*`` prendidas en el entorno del servidor, ni de mas ni de menos.

Una pieza servida igual a la decidida es ``ok``; una que todavia se sirve como antes
porque su kernel esta en desarrollo (``PENDIENTES``) es ``AVISO`` y sale en cada
corrida; cualquier otra cosa es ``MAL`` y la corrida no vale (se corta despues de
anotar todas).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct

import registro_servidor

TP = 2
# Lo que todavia se sirve distinto de lo decidido, a sabiendas: {pieza: {servido:
# (desde, lo que lo cierra, archivo que aparece al unirlo o "")}}. El archivo es del
# arbol o, si empieza con datos/, de la carpeta de datos (candado_gpu.datos()). Cuando
# existe, test_decisiones_q4.py falla hasta que se saque de aca: desde ahi
# lo servido viejo es MAL (y se actualiza DECISIONES.md en el mismo commit).
PENDIENTES = {
    # SK-81 ya esta en el arbol (unida 07-12, apagada): lo cierra --hc-a8 en la
    # candidata, que no cambia en la union (test_decisiones_q4 lo vigila).
    "hc": {"w8fh": ("2026-12-07", "--hc-a8 (SK-81, unida 07-12) en llaves_q4.CANDIDATA, "
                    "despues de su medida", "")},
    # La tabla ya esta convertida (datos/q4-w4r368-ple4, 07-12) y SK-90 unido: lo
    # cierra --ple-int4 en la candidata, que no cambia en la union.
    "ple": {"fp8": ("2026-12-07", "--ple-int4 (SK-90 sobre datos/q4-w4r368-ple4) en "
                    "llaves_q4.CANDIDATA, despues de su medida", "")},
}


def _pendiente(pieza: str, servido: str) -> str:
    desde, cierra, _ = PENDIENTES[pieza][servido]
    return f"pendiente desde {desde}, lo cierra {cierra}"


def huella_checkpoint(d: pathlib.Path) -> str:
    """sha256 (12) de config.json y de la cabecera de cada .safetensors (nombres,
    formas, tipos y desplazamientos de los tensores), en orden de nombre de archivo.
    No lee los pesos: cambia si se rehace el checkpoint con otra receta."""
    h = hashlib.sha256((d / "config.json").read_bytes())
    for f in sorted(d.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h.update(f.name.encode() + fh.read(n))
    return h.hexdigest()[:12]


# U8: la fila int4g32m empaquetada (72 B, DECISIONES fila 32; ple_int4g32m.py).
FORMATOS_PLE = {"F8_E4M3": "fp8", "I8": "int8", "BF16": "bf16", "U8": "int4g32m"}


def formato_ple(d: pathlib.Path) -> str:
    """Formato de la tabla de n-gramas del checkpoint segun el dtype de su primer trozo
    (``FORMATOS_PLE``; el dtype tal cual si no esta ahi, '' si no hay tabla)."""
    mapa = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    patron = re.compile(r"ngram_embedding\.shard_0\.weight$")
    claves = sorted(k for k in mapa if patron.search(k))
    if not claves:
        return ""
    with (d / mapa[claves[0]]).open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        dtype = json.loads(fh.read(n))[claves[0]]["dtype"]
    return FORMATOS_PLE.get(dtype, dtype)


def modelo_servido(texto: str) -> str:
    m = re.search(r"non-default args: \{'model_tag': '([^']*)'", texto)
    return m.group(1) if m else ""


def _marca(pieza: str, servido: str, decidido: str) -> str:
    if servido == decidido:
        return "ok "
    return "AVISO" if servido in PENDIENTES.get(pieza, {}) else "MAL"


def revisar_texto(texto: str, entorno: dict, candidata: dict, esperadas: set[str],
                  huella: str, ple: str) -> list[tuple[str, str]]:
    """[(marca, fila)] de la receta: ``texto`` el registro del servidor, ``entorno``
    las variables con que se levanto, ``esperadas`` las VLLM_Q4_* de la candidata,
    ``huella`` y ``ple`` las del checkpoint servido."""
    filas = []
    # lm_head
    por_rango = dict(re.findall(r"Worker_TP(\d+).*?\[Q4 lm_head\] (.*)", texto))
    bien = (set(por_rango) == {str(r) for r in range(TP)} and all(
        "clase ParallelLMHeadQ4Bf16" in d and "torch.bfloat16" in d and "PN139 no" in d
        for d in por_rango.values()))
    int4 = any("PN139 si" in d or "int4" in d.lower() for d in por_rango.values())
    servido = "bf16" if bien else ("int4 (PN139)" if int4 else "?")
    filas.append((_marca("lm_head", servido, candidata["lm_head"]),
                  f"lm_head {servido}, decidido {candidata['lm_head']} "
                  f"({len(por_rango)} rangos)"))
    # HC
    recetas = {"w8a8h16" if "w8a8h16" in uno else pesos for pesos, uno in re.findall(
        r"\[HC int8\] rango \d+: \d+ lecturas con pesos (\S+) .*1 fila por (.*)",
        texto)}
    hc = recetas.pop() if len(recetas) == 1 else ("?" if not recetas else "varias")
    m = _marca("hc", hc, candidata["hc"])
    filas.append((m, f"HC {hc}, decidida {candidata['hc']}"
                  + (f": {_pendiente('hc', hc)}" if m == "AVISO" else "")))
    # checkpoint
    ruta = modelo_servido(texto)
    nombre = pathlib.PurePath(ruta).name if ruta else "?"
    ok = nombre == candidata["modelo"] and huella == candidata["huella"]
    filas.append(("ok " if ok else "MAL",
                  f"checkpoint {nombre} huella {huella}, decidido {candidata['modelo']}"
                  f" {candidata['huella']}"))
    # KV
    ligadas = len(re.findall(r"\[Q4 KV int8\] \S+ rank \d+: KV int8 \d+ B por token",
                             texto))
    kv = "int8" if ligadas else "bf16"
    filas.append((_marca("kv", kv, candidata["kv"]),
                  f"KV {kv} ({ligadas} capas ligadas entre los {TP} rangos), decidida "
                  f"{candidata['kv']}"))
    # tabla PLE
    sk51 = len(re.findall(r"\[SK-51\] PLE \S+ por sk51", texto))
    m = _marca("ple", ple, candidata["ple"])
    filas.append((m if sk51 else "MAL",
                  f"PLE {ple or '?'} por sk51 en {sk51} rangos, decidida "
                  f"{candidata['ple']}"
                  + (f": {_pendiente('ple', ple)}" if m == "AVISO" else "")))
    # llaves
    prendidas = {k for k, v in entorno.items() if k.startswith("VLLM_Q4_") and v == "1"}
    de_mas, faltan = sorted(prendidas - esperadas), sorted(esperadas - prendidas)
    filas.append(("ok " if not (de_mas or faltan) else "MAL",
                  f"llaves {len(prendidas)} prendidas; de mas {de_mas or '-'}, "
                  f"faltan {faltan or '-'}"))
    return filas


def revisar(log: pathlib.Path, panel, datos: pathlib.Path, entorno: dict,
            candidata: dict, esperadas: set[str]) -> None:
    """Anota una fila ``receta`` por pieza y corta si alguna es MAL. Los AVISO quedan
    tambien en ``panel.avisos``: ``Panel.cerrar`` los repite al final de la corrida."""
    texto = registro_servidor.leer(log)
    ruta = modelo_servido(texto)
    d = pathlib.Path(ruta) if ruta else datos / candidata["modelo"]
    huella = huella_checkpoint(d) if (d / "config.json").is_file() else "?"
    ple = formato_ple(d) if (d / "model.safetensors.index.json").is_file() else ""
    filas = revisar_texto(texto, entorno, candidata, esperadas, huella, ple)
    for marca, fila in filas:
        panel.anotar(f"receta       {marca} {fila}")
        if marca == "AVISO" and isinstance(getattr(panel, "avisos", None), list):
            panel.avisos.append(f"receta       AVISO {fila}")
    malas = [f for m, f in filas if m == "MAL"]
    if malas:
        raise SystemExit("--candidata: lo servido no es lo decidido ("
                         f"{'; '.join(malas)}): ver {log} y "
                         "docs/idiotsavant/qwen4_looped/DECISIONES.md")
