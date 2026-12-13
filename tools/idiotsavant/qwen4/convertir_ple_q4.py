"""Convierte la tabla PLE de un checkpoint FP8 (escala global) a int4g32m.

El formato y las cuentas estan en ``vllm/idiotsavant/ple_int4g32m.py`` (DECISIONES
fila 32); son bit a bit los de ``--ple-variante int4g32m`` de simular_w4a8.py.

``--destino`` es una carpeta NUEVA (si existe, error); la fuente no se toca:

- los .safetensors con trozos de la tabla se reescriben: cada trozo
  ``...ngram_embedding.shard_K.weight`` pasa a u8 [filas, bytes_fila] con el mismo
  nombre, ``...ngram_embedding.weight_scale`` se va y el resto de los tensores se
  copia byte a byte;
- los demas archivos de la fuente (pesos, tokenizador) quedan como enlaces;
- ``config.json`` lleva ``ple_formato: int4g32m`` y ``ple_fp8: false`` en el config
  de texto; el indice pierde la escala global;
- ``ple_int4g32m.json``: el sha256 de cada trozo fuente (sus bytes F8_E4M3), del
  convertido y de config.json de la fuente, la escala global y las filas en cero.

Por trozos y de a ``--filas`` filas: la memoria no pasa de ~1 GiB mas la cache de
paginas (correr bajo ``systemd-run --user --scope -p MemoryMax=16G``).

``--verificar DESTINO``: relee los trozos convertidos, los valida y compara su sha256
con el del manifiesto.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import time

import torch

from vllm.idiotsavant import ple_int4g32m as fmt

MANIFIESTO = "ple_int4g32m.json"
TROZO = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
ESCALA = re.compile(r"ngram_embedding\.weight_scale$")
BLOQUE = 64 << 20


def cabecera(ruta: pathlib.Path) -> tuple[dict, int]:
    """(cabecera de safetensors, desplazamiento de los datos)."""
    with ruta.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def leer(ruta: pathlib.Path, base: int, ini: int, fin: int) -> bytes:
    with ruta.open("rb") as f:
        f.seek(base + ini)
        return f.read(fin - ini)


def escala_global(fuente: pathlib.Path, mapa: dict) -> float:
    claves = [k for k in mapa if ESCALA.search(k)]
    if len(claves) != 1:
        raise SystemExit(f"la fuente tiene {len(claves)} escalas globales de la PLE")
    ruta = fuente / mapa[claves[0]]
    cab, base = cabecera(ruta)
    e = cab[claves[0]]
    if e["dtype"] != "BF16":
        raise SystemExit(f"escala global en {e['dtype']}, se esperaba BF16")
    crudo = leer(ruta, base, *e["data_offsets"])
    return float(torch.frombuffer(bytearray(crudo), dtype=torch.bfloat16)[0].float())


def convertir_trozo(crudo: bytes, forma: list, escala: float, filas: int):
    """Bytes F8_E4M3 [n, d] -> (u8 [n, bytes_fila], filas en cero). Las filas en fp32
    como las lee la simulacion: valor E4M3 por la escala global, en fp32."""
    n, d = forma
    f8 = torch.frombuffer(bytearray(crudo), dtype=torch.uint8).view(n, d)
    out = torch.empty(n, fmt.bytes_fila(d), dtype=torch.uint8)
    ceros = 0
    e = torch.tensor(escala, dtype=torch.float32)
    for i in range(0, n, filas):
        x = f8[i : i + filas].view(torch.float8_e4m3fn).float() * e
        out[i : i + filas], c = fmt.empaquetar(x)
        ceros += c
    motivo = fmt.validar(out, d)
    if motivo is not None:
        raise SystemExit(f"el trozo convertido no valida: {motivo}")
    return out, ceros


def escribir(destino: pathlib.Path, fuente: pathlib.Path, claves: list, cab: dict,
             base: int, nuevos: dict) -> None:
    """Un .safetensors con las `claves` de la fuente en su orden: las de `nuevos`
    (u8) en su lugar, el resto byte a byte."""
    salida, desde = {}, 0
    for k in claves:
        if k in nuevos:
            t = nuevos[k]
            salida[k] = {"dtype": "U8", "shape": list(t.shape),
                         "data_offsets": [desde, desde + t.numel()]}
            desde += t.numel()
        else:
            ini, fin = cab[k]["data_offsets"]
            salida[k] = dict(cab[k], data_offsets=[desde, desde + fin - ini])
            desde += fin - ini
    if "__metadata__" in cab:
        salida = {"__metadata__": cab["__metadata__"], **salida}
    txt = json.dumps(salida, separators=(",", ":")).encode()
    txt += b" " * (-len(txt) % 8)
    with destino.open("wb") as f, fuente.open("rb") as g:
        f.write(struct.pack("<Q", len(txt)) + txt)
        for k in claves:
            if k in nuevos:
                f.write(nuevos[k].numpy().tobytes())
                continue
            ini, fin = cab[k]["data_offsets"]
            g.seek(base + ini)
            while ini < fin:
                b = g.read(min(BLOQUE, fin - ini))
                f.write(b)
                ini += len(b)


def convertir(fuente, destino, filas: int = 262_144, avance=print) -> dict:
    fuente, destino = pathlib.Path(fuente).resolve(), pathlib.Path(destino)
    if destino.exists():
        raise SystemExit(f"{destino} ya existe: el destino es una carpeta nueva")
    if destino.resolve().is_relative_to(fuente):
        raise SystemExit("el destino no puede quedar dentro de la fuente")
    indice = json.loads((fuente / "model.safetensors.index.json").read_text())
    mapa = indice["weight_map"]
    trozos = {k: int(TROZO.search(k).group(1)) for k in mapa if TROZO.search(k)}
    if not trozos:
        raise SystemExit("la fuente no tiene trozos de la tabla PLE")
    escala = escala_global(fuente, mapa)
    config = json.loads((fuente / "config.json").read_text())
    texto = config.get("text_config", config)
    if texto.get("ple_formato"):
        raise SystemExit(f"la fuente ya es ple_formato={texto['ple_formato']}")
    archivos_ple = sorted({mapa[k] for k in trozos} | {
        mapa[k] for k in mapa if ESCALA.search(k)})
    destino.mkdir(parents=True)
    man = {"formato": fmt.FORMATO, "fuente": str(fuente), "escala_global": escala,
           "config_fuente_sha256": hashlib.sha256(
               (fuente / "config.json").read_bytes()).hexdigest(),
           "trozos": {}}
    t0 = time.time()
    for nombre in archivos_ple:
        ruta = fuente / nombre
        cab, base = cabecera(ruta)
        claves = sorted((k for k in cab if k != "__metadata__"),
                        key=lambda k: cab[k]["data_offsets"][0])
        nuevos = {}
        for k in claves:
            if k in trozos:
                e = cab[k]
                if e["dtype"] != "F8_E4M3" or len(e["shape"]) != 2:
                    raise SystemExit(f"{k}: {e['dtype']} {e['shape']}, no F8 [n, d]")
                crudo = leer(ruta, base, *e["data_offsets"])
                nuevos[k], ceros = convertir_trozo(crudo, e["shape"], escala, filas)
                man["trozos"][str(trozos[k])] = {
                    "clave": k, "filas": e["shape"][0], "dim": e["shape"][1],
                    "bytes_fila": fmt.bytes_fila(e["shape"][1]), "filas_cero": ceros,
                    "fuente_sha256": hashlib.sha256(crudo).hexdigest(),
                    "sha256": hashlib.sha256(nuevos[k].numpy().tobytes()).hexdigest(),
                    "archivo": nombre}
                del crudo
        claves = [k for k in claves if not ESCALA.search(k)]
        escribir(destino / nombre, ruta, claves, cab, base, nuevos)
        avance(f"{nombre}: {len(nuevos)} trozos, {time.time() - t0:.0f} s")
        del nuevos
    if len(man["trozos"]) != len(trozos):
        raise SystemExit(f"convertidos {len(man['trozos'])} de {len(trozos)} trozos")
    for f in sorted(fuente.iterdir()):
        if f.name in archivos_ple or f.name in ("config.json",
                                                "model.safetensors.index.json"):
            continue
        os.symlink(f.resolve(), destino / f.name)
    texto["ple_formato"], texto["ple_fp8"] = fmt.FORMATO, False
    (destino / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    indice["weight_map"] = {k: v for k, v in mapa.items() if not ESCALA.search(k)}
    (destino / "model.safetensors.index.json").write_text(
        json.dumps(indice, indent=2) + "\n")
    (destino / MANIFIESTO).write_text(json.dumps(man, indent=1) + "\n")
    return man


def verificar(destino) -> list[str]:
    """Lo que no coincide con el manifiesto (vacio si todo bien)."""
    destino = pathlib.Path(destino)
    man = json.loads((destino / MANIFIESTO).read_text())
    fallas = []
    for k, t in sorted(man["trozos"].items(), key=lambda kv: int(kv[0])):
        ruta = destino / t["archivo"]
        cab, base = cabecera(ruta)
        e = cab[t["clave"]]
        crudo = leer(ruta, base, *e["data_offsets"])
        if hashlib.sha256(crudo).hexdigest() != t["sha256"]:
            fallas.append(f"trozo {k}: sha256 distinto del manifiesto")
            continue
        f = torch.frombuffer(bytearray(crudo), dtype=torch.uint8).view(e["shape"])
        motivo = fmt.validar(f, t["dim"])
        if motivo is not None:
            fallas.append(f"trozo {k}: {motivo}")
    return fallas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fuente", help="checkpoint con la tabla PLE en FP8")
    ap.add_argument("--destino", help="carpeta nueva")
    ap.add_argument("--filas", type=int, default=262_144,
                    help="filas por paso dentro de un trozo")
    ap.add_argument("--verificar", metavar="DESTINO")
    a = ap.parse_args()
    if a.verificar:
        fallas = verificar(a.verificar)
        print("\n".join(fallas) or "ok: los trozos validan y coinciden con el "
              "manifiesto")
        sys.exit(1 if fallas else 0)
    if not (a.fuente and a.destino):
        ap.error("--fuente y --destino (o --verificar)")
    man = convertir(a.fuente, a.destino, a.filas)
    print(f"ok: {len(man['trozos'])} trozos en {a.destino}")


if __name__ == "__main__":
    main()
