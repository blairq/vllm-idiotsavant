"""Carpeta servible del repo de Hugging Face del Qwen4, armada desde la candidata con
ENLACES DUROS (mismo disco, cero espacio extra). No escribe nada en datos/.

    repo_hf_q4.py armar     --destino DIR [--fuente CARPETA_DE_DATOS]
    repo_hf_q4.py verificar --destino DIR [--fuente CARPETA_DE_DATOS]

``--fuente`` (p. ej. ``q4-rdsm-w4r368-ple4``, la salida de ``lora_q4.py armar``): el
checkpoint, ``cabeza/`` y ``dflash2/`` salen de esa carpeta en vez de la candidata.

Disposicion (la de la ficha del repo, seccion Serving): el checkpoint y el tokenizer en la
raiz (``--tokenizer`` = la raiz), la cabeza int8rg en ``cabeza/``
(``VLLM_Q4_LM_HEAD_INT8_DIR``) y el borrador DFlash2 en ``dflash2/``. Fuentes:
``datos/<CANDIDATA modelo>`` (cada enlace simbolico resuelto a su archivo real), la
cabeza ``<fuente de la tabla PLE>-cabeza`` y el borrador con el tap
``datos/t/q4-dflash2-attn_in_next``. Archivos chicos propios, no enlazados: los .json
con rutas absolutas a datos/ (``ple_int4g32m.json`` y los dos de la cabeza: quedan
relativas a datos; son procedencia, el servidor no las usa para encontrar nada) y
``dflash2/config.json`` (el del borrador con ``tap_hc``).

``verificar``: una fila por archivo (inodo igual al de la fuente, o el archivo propio
como se espera), sha256 de config.json y del indice, cabeceras de cada .safetensors
(tensores, tipos, formas y desplazamientos) y la huella de receta_q4 contra la de la
candidata. Ultima fila ``repo_hf ok|MAL``; con MAL sale con 1.
"""

import argparse
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import candado_gpu  # noqa: E402
import receta_q4  # noqa: E402
from llaves_q4 import CANDIDATA  # noqa: E402

TAP = "attn_in_next"
CABEZA = ("lm_head_int8rg.safetensors", "lm_head_int8rg.json", "hess_lm_head.pt.json")
# La cabeza de 4 bits (PN139) no se publica: se sirve la int8 de cabeza/.
FUERA = ("lm_head_int4.safetensors",)
MANIFIESTO = "ple_int4g32m.json"


def fuentes(datos: pathlib.Path, fuente: str | None = None
            ) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """(modelo, cabeza, borrador). Con ``fuente`` (carpeta de datos/ ya armada con
    ``cabeza/`` y ``dflash2/`` adentro, como la salida de ``lora_q4.py armar``) las
    tres salen de ella; sin ``fuente``, de la candidata."""
    if fuente:
        modelo = datos / fuente
        return modelo, modelo / "cabeza", modelo / "dflash2"
    modelo = datos / CANDIDATA["modelo"]
    fuente_ple = json.loads((modelo / MANIFIESTO).read_text())["fuente"]
    return modelo, pathlib.Path(fuente_ple + "-cabeza"), datos / "t" / f"q4-dflash2-{TAP}"


def sin_rutas(f: pathlib.Path, datos: pathlib.Path) -> bytes | None:
    """El .json con cada ruta absoluta a datos/ cambiada por la ruta relativa a datos
    (procedencia: ninguna se usa para encontrar archivos), o None si no tiene."""
    if f.suffix != ".json":
        return None
    prefijo = str(datos.resolve()) + "/"
    texto = f.read_text()
    if prefijo not in texto:
        return None
    meta = json.loads(texto, object_hook=lambda d: {
        k: v[len(prefijo):] if isinstance(v, str) and v.startswith(prefijo) else v
        for k, v in d.items()})
    if prefijo in json.dumps(meta):
        raise SystemExit(f"{f}: ruta a datos/ fuera de un valor de texto")
    return (json.dumps(meta, indent=1, ensure_ascii=False) + "\n").encode()


def plan(datos: pathlib.Path, destino: pathlib.Path,
         fuente: str | None = None) -> list[tuple]:
    """(destino, fuente real a enlazar o None, contenido propio o None)."""
    modelo, cabeza, borrador = fuentes(datos, fuente)
    pares = [(destino / f.name, f) for f in sorted(modelo.iterdir())
             if f.is_file() and f.name not in FUERA]
    pares += [(destino / "cabeza" / n, cabeza / n) for n in CABEZA]
    filas = []
    for dst, f in pares:
        propio = sin_rutas(f, datos)
        filas.append((dst, None, propio) if propio else (dst, f.resolve(), None))
    cfg = json.loads((borrador / "config.json").read_text())
    if cfg.get("dflash_config", {}).get("tap_hc") != TAP:
        raise SystemExit(f"{borrador}/config.json no declara tap_hc={TAP}")
    filas.append((destino / "dflash2" / "config.json", None,
                  (borrador / "config.json").read_bytes()))
    filas.append((destino / "dflash2" / "model.safetensors",
                  (borrador / "model.safetensors").resolve(), None))
    return filas


def mismo_inodo(a: pathlib.Path, b: pathlib.Path) -> bool:
    sa, sb = a.stat(), b.stat()
    return (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino)


def armar(datos: pathlib.Path, destino: pathlib.Path,
          fuente: str | None = None) -> int:
    hechos = ya = 0
    for dst, src, propio in plan(datos, destino, fuente):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            raise SystemExit(f"{dst} es un enlace simbolico: no se pisa")
        if src is not None:
            if dst.exists():
                if not mismo_inodo(dst, src):
                    raise SystemExit(f"{dst} existe y no es el mismo archivo que {src}")
                ya += 1
                continue
            if dst.parent.stat().st_dev != src.stat().st_dev:
                raise SystemExit(f"{dst} y {src} estan en discos distintos")
            os.link(src, dst)
        else:
            if dst.exists():
                if dst.read_bytes() != propio:
                    raise SystemExit(f"{dst} existe con otro contenido: no se pisa")
                ya += 1
                continue
            dst.write_bytes(propio)
        hechos += 1
    print(f"armado ok  {hechos} nuevos, {ya} ya estaban, en {destino}")
    return verificar(datos, destino, fuente)


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cabecera(p: pathlib.Path) -> dict:
    with p.open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def verificar(datos: pathlib.Path, destino: pathlib.Path,
              fuente: str | None = None) -> int:
    malas = 0

    def fila(ok: bool, texto: str) -> None:
        nonlocal malas
        malas += not ok
        print(f"{'ok ' if ok else 'MAL'} {texto}")

    modelo, _, _ = fuentes(datos, fuente)
    for dst, src, propio in plan(datos, destino, fuente):
        rel = dst.relative_to(destino)
        if not dst.is_file() or dst.is_symlink():
            fila(False, f"{rel}: falta (o es un enlace simbolico)")
        elif src is not None:
            fila(mismo_inodo(dst, src), f"{rel}: inodo {dst.stat().st_ino} "
                 f"{'=' if mismo_inodo(dst, src) else '!='} {src}")
        else:
            fila(dst.read_bytes() == propio, f"{rel}: archivo propio "
                 f"{'como se espera' if dst.read_bytes() == propio else 'DISTINTO'}")
    for n in ("config.json", "model.safetensors.index.json"):
        a, b = sha(destino / n), sha(modelo / n)
        fila(a == b, f"sha256 {n} {a[:12]} {'=' if a == b else '!='} {b[:12]}")
    tensores = 0
    for f in sorted(modelo.glob("*.safetensors")):
        if f.name in FUERA:
            continue
        ca, cb = cabecera(destino / f.name), cabecera(f)
        tensores += len(cb) - ("__metadata__" in cb)
        if ca != cb:
            fila(False, f"cabecera {f.name}: tensores, formas o desplazamientos distintos")
    fila(True, f"cabeceras {tensores} tensores revisados")
    h = receta_q4.huella_checkpoint(destino)
    hc = receta_q4.huella_checkpoint(modelo, FUERA)
    fila(h == hc, f"huella {h} (candidata sin {', '.join(FUERA)}: {hc})")
    tap = json.loads((destino / "dflash2" / "config.json").read_text())
    fila(tap.get("dflash_config", {}).get("tap_hc") == TAP, f"dflash2 tap_hc {TAP}")
    print(f"repo_hf {'ok ' if not malas else 'MAL'} {destino} ({malas} filas MAL)")
    return 1 if malas else 0


NO_SUBIR = ("**/__pycache__/**", "*.pyc", "*.log", ".cache/**", "reproducir/trabajo/**",
            "reproducir/.venv/**", "reproducir/.cache/**", "reproducir/fork/**")


def subir(destino: pathlib.Path, repo: str, excluir: list[str]) -> int:
    """Sube la carpeta a un repo PRIVADO de Hugging Face (respaldo), con el token ya
    guardado por ``hf auth``. Xet se cuelga en esta red: va por LFS clasico."""
    orden = ["hf", "upload-large-folder", repo, str(destino), "--repo-type", "model",
             "--private"]
    for e in (*NO_SUBIR, *excluir):
        orden += ["--exclude", e]
    print("subir", " ".join(orden), flush=True)
    r = subprocess.run(orden, env={**os.environ, "HF_HUB_DISABLE_XET": "1"})
    print(f"repo_hf subir {'ok' if r.returncode == 0 else 'MAL'} {repo} "
          f"(codigo {r.returncode})", flush=True)
    return r.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("accion", choices=("armar", "verificar", "subir"))
    ap.add_argument("--destino", required=True, type=pathlib.Path)
    ap.add_argument("--fuente", help="armar/verificar: carpeta de datos/ ya armada "
                    "(con cabeza/ y dflash2/) en vez de la candidata, p. ej. "
                    "q4-rdsm-w4r368-ple4")
    ap.add_argument("--repo", help="subir: CUENTA/NOMBRE del repo privado")
    ap.add_argument("--excluir", action="append", default=[],
                    help="subir: patron extra a dejar fuera (repetible)")
    a = ap.parse_args()
    if a.accion == "subir":
        if not a.repo:
            raise SystemExit("subir pide --repo CUENTA/NOMBRE")
        sys.exit(subir(a.destino.resolve(), a.repo, a.excluir))
    datos = candado_gpu.datos()
    destino = a.destino.resolve()
    if datos.resolve() in (destino, *destino.parents):
        raise SystemExit("el destino no va dentro de datos/")
    if a.fuente and not (datos / a.fuente).is_dir():
        raise SystemExit(f"--fuente {a.fuente}: no es una carpeta de {datos}")
    sys.exit((armar if a.accion == "armar" else verificar)(datos, destino, a.fuente))


if __name__ == "__main__":
    main()
