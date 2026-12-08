"""Fusiona un adaptador LoRA (formato peft) en la base bf16: W += (alfa / r) B A.

    fusionar_ajuste_q4.py --base DIR --adaptador DIR --salida DIR [--completo]

La cuenta va en fp32 por tensor (``W.float() + escala * (B @ A)``) y se guarda en el
dtype de W. Solo se leen y escriben los tensores que el adaptador toca (en la base
editada del 35B: unos 1,4 G parámetros, 2,8 GB en bf16); el resto se enlaza.

Dos formas de salida:

- por índice (por defecto): los tensores tocados van a archivos nuevos
  ``ajuste-NNNNN.safetensors``; los demás archivos de la base son enlaces simbólicos y
  ``model.safetensors.index.json`` apunta cada tensor tocado a su archivo nuevo. Los
  shards enlazados siguen teniendo la versión vieja de esos tensores: sirve para lo que
  lee por el índice (``referencia.Pesos``, que usan la rotación y ``cuantizar_q4.py``),
  NO para cargadores que leen todos los tensores de cada archivo (``from_pretrained``
  de transformers, vLLM): con ellos usar ``--completo``.
- ``--completo``: cada shard con algún tensor tocado se reescribe entero con el tensor
  nuevo (el mismo nombre y las mismas claves); los demás se enlazan. Es un checkpoint
  completo; ocupa lo que esos shards (casi toda la base).

Antes de escribir se comprueba que en el disco de ``--salida`` queden al menos
``--libre-min-gib`` libres después. ``manifiesto_ajuste.json`` lleva el sha256 del
adaptador, del índice de la base y de cada archivo escrito, la escala y, por tensor, el
cambio relativo ||dW|| / ||W||. Filas ``fila fusion ...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import shutil
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import adaptador_q4 as ad  # noqa: E402
import torch  # noqa: E402

INDICE = "model.safetensors.index.json"
GIB = 2**30
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}


def sha_archivo(ruta: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 22), b""):
            h.update(trozo)
    return h.hexdigest()


def mapa_base(base: pathlib.Path) -> dict[str, str]:
    """tensor -> archivo de la base (índice, o el único model.safetensors)."""
    if (base / INDICE).exists():
        return json.loads((base / INDICE).read_text())["weight_map"]
    from safetensors import safe_open

    with safe_open(str(base / "model.safetensors"), "pt") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


def fusionado(W: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
              escala: float) -> tuple[torch.Tensor, float]:
    """(W + escala B A en el dtype de W, ||dW|| / ||W||). La cuenta va en fp32, o en
    fp64 si W, A o B lo están."""
    if W.shape != (B.shape[0], A.shape[1]):
        raise SystemExit(f"forma {tuple(W.shape)} contra B {tuple(B.shape)} y A "
                         f"{tuple(A.shape)}")
    cuenta = torch.promote_types(torch.promote_types(W.dtype, A.dtype),
                                 torch.promote_types(B.dtype, torch.float32))
    d = escala * (B.to(cuenta) @ A.to(cuenta))
    nuevo = (W.to(cuenta) + d).to(W.dtype)
    return nuevo, float(d.norm() / W.to(cuenta).norm().clamp_min(1e-30))


def enlazar(origen: pathlib.Path, destino: pathlib.Path) -> None:
    destino.symlink_to(origen.resolve(), target_is_directory=origen.is_dir())


def argumentos() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=pathlib.Path, required=True)
    ap.add_argument("--adaptador", type=pathlib.Path, required=True)
    ap.add_argument("--salida", type=pathlib.Path, required=True)
    ap.add_argument("--completo", action="store_true",
                    help="reescribir enteros los shards tocados")
    ap.add_argument("--libre-min-gib", type=float, default=60.0)
    ap.add_argument("--trozo-gib", type=float, default=2.0,
                    help="tamaño de cada archivo nuevo (por índice)")
    return ap


def main(argv: list[str] | None = None) -> int:
    from safetensors import safe_open
    from safetensors.torch import save_file

    a = argumentos().parse_args(argv)
    if a.salida.exists():
        raise SystemExit(f"{a.salida} ya existe: la salida es una carpeta nueva")
    cfg, pares = ad.leer(a.adaptador)
    escala = float(cfg["lora_alpha"]) / float(cfg["r"])
    mapa = mapa_base(a.base)
    faltan = sorted(n for n in pares if n + ".weight" not in mapa)
    if faltan:
        raise SystemExit(f"la base no tiene {len(faltan)} lineales del adaptador "
                         f"(p. ej. {faltan[0]}.weight)")
    tocadas = {n + ".weight": n for n in pares}
    por_archivo: dict[str, list[str]] = {}
    for k in sorted(tocadas):
        por_archivo.setdefault(mapa[k], []).append(k)
    tocados_bytes = archivos_bytes = 0
    for archivo, claves in por_archivo.items():
        with safe_open(str(a.base / archivo), "pt") as f:
            for k in claves:
                s = f.get_slice(k)
                tocados_bytes += math.prod(s.get_shape()) * BYTES[s.get_dtype()]
        archivos_bytes += (a.base / archivo).stat().st_size
    escribir = archivos_bytes if a.completo else tocados_bytes
    libre = shutil.disk_usage(a.salida.parent if a.salida.parent.exists()
                              else pathlib.Path.cwd()).free
    if (libre - escribir) / GIB < a.libre_min_gib:
        raise SystemExit(f"escribir {escribir / GIB:.1f} GiB dejaría "
                         f"{(libre - escribir) / GIB:.1f} GiB libres (< "
                         f"{a.libre_min_gib} GiB)")
    print(f"fila fusion entrada ok  {len(pares)} lineales, escala {escala:g}, "
          f"{len(por_archivo)} shards de la base con tensores tocados; se escriben "
          f"unos {escribir / GIB:.1f} GiB "
          f"({'completo' if a.completo else 'por índice'})", flush=True)

    a.salida.mkdir(parents=True)
    cambios: dict[str, float] = {}
    escritos: dict[str, str] = {}
    nuevo_mapa = dict(mapa)
    if a.completo:
        for archivo, claves in sorted(por_archivo.items()):
            t = {}
            with safe_open(str(a.base / archivo), "pt") as f:
                meta = f.metadata() or {}
                for k in f.keys():  # noqa: SIM118
                    t[k] = f.get_tensor(k)
            for k in claves:
                A, B = pares[tocadas[k]]
                t[k], cambios[k] = fusionado(t[k], A, B, escala)
            save_file(t, str(a.salida / archivo), metadata=meta or {"format": "pt"})
            escritos[archivo] = sha_archivo(a.salida / archivo)
            del t
    else:
        lote: dict[str, torch.Tensor] = {}
        n_lote = 0

        def volcar() -> None:
            nonlocal lote, n_lote
            if not lote:
                return
            n_lote += 1
            nombre = f"ajuste-{n_lote:05d}.safetensors"
            save_file(lote, str(a.salida / nombre), metadata={"format": "pt"})
            escritos[nombre] = sha_archivo(a.salida / nombre)
            for k in lote:
                nuevo_mapa[k] = nombre
            lote = {}

        tope = a.trozo_gib * GIB
        for archivo, claves in sorted(por_archivo.items()):
            with safe_open(str(a.base / archivo), "pt") as f:
                for k in claves:
                    A, B = pares[tocadas[k]]
                    lote[k], cambios[k] = fusionado(f.get_tensor(k), A, B, escala)
                    if sum(v.numel() * v.element_size() for v in lote.values()) > tope:
                        volcar()
        volcar()
    for p in sorted(a.base.iterdir()):
        if p.name == INDICE or (a.salida / p.name).exists():
            continue
        enlazar(p, a.salida / p.name)
    if (a.base / INDICE).exists():
        indice = json.loads((a.base / INDICE).read_text())
        indice["weight_map"] = dict(sorted(nuevo_mapa.items()))
        (a.salida / INDICE).write_text(json.dumps(indice, indent=2) + "\n")
    elif not a.completo:
        raise SystemExit("la base sin índice solo se fusiona con --completo")
    manifiesto = {
        "adaptador": {n: sha_archivo(a.adaptador / n) for n in (ad.CONFIG, ad.PESOS)},
        "base_indice": sha_archivo(a.base / INDICE) if (a.base / INDICE).exists()
        else None,
        "escala": escala, "r": cfg["r"], "lora_alpha": cfg["lora_alpha"],
        "modo": "completo" if a.completo else "indice",
        "escritos": escritos,
        "cambio_relativo": dict(sorted(cambios.items())),
    }
    (a.salida / "manifiesto_ajuste.json").write_text(
        json.dumps(manifiesto, indent=1, sort_keys=True) + "\n")
    rel = sorted(cambios.values())
    print(f"fila fusion salida ok  {len(cambios)} tensores fusionados en "
          f"{len(escritos)} archivos; cambio relativo mediana "
          f"{rel[len(rel) // 2]:.2e}, máx {rel[-1]:.2e}; {a.salida}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
