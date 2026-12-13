"""LoRA sobre el Qwen4: mezclar, armar la carpeta servible y verificarla (CPU).

    lanzar_q4.py herramienta lora --fondo -- mezclar --nombre rdsm \\
        --lora RUTA_ADAPTADOR[:PESO] [--lora OTRO:PESO ...]
    (cuantizar con cuantizar_q4.py, ver evaluacion/README.md)
    lanzar_q4.py herramienta lora --fondo -- armar --fuente datos/q4-rdsm-w4r368
    lanzar_q4.py herramienta lora --fondo -- verificar datos/q4-rdsm-w4r368-ple4

- ``mezclar``: suma ``(alpha/r) * peso * B @ A`` de cada adaptador a los pesos BF16 de
  ``--base`` (``datos/q4-base``) y escribe ``datos/q4-NOMBRE-bf16``: solo se reescriben
  los shards tocados; los demas archivos van como enlaces simbolicos a la base. Cada
  tensor reescrito se relee y se compara contra la suma en float32.
- ``armar``: ``datos/<fuente>-ple4`` con enlaces duros: las capas y archivos chicos
  de la fuente (sin ``lm_head_int4``), y la tabla PLE int4g32m (``resto-*``, config,
  indice y manifiesto) de ``datos/q4-w4r368-ple4``, que solo se reusa si el resto, el
  config y el indice de la fuente son byte a byte los de ``datos/q4-w4r368`` (el LoRA
  no toca la PLE); ``cabeza/`` de ``datos/q4-w4r368-cabeza`` y ``dflash2/`` del repo
  HF: la disposicion de ``repo_hf_q4.py``.
- ``verificar``: todas las capas, sin NaN/Inf en ningun tensor flotante, sin
  ``lm_head_int4``, la cabeza int8 valida (``lm_head_int8_q4.validar``) y la tabla
  int4g32m (``convertir_ple_q4.verificar``), los expertos byte a byte iguales a los de
  ``datos/q4-w4r368`` y en cada capa algun tensor de atencion/GDN distinto.

Nunca escribe dentro de ``q4-w4r368*``, ``q4-base``, ``q4-bf16``, ``q4-heretic`` ni
del repo HF (``proteger``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))

import candado_gpu  # noqa: E402

# La carpeta del repo de Hugging Face (Q4_REPO_HF; por defecto ~/Proyectos/hf/...).
HF = pathlib.Path(os.environ.get(
    "Q4_REPO_HF",
    pathlib.Path.home() / "Proyectos" / "hf" / "qwen4-35b-a3b-idiotsavant"))
PROTEGIDAS = ("q4-w4r368", "q4-base", "q4-bf16", "q4-heretic")
REF = "q4-w4r368"
PLE4 = "q4-w4r368-ple4"
CABEZA = "q4-w4r368-cabeza"
PLE_ARCHIVOS = ("config.json", "model.safetensors.index.json", "ple_int4g32m.json")
FLOTANTES = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}
ATENCION = (".self_attn.", ".linear_attn.")


def fila(texto: str) -> None:
    print(f"fila {texto}", flush=True)


def proteger(destino: pathlib.Path, datos: pathlib.Path,
             hf: pathlib.Path = HF) -> pathlib.Path:
    """``destino`` resuelto; corta si cae dentro de una carpeta protegida."""
    d = destino.resolve()
    prohibidas = [hf.resolve()] + [datos.resolve() / n for n in PROTEGIDAS]
    for p in prohibidas:
        if d == p or p in d.parents:
            raise SystemExit(f"{d}: dentro de {p}, que no se escribe")
    for p in datos.resolve().iterdir() if datos.is_dir() else ():
        if p.name.startswith(REF) and (d == p or p in d.parents):
            raise SystemExit(f"{d}: dentro de {p} ({REF}*), que no se escribe")
    return d


def cabecera(ruta: pathlib.Path) -> dict:
    with ruta.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def sha(ruta: pathlib.Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for trozo in iter(lambda: f.read(1 << 24), b""):
            h.update(trozo)
    return h.hexdigest()


# --- mezclar ----------------------------------------------------------------------

def clave_base(lk: str, mapa: dict) -> str:
    s = lk.removeprefix("base_model.model.") + ".weight"
    for c in (s, s.replace("model.layers.", "model.language_model.layers.", 1)):
        if c in mapa:
            return c
    raise SystemExit(f"la clave del LoRA {lk} no esta en la base ({s})")


def mezclar(a, datos: pathlib.Path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base = pathlib.Path(a.base).resolve()
    salida = proteger(datos / f"q4-{a.nombre}-bf16", datos)
    if salida.exists():
        raise SystemExit(f"{salida} ya existe: no se pisa")
    mapa = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"]
    deltas: dict[str, list] = {}
    for spec in a.lora:
        ruta, _, peso = spec.partition(":")
        peso = float(peso) if peso else 1.0
        cfg = json.loads((pathlib.Path(ruta) / "adapter_config.json").read_text())
        escala = float(cfg["lora_alpha"]) / float(cfg["r"]) * peso
        sd = load_file(str(pathlib.Path(ruta) / "adapter_model.safetensors"))
        pares: dict[str, dict] = {}
        for k, v in sd.items():
            for fin, cual in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
                if k.endswith(fin):
                    pares.setdefault(k[:-len(fin)], {})[cual] = v
                    break
            else:
                raise SystemExit(f"{ruta}: clave inesperada {k}")
        for lk, ab in pares.items():
            if set(ab) != {"A", "B"}:
                raise SystemExit(f"{ruta}: {lk} sin A o sin B")
            deltas.setdefault(clave_base(lk, mapa), []).append(
                (ab["A"], ab["B"], escala))
        fila(f"adaptador    ok  {ruta}: {len(pares)} modulos, r {cfg['r']}, alpha "
             f"{cfg['lora_alpha']}, peso {peso}, escala {escala:.4f}")
    por_shard: dict[str, list[str]] = {}
    for k in deltas:
        por_shard.setdefault(mapa[k], []).append(k)
    salida.mkdir(parents=True)
    for nombre in sorted(os.listdir(base)):
        if nombre not in por_shard:
            os.symlink(base / nombre, salida / nombre)
    peor = 0.0
    for sh in sorted(por_shard):
        sd = load_file(str(base / sh))
        esperado = {}
        for k in por_shard[sh]:
            w = sd[k]
            acc = w.to(torch.float32)
            for A, B, esc in deltas[k]:
                d = (B.to(torch.float32) @ A.to(torch.float32)) * esc
                if d.shape != w.shape:
                    raise SystemExit(f"{k}: delta {tuple(d.shape)} y peso "
                                     f"{tuple(w.shape)}")
                acc.add_(d)
            if not torch.isfinite(acc).all():
                raise SystemExit(f"{k}: NaN/Inf despues de sumar el LoRA")
            sd[k] = acc.to(w.dtype)
            esperado[k] = acc
        save_file(sd, str(salida / sh), metadata={"format": "pt"})
        with safe_open(str(salida / sh), "pt") as f:
            for k, acc in esperado.items():
                err = (f.get_tensor(k).to(torch.float32) - acc).abs().max().item()
                tol = acc.abs().max().item() * 2 ** -7 + 1e-6  # redondeo a bf16
                peor = max(peor, err / max(tol, 1e-12))
                if err > tol:
                    raise SystemExit(f"{sh}/{k}: releido difiere {err:.3e} > "
                                     f"{tol:.3e}")
        fila(f"shard        ok  {sh}: {len(por_shard[sh])} modulos reescritos")
    fila(f"mezclar      ok  {salida}: {len(deltas)} modulos en {len(por_shard)}/"
         f"{len(set(mapa.values()))} shards; releido dentro de la tolerancia bf16 "
         f"(peor {peor:.2f} de la tolerancia)")


# --- armar ------------------------------------------------------------------------

def enlazar(origen: pathlib.Path, destino: pathlib.Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    os.link(origen.resolve(), destino)


def armar(a, datos: pathlib.Path, hf: pathlib.Path = HF) -> pathlib.Path:
    fuente = pathlib.Path(a.fuente).resolve()
    salida = proteger(pathlib.Path(a.salida) if a.salida
                      else fuente.with_name(fuente.name + "-ple4"), datos, hf)
    if salida.exists():
        raise SystemExit(f"{salida} ya existe: no se pisa")
    ref, ple4 = datos / REF, datos / PLE4
    restos = sorted(p.name for p in fuente.glob("resto-*"))
    if not restos or restos != sorted(p.name for p in ref.glob("resto-*")):
        raise SystemExit(f"los resto-* de {fuente} no son los de {ref}")
    distintos = [n for n in restos + list(PLE_ARCHIVOS[:2])
                 if sha(fuente / n) != sha(ref / n)]
    if distintos:
        raise SystemExit(f"{distintos} de {fuente} difieren de {ref}: la tabla de "
                         f"{ple4} no vale, convertir con convertir_ple_q4")
    fila(f"resto        ok  {len(restos)} resto-*, config e indice de {fuente.name} "
         f"byte a byte iguales a {REF}: se reusa la tabla int4g32m de {PLE4}")
    salida.mkdir(parents=True)
    for p in sorted(fuente.iterdir()):
        n = p.name
        if (p.is_file() and not n.startswith("resto-") and n not in PLE_ARCHIVOS
                and n != "lm_head_int4.safetensors" and not n.startswith("informe")):
            enlazar(p, salida / n)
    for p in sorted(ple4.glob("resto-*")):
        enlazar(p, salida / p.name)
    for n in PLE_ARCHIVOS:
        enlazar(ple4 / n, salida / n)
    for n in ("lm_head_int8rg.safetensors", "lm_head_int8rg.json",
              "hess_lm_head.pt.json"):
        enlazar(datos / CABEZA / n, salida / "cabeza" / n)
    for n in ("config.json", "model.safetensors"):
        enlazar(hf / "dflash2" / n, salida / "dflash2" / n)
    fila(f"armar        ok  {salida}: {len(list(salida.rglob('*')))} entradas "
         "(enlaces duros; nada copiado)")
    return salida


# --- verificar --------------------------------------------------------------------

def tensores(carpeta: pathlib.Path) -> dict[str, pathlib.Path]:
    mapa = json.loads((carpeta / "model.safetensors.index.json").read_text())[
        "weight_map"]
    return {k: carpeta / v for k, v in mapa.items()}


def bytes_de(ruta: pathlib.Path, nombre: str) -> bytes:
    with ruta.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        i, j = h[nombre]["data_offsets"]
        f.seek(8 + n + i)
        return f.read(j - i)


def verificar(carpeta: pathlib.Path, datos: pathlib.Path) -> list[str]:
    import torch
    from safetensors import safe_open

    import convertir_ple_q4
    from vllm.idiotsavant import lm_head_int8_q4

    malos: list[str] = []
    cfg = json.loads((carpeta / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    capas = int(tc["num_hidden_layers"])
    nuevos, viejos = tensores(carpeta), tensores(datos / REF)
    faltan = sorted({str(p.name) for p in nuevos.values() if not p.is_file()})
    if faltan:
        return [f"el indice nombra archivos que no estan: {faltan[:5]}"]
    for i in range(capas):
        if not any(f".layers.{i}." in k for k in nuevos):
            malos.append(f"falta la capa {i}")
    if (carpeta / "lm_head_int4.safetensors").exists() or any(
            "lm_head_int4" in k for k in nuevos):
        malos.append("hay lm_head_int4")
    if tc.get("ple_formato", cfg.get("ple_formato")) != "int4g32m":
        malos.append("config sin ple_formato int4g32m")
    malos += [f"ple: {x}" for x in convertir_ple_q4.verificar(carpeta)]
    try:
        lm_head_int8_q4.validar(carpeta / "cabeza", carpeta, int(tc["vocab_size"]),
                                int(tc["hidden_size"]))
    except (SystemExit, Exception) as e:
        malos.append(f"cabeza int8: {e}")
    tap = json.loads((carpeta / "dflash2" / "config.json").read_text()).get(
        "dflash_config", {}).get("tap_hc")
    if not tap:
        malos.append("dflash2/config.json sin tap_hc")
    no_finitos, revisados = [], 0
    for ruta in sorted(set(nuevos.values())):
        h = cabecera(ruta)
        with safe_open(str(ruta), "pt") as f:
            for k, meta in h.items():
                if meta["dtype"] not in FLOTANTES:
                    continue
                t = f.get_tensor(k)
                revisados += 1
                if not torch.isfinite(t.to(torch.float32)).all():
                    no_finitos.append(k)
    if no_finitos:
        malos.append(f"NaN/Inf en {len(no_finitos)}: {no_finitos[:5]}")
    expertos = [k for k in nuevos if ".experts." in k]
    if not expertos or set(expertos) != {k for k in viejos if ".experts." in k}:
        malos.append("los tensores de expertos no son los de " + REF)
    distintos_exp = [k for k in expertos
                     if bytes_de(nuevos[k], k) != bytes_de(viejos[k], k)]
    if distintos_exp:
        malos.append(f"{len(distintos_exp)} tensores de expertos distintos de {REF}: "
                     f"{distintos_exp[:3]}")
    sin_cambio = []
    for i in range(capas):
        att = [k for k in nuevos if f".layers.{i}." in k
               and any(x in k for x in ATENCION) and k in viejos]
        if not any(bytes_de(nuevos[k], k) != bytes_de(viejos[k], k) for k in att):
            sin_cambio.append(i)
    if sin_cambio:
        malos.append(f"capas sin ningun tensor de atencion/GDN distinto de {REF}: "
                     f"{sin_cambio}")
    fila(f"verificar    {'ok ' if not malos else 'MAL'} {carpeta}: {capas} capas, "
         f"{revisados} tensores flotantes sin NaN/Inf revisados, {len(expertos)} de "
         f"expertos iguales a {REF}, tap {tap}"
         + (f"; {'; '.join(malos)}" if malos else ""))
    return malos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    m = sub.add_parser("mezclar")
    m.add_argument("--nombre", required=True, help="sale datos/q4-NOMBRE-bf16")
    m.add_argument("--lora", action="append", required=True,
                   help="carpeta del adaptador PEFT[:peso] (repetible)")
    m.add_argument("--base", default=None, help="BF16 (por defecto datos/q4-base)")
    r = sub.add_parser("armar")
    r.add_argument("--fuente", required=True, help="la salida de cuantizar_q4")
    r.add_argument("--salida", help="por defecto FUENTE-ple4")
    v = sub.add_parser("verificar")
    v.add_argument("carpeta", type=pathlib.Path)
    a = ap.parse_args()
    datos = candado_gpu.datos()
    if a.que == "mezclar":
        a.base = a.base or str(datos / "q4-base")
        mezclar(a, datos)
    elif a.que == "armar":
        salida = armar(a, datos)
        if verificar(salida, datos):
            raise SystemExit("la carpeta armada no pasa la verificacion")
    elif verificar(a.carpeta.resolve(), datos):
        raise SystemExit("la carpeta no pasa la verificacion")


if __name__ == "__main__":
    main()
