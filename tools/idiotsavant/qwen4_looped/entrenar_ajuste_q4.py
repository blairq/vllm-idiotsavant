"""Ajuste LoRA del Qwen4-35B-A3B sobre las ventanas de ``ajuste_datos_q4.py``.

    entrenar_ajuste_q4.py --modo una-placa --base DIR --datos DIR --salida DIR
        [--estado DIR] [--pasos N] [--validar-cada N] [--guardar-cada N] ...

``--modo una-placa``: el modelo entero en bf16 en una placa grande (96 GB o más), con
los módulos de transformers (``Qwen4MoeForConditionalGeneration`` para el checkpoint
publicado, ``Qwen4MoeForCausalLM`` para uno solo de texto) y recálculo por capa
(gradient checkpointing). La tabla de n-gramas de la PLE (unos 41 GB, congelada) queda
en la RAM del anfitrión: su búsqueda manda los ids a la tabla y trae las filas. Nada más
que torch, transformers y safetensors: la LoRA es la de ``adaptador_q4.py`` (dos
matrices por lineal, con el formato de peft en disco), no hace falta peft.

``--modo repartido`` (2 o 3 RTX 3090, expertos en 4 bits) está pendiente: el diseño es
el del informe de la Parte 3; por ahora corta con un error.

Lo que hace, igual que ``train/train.py`` de omp-lora (MIT), con las cifras de la
receta (``receta.json`` sección ``ajuste``):

- LoRA rango 16, alfa 32, dropout 0, sobre las 10 lineales de ``adaptador_q4.MODULOS``
  de cada capa; todo lo demás congelado (expertos enrutados, enrutador, indexador,
  embedding, lm_head, tabla PLE, normas, HC).
- Pérdida: entropía cruzada SOLO en las posiciones cuyo token siguiente tiene máscara 1;
  se juntan esos estados finales y el lm_head corre por tandas de ``--tanda-perdida``
  filas con recálculo, sin armar los logits de 248k de toda la ventana. Un paso junta
  ``--acumulacion`` ventanas y su pérdida es la media sobre todos sus tokens entrenados.
- AdamW (0,9; 0,999), decaimiento ``--peso-decaimiento`` (0 por defecto, como omp-lora),
  tasa con calentamiento lineal de ``--calentamiento`` pasos y coseno hasta
  ``--tasa-min-relativa`` de la tasa; recorte de la norma del gradiente.
- Orden: el de los archivos (``--orden archivo``, como omp-lora) o mezclado por época
  con la semilla (``--orden mezclado``).
- Estado para reanudar en ``--estado`` (por defecto ``SALIDA/estado``) cada
  ``--guardar-cada`` pasos, al terminar y al pasar ``--tiempo-max-min``: el adaptador
  (formato peft), el optimizador, el paso y las semillas. ``ultimo`` dice cuál es; una
  corrida con el mismo ``--estado`` sigue desde ahí si los datos, la base y las
  opciones que cambian la cuenta son las mismas (si no, corta). Quedan los últimos
  ``--conservar``.
- Validación sobre las primeras ``--validar-ventanas`` ventanas apartadas (0: las 72),
  al empezar, cada ``--validar-cada`` pasos y al terminar: pérdida y acierto del argmax
  solo en las posiciones entrenadas.

Filas (``fila ajuste ...``): por paso pérdida, tasa, norma, segundos, tokens por
segundo, memoria pico de la placa (asignada y reservada) y RSS del proceso; por
validación pérdida y acierto; al final un resumen. Además ``SALIDA/metricas.jsonl``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import adaptador_q4 as ad  # noqa: E402
import numpy as np  # noqa: E402
import topk_q4  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

GIB = 2**30


@dataclasses.dataclass
class Ventana:
    id: str
    ids: torch.Tensor  # int64 [T]
    pos: torch.Tensor  # int64 [n]: posiciones cuyo token siguiente se entrena
    tgt: torch.Tensor  # int64 [n]: esos tokens

    @property
    def n(self) -> int:
        return self.pos.numel()


def sha_archivo(ruta: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 22), b""):
            h.update(trozo)
    return h.hexdigest()


def leer_particion(d: pathlib.Path, nombre: str, largo_max: int = 0,
                   limite: int = 0) -> list[Ventana]:
    """Las ventanas de ``P.ids.npy``, ``P.mascara.npy`` y ``P.ventanas.jsonl``. La
    máscara es por token; la posición p entra si el token p+1 tiene máscara 1."""
    ids = np.load(d / f"{nombre}.ids.npy", mmap_mode="r")
    mascara = np.load(d / f"{nombre}.mascara.npy", mmap_mode="r")
    if (ids.shape != mascara.shape or ids.dtype != np.uint32
            or mascara.dtype != np.uint8):
        raise SystemExit(f"{d}/{nombre}: ids uint32 y máscara uint8 del mismo largo")
    out = []
    with open(d / f"{nombre}.ventanas.jsonl", encoding="utf-8") as f:
        for linea in f:
            v = json.loads(linea)
            a, n = int(v["inicio"]), int(v["largo"])
            if a < 0 or a + n > ids.shape[0] or n < 2:
                raise SystemExit(f"{nombre}: ventana {v['id']} fuera de los archivos")
            if largo_max and n > largo_max:
                continue
            m = torch.from_numpy(np.array(mascara[a + 1:a + n], dtype=np.int64))
            pos = m.nonzero().squeeze(1)
            if pos.numel() == 0:
                continue
            t = torch.from_numpy(np.array(ids[a:a + n], dtype=np.int64))
            out.append(Ventana(str(v["id"]), t, pos, t[pos + 1]))
            if limite and len(out) == limite:
                break
    return out


def huella_datos(d: pathlib.Path) -> str:
    """El sha256 de lo que el entrenamiento lee de ``d`` (ids, máscaras, ventanas)."""
    h = hashlib.sha256()
    for p in sorted(d.glob("*.npy")) + sorted(d.glob("*.ventanas.jsonl")):
        h.update(f"{p.name}:{sha_archivo(p)}\n".encode())
    return h.hexdigest()


# ------------------------------------------------------------------ modelo


def clase_modelo(base: pathlib.Path):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    cfg = json.loads((base / "config.json").read_text())
    if "vision_config" in cfg or "text_config" in cfg:
        return q4.Qwen4MoeForConditionalGeneration
    return q4.Qwen4MoeForCausalLM


def nombres_tabla_ple(modelo) -> list[str]:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    return [n + ".ngram_embedding" for n, m in modelo.named_modules()
            if isinstance(m, q4.Qwen4MoeTextNGramEmbedding)]


def cargar_modelo(base: pathlib.Path, dev: torch.device, dtype: torch.dtype,
                  tabla_ple: str, revision: str | None = None):
    """El modelo en ``dev``, con la tabla de n-gramas en la RAM si ``tabla_ple`` es
    "ram" (sin pasar por la placa: con 96 GB no entran las dos cosas)."""
    clase = clase_modelo(base)
    kw = {"dtype": dtype}
    if revision:
        kw["revision"] = revision
    if dev.type == "cuda":
        mapa = {"": str(dev)}
        if tabla_ple == "ram":
            cfg = json.loads((base / "config.json").read_text())
            texto = cfg.get("text_config", cfg)
            raiz = "model.language_model" if clase.__name__.endswith(
                "ConditionalGeneration") else "model"
            for i in texto.get("ple_layer_ids") or []:
                mapa[f"{raiz}.layers.{i - 1}.ple.ple_embedding.ngram_embedding"] = "cpu"
        kw["device_map"] = mapa
    modelo = clase.from_pretrained(base, **kw)
    if dev.type != "cuda":
        modelo = modelo.to(dev)
    for n in nombres_tabla_ple(modelo):
        t = modelo.get_submodule(n)
        lugar = "cpu" if tabla_ple == "ram" else str(dev)
        if t.weight.device.type != torch.device(lugar).type:
            t.to(lugar)
    modelo.config.use_cache = False
    if hasattr(modelo.config, "text_config"):
        modelo.config.text_config.use_cache = False
    return modelo


def recalcular_por_capa(modelo) -> None:
    kw = {"use_reentrant": False}
    if hasattr(modelo, "gradient_checkpointing_enable"):
        modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)
    else:
        modelo.activation_checkpointing_enable(activation_checkpointing_kwargs=kw)


def _ce_suma(h: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")


def perdida_ventana(modelo, v: Ventana, dev: torch.device, tanda: int,
                    con_acierto: bool = False) -> tuple[torch.Tensor, int]:
    """(suma de la entropía cruzada en las posiciones entrenadas, aciertos del argmax
    si ``con_acierto``). El lm_head ve solo esas filas, por tandas."""
    ids = v.ids.to(dev, non_blocking=True)[None]
    pos = v.pos.to(dev, non_blocking=True)
    tgt = v.tgt.to(dev, non_blocking=True)
    h = modelo.model(input_ids=ids, use_cache=False)[0][0].index_select(0, pos)
    return ce_por_tandas(h, tgt, modelo.lm_head.weight, tanda, con_acierto)


def ce_por_tandas(h: torch.Tensor, tgt: torch.Tensor, w: torch.Tensor, tanda: int,
                  con_acierto: bool = False) -> tuple[torch.Tensor, int]:
    """(suma de la entropía cruzada de los estados ``h`` [n, H] contra ``tgt``,
    aciertos del argmax si ``con_acierto``), el lm_head por tandas de filas y, con
    gradiente, con recálculo de cada tanda."""
    total = h.new_zeros((), dtype=torch.float32)
    aciertos = 0
    for i in range(0, h.shape[0], tanda):
        hc, yc = h[i:i + tanda], tgt[i:i + tanda]
        if con_acierto:
            logits = F.linear(hc, w).float()
            total = total + F.cross_entropy(logits, yc, reduction="sum")
            aciertos += int((logits.argmax(-1) == yc).sum())
        elif torch.is_grad_enabled():
            total = total + checkpoint(_ce_suma, hc, yc, w, use_reentrant=False)
        else:
            total = total + _ce_suma(hc, yc, w)
    return total, aciertos


@torch.no_grad()
def evaluar(modelo, ventanas: list[Ventana], dev, tanda: int) -> dict:
    return evaluar_con(lambda v: perdida_ventana(modelo, v, dev, tanda, True),
                       ventanas, modelo.train)


@torch.no_grad()
def evaluar_con(perdida, ventanas: list[Ventana], modo_entrenar) -> dict:
    """``perdida(v)`` da (suma, aciertos) de una ventana; ``modo_entrenar(bool)``."""
    modo_entrenar(False)
    suma = aciertos = n = 0
    for v in ventanas:
        s, a = perdida(v)
        suma += float(s)
        aciertos += a
        n += v.n
    modo_entrenar(True)
    return {"perdida": suma / max(n, 1), "acierto": aciertos / max(n, 1), "tokens": n,
            "ventanas": len(ventanas)}


def tasa_en(paso: int, total: int, a) -> float:
    if paso < a.calentamiento:
        return a.tasa * (paso + 1) / a.calentamiento
    avance = (paso - a.calentamiento) / max(1, total - a.calentamiento)
    rel = a.tasa_min_relativa
    return a.tasa * (rel + (1 - rel) * 0.5 * (1 + math.cos(math.pi * avance)))


def grupos_de(ventanas: list[Ventana], acum: int, epocas: int, orden: str,
              semilla: int) -> list[list[int]]:
    """Índices de ventanas de cada paso, época tras época."""
    out = []
    for e in range(epocas):
        idx = list(range(len(ventanas)))
        if orden == "mezclado":
            random.Random(f"{semilla}:{e}").shuffle(idx)
        out += [idx[i:i + acum] for i in range(0, len(idx), acum)]
    return out


# ------------------------------------------------------------------ memoria


def rss_gib() -> tuple[float, float]:
    """(RSS actual, pico de RSS) del proceso en GiB, de /proc/self/status."""
    v = {}
    try:
        for linea in pathlib.Path("/proc/self/status").read_text().splitlines():
            k, _, resto = linea.partition(":")
            if k in ("VmRSS", "VmHWM"):
                v[k] = int(resto.split()[0]) * 1024 / GIB
    except OSError:
        pass
    return v.get("VmRSS", float("nan")), v.get("VmHWM", float("nan"))


def memoria(devs) -> dict:
    """RSS y, por placa, picos de memoria asignada y reservada; ``placa_pico_gib`` y
    ``placa_reservada_gib`` son el mayor de las placas."""
    devs = devs if isinstance(devs, list | tuple) else [devs]
    rss, pico = rss_gib()
    m = {"rss_gib": round(rss, 1), "rss_pico_gib": round(pico, 1)}
    placas = [d for d in dict.fromkeys(devs) if d.type == "cuda"]
    if placas:
        asig = [round(torch.cuda.max_memory_allocated(d) / GIB, 1) for d in placas]
        res = [round(torch.cuda.max_memory_reserved(d) / GIB, 1) for d in placas]
        m["placa_pico_gib"], m["placa_reservada_gib"] = max(asig), max(res)
        if len(placas) > 1:
            m["placas_pico_gib"], m["placas_reservada_gib"] = asig, res
    return m


def texto_memoria(m: dict) -> str:
    if "placas_pico_gib" in m:
        placa = "placas pico " + ", ".join(
            f"{a} ({r})" for a, r in zip(m["placas_pico_gib"],
                                         m["placas_reservada_gib"], strict=True)) \
            + " GiB (reservada)"
    elif "placa_pico_gib" in m:
        placa = (f"placa pico {m['placa_pico_gib']} GiB (reservada "
                 f"{m['placa_reservada_gib']})")
    else:
        placa = "placa -"
    return f"{placa}; RSS {m['rss_gib']} GiB (pico {m['rss_pico_gib']})"


# ------------------------------------------------------------------ estado


CLAVES_HUELLA = ("modo", "rango", "alfa", "acumulacion", "epocas", "orden", "semilla",
                 "tasa", "tasa_min_relativa", "calentamiento", "peso_decaimiento",
                 "largo_max", "pasos")


def huella_corrida(a, datos: str, base: str) -> dict:
    return {"datos": datos, "base": base,
            **{k: getattr(a, k) for k in CLAVES_HUELLA}}


def huella_base(base: pathlib.Path, *otros: pathlib.Path | None) -> str:
    """sha256 del config y del índice de la base (los pesos los fija su revisión) y,
    en el modo repartido, de los del W4 y del manifiesto de la tabla int4g32m."""
    h = hashlib.sha256()
    for d in (base, *[o for o in otros if o is not None]):
        for n in ("config.json", "model.safetensors.index.json",
                  "ple_int4g32m.json"):
            p = d / n
            if p.exists():
                h.update(f"{d.name}/{n}:{sha_archivo(p)}\n".encode())
    return h.hexdigest()


def guardar_estado(dir_estado: pathlib.Path, paso: int, loras, opt, huella: dict,
                   a, conservar: int) -> pathlib.Path:
    d = dir_estado / f"paso-{paso:05d}"
    tmp = dir_estado / f"paso-{paso:05d}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    ad.guardar(tmp, loras, a.rango, a.alfa, str(a.base_nombre))
    estado = {"paso": paso, "optimizador": opt.state_dict(), "huella": huella,
              "rng_cpu": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available()
              else None}
    torch.save(estado, tmp / "entrenador.pt")
    if d.exists():
        shutil.rmtree(d)
    os.replace(tmp, d)
    marca = dir_estado / "ultimo.tmp"
    marca.write_text(d.name)
    os.replace(marca, dir_estado / "ultimo")
    viejos = sorted(p for p in dir_estado.glob("paso-?????") if p.is_dir())
    for p in viejos[:-conservar] if conservar > 0 else []:
        shutil.rmtree(p)
    return d


def retomar(dir_estado: pathlib.Path, loras, opt, huella: dict) -> int:
    marca = dir_estado / "ultimo"
    if not marca.exists():
        return 0
    d = dir_estado / marca.read_text().strip()
    estado = torch.load(d / "entrenador.pt", map_location="cpu", weights_only=False)
    if estado["huella"] != huella:
        distintas = sorted(k for k in huella if estado["huella"].get(k) != huella[k])
        raise SystemExit(f"{d}: es de otra corrida (distinto: {', '.join(distintas)});"
                         " otro --estado o las mismas opciones")
    ad.cargar_en(loras, d)
    opt.load_state_dict(estado["optimizador"])
    torch.set_rng_state(estado["rng_cpu"])
    if estado["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(estado["rng_cuda"])
    return int(estado["paso"])


# ------------------------------------------------------------------ lazo


def argumentos() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modo", choices=("una-placa", "repartido"), default="una-placa")
    ap.add_argument("--base", type=pathlib.Path, required=True,
                    help="checkpoint bf16 de la base editada")
    ap.add_argument("--base-nombre", default=None,
                    help="id@revisión de la base para el adapter_config")
    ap.add_argument("--datos", type=pathlib.Path, default=None,
                    help="salida de ajuste_datos_q4.py (obligatorio para entrenar)")
    ap.add_argument("--salida", type=pathlib.Path, default=None,
                    help="(obligatorio para entrenar)")
    ap.add_argument("--estado", type=pathlib.Path, default=None,
                    help="carpeta del estado para reanudar [SALIDA/estado]")
    ap.add_argument("--dispositivo", default=None, help="[cuda si hay, si no cpu]")
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--tabla-ple", choices=("ram", "placa"), default="ram")
    ap.add_argument("--rango", type=int, default=16)
    ap.add_argument("--alfa", type=float, default=32.0)
    ap.add_argument("--tasa", type=float, default=1e-4)
    ap.add_argument("--tasa-min-relativa", type=float, default=0.1)
    ap.add_argument("--calentamiento", type=int, default=5)
    ap.add_argument("--peso-decaimiento", type=float, default=0.0)
    ap.add_argument("--recorte", type=float, default=1.0, help="norma del gradiente")
    ap.add_argument("--epocas", type=int, default=1)
    ap.add_argument("--acumulacion", type=int, default=4, help="ventanas por paso")
    ap.add_argument("--pasos", type=int, default=0, help="tope de pasos (0: todos)")
    ap.add_argument("--orden", choices=("archivo", "mezclado"), default="archivo")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--largo-max", type=int, default=20480,
                    help="ventanas más largas quedan fuera")
    ap.add_argument("--limite", type=int, default=0,
                    help="ventanas de entrenamiento a usar (0: todas)")
    ap.add_argument("--tanda-perdida", type=int, default=2048,
                    help="filas del lm_head por tanda")
    ap.add_argument("--guardar-cada", type=int, default=10)
    ap.add_argument("--conservar", type=int, default=3)
    ap.add_argument("--validar-cada", type=int, default=0,
                    help="pasos entre validaciones (0: al empezar y al terminar)")
    ap.add_argument("--validar-ventanas", type=int, default=16, help="0: todas")
    ap.add_argument("--sin-validar", action="store_true")
    ap.add_argument("--tiempo-max-min", type=float, default=0,
                    help="guarda y para después de esto")
    ap.add_argument("--hilos", type=int, default=0, help="hilos de CPU (0: torch)")
    r = ap.add_argument_group("--modo repartido")
    r.add_argument("--w4", type=pathlib.Path, default=None,
                   help="checkpoint W4 servido (capa_NN con los expertos)")
    r.add_argument("--ple4", type=pathlib.Path, default=None,
                   help="carpeta con la tabla PLE int4g32m (ple_int4g32m.json)")
    r.add_argument("--placas", default="cuda:0,cuda:1",
                   help="dispositivos separados por coma (cpu,cpu para probar)")
    r.add_argument("--corte", type=int, default=0,
                   help="primera capa de la segunda placa [capas // 2 + 1]")
    r.add_argument("--entradas", choices=("cpu", "placa"), default="cpu",
                   help="dónde se guardan las entradas de cada capa")
    r.add_argument("--trozo-atencion", type=int, default=512,
                   help="consultas por trozo de la atención rala")
    r.add_argument("--solo-cuenta", action="store_true",
                   help="cuenta de memoria por placa y RAM, sin cargar nada")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = argumentos().parse_args(argv)
    ar = None
    if a.modo == "repartido":
        # importa referencia, que al importarse cambia el top-k: antes de instalar
        import ajuste_repartido_q4 as ar
    # en todos los modos: el desempate del indexador es el del servidor (DECISIONES 56)
    texto_topk = topk_q4.instalar()
    print(f"fila ajuste topk {'ok ' if topk_q4.instalada() else 'MAL'} {texto_topk}",
          flush=True)
    if not topk_q4.instalada():
        raise SystemExit("la selección del indexador no es la del servidor")
    if ar is not None:
        if a.w4 is None or a.ple4 is None:
            raise SystemExit("--modo repartido pide --w4 y --ple4")
        texto = ar.instalar_atencion()
        bien = ar.atencion_instalada()
        print(f"fila ajuste atencion {'ok ' if bien else 'MAL'} {texto}, trozos de "
              f"{a.trozo_atencion}", flush=True)
        if not bien:
            raise SystemExit("la atención rala no quedó instalada")
        if a.solo_cuenta:
            return cuenta(a, ar)
    elif a.solo_cuenta:
        raise SystemExit("--solo-cuenta es del modo repartido")
    if a.datos is None or a.salida is None:
        raise SystemExit("faltan --datos y --salida")
    if a.acumulacion < 1 or a.epocas < 1 or a.rango < 1:
        raise SystemExit("--acumulacion, --epocas y --rango >= 1")
    for n in ("entrenamiento", "validacion"):
        if not (a.datos / f"{n}.ids.npy").is_file() and n == "entrenamiento":
            raise SystemExit(f"no hay {n}.ids.npy en {a.datos}")
    if a.hilos:
        torch.set_num_threads(a.hilos)
    a.base_nombre = a.base_nombre or a.base.name
    dev = torch.device(a.dispositivo
                       or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    cuda = dev.type == "cuda"
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    random.seed(a.semilla)
    torch.manual_seed(a.semilla)
    a.salida.mkdir(parents=True, exist_ok=True)
    dir_estado = a.estado or (a.salida / "estado")
    dir_estado.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    entr = leer_particion(a.datos, "entrenamiento", a.largo_max, a.limite)
    val = []
    if not a.sin_validar and (a.datos / "validacion.ids.npy").is_file():
        val = leer_particion(a.datos, "validacion", a.largo_max, a.validar_ventanas)
    if not entr:
        raise SystemExit("no hay ventanas de entrenamiento con tokens entrenados")
    print(f"fila ajuste datos ok  {len(entr)} ventanas de entrenamiento, "
          f"{sum(v.ids.numel() for v in entr):,} tokens, {sum(v.n for v in entr):,} "
          f"entrenados; {len(val)} de validación; máx "
          f"{max(v.ids.numel() for v in entr):,} tokens ({time.time() - t0:.0f} s)",
          flush=True)

    t0 = time.time()
    gdn = "fla" if importlib.util.find_spec("fla") else "torch (sin fla: lento)"
    if ar is None:
        modelo = cargar_modelo(a.base, dev, dtype, a.tabla_ple)
        loras = ad.poner(modelo, a.rango, a.alfa, a.semilla)
        recalcular_por_capa(modelo)
        devs = [dev]
        congelados = sum(p.numel() for p in modelo.parameters() if not p.requires_grad)
        cfg_texto = getattr(modelo.config, "text_config", modelo.config)
        descripcion = (f"{type(modelo).__name__} en {dev} ({a.dtype})")
        detalle = (f"atención {cfg_texto._attn_implementation}, expertos "
                   f"{getattr(cfg_texto, '_experts_implementation', None)}, GDN {gdn}")

        def paso_ventana(v: Ventana, escala: float) -> float:
            s, _ = perdida_ventana(modelo, v, dev, a.tanda_perdida)
            (s * escala).backward()
            return float(s.detach())

        def evaluar_val() -> dict:
            return evaluar(modelo, val, dev, a.tanda_perdida)

        modo_entrenar = modelo.train
    else:
        placas = [torch.device(p) for p in a.placas.split(",")]
        cuda = placas[0].type == "cuda"
        mr = ar.ModeloRepartido(a.base, a.w4, a.ple4, placas, dtype, a.corte or None,
                                a.entradas, a.trozo_atencion)
        loras = ad.poner(mr.raiz, a.rango, a.alfa, a.semilla)
        devs = mr.placas
        congelados = sum(p.numel() for p in mr.raiz.parameters()
                         if not p.requires_grad)
        congelados += sum(p.numel() for p in mr.final.parameters())
        expertos = sum(b.numel() * b.element_size() for n, b in mr.raiz.named_buffers()
                       if ".mlp.experts." in n and n.rsplit(".", 1)[-1] in
                       ("gu_p", "gu_s", "d_p", "d_s"))
        descripcion = (f"repartido en {', '.join(map(str, placas))} (capas 0-"
                       f"{mr.corte - 1} | {mr.corte}-{len(mr.capas) - 1}, cabeza en "
                       f"{mr.dev_final}; {a.dtype})")
        detalle = (f"expertos W4 de {a.w4.name} ({expertos / GIB:.2f} GiB "
                   f"empaquetados, rotación moe bloque {mr.rot_moe[0]} y down_proj "
                   f"bloque {mr.rot_down[0]}), tabla PLE int4g32m de {a.ple4.name} "
                   f"por mmap, atención {ar.ATENCION}, GDN {gdn}, entradas de capa en "
                   f"{a.entradas}")

        def paso_ventana(v: Ventana, escala: float) -> float:
            return mr.perdida_y_gradiente(v, escala, a.tanda_perdida)

        def evaluar_val() -> dict:
            return evaluar_con(lambda v: mr.perdida(v, a.tanda_perdida, True), val,
                               mr.train)

        modo_entrenar = mr.train
    params = ad.parametros(loras)
    n_entr = sum(p.numel() for p in params)
    print(f"fila ajuste modelo ok  {descripcion}, {len(loras)} lineales con LoRA "
          f"r{a.rango} a{a.alfa:g}, {n_entr:,} entrenables, {congelados:,} congelados; "
          f"{detalle}; carga {time.time() - t0:.0f} s; "
          f"{texto_memoria(memoria(devs))}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.tasa, betas=(0.9, 0.999),
                            weight_decay=a.peso_decaimiento, fused=cuda)

    grupos = grupos_de(entr, a.acumulacion, a.epocas, a.orden, a.semilla)
    total = min(len(grupos), a.pasos) if a.pasos else len(grupos)
    huella = huella_corrida(a, huella_datos(a.datos), huella_base(a.base, a.w4, a.ple4))
    paso = retomar(dir_estado, loras, opt, huella)
    if paso:
        print(f"fila ajuste retoma ok  desde el paso {paso} de {total} "
              f"({dir_estado / (dir_estado / 'ultimo').read_text().strip()})",
              flush=True)
    meta = {"versiones": {"torch": torch.__version__,
                          "transformers": __import__("transformers").__version__},
            "placa": [torch.cuda.get_device_name(d) for d in devs] if cuda else None,
            "pasos_total": total, "huella": huella, "lineales": len(loras),
            "entrenables": n_entr}
    (a.salida / f"meta-paso{paso}.json").write_text(json.dumps(meta, indent=1))
    metricas = open(a.salida / "metricas.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def anotar(rec: dict) -> None:
        metricas.write(json.dumps(rec) + "\n")
        metricas.flush()

    def validar(en: int) -> None:
        if not val:
            return
        t = time.time()
        r = evaluar_val()
        r["segundos"] = round(time.time() - t, 1)
        anotar({"validacion": en, **r})
        print(f"fila ajuste validacion paso {en} ok  pérdida {r['perdida']:.4f}, "
              f"acierto {r['acierto']:.4f} en {r['tokens']:,} tokens de "
              f"{r['ventanas']} ventanas ({r['segundos']} s)", flush=True)

    if paso == 0:
        validar(0)
    inicio, hechos, tiempos, tokens_s, perdidas = time.time(), 0, [], [], []
    picos: dict[str, float] = {}
    modo_entrenar(True)
    while paso < total:
        grupo = [entr[i] for i in grupos[paso]]
        n_tok = sum(v.n for v in grupo)
        if cuda:
            for d in devs:
                torch.cuda.reset_peak_memory_stats(d)
                torch.cuda.synchronize(d)
        t = time.time()
        suma = 0.0
        for v in grupo:
            suma += paso_ventana(v, 1.0 / n_tok)
        norma = float(torch.nn.utils.clip_grad_norm_(params, a.recorte))
        tasa = tasa_en(paso, total, a)
        for g in opt.param_groups:
            g["lr"] = tasa
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cuda:
            for d in devs:
                torch.cuda.synchronize(d)
        dt = time.time() - t
        paso += 1
        hechos += 1
        ent = sum(v.ids.numel() for v in grupo)
        mem = memoria(devs)
        for k in ("placa_pico_gib", "placa_reservada_gib"):
            if k in mem:
                picos[k] = max(picos.get(k, 0.0), mem[k])
        for k in ("placas_pico_gib", "placas_reservada_gib"):
            if k in mem:
                picos[k] = [max(x, y) for x, y in
                            zip(picos.get(k, mem[k]), mem[k], strict=True)]
        perdida = suma / n_tok
        tiempos.append(dt)
        tokens_s.append(ent / dt)
        perdidas.append(perdida)
        bien = math.isfinite(perdida) and math.isfinite(norma)
        if not topk_q4.instalada():
            raise SystemExit(f"paso {paso}: la selección del indexador cambió: "
                             f"{topk_q4.descripcion()}")
        anotar({"paso": paso, "perdida": perdida, "tasa": tasa, "norma": norma,
                "ventanas": len(grupo), "tokens": ent, "entrenados": n_tok,
                "max_ventana": max(v.ids.numel() for v in grupo),
                "segundos": round(dt, 2), "tokens_s": round(ent / dt),
                "indexador": dict(topk_q4.EMPATES), **mem})
        print(f"fila ajuste paso {paso}/{total} {'ok ' if bien else 'MAL'} pérdida "
              f"{perdida:.4f} (n {n_tok:,}) tasa {tasa:.2e} norma {norma:.3f}; "
              f"{dt:.1f} s, {ent / dt:,.0f} tok/s ({ent:,} tokens, ventana máx "
              f"{max(v.ids.numel() for v in grupo):,}); {texto_memoria(mem)}",
              flush=True)
        if not bien:
            raise SystemExit(f"paso {paso}: pérdida o norma no finitas")
        sin_tiempo = a.tiempo_max_min and time.time() - inicio > a.tiempo_max_min * 60
        if (a.guardar_cada and paso % a.guardar_cada == 0) or paso == total \
                or sin_tiempo:
            d = guardar_estado(dir_estado, paso, loras, opt, huella, a, a.conservar)
            print(f"fila ajuste estado ok  paso {paso} en {d}", flush=True)
        if a.validar_cada and paso % a.validar_cada == 0 and paso != total:
            validar(paso)
        if sin_tiempo:
            print(f"fila ajuste tiempo ok  pasaron {a.tiempo_max_min} min: guardado "
                  f"en el paso {paso}; otra corrida con el mismo --estado sigue",
                  flush=True)
            break
    if paso == total:
        validar(paso)
        ad.guardar(a.salida / "adaptador", loras, a.rango, a.alfa, str(a.base_nombre))
    if hechos:
        mem = memoria(devs) | picos
        med = sorted(tiempos)[len(tiempos) // 2]
        print(f"fila ajuste resumen {'ok ' if paso == total else '---'} {hechos} pasos "
              f"en esta corrida (hasta el {paso} de {total}); s/paso mediana {med:.1f}"
              f", tok/s mediana {sorted(tokens_s)[len(tokens_s) // 2]:,.0f}; pérdida "
              f"{perdidas[0]:.4f} -> {perdidas[-1]:.4f}; {texto_memoria(mem)}; "
              f"{topk_q4.texto_empates()} (con el recálculo, cada consulta cuenta 2 "
              "veces en el entrenamiento)"
              + ("; adaptador en " + str(a.salida / "adaptador")
                 if paso == total else ""), flush=True)
    metricas.close()
    return 0


def cuenta(a, ar) -> int:
    """``--solo-cuenta``: la memoria del modo repartido por placa y en RAM, de las
    cabeceras (pesos, exactos) y de la fórmula de ``ar.cuenta_memoria``
    (activaciones, ESTIMADAS), sin cargar pesos."""
    n = len(a.placas.split(","))
    c = ar.cuenta_memoria(a.base, a.w4, a.ple4, n, a.corte or None, a.largo_max,
                          a.rango, a.tanda_perdida, a.entradas)
    print(f"fila ajuste cuenta ok  ESTIMADA para ventanas de {c['largo']:,} tokens, "
          f"corte {c['corte']}: expertos W4 {c['expertos_gib']:.2f} GiB, resto de las "
          f"capas {c['resto_capas_gib']:.2f}, cabeza {c['cabeza_gib']:.2f}; LoRA "
          f"{c['lora_parametros']:,} parámetros", flush=True)
    for r, p in enumerate(c["placas"]):
        print(f"fila ajuste cuenta placa {r} ok  capas {p['capas']}: pesos "
              f"{p['pesos_gib']:.2f} + LoRA y Adam {p['lora_gib']:.2f} + entradas "
              f"{p['entradas_gib']:.2f} + activaciones (estimadas) "
              f"{p['activaciones_gib']:.2f} = {p['total_gib']:.2f} GiB (estimado)",
              flush=True)
    print(f"fila ajuste cuenta ram ok  entradas de capa {c['ram']['entradas_gib']:.2f}"
          f" GiB + tabla PLE por mmap {c['ram']['tabla_ple_mmap_gib']:.2f} GiB (caché "
          "de páginas, solo las filas leídas) (estimado)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
