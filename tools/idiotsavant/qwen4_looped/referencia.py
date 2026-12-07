"""Referencia de Qwen4-35B-A3B capa por capa: una capa en la placa, estados en disco.

El BF16 (114 GB, 41 de ellos la tabla PLE) no entra en 2x24 GiB. Se carga UNA capa por
vez (tensor por tensor, del safetensors a la placa), se pasan todas las ventanas y se
descarta. La cuenta no se reescribe: son los modulos de transformers
(`models/qwen4_moe`) llamados en el orden de `Qwen4MoeTextModel.forward`, con los pesos
en el dtype de --dtype como los deja `from_pretrained(dtype=...)`. El embedding y la
tabla PLE se leen por filas con mmap y nunca enteros; la tabla puede venir del repo FP8
oficial (--ple: 20 GB en F8_E4M3 con su escala, la que usa el modelo servido), y
entonces los shards BF16 de la tabla no hace falta bajarlos.

    python3 tools/idiotsavant/qwen4_looped/referencia.py --modelo /datos/q4-bf16 \
        --ple /datos/q4-fp8 --ventanas eval.npy --trabajo /datos/ref --salida ref.npz
    python3 tools/idiotsavant/qwen4_looped/referencia.py ... --ref ref.npz  # con KL

--ventanas es un .npy int [N, L] (el de calibracion_q4.py). Sale un .npz con, para cada
ventana y posicion p (predice el token p+1): top_ids [N, L-1, K] int32, top_lp
[N, L-1, K] float16, lp_real [N, L-1] float32 y siguiente [N, L] (argmax). Si existe
<ventanas>_resp.npy (tokens de respuesta al final de cada ventana), informa tambien
solo sobre esas posiciones.

Retomable: <trabajo>/estado.json lista los pasos hechos; cada paso deja su estado en
<trabajo>/<paso>.npy hasta que ningun paso posterior lo necesita.

PLAN 0.3a: generar con transformers (modelo entero, descargado a disco) la continuacion
greedy de un prompt de P tokens, guardar prompt + continuacion como ventana [1, L] y
pasarla con --greedy P: cuenta en cuantas posiciones el argmax de aca es ese token.

Para mirar o cambiar lo que entra a cada lineal (cresta, ruteo, simulador W4A8) estan
los observadores: ver `Observador` y `FAMILIAS`.
"""

import argparse
import dataclasses
import functools
import gc
import hashlib
import json
import mmap as _mmap
import os
import pathlib
import re
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edicion import Edicion  # noqa: E402

_topk_de_transformers = q4.select_topk_indices
# Consultas del indexador en este proceso: cuantas tuvieron mas grupos que presupuesto
# (eligen) y en cuantas de esas el ultimo elegido empata con el primero que no entra.
EMPATES = {"consultas": 0, "eligen": 0, "empatan": 0}


def _topk_estable(scores, budget, deterministic=False):
    """El puntaje del indexador pasa por una ReLU y empata en cero; ``topk`` rompe el
    empate distinto segun la forma del tensor (secuencia entera o token por token).
    La referencia lo fija: gana el grupo de indice menor."""
    k = min(budget, scores.shape[-1])
    EMPATES["consultas"] += scores[..., 0].numel()
    if scores.shape[-1] > k:
        orden = scores.sort(dim=-1, descending=True).values
        afuera = orden[..., k]
        elige = afuera > float("-inf")
        EMPATES["eligen"] += int(elige.sum())
        EMPATES["empatan"] += int((elige & (orden[..., k - 1] == afuera)).sum())
    return _topk_de_transformers(scores, budget, True)


q4.select_topk_indices = _topk_estable

DTYPES = {
    "bf16": (torch.bfloat16, np.int16),
    "fp16": (torch.float16, np.float16),
    "fp32": (torch.float32, np.float32),
}
_NUMPY = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F8_E4M3": np.uint8}

# Lineal (nombre dentro de la capa) -> familia de entrada. Las de una misma familia
# reciben el mismo tensor; los expertos, las filas de los tokens que les tocan.
FAMILIAS = {
    "attn_hyper_connection.input_mix_weight_down": "xn_attn",
    "attn_hyper_connection.block_inject_weight": "xn_attn",
    "attn_hyper_connection.input_mix_weight_up": "up_attn",
    "linear_attn.in_proj_qkv": "in_proj_qkvz",
    "linear_attn.in_proj_z": "in_proj_qkvz",
    "linear_attn.in_proj_a": "in_proj_qkvz",
    "linear_attn.in_proj_b": "in_proj_qkvz",
    "linear_attn.out_proj": "out_proj",
    "self_attn.q_proj": "qkv_proj",
    "self_attn.k_proj": "qkv_proj",
    "self_attn.v_proj": "qkv_proj",
    "self_attn.indexer.index_qk_proj": "indexer",
    "self_attn.o_proj": "o_proj",
    "mlp_hyper_connection.input_mix_weight_down": "xn_mlp",
    "mlp_hyper_connection.block_inject_weight": "xn_mlp",
    "mlp_hyper_connection.input_mix_weight_up": "up_mlp",
    "mlp.gate": "moe",
    "mlp.experts.gate_up_proj": "moe",
    "mlp.shared_expert.gate_proj": "moe",
    "mlp.shared_expert.up_proj": "moe",
    "mlp.shared_expert_gate": "moe",
    "mlp.experts.down_proj": "down_proj",
    "mlp.shared_expert.down_proj": "down_proj_comp",
    "ple.key_proj": "ple",
    "ple.value_proj": "ple",
    "hyper_connection_mixer.input_mix_weight_down": "xn_final",
    "hyper_connection_mixer.input_mix_weight_up": "up_final",
    "lm_head": "lm_head",
}


def soltar_paginas(ruta) -> None:
    """Saca de la cache de paginas un archivo ya escrito (y bajado) o ya leido: en un
    scope con MemoryMax la cache de los estados cuenta contra el limite."""
    if not hasattr(os, "posix_fadvise") or not os.path.exists(ruta):
        return
    fd = os.open(ruta, os.O_RDONLY)
    try:
        os.fdatasync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def soltar_filas(mm: np.memmap, s0: int, s1: int, escrito: bool = False) -> None:
    """Saca de la cache (y del mapeo del proceso) las filas s0..s1-1 del primer eje
    de un memmap: con estados de 17 GB (256 ventanas) la cache de un paso solo ya
    llenaba un scope de 16G. Con `escrito`, primero las baja al disco."""
    import mmap as _mmap

    m = getattr(mm, "_mmap", None)
    if m is None or s1 <= s0 or not hasattr(os, "posix_fadvise"):
        return
    fila = int(np.prod(mm.shape[1:])) * mm.dtype.itemsize
    gran = _mmap.ALLOCATIONGRANULARITY
    inicio = mm.offset - mm.offset % gran
    delta = mm.offset - inicio
    a = delta + s0 * fila
    b = delta + s1 * fila
    pag = _mmap.PAGESIZE
    a0 = a - a % pag
    b0 = min(len(m), -(-b // pag) * pag)
    if escrito:
        m.flush(a0, b0 - a0)
    m.madvise(_mmap.MADV_DONTNEED, a0, b0 - a0)
    fd = os.open(mm.filename, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, inicio + a0, b0 - a0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


_LEIDOS: set[str] = set()


def soltar_leidos() -> None:
    """Saca de la cache los shards de pesos y de la tabla PLE leidos hasta aca: en un
    scope con MemoryMax son la mayor parte de la cache (la tabla PLE, ~14 GB)."""
    for ruta in sorted(_LEIDOS):
        soltar_paginas(ruta)
    _LEIDOS.clear()


@functools.cache
def _cabecera(ruta: str) -> tuple[dict, int]:
    """Cabecera de un safetensors y el desplazamiento donde empiezan los datos."""
    with open(ruta, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def e4m3_a_fp32() -> np.ndarray:
    """Valor de cada byte float8_e4m3fn (1 signo, 4 exponente, 3 mantisa; sin inf)."""
    b = np.arange(256)
    exp, man = (b >> 3) & 0xF, (b & 0x7) / 8.0
    v = np.where(exp == 0, man * 2.0**-6, (1.0 + man) * 2.0 ** (exp - 7.0))
    v[(exp == 15) & (b & 0x7 == 7)] = np.nan
    return (np.where(b & 0x80, -v, v)).astype(np.float32)


def determinismo(dev: str = "cpu", hilos: int = 8) -> dict:
    """Nivel 1 (misma maquina, mismos bits): algoritmos deterministas de torch,
    cuBLAS con espacio de trabajo fijo, sin TF32, cuSOLVER para Cholesky y un numero
    fijo de hilos en CPU. Hay que llamarla antes de tocar la placa. Devuelve lo que
    hay que anotar en la ficha de la corrida (versiones y placa)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(hilos)
    ficha = {"torch": torch.__version__, "hilos": hilos,
             "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"]}
    if str(dev).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.preferred_linalg_library("cusolver")
        ficha |= {"cuda": torch.version.cuda, "placa": torch.cuda.get_device_name(dev),
                  "linalg": "cusolver"}
    return ficha


def _pedir_filas(ruta, ini: int, forma, filas: np.ndarray, tipo) -> None:
    """POSIX_FADV_WILLNEED de cada fila (ordenadas, contiguas juntas): el disco las
    lee en paralelo antes de copiarlas. Sin esto, la tabla de n-gramas (filas de
    ~1 pagina, ~1 M distintas por capa a 256 ventanas) se leia de a un fallo de
    pagina por vez (~6000 IOPS: minutos por capa)."""
    if not len(filas):
        return
    b = forma[1] * np.dtype(tipo).itemsize
    corte = np.nonzero(np.diff(filas) != 1)[0] + 1
    desde = filas[np.r_[0, corte]]
    hasta = filas[np.r_[corte - 1, len(filas) - 1]] + 1
    fd = os.open(ruta, os.O_RDONLY)
    try:
        for a, z in zip((ini + desde * b).tolist(), ((hasta - desde) * b).tolist(),
                        strict=True):
            os.posix_fadvise(fd, a, z, os.POSIX_FADV_WILLNEED)
    finally:
        os.close(fd)


class Tabla:
    """Filas de una matriz [n, d] guardada en uno o mas tensores safetensors, por mmap.

    Nunca se carga entera. Acepta F32, F16, BF16 y F8_E4M3 (con su escala global).
    El mmap se abre en cada `filas` con MADV_RANDOM: sin lectura anticipada, la cache
    es solo de las filas tocadas (con readahead la tabla PLE de 20 GB llenaba un scope
    de 16G en un paso). Las paginas salen al terminar el paso (`soltar_leidos`).
    """

    def __init__(self, partes: list[tuple[str, str]], escala: float = 1.0):
        self.mm, self.tipo, self.escala = [], None, np.float32(escala)
        for ruta, clave in partes:
            cab, base = _cabecera(ruta)
            t = cab[clave]
            if self.tipo not in (None, t["dtype"]):
                raise ValueError(f"{clave}: mezcla de tipos {self.tipo} y {t['dtype']}")
            self.tipo = t["dtype"]
            ini = base + t["data_offsets"][0]
            self.mm.append((ruta, _NUMPY[self.tipo], ini, tuple(t["shape"])))
        self.rutas = [m[0] for m in self.mm]
        self.ini = np.cumsum([0] + [m[3][0] for m in self.mm])
        self.filas_total, self.dim = int(self.ini[-1]), self.mm[0][3][1]
        self._e4m3 = e4m3_a_fp32() if self.tipo == "F8_E4M3" else None

    def _fp32(self, x: np.ndarray) -> np.ndarray:
        if self.tipo == "BF16":
            return (x.astype(np.uint32) << 16).view(np.float32)
        if self.tipo == "F8_E4M3":
            return self._e4m3[x]
        return x.astype(np.float32)

    def filas(self, idx) -> np.ndarray:
        """float32 [*idx.shape, d]."""
        idx = np.asarray(idx, np.int64)
        plano = idx.reshape(-1)
        if plano.size and (plano.min() < 0 or plano.max() >= self.filas_total):
            raise IndexError(f"fila fuera de la tabla de {self.filas_total}")
        out = np.empty((plano.size, self.dim), np.float32)
        parte = np.searchsorted(self.ini, plano, side="right") - 1
        for p in np.unique(parte):
            sel = np.nonzero(parte == p)[0]
            sel = sel[np.argsort(plano[sel], kind="stable")]
            ruta, tipo, ini, forma = self.mm[p]
            _pedir_filas(ruta, ini, forma, np.unique(plano[sel] - self.ini[p]), tipo)
            mm = np.memmap(ruta, tipo, "r", ini, forma)
            mm._mmap.madvise(_mmap.MADV_RANDOM)
            out[sel] = self._fp32(mm[plano[sel] - self.ini[p]])
            del mm
        _LEIDOS.update(self.rutas)
        if self.escala != 1.0:
            out *= self.escala
        return out.reshape(*idx.shape, self.dim)


class Pesos:
    """Lectura perezosa del checkpoint en shards (un tensor por vez)."""

    def __init__(self, d):
        self.d = str(d)
        indice = os.path.join(self.d, "model.safetensors.index.json")
        if os.path.exists(indice):
            with open(indice) as f:
                self.mapa = json.load(f)["weight_map"]
        else:
            unico = os.path.join(self.d, "model.safetensors")
            self.mapa = {
                k: "model.safetensors" for k in _cabecera(unico)[0] if k[:2] != "__"
            }
        emb = [
            k
            for k in self.mapa
            if re.fullmatch(r"model\.(.+\.)?embed_tokens\.weight", k)
        ]
        if len(emb) != 1:
            raise KeyError(f"{self.d}: no encuentro embed_tokens.weight ({emb})")
        self.pref = emb[0][: -len("embed_tokens.weight")]

    def ruta(self, k: str) -> str:
        ruta = os.path.join(self.d, self.mapa[k])
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"{k} esta en {ruta}, que no se bajo")
        return ruta

    def get(self, k: str, dev="cpu", dtype=None) -> torch.Tensor:
        """dtype solo se aplica a los tensores flotantes; los enteros no cambian."""
        ruta = self.ruta(k)
        with safe_open(ruta, "pt", device="cpu") as f:
            t = f.get_tensor(k)
        _LEIDOS.add(ruta)
        if dtype is None or not t.is_floating_point():
            return t.to(dev)
        return t.to(dev, dtype)

    def claves(self, pref: str) -> list[str]:
        return [k for k in self.mapa if k.startswith(pref)]


def _fundir_expertos(sd: dict) -> dict:
    """Expertos guardados de a uno (`experts.N.gate_proj.weight`, lo que escribe
    `save_pretrained`) -> los dos tensores 3D del modulo. El checkpoint publicado ya
    los trae fundidos y pasa sin cambios."""
    sueltos = {}
    for k in list(sd):
        m = re.fullmatch(r"(.*experts)\.(\d+)\.(gate|up|down)_proj\.weight", k)
        if m:
            sueltos.setdefault(m.group(1), {})[int(m.group(2)), m.group(3)] = sd.pop(k)
    for pref, t in sueltos.items():
        n = 1 + max(e for e, _ in t)
        sd[f"{pref}.gate_up_proj"] = torch.stack(
            [torch.cat([t[e, "gate"], t[e, "up"]], 0) for e in range(n)]
        )
        sd[f"{pref}.down_proj"] = torch.stack([t[e, "down"] for e in range(n)])
    return sd


class EmbeddingPerezosa(nn.Module):
    """Ocupa el lugar de `ngram_embedding`: busca las filas en disco."""

    def __init__(self, tabla: Tabla, dtype: torch.dtype):
        super().__init__()
        self.tabla, self.dtype = tabla, dtype
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        filas = torch.from_numpy(self.tabla.filas(ids.cpu().numpy()))
        return filas.to(ids.device, self.dtype)


class Final(nn.Module):
    """Mezclador final de la hyper-connection y lm_head."""

    def __init__(self, cfg):
        super().__init__()
        self.hyper_connection_mixer = q4.Qwen4MoeTextGatedResidual(cfg, False)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.hyper_connection_mixer(h))


@dataclasses.dataclass(frozen=True)
class Paso:
    """Un paso de la pasada: lee estados de pasos anteriores y escribe el suyo.

    tipo "capa" corre la capa `capa` sobre lee[0]. Los demas tipos los pone quien arma
    el plan (el loop): un modulo que recibe los estados de `lee` en orden.
    """

    nombre: str
    tipo: str = "capa"
    capa: int = -1
    pasada: int = 0
    lee: tuple[str, ...] = ()


def plan_base(n_capas: int) -> list[Paso]:
    antes, pasos = "emb", []
    for i in range(n_capas):
        pasos.append(Paso(f"c{i:02d}p0", "capa", i, 0, (antes,)))
        antes = pasos[-1].nombre
    return pasos


class Observador:
    """Mira o cambia lo que pasa por un paso. Se implementa solo lo que haga falta.

    `nombre` es el de la lineal dentro del modulo del paso (las claves de FAMILIAS):
    sirve igual para buscar su peso en el checkpoint.
    """

    def al_cargar(self, paso: Paso, modulo: nn.Module) -> None:
        """El modulo del paso ya esta en la placa: aca se le cambian pesos o se le
        cuelgan ganchos propios."""

    def entrada(self, paso: Paso, nombre: str, x: torch.Tensor, experto=None):
        """Entrada de la lineal `nombre` ([..., in_features]). Devolver un tensor la
        reemplaza. En `mlp.experts.*` llega una vez por experto, con sus filas."""

    def ruteo(self, paso: Paso, indices: torch.Tensor, pesos: torch.Tensor) -> None:
        """Expertos elegidos por el router: indices y pesos [tokens, top_k]."""

    def lote(self, paso: Paso, s0: int, s1: int) -> None:
        """Van a pasar las ventanas s0..s1-1."""

    def salida(self, paso: Paso, s0: int, s1: int, y: torch.Tensor) -> None:
        """Estado que deja el paso para esas ventanas (el residuo de 4 streams)."""

    def fin_paso(self, paso: Paso) -> None:
        """El paso termino bien (antes de anotarlo como hecho)."""


def _expertos(mod, entrada, x, indices, pesos):
    """La cuenta de `Qwen4MoeTextExperts.forward`, experto por experto y con su mismo
    orden de filas y de suma, pasando por `entrada` lo que entra a cada lineal."""
    salida = torch.zeros_like(x)
    for e in torch.unique(indices).tolist():
        lugar, fila = torch.where((indices == e).T)
        gu = F.linear(entrada("gate_up_proj", x[fila], e), mod.gate_up_proj[e])
        compuerta, sube = gu.chunk(2, dim=-1)
        medio = entrada("down_proj", mod.act_fn(compuerta) * sube, e)
        y = F.linear(medio, mod.down_proj[e]) * pesos[fila, lugar, None]
        salida.index_add_(0, fila, y.to(salida.dtype))
    return salida


def enganchar(modulo: nn.Module, paso: Paso, obs) -> list:
    """Conecta los observadores a todas las lineales, al router y a los expertos de
    un modulo. Devuelve los ganchos, para quitarlos."""

    def entrada(nombre, x, experto=None):
        for o in obs:
            nuevo = o.entrada(paso, nombre, x, experto)
            x = x if nuevo is None else nuevo
        return x

    def antes(nombre):
        return lambda _m, args: (entrada(nombre, args[0]), *args[1:])

    def router(_m, _args, sal):
        for o in obs:
            o.ruteo(paso, sal[2], sal[1])

    asas = []
    for nombre, sub in modulo.named_modules():
        if isinstance(sub, q4.Qwen4MoeTextTopKRouter):
            asas.append(sub.register_forward_hook(router))
        if isinstance(sub, (nn.Linear, q4.Qwen4MoeTextTopKRouter)):
            asas.append(sub.register_forward_pre_hook(antes(nombre)))
        elif isinstance(sub, q4.Qwen4MoeTextExperts):
            pasa = lambda n, x, e, pref=nombre: entrada(f"{pref}.{n}", x, e)
            sub.forward = functools.partial(_expertos, sub, pasa)
    return asas


class Modelo:
    """Un checkpoint Qwen4 en disco: config, pesos perezosos y armado de cada capa."""

    def __init__(self, d, ple=None, dispositivo="cuda", dtype="bf16", edicion=None):
        self.dir, self.dir_ple = str(d), str(ple or d)
        self.edicion = Edicion(edicion) if edicion else None
        self.dev, self.nombre_dtype = dispositivo, dtype
        self.dtype, self.np_dtype = DTYPES[dtype]
        with open(os.path.join(self.dir, "config.json")) as f:
            cfg = json.load(f)
        self.cfg = q4.Qwen4MoeTextConfig.from_dict(cfg.get("text_config", cfg))
        self.cfg._attn_implementation = "sdpa"
        self.P = Pesos(self.dir)
        self.P_ple = Pesos(ple) if ple else self.P
        self.ancho = self.cfg.hc_count * self.cfg.hidden_size
        self._rot = q4.Qwen4MoeTextRotaryEmbedding(self.cfg).to(self.dev)
        self._emb = None

    def _cargar(self, modulo: nn.Module, pref: str, saltar: str, capa: int):
        """Con --edicion, los pesos de las capas que toca se editan como estan en
        disco y recien despues pasan al dtype de la corrida."""
        editar = self.edicion is not None and capa in self.edicion.capas
        sd = {
            k[len(pref) :]: self.P.get(k, self.dev, None if editar else self.dtype)
            for k in self.P.claves(pref)
            if not (saltar and saltar in k)
        }
        sd = _fundir_expertos(sd)
        if editar:
            for k, v in sd.items():
                if v.is_floating_point():
                    sd[k] = self.edicion.aplicar(capa, k, v).to(self.dtype)
        modulo.load_state_dict(sd, assign=True, strict=True)
        return modulo.eval()

    def tabla_ple(self, i: int) -> Tabla:
        P = self.P_ple
        base = f"{P.pref}layers.{i}.ple.ple_embedding.ngram_embedding."
        trozos = []
        for k in P.claves(base + "shard_"):
            m = re.fullmatch(r"shard_(\d+)\.weight", k[len(base) :])
            if m:
                trozos.append((int(m.group(1)), k))
        claves = [k for _, k in sorted(trozos)] or [base + "weight"]
        escala = 1.0
        if base + "weight_scale" in P.mapa:
            escala = float(P.get(base + "weight_scale").float().reshape(-1)[0])
        tabla = Tabla([(P.ruta(k), k) for k in claves], escala)
        if tabla.tipo == "F8_E4M3" and base + "weight_scale" not in P.mapa:
            raise KeyError(f"{base}weight_scale: la tabla FP8 no trae su escala")
        return tabla

    def capa(self, i: int) -> nn.Module:
        """La capa i de transformers con sus pesos en la placa (la tabla PLE, no)."""
        with torch.device("meta"):
            capa = q4.Qwen4MoeTextDecoderLayer(self.cfg, i)
        if capa.ple is not None:
            emb = capa.ple.ple_embedding
            tabla = self.tabla_ple(i)
            forma = (
                emb.ngram_embedding.num_embeddings,
                emb.ngram_embedding.embedding_dim,
            )
            if (tabla.filas_total, tabla.dim) != forma:
                raise ValueError(
                    f"tabla PLE {tabla.filas_total}x{tabla.dim} != {forma}"
                )
            emb.ngram_embedding = EmbeddingPerezosa(tabla, self.dtype)
        return self._cargar(capa, f"{self.P.pref}layers.{i}.", ".ngram_embedding.", i)

    def final(self) -> Final:
        with torch.device("meta"):
            fin = Final(self.cfg)
        mezcla = f"{self.P.pref}hyper_connection_mixer."
        sd = {
            "hyper_connection_mixer." + k[len(mezcla) :]: self.P.get(
                k, self.dev, self.dtype
            )
            for k in self.P.claves(mezcla)
        }
        cabeza = "lm_head.weight"
        if cabeza not in self.P.mapa:
            cabeza = self.P.pref + "embed_tokens.weight"
        sd["lm_head.weight"] = self.P.get(cabeza, self.dev, self.dtype)
        fin.load_state_dict(sd, assign=True, strict=True)
        return fin.eval()

    def embeber(self, ids: np.ndarray) -> torch.Tensor:
        """Embedding de los tokens repetido en los hc_count streams: [B, L, ancho]."""
        if self._emb is None:
            k = self.P.pref + "embed_tokens.weight"
            self._emb = Tabla([(self.P.ruta(k), k)])
        e = torch.from_numpy(self._emb.filas(ids)).to(self.dev, self.dtype)
        return e.repeat(1, 1, self.cfg.hc_count)

    def contexto(self, ids: np.ndarray) -> dict:
        """Lo que `Qwen4MoeTextModel.forward` le pasa a cada capa (sin cache)."""
        B, L = ids.shape
        pos = torch.arange(L, device=self.dev).view(1, 1, -1).expand(3, B, -1)
        vacio = torch.empty(B, L, 0, device=self.dev, dtype=self.dtype)
        return {
            "position_embeddings": self._rot(vacio, pos),
            "attention_mask": create_compression_mask(
                config=self.cfg, inputs_embeds=vacio, attention_mask=None, cache=None
            ),
            "conv_mask": None,
            "cache": None,
            "ple_input_ids": torch.from_numpy(np.asarray(ids, np.int64)).to(self.dev),
        }


class Corrida:
    """Pasa las ventanas `ids` [N, L] por un plan de pasos, con los estados en disco."""

    def __init__(
        self,
        modelo: Modelo,
        ids: np.ndarray,
        trabajo,
        pasos: list[Paso] | None = None,
        observadores=(),
        micro: int = 1,
        extra: dict | None = None,
        conservar=(),
        etiqueta: str = "referencia",
    ):
        self.mod, self.ids = modelo, np.ascontiguousarray(ids, np.int64)
        self.N, self.L = self.ids.shape
        self.dir = pathlib.Path(trabajo)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pasos = pasos or plan_base(modelo.cfg.num_hidden_layers)
        self.obs, self.micro = list(observadores), micro
        self.extra, self.conservar = extra or {}, set(conservar)
        self._fin = None
        self.paso_final = Paso(
            "final", "final", modelo.cfg.num_hidden_layers, self.pasos[-1].pasada
        )
        firma = {
            "etiqueta": etiqueta,
            "modelo": modelo.dir,
            "ple": modelo.dir_ple,
            "dtype": modelo.nombre_dtype,
            "ventanas": [
                self.N,
                self.L,
                hashlib.sha256(self.ids.tobytes()).hexdigest(),
            ],
            "pasos": [p.nombre for p in self.pasos],
            "conservar": sorted(self.conservar),
        }
        if modelo.edicion is not None:
            firma["edicion"] = modelo.edicion.sha256
        self._json = self.dir / "estado.json"
        self.hechos: list[str] = []
        if self._json.exists():
            previo = json.loads(self._json.read_text())
            if previo["firma"] != firma:
                raise SystemExit(
                    f"{self._json} es de otra corrida (modelo, ventanas, plan o dtype "
                    "distintos): usar otro --trabajo o borrarlo"
                )
            self.hechos = previo["hechos"]
        self.firma = firma

    def _anotar(self, nombre: str) -> None:
        self.hechos.append(nombre)
        tmp = self._json.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"firma": self.firma, "hechos": self.hechos}, indent=1)
        )
        os.replace(tmp, self._json)

    def estado(self, nombre: str) -> np.ndarray:
        """El estado [N, L, ancho] que dejo un paso (memmap, en el dtype de disco)."""
        ruta = self.dir / f"{nombre}.npy"
        if nombre not in self.hechos or not ruta.exists():
            raise FileNotFoundError(f"el estado de {nombre} no esta en {self.dir}")
        return np.load(ruta, mmap_mode="r")

    def a_torch(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.array(x))
        if self.mod.nombre_dtype == "bf16":
            t = t.view(torch.bfloat16)
        return t.to(self.mod.dev)

    def a_numpy(self, y: torch.Tensor) -> np.ndarray:
        y = y.to(self.mod.dtype).contiguous()
        if self.mod.nombre_dtype == "bf16":
            y = y.view(torch.int16)
        return y.cpu().numpy()

    def _escribir(self, nombre: str, ancho: int, lotes) -> None:
        """Escribe <nombre>.npy lote por lote; recien al final le pone su nombre."""
        tmp = self.dir / f"{nombre}.tmp.npy"
        forma = (self.N, self.L, ancho)
        mm = np.lib.format.open_memmap(tmp, "w+", self.mod.np_dtype, forma)
        h = hashlib.sha256()
        for s0 in range(0, self.N, self.micro):
            s1 = min(self.N, s0 + self.micro)
            mm[s0:s1] = self.a_numpy(lotes(s0, s1))
            h.update(np.ascontiguousarray(mm[s0:s1]).tobytes())
            soltar_filas(mm, s0, s1, escrito=True)
        mm.flush()
        del mm
        soltar_paginas(tmp)
        os.replace(tmp, self.dir / f"{nombre}.npy")
        with open(self.dir / "huellas.tsv", "a") as f:
            f.write(f"{nombre}\t{h.hexdigest()}\n")

    def _modulo(self, paso: Paso) -> nn.Module:
        if paso.tipo == "capa":
            return self.mod.capa(paso.capa)
        return self.extra[paso.tipo](paso)

    def _paso(self, paso: Paso) -> None:
        t0, pico = time.time(), 0.0
        lee = [self.estado(n) for n in paso.lee]
        modulo = self._modulo(paso)
        for o in self.obs:
            o.al_cargar(paso, modulo)
        asas = enganchar(modulo, paso, self.obs)

        def lotes(s0, s1):
            nonlocal pico
            for o in self.obs:
                o.lote(paso, s0, s1)
            xs = [self.a_torch(mm[s0:s1]) for mm in lee]
            for mm in lee:
                soltar_filas(mm, s0, s1)
            if paso.tipo == "capa":
                y = modulo(xs[0], **self.mod.contexto(self.ids[s0:s1]))
            else:
                y = modulo(*xs)
            if not torch.isfinite(y).all():
                raise FloatingPointError(f"{paso.nombre}: NaN/inf en el estado")
            pico = max(pico, float(y.float().abs().max()))
            for o in self.obs:
                o.salida(paso, s0, s1, y)
            return y

        self._escribir(paso.nombre, self.mod.ancho, lotes)
        lee = None
        for n in paso.lee:
            soltar_paginas(self.dir / f"{n}.npy")
        soltar_leidos()
        for a in asas:
            a.remove()
        for sub in modulo.modules():  # el forward de `enganchar`: ciclo con el modulo
            sub.__dict__.pop("forward", None)
        modulo = None
        gc.collect()
        if str(self.mod.dev).startswith("cuda"):
            torch.cuda.empty_cache()
        for o in self.obs:
            o.fin_paso(paso)
        self._anotar(paso.nombre)
        tipo = paso.tipo
        if tipo == "capa":
            tipo = self.mod.cfg.layer_types[paso.capa]
        print(
            f"{paso.nombre:8s} {tipo:17s} {time.time() - t0:6.1f}s  |h| {pico:9.1f}",
            flush=True,
        )

    def _limpiar(self, k: int) -> None:
        """Borra los estados que ningun paso posterior lee."""
        vivos = self.conservar | {self.pasos[-1].nombre}
        for p in self.pasos[k + 1 :]:
            vivos.update(p.lee)
        for nombre in self.hechos:
            ruta = self.dir / f"{nombre}.npy"
            if nombre not in vivos and ruta.exists():
                ruta.unlink()

    @torch.no_grad()
    def correr(self) -> "Corrida":
        if "emb" not in self.hechos:
            self._escribir(
                "emb", self.mod.ancho, lambda s0, s1: self.mod.embeber(self.ids[s0:s1])
            )
            self._anotar("emb")
            soltar_leidos()
        for k, paso in enumerate(self.pasos):
            if paso.nombre not in self.hechos:
                self._paso(paso)
            self._limpiar(k)
        return self

    def modulo_final(self) -> Final:
        """Mezclador final + lm_head, con los observadores puestos (paso "final")."""
        if self._fin is None:
            self._fin = self.mod.final()
            for o in self.obs:
                o.al_cargar(self.paso_final, self._fin)
            enganchar(self._fin, self.paso_final, self.obs)
        return self._fin

    @torch.no_grad()
    def logprobs(self, s: int, p0: int = 0, p1: int | None = None) -> torch.Tensor:
        """log p(siguiente) de la ventana s, posiciones p0..p1-1: [p1-p0, V] fp32."""
        h = self.a_torch(self.estado(self.pasos[-1].nombre)[s, p0:p1])
        return self.modulo_final()(h).float().log_softmax(-1)

    @torch.no_grad()
    def final(self, k: int = 20, trozo: int = 512) -> dict:
        """Top-K, logprob del token real y argmax por posicion (formato del .npz)."""
        ruta = self.dir / "final.npz"
        if ruta.exists():
            previo = dict(np.load(ruta))
            if previo["top_ids"].shape[-1] == k:
                return previo
        N, L = self.N, self.L
        r = {
            "top_ids": np.zeros((N, L - 1, k), np.int32),
            "top_lp": np.zeros((N, L - 1, k), np.float16),
            "lp_real": np.zeros((N, L - 1), np.float32),
            "siguiente": np.zeros((N, L), np.int64),
        }
        ids = torch.from_numpy(self.ids).to(self.mod.dev)
        for s in range(N):
            for p0 in range(0, L, trozo):
                p1 = min(L, p0 + trozo)
                lp = self.logprobs(s, p0, p1)
                v, ix = lp.topk(k, -1)
                r["siguiente"][s, p0:p1] = ix[:, 0].cpu().numpy()
                q1 = min(p1, L - 1)
                r["top_ids"][s, p0:q1] = ix[: q1 - p0].cpu().numpy()
                r["top_lp"][s, p0:q1] = v[: q1 - p0].half().cpu().numpy()
                real = lp[: q1 - p0].gather(-1, ids[s, p0 + 1 : q1 + 1, None])
                r["lp_real"][s, p0:q1] = real.squeeze(-1).cpu().numpy()
        soltar_paginas(self.dir / f"{self.pasos[-1].nombre}.npy")
        for o in self.obs:
            o.fin_paso(self.paso_final)
        np.savez(ruta.with_suffix(".tmp.npz"), **r)
        os.replace(ruta.with_suffix(".tmp.npz"), ruta)
        return r


def nll(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """NLL (nats) de cada token de una secuencia dado su prefijo: [n-1].

    logits [n, V] (la posicion p predice el token p+1), tokens [n].
    """
    lp = logits.float().log_softmax(-1)[:-1]
    return -lp.gather(-1, tokens[1:, None].long()).squeeze(-1)


def kl(logits_ref: torch.Tensor, logits: torch.Tensor, mascara=None) -> torch.Tensor:
    """KL(ref || otro) en nats, exacta, promediada sobre las posiciones de `mascara`."""
    lr = logits_ref.float().log_softmax(-1)
    lo = logits.float().log_softmax(-1)
    por_pos = (lr.exp() * (lr - lo)).sum(-1)
    return por_pos.mean() if mascara is None else por_pos[mascara].mean()


def kl_topk(top_ids: np.ndarray, top_lp: np.ndarray, lp: torch.Tensor) -> torch.Tensor:
    """KL(ref || otro) sobre el soporte top-K de la referencia (la del 27B): por
    posicion. top_ids/top_lp [n, K] salen del .npz; lp [n, V] son logprobs del otro."""
    ri = torch.from_numpy(top_ids.astype(np.int64)).to(lp.device)
    rl = torch.from_numpy(top_lp.astype(np.float32)).to(lp.device)
    return (rl.exp() * (rl - lp.gather(-1, ri))).sum(-1)


def mascara_respuesta(N: int, L: int, resp) -> np.ndarray:
    """[N, L-1] bool: posiciones que predicen uno de los ultimos resp[s] tokens, o
    resp tal cual si ya es la mascara [N, L-1] (mascara_respuesta_q4.py)."""
    resp = np.asarray(resp)
    if resp.ndim == 2:
        if resp.shape != (N, L - 1):
            raise ValueError(f"mascara {resp.shape}, se espera {(N, L - 1)}")
        return resp.astype(bool)
    m = np.zeros((N, L - 1), bool)
    for s in range(N):
        m[s, max(0, L - 1 - int(resp[s])) :] = int(resp[s]) > 0
    return m


def kl_corridas(ref: Corrida, otra: Corrida, trozo: int = 512) -> np.ndarray:
    """KL(ref || otra) exacta por posicion, [N, L-1], entre dos corridas terminadas."""
    out = np.zeros((ref.N, ref.L - 1), np.float32)
    for s in range(ref.N):
        for p0 in range(0, ref.L - 1, trozo):
            p1 = min(ref.L - 1, p0 + trozo)
            lr, lo = ref.logprobs(s, p0, p1), otra.logprobs(s, p0, p1)
            out[s, p0:p1] = (lr.exp() * (lr - lo.to(lr.device))).sum(-1).cpu().numpy()
    return out


def resumen(r: dict, ids: np.ndarray, mascara=None) -> dict:
    """NLL media, perplejidad y acierto del top-1 sobre el token real."""
    m = np.ones(r["lp_real"].shape, bool) if mascara is None else mascara
    nll_media = float(-r["lp_real"][m].mean())
    return {
        "posiciones": int(m.sum()),
        "nll": nll_media,
        "ppl": float(np.exp(nll_media)),
        "top1": float((r["top_ids"][..., 0] == ids[:, 1:])[m].mean()),
    }


def escribir_tsv(ruta, columnas: list[str], filas: list[dict]) -> None:
    """TSV con cabecera; los flotantes con 6 cifras. Queda entero o no queda."""
    tmp = f"{ruta}.tmp"
    with open(tmp, "w") as f:
        f.write("\t".join(columnas) + "\n")
        for fila in filas:
            celdas = (fila.get(c, "") for c in columnas)
            f.write(
                "\t".join(
                    f"{x:.6g}" if isinstance(x, float) else str(x) for x in celdas
                )
                + "\n"
            )
    os.replace(tmp, ruta)


def leer_tsv(ruta) -> list[dict]:
    with open(ruta) as f:
        columnas = f.readline().rstrip("\n").split("\t")
        return [dict(zip(columnas, x.rstrip("\n").split("\t"))) for x in f]


AYUDA_EDICION = "safetensors con una edicion de los pesos (ver edicion.py)"


def modelo_de(a) -> Modelo:
    """El modelo de --modelo, --ple, --edicion, --dispositivo y --dtype."""
    edicion = getattr(a, "edicion", "") or None
    modelo = Modelo(a.modelo, a.ple or None, a.dispositivo, a.dtype, edicion)
    if modelo.edicion is not None:
        print("\n".join(modelo.edicion.resumen()), flush=True)
    return modelo


def argumentos(descripcion: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=descripcion)
    ap.add_argument("--modelo", required=True, help="Qwen/Qwen4-35B-A3B (BF16)")
    ap.add_argument("--ple", default="", help="dir con la tabla PLE (el repo FP8)")
    ap.add_argument("--edicion", default="", help=AYUDA_EDICION)
    ap.add_argument("--ventanas", required=True, help=".npy int [N, L] de tokens")
    ap.add_argument("--trabajo", required=True, help="estados y estado.json")
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    ap.add_argument("--dispositivo", default="cuda", help="cpu solo para pruebas")
    ap.add_argument("--micro", type=int, default=1, help="ventanas por micro-lote")
    ap.add_argument("--muestras", type=int, default=0, help="solo las primeras N")
    ap.add_argument("--largo", type=int, default=0,
                    help="recortar cada ventana: sus ultimos N tokens")
    ap.add_argument("--largo-inicio", type=int, default=0,
                    help="recortar cada ventana: sus primeros N tokens (las "
                    "posiciones de --ref quedan alineadas)")
    return ap


def ventanas(a) -> tuple[np.ndarray, np.ndarray | None]:
    """Las ventanas de --ventanas (recortadas) y, si esta, el largo de su respuesta."""
    ids = np.load(a.ventanas)
    ruta_resp = a.ventanas.replace(".npy", "_resp.npy")
    resp = np.load(ruta_resp) if os.path.exists(ruta_resp) else None
    if a.muestras:
        ids = ids[: a.muestras]
        resp = None if resp is None else resp[: a.muestras]
    inicio = getattr(a, "largo_inicio", 0)
    if a.largo and inicio:
        raise SystemExit("--largo y --largo-inicio no van juntos")
    if a.largo and getattr(a, "ref", ""):
        # --largo deja los ultimos tokens: otro contexto que el de --ref, y la KL
        # compararia posiciones corridas. Con --largo-inicio quedan alineadas.
        raise SystemExit("--largo con --ref no compara lo mismo: usar --largo-inicio")
    plana = resp is not None and resp.ndim == 2
    if a.largo:
        ids = ids[:, -a.largo :]
        if plana:
            resp = resp[:, -(a.largo - 1) :]
    if inicio:
        ids = ids[:, :inicio]
        resp = resp[:, : inicio - 1] if plana else None
    return ids.astype(np.int64), resp


def informar(c: Corrida, a, resp, anotar=None) -> dict:
    """Parte final comun a referencia.py y loop.py: .npz, resumen y KL contra --ref.
    Con ``anotar`` (el del panel) tambien las filas de resultado: una por mascara (ok
    si cuenta todas sus posiciones y los numeros son finitos), la salida y el pico de
    la placa."""
    r = c.final(a.k)
    todo = np.ones((c.N, c.L - 1), bool)
    mascaras = {"todo": todo}
    if resp is not None:
        mascaras["respuesta"] = mascara_respuesta(c.N, c.L, resp)
    if a.ref:
        ref = np.load(a.ref)
        r["kl"] = np.zeros((c.N, c.L - 1), np.float32)
        for s in range(c.N):
            for p0 in range(0, c.L - 1, 512):
                p1 = min(c.L - 1, p0 + 512)
                ri, rl = ref["top_ids"][s, p0:p1], ref["top_lp"][s, p0:p1]
                r["kl"][s, p0:p1] = kl_topk(ri, rl, c.logprobs(s, p0, p1)).cpu().numpy()
    for nombre, m in mascaras.items():
        x = resumen(r, c.ids, m)
        linea = (
            f"{nombre:9s} NLL {x['nll']:.5f}  ppl {x['ppl']:.3f}  "
            f"top-1 = token real {x['top1']:.4f}  [{x['posiciones']} pos]"
        )
        if a.ref:
            # Con --muestras N, las N primeras ventanas de la referencia.
            ref_top1 = ref["top_ids"][: c.N, :, 0]
            acuerdo = (r["top_ids"][..., 0] == ref_top1)[m].mean()
            linea += (
                f"  KL(ref||esta) {r['kl'][m].mean():.5f}  top-1 acuerdo {acuerdo:.4f}"
            )
        print(linea, flush=True)
        if anotar is not None:
            esperadas = c.N * (c.L - 1) if nombre == "todo" else int(m.sum())
            finito = bool(np.isfinite(r["lp_real"][m]).all()) and (
                not a.ref or bool(np.isfinite(r["kl"][m]).all()))
            bien = x["posiciones"] == esperadas and finito
            anotar(f"{'ok ' if bien else 'MAL'} {linea}")
        e = EMPATES
        print(
            f"indexador: {e['eligen']} de {e['consultas']} consultas eligen entre mas "
            f"grupos que el presupuesto; {e['empatan']} "
            f"({e['empatan'] / e['eligen']:.2%}) con empate en el corte (pasos "
            "corridos en este proceso)"
        )
    if a.greedy:
        igual = r["siguiente"][:, a.greedy - 1 : -1] == c.ids[:, a.greedy :]
        print(f"greedy desde {a.greedy}: {int(igual.sum())}/{igual.size} iguales")
    if a.salida:
        np.savez(a.salida, **r)
    if anotar is not None:
        forma = tuple(r["top_ids"].shape)
        bien = forma == (c.N, c.L - 1, a.k)
        anotar(f"{'ok ' if bien else 'MAL'} salida {a.salida or '(sin --salida)'}: "
               f"top-{a.k} {forma}")
        pico = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        if pico:
            anotar(f"ok  pico de la placa {pico / 2**30:.2f} GiB")
    return r


def main():
    ap = argumentos(__doc__.splitlines()[0])
    ap.add_argument("--salida", default="", help=".npz con top-K y logprobs")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--ref", default="", help=".npz de referencia: KL(ref || esta)")
    ap.add_argument("--capas", type=int, default=0, help="solo las primeras N (prueba)")
    ap.add_argument(
        "--greedy",
        type=int,
        default=0,
        help="las ventanas son prompt + continuacion greedy de transformers desde esta "
        "posicion: cuenta cuantos argmax coinciden",
    )
    ap.add_argument("--fondo", action="store_true", help="en segundo plano")
    ap.add_argument("--panel", action="store_true", help="filas en el registro")
    ap.add_argument("--exigir-limpio", action="store_true",
                    help="arbol del fork con cambios sin commitear: MAL y no corre")
    if "--fondo" in sys.argv and "--panel" not in sys.argv:
        sys.argv.append("--panel")
    a = ap.parse_args()
    import panel_q4

    nombre = pathlib.Path(a.trabajo).stem
    raiz = pathlib.Path(__file__).resolve().parents[4]
    import candado_gpu
    registro = candado_gpu.datos() / "t" / "ref" / f"avance_{nombre}.log"
    cuda = str(a.dispositivo).startswith("cuda")
    if a.fondo:
        if cuda:
            import candado_gpu

            candado_gpu.antes_del_fondo()
        panel_q4.al_fondo(registro)
    panel = panel_q4.Panel(f"ref-{nombre}", registro) if a.panel else None
    try:
        _main(a, panel, cuda, nombre)
    except BaseException as e:
        if panel is not None:
            panel.anotar(f"MAL {type(e).__name__}: {e}")
        raise
    finally:
        if panel is not None:
            panel.cerrar()


def _main(a, panel, cuda: bool, nombre: str) -> None:
    """La corrida de `main`: fila de codigo y candado de la GPU como el simulador."""
    import llaves_q4

    c = llaves_q4.estado_codigo()
    texto = (f"codigo       {'MAL' if c['sucio'] and a.exigir_limpio else 'ok'} "
             f"commit {c['commit']} {'con cambios' if c['sucio'] else 'arbol limpio'}")
    if panel is not None:
        panel.anotar(texto)
    print(f"[codigo] {texto[13:]}", flush=True)
    if c["sucio"] and a.exigir_limpio:
        raise SystemExit("--exigir-limpio: hay cambios sin commitear en el fork")
    if cuda:
        import candado_gpu

        if panel is not None:
            candado_gpu.tomar_en_panel(panel, f"referencia {nombre}")
        else:
            candado_gpu.tomar(f"referencia {nombre}")
    if panel is not None:
        panel.etapa("referencia", 60 * 60)
    modelo = modelo_de(a)
    ids, resp = ventanas(a)
    n = a.capas or modelo.cfg.num_hidden_layers
    print(f"{ids.shape[0]} x {ids.shape[1]} tokens, {n} capas, {a.dispositivo}")
    c = Corrida(modelo, ids, a.trabajo, plan_base(n), micro=a.micro).correr()
    if a.capas:
        print("capas recortadas (prueba): sin lm_head")
        return
    informar(c, a, resp, None if panel is None else panel.anotar)


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
