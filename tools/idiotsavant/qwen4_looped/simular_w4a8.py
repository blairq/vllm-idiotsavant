"""Simulacion W4A8 de Qwen4-35B-A3B sobre la referencia capa por capa (PLAN fase 1).

Tres etapas, cada una retomable y guardada en --trabajo:

1. calibracion: la referencia (sin cuantizar, como el 27B) pasa las ventanas de
   --calib y junta, por capa, X^T X de cada entrada (`cuant.Hess`), por experto
   (`cuant.HessMoE`), el maximo de las entradas de subcapa (escala estatica) y la
   entrada de las --apartar primeras ventanas, que no suman (error local). Con loop, el
   nucleo suma solo su primera pasada (--hess-pasadas 0) o todas.
2. pesos: GPTQ int4 de cada lineal con su Hessiana rotada (`cuant.rotar_hessiana`), los
   expertos con la suya encogida hacia la de la capa (`cuant.HessMoE.encogida`, --n0
   sin valor por defecto). Quedan con el formato del checkpoint (`cuant.tensores_*`).
3. simulacion: las ventanas de --ventanas pasan por la referencia con los pesos
   decuantizados en la base rotada y cada entrada rotada (signos antes de la Hadamard,
   `cuant.rotacion_de`) y pasada por int8 donde lo hara el kernel; KV int8 por
   token-cabeza o la atencion entera de sk44 emulada.

Sale KL y NLL contra --ref (el .npz de referencia.py / loop.py --salida), un .npz como
el de la referencia (--salida) y una tabla por paso (--tabla): error local de la capa
y de sus expertos, error de los pesos, error de la atencion contra la de float con la
misma q, y solapamiento del top-k del indexer contra el de float.

    python3 tools/idiotsavant/qwen4_looped/simular_w4a8.py --modelo /datos/q4-bf16 \
        --ple /datos/q4-fp8 --calib calib.npy --ventanas eval.npy --trabajo /datos/sim \
        --ref ref.npz --n0 64 --tabla capas.tsv [--adaptador .../default_t2]

Ablaciones (PLAN 1.3): --sin-rotar FAMILIA..., --hc bf16|int8|w4a8, --router
fp16|int8, --indexer fp16|int8, --core-fp16, --escala-hc token|estatica, --kv
fp|int8|sk44, --pesos w4|fp, --sin-a8. Todo apagado (--pesos fp --sin-a8 --sin-rotar
todas --kv fp) es la referencia.

--hc-lectura VARIANTE: las 81 lecturas de la HC (mezclador final incluido) con
`Lectura.cuenta` de estudio_hc_int8.py (bf16 como se sirve, w8fh, w8a8h16, w8a8h, ...;
Hadamard de 2048 por stream, escala por stream, `a` en int16 en las *16). Va con
--hc bf16. Con --dispositivo cuda toma el candado de la GPU (candado_gpu.py).

Rotacion (ESTUDIO_A8 §3, `rotaciones_receta`): --rot-fila placa|cabeza (o_proj y
out_proj con la H del ancho de cada placa o por cabeza), --tp (placas: fija ese
ancho y las escalas int8 de las lineales de fila), --bloque-down, --kv-rot no|k|kv
(K y V int8 por token-cabeza rotadas en float), --hc-rot si|no (entradas de la HC
int8 rotadas), --router-rot si|no (router y shared_expert_gate con gate.R).

--pesos-de DIR usa los W4 de un checkpoint de cuantizar_q4.py (sus capa_NN y su
informe) en vez de calibrar y cuantizar aca: no hacen falta Hessianas en disco y se
mide exactamente lo que se va a servir. La rotacion del checkpoint tiene que ser la
de la receta.

Memoria (C2 se quedo sin placa, PRUEBAS_GPU "Bloques C y D"): una capa por vez en la
placa; las Hessianas se cargan en CPU y solo el lote de expertos va a la placa; cada
capa se suelta (`soltar`: el `forward` de los expertos que pone `enganchar` es un
ciclo de referencias que solo el gc libera) y la atencion en float va por trozos de
consultas. Cada paso anota el pico de memoria de la placa.

    D=../datos
    .venv/bin/python tools/idiotsavant/qwen4_looped/simular_w4a8.py \
        --modelo $D/q4-base --ple $D/q4-fp8 --ventanas $D/calib.eval.npy \
        --ref $D/t/ref_ed.npz --pesos-de $D/q4-w4r --n0 64 --kv int8 \
        --trabajo $D/sim/c2r --tabla $D/t/sim/c2r.tsv --dispositivo cuda:0 --fondo
"""

import argparse
import copy
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AttentionInterface

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# El vllm es el del arbol desde el que se lanza (el .venv instala el principal):
# llaves_q4.revisar_vllm lo comprueba en la fila vllm.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import candado_gpu  # noqa: E402
import cuant  # noqa: E402
import estudio_ple  # noqa: E402
import loop  # noqa: E402
import medir_cresta  # noqa: E402
import panel_q4  # noqa: E402
import referencia  # noqa: E402
import sk44_emu  # noqa: E402
from referencia import FAMILIAS, Paso  # noqa: E402

PREF = "model.language_model."
LINEALES = {
    "linear_attention": (
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
        "linear_attn.out_proj",
    ),
    "indexed_attention": (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.indexer.index_qk_proj",
    ),
}
LINEALES["full_attention"] = LINEALES["indexed_attention"]
COMPARTIDO = (
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)
EXPERTOS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
ROUTER = ("mlp.gate", "mlp.shared_expert_gate")
HC = tuple(
    f"{lado}_hyper_connection.{n}"
    for lado in ("attn", "mlp")
    for n in ("input_mix_weight_down", "block_inject_weight", "input_mix_weight_up")
)
INDEXER = "self_attn.indexer.index_qk_proj"
# Familias del estudio de precision mixta (--pesos-bf16, --pesos-int8).
MIXTA = {
    "in_proj": LINEALES["linear_attention"][:4],
    "out_proj": ("linear_attn.out_proj",),
    "qkv": LINEALES["indexed_attention"][:3],
    "index_qk": (INDEXER,),
    "o_proj": ("self_attn.o_proj",),
    "compartido": COMPARTIDO,
    "exp_gate_up": (EXPERTOS[0],),
    "exp_down": (EXPERTOS[1],),
}
MIXTA["densas"] = tuple(
    n for f in ("in_proj", "out_proj", "qkv", "index_qk", "o_proj", "compartido")
    for n in MIXTA[f]
)
MIXTA["todas"] = MIXTA["densas"] + EXPERTOS
# El lm_head: bf16 (como en el checkpoint), int4a8 (como se sirve: PN139, RTN int4
# g128 de lm_head_int4.py con escalas int16 de Marlin W4A8 y la entrada int8 por
# token), int4 (RTN g128, W4A16) o int8 (RTN por fila, W8A16). Con rotacion y
# Hessiana (cabeza_q4.VARIANTES, pesos de `cabeza_q4.py cuantizar` en --lm-head-pesos):
# int8r, int8rg, int8g e int4rg.
CABEZA = ("int8r", "int8rg", "int8g", "int4rg")
LM_HEAD = ("bf16", "int4a8", "int4", "int8", *CABEZA)
# key_proj y value_proj de la PLE (las dos de la tabla de n-gramas, juntas [10240,
# 2048]): bf16 (como hoy, cuBLAS), int8r (como las serviria VLLM_Q4_PLE_PROY_INT8:
# W.R int8 por fila de ple_proy_int8_q4.convertir y la entrada rotada H2048 en int8
# por token, SK-42bf + SK-56) o w8r (solo el peso: la entrada rotada en fp32).
PLE_PROY = ("bf16", "int8r", "w8r")
# Familias que se pueden rotar (las que rota `cuant.rotacion_de`); down_proj incluye
# la del experto compartido.
ROTABLES = (
    "in_proj_qkvz",
    "qkv_proj",
    "indexer",
    "moe",
    "out_proj",
    "o_proj",
    "down_proj",
)
SALIDA_HC = ("in_proj_qkvz", "qkv_proj", "indexer", "moe")
FUERA = ("ple", "xn_final", "up_final", "lm_head")
# Lineal que representa a su familia al juntar X^T X (todas reciben el mismo tensor).
HESS = {
    "linear_attn.in_proj_qkv": "in_proj_qkvz",
    "linear_attn.out_proj": "out_proj",
    "self_attn.q_proj": "qkv_proj",
    "self_attn.o_proj": "o_proj",
    "mlp.gate": "moe",
    "mlp.shared_expert.down_proj": "down_proj_comp",
}
HESS_HC = {
    "attn_hyper_connection.input_mix_weight_down": "xn_attn",
    "attn_hyper_connection.input_mix_weight_up": "up_attn",
    "mlp_hyper_connection.input_mix_weight_down": "xn_mlp",
    "mlp_hyper_connection.input_mix_weight_up": "up_mlp",
}
MOE = {"mlp.experts.gate_up_proj": "moe", "mlp.experts.down_proj": "down_proj"}
ATENCION = "sim_w4a8"
# Entra en las huellas de pesos y de simulacion: subirla invalida lo guardado.
VERSION = 2
FILA = ("o_proj", "out_proj", "down_proj", "down_proj_comp")
TROZO_ATENCION = 512
# down_proj: H256, no la H512 de cuant.rotacion_de. Con TP=2 la MoE parte la
# intermedia (512) entre las placas y cada una ve 256 (ver `aviso_tp`); decision del
# duenio del 2026-12-06. ESTUDIO_A8 (lineales.tsv): H256 da 0,08-0,12 dB menos de
# SQNR que H512 en la entrada de down_proj.
BLOQUE_DOWN = 256


@dataclasses.dataclass(frozen=True)
class Receta:
    """Que se cuantiza y como. Los valores por defecto son la receta a servir."""

    pesos: str = "w4"
    a8: bool = True
    rotar: tuple[str, ...] = ROTABLES
    hc: str = "bf16"
    router: str = "fp16"
    indexer: str = "int8"
    core_fp16: bool = False
    nucleo: tuple[int, int] | None = None
    escala_hc: str = "token"
    kv: str = "int8"
    n0: float | None = None
    hess_pasadas: str = "0"
    damp: float = cuant.DAMP
    rot_fila: str = "placa"
    tp: int = 2
    bloque_down: int = BLOQUE_DOWN
    kv_rot: str = "kv"
    hc_rot: bool = True
    router_rot: bool = True
    # Las 81 lecturas de la HC (mezclador final incluido) por Lectura.cuenta de
    # estudio_hc_int8.py en esa variante ("" = la GatedResidual de transformers).
    hc_lectura: str = ""
    # "INI:FIN": la variante solo en las capas INI..FIN-1 (el mezclador final si
    # FIN llega a la ultima capa); "" = todas.
    hc_lectura_capas: str = ""
    # Ruido fijo en la entrada que da la HC (perturbacion sintetica), de norma
    # relativa REL por token: "CAPA:REL" en la HC de atencion de esa capa (semilla
    # 0); "todas:REL" en las 81 lecturas; "archivo:RUTA" en cada lectura con la REL
    # de la columna err_entrada (o rel) de esa fila de un TSV como el _hc.tsv de
    # otra corrida. En las dos ultimas la semilla sale del nombre de la lectura.
    # "" = sin ruido.
    hc_ruido: str = ""
    # .npz {lectura: vector [2048]} de --hc-sesgo-guardar de una corrida en ventanas
    # de calibracion: se resta de la entrada de cada lectura (correccion de sesgo).
    hc_correccion: str = ""
    # Precision mixta: esas familias de MIXTA con el peso de la referencia o en int8
    # RTN (por fila o g128) en vez del W4, en las capas INI:FIN ("" = todas).
    pesos_bf16: tuple[str, ...] = ()
    pesos_int8: tuple[str, ...] = ()
    int8_grupo: str = "fila"
    pesos_capas: str = ""
    lm_head: str = "bf16"
    # Carpeta de `cabeza_q4.py cuantizar` (los lm_head de CABEZA).
    lm_head_pesos: str = ""
    # "INI:FIN": las familias de `rotar` se rotan solo en esas capas ("" = todas).
    rotar_capas: str = ""
    # La tabla de n-gramas recuantizada desde el FP8 (estudio_ple.VARIANTES_PLE).
    ple: str = "fp8"
    # La tabla original en disco (q4-bf16, trozos 120-127) para bf16c15 e int8c15o.
    ple_original: str = ""
    # Los codebooks de estudio_ple (--codigos) para pq1 y pq2.
    ple_codigos: str = ""
    # key_proj y value_proj de la PLE (PLE_PROY).
    ple_proy: str = "bf16"
    # Como se sirve (para medir cuanto se aleja la simulacion del servido):
    # a8_servido: las lineales W4 con A8 con las escalas de `escalas_a8_servidas` y la
    # cuenta exacta del kernel (peso fp32, entrada int8 sin redondear a bf16, salida en
    # el dtype del modelo); atencion_bf16: la atencion con KV int8 con q, K, V y P en
    # bf16 y acumulacion fp32 (como una atencion flash bf16) en vez de todo en fp32.
    a8_servido: bool = False
    atencion_bf16: bool = False

    def __post_init__(self):
        opciones = {
            "pesos": ("w4", "fp"),
            "hc": ("bf16", "int8", "w4a8"),
            "router": ("fp16", "int8"),
            "indexer": ("fp16", "int8"),
            "escala_hc": ("token", "estatica"),
            "kv": ("fp", "int8", "sk44"),
            "hess_pasadas": ("0", "todas"),
            "rot_fila": ("placa", "cabeza"),
            "kv_rot": ("no", "k", "kv"),
            "int8_grupo": ("fila", "128"),
            "lm_head": LM_HEAD,
            "ple": estudio_ple.VARIANTES_PLE,
            "ple_proy": PLE_PROY,
        }
        for campo, validos in opciones.items():
            if getattr(self, campo) not in validos:
                raise ValueError(
                    f"{campo}={getattr(self, campo)!r}: no es de {validos}"
                )
        if self.hc_lectura:
            import estudio_hc_int8

            if self.hc_lectura not in estudio_hc_int8.VARIANTES:
                raise ValueError(f"hc_lectura={self.hc_lectura!r}")
            if self.hc != "bf16":
                raise ValueError("hc_lectura va con hc bf16 (cuantiza ella)")
        if self.hc_ruido:
            if not self.hc_lectura:
                raise ValueError("hc_ruido va con hc_lectura")
            tabla = ruidos_hc(self.hc_ruido)
            if not tabla or not all(v > 0 for v in tabla.values()):
                raise ValueError(f"hc_ruido={self.hc_ruido!r}")
        if self.hc_correccion:
            if not self.hc_lectura or not os.path.exists(self.hc_correccion):
                raise ValueError(f"hc_correccion={self.hc_correccion!r}")
        if self.hc_lectura_capas:
            ini, fin = (int(v) for v in self.hc_lectura_capas.split(":"))
            if not self.hc_lectura or not 0 <= ini < fin:
                raise ValueError(f"hc_lectura_capas={self.hc_lectura_capas!r}")
        for campo in ("pesos_bf16", "pesos_int8"):
            if set(getattr(self, campo)) - set(MIXTA):
                raise ValueError(f"{campo}: familias de {sorted(MIXTA)}")
        if self.pesos_bf16 or self.pesos_int8:
            if self.pesos != "w4":
                raise ValueError("pesos_bf16/pesos_int8 van con pesos w4")
            nb, ni = self.mixta_nombres()
            if nb & ni:
                raise ValueError(f"en bf16 y en int8 a la vez: {sorted(nb & ni)}")
        if self.pesos_capas:
            ini, fin = (int(v) for v in self.pesos_capas.split(":"))
            if not (self.pesos_bf16 or self.pesos_int8) or not 0 <= ini < fin:
                raise ValueError(f"pesos_capas={self.pesos_capas!r}")
        if self.rotar_capas:
            ini, fin = (int(v) for v in self.rotar_capas.split(":"))
            if not self.rotar or not 0 <= ini < fin:
                raise ValueError(f"rotar_capas={self.rotar_capas!r}")
        if set(self.rotar) - set(ROTABLES):
            raise ValueError(f"rotar: {sorted(set(self.rotar) - set(ROTABLES))}")
        if self.pesos == "w4" and self.n0 is None:
            raise ValueError("pesos w4 necesita n0 (sin valor por defecto: barrerlo)")
        if self.core_fp16 and self.nucleo is None:
            raise ValueError("core_fp16 necesita el nucleo (adaptador o --nucleo)")
        if (self.ple in estudio_ple.CON_ORIGINAL) != bool(self.ple_original):
            raise ValueError("ple_original va con (y solo con) "
                             f"{estudio_ple.CON_ORIGINAL}")
        if (self.ple in estudio_ple.PQ) != bool(self.ple_codigos):
            raise ValueError(f"ple_codigos va con (y solo con) {list(estudio_ple.PQ)}")
        if self.a8_servido and not (self.pesos == "w4" and self.a8):
            raise ValueError("a8_servido va con pesos w4 y a8")
        if self.a8_servido and self.hc == "w4a8":
            raise ValueError("a8_servido no cubre la HC en w4a8")
        if self.atencion_bf16 and self.kv != "int8":
            raise ValueError("atencion_bf16 va con kv int8")
        if self.tp < 1 or self.tp & (self.tp - 1):
            raise ValueError(f"tp={self.tp}: tiene que ser potencia de 2")
        if self.bloque_down < 1 or self.bloque_down & (self.bloque_down - 1):
            raise ValueError(f"bloque_down={self.bloque_down}: potencia de 2")

    def mixta_nombres(self) -> tuple[set, set]:
        """(lineales en bf16, lineales en int8) de --pesos-bf16 y --pesos-int8."""
        return (
            {n for f in self.pesos_bf16 for n in MIXTA[f]},
            {n for f in self.pesos_int8 for n in MIXTA[f]},
        )

    def mixta_en(self, capa: int) -> tuple[set, set]:
        """`mixta_nombres` si la capa esta en pesos_capas (o no hay rango)."""
        if self.pesos_capas:
            ini, fin = (int(v) for v in self.pesos_capas.split(":"))
            if not ini <= capa < fin:
                return set(), set()
        return self.mixta_nombres()

    def rota_capa(self, capa: int | None) -> bool:
        """Si las familias de `rotar` se rotan en esa capa (None: sin capa)."""
        if not self.rotar_capas or capa is None:
            return True
        ini, fin = (int(v) for v in self.rotar_capas.split(":"))
        return ini <= capa < fin

    def calibra(self) -> bool:
        return self.pesos == "w4" or self.escala_hc == "estatica"

    def clave_calib(self) -> dict:
        return {"hess_pasadas": self.hess_pasadas, "hc": self.hc == "w4a8"}

    def clave_pesos(self) -> dict:
        d = {"pesos": self.pesos, "rotar": sorted(self.rotar), "n0": self.n0}
        d.update(self.clave_calib(), hc_modo=self.hc, damp=self.damp)
        d.update(
            version=VERSION,
            rot_fila=self.rot_fila,
            tp=self.tp,
            bloque_down=self.bloque_down,
            hc_rot=self.hc_rot,
        )
        return d


def clave_receta(r: Receta) -> dict:
    """La receta para las huellas: sin hc_lectura ni los campos de precision mixta
    cuando estan apagados, asi las corridas de antes conservan su carpeta."""
    d = dataclasses.asdict(r)
    for k in ("hc_lectura", "hc_lectura_capas", "hc_ruido", "hc_correccion",
              "pesos_bf16", "pesos_int8"):
        if not d[k]:
            del d[k]
    defectos = {"int8_grupo": "fila", "pesos_capas": "", "lm_head": "bf16",
                "lm_head_pesos": "",
                "rotar_capas": "", "a8_servido": False, "atencion_bf16": False,
                "ple": "fp8", "ple_original": "", "ple_codigos": "",
                "ple_proy": "bf16"}
    for k, defecto in defectos.items():
        if d[k] == defecto:
            del d[k]
    if r.hc_correccion:
        d["hc_correccion_sha"] = hashlib.sha256(
            pathlib.Path(r.hc_correccion).read_bytes()).hexdigest()
    if r.ple_codigos:
        d["ple_codigos_sha"] = hashlib.sha256(
            pathlib.Path(r.ple_codigos).read_bytes()).hexdigest()
    if r.hc_ruido.startswith("archivo:"):
        d["hc_ruido_tabla"] = sorted(ruidos_hc(r.hc_ruido).items())
    return d


def ruidos_hc(texto: str) -> dict:
    """La REL de ruido por lectura de --hc-ruido: {"c05_attn": 1e-2} para
    "5:1e-2", {"*": REL} para "todas:REL", y la tabla del TSV para "archivo:RUTA"."""
    modo, valor = texto.split(":", 1)
    if modo == "todas":
        return {"*": float(valor)}
    if modo == "archivo":
        filas = list(csv.DictReader(open(valor), delimiter="\t"))
        col = "rel" if filas and "rel" in filas[0] else "err_entrada"
        return {f["lectura"]: float(f[col]) for f in filas}
    if int(modo) < 0:
        raise ValueError(f"hc_ruido={texto!r}")
    return {f"c{int(modo):02d}_attn": float(valor)}


def ruido_de_lectura(texto: str, tabla: dict, lectura: str) -> tuple[float, int]:
    """(REL, semilla) del ruido de una lectura; "CAPA:REL" conserva la semilla 0 de
    las corridas de antes, los otros modos la sacan del nombre de la lectura."""
    if texto.split(":", 1)[0] not in ("todas", "archivo"):
        return tabla.get(lectura, 0.0), 0
    semilla = zlib.crc32(lectura.encode())
    if "*" in tabla:
        return tabla["*"], semilla
    if lectura not in tabla:
        raise KeyError(f"--hc-ruido {texto}: falta la lectura {lectura}")
    return tabla[lectura], semilla


def huella(d) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def familia(nombre: str) -> str | None:
    return FAMILIAS.get(nombre)


def familia_hess(nombre: str) -> str:
    """La X^T X que usa una lineal: el indexer lee la misma entrada que q/k/v."""
    f = FAMILIAS[nombre]
    return "qkv_proj" if f == "indexer" else f


def _pot2(n: int, que: str) -> int:
    if n < 1 or n & (n - 1):
        raise ValueError(f"{que}: bloque {n}, la Hadamard pide potencia de 2")
    return n


def rotaciones_receta(r: Receta, cfg) -> dict[str, tuple]:
    """(bloque, signos o None, "cuant") de lo que la receta cambia sobre
    `medir_cresta.rotaciones` (ESTUDIO_A8 §3, "Que tiene que llevar el checkpoint").

    - o_proj y out_proj con --rot-fila placa: Hadamard del ancho de cada placa
      (entrada / tp; 4096 / 2 = 2048 en el 35B) con los signos de ese ancho
      repetidos en cada placa, como `por_placa` de estudio_a8.py. Con "cabeza",
      la de `cuant.rotacion_de` (256 y 128, sin signos).
    - down_proj (expertos y compartido): Hadamard de --bloque-down (256: cabe en
      la placa con TP=2), sin signos; con una intermedia menor (pruebas), la
      intermedia.
    - HC (solo si va en int8 y --hc-rot): xn con la H de su ancho entero (hc_count
      * hidden, 8192) y up con la de hc_lowrank (256), las dos con signos.
    """
    out = {}
    if r.rot_fila == "placa":
        anchos = {
            "o_proj": cfg.num_attention_heads * cfg.head_dim,
            "out_proj": cfg.linear_num_value_heads * cfg.linear_value_head_dim,
        }
        for fam, n in anchos.items():
            if n % r.tp:
                raise ValueError(f"{fam}: entrada {n} no se parte en {r.tp} placas")
            b = _pot2(n // r.tp, fam)
            out[fam] = (b, cuant.signos(b).repeat(r.tp), "cuant")
    for fam, n in (
        ("down_proj", cfg.moe_intermediate_size),
        ("down_proj_comp", cfg.shared_expert_intermediate_size),
    ):
        out[fam] = (_pot2(min(r.bloque_down, n), fam), None, "cuant")
    xn = _pot2(cfg.hc_count * cfg.hidden_size, "xn")
    up = _pot2(cfg.hc_lowrank, "up")
    for lado in ("attn", "mlp"):
        out[f"xn_{lado}"] = (xn, cuant.signos(xn), "cuant")
        out[f"up_{lado}"] = (up, cuant.signos(up), "cuant")
    return out


class Plan:
    """Lo que la receta le hace a cada lineal: rotacion, int8 y si va en W4."""

    def __init__(self, receta: Receta, cfg):
        self.r, self.cfg = receta, cfg
        self.rot = dict(medir_cresta.rotaciones(cfg))
        self.rot.update(rotaciones_receta(receta, cfg))
        self._entrada: dict = {}

    def rotacion(self, nombre: str, capa: int | None = None):
        """(bloque, signos o None) de la entrada de la lineal, o None.

        Es la R que `cuantizar_capa` pliega en el peso (W.R) y que el kernel aplica a
        la entrada (R^T x); nunca se aplica al peso al servir.
        """
        fam = familia(nombre)
        if fam is None or fam in FUERA:
            return None
        if nombre in HC:
            if self.r.hc == "bf16" or not self.r.hc_rot:
                return None
            bloque, sg, _ = self.rot[fam]
            return bloque, sg
        if nombre in ROUTER and not (self.r.router_rot or self.r.router == "int8"):
            return None
        flag = "down_proj" if fam == "down_proj_comp" else fam
        bloque, sg, origen = self.rot[fam]
        if flag not in self.r.rotar or origen != "cuant":
            return None
        if not self.r.rota_capa(capa):
            return None
        return bloque, sg

    def cuantizadas(self, tipo: str) -> tuple[str, ...]:
        """Las lineales (y los expertos) que van en W4 en una capa de ese tipo."""
        if self.r.pesos != "w4":
            return ()
        hc = HC if self.r.hc == "w4a8" else ()
        return LINEALES[tipo] + COMPARTIDO + EXPERTOS + hc

    def en_nucleo(self, capa: int) -> bool:
        n = self.r.nucleo
        return n is not None and n[0] <= capa < n[1]

    def entrada(self, capa: int, nombre: str):
        """(rotacion, modo int8: None | "token" | "estatica", familia, partes) o None.

        partes: escalas int8 por token. Las lineales de fila (o_proj, out_proj,
        down_proj) ven con TP=tp un trozo de la entrada por placa y cada placa la
        cuantiza con su escala (ESTUDIO_A8 §1, "dos escalas por token").
        """
        clave = (capa, nombre)
        if clave not in self._entrada:
            self._entrada[clave] = self._calcular(capa, nombre)
        return self._entrada[clave]

    def _calcular(self, capa: int, nombre: str):
        fam = familia(nombre)
        if fam is None or fam in FUERA:
            return None
        r = self.r
        if nombre in ROUTER:
            a8 = r.router == "int8"
        elif nombre in HC:
            a8 = r.hc != "bf16"
        elif nombre == INDEXER:
            a8 = r.indexer == "int8"
        else:
            a8 = True
        if not r.a8 or (r.core_fp16 and self.en_nucleo(capa)):
            a8 = False
        modo = None
        if a8:
            estatica = r.escala_hc == "estatica" and fam in SALIDA_HC
            modo = "estatica" if estatica else "token"
        rot = self.rotacion(nombre, capa)
        if rot is None and modo is None:
            return None
        partes = self.r.tp if fam in FILA else 1
        return rot, modo, fam, partes


# ----------------------------------------------------------------- calibracion


class Acumulador:
    """Las Hessianas de una capa, las escalas de entrada y la muestra apartada."""

    def __init__(self, cfg, dev="cpu"):
        self.cfg, self.dev = cfg, dev
        self.planas: dict[str, cuant.Hess] = {}
        self.moe: dict[str, cuant.HessMoE] = {}
        self.amax_rot: dict[str, float] = {}
        self.pasos: list[str] = []
        self.apartada: dict | None = None
        h = cfg.hidden_size
        self._rot = (h, cuant.signos(h))

    def sumar(self, fam: str, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1])
        if fam not in self.planas:
            self.planas[fam] = cuant.Hess(x.shape[-1], self.dev)
        self.planas[fam].sumar(x)
        if fam in SALIDA_HC:
            xr = cuant.rotar(x.float(), *self._rot)
            m = float(xr.abs().max()) if len(xr) else 0.0
            self.amax_rot[fam] = max(self.amax_rot.get(fam, 0.0), m)

    def sumar_experto(self, fam: str, e: int, x: torch.Tensor) -> None:
        if fam not in self.moe:
            self.moe[fam] = cuant.HessMoE(self.cfg.num_experts, x.shape[-1], self.dev)
        self.moe[fam].sumar_experto(e, x)

    def hessiana(self, fam: str) -> torch.Tensor:
        return self.planas[fam].H

    def escalas(self) -> dict:
        """{familia: (max|x|, max|x rotada|)} de las entradas de subcapa."""
        return {
            f: (float(self.planas[f].amax.max()), self.amax_rot[f])
            for f in SALIDA_HC
            if f in self.planas and f in self.amax_rot
        }

    def guardar(self, ruta) -> None:
        d = {
            "pasos": list(self.pasos),
            "planas": {
                f: {
                    "triu": cuant.triu(h.H).cpu(),
                    "n": h.n,
                    "amax": h.amax.cpu(),
                    "sq": h.sq.cpu(),
                }
                for f, h in self.planas.items()
            },
            "moe": {f: {"T": h.T.cpu(), "n": h.n} for f, h in self.moe.items()},
            "amax_rot": dict(self.amax_rot),
            "apartada": self.apartada,
        }
        torch.save(d, f"{ruta}.tmp")
        os.replace(f"{ruta}.tmp", ruta)

    @classmethod
    def cargar(cls, ruta, cfg, dev="cpu") -> "Acumulador":
        d = torch.load(ruta, map_location="cpu", weights_only=False)
        ac = cls(cfg, dev)
        ac.pasos, ac.amax_rot, ac.apartada = d["pasos"], d["amax_rot"], d["apartada"]
        for f, v in d["planas"].items():
            h = cuant.Hess(len(v["amax"]), dev)
            h.H = cuant.de_triu(v["triu"].to(dev), len(v["amax"]))
            h.amax, h.sq, h.n = v["amax"].to(dev), v["sq"].to(dev), v["n"]
            ac.planas[f] = h
        for f, v in d["moe"].items():
            n = (math.isqrt(8 * v["T"].shape[-1] + 1) - 1) // 2
            h = cuant.HessMoE(v["T"].shape[0], n, dev)
            h.T, h.n = v["T"].to(dev), v["n"]
            ac.moe[f] = h
        return ac


def pasos_que_suman(pasos, hess_pasadas: str) -> dict[int, list[str]]:
    """Por capa, los pasos que suman a sus Hessianas: el primero o todos."""
    out: dict[int, list[str]] = {}
    for p in pasos:
        if p.tipo == "capa":
            suyos = out.setdefault(p.capa, [])
            if hess_pasadas == "todas" or not suyos:
                suyos.append(p.nombre)
    return out


def dir_capa(base, i: int) -> pathlib.Path:
    return pathlib.Path(base) / f"capa_{i:02d}"


def calibrada(base, i: int) -> bool:
    return (dir_capa(base, i) / "CALIBRADA").exists()


class Calibrador(referencia.Observador):
    """Junta las Hessianas de cada capa y las deja en <base>/capa_NN/hess.pt.

    Las ventanas s < apartar no suman: su entrada a la capa (primer paso que suma) se
    guarda para medir el error local. Cada paso que suma carga lo de los anteriores y
    lo vuelve a guardar; la capa queda CALIBRADA al terminar su ultimo paso.
    """

    def __init__(self, cfg, pasos, base, receta, apartar, ids, dev="cpu", antes=None):
        self.cfg, self.base, self.apartar, self.dev = cfg, base, apartar, dev
        self.ids, self.antes = ids, antes
        self.suman = pasos_que_suman(pasos, receta.hess_pasadas)
        self.de_paso = {n: c for c, ns in self.suman.items() for n in ns}
        self.hc = receta.hc == "w4a8"
        self.ac, self.sumar_ahora, self.asas = None, False, []

    def ruta(self, i: int) -> pathlib.Path:
        return dir_capa(self.base, i) / "hess.pt"

    def al_cargar(self, paso, modulo) -> None:
        self.ac, self.asas, self.modulo = None, [], modulo
        i = self.de_paso.get(paso.nombre)
        if i is None or calibrada(self.base, i):
            return
        if self.antes is not None and paso.nombre == self.suman[i][0]:
            self.antes(i)
        dir_capa(self.base, i).mkdir(parents=True, exist_ok=True)
        ruta = self.ruta(i)
        ac = (
            Acumulador.cargar(ruta, self.cfg, self.dev)
            if ruta.exists()
            else Acumulador(self.cfg, self.dev)
        )
        if paso.nombre in ac.pasos:
            return
        self.ac = ac
        if not ac.pasos and self.apartar:
            ac.apartada = {"x": [], "s": list(range(self.apartar))}
            ac.apartada["ids"] = np.asarray(self.ids[: self.apartar])
            self.asas.append(modulo.register_forward_pre_hook(self._mirar_entrada))

    def _mirar_entrada(self, _m, args):
        if self.s0 < self.apartar:
            n = min(self.s1, self.apartar) - self.s0
            self.ac.apartada["x"].append(args[0][:n].detach().cpu().clone())

    def lote(self, paso, s0, s1) -> None:
        if s0 < self.apartar < s1:
            raise ValueError(f"--micro tiene que dividir --apartar ({self.apartar})")
        self.s0, self.s1 = s0, s1
        self.sumar_ahora = s0 >= self.apartar

    def entrada(self, paso, nombre, x, experto=None):
        if self.ac is None or not self.sumar_ahora:
            return
        if experto is not None:
            if nombre in MOE:
                self.ac.sumar_experto(MOE[nombre], experto, x)
        elif nombre in HESS:
            self.ac.sumar(HESS[nombre], x)
        elif self.hc and nombre in HESS_HC:
            self.ac.sumar(HESS_HC[nombre], x)

    def fin_paso(self, paso) -> None:
        for a in self.asas:
            a.remove()
        m, self.modulo = getattr(self, "modulo", None), None
        soltar(m)
        i = self.de_paso.get(paso.nombre)
        if i is None or calibrada(self.base, i):
            return
        if self.ac is not None:
            ap = self.ac.apartada
            if ap is not None and isinstance(ap["x"], list):
                ap["x"] = torch.cat(ap["x"]) if ap["x"] else None
            self.ac.pasos.append(paso.nombre)
            self.ac.guardar(self.ruta(i))
            self.ac = None
        if paso.nombre == self.suman[i][-1]:
            hechos = torch.load(self.ruta(i), weights_only=False, mmap=True)["pasos"]
            if hechos == self.suman[i]:
                marca(dir_capa(self.base, i), "CALIBRADA")


def marca(d, nombre: str, texto: str = "ok") -> None:
    d = pathlib.Path(d)
    (d / f"{nombre}.tmp").write_text(texto)
    os.replace(d / f"{nombre}.tmp", d / nombre)


def calibrar(
    modelo,
    ids,
    pasos,
    extra,
    etiqueta,
    base,
    receta,
    micro,
    apartar,
    antes=None,
    obs=(),
):
    """Pasada de referencia sobre `ids` que deja calibradas todas las capas."""
    if apartar >= len(ids):
        raise ValueError(f"--apartar {apartar} deja sin ventanas a las Hessianas")
    capas = sorted({p.capa for p in pasos if p.tipo == "capa"})
    if all(calibrada(base, i) for i in capas):
        return
    cal = Calibrador(
        modelo.cfg, pasos, base, receta, apartar, ids, modelo.dev, antes=antes
    )
    clave = huella({"etiqueta": etiqueta, "apartar": apartar, **receta.clave_calib()})
    referencia.Corrida(
        modelo,
        ids,
        pathlib.Path(base) / "corrida",
        pasos,
        [cal, *obs],
        micro,
        extra,
        etiqueta=f"calib:{clave}",
    ).correr()


# --------------------------------------------------------------------- pesos


def rtn_int8(W: torch.Tensor) -> torch.Tensor:
    """W despues de int8 simetrico por fila (la HC int8 de ANALISIS 9)."""
    Wf = W.float()
    e = (Wf.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    return (Wf / e).round().clamp(-127, 127) * e


def rtn_int8_grupo(W: torch.Tensor, grupo: str, trozo: int = 16) -> torch.Tensor:
    """int8 RTN simetrico por fila o por grupos de 128 de la entrada (la ultima
    dimension), en el dtype de W; los expertos [E, N, K] de a `trozo`."""
    def una(w):
        if grupo == "fila":
            return rtn_int8(w)
        f = w.reshape(*w.shape[:-1], -1, 128)
        return rtn_int8(f).reshape(w.shape)

    if W.dim() == 3:
        return torch.cat([una(W[e : e + trozo]).to(W.dtype)
                          for e in range(0, W.shape[0], trozo)])
    return una(W).to(W.dtype)


def lm_head_servido(W: torch.Tensor, modo: str, tp: int) -> torch.Tensor:
    """El peso efectivo del lm_head [V, K] (fp32) como lo usa el kernel en `modo`.

    int4a8 / int4: q y escalas de `vllm/idiotsavant/lm_head_int4.py`
    (`cuantizar_int4_grupo`, RTN g128, amax/7, escala en el dtype de W). int4a8
    pasa ademas las escalas por `marlin_act_int8_process_scales` (marlin_utils.py
    :494-497; PN130 marlin_s16.py:139-145 da lo mismo con escalas >= 0): int16
    relativo al maximo de cada placa (el lm_head se parte por filas de vocabulario
    entre las `tp` placas), en el dtype de W. int4 (W4A16) dequantiza en el dtype de
    W. int8: RTN por fila, W8A16.
    """
    from vllm.idiotsavant import lm_head_int4

    if modo == "int8":
        return rtn_int8(W).to(W.dtype).float()
    out = []
    for Wp in W.chunk(tp, dim=0):
        n, k = Wp.shape
        qp, esc = lm_head_int4.cuantizar_int4_grupo(Wp)
        q = torch.empty(k, n, dtype=torch.int32, device=Wp.device)
        for j in range(8):
            q[j::8] = (qp >> (4 * j)) & 15
        q = (q - 8).t()  # [n, k]
        del qp
        if modo == "int4a8":
            m = esc.max()
            s16 = (esc / m * 4096).round().to(torch.int16)
            s = s16.float() * (m.float() / 4096)  # [K/G, n]
            out.append(q.float() * s.t().repeat_interleave(lm_head_int4.G, dim=1))
        else:
            s = esc.t().repeat_interleave(lm_head_int4.G, dim=1)  # [n, k] dtype W
            out.append((q.to(W.dtype) * s).float())
        del q
    return torch.cat(out)


def lm_head_cabeza(peso, variante: str, carpeta: str, tp: int,
                   fuente: str | None = None) -> "LmHeadServido":
    """El lm_head de una variante de cabeza_q4 (CABEZA) con la cuenta del kernel
    (`cabeza_q4.peso_efectivo`): pesos de `carpeta`; con `fuente` (huella del
    lm_head del checkpoint) corta si son de otro."""
    import cabeza_q4

    if not carpeta:
        raise SystemExit(f"--lm-head {variante} necesita --lm-head-pesos")
    v = cabeza_q4.VARIANTES[variante]
    t = cabeza_q4.cargar_variante(carpeta, variante, fuente)
    if tuple(t["q"].shape) != tuple(peso.shape):
        raise SystemExit(f"lm_head {variante}: {tuple(t['q'].shape)} contra el del "
                         f"modelo {tuple(peso.shape)}")
    W = cabeza_q4.peso_efectivo(t, v, tp, peso.dtype).to(peso.device)
    rot = cabeza_q4.rotacion(peso.shape[-1]) if v.rotar else None
    return LmHeadServido(W, v.a8, rot)


@torch.no_grad()
def cuantizar_capa(capa, i: int, ac: Acumulador, plan: Plan, dev, lote: int = 16,
                   expertos: dict | None = None):
    """GPTQ de las lineales de la capa i (modulo `capa`) con las Hessianas de `ac`.

    Args:
        expertos: tensores W4 ya hechos de los expertos de esta capa (nombres del
            checkpoint, ``...mlp.experts...``): se usan tal cual en vez del GPTQ de
            los expertos (el ajuste LoRA no los toca y se entrena contra ellos).

    Returns:
        (tensores con los nombres del checkpoint, informe con el error de pesos y de
        salida de cada lineal y de cada experto).
    """
    tipo = plan.cfg.layer_types[i]
    pref = f"{PREF}layers.{i}."
    tens, err_w, err_s = {}, {}, {}
    for nombre in plan.cuantizadas(tipo):
        if nombre in EXPERTOS:
            continue
        W = capa.get_submodule(nombre).weight.detach().to(dev, torch.float32)
        H = ac.hessiana(familia_hess(nombre)).to(dev)
        rot = plan.rotacion(nombre)
        if rot is not None:
            W, H = cuant.rotar(W, *rot), cuant.rotar_hessiana(H, *rot)
        Q, S = cuant.gptq(W, H, plan.r.damp)
        tens.update(cuant.tensores_lineal(pref + nombre, Q, S))
        Wd = cuant.decuant(Q, S)
        err_w[nombre] = float(cuant.error_pesos(W, Wd))
        err_s[nombre] = float(cuant.error_salida(W, Wd, H))
    info = {"error_pesos": err_w, "error_salida": err_s}
    if plan.r.pesos != "w4":
        return tens, info
    if expertos is not None:
        pref_e = pref + "mlp.experts"
        propios = {k: v for k, v in expertos.items() if k.startswith(pref_e)}
        if not propios:
            raise ValueError(f"capa {i}: no hay expertos para reusar")
        tens.update(propios)
        info["expertos"] = "reusados"
        return tens, info
    expertos = capa.mlp.experts
    QS, info_e = {}, {}
    for nombre, param in (
        ("mlp.experts.gate_up_proj", expertos.gate_up_proj),
        ("mlp.experts.down_proj", expertos.down_proj),
    ):
        hm = ac.moe[MOE[nombre]]
        comun = hm.comun()
        rot = plan.rotacion(nombre)
        Qs, Ss, ew, es = [], [], [], []
        for e0 in range(0, param.shape[0], lote):
            ee = list(range(e0, min(e0 + lote, param.shape[0])))
            W = param.detach()[ee].to(dev, torch.float32)
            H = hm.encogida(ee, plan.r.n0, comun).to(dev)
            if rot is not None:
                W, H = cuant.rotar(W, *rot), cuant.rotar_hessiana(H, *rot)
            Q, S = cuant.gptq(W, H, plan.r.damp)
            Wd = cuant.decuant(Q, S)
            Qs.append(Q.cpu())
            Ss.append(S.cpu())
            ew += cuant.error_pesos(W, Wd).tolist()
            es += cuant.error_salida(W, Wd, H).tolist()
        QS[nombre] = (torch.cat(Qs), torch.cat(Ss))
        info_e[nombre] = {"error_pesos": ew, "error_salida": es}
        err_w[nombre] = max(ew)
        err_s[nombre] = max(es)
    tens.update(
        cuant.tensores_expertos(
            pref + "mlp.experts",
            *QS["mlp.experts.gate_up_proj"],
            *QS["mlp.experts.down_proj"],
        )
    )
    info["expertos"] = info_e
    info["tokens_por_experto"] = ac.moe["moe"].n.tolist()
    return tens, info


def pesos_efectivos(tens: dict, i: int, nombres) -> dict:
    """Los pesos decuantizados (base rotada) de esas lineales y de los expertos."""
    pref = f"{PREF}layers.{i}."
    out = {}
    if set(EXPERTOS) & set(nombres):
        Qgu, Sgu, Qd, Sd = cuant.leer_expertos(tens, pref + "mlp.experts")
        if EXPERTOS[0] in nombres:
            out[EXPERTOS[0]] = cuant.decuant(Qgu, Sgu)
        if EXPERTOS[1] in nombres:
            out[EXPERTOS[1]] = cuant.decuant(Qd, Sd)
    for nombre in nombres:
        if nombre not in EXPERTOS:
            out[nombre] = cuant.decuant(*cuant.leer_lineal(tens, pref + nombre))
    return out


# --a8-servido: las escalas de grupo como las deja el arranque con A8 (a8_q4.py).
# Marlin W4A8 (marlin_act_int8_process_scales / marlin_s16.procesar_escalas) pasa las
# escalas, ya en bf16 (params_dtype; el checkpoint las trae en fp16), a int16 contra el
# maximo de |s| del tensor de cada placa, con la cuenta en bf16; la escala global es
# ese maximo / 4096. Despues a8_q4.unificar_escalas da la misma escala global a los
# pares que leen la misma entrada (in_proj_qkvz con in_proj_ba, qkv_proj con
# index_qk_proj) si ninguna escala cambia mas de TOPE_UNIFICAR ni pasa a cero. El
# producto int8 x int4 y la suma por grupo son enteros exactos (marlin_template.h):
# el peso efectivo es q * s16 * global, sin redondeos en bf16.
TOPE_UNIFICAR = 2.0**-6


def _mitades(n: int, tp: int, r: int, ini: int = 0) -> slice:
    """La parte de la placa r de n filas (o grupos) desde ini; si n no se divide (el
    modelo chico de las pruebas), todo en la placa 0."""
    if n % tp:
        return slice(ini, ini + n) if r == 0 else slice(ini, ini)
    paso = n // tp
    return slice(ini + r * paso, ini + (r + 1) * paso)


def _placas_a8(S: dict, tp: int) -> list[dict]:
    """Los tensores de escalas de cada placa: {lineal servida: [(nombre, indice)]}.

    S: escalas por lineal de transformers ([N, grupos]; los expertos [E, N, grupos]).
    Filas o grupos de cada placa como los parte vLLM con TP=tp: in_proj_qkv por q, k y
    v; in_proj_z, in_proj_b, in_proj_a, q/k/v_proj, gate y up por filas; out_proj,
    o_proj y los down por grupos de la entrada; index_qk_proj replicada. El experto
    compartido va fundido en la MoE (un experto mas: el maximo es de todos).
    """
    placas = []
    for r in range(tp):
        p: dict[str, list] = {}

        def poner(clave, nombre, indice, p=p):
            if nombre in S and S[nombre][indice].numel():
                p.setdefault(clave, []).append((nombre, indice))

        qkv, z = "linear_attn.in_proj_qkv", "linear_attn.in_proj_z"
        if qkv in S and z in S:
            nz = S[z].shape[0]
            kd = (S[qkv].shape[0] - nz) // 2
            for ini, n in ((0, kd), (kd, kd), (2 * kd, nz)):
                poner("qkvz", qkv, (_mitades(n, tp, r, ini),))
            poner("qkvz", z, (_mitades(nz, tp, r),))
        for n in ("linear_attn.in_proj_b", "linear_attn.in_proj_a"):
            if n in S:
                poner("ba", n, (_mitades(S[n].shape[0], tp, r),))
        for n in LINEALES["indexed_attention"][:3]:
            if n in S:
                poner("qkv", n, (_mitades(S[n].shape[0], tp, r),))
        poner("index_qk", INDEXER, (slice(None),))
        for n in ("linear_attn.out_proj", "self_attn.o_proj"):
            if n in S:
                poner(n, n, (slice(None), _mitades(S[n].shape[1], tp, r)))
        gu, d = EXPERTOS
        if gu in S:
            i2 = S[gu].shape[1] // 2
            for ini in (0, i2):
                poner("w13", gu, (slice(None), _mitades(i2, tp, r, ini)))
        for n in COMPARTIDO[:2]:
            if n in S:
                poner("w13", n, (_mitades(S[n].shape[0], tp, r),))
        if d in S:
            poner("w2", d, (slice(None), slice(None), _mitades(S[d].shape[2], tp, r)))
        n = COMPARTIDO[2]
        if n in S:
            poner("w2", n, (slice(None), _mitades(S[n].shape[1], tp, r)))
        placas.append(p)
    return placas


def _int16_marlin(trozos: list[torch.Tensor]) -> tuple[list[torch.Tensor], float]:
    """marlin_s16.procesar_escalas sobre la concatenacion de `trozos` (en bf16)."""
    sb = [t.to(torch.bfloat16) for t in trozos]
    m = torch.stack([t.abs().max() for t in sb]).max()
    s16 = [(t / m * 4096).round().to(torch.int16) for t in sb]
    return s16, float(1 / 4096 * m.float())


def _unificar(a, b) -> tuple[bool, float]:
    """a8_q4.unificar_escalas sobre dos lineales servidas: (s16 [lista], g) cada una."""
    gmax = max(a[1], b[1])
    peor, cero, nuevos = 0.0, False, []
    for s16s, g in (a, b):
        nl = []
        for s16 in s16s:
            exacto = s16.float() * (g / gmax)
            nuevo = exacto.round()
            nz = s16 != 0
            if bool(nz.any()):
                rel = ((nuevo - exacto).abs() / exacto.clamp_min(1e-30))[nz]
                peor = max(peor, float(rel.max()))
                cero = cero or bool((nuevo[nz] == 0).any())
            nl.append(nuevo.to(torch.int16))
        nuevos.append(nl)
    if cero or peor > TOPE_UNIFICAR:
        return False, peor
    a[0][:], b[0][:] = nuevos
    a[1] = b[1] = gmax
    return True, peor


def escalas_a8_servidas(S: dict, tp: int) -> tuple[dict, list]:
    """Las escalas efectivas (fp32, s16 * global) que usa Marlin W4A8 al servir.

    S: {lineal: escalas del checkpoint}. Devuelve las escalas con la forma de S y, por
    placa, si se unifico cada par y el mayor cambio relativo. index_qk_proj esta
    replicada y cada placa la unifica con su qkv_proj: queda la de la placa 0.
    """
    out = {
        n: torch.empty(s.shape, dtype=torch.float32, device=s.device)
        for n, s in S.items()
    }
    informe = []
    for r, placa in enumerate(_placas_a8(S, tp)):
        hechas = {}
        for clave, vistas in placa.items():
            hechas[clave] = list(_int16_marlin([S[n][ix] for n, ix in vistas]))
        fila = {"placa": r}
        for x, y in (("qkvz", "ba"), ("qkv", "index_qk")):
            if x in hechas and y in hechas:
                fila[f"{x}+{y}"] = _unificar(hechas[x], hechas[y])
        informe.append(fila)
        for clave, vistas in placa.items():
            if clave == "index_qk" and r > 0:
                continue
            s16s, g = hechas[clave]
            for (n, ix), s16 in zip(vistas, s16s, strict=True):
                out[n][ix] = s16.float() * g
    return out, informe


def pesos_a8_servidos(tens: dict, i: int, nombres, tp: int) -> tuple[dict, list]:
    """Como `pesos_efectivos` pero con las escalas de `escalas_a8_servidas`."""
    pref = f"{PREF}layers.{i}."
    Q, S = {}, {}
    if set(EXPERTOS) & set(nombres):
        Qgu, Sgu, Qd, Sd = cuant.leer_expertos(tens, pref + "mlp.experts")
        Q[EXPERTOS[0]], S[EXPERTOS[0]] = Qgu, Sgu
        Q[EXPERTOS[1]], S[EXPERTOS[1]] = Qd, Sd
    for nombre in nombres:
        if nombre not in EXPERTOS:
            Q[nombre], S[nombre] = cuant.leer_lineal(tens, pref + nombre)
    negativas = [n for n, s in S.items() if bool((s < 0).any())]
    if negativas:
        raise ValueError(f"--a8-servido: escalas negativas en {negativas}")
    efectivas, informe = escalas_a8_servidas(S, tp)
    out = {n: cuant.decuant(Q[n], efectivas[n]) for n in nombres if n in Q}
    return out, informe


# ----------------------------------------------------------------- simulacion


def _repetir(x: torch.Tensor, n: int) -> torch.Tensor:
    return x if n == 1 else x.repeat_interleave(n, dim=1)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def atencion_float(
    q, k, v, mascara, escala, trozo=TROZO_ATENCION, bf16=False
) -> torch.Tensor:
    """softmax(q k^T * escala + mascara) v en fp32; q [B, H, L, D], k/v [B, KV, L, D].

    Por trozos de `trozo` consultas: con L = 4096 y 16 cabezas, los pesos de una
    ventana entera son 1 GiB en fp32 por ventana (y otro tanto el softmax); por
    trozos de 512, 128 MiB. Cada fila del softmax es la misma cuenta.

    Con `bf16`, q, k, v y las probabilidades redondeadas a bf16 y las cuentas en fp32
    (los productos de dos bf16 son exactos en fp32): una atencion flash en bf16.

    Devuelve [B, L, H, D] (como las funciones de atencion de transformers).
    """
    a_float = _bf16 if bf16 else (lambda x: x.float())
    n = q.shape[1] // k.shape[1]
    k, v = _repetir(a_float(k), n), _repetir(a_float(v), n)
    out = []
    for i in range(0, q.shape[2], trozo):
        w = a_float(q[:, :, i : i + trozo]) @ k.mT * escala
        if mascara is not None:
            m = mascara if mascara.shape[-2] == 1 else mascara[..., i : i + trozo, :]
            w = w + m.float()
        p = w.softmax(-1)
        out.append((_bf16(p) if bf16 else p) @ v)
        del w
    return torch.cat(out, 2).transpose(1, 2)


def signos_kv(d: int) -> torch.Tensor:
    """Signos de la rotacion de K y V por cabeza: los de sk44 (`signos_defecto`)
    con su dim (256); con otra (pruebas), `cuant.signos`."""
    if d == sk44_emu.QD:
        return torch.from_numpy(sk44_emu.signos_defecto()).to(torch.int8)
    return cuant.signos(d)


def kv_int8_rotada(x: torch.Tensor, rotar: bool) -> torch.Tensor:
    """K o V [B, KV, L, D] por int8 por (token, cabeza) y vuelta, en float.

    Con `rotar`, en la base rotada (signos y H de la cabeza) y desrotada: es lo mismo
    que rotar q (K) o desrotar la salida de P.V (V) en el kernel.
    """
    y = x.transpose(1, 2).float()
    if rotar:
        sg = signos_kv(y.shape[-1])
        y = cuant.rotar(y, y.shape[-1], sg)
    y = cuant.kv_decuant(*cuant.kv_int8(y))
    if rotar:
        y = cuant.desrotar(y, y.shape[-1], sg)
    return y.transpose(1, 2)


def atencion_sk44(q, k, v, indices) -> torch.Tensor:
    """La atencion de decode de sk44 emulada, una consulta por posicion.

    q [B, 16, L, 256], k/v [B, 2, L, 256], indices [B, L, n] (posiciones fisicas de
    la KV, -1 sin key) -> [B, L, 16, 256] fp32. La KV se escribe con `escribir_kv`
    (sus propias escalas) en paginas de 16 tokens.
    """
    E = sk44_emu
    B, H, L, D = q.shape
    if (H, k.shape[1], D) != (E.HQ, E.NH, E.QD):
        raise ValueError(
            f"sk44 es de {E.HQ} cabezas, {E.NH} de KV y dim {E.QD}: aca hay "
            f"{H}, {k.shape[1]} y {D}"
        )
    if indices.shape[-1] > E.NIDX:
        raise ValueError(f"{indices.shape[-1]} keys por consulta > {E.NIDX}")
    bs = 16
    blk = bs * E.NH * E.BYTES_TOKEN_CABEZA
    npag = -(-L // bs)
    out = torch.empty(B, L, H, D)
    for b in range(B):
        qb = q[b].transpose(0, 1).float().cpu().numpy()
        kb = k[b].transpose(0, 1).float().cpu().numpy()
        vb = v[b].transpose(0, 1).float().cpu().numpy()
        refs = E.referencias(kb, vb)
        pool = np.zeros(npag * blk, np.int8)
        E.escribir_kv(pool, kb, vb, np.arange(L), refs, bs, blk)
        q8, mqb, dcap = E.preparar_q(qb, refs[0])
        idx = np.full((L, E.NIDX), -1, np.int32)
        idx[:, : indices.shape[-1]] = indices[b].cpu().numpy()
        bt = np.arange(npag, dtype=np.int32)[None]
        bits = E.sk44_emu(
            q8,
            mqb,
            dcap,
            pool,
            idx,
            np.zeros(L, np.int32),
            bt,
            np.array(refs, np.int32),
            bs,
            blk,
        )
        out[b] = torch.from_numpy(bits.view(np.float16).astype(np.float32))
    return out


def _atencion_sim(module, query, key, value, attention_mask, scaling=None, **kw):
    sim = module._simulador
    return sim.atencion(module, query, key, value, attention_mask, scaling, kw)


AttentionInterface.register(ATENCION, _atencion_sim)


def solapamiento(sim: torch.Tensor, ref: torch.Tensor, n: int) -> tuple[int, int]:
    """(keys de `ref` que tambien elige `sim`, keys validas de `ref`); [..., k], -1
    es sin key y las posiciones van de 0 a n-1."""

    def marcas(ix):
        m = torch.zeros(*ix.shape[:-1], n + 1, dtype=torch.bool, device=ix.device)
        return m.scatter_(-1, ix.long().clamp(-1, n - 1) % (n + 1), True)[..., :n]

    ms, mr = marcas(sim), marcas(ref)
    return int((ms & mr).sum()), int(mr.sum())


class LmHeadServido(torch.nn.Module):
    """El lm_head con el peso efectivo de `lm_head_servido` (fp32) y, con a8, la
    entrada por int8 por token; con `rot` (bloque, signos) la entrada se rota en fp32
    antes (el peso ya viene rotado). La salida en el dtype de la entrada."""

    def __init__(self, W: torch.Tensor, a8: bool, rot=None):
        super().__init__()
        self.register_buffer("W", W, persistent=False)
        self.a8, self.rot = a8, rot

    def forward(self, x):
        xf = x.float()
        if self.rot is not None:
            xf = cuant.rotar(xf, *self.rot)
        if self.a8:
            xf = cuant.q8(xf, 1, nucleo=True)
        return F.linear(xf, self.W).to(x.dtype)


class PleVariante(torch.nn.Module):
    """Ocupa el lugar de la busqueda de la tabla PLE (EmbeddingPerezosa): las filas
    en fp32 como estan en disco y despues `estudio_ple.variante_tabla`."""

    def __init__(self, base, variante: str, hess=None, original=None):
        super().__init__()
        self.tabla, self.dtype = base.tabla, base.dtype
        self.variante, self.hess, self.original = variante, hess, original
        self.sg = cuant.signos(base.tabla.dim)
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        idx = ids.cpu().numpy()
        x = torch.from_numpy(self.tabla.filas(idx))
        x = estudio_ple.variante_tabla(x, idx, self.variante, self.hess, self.sg,
                                       self.original)
        return x.to(ids.device, self.dtype)


class VolcadoIndexador:
    """--volcar-indexador DIR: por capa QSA, la salida del indexador de referencia
    (tokens elegidos [V, n, k], -1 = ninguno) de las filas ``desde``..n-1 pasada a
    marcas por grupo de 4 (``union_qsa.marcas_grupos``) y comprimida con
    ``np.packbits`` en el ultimo eje: ``DIR/sel_cCC.npy`` [V, n - desde, G/8] uint8 y
    ``DIR/sel.json`` {"G", "desde"}; lo lee ``union_qsa.py DIR`` tal cual."""

    def __init__(self, dir_, desde: int = 2051):
        self.dir, self.desde = pathlib.Path(dir_), desde
        self.capas: dict[int, list[np.ndarray]] = {}
        self.G: int | None = None

    def agregar(self, capa: int, sel: torch.Tensor, n: int) -> None:
        import union_qsa

        if n <= self.desde:
            return
        if sel.shape[-2] != n:
            raise ValueError(f"indexador: {tuple(sel.shape)} no es [..., {n}, k]")
        s = sel.detach().cpu().numpy().reshape(-1, n, sel.shape[-1])[:, self.desde:]
        m = union_qsa.marcas_grupos(s, n)
        if self.G not in (None, m.shape[-1]):
            raise ValueError(f"indexador: G {m.shape[-1]} y antes {self.G}")
        self.G = m.shape[-1]
        self.capas.setdefault(int(capa), []).append(np.packbits(m, axis=-1))

    def guardar(self) -> list[pathlib.Path]:
        if not self.capas:
            raise ValueError("--volcar-indexador: ninguna capa QSA paso por el gancho")
        self.dir.mkdir(parents=True, exist_ok=True)
        rutas = []
        for capa, partes in sorted(self.capas.items()):
            ruta = self.dir / f"sel_c{capa:02d}.npy"
            np.save(ruta, np.concatenate(partes))
            rutas.append(ruta)
        (self.dir / "sel.json").write_text(
            json.dumps({"G": self.G, "desde": self.desde}))
        return rutas


def informar_volcado(volcado: VolcadoIndexador, panel) -> None:
    rutas = volcado.guardar()
    formas = sorted({tuple(np.load(r, mmap_mode="r").shape) for r in rutas})
    texto = (f"volcado del indexador: {len(rutas)} capas QSA en {volcado.dir}, "
             f"formas {formas}, G {volcado.G}, desde la fila {volcado.desde}")
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(f"ok {texto}")


class Simulador(referencia.Observador):
    """Pone la receta en cada paso: pesos decuantizados, entradas rotadas e int8,
    KV int8 o sk44, y mide la atencion y el top-k del indexer contra float.

    `datos(capa)` da (tensores W4 de la capa, escalas de `Acumulador.escalas`); solo
    se llama si la receta lleva pesos W4 o escala estatica.
    """

    def __init__(self, receta: Receta, cfg, datos=None):
        self.r, self.cfg, self.datos = receta, cfg, datos
        self.plan = Plan(receta, cfg)
        self.paso, self.escalas, self.crudo = None, {}, False
        self.tabla: dict[str, dict] = {}
        self._cache = (None, None)
        self.hc_registro: dict[str, dict] = {}
        self._ruidos: dict | None = None
        self._correccion = None
        # --a8-servido: lineales de la capa cargada con peso fp32 y entrada sin
        # redondear, el dtype del modelo, los ganchos de salida y lo que se unifico.
        self.exactas: set[str] = set()
        self.dtype = None
        self._asas: list = []
        self.unificadas: dict[int, list] = {}
        # --volcar-indexador: las elecciones del indexador de referencia por capa QSA.
        self.volcado: VolcadoIndexador | None = None

    def _datos(self, i: int):
        if self._cache[0] != i:
            self._cache = (i, self.datos(i))
        return self._cache[1]

    def al_cargar(self, paso, modulo) -> None:
        self.paso, self.modulo = paso, modulo
        self._hc_lectura(paso, modulo)
        if paso.tipo != "capa":
            self._lm_head(modulo)
            return
        i = paso.capa
        self._ple(modulo)
        self._ple_proy(modulo)
        tipo = self.cfg.layer_types[i]
        fila = {"paso": paso.nombre, "capa": i, "pasada": paso.pasada, "tipo": tipo}
        self.tabla[paso.nombre] = fila
        tens = {}
        if self.r.calibra():
            tens, self.escalas = self._datos(i)
        en_bf16, en_int8 = self.r.mixta_en(i)
        w4 = [n for n in self.plan.cuantizadas(tipo) if n not in en_bf16 | en_int8]
        self.exactas = set()
        if self.r.a8_servido:
            nuevos, self.unificadas[i] = pesos_a8_servidos(tens, i, w4, self.r.tp)
            self.exactas = {
                n for n in w4 if (self.plan.entrada(i, n) or (0, None))[1] == "token"
            }
        else:
            nuevos = pesos_efectivos(tens, i, w4)
        for nombre in self.plan.cuantizadas(tipo):
            if nombre in en_int8:
                W, rot = _peso(modulo, nombre), self.plan.rotacion(nombre, i)
                if rot is not None:
                    W = cuant.rotar(W.float(), *rot).to(W.dtype)
                nuevos[nombre] = rtn_int8_grupo(W.data, self.r.int8_grupo)
        for nombre in LINEALES[tipo] + COMPARTIDO + EXPERTOS + ROUTER:
            rot = self.plan.rotacion(nombre, i)
            if nombre not in nuevos and rot is not None:
                nuevos[nombre] = cuant.rotar(_peso(modulo, nombre).float(), *rot)
        if self.r.hc == "int8":
            for nombre in HC:
                W, rot = _peso(modulo, nombre).float(), self.plan.rotacion(nombre, i)
                nuevos[nombre] = rtn_int8(W if rot is None else cuant.rotar(W, *rot))
        if tipo != "linear_attention":
            self._indexer(modulo, fila)
        for nombre, W in nuevos.items():
            p = _peso(modulo, nombre)
            if self.dtype is None:
                self.dtype = p.dtype
            exacta = nombre in self.exactas
            p.data = W.to(p.device, torch.float32 if exacta else p.dtype)
            if exacta and nombre not in EXPERTOS:
                sub = modulo.get_submodule(nombre)
                self._asas.append(sub.register_forward_hook(self._salida))
        if tipo != "linear_attention" and self.r.kv != "fp":
            att = modulo.self_attn
            att.config = copy.copy(att.config)
            att.config._attn_implementation = ATENCION
            att._simulador = self

    def _ple(self, modulo) -> None:
        """--ple: la busqueda de la tabla de n-gramas con esa variante."""
        ple = getattr(modulo, "ple", None)
        if ple is None or self.r.ple == "fp8":
            return
        emb = ple.ple_embedding
        hess = None
        if self.r.ple == "int8fh":
            hess = estudio_ple.hessianas_ple(ple.key_proj.weight.data.cpu(),
                                             ple.value_proj.weight.data.cpu(),
                                             emb.ngram_heads)
        if self.r.ple_codigos:
            estudio_ple.cargar_codigos(self.r.ple_codigos)
        original = None
        if self.r.ple_original:
            tabla, trozos = estudio_ple.tabla(self.r.ple_original)
            por_trozo = emb.ngram_embedding.tabla.mm[0][3][0]
            original = estudio_ple.Original(tabla, trozos[0] * por_trozo)
        emb.ngram_embedding = PleVariante(emb.ngram_embedding, self.r.ple, hess,
                                          original)
        self.ple_original = original
        self._asas.append(ple.register_forward_hook(self._ple_norma))

    def _ple_proy(self, modulo) -> None:
        """--ple-proy: key_proj y value_proj con el peso de ple_proy_int8_q4 (las dos
        juntas, como en la placa) y, en int8r, la entrada por int8 por token. La
        referencia ya escala las filas FP8 (g = 1 aca; servido, g va en s)."""
        ple = getattr(modulo, "ple", None)
        if ple is None or self.r.ple_proy == "bf16":
            return
        from vllm.idiotsavant import ple_proy_int8_q4 as pp

        d = pp.convertir(ple.key_proj.weight.data.cpu(),
                         ple.value_proj.weight.data.cpu())
        W = pp.peso_efectivo(d).to(ple.key_proj.weight.device)
        nk, K = ple.key_proj.weight.shape
        rot = (K, cuant.signos(K))
        a8 = self.r.ple_proy == "int8r"
        ple.key_proj = LmHeadServido(W[:nk], a8, rot)
        ple.value_proj = LmHeadServido(W[nk:], a8, rot)

    def _ple_norma(self, _m, args, y) -> None:
        """Cuanto suma la PLE al flujo: |salida| / |h| por token (h = la entrada de
        la capa, los 4 flujos), acumulado en `ple_norma` [suma, tokens]."""
        h = args[0].float().flatten(0, -2)
        r = y.float().flatten(0, -2).norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-30)
        acum = getattr(self, "ple_norma", [0.0, 0])
        self.ple_norma = [acum[0] + float(r.sum()), acum[1] + r.numel()]

    def _lm_head(self, modulo) -> None:
        """--lm-head: el GEMM final con el peso de `lm_head_servido` en fp32 y, en
        int4a8, la entrada por int8 por token (`per_token_quant_int8`); la salida en
        el dtype del modelo, como la del kernel."""
        cabeza = getattr(modulo, "lm_head", None)
        if cabeza is None or self.r.lm_head == "bf16":
            return
        # Un modulo aparte y no un `forward` de instancia: `soltar` (romper_ciclos)
        # saca los `forward` de instancia al terminar el paso final, y la KL contra
        # --ref vuelve a llamar al lm_head despues.
        if self.r.lm_head in CABEZA:
            modulo.lm_head = lm_head_cabeza(cabeza.weight, self.r.lm_head,
                                            self.r.lm_head_pesos, self.r.tp,
                                            getattr(self, "fuente_lm_head", None))
            return
        W = lm_head_servido(cabeza.weight.data, self.r.lm_head, self.r.tp)
        modulo.lm_head = LmHeadServido(W, self.r.lm_head == "int4a8")

    def _hc_lectura(self, paso, modulo) -> None:
        """Con --hc-lectura: cada GatedResidual del paso (attn y mlp de la capa, o el
        mezclador final) calcula con Lectura.cuenta de estudio_hc_int8.py."""
        if not self.r.hc_lectura:
            return
        import estudio_hc_int8

        n_capas = self.cfg.num_hidden_layers
        ini, fin = 0, n_capas
        if self.r.hc_lectura_capas:
            ini, fin = (int(v) for v in self.r.hc_lectura_capas.split(":"))
        if paso.tipo == "capa":
            if not ini <= paso.capa < fin:
                return
            nombres = ("attn_hyper_connection", "mlp_hyper_connection")
            pref = f"c{paso.capa:02d}"
        else:
            if fin < n_capas:
                return
            nombres = ("hyper_connection_mixer",)
            pref = "final"
        for n in nombres:
            hc = getattr(modulo, n)
            clave = pref if pref == "final" else f"{pref}_{n.split('_')[0]}"
            reg = self.hc_registro.setdefault(clave, {})
            ruido, semilla = 0.0, 0
            if self.r.hc_ruido:
                if self._ruidos is None:
                    self._ruidos = ruidos_hc(self.r.hc_ruido)
                ruido, semilla = ruido_de_lectura(self.r.hc_ruido, self._ruidos, clave)
            corr = None
            if self.r.hc_correccion:
                if self._correccion is None:
                    self._correccion = np.load(self.r.hc_correccion)
                if clave not in self._correccion.files:
                    raise KeyError(f"--hc-correccion: falta la lectura {clave}")
                corr = torch.from_numpy(self._correccion[clave])
            hc.forward = estudio_hc_int8.forward_variante(
                hc, self.r.hc_lectura, reg, ruido, semilla, corr
            )

    def _indexer(self, modulo, fila) -> None:
        ix = modulo.self_attn.indexer
        original = ix.index_qk_proj.weight.detach().clone()
        fila.update(sol_num=0, sol_den=0)

        def gancho(mod, args, kwargs, sal):
            if self.crudo:
                return
            self.crudo = True
            actual = mod.index_qk_proj.weight.data
            mod.index_qk_proj.weight.data = original
            try:
                ref = mod.forward(*args, **kwargs)
            finally:
                mod.index_qk_proj.weight.data = actual
                self.crudo = False
            n = kwargs["hidden_states"].shape[1]
            if self.volcado is not None:
                self.volcado.agregar(mod.layer_idx, ref, n)
            a, b = solapamiento(sal, ref, n)
            fila["sol_num"] += a
            fila["sol_den"] += b

        ix.register_forward_hook(gancho, with_kwargs=True)

    def transformar(self, capa: int, nombre: str, x: torch.Tensor):
        """La entrada que ve la lineal `nombre` de la capa con esta receta, o None."""
        if self.crudo:
            return None
        hacer = self.plan.entrada(capa, nombre)
        if hacer is None:
            return None
        rot, modo, fam, partes = hacer
        exacta = nombre in self.exactas
        # La entrada de una lineal exacta viene en fp32 si la escribio otra exacta
        # (gate_up -> down de los expertos): el kernel la deja en el dtype del modelo.
        y = x.to(self.dtype).float() if exacta else x.float()
        if rot is not None:
            y = cuant.rotar(y, *rot)
        if modo == "token":
            y = cuant.q8(y, partes, nucleo=True)
        elif modo == "estatica":
            amax, amax_rot = self.escalas[familia_hess(nombre)]
            y = cuant.q8_estatico(y, (amax if rot is None else amax_rot) / 127)
        return y if exacta else y.to(x.dtype)

    def _salida(self, _m, _args, y):
        return y.to(self.dtype)

    def entrada(self, paso, nombre, x, experto=None):
        if paso.tipo != "capa":
            return None
        return self.transformar(paso.capa, nombre, x)

    def fin_paso(self, paso) -> None:
        m, self.modulo = getattr(self, "modulo", None), None
        for a in self._asas:
            a.remove()
        self._asas = []
        soltar(m)

    def atencion(self, module, q, k, v, mascara, escala, kw):
        ref = atencion_float(q, k, v, mascara, escala)
        if self.r.kv == "sk44":
            out = atencion_sk44(q, k, v, kw["indices"]).to(ref.device)
        else:
            kd = kv_int8_rotada(k, self.r.kv_rot in ("k", "kv"))
            vd = kv_int8_rotada(v, self.r.kv_rot == "kv")
            out = atencion_float(q, kd, vd, mascara, escala, bf16=self.r.atencion_bf16)
        fila = self.tabla[self.paso.nombre]
        fila["att_num"] = fila.get("att_num", 0.0) + float((out - ref).square().sum())
        fila["att_den"] = fila.get("att_den", 0.0) + float(ref.square().sum())
        return out.to(q.dtype), None


class GuardarResiduo(referencia.Observador):
    """El residuo que deja cada capa en las primeras VENTANAS ventanas, una posicion
    de cada PASO entre las LARGO primeras (las de capas/base32): bits bf16 en
    DIR/cXXp0.npy [ventanas, posiciones, ancho]. Para comparar capa por capa dos
    corridas, o una corrida con la referencia fp32."""

    VENTANAS, LARGO, PASO = 4, 2048, 4

    def __init__(self, dir_):
        self.dir = pathlib.Path(dir_)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buf = None

    def salida(self, paso, s0, s1, y) -> None:
        if paso.tipo != "capa" or s0 >= self.VENTANAS:
            return
        if self.buf is None:
            n = self.LARGO // self.PASO
            self.buf = np.zeros((self.VENTANAS, n, y.shape[-1]), np.uint16)
        t = y[: self.VENTANAS - s0, : self.LARGO : self.PASO].to(torch.bfloat16)
        bits = t.view(torch.int16).cpu().numpy().view(np.uint16)
        self.buf[s0 : s0 + bits.shape[0]] = bits

    def fin_paso(self, paso) -> None:
        if paso.tipo == "capa" and self.buf is not None:
            np.save(self.dir / f"{paso.nombre}.npy", self.buf)
            referencia.soltar_paginas(self.dir / f"{paso.nombre}.npy")
            self.buf = None


def informar_hc(sim, receta, a, panel) -> None:
    """Fila por lectura de la HC que paso por --hc-lectura: llamadas, filas y error de
    la entrada contra fp32 sobre la misma h; TSV junto a --tabla (_hc.tsv)."""
    reg = sim.hc_registro
    filas = []
    for k in sorted(reg):
        d = reg[k]
        if not d.get("llamadas"):
            continue
        filas.append({
            "lectura": k, "variante": d["variante"], "llamadas": d["llamadas"],
            "filas": d["filas"], "err_entrada": math.sqrt(d["err2"] / d["ref2"]),
            "g_max": d.get("g_max", float("nan")),
            "ruido": d.get("ruido", 0.0),
            "err_con_ruido": math.sqrt(d.get("err2_total", d["err2"]) / d["ref2"]),
            # ||media del error por token|| / rms del error (ruido: ~1/sqrt(filas))
            "sesgo_media": float(d["suma_e"].norm()) / d["filas"]
            / math.sqrt(d["err2"] / d["filas"]) if d["err2"] else float("nan"),
        })
    if a.tabla:
        ruta = str(pathlib.Path(a.tabla).with_suffix("")) + "_hc.tsv"
        referencia.escribir_tsv(ruta, list(filas[0]) if filas else ["lectura"], filas)
    errs = np.array([f["err_entrada"] for f in filas]) if filas else np.zeros(1)
    llamadas = sum(f["llamadas"] for f in filas)
    texto = (f"HC --hc-lectura {receta.hc_lectura} "
             f"{receta.hc_lectura_capas or 'todas'}"
             f"{' ruido ' + receta.hc_ruido if receta.hc_ruido else ''}"
             f"{' corregida' if receta.hc_correccion else ''}: "
             f"{len(filas)} lecturas, "
             f"{llamadas} llamadas, entrada contra fp32 mediana "
             f"{np.median(errs):.2e} max {errs.max():.2e}")
    if getattr(a, "hc_sesgo_guardar", ""):
        medias = {k: (reg[k]["suma_e"] / reg[k]["filas"]).float().cpu().numpy()
                  for k in sorted(reg) if reg[k].get("llamadas")}
        np.savez(a.hc_sesgo_guardar, **medias)
        texto_s = (f"--hc-sesgo-guardar {a.hc_sesgo_guardar}: {len(medias)} lecturas, "
                   f"{filas[0]['filas'] if filas else 0} filas por lectura")
        print(texto_s, flush=True)
        if panel is not None:
            panel.anotar(f"ok {texto_s}")
    sm = np.array([f["sesgo_media"] for f in filas]) if filas else np.zeros(1)
    texto += f"; sesgo_media mediana {np.nanmedian(sm):.3f}"
    if receta.hc_ruido:
        con = np.array([f["err_con_ruido"] for f in filas if f["ruido"]])
        texto += (f"; con ruido en {con.size}: mediana {np.median(con):.2e} "
                  f"max {con.max():.2e}" if con.size else "; ruido en ninguna")
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(f"{'ok' if filas else 'MAL'} {texto}")


def informar_a8(sim, panel) -> str:
    """Con --a8-servido: los pares que la placa dejo sin unificar y el mayor cambio de
    una escala al unificar (el log de a8_q4.al_cargar al arrancar)."""
    sueltas, peor = [], 0.0
    for capa, placas in sorted(sim.unificadas.items()):
        for fila in placas:
            for par, (hecho, p) in _pares(fila):
                if hecho:
                    peor = max(peor, p)
                else:
                    sueltas.append(f"c{capa:02d} placa {fila['placa']} {par} ({p:.1e})")
    texto = (f"a8-servido: {len(sim.unificadas)} capas, cambio maximo al unificar "
             f"{peor:.2e}, sin unificar {len(sueltas)} {' '.join(sueltas)}")
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(f"{'ok' if sim.unificadas else 'MAL'} {texto}")
    return texto


def _pares(fila: dict):
    return [(k, v) for k, v in fila.items() if k != "placa"]


def romper_ciclos(modulo) -> None:
    """Saca el `forward` de instancia que `enganchar` le pone a los expertos
    (functools.partial(_expertos, sub, ...): el modulo se apunta a si mismo)."""
    for sub in modulo.modules():
        sub.__dict__.pop("forward", None)


def soltar(modulo) -> None:
    """Libera una capa ya usada: le saca el `forward` que le puso `enganchar` a los
    expertos (un functools.partial que apunta al mismo modulo: ciclo que solo el gc
    libera, y mientras tanto sus 1,6 GB de expertos siguen en la placa), corre el gc
    y le devuelve a la placa lo que quedo libre."""
    if modulo is not None:
        romper_ciclos(modulo)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peso(modulo, nombre: str) -> torch.nn.Parameter:
    if nombre in EXPERTOS:
        return getattr(modulo.mlp.experts, nombre.split(".")[-1])
    return modulo.get_submodule(nombre).weight


# --------------------------------------------------------------- error local


def _experto(mod, transformar, x, e):
    """Un experto sin el peso del router: down(act(gate) * up)."""
    t = transformar("mlp.experts.gate_up_proj", x)
    g, u = F.linear(x if t is None else t, mod.gate_up_proj[e]).chunk(2, dim=-1)
    medio = mod.act_fn(g) * u
    t = transformar("mlp.experts.down_proj", medio)
    return F.linear(medio if t is None else t, mod.down_proj[e])


class _Expertos(referencia.Observador):
    def __init__(self):
        self.x: dict[int, list] = {}

    def entrada(self, paso, nombre, x, experto=None):
        if experto is not None and nombre == "mlp.experts.gate_up_proj":
            self.x.setdefault(experto, []).append(x.detach())


@torch.no_grad()
def error_local(modelo, i: int, tens, escalas, receta: Receta, apartada) -> dict:
    """El error local de la capa i (y de cada experto) con la receta entera, sobre
    las ventanas apartadas: ||sim - ref|| / ||ref - x||, como el 27B.

    Los expertos se miden con las filas que les tocaron en la referencia, con y sin la
    receta, sin el peso del router: el error del experto no se mezcla con el ruteo.
    """
    x = apartada["x"].to(modelo.dev, modelo.dtype)
    ctx = modelo.contexto(apartada["ids"])
    paso = Paso(f"c{i:02d}p0", "capa", i, 0, ())
    ref, mira = modelo.capa(i), _Expertos()
    asas = referencia.enganchar(ref, paso, [mira])
    y = ref(x, **ctx)
    for a in asas:
        a.remove()
    sim_mod = modelo.capa(i)
    sim = Simulador(receta, modelo.cfg, lambda _i: (tens, escalas))
    sim.al_cargar(paso, sim_mod)
    referencia.enganchar(sim_mod, paso, [sim])
    o = sim_mod(x, **ctx)
    info = {"error_capa": float(cuant.error_local(o, y, x))}
    att = sim.tabla[paso.nombre]
    if att.get("att_den"):
        info["error_atencion"] = math.sqrt(att["att_num"] / att["att_den"])
    filas, ref_e, sim_e = [], [], []
    for e, xs in sorted(mira.x.items()):
        xe = torch.cat(xs)
        ref_e.append(_experto(ref.mlp.experts, lambda n, t: None, xe, e))
        sim_e.append(
            _experto(
                sim_mod.mlp.experts,
                lambda n, t: sim.transformar(i, n, t),
                xe,
                e,
            )
        )
        filas.append(torch.full((len(xe),), e, dtype=torch.long))
    if filas:
        por = cuant.error_por_experto(
            torch.cat(sim_e).float(),
            torch.cat(ref_e).float(),
            torch.cat(filas).to(x.device),
            modelo.cfg.num_experts,
        )
        info["error_expertos"] = [None if math.isnan(v) else v for v in por.tolist()]
    soltar(ref)
    soltar(sim_mod)
    return info


# -------------------------------------------------------------------- etapas


def preparar_pesos(
    modelo,
    base_calib,
    dir_pesos,
    receta: Receta,
    capas,
    lote=16,
    dev_hess="cpu",
    avisar=None,
):
    """GPTQ de cada capa ya calibrada; deja pesos_NN.safetensors e informe_NN.json.

    Las Hessianas se leen en `dev_hess` (CPU por defecto): las de los expertos son
    2 GiB por capa y solo el lote de `lote` expertos tiene que estar en la placa.
    `avisar` (un Panel) recibe una fila por capa con su error y el pico de la placa.

    Returns:
        datos(i) -> (tensores, escalas), para `Simulador`.
    """
    dir_pesos = pathlib.Path(dir_pesos)
    dir_pesos.mkdir(parents=True, exist_ok=True)
    plan = Plan(receta, modelo.cfg)
    for i in capas:
        ruta = dir_pesos / f"pesos_{i:02d}.safetensors"
        if ruta.exists():
            continue
        if not calibrada(base_calib, i):
            raise FileNotFoundError(f"la capa {i} no esta calibrada en {base_calib}")
        ruta_h = dir_capa(base_calib, i) / "hess.pt"
        ac = Acumulador.cargar(ruta_h, modelo.cfg, dev_hess)
        tens, info = cuantizar_capa(modelo.capa(i), i, ac, plan, modelo.dev, lote)
        info["escalas"] = ac.escalas()
        if ac.apartada is not None and ac.apartada["x"] is not None:
            info.update(
                error_local(modelo, i, tens, info["escalas"], receta, ac.apartada)
            )
        escribir_json(dir_pesos / f"informe_{i:02d}.json", info)
        cuant.guardar(tens or {"vacio": torch.zeros(1)}, str(ruta))
        print(
            f"pesos capa {i:02d}: error local {info.get('error_capa', math.nan):.4f}",
            flush=True,
        )
        del ac, tens
        soltar(None)
        if avisar is not None:
            e = info.get("error_capa", math.nan)
            ok = "ok" if 0 < e < 1 else "MAL"
            avisar.anotar(
                f"{ok} pesos capa {i:02d}: err local {e:.4f}, pico placa "
                f"{pico_placa():.2f} GiB"
            )

    def datos(i):
        ruta = dir_pesos / f"pesos_{i:02d}.safetensors"
        info = json.loads((dir_pesos / f"informe_{i:02d}.json").read_text())
        return cuant.cargar(str(ruta)), info["escalas"]

    return datos


def datos_de_checkpoint(dir_ck, receta: Receta, cfg):
    """datos(i) -> (tensores W4, escalas) de un checkpoint de cuantizar_q4.py.

    Corta si el checkpoint no lleva la rotacion de la receta: con otra R los pesos
    no se pueden usar con las entradas que rota el simulador.
    """
    dir_ck = pathlib.Path(dir_ck)
    config = json.loads((dir_ck / "config.json").read_text())
    tiene = config.get("residual_rotation") or {}
    quiere = bloque_rotacion(Plan(receta, cfg))
    # Un checkpoint sin rotar (D1, q4-w4) no trae el bloque: sus familias son {}.
    if (tiene.get("familias") or {}) != quiere["familias"]:
        raise SystemExit(
            f"{dir_ck}: su residual_rotation no es la de la receta (familias "
            f"{sorted(tiene.get('familias') or {})} contra {sorted(quiere['familias'])}"
            ", o bloques/signos distintos)"
        )
    informes = json.loads((dir_ck / "informe_q4.json").read_text())

    def datos(i):
        t = cuant.cargar(str(dir_ck / f"capa_{i:02d}.safetensors"))
        return t, informes[str(i)].get("escalas", {})

    return datos


_FAMILIA_TENSOR = (
    (re.compile(r"\.in_proj_[a-z]+\."), "in_proj_qkvz"),
    (re.compile(r"\.self_attn\.[qkv]_proj\."), "qkv_proj"),
    (re.compile(r"\.index_qk_proj\."), "indexer"),
    (re.compile(r"\.o_proj\."), "o_proj"),
    (re.compile(r"\.out_proj\."), "out_proj"),
    (re.compile(r"\.(experts\.\d+|shared_expert)\.(gate|up)_proj\."), "moe"),
    (re.compile(r"\.(experts\.\d+|shared_expert)\.down_proj\."), "down_proj"),
)


def familia_de_tensor(clave: str) -> str | None:
    """La familia de rotacion (ROTABLES) de un tensor W4 del checkpoint, o None."""
    for patron, fam in _FAMILIA_TENSOR:
        if patron.search(clave):
            return fam
    return None


def datos_mixtos(dir_sin, dir_rot, receta: Receta, cfg):
    """datos(i) del checkpoint sin rotar `dir_sin` con los tensores W4 de las familias
    que rota la receta tomados del rotado `dir_rot` (cada familia trae su R)."""
    def bloque(d):
        c = json.loads((pathlib.Path(d) / "config.json").read_text())
        return (c.get("residual_rotation") or {}).get("familias") or {}

    quiere = bloque_rotacion(Plan(receta, cfg))["familias"]
    if bloque(dir_sin):
        raise SystemExit(f"{dir_sin}: --pesos-de tiene que ser sin rotar")
    tiene = bloque(dir_rot)
    distintas = sorted(f for f in quiere if tiene.get(f) != quiere[f])
    if not quiere or distintas:
        raise SystemExit(f"{dir_rot}: la receta rota {sorted(quiere)}; con otra R o "
                         f"sin rotar en el checkpoint: {distintas}")

    def datos(i):
        nombre = f"capa_{i:02d}.safetensors"
        t = cuant.cargar(str(pathlib.Path(dir_sin) / nombre))
        if not receta.rota_capa(i):
            return t, {}
        tr = cuant.cargar(str(pathlib.Path(dir_rot) / nombre))
        for k, v in tr.items():
            if familia_de_tensor(k) in quiere:
                if k not in t or t[k].shape != v.shape:
                    raise SystemExit(f"{k}: no esta igual en {dir_sin}")
                t[k] = v
        return t, {}

    return datos


def signos_hex(sg: torch.Tensor) -> str:
    """Signos +-1 como bits (1 = +1), 8 por byte, el primero en el bit 0, en hex."""
    bits = (sg.cpu().numpy() > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="little").tobytes().hex()


def signos_de_hex(texto: str, n: int) -> torch.Tensor:
    """La inversa de `signos_hex`: int8 +-1 [n]."""
    b = np.frombuffer(bytes.fromhex(texto), np.uint8)
    bits = np.unpackbits(b, bitorder="little")[:n].astype(np.int8)
    return torch.from_numpy(bits * 2 - 1)


LINEALES_FAMILIA = {
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "indexer": ("index_qk_proj",),
    "moe": (
        "experts.gate_up_proj",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "gate (router, sin cuantizar)",
        "shared_expert_gate (sin cuantizar)",
    ),
    "o_proj": ("o_proj",),
    "out_proj": ("out_proj",),
    "down_proj": ("experts.down_proj", "shared_expert.down_proj"),
    "xn": ("input_mix_weight_down", "block_inject_weight"),
    "up": ("input_mix_weight_up",),
}


def bloque_rotacion(pl: Plan) -> dict:
    """El bloque `residual_rotation` del config: con el se reconstruye cada R.

    Convencion (`cuant.rotar`): x' = H(s * x) por bloques de `bloque` sobre la
    entrada, con H la Hadamard de Sylvester normalizada y s los signos (+-1) del
    ancho entero de la entrada; el peso guardado es W' = W diag(s) H por bloques, ya
    plegado al cuantizar. `signos` va en hex (`signos_hex`); sin signos, null.

    Las claves `had_entrada` y `bloque_down` del 27B NO se escriben: las leen
    `had_salidas.py` y `rot_down.py` (camino del 27B) y moe_q4.py le cede el paso a
    rot_down si aparece `bloque_down`. Este bloque lo leera el camino de Qwen4.
    """
    r = pl.r
    familias = {}

    def poner(fam, nombre, rot, por_placa):
        bloque, sg = rot
        familias[fam] = {
            "lineales": list(LINEALES_FAMILIA[nombre]),
            "ancho": int(len(sg)) if sg is not None else None,
            "bloque": int(bloque),
            "signos": None if sg is None else signos_hex(sg),
            "por_placa": por_placa,
        }

    for fam in ("in_proj_qkvz", "qkv_proj", "indexer", "moe", "o_proj", "out_proj"):
        rep = {"moe": "mlp.experts.gate_up_proj", "indexer": INDEXER}.get(fam)
        rep = rep or next(n for n, f in FAMILIAS.items() if f == fam)
        rot = pl.rotacion(rep)
        if rot is not None:
            placa = fam in ("o_proj", "out_proj") and r.rot_fila == "placa"
            poner(fam, fam, rot, placa)
    rot = pl.rotacion("mlp.experts.down_proj")
    if rot is not None:
        poner("down_proj", "down_proj", rot, False)
    for lado in ("attn", "mlp"):
        for parte, nombre in (
            ("xn", "input_mix_weight_down"),
            ("up", "input_mix_weight_up"),
        ):
            rot = pl.rotacion(f"{lado}_hyper_connection.{nombre}")
            if rot is not None:
                poner(f"{parte}_{lado}", parte, rot, False)
    return {
        "modo": "entrada_q4",
        "version": VERSION,
        "semilla": cuant.SEMILLA,
        "signos_de": "torch.Generator(cpu).manual_seed(semilla); "
        "randint(0, 2, (n,)) * 2 - 1 (cuant.signos); por placa, los del bloque "
        "repetidos",
        "tp": r.tp,
        "tp_nota": (
            "o_proj/out_proj por placa: el bloque es entrada/tp; sirve con TP <= tp "
            "(con menos placas se aplican los mismos bloques), no con mas"
        ),
        "a8": "dinamica por token, sin calibrar; lineales de fila con una escala por "
        "placa",
        "router": "fp16/bf16 con gate.R" if r.router_rot else "sin rotar",
        "hc": r.hc,
        "familias": familias,
    }


def rotacion_de_familia(f: dict):
    """(bloque, signos o None) de una familia de `bloque_rotacion`, para `cuant.rotar`:
    lo que necesita el servidor para reproducir R sin este codigo."""
    sg = None if f["signos"] is None else signos_de_hex(f["signos"], f["ancho"])
    return f["bloque"], sg


def aviso_tp(r: Receta, cfg) -> str:
    """Lo que la receta pide y el TP no deja hacer sin comunicacion, o "".

    El MoE del fork parte la intermedia de cada experto entre las placas
    (fused_moe/config.py:1350, intermediate_size // tp_size): con TP=2 cada placa ve
    256 de las 512 entradas de down_proj y una H de 512 cruza placas.
    """
    por_placa = cfg.moe_intermediate_size // r.tp
    b = min(r.bloque_down, cfg.moe_intermediate_size)
    if "down_proj" in r.rotar and r.tp > 1 and b > por_placa:
        return (
            f"down_proj: H{b} con TP={r.tp} cruza placas (cada una ve {por_placa}); "
            f"sirve con TP=1 o con --bloque-down {por_placa}"
        )
    return ""


def escribir_json(ruta, d) -> None:
    ruta = pathlib.Path(ruta)
    ruta.with_suffix(".tmp").write_text(json.dumps(d, indent=1))
    os.replace(ruta.with_suffix(".tmp"), ruta)


def simular(
    modelo, ids, pasos, extra, etiqueta, receta, trabajo, micro, datos, obs=(),
    volcado=None, **kw
):
    """La corrida simulada sobre `ids`; devuelve (Corrida terminada, Simulador).

    `volcado` (VolcadoIndexador) junta las elecciones del indexador de referencia;
    `kw` va a `referencia.Corrida` (por ejemplo, `conservar`)."""
    sim = Simulador(receta, modelo.cfg, datos)
    sim.volcado = volcado
    c = referencia.Corrida(
        modelo,
        ids,
        trabajo,
        pasos,
        [sim, *obs],
        micro,
        extra,
        etiqueta=f"sim:{huella(clave_receta(receta))}:{etiqueta}",
        **kw,
    ).correr()
    return c, sim


@torch.no_grad()
def variantes_lm_head(modelo, ids, pasos, extra, etiqueta, receta, dir_sim, variantes,
                      ref=None, k=20, trozo=512, conservar=(), avisar=None,
                      pesos_cabeza: str = "") -> dict:
    """Solo el final (mezclador de la HC + lm_head) desde el estado de la ultima capa
    que dejo en `dir_sim` la corrida de `receta`, con cada lm_head de `variantes`
    (LM_HEAD); las capas no se vuelven a correr y en `dir_sim` no se escribe nada.

    Returns: {variante: top_ids, top_lp, lp_real (como `Corrida.final`) y, con `ref`
    (el .npz de la referencia), kl [N, L-1] como `referencia.informar`}.
    """
    firma = f"sim:{huella(clave_receta(receta))}:{etiqueta}"

    def corrida(obs):
        return referencia.Corrida(modelo, ids, dir_sim, pasos, obs, 1, extra,
                                  conservar=conservar, etiqueta=firma)

    try:
        corrida([]).estado(pasos[-1].nombre)
    except FileNotFoundError as e:
        raise SystemExit(f"--lm-head-variantes: {e} (correr antes el brazo)") from e
    N, L = ids.shape
    real = torch.from_numpy(np.ascontiguousarray(ids, np.int64))
    fuente = None
    if any(v in CABEZA for v in variantes):
        import cabeza_q4

        fuente = cabeza_q4.huella(cabeza_q4.peso_fuente(modelo.dir))
    out = {}
    for v in variantes:
        sim = Simulador(dataclasses.replace(receta, lm_head=v,
                                            lm_head_pesos=pesos_cabeza), modelo.cfg)
        sim.fuente_lm_head = fuente
        c = corrida([sim])
        r = {"top_ids": np.zeros((N, L - 1, k), np.int32),
             "top_lp": np.zeros((N, L - 1, k), np.float16),
             "lp_real": np.zeros((N, L - 1), np.float32)}
        if ref is not None:
            r["kl"] = np.zeros((N, L - 1), np.float32)
        for s in range(N):
            for p0 in range(0, L - 1, trozo):
                p1 = min(L - 1, p0 + trozo)
                lp = c.logprobs(s, p0, p1)
                val, ix = lp.topk(k, -1)
                r["top_ids"][s, p0:p1] = ix.cpu().numpy()
                r["top_lp"][s, p0:p1] = val.half().cpu().numpy()
                g = lp.gather(-1, real[s, p0 + 1 : p1 + 1, None].to(lp.device))
                r["lp_real"][s, p0:p1] = g.squeeze(-1).cpu().numpy()
                if ref is not None:
                    r["kl"][s, p0:p1] = referencia.kl_topk(
                        ref["top_ids"][s, p0:p1], ref["top_lp"][s, p0:p1], lp
                    ).cpu().numpy()
                del lp
            if avisar is not None:
                avisar(v, s + 1, N)
        sim.fin_paso(c.paso_final)
        soltar(c._fin)
        c._fin = None
        gc.collect()
        out[v] = r
    return out


COLUMNAS = [
    "paso",
    "capa",
    "pasada",
    "tipo",
    "error_local",
    "error_atencion_local",
    "error_pesos_max",
    "error_salida_max",
    "expertos_mediana",
    "expertos_max",
    "expertos_sin_tokens",
    "error_atencion",
    "solapamiento_topk",
]


def tabla(sim: Simulador, dir_pesos=None, informes=None) -> list[dict]:
    """Una fila por paso de capa: lo medido al cuantizar y en la corrida.

    `informes`: {capa: informe} (el informe_q4.json de un checkpoint); si no, los
    informe_NN.json de `dir_pesos`.
    """
    filas = []
    for fila in sim.tabla.values():
        f = {k: fila[k] for k in ("paso", "capa", "pasada", "tipo")}
        if fila.get("att_den"):
            f["error_atencion"] = math.sqrt(fila["att_num"] / fila["att_den"])
        if fila.get("sol_den"):
            f["solapamiento_topk"] = fila["sol_num"] / fila["sol_den"]
        ruta = (
            dir_pesos and pathlib.Path(dir_pesos) / f"informe_{fila['capa']:02d}.json"
        )
        info = None
        if informes is not None:
            info = informes.get(str(fila["capa"]))
        elif ruta and ruta.exists():
            info = json.loads(ruta.read_text())
        if info is not None:
            f["error_local"] = info.get("error_capa", "")
            f["error_atencion_local"] = info.get("error_atencion", "")
            if info["error_pesos"]:
                f["error_pesos_max"] = max(info["error_pesos"].values())
                f["error_salida_max"] = max(info["error_salida"].values())
            por = [v for v in info.get("error_expertos", []) if v is not None]
            if por:
                f["expertos_mediana"] = float(np.median(por))
                f["expertos_max"] = max(por)
                f["expertos_sin_tokens"] = len(info["error_expertos"]) - len(por)
        filas.append(f)
    return filas


# ----------------------------------------------------------------------- CLI


def agregar_receta(ap) -> None:
    """Los interruptores de la receta (los comparte cuantizar_q4.py)."""
    ap.add_argument("--n0", type=float, default=None, help="encogimiento (barrer)")
    ap.add_argument("--pesos", default="w4", choices=["w4", "fp"])
    ap.add_argument("--sin-a8", action="store_true", help="activaciones sin int8")
    ap.add_argument(
        "--sin-rotar",
        nargs="*",
        default=[],
        choices=[*ROTABLES, "todas"],
        help="familias cuya entrada no se rota",
    )
    ap.add_argument("--hc", default="bf16", choices=["bf16", "int8", "w4a8"])
    ap.add_argument("--router", default="fp16", choices=["fp16", "int8"])
    ap.add_argument("--indexer", default="int8", choices=["fp16", "int8"])
    ap.add_argument("--core-fp16", action="store_true", help="nucleo sin int8")
    ap.add_argument("--nucleo", default="", help="INI:FIN si no hay adaptador")
    ap.add_argument("--escala-hc", default="token", choices=["token", "estatica"])
    ap.add_argument("--kv", default="int8", choices=["fp", "int8", "sk44"])
    ap.add_argument("--hess-pasadas", default="0", choices=["0", "todas"])
    ap.add_argument("--apartar", type=int, default=2, help="ventanas para error local")
    ap.add_argument("--lote-expertos", type=int, default=16)
    ap.add_argument("--rot-fila", default="placa", choices=["placa", "cabeza"])
    ap.add_argument("--tp", type=int, default=2, help="placas al servir")
    ap.add_argument("--bloque-down", type=int, default=BLOQUE_DOWN)
    ap.add_argument("--kv-rot", default="kv", choices=["no", "k", "kv"])
    ap.add_argument("--hc-rot", default="si", choices=["si", "no"])
    ap.add_argument("--router-rot", default="si", choices=["si", "no"])
    ap.add_argument(
        "--hc-lectura",
        default="",
        help="variante de estudio_hc_int8.py para las 81 lecturas de la HC "
        "(bf16, w8fh, w8a8h16, w8a8h, ...); vacio: la de transformers",
    )
    ap.add_argument("--hc-ruido", default="",
                    help="ruido fijo en la entrada de la HC, norma relativa por "
                         "token: CAPA:REL (HC de atencion de esa capa), todas:REL "
                         "(las 81 lecturas) o archivo:TSV (REL por lectura, "
                         "columna err_entrada o rel, p. ej. el _hc.tsv de otra "
                         "corrida)")
    ap.add_argument("--hc-correccion", default="",
                    help=".npz de --hc-sesgo-guardar: se resta de la entrada de "
                         "cada lectura")
    ap.add_argument("--hc-sesgo-guardar", default="",
                    help=".npz: la media por token del error de la entrada de cada "
                         "lectura (contra fp32), para --hc-correccion")
    ap.add_argument("--hc-lectura-capas", default="",
                    help="INI:FIN: --hc-lectura solo en esas capas (y el final)")
    ap.add_argument("--pesos-bf16", nargs="*", default=[], choices=list(MIXTA),
                    help="familias con el peso de la referencia en vez del W4")
    ap.add_argument("--pesos-int8", nargs="*", default=[], choices=list(MIXTA),
                    help="familias en int8 RTN (del peso de la referencia)")
    ap.add_argument("--int8-grupo", default="fila", choices=["fila", "128"])
    ap.add_argument("--pesos-capas", default="",
                    help="INI:FIN: --pesos-bf16/--pesos-int8 solo en esas capas")
    ap.add_argument("--rotar-capas", default="",
                    help="INI:FIN: la rotacion de la receta solo en esas capas (con "
                    "--pesos-rotados-de, los pesos rotados solo de esas capas)")
    ap.add_argument("--lm-head", default="bf16", choices=list(LM_HEAD),
                    help="int4a8 = como se sirve (PN139)")
    ap.add_argument("--lm-head-pesos", default="",
                    help="carpeta de cabeza_q4.py cuantizar (int8r, int8rg, int8g, "
                    "int4rg)")
    ap.add_argument("--ple-variante", default="fp8",
                    choices=list(estudio_ple.VARIANTES_PLE),
                    help="la tabla de n-gramas recuantizada desde el FP8")
    ap.add_argument("--ple-codigos", default="",
                    help="codebooks de estudio_ple.py (pq1, pq2)")
    ap.add_argument("--ple-original", default="",
                    help="checkpoint con la tabla original en disco "
                    "(bf16c15, int8c15o)")
    ap.add_argument("--ple-proy", default="bf16", choices=list(PLE_PROY),
                    help="key_proj y value_proj de la PLE: int8r = como las serviria "
                    "VLLM_Q4_PLE_PROY_INT8 (SK-42bf + SK-56)")
    ap.add_argument("--a8-servido", action="store_true",
                    help="escalas int16 de Marlin W4A8 por placa y cuenta exacta")
    ap.add_argument("--atencion-bf16", action="store_true",
                    help="atencion con KV int8 en bf16 (q, K, V y P)")


def nucleo_de(pasos) -> tuple[int, int] | None:
    """[ini, fin) de las capas que corren mas de una vez (el nucleo del loop)."""
    cuenta: dict[int, int] = {}
    for p in pasos:
        if p.tipo == "capa":
            cuenta[p.capa] = cuenta.get(p.capa, 0) + 1
    repetidas = [c for c, n in cuenta.items() if n > 1]
    return (min(repetidas), max(repetidas) + 1) if repetidas else None


def receta_de(a, pasos, **forzar) -> Receta:
    """La receta de la linea de comandos; `forzar` pisa campos (cuantizar_q4.py)."""
    nucleo = nucleo_de(pasos)
    if a.nucleo:
        ini, fin = (int(v) for v in a.nucleo.split(":"))
        nucleo = (ini, fin)
    sin = set(a.sin_rotar)
    rotar = () if "todas" in sin else tuple(f for f in ROTABLES if f not in sin)
    campos = dict(
        pesos=a.pesos,
        a8=not a.sin_a8,
        rotar=rotar,
        hc=a.hc,
        router=a.router,
        indexer=a.indexer,
        core_fp16=a.core_fp16,
        nucleo=nucleo,
        escala_hc=a.escala_hc,
        kv=a.kv,
        n0=a.n0,
        hess_pasadas=a.hess_pasadas,
        rot_fila=a.rot_fila,
        tp=a.tp,
        bloque_down=a.bloque_down,
        kv_rot=a.kv_rot,
        hc_rot=a.hc_rot == "si",
        router_rot=a.router_rot == "si",
        hc_lectura=getattr(a, "hc_lectura", ""),
        hc_lectura_capas=getattr(a, "hc_lectura_capas", ""),
        hc_ruido=getattr(a, "hc_ruido", ""),
        hc_correccion=getattr(a, "hc_correccion", ""),
        pesos_bf16=tuple(getattr(a, "pesos_bf16", ())),
        pesos_int8=tuple(getattr(a, "pesos_int8", ())),
        int8_grupo=getattr(a, "int8_grupo", "fila"),
        pesos_capas=getattr(a, "pesos_capas", ""),
        lm_head=getattr(a, "lm_head", "bf16"),
        lm_head_pesos=(getattr(a, "lm_head_pesos", "") or ""
                       if getattr(a, "lm_head", "bf16") in CABEZA else ""),
        rotar_capas=getattr(a, "rotar_capas", ""),
        ple=getattr(a, "ple_variante", "fp8"),
        ple_original=(getattr(a, "ple_original", "") or ""
                      if getattr(a, "ple_variante", "fp8") in estudio_ple.CON_ORIGINAL
                      else ""),
        ple_codigos=(getattr(a, "ple_codigos", "") or ""
                     if getattr(a, "ple_variante", "fp8") in estudio_ple.PQ else ""),
        ple_proy=getattr(a, "ple_proy", "bf16"),
        a8_servido=getattr(a, "a8_servido", False),
        atencion_bf16=getattr(a, "atencion_bf16", False),
    )
    campos.update(forzar)
    return Receta(**campos)


# ---------------------------------------------------------------------- panel

RAIZ = pathlib.Path(__file__).resolve().parents[4]
GIB = 1024**3
# Hessianas guardadas por capa del 35B (PRUEBAS_GPU, Disco: ~2,4 GB; C2: 96 GB).
HESS_GB_CAPA = 2.4


def fijar_placa(dispositivo: str) -> None:
    """Con "cuda:N", que N sea la placa actual (la que mide `pico_placa`)."""
    if str(dispositivo).startswith("cuda:"):
        torch.cuda.set_device(torch.device(dispositivo))


def revisar_codigo(panel, exigir: bool) -> dict:
    """Fila ``codigo`` de `llaves_q4.revisar_codigo` (ok limpio, AVISO con cambios
    sin commitear, MAL y corta con `exigir`). No cierra el panel: lo cierra main."""
    import llaves_q4

    c = llaves_q4.estado_codigo()
    if not c["sucio"]:
        texto = f"codigo       ok  commit {c['commit']} arbol limpio"
    else:
        cambios = c["cambios"]
        archivos = " ".join(cambios[:8]) + (" ..." if len(cambios) > 8 else "")
        marca = "MAL" if exigir else "AVISO"
        texto = (f"codigo       {marca} commit {c['commit']} con cambios sin "
                 f"commitear: {archivos}")
    if panel is not None:
        panel.anotar(texto)
    print(f"[codigo] {texto[13:]}", flush=True)
    if c["sucio"] and exigir:
        raise SystemExit(f"--exigir-limpio: {len(c['cambios'])} archivos con cambios "
                         "sin commitear en el fork")
    return c


def pico_placa() -> float:
    """GiB maximos asignados en la placa desde la ultima llamada (0 sin CUDA)."""
    if not torch.cuda.is_available():
        return 0.0
    pico = torch.cuda.max_memory_allocated() / GIB
    torch.cuda.reset_peak_memory_stats()
    return pico


class Avance(referencia.Observador):
    """Una fila del panel por paso: el pico de memoria de la placa en ese paso."""

    def __init__(self, panel, etapa: str, tope_gib: float = 23.0):
        self.panel, self.etapa, self.tope = panel, etapa, tope_gib
        self.pico = 0.0

    def fin_paso(self, paso) -> None:
        if self.panel is None:
            return
        p = pico_placa()
        self.pico = max(self.pico, p)
        ok = "ok" if p < self.tope else "MAL"
        self.panel.anotar(f"{ok} {self.etapa} {paso.nombre}: pico placa {p:.2f} GiB")


def _validar_entradas(a, receta, ids, n_capas, panel) -> None:
    """Corta antes de cargar nada si falta algo o no coincide (filas ok / MAL)."""
    malos = []

    def fila(ok: bool, texto: str) -> None:
        if panel is not None:
            panel.anotar(f"{'ok' if ok else 'MAL'} {texto}")
        if not ok:
            malos.append(texto)

    fila(ids.ndim == 2 and ids.shape[1] > 1, f"ventanas {ids.shape} de {a.ventanas}")
    if a.ref:
        top = np.load(a.ref, mmap_mode="r")["top_ids"]
        # Con --muestras N se usan las N primeras ventanas de --ref (informar las
        # toma por indice desde 0); el largo tiene que ser el mismo.
        fila(
            top.shape[0] >= ids.shape[0] and top.shape[1] == ids.shape[1] - 1
            and (top.shape[0] == ids.shape[0] or a.muestras == ids.shape[0]),
            f"--ref {top.shape[:2]} para {ids.shape[0]} x {ids.shape[1] - 1}",
        )
    if a.pesos_de:
        d = pathlib.Path(a.pesos_de)
        faltan = [f for f in ("config.json", "informe_q4.json") if not (d / f).exists()]
        fila(not faltan, f"--pesos-de {d}: faltan {faltan or 'ninguno'}")
    elif receta.calibra():
        fila(bool(a.calib) and os.path.exists(a.calib), f"--calib {a.calib!r}")
        libre = shutil.disk_usage(pathlib.Path(a.trabajo).resolve().anchor).free / 1e9
        pide = HESS_GB_CAPA * n_capas
        fila(libre > pide + 20, f"disco libre {libre:.0f} GB, Hessianas ~{pide:.0f}")
    if malos:
        raise SystemExit(f"entradas MAL: {malos}")


def main():
    # Con --fondo se relanza desprendido y con panel (COMO_PROBAR.md).
    if "--fondo" in sys.argv and "--panel" not in sys.argv:
        sys.argv.append("--panel")
    ap = loop.argumentos(__doc__.splitlines()[0])
    ap.add_argument("--calib", default="", help=".npy int [N, L] para las Hessianas")
    ap.add_argument("--calib-muestras", type=int, default=0)
    ap.add_argument("--ref", default="", help=".npz de referencia: KL(ref || sim)")
    ap.add_argument("--salida", default="", help=".npz con top-K y logprobs")
    ap.add_argument("--tabla", default="", help="TSV por paso")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--volcar-indexador", default="", metavar="DIR",
                    help="por capa QSA, las elecciones del indexador de referencia de "
                    "las filas 2051.. en marcas por grupo de 4 con np.packbits: "
                    "DIR/sel_cCC.npy y DIR/sel.json (lo lee union_qsa.py; con "
                    "--ple-variantes, solo el primer brazo). Apagado por defecto")
    ap.add_argument("--volcar-desde", type=int, default=2051,
                    help="primera fila del volcado del indexador")
    ap.add_argument("--guardar-residuo", default="",
                    help="DIR: residuo de cada capa (4 ventanas, 512 posiciones)")
    ap.add_argument("--pesos-de", default="", help="checkpoint de cuantizar_q4.py")
    ap.add_argument("--pesos-rotados-de", default="",
                    help="checkpoint rotado: las familias que rota la receta salen de "
                    "aca y el resto de --pesos-de (sin rotar)")
    ap.add_argument("--fondo", action="store_true", help="en segundo plano")
    ap.add_argument("--panel", action="store_true", help="filas en el registro")
    ap.add_argument("--exigir-limpio", action="store_true",
                    help="arbol del fork con cambios sin commitear: MAL y no corre")
    ap.add_argument("--lm-head-variantes", nargs="+", default=[],
                    choices=list(LM_HEAD),
                    help="sin correr las capas: el final de la corrida ya hecha de la "
                    "receta con cada lm_head; SALIDA+lm_V.npz por variante")
    ap.add_argument("--ple-variantes", nargs="+", default=[],
                    choices=[v for v in estudio_ple.VARIANTES_PLE if v != "fp8"],
                    help="el brazo de la receta otra vez con cada variante de la tabla "
                    "de n-gramas, una tras otra en este proceso; SALIDA+ple_V.npz por "
                    "variante y la carpeta de cada una se borra al terminarla")
    ap.add_argument("--ple-proy-variantes", nargs="+", default=[],
                    choices=[v for v in PLE_PROY if v != "bf16"],
                    help="como --ple-variantes, con cada variante de key_proj y "
                    "value_proj de la PLE; SALIDA+pleproy_V.npz por variante")
    agregar_receta(ap)
    a = ap.parse_args()
    nombre = pathlib.Path(a.tabla or a.trabajo).stem
    if a.lm_head_variantes and (a.ple_variantes or a.ple_proy_variantes):
        ap.error("--lm-head-variantes y --ple-variantes van por separado")
    if a.lm_head_variantes:
        nombre += "+lm"
    if a.ple_variantes or a.ple_proy_variantes:
        nombre += "+ple"
    registro = candado_gpu.datos() / "t" / "sim" / f"avance_{nombre}.log"
    if a.fondo:
        if a.dispositivo.startswith("cuda"):
            candado_gpu.antes_del_fondo()
        panel_q4.al_fondo(registro)
    panel = panel_q4.Panel(f"sim-{nombre}", registro) if a.panel else None
    try:
        _main(a, ap, panel)
    except BaseException as e:
        if panel is not None:
            panel.anotar(f"MAL {type(e).__name__}: {e}")
        raise
    finally:
        if panel is not None:
            panel.cerrar()


def _main(a, ap, panel) -> None:
    a.greedy = 0
    revisar_codigo(panel, a.exigir_limpio)
    if panel is not None:
        import llaves_q4

        llaves_q4.revisar_vllm(panel)
    if a.dispositivo.startswith("cuda"):
        nombre = f"simular_w4a8 {pathlib.Path(a.tabla or a.trabajo).stem}"
        if panel is not None:
            candado_gpu.tomar_en_panel(panel, nombre)
            candado_gpu.revisar_placas(panel)
        else:
            candado_gpu.tomar(nombre)
    fijar_placa(a.dispositivo)
    modelo = referencia.modelo_de(a)
    ids, resp = referencia.ventanas(a)
    pasos, extra, etiqueta = loop.preparar(a, modelo)
    try:
        receta = receta_de(a, pasos)
    except ValueError as e:
        ap.error(str(e))
    capas = sorted({p.capa for p in pasos if p.tipo == "capa"})
    _validar_entradas(a, receta, ids, len(capas), panel)
    trabajo = pathlib.Path(a.trabajo)
    datos, dir_pesos, informes = None, None, None
    pico_placa()
    if a.pesos_de and a.pesos_rotados_de:
        if receta.pesos != "w4":
            ap.error("--pesos-de es para --pesos w4")
        datos = datos_mixtos(a.pesos_de, a.pesos_rotados_de, receta, modelo.cfg)
        dir_pesos = pathlib.Path(a.pesos_de)
        informes = json.loads((dir_pesos / "informe_q4.json").read_text())
        if panel is not None:
            panel.anotar(f"ok pesos de {dir_pesos}; las familias que rota la receta, "
                         f"de {a.pesos_rotados_de} (con su misma R)")
    elif a.pesos_de:
        if receta.pesos != "w4":
            ap.error("--pesos-de es para --pesos w4")
        datos = datos_de_checkpoint(a.pesos_de, receta, modelo.cfg)
        dir_pesos = pathlib.Path(a.pesos_de)
        informes = json.loads((dir_pesos / "informe_q4.json").read_text())
        if panel is not None:
            panel.anotar(f"ok pesos de {dir_pesos}: rotacion igual a la receta")
    elif receta.calibra():
        if not a.calib:
            ap.error("--calib: la receta necesita Hessianas o escalas")
        calib = np.load(a.calib).astype(np.int64)
        if a.calib_muestras:
            calib = calib[: a.calib_muestras]
        if a.largo:
            calib = calib[:, -a.largo :]
        clave = {
            "etiqueta": etiqueta,
            "apartar": a.apartar,
            "calib": hashlib.sha256(calib.tobytes()).hexdigest(),
            **receta.clave_calib(),
        }
        base = trabajo / f"calib_{huella(clave)}"
        print(f"calibracion en {base}", flush=True)
        if panel is not None:
            panel.etapa("calibracion", 60 * 60)
        calibrar(
            modelo,
            calib,
            pasos,
            extra,
            etiqueta,
            base,
            receta,
            a.micro,
            a.apartar,
            obs=[Avance(panel, "calib")],
        )
        dir_pesos = (
            trabajo / f"pesos_{huella({'calib': clave, **receta.clave_pesos()})}"
        )
        print(f"pesos en {dir_pesos}", flush=True)
        if panel is not None:
            panel.etapa("pesos (GPTQ)", 60 * 60)
        datos = preparar_pesos(
            modelo, base, dir_pesos, receta, capas, a.lote_expertos, avisar=panel
        )
    clave_sim = {
        "receta": clave_receta(receta),
        "pesos": str(dir_pesos),
        "etiqueta": etiqueta,
        "version": VERSION,
    }
    dir_sim = trabajo / f"sim_{huella(clave_sim)}"
    print(f"simulacion en {dir_sim}", flush=True)
    if a.lm_head_variantes:
        return _variantes(a, ap, panel, modelo, ids, resp, pasos, extra, etiqueta,
                          receta, dir_sim)
    if a.ple_variantes or a.ple_proy_variantes:
        return _ple_variantes(a, ap, panel, modelo, ids, resp, pasos, extra, etiqueta,
                              receta, clave_sim, datos)
    if panel is not None:
        panel.etapa("simulacion", 60 * 60)
    avance = Avance(panel, "sim")
    obs = [avance]
    if a.guardar_residuo:
        obs.append(GuardarResiduo(a.guardar_residuo))
    volcado = (VolcadoIndexador(a.volcar_indexador, a.volcar_desde)
               if getattr(a, "volcar_indexador", "") else None)
    c, sim = simular(
        modelo, ids, pasos, extra, etiqueta, receta, dir_sim, a.micro, datos, obs,
        volcado=volcado
    )
    if volcado is not None:
        informar_volcado(volcado, panel)
    r = referencia.informar(c, a, resp)
    if receta.hc_lectura:
        informar_hc(sim, receta, a, panel)
    if receta.a8_servido:
        informar_a8(sim, panel)
    if receta.pesos_bf16 or receta.pesos_int8 or a.pesos_rotados_de:
        # Los errores del informe son los del checkpoint entero: con pesos mezclados
        # no son los de esta corrida y no se copian.
        dir_pesos, informes = None, None
    filas = tabla(sim, dir_pesos, informes)
    if a.tabla:
        referencia.escribir_tsv(a.tabla, COLUMNAS, filas)
    for f in filas:
        partes = [f"{f['paso']:7s}"]
        for k in ("error_local", "error_atencion", "solapamiento_topk"):
            if isinstance(f.get(k), float):
                partes.append(f"{k} {f[k]:.4f}")
        print("  ".join(partes))
    if panel is not None:
        _anotar_final(panel, filas, r, ids, avance, resp)


def _variantes(a, ap, panel, modelo, ids, resp, pasos, extra, etiqueta, receta,
               dir_sim) -> None:
    """--lm-head-variantes: el final de la corrida de la receta con cada lm_head.
    Filas: el lm_head de la receta recalculado contra el final.npz del brazo (top-1
    igual y la mayor diferencia de lp_real; en otra placa o en CPU no es bit a bit) y
    la KL de cada variante, todas y en la mascara de respuesta."""
    if not a.salida:
        ap.error("--lm-head-variantes necesita --salida (nombre de los .npz)")
    ref = dict(np.load(a.ref)) if a.ref else None
    if panel is not None:
        panel.etapa("lm_head", 60 * 60)

    def avisar(v, s, n):
        print(f"lm_head {v}: ventana {s}/{n}", flush=True)
        if panel is not None:
            panel.prueba = f"lm_head {v}: ventana {s}/{n}"
            panel.dibujar()

    r = variantes_lm_head(modelo, ids, pasos, extra, etiqueta, receta, dir_sim,
                          a.lm_head_variantes, ref, a.k, avisar=avisar,
                          pesos_cabeza=a.lm_head_pesos or "")
    m = None
    if resp is not None:
        m = referencia.mascara_respuesta(ids.shape[0], ids.shape[1], resp)
    salida = pathlib.Path(a.salida)
    for v, x in r.items():
        ruta = salida.with_name(f"{salida.stem}+lm_{v}.npz")
        np.savez(ruta, **x)
        texto = f"lm_head {v}: {ruta.name}"
        if "kl" in x:
            kl = float(x["kl"].mean())
            texto += f", KL(ref||sim) {kl:.5f} todas"
            if m is not None:
                texto += f", {float(x['kl'][m].mean()):.5f} respuesta"
            ok = "ok" if math.isfinite(kl) and kl > 0 else "MAL"
        else:
            ok = "ok"
        print(texto, flush=True)
        if panel is not None:
            panel.anotar(f"{ok} {texto}")
    previo = dir_sim / "final.npz"
    if receta.lm_head in r and previo.exists():
        ok, texto = mismo_final(np.load(previo), r[receta.lm_head])
        texto = (f"lm_head {receta.lm_head} recalculado contra el final.npz del "
                 f"brazo: {texto}")
        print(texto, flush=True)
        if panel is not None:
            panel.anotar(f"{'ok' if ok else 'MAL'} {texto}")
    texto = f"RAM del host: pico del proceso {pico_ram():.1f} GiB (ru_maxrss)"
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(f"ok {texto}")


def _ple_variantes(a, ap, panel, modelo, ids, resp, pasos, extra, etiqueta, receta,
                   clave_sim, datos) -> None:
    """--ple-variantes: el brazo entero con cada variante de la tabla de n-gramas (la
    PLE entra en la capa 1: las capas siguientes cambian). Cada una en su carpeta
    sim_<huella> (la receta lleva la variante), su .npz en SALIDA+ple_V.npz y la
    carpeta se borra al terminar (el estado final pesa ~1 GiB). Despues, igual, cada
    variante de --ple-proy-variantes (key_proj y value_proj) en SALIDA+pleproy_V.npz."""
    if not a.salida:
        ap.error("--ple-variantes necesita --salida (nombre de los .npz)")
    if receta.ple != "fp8":
        ap.error("--ple-variantes parte de la receta con --ple-variante fp8")
    if receta.ple_proy != "bf16":
        ap.error("--ple-proy-variantes parte de la receta con --ple-proy bf16")
    salida = pathlib.Path(a.salida)
    for v in getattr(a, "ple_proy_variantes", []):
        _ple_proy_variante(a, panel, modelo, ids, resp, pasos, extra, etiqueta,
                           dataclasses.replace(receta, ple_proy=v), clave_sim, datos,
                           salida)
    for v in a.ple_variantes:
        orig = getattr(a, "ple_original", "") or ""
        if v in estudio_ple.CON_ORIGINAL and not orig:
            ap.error(f"--ple-variantes {v} necesita --ple-original")
        cods = getattr(a, "ple_codigos", "") or ""
        if v in estudio_ple.PQ and not cods:
            ap.error(f"--ple-variantes {v} necesita --ple-codigos")
        rv = dataclasses.replace(
            receta, ple=v, ple_original=orig if v in estudio_ple.CON_ORIGINAL else "",
            ple_codigos=cods if v in estudio_ple.PQ else "")
        dir_v = pathlib.Path(a.trabajo) / (
            f"sim_{huella(clave_sim | {'receta': clave_receta(rv)})}")
        if panel is not None:
            panel.etapa(f"ple {v}", 60 * 60)
            panel.anotar(f"ok ple {v}: carpeta {dir_v.name}")
        # --volcar-indexador: solo en el primer brazo (el indexador de referencia es
        # el mismo en todos hasta la capa PLE; basta uno).
        volcado = (VolcadoIndexador(a.volcar_indexador, a.volcar_desde)
                   if getattr(a, "volcar_indexador", "") and v == a.ple_variantes[0]
                   else None)
        c, s = simular(modelo, ids, pasos, extra, etiqueta, rv, dir_v, a.micro, datos,
                       [Avance(panel, f"ple {v}")], volcado=volcado)
        if volcado is not None:
            informar_volcado(volcado, panel)
        suma, n = getattr(s, "ple_norma", [0.0, 0])
        o = getattr(s, "ple_original", None)
        if panel is not None and o is not None:
            panel.anotar(f"ok ple {v}: {o.leidas} busquedas de la ultima cabeza desde "
                         f"la original, {o.faltan} en FP8 (no estan en disco)")
        if panel is not None and n:
            panel.anotar(f"ok ple {v}: |salida de la PLE| / |h| media {suma / n:.4f} "
                         f"en {n} tokens")
        av = argparse.Namespace(**vars(a))
        av.salida = str(salida.with_name(f"{salida.stem}+ple_{v}.npz"))
        anotar = None
        if panel is not None:
            def anotar(texto, v=v):
                panel.anotar(texto[:4] + f"ple {v}: " + texto[4:])
        referencia.informar(c, av, resp, anotar)
        del c
        gc.collect()
        ocupa = sum(f.stat().st_size for f in dir_v.rglob("*") if f.is_file())
        shutil.rmtree(dir_v)
        texto = f"ple {v}: borrada {dir_v.name} ({ocupa / 2**30:.2f} GiB)"
        print(texto, flush=True)
        if panel is not None:
            panel.anotar(f"ok {texto}")
    texto = f"RAM del host: pico del proceso {pico_ram():.1f} GiB (ru_maxrss)"
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(f"ok {texto}")


def _ple_proy_variante(a, panel, modelo, ids, resp, pasos, extra, etiqueta, rv,
                       clave_sim, datos, salida) -> None:
    """Una variante de --ple-proy-variantes: el brazo entero en su carpeta, su .npz y
    la carpeta borrada (como cada una de --ple-variantes)."""
    v = f"proy {rv.ple_proy}"
    dir_v = pathlib.Path(a.trabajo) / (
        f"sim_{huella(clave_sim | {'receta': clave_receta(rv)})}")
    if panel is not None:
        panel.etapa(f"ple {v}", 60 * 60)
        panel.anotar(f"ok ple {v}: carpeta {dir_v.name}")
    c, _ = simular(modelo, ids, pasos, extra, etiqueta, rv, dir_v, a.micro, datos,
                   [Avance(panel, f"ple {v}")])
    av = argparse.Namespace(**vars(a))
    av.salida = str(salida.with_name(f"{salida.stem}+pleproy_{rv.ple_proy}.npz"))
    anotar = None
    if panel is not None:
        def anotar(texto):
            panel.anotar(texto[:4] + f"ple {v}: " + texto[4:])
    referencia.informar(c, av, resp, anotar)
    del c
    gc.collect()
    ocupa = sum(f.stat().st_size for f in dir_v.rglob("*") if f.is_file())
    shutil.rmtree(dir_v)
    texto = f"ple {v}: borrada {dir_v.name} ({ocupa / 2**30:.2f} GiB)"
    print(texto, flush=True)
    if panel is not None:
        panel.anotar(f"ok {texto}")


def pico_ram() -> float:
    """GiB maximos residentes de este proceso (ru_maxrss, en KiB en Linux)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def mismo_final(previo, nuevo, salto=0.25, raras=0.005) -> tuple[bool, str]:
    """El mismo final calculado en otra placa o en CPU: no es bit a bit (logits en
    bf16 con otro orden de suma), pero solo puede diferir por redondeo.

    Cada top-1 distinto tiene que caer en un empate exacto (top-1 = top-2 en alguno de
    los dos): con otra cuenta el top-1 cambia tambien donde hay brecha. lp_real a lo
    sumo `salto` (un paso de bf16 de un logit de 32 a 64) y mas de 0,01 en menos de
    `raras` de las posiciones."""
    L = nuevo["top_ids"].shape[1]
    pi, pl = previo["top_ids"][:, :L], previo["top_lp"][:, :L].astype(np.float32)
    ni, nl = nuevo["top_ids"], nuevo["top_lp"].astype(np.float32)
    dif = pi[..., 0] != ni[..., 0]
    empate = (pl[..., 0] == pl[..., 1]) | (nl[..., 0] == nl[..., 1])
    d = np.abs(previo["lp_real"][:, :L] - nuevo["lp_real"])
    fuera = int((dif & ~empate).sum())
    ok = fuera == 0 and d.max() <= salto and (d > 0.01).mean() < raras
    texto = (f"top-1 igual {1 - dif.mean():.5f} ({int(dif.sum())} distintos, "
             f"{fuera} fuera de un empate exacto), |dif lp_real| max {d.max():.4f}, "
             f"> 0,01 en {(d > 0.01).mean():.4%}")
    return bool(ok), texto

def _anotar_final(panel, filas, r, ids, avance, resp=None) -> None:
    """Las filas que dicen si la corrida midio lo pedido y lo que dio.

    Sin la palabra "error" en las filas ok: /testspane marca como falla la corrida
    cuya ultima fila coincide con /MAL|fallo|tope|Error|.../i (register.tsx:29).
    """
    n = len(filas)
    panel.anotar(f"{'ok' if n else 'MAL'} {n} pasos de capa simulados")
    for f in filas:
        e = f.get("error_local")
        if isinstance(e, float):
            ok = "ok" if 0 < e < 1 else "MAL"
            panel.anotar(f"{ok} {f['paso']} err local {e:.4f}")
        if isinstance(f.get("solapamiento_topk"), float):
            sol = f["solapamiento_topk"]
            panel.anotar(f"ok {f['paso']} solapamiento top-k {sol:.4f}")
    if "kl" in r:
        kl = float(r["kl"].mean())
        ok = "ok" if math.isfinite(kl) and kl > 0 else "MAL"
        panel.anotar(
            f"{ok} KL(ref||sim) {kl:.5f} sobre {ids.shape[0]} x {ids.shape[1] - 1} pos"
            " (todas las posiciones)"
        )
        if resp is not None:
            m = referencia.mascara_respuesta(ids.shape[0], ids.shape[1], resp)
            panel.anotar(f"ok KL(ref||sim) respuesta {float(r['kl'][m].mean()):.5f} "
                         f"sobre {int(m.sum())} pos (mascara de respuesta)")
    else:
        panel.anotar("ok sin --ref (no se pidio): no hay KL")
    panel.anotar(f"ok pico de la placa en la simulacion {avance.pico:.2f} GiB")


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
