"""Cresta de la entrada de cada subcapa de Qwen4 (puertas G0a y G0b) -> cresta.tsv.

Corre la referencia (con loop si se da --adaptador) y, por paso y por familia de
entrada (`referencia.FAMILIAS`), mira cada fila (token; en los expertos, token que le
toco al experto):

  cresta    max|x| / rms(x), p50 / p99 / max sobre las filas, sin rotar (cresta_*) y
            rotada (had_*) con `cuant.rotar`: signos y DESPUES Hadamard / raiz(n) por
            bloques, que es la cuenta del 27B y de los kernels.
  curtosis  mediana sobre las filas de E[(x - m)^4] / var^2 (3 en una normal).
  max_abs   maximo absoluto de la entrada.

La rotacion de cada familia (columnas bloque, signos y rotacion) es la de
`cuant.rotacion_de`: 2048 con `cuant.signos` en lo que lee la entrada de la subcapa
(in_proj_qkvz, qkv_proj, indexer, moe), por cabeza y sin signos en out_proj (128) y
o_proj (256), 512 sin signos en down_proj. Esas dicen `cuant`. Las que ningun kernel
rota (xn y up de la HC, ple, lm_head, residuo) dicen `supuesta`: se mide lo que daria
la rotacion de entrada (signos y Hadamard) sobre cada bloque, por si hiciera falta.

Mas dos familias para G0b: `residuo` (el estado de 4 streams que deja el paso) e
`intermedios` (el mayor |valor| a la salida de cualquier modulo del paso; `donde` dice
cual). Lo que un modulo calcula por dentro sin devolverlo no se ve.

    python3 tools/idiotsavant/qwen4_looped/medir_cresta.py --modelo /datos/q4-bf16 \
        --ple /datos/q4-fp8 --ventanas eval.npy --trabajo /datos/cresta \
        --salida cresta.tsv [--adaptador /datos/loop/mlx/default_t3]

G0a: cresta_p99 <= ~4 sin rotar, esa familia va sin rotacion. G0b: max_abs < ~3e4,
el modelo va en fp16.
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuant  # noqa: E402
import loop  # noqa: E402
import referencia  # noqa: E402

COLUMNAS = [
    "paso",
    "capa",
    "pasada",
    "tipo",
    "familia",
    "experto",
    "filas",
    "dim",
    "bloque",
    "signos",
    "rotacion",
    "cresta_p50",
    "cresta_p99",
    "cresta_max",
    "had_p50",
    "had_p99",
    "had_max",
    "curtosis",
    "curtosis_had",
    "max_abs",
    "donde",
]
# De cada familia se mide una sola lineal: las demas reciben el mismo tensor.
REPRESENTANTE = {
    "xn_attn": "attn_hyper_connection.input_mix_weight_down",
    "up_attn": "attn_hyper_connection.input_mix_weight_up",
    "in_proj_qkvz": "linear_attn.in_proj_qkv",
    "out_proj": "linear_attn.out_proj",
    "qkv_proj": "self_attn.q_proj",
    "indexer": "self_attn.indexer.index_qk_proj",
    "o_proj": "self_attn.o_proj",
    "xn_mlp": "mlp_hyper_connection.input_mix_weight_down",
    "up_mlp": "mlp_hyper_connection.input_mix_weight_up",
    "moe": "mlp.gate",
    "down_proj": "mlp.experts.down_proj",
    "down_proj_comp": "mlp.shared_expert.down_proj",
    "ple": "ple.key_proj",
    "xn_final": "hyper_connection_mixer.input_mix_weight_down",
    "up_final": "hyper_connection_mixer.input_mix_weight_up",
    "lm_head": "lm_head",
}


def rotar(x: torch.Tensor, bloque: int, sg: torch.Tensor | None = None):
    """`cuant.rotar` de cada bloque de [..., d]: signos (los mismos `bloque` en todos
    los bloques) y despues Hadamard."""
    return cuant.rotar(x.unflatten(-1, (-1, bloque)), bloque, sg).flatten(-2)


def cresta(x: torch.Tensor) -> torch.Tensor:
    """max|x| / rms(x) de cada fila de [..., d]. Una fila de ceros da nan."""
    return x.abs().amax(-1) / x.square().mean(-1).sqrt()


def curtosis(x: torch.Tensor) -> torch.Tensor:
    """E[(x - media)^4] / varianza^2 de cada fila de [..., d]."""
    c = x - x.mean(-1, keepdim=True)
    return c.pow(4).mean(-1) / c.square().mean(-1).square()


def rotaciones(cfg) -> dict[str, tuple]:
    """(bloque, signos o None, origen) de la rotacion con que se mide cada familia.

    `cuant`: lo que da `cuant.rotacion_de` para su lineal, tal cual. Sus bloques son
    los del 35B; con otro ancho oculto (las pruebas) va el que le toca en `cfg`.
    `supuesta`: cuant no la rota; signos y Hadamard sobre cada bloque de la entrada.
    """
    h = cfg.hidden_size
    propio = {
        "out_proj": cfg.linear_value_head_dim,
        "o_proj": cfg.head_dim,
        "down_proj": cfg.moe_intermediate_size,
        "down_proj_comp": cfg.shared_expert_intermediate_size,
    }
    supuesto = {
        **dict.fromkeys(("up_attn", "up_mlp", "up_final"), cfg.hc_lowrank),
        "ple": cfg.ple_embed_dim,
    }
    out = {"residuo": (h, cuant.signos(h), "supuesta")}
    for familia, nombre in REPRESENTANTE.items():
        de_cuant = cuant.rotacion_de(nombre)
        if de_cuant is None:
            bloque = supuesto.get(familia, h)
            out[familia] = (bloque, cuant.signos(bloque), "supuesta")
            continue
        bloque, sg = de_cuant
        if h != cuant.ANCHO:
            bloque = propio.get(familia, h)
            sg = None if sg is None else cuant.signos(bloque)
        out[familia] = (bloque, sg, "cuant")
    return out


class Acumulador:
    """Junta las filas de una familia en un paso y las resume."""

    def __init__(self, bloque: int, signos=None, origen: str = ""):
        self.bloque, self.signos, self.origen = bloque, signos, origen
        self.dim, self.max_abs = 0, 0.0
        self.partes: list[torch.Tensor] = []

    def agregar(self, x: torch.Tensor) -> None:
        x = x.detach().float().reshape(-1, x.shape[-1])
        if not len(x):
            return
        self.dim = x.shape[-1]
        self.max_abs = max(self.max_abs, float(x.abs().max()))
        nada = torch.full_like(x[:, 0], torch.nan)
        rota = self.bloque > 0 and not self.bloque & (self.bloque - 1)
        rota = rota and self.dim % self.bloque == 0
        xr = rotar(x, self.bloque, self.signos) if rota else None
        columnas = [
            cresta(x),
            cresta(xr) if rota else nada,
            curtosis(x),
            curtosis(xr) if rota else nada,
        ]
        self.partes.append(torch.stack(columnas, -1).cpu())

    def fila(self) -> dict:
        t = torch.cat(self.partes).double().numpy()

        def cuantil(col, q):
            v = t[:, col][np.isfinite(t[:, col])]
            return float(np.percentile(v, q)) if len(v) else math.nan

        return {
            "filas": len(t),
            "dim": self.dim,
            "bloque": self.bloque,
            "signos": int(self.signos is not None),
            "rotacion": self.origen,
            "cresta_p50": cuantil(0, 50),
            "cresta_p99": cuantil(0, 99),
            "cresta_max": cuantil(0, 100),
            "had_p50": cuantil(1, 50),
            "had_p99": cuantil(1, 99),
            "had_max": cuantil(1, 100),
            "curtosis": cuantil(2, 50),
            "curtosis_had": cuantil(3, 50),
            "max_abs": self.max_abs,
        }


def _tensores(x):
    if isinstance(x, torch.Tensor):
        if x.is_floating_point() and x.numel():
            yield x
    elif isinstance(x, (tuple, list)):
        for y in x:
            yield from _tensores(y)


class Cresta(referencia.Observador):
    """Observador que deja <trabajo>/cresta_<paso>.tsv al terminar cada paso."""

    def __init__(self, cfg, trabajo, por_experto: bool = True):
        self.rot, self.dir = rotaciones(cfg), str(trabajo)
        self.por_experto = por_experto
        self.ac: dict = {}
        self.pico, self.asas = (0.0, ""), []

    def ruta(self, paso) -> str:
        return os.path.join(self.dir, f"cresta_{paso.nombre}.tsv")

    def _de(self, familia: str, experto=None) -> Acumulador:
        clave = (familia, experto)
        if clave not in self.ac:
            self.ac[clave] = Acumulador(*self.rot[familia])
        return self.ac[clave]

    def al_cargar(self, paso, modulo) -> None:
        self.ac, self.pico = {}, (0.0, "")

        def mirar(nombre):
            def gancho(_m, _args, sal):
                for t in _tensores(sal):
                    m = float(t.detach().abs().max())
                    if m > self.pico[0]:
                        self.pico = (m, nombre or "salida")

            return gancho

        self.asas = [
            sub.register_forward_hook(mirar(nombre))
            for nombre, sub in modulo.named_modules()
        ]

    def entrada(self, paso, nombre, x, experto=None):
        familia = referencia.FAMILIAS.get(nombre)
        if familia is None or REPRESENTANTE[familia] != nombre:
            return
        self._de(familia).agregar(x)
        if experto is not None and self.por_experto:
            self._de(familia, experto).agregar(x)

    def salida(self, paso, s0, s1, y) -> None:
        self._de("residuo").agregar(y)

    def fin_paso(self, paso) -> None:
        for a in self.asas:
            a.remove()
        base = {
            "paso": paso.nombre,
            "capa": paso.capa,
            "pasada": paso.pasada,
            "tipo": paso.tipo,
        }
        filas = []
        orden = sorted(self.ac, key=lambda k: (k[0], -1 if k[1] is None else k[1]))
        for familia, experto in orden:
            fila = self.ac[familia, experto].fila()
            exp = "-" if experto is None else experto
            filas.append({**base, "familia": familia, "experto": exp, **fila})
        filas.append(
            {
                **base,
                "familia": "intermedios",
                "experto": "-",
                "max_abs": self.pico[0],
                "donde": self.pico[1],
            }
        )
        referencia.escribir_tsv(self.ruta(paso), COLUMNAS, filas)


def juntar(obs: Cresta, pasos) -> list[dict]:
    filas = []
    for paso in pasos:
        if not os.path.exists(obs.ruta(paso)):
            raise FileNotFoundError(
                f"{obs.ruta(paso)}: ese paso se corrio sin medir; usar otro --trabajo"
            )
        filas += referencia.leer_tsv(obs.ruta(paso))
    return filas


def resumen(filas: list[dict]) -> None:
    """Lo que deciden G0a y G0b: lo peor de cada familia sobre todos los pasos."""

    def peor(suyas, columna):
        v = [float(f[columna]) for f in suyas if f[columna] not in ("", "nan")]
        return max(v, default=math.nan)

    print(
        f"{'familia':15s} {'cresta_p99':>10s} {'had_p99':>8s} {'rotacion':>9s} "
        f"{'max_abs':>10s}  en"
    )
    for familia in sorted({f["familia"] for f in filas}):
        suyas = [f for f in filas if f["familia"] == familia and f["experto"] == "-"]
        tope = max(suyas, key=lambda f: float(f["max_abs"]))
        donde = f"{tope['paso']} {tope['donde']}".strip()
        print(
            f"{familia:15s} {peor(suyas, 'cresta_p99'):10.2f} "
            f"{peor(suyas, 'had_p99'):8.2f} {tope['rotacion']:>9s} "
            f"{float(tope['max_abs']):10.1f}  {donde}"
        )


def main():
    ap = loop.argumentos(__doc__.splitlines()[0])
    ap.add_argument("--salida", required=True, help="cresta.tsv")
    ap.add_argument(
        "--sin-expertos",
        action="store_true",
        help="down_proj solo agregado, sin una fila por experto",
    )
    a = ap.parse_args()
    modelo = referencia.Modelo(a.modelo, a.ple or None, a.dispositivo, a.dtype)
    ids, _ = referencia.ventanas(a)
    pasos, extra, etiqueta = loop.preparar(a, modelo)
    obs = Cresta(modelo.cfg, a.trabajo, not a.sin_expertos)
    c = referencia.Corrida(
        modelo,
        ids,
        a.trabajo,
        pasos,
        [obs],
        a.micro,
        extra,
        etiqueta=f"cresta:{int(a.sin_expertos)}:{etiqueta}",
    ).correr()
    c.final()
    filas = juntar(obs, [*pasos, c.paso_final])
    referencia.escribir_tsv(a.salida, COLUMNAS, filas)
    resumen(filas)
    print(f"{len(filas)} filas -> {a.salida}")


if __name__ == "__main__":
    main()
