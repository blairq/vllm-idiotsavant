"""Cresta de la entrada de cada subcapa de Qwen4 (puertas G0a y G0b) -> cresta.tsv.

Corre la referencia (con loop si se da --adaptador) y, por paso y por familia de
entrada (`referencia.FAMILIAS`), mira cada fila (token; en los expertos, token que le
toco al experto):

  cresta    max|x| / rms(x), p50 / p99 / max sobre las filas, sin rotar y despues de
            R^T x con la R de verificar_rotacion.py (Hadamard con signos, semilla
            20260924) por bloques: el ancho oculto en lo que lee el residuo, la cabeza
            en lo que entra a out_proj / o_proj y la intermedia (512) en down_proj.
  curtosis  mediana sobre las filas de E[(x - m)^4] / var^2 (3 en una normal).
  max_abs   maximo absoluto de la entrada.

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
import loop  # noqa: E402
import referencia  # noqa: E402

SEMILLA = 20260924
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


def fwht(x: torch.Tensor) -> torch.Tensor:
    """x H sobre la ultima dimension (potencia de 2), con H de Sylvester / sqrt(n)."""
    forma, n, h = x.shape, x.shape[-1], 1
    if n & (n - 1):
        raise ValueError(f"Hadamard de {n}: no es potencia de 2")
    while h < n:
        x = x.reshape(*forma[:-1], n // (2 * h), 2, h)
        x = torch.stack([x[..., 0, :] + x[..., 1, :], x[..., 0, :] - x[..., 1, :]], -2)
        h *= 2
    return x.reshape(forma) / math.sqrt(n)


def signos(n: int) -> torch.Tensor:
    """Los signos de la R de verificar_rotacion.py para un ancho n."""
    return torch.from_numpy(np.random.default_rng(SEMILLA).choice([-1.0, 1.0], n))


def rotar(x: torch.Tensor, bloque: int) -> torch.Tensor:
    """R^T x con R = Hadamard por bloques de `bloque` y signos, sobre [..., d]."""
    y = fwht(x.unflatten(-1, (-1, bloque))).flatten(-2)
    return y * signos(x.shape[-1]).to(y)


def cresta(x: torch.Tensor) -> torch.Tensor:
    """max|x| / rms(x) de cada fila de [..., d]. Una fila de ceros da nan."""
    return x.abs().amax(-1) / x.square().mean(-1).sqrt()


def curtosis(x: torch.Tensor) -> torch.Tensor:
    """E[(x - media)^4] / varianza^2 de cada fila de [..., d]."""
    c = x - x.mean(-1, keepdim=True)
    return c.pow(4).mean(-1) / c.square().mean(-1).square()


def bloques(cfg) -> dict[str, int]:
    """Bloque de la rotacion de entrada de cada familia."""
    h, bajo = cfg.hidden_size, cfg.hc_lowrank
    return {
        **dict.fromkeys(("xn_attn", "xn_mlp", "xn_final", "residuo"), h),
        **dict.fromkeys(("up_attn", "up_mlp", "up_final"), bajo),
        **dict.fromkeys(("in_proj_qkvz", "qkv_proj", "indexer", "moe", "lm_head"), h),
        "out_proj": cfg.linear_value_head_dim,
        "o_proj": cfg.head_dim,
        "down_proj": cfg.moe_intermediate_size,
        "down_proj_comp": cfg.shared_expert_intermediate_size,
        "ple": cfg.ple_embed_dim,
    }


class Acumulador:
    """Junta las filas de una familia en un paso y las resume."""

    def __init__(self, bloque: int):
        self.bloque, self.dim, self.max_abs = bloque, 0, 0.0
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
        xr = rotar(x, self.bloque) if rota else None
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
        self.bloques, self.dir, self.por_experto = (
            bloques(cfg),
            str(trabajo),
            por_experto,
        )
        self.ac: dict = {}
        self.pico, self.asas = (0.0, ""), []

    def ruta(self, paso) -> str:
        return os.path.join(self.dir, f"cresta_{paso.nombre}.tsv")

    def _de(self, familia: str, experto=None) -> Acumulador:
        clave = (familia, experto)
        if clave not in self.ac:
            self.ac[clave] = Acumulador(self.bloques.get(familia, 0))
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
        self.ac, self.asas = {}, []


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

    print(f"{'familia':15s} {'cresta_p99':>10s} {'had_p99':>8s} {'max_abs':>10s}  en")
    for familia in sorted({f["familia"] for f in filas}):
        suyas = [f for f in filas if f["familia"] == familia and f["experto"] == "-"]
        tope = max(suyas, key=lambda f: float(f["max_abs"]))
        donde = f"{tope['paso']} {tope['donde']}".strip()
        print(
            f"{familia:15s} {peor(suyas, 'cresta_p99'):10.2f} "
            f"{peor(suyas, 'had_p99'):8.2f} {float(tope['max_abs']):10.1f}  {donde}"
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
