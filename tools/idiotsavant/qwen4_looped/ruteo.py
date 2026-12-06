"""Conteo de ruteo del MoE de Qwen4 (PLAN 0.5) -> dos TSV.

Corre la referencia (con loop si se da --adaptador) y anota los expertos que elige el
router de cada capa:

  <salida>            expertos DISTINTOS entre R posiciones consecutivas de una misma
                      ventana, R en 1, 2, 4, 8, 9: media, p50, p99 y maximo sobre todas
                      las ventanas deslizantes. Es el D de ANALISIS 12.7: lo que cuesta
                      verificar un bloque o un arbol de borradores.
  <salida>_expertos   tokens que le tocan a cada experto en cada capa (dimensiona el
                      encogimiento de las Hessianas).

    python3 tools/idiotsavant/qwen4_looped/ruteo.py --modelo /datos/q4-bf16 \
        --ple /datos/q4-fp8 --ventanas calib.npy --trabajo /datos/ruteo \
        --salida ruteo.tsv [--adaptador /datos/loop/mlx/default_t3]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop  # noqa: E402
import referencia  # noqa: E402

FILAS = (1, 2, 4, 8, 9)
COL_DISTINTOS = [
    "paso",
    "capa",
    "pasada",
    "R",
    "ventanas",
    "media",
    "p50",
    "p99",
    "max",
]
COL_EXPERTOS = ["paso", "capa", "pasada", "experto", "tokens"]


def tokens_por_experto(indices: np.ndarray, n_expertos: int) -> np.ndarray:
    """Cuantas veces sale cada experto en `indices` (cualquier forma): [n_expertos]."""
    return np.bincount(np.asarray(indices).reshape(-1), minlength=n_expertos)


def distintos(indices: np.ndarray, r: int, n_expertos: int) -> np.ndarray:
    """Expertos distintos en cada tramo de r posiciones consecutivas.

    indices [L, k] (los k expertos de cada posicion) -> [L - r + 1] (vacio si L < r).
    """
    indices = np.asarray(indices)
    largo = len(indices)
    if largo < r:
        return np.zeros(0, np.int64)
    usa = np.zeros((largo + 1, n_expertos), np.int32)
    np.put_along_axis(usa[1:], indices.astype(np.int64), 1, axis=1)
    np.cumsum(usa, axis=0, out=usa)
    return ((usa[r:] - usa[:-r]) > 0).sum(1)


def resumir(indices: np.ndarray, n_expertos: int, filas=FILAS) -> list[dict]:
    """Una fila por R con la estadistica sobre todas las ventanas de [N, L, k]."""
    out = []
    for r in filas:
        d = np.concatenate([distintos(x, r, n_expertos) for x in indices])
        if not len(d):
            continue
        out.append(
            {
                "R": r,
                "ventanas": len(d),
                "media": float(d.mean()),
                "p50": float(np.percentile(d, 50)),
                "p99": float(np.percentile(d, 99)),
                "max": int(d.max()),
            }
        )
    return out


class Ruteo(referencia.Observador):
    """Observador que deja <trabajo>/ruteo_<paso>.npz al terminar cada capa."""

    def __init__(self, cfg, trabajo):
        self.n, self.dir, self.partes = cfg.num_experts, str(trabajo), []
        self.tramo = (0, 0)

    def ruta(self, paso) -> str:
        return os.path.join(self.dir, f"ruteo_{paso.nombre}.npz")

    def al_cargar(self, paso, modulo) -> None:
        self.partes = []

    def lote(self, paso, s0, s1) -> None:
        self.tramo = (s0, s1)

    def ruteo(self, paso, indices, pesos) -> None:
        s0, s1 = self.tramo
        self.partes.append(
            indices.reshape(s1 - s0, -1, indices.shape[-1]).cpu().numpy()
        )

    def fin_paso(self, paso) -> None:
        if not self.partes:
            return
        indices = np.concatenate(self.partes).astype(np.int16)
        tmp = self.ruta(paso) + ".tmp.npz"
        np.savez(tmp, indices=indices)
        os.replace(tmp, self.ruta(paso))
        self.partes = []

    def indices(self, paso) -> np.ndarray:
        """Expertos elegidos en un paso ya corrido: [N, L, top_k]."""
        if not os.path.exists(self.ruta(paso)):
            raise FileNotFoundError(
                f"{self.ruta(paso)}: ese paso se corrio sin anotar; usar otro --trabajo"
            )
        return np.load(self.ruta(paso))["indices"]


def tablas(obs: Ruteo, pasos) -> tuple[list[dict], list[dict]]:
    dist, expertos = [], []
    for paso in pasos:
        if paso.tipo != "capa":
            continue
        base = {"paso": paso.nombre, "capa": paso.capa, "pasada": paso.pasada}
        indices = obs.indices(paso)
        dist += [{**base, **fila} for fila in resumir(indices, obs.n)]
        cuenta = tokens_por_experto(indices, obs.n)
        expertos += [
            {**base, "experto": e, "tokens": int(c)} for e, c in enumerate(cuenta)
        ]
    return dist, expertos


def main():
    ap = loop.argumentos(__doc__.splitlines()[0])
    ap.add_argument("--salida", required=True, help="ruteo.tsv")
    a = ap.parse_args()
    modelo = referencia.Modelo(a.modelo, a.ple or None, a.dispositivo, a.dtype)
    ids, _ = referencia.ventanas(a)
    pasos, extra, etiqueta = loop.preparar(a, modelo)
    obs = Ruteo(modelo.cfg, a.trabajo)
    referencia.Corrida(
        modelo,
        ids,
        a.trabajo,
        pasos,
        [obs],
        a.micro,
        extra,
        etiqueta=f"ruteo:{etiqueta}",
    ).correr()
    dist, expertos = tablas(obs, pasos)
    base, ext = os.path.splitext(a.salida)
    referencia.escribir_tsv(a.salida, COL_DISTINTOS, dist)
    referencia.escribir_tsv(f"{base}_expertos{ext}", COL_EXPERTOS, expertos)
    k = modelo.cfg.num_experts_per_tok
    print(f"expertos distintos por capa (top-{k} de {obs.n}), lo peor de las capas:")
    for r in FILAS:
        suyas = [f for f in dist if f["R"] == r]
        if suyas:
            media = max(f["media"] for f in suyas)
            p99 = max(f["p99"] for f in suyas)
            print(
                f"  R={r}: media {media:.1f}  p99 {p99:.0f}  (tope {min(obs.n, r * k)})"
            )
    print(f"-> {a.salida}, {base}_expertos{ext}")


if __name__ == "__main__":
    main()
