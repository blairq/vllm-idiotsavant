"""Candidatos de tap del borrador (PLAN 5.1b): un taps_<i>.safetensors por ventana.

No se sabe que tensor de 2048 del target lee el borrador en cada capa de tap. Con la
referencia (y el loop si se da --adaptador: cada capa en su ULTIMA pasada) se guardan,
para la salida de cada capa de --capas (indice desde 0), todos los candidatos:

  media        promedio de los 4 streams del residuo que deja la capa
  stream0..3   cada stream
  entrada      lo que lee la subcapa siguiente (la lectura de la HC de atencion de la
               capa que sigue; despues de la ultima capa, el mezclador final)
  bloque       salida del bloque MoE de la capa, antes de inyectarse en el residuo
  mezclador    el mezclador final aplicado a ese residuo

Cada archivo trae `tokens` int64 [n], `siguiente` int64 [n] (argmax de la referencia
en cada posicion) y `tap.<candidato>` float16 [n, capas, 2048], con las capas en el
orden de --capas. Los lee evaluar_taps.py.

    python3 tools/idiotsavant/qwen4_looped/taps.py --modelo /datos/q4-bf16 \
        --ple /datos/q4-fp8 --ventanas calib.eval.npy --trabajo /datos/taps_t1 \
        --salida /datos/taps [--capas 19,23,27,31,35] [--adaptador ...]
"""

import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop  # noqa: E402
import referencia  # noqa: E402

CAPAS = (19, 23, 27, 31, 35)
CANDIDATOS = ("media", "stream0", "stream1", "stream2", "stream3", "entrada", "bloque")
CANDIDATOS += ("mezclador",)


class Taps(referencia.Observador):
    """Guarda `bloque` y `entrada` mientras pasa la corrida: [N, L, oculto] fp16 en
    <trabajo>/tap_<candidato>_<capa>.npy."""

    def __init__(self, cfg, trabajo, pasos, capas, forma):
        self.dir, self.forma = str(trabajo), (*forma, cfg.hidden_size)
        self.capas, self.n_capas = list(capas), cfg.num_hidden_layers
        if any(not 0 <= c < self.n_capas for c in self.capas):
            raise ValueError(f"capas {self.capas} fuera de 0..{self.n_capas - 1}")
        self.paso = {c: loop.ultima(pasos, c) for c in self.capas}
        # paso -> [(submodulo, candidato, capa de tap)]
        self.donde: dict[str, list] = {}
        for c in self.capas:
            self.donde.setdefault(self.paso[c].nombre, []).append(("mlp", "bloque", c))
            if c + 1 < self.n_capas:
                sigue = loop.ultima(pasos, c + 1).nombre
                self.donde.setdefault(sigue, []).append(
                    ("attn_hyper_connection", "entrada", c)
                )
        self.abiertos, self.asas, self.tramo = {}, [], (0, 0)

    def ruta(self, candidato: str, capa: int) -> str:
        return os.path.join(self.dir, f"tap_{candidato}_{capa:02d}.npy")

    def al_cargar(self, paso, modulo) -> None:
        for sub, candidato, capa in self.donde.get(paso.nombre, ()):
            tmp = self.ruta(candidato, capa) + ".tmp.npy"
            mm = np.lib.format.open_memmap(tmp, "w+", np.float16, self.forma)
            self.abiertos[candidato, capa] = (tmp, mm)

            def gancho(_m, _args, sal, mm=mm):
                y = sal[1][..., :64] if isinstance(sal, tuple) else sal
                mm[self.tramo[0] : self.tramo[1]] = a_fp16(y)

            self.asas.append(getattr(modulo, sub).register_forward_hook(gancho))

    def lote(self, paso, s0, s1) -> None:
        self.tramo = (s0, s1)

    def fin_paso(self, paso) -> None:
        for a in self.asas:
            a.remove()
        for (candidato, capa), (tmp, mm) in self.abiertos.items():
            mm.flush()
            del mm
            os.replace(tmp, self.ruta(candidato, capa))
        self.abiertos, self.asas = {}, []

    def leer(self, candidato: str, capa: int) -> np.ndarray:
        if not os.path.exists(self.ruta(candidato, capa)):
            raise FileNotFoundError(
                f"{self.ruta(candidato, capa)}: la corrida de {self.dir} no guardo "
                "ese tap; usar otro --trabajo"
            )
        return np.load(self.ruta(candidato, capa), mmap_mode="r")


def a_fp16(y: torch.Tensor) -> np.ndarray:
    """A float16, sin dejar pasar un desborde."""
    y = y.detach().float()
    if float(y.abs().max()) > float(np.finfo(np.float16).max):
        raise FloatingPointError(f"tap con |x| = {float(y.abs().max()):.4g}: no entra")
    return y.half().cpu().numpy()


@torch.no_grad()
def de_una_ventana(c: referencia.Corrida, obs: Taps, s: int) -> dict[str, np.ndarray]:
    """Los candidatos de la ventana s: {candidato: [L, capas, oculto] fp16}."""
    hc, mezclador = c.mod.cfg.hc_count, c.modulo_final().hyper_connection_mixer
    por_capa: dict[str, list] = {k: [] for k in CANDIDATOS}
    for capa in obs.capas:
        h = c.a_torch(c.estado(obs.paso[capa].nombre)[s])
        streams = h.float().unflatten(-1, (hc, -1))
        mezcla = a_fp16(mezclador(h))
        por_capa["media"].append(a_fp16(streams.mean(-2)))
        for i in range(hc):
            por_capa[f"stream{i}"].append(a_fp16(streams[:, i]))
        por_capa["mezclador"].append(mezcla)
        por_capa["bloque"].append(np.array(obs.leer("bloque", capa)[s]))
        ultima = capa + 1 == obs.n_capas
        por_capa["entrada"].append(
            mezcla if ultima else np.array(obs.leer("entrada", capa)[s])
        )
    return {k: np.stack(v, 1) for k, v in por_capa.items()}


def main():
    ap = loop.argumentos(__doc__.splitlines()[0])
    ap.add_argument("--salida", required=True, help="directorio de los taps_<i>")
    ap.add_argument(
        "--capas",
        default=",".join(map(str, CAPAS)),
        help="capas de tap, indice desde 0 (probar tambien las de indice +-1)",
    )
    a = ap.parse_args()
    capas = [int(x) for x in a.capas.split(",")]
    modelo = referencia.Modelo(a.modelo, a.ple or None, a.dispositivo, a.dtype)
    if modelo.cfg.hc_count != 4:
        raise SystemExit(f"hc_count = {modelo.cfg.hc_count}: los candidatos son de 4")
    ids, _ = referencia.ventanas(a)
    pasos, extra, etiqueta = loop.preparar(a, modelo)
    obs = Taps(modelo.cfg, a.trabajo, pasos, capas, ids.shape)
    c = referencia.Corrida(
        modelo,
        ids,
        a.trabajo,
        pasos,
        [obs],
        a.micro,
        extra,
        conservar=[p.nombre for p in obs.paso.values()],
        etiqueta=f"taps:{a.capas}:{etiqueta}",
    ).correr()
    siguiente = c.final()["siguiente"]
    os.makedirs(a.salida, exist_ok=True)
    meta = {"capas": a.capas, "corrida": etiqueta, "modelo": modelo.dir}
    for s in range(c.N):
        t = {
            f"tap.{k}": torch.from_numpy(v)
            for k, v in de_una_ventana(c, obs, s).items()
        }
        t["tokens"] = torch.from_numpy(c.ids[s])
        t["siguiente"] = torch.from_numpy(siguiente[s])
        ruta = os.path.join(a.salida, f"taps_{s}.safetensors")
        save_file(t, ruta + ".tmp", metadata=meta)
        os.replace(ruta + ".tmp", ruta)
    print(f"{c.N} ventanas, capas {capas}, {len(CANDIDATOS)} candidatos -> {a.salida}")


if __name__ == "__main__":
    main()
