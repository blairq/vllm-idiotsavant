"""Loop de sliderforthewin/Looped-Qwen4-35B-A3B sobre la referencia capa por capa.

Preludio (capas 0..11) una vez, nucleo (12..27) T veces, coda (28..39) una vez. Cada
pasada extra arranca en la entrada del workspace, que mezcla el ancla (salida del
preludio) con la salida del nucleo de la pasada anterior, y vuelve a leer esa salida
con un mezclador ANTES de las capas 15, 19, 23 y 27. Cada pasada recorre la secuencia
entera con su propio estado (GDN, conv, KV). Las cuentas estan escritas desde la
formula (ver `Entrada` y `Mezclador`), en fp32 sobre el residuo de 4 streams sin rotar.

Lee el sidecar mlx/default_tT/loop_adapter_mlx.safetensors (+ .json) del repo. Trae las
compuertas de cada pasada ya plegadas para ESE T: T=2 y T=3 son archivos distintos y
--pasadas solo puede confirmar el del sidecar (o valer 1: sin adaptador, que es la
corrida de referencia.py). Las LoRA del checkpoint publicado tienen B = 0 y el sidecar
no las trae; un sidecar con otras claves, con LoopCD (omega != 0) o sin
delta_rms_match se rechaza. Los pesos de las normas del sidecar vienen centrados en
cero y se usan como 1 + w (ver `Adaptador._escala`).

    python3 tools/idiotsavant/qwen4_looped/loop.py --modelo /datos/q4-bf16 \
        --ple /datos/q4-fp8 --adaptador /datos/loop/mlx/default_t3 \
        --ventanas eval.npy --trabajo /datos/loop_t3 --salida t3.npz --ref ref.npz
"""

import json
import os
import pathlib
import sys

import torch
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import referencia  # noqa: E402
from referencia import Paso  # noqa: E402

FORMATO = "mlx_serve_looped_qwen4_exp_v1"
ARCHIVO = "loop_adapter_mlx.safetensors"
EPS = 1e-6
# Lo unico que esta referencia calcula; cualquier otro valor en el .json se rechaza.
_FIJO = {
    "mixer_source": "core_exit",
    "s_hat_mode": "rms_match",
    "delta_rms_match": True,
    "sushi_compat": False,
    "loop_cd_omega": 0.0,
    "coda_lora_layers": 0,
    "has_dflash_bridges": False,
}


def rms(x: torch.Tensor) -> torch.Tensor:
    """RMS por (token, stream) de x [..., hc, d]: sqrt(media(x^2) + eps)."""
    return (x.square().mean(-1, keepdim=True) + EPS).sqrt()


class _Fp32(nn.Module):
    def __init__(self, hc: int, **tensores):
        super().__init__()
        self.hc = hc
        for nombre, t in tensores.items():
            self.register_buffer(nombre, t.float())

    def _streams(self, x: torch.Tensor) -> torch.Tensor:
        return x.float().unflatten(-1, (self.hc, -1))


class Entrada(_Fp32):
    """Entrada del workspace de una pasada extra.

        ns = s / rms(s) * w_s          na = a / rms(a) * w_a
        delta = [ns, na] A B, llevado al rms de a en cada stream
        salida = a + gs (ns rms(a) - a) + gm delta

    a es el ancla (salida del preludio) y s la salida del nucleo de la pasada anterior,
    los dos [..., hc * d]. w_s, w_a, gs y gm son [hc, d]; A [2 hc d, r] y B [r, hc d].
    """

    def __init__(self, hc, a_t, b_t, w_s, w_a, gs, gm):
        super().__init__(hc, a_t=a_t, b_t=b_t, w_s=w_s, w_a=w_a, gs=gs, gm=gm)

    def forward(self, ancla: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        a, s = self._streams(ancla), self._streams(s_prev)
        ra = rms(a)
        ns, na = s / rms(s) * self.w_s, a / ra * self.w_a
        junto = torch.cat([ns.flatten(-2), na.flatten(-2)], -1)
        delta = self._streams(junto @ self.a_t @ self.b_t)
        delta = delta * (ra / rms(delta))
        y = a + self.gs * (ns * ra - a) + self.gm * delta
        return y.flatten(-2).to(ancla.dtype)


class Mezclador(_Fp32):
    """Mezclador entre pasadas, antes de una capa del nucleo.

        u = m / rms(m) * w
        delta = u A B, llevado al rms de x en cada stream
        salida = kappa x + gamma delta

    x es el residuo que iba a entrar a la capa y m la salida del nucleo de la pasada
    anterior. w, kappa y gamma son [hc, d]; A [hc d, r] y B [r, hc d].
    """

    def __init__(self, hc, a_t, b_t, w, kappa, gamma):
        super().__init__(hc, a_t=a_t, b_t=b_t, w=w, kappa=kappa, gamma=gamma)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        xs, m = self._streams(x), self._streams(m_prev)
        u = m / rms(m) * self.w
        delta = self._streams(u.flatten(-2) @ self.a_t @ self.b_t)
        delta = delta * (rms(xs) / rms(delta))
        y = self.kappa * xs + self.gamma * delta
        return y.flatten(-2).to(x.dtype)


def plan(n_capas: int, T: int, ini: int, fin: int, capas_mezclador=()) -> list[Paso]:
    """Los pasos de una corrida con T pasadas del nucleo [ini, fin).

    Estados: c<capa>p<pasada> la salida de una capa, e<pasada> la de la entrada del
    workspace, m<capa>p<pasada> la del mezclador que va antes de esa capa. La coda
    lleva la ultima pasada. Con T = 1 es `referencia.plan_base`.
    """
    if not (0 <= ini < fin <= n_capas) or T < 1:
        raise ValueError(f"nucleo [{ini}, {fin}) con T={T} en {n_capas} capas")
    if any(not ini <= c < fin for c in capas_mezclador):
        raise ValueError(f"mezcladores {list(capas_mezclador)} fuera del nucleo")
    pasos, antes = [], "emb"

    def agregar(nombre, tipo, capa, pasada, lee):
        nonlocal antes
        pasos.append(Paso(nombre, tipo, capa, pasada, lee))
        antes = nombre

    for i in range(ini):
        agregar(f"c{i:02d}p0", "capa", i, 0, (antes,))
    ancla = previo = antes
    for p in range(T):
        if p:
            previo = antes
            agregar(f"e{p}", "entrada", ini, p, (ancla, previo))
        for i in range(ini, fin):
            if p and i in capas_mezclador:
                agregar(f"m{i:02d}p{p}", "mezclador", i, p, (antes, previo))
            agregar(f"c{i:02d}p{p}", "capa", i, p, (antes,))
    for i in range(fin, n_capas):
        agregar(f"c{i:02d}p{T - 1}", "capa", i, T - 1, (antes,))
    return pasos


def ultima(pasos: list[Paso], capa: int) -> Paso:
    """El paso que corre la capa `capa` en su ultima pasada."""
    return [p for p in pasos if p.tipo == "capa" and p.capa == capa][-1]


class Adaptador:
    """El sidecar del loop: sus tensores y los modulos de cada pasada extra."""

    def __init__(self, ruta, pasadas: int = 0):
        ruta = pathlib.Path(ruta)
        self.ruta = ruta / ARCHIVO if ruta.is_dir() else ruta
        with open(self.ruta.with_suffix(".json")) as f:
            self.meta = m = json.load(f)
        if m.get("format") != FORMATO:
            raise NotImplementedError(f"formato {m.get('format')!r}: se lee {FORMATO}")
        for k, v in _FIJO.items():
            if m.get(k, v) != v:
                raise NotImplementedError(f"{k} = {m[k]!r}: aca solo se calcula {v!r}")
        self.T, self.ini, self.fin = m["num_passes"], m["core_start"], m["core_end"]
        self.capas = list(m["mixer_layers"])
        self.hc, self.hidden = m["hc_count"], m["hidden_size"]
        if pasadas and pasadas != self.T:
            raise ValueError(
                f"{self.ruta} trae las compuertas plegadas para T={self.T}: para "
                f"T={pasadas} hace falta mlx/default_t{pasadas}"
            )
        self.tensores = load_file(str(self.ruta))
        self.usadas: set[str] = set()
        self.norma_delta: dict[str, bool] = {}
        extra = range(1, self.T)
        self.entradas = {p: self._entrada(p) for p in extra}
        self.mezcladores = {
            (c, p): self._mezclador(c, p) for p in extra for c in self.capas
        }
        sobran = sorted(set(self.tensores) - self.usadas)
        if sobran:
            raise KeyError(
                f"{self.ruta}: tensores que esta referencia no usa: {sobran}"
            )
        if m.get("tensor_count", len(self.usadas)) != len(self.usadas):
            raise KeyError(f"tensor_count {m['tensor_count']} != {len(self.usadas)}")

    def _t(self, clave: str, forma: tuple[int, ...]) -> torch.Tensor:
        if clave not in self.tensores:
            raise KeyError(f"{self.ruta}: falta {clave}")
        t = self.tensores[clave].float()
        if tuple(t.shape) != forma:
            raise ValueError(f"{clave}: forma {tuple(t.shape)}, se esperaba {forma}")
        self.usadas.add(clave)
        return t

    def _canal(self, clave: str) -> torch.Tensor:
        return self._t(clave, (self.hc, self.hidden))

    def _escala(self, clave: str) -> torch.Tensor:
        """Peso de una norma. El sidecar publicado lo guarda centrado en cero (media
        ~0, desvio ~2e-4): la escala es 1 + w, como en las normas de Qwen4, y asi
        `ns rms(a)` es el estado anterior llevado al rms del ancla. El .json no lo
        dice; uno centrado en uno se usa tal cual."""
        w = self._canal(clave)
        delta = bool(abs(float(w.mean())) < 0.35 and float(w.max()) < 0.75)
        self.norma_delta[clave] = delta
        return 1.0 + w if delta else w

    def _tanh(self, clave: str, centro: float = 0.0) -> torch.Tensor:
        """La compuerta ya pasada por tanh, comprobada contra la cruda."""
        cruda, lista = self._canal(clave), self._canal(clave + "_tanh")
        if not torch.allclose(lista, centro + torch.tanh(cruda - centro), atol=1e-5):
            raise ValueError(f"{clave}_tanh no es {centro} + tanh({clave} - {centro})")
        return lista

    def _entrada(self, p: int) -> Entrada:
        ancho, e, pe = (
            self.hc * self.hidden,
            "workspace_entry.",
            f"pass.{p}.workspace_entry.",
        )
        rango = self.tensores[e + "entry_b_t"].shape[0]
        return Entrada(
            self.hc,
            self._t(e + "entry_a_t", (2 * ancho, rango)),
            self._t(e + "entry_b_t", (rango, ancho)),
            self._escala(e + "norm_s.weight"),
            self._escala(e + "norm_a.weight"),
            self._canal(pe + "gs_tanh"),
            self._tanh(pe + "gm"),
        )

    def _mezclador(self, capa: int, p: int) -> Mezclador:
        ancho, m, pm = (
            self.hc * self.hidden,
            f"mixer.{capa}.",
            f"pass.{p}.mixer.{capa}.",
        )
        rango = self.tensores[m + "mix_b_t"].shape[0]
        return Mezclador(
            self.hc,
            self._t(m + "mix_a_t", (ancho, rango)),
            self._t(m + "mix_b_t", (rango, ancho)),
            self._escala(m + "norm.weight"),
            self._tanh(pm + "one_plus_dkappa", 1.0),
            self._tanh(pm + "gamma"),
        )

    def comprobar(self, cfg) -> None:
        """Que el adaptador sea de la geometria de este modelo."""
        if (self.hc, self.hidden) != (cfg.hc_count, cfg.hidden_size):
            raise ValueError(
                f"adaptador de {self.hc} x {self.hidden}, modelo de "
                f"{cfg.hc_count} x {cfg.hidden_size}"
            )
        plan(cfg.num_hidden_layers, self.T, self.ini, self.fin, self.capas)

    def plan(self, n_capas: int) -> list[Paso]:
        return plan(n_capas, self.T, self.ini, self.fin, self.capas)

    def extra(self, dispositivo) -> dict:
        """Los modulos de los pasos que no son capas, para `referencia.Corrida`."""
        return {
            "entrada": lambda paso: self.entradas[paso.pasada].to(dispositivo),
            "mezclador": lambda paso: self.mezcladores[paso.capa, paso.pasada].to(
                dispositivo
            ),
        }


def argumentos(descripcion: str):
    ap = referencia.argumentos(descripcion)
    ap.add_argument("--adaptador", default="", help=f"dir con {ARCHIVO} y su .json")
    ap.add_argument(
        "--pasadas", type=int, default=0, help="T; 0 = las del adaptador, 1 = sin loop"
    )
    return ap


def preparar(a, modelo: referencia.Modelo) -> tuple[list[Paso], dict, str]:
    """Plan, modulos extra y etiqueta de la corrida de --adaptador y --pasadas."""
    n = modelo.cfg.num_hidden_layers
    if a.pasadas == 1 or not a.adaptador:
        if a.pasadas > 1:
            raise SystemExit(f"--pasadas {a.pasadas} necesita --adaptador")
        return referencia.plan_base(n), {}, "T1"
    ad = Adaptador(a.adaptador, a.pasadas)
    ad.comprobar(modelo.cfg)
    centradas = sorted(set(ad.norma_delta.values()))
    print(
        f"loop T={ad.T}: nucleo {ad.ini}..{ad.fin - 1}, mezcladores antes de "
        f"{ad.capas}, {len(ad.usadas)} tensores, normas centradas en cero: {centradas}",
        flush=True,
    )
    return ad.plan(n), ad.extra(modelo.dev), f"T{ad.T}:{ad.ruta}"


def main():
    ap = argumentos(__doc__.splitlines()[0])
    ap.add_argument("--salida", default="", help=".npz con top-K y logprobs")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--ref", default="", help=".npz de referencia: KL(ref || esta)")
    ap.add_argument("--greedy", type=int, default=0, help="ver referencia.py")
    a = ap.parse_args()
    modelo = referencia.Modelo(a.modelo, a.ple or None, a.dispositivo, a.dtype)
    ids, resp = referencia.ventanas(a)
    pasos, extra, etiqueta = preparar(a, modelo)
    print(
        f"{ids.shape[0]} x {ids.shape[1]} tokens, {len(pasos)} pasos, {a.dispositivo}"
    )
    c = referencia.Corrida(
        modelo, ids, a.trabajo, pasos, micro=a.micro, extra=extra, etiqueta=etiqueta
    ).correr()
    referencia.informar(c, a, resp)


if __name__ == "__main__":
    main()
