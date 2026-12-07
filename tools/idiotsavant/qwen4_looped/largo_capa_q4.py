"""Que submodulo de las primeras capas cambia con el largo total de la ventana.

Pasa la ventana --ventana (sus primeros tokens) dos veces por las primeras --capas
capas, con los largos de --largos (el corto primero), y cuelga un gancho en cada
submodulo de la capa: guarda entrada y salida de la corrida corta y, en la larga,
compara sobre las posiciones comunes, partidas en < --corte y >= --corte. Tambien la
entrada de cada lineal (los mismos nombres que FAMILIAS) y el ruteo. Las filas salen
en el orden en que corren los submodulos: la primera que difiere en >= corte con
< corte igual es el op que depende del largo.

    .venv/bin/python tools/idiotsavant/qwen4_looped/largo_capa_q4.py \\
        --modelo datos/q4-bf16 --ple datos/q4-fp8 --edicion EDIT \\
        --ventanas datos/calib.eval.npy --dispositivo cpu --dtype fp32 \\
        --trabajo datos/t/largo_capa --largos 2048 4096 --corte 1024

En CPU usa los caminos torch de transformers (sin fla ni causal_conv1d); en cuda:0
los que elija transformers en la placa (los de la simulacion). Con --dispositivo cuda
toma el candado de la placa (si esta ocupado, sale) y va con --fondo --exigir-limpio;
la tabla queda en --salida (y la salida del proceso en datos/t/sim/avance_largo_capa).
"""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import referencia  # noqa: E402


def _tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, tuple | list):
        for y in x:
            if isinstance(y, torch.Tensor):
                return y
    return None


def _a_posiciones(x: torch.Tensor, L: int) -> torch.Tensor | None:
    """[L, ...] con la dimension de posiciones adelante, o None si no la tiene."""
    if x.dim() >= 2 and x.shape[0] == 1 and x.shape[1] == L:
        return x[0]
    if x.dim() >= 1 and x.shape[0] == L:
        return x
    if x.dim() >= 3 and x.shape[0] == 1 and x.shape[2] == L:
        return x[0].transpose(0, 1)
    return None


class Grabador(referencia.Observador):
    """Graba (corrida corta) o compara (larga) cada tensor con posiciones."""

    def __init__(self, corto: int, corte: int):
        self.corto, self.corte = corto, corte
        self.guardado: dict[str, torch.Tensor] = {}
        self.filas: dict[str, dict] = {}
        self.orden: list[str] = []
        self.L = corto
        self.asas = []

    def _ver(self, clave: str, x) -> None:
        x = _tensor(x)
        if x is None or not x.is_floating_point() and x.dtype != torch.int64:
            return
        x = _a_posiciones(x.detach(), self.L)
        if x is None:
            return
        x = x[: self.corto].float().cpu()
        if self.corto == self.L:
            if clave not in self.guardado:
                self.guardado[clave] = x
                self.orden.append(clave)
            return
        a = self.guardado.get(clave)
        if a is None or a.shape != x.shape or clave in self.filas:
            return
        fila = {}
        for nombre, sl in (("antes", slice(0, self.corte)),
                           ("despues", slice(self.corte, self.corto))):
            d = (x[sl].double() - a[sl].double()).reshape(len(x[sl]), -1)
            b = a[sl].double().reshape(len(a[sl]), -1)
            fila[nombre] = float(d.norm() / b.norm().clamp_min(1e-30))
            fila[nombre + "_max"] = float(d.abs().max())
            fila[nombre + "_igual"] = float((d == 0).double().mean())
        dif = (x - a).reshape(len(x), -1).abs().amax(-1)
        nz = torch.nonzero(dif > 0)
        fila["primera_pos"] = int(nz[0]) if len(nz) else -1
        self.filas[clave] = fila

    def al_cargar(self, paso, modulo) -> None:
        for nombre, sub in modulo.named_modules():
            pref = f"{paso.nombre}.{nombre or '<capa>'}"

            def gancho(_m, args, sal, pref=pref):
                if args:
                    self._ver(pref + ":entrada", args[0])
                self._ver(pref + ":salida", sal)

            self.asas.append(sub.register_forward_hook(gancho))

    def entrada(self, paso, nombre, x, experto=None):
        if experto is None:
            self._ver(f"{paso.nombre}.{nombre}:lineal", x)

    def ruteo(self, paso, indices, pesos) -> None:
        self._ver(f"{paso.nombre}.router:indices", indices.sort(-1).values)

    def fin_paso(self, paso) -> None:
        for a in self.asas:
            a.remove()
        self.asas = []


def main() -> None:
    ap = referencia.argumentos(__doc__.splitlines()[0])
    ap.add_argument("--ventana", type=int, default=0)
    ap.add_argument("--capas", type=int, default=1)
    ap.add_argument("--largos", type=int, nargs=2, default=[2048, 4096])
    ap.add_argument("--corte", type=int, default=1024)
    ap.add_argument("--salida", default="", help="la tabla, ademas de stdout")
    ap.add_argument("--fondo", action="store_true", help="en segundo plano")
    ap.add_argument("--exigir-limpio", action="store_true")
    a = ap.parse_args()
    if a.dispositivo.startswith("cuda"):
        import candado_gpu
        import panel_q4
        import simular_w4a8 as sim

        if a.fondo:
            candado_gpu.antes_del_fondo()
            panel_q4.al_fondo(candado_gpu.datos() / "t" / "sim"
                              / "avance_largo_capa.log")
        sim.revisar_codigo(None, a.exigir_limpio)
        candado_gpu.tomar("largo_capa_q4")
        sim.fijar_placa(a.dispositivo)
    corto, largo = sorted(a.largos)
    ids = np.load(a.ventanas)[a.ventana : a.ventana + 1].astype(np.int64)
    modelo = referencia.modelo_de(a)
    g = Grabador(corto, a.corte)
    pasos = referencia.plan_base(a.capas)
    for L in (corto, largo):
        g.L = L
        dir_ = pathlib.Path(a.trabajo) / f"L{L}"
        referencia.Corrida(modelo, ids[:, :L], dir_, pasos, [g]).correr()
    lineas = [f"# ventana {a.ventana}, primeros {corto} vs {largo} tokens, corte "
              f"{a.corte}, {a.dispositivo} {a.dtype}",
              "tensor\trel_<corte\trel_>=corte\tmax_<corte\tmax_>=corte\t"
              "iguales_<corte\tiguales_>=corte\tprimera_pos"]
    for k in g.orden:
        f = g.filas.get(k)
        if f is None:
            lineas.append(f"{k}\t(sin par)")
            continue
        lineas.append(
            f"{k}\t{f['antes']:.3e}\t{f['despues']:.3e}\t{f['antes_max']:.3e}\t"
            f"{f['despues_max']:.3e}\t{f['antes_igual']:.4f}\t"
            f"{f['despues_igual']:.4f}\t{f['primera_pos']}")
    print("\n".join(lineas), flush=True)
    if a.salida:
        pathlib.Path(a.salida).write_text("\n".join(lineas) + "\n")


if __name__ == "__main__":
    main()
