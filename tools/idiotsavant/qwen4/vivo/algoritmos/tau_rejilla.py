"""``tau_rejilla``: tau por tramo y posicion que maximiza la aceptacion reproducida
en la ventana reciente.

Cada ``cada_s`` segundos, por tramo con al menos ``min_pasos`` pasos del grupo vivo
en los ultimos ``ventana_s``: para cada posicion j prueba ``tau_j +- paso`` (las
demas fijas) con el reproductor (Monte Carlo con los mismos numeros aleatorios por
fila: comparacion apareada contra la tau vigente). Se queda con las posiciones cuya
ganancia supera ``margen`` y, si ``exigir_ic``, cuyo limite inferior del 95 % es
positivo; las combina y vuelve a medir la combinacion (si rinde menos que la mejor
sola, va la mejor sola). Cada actualizacion mueve cada posicion a lo sumo ``paso``
(0,05) y queda en ``[tau_min, tau_max]`` (0,5-2,0). Una orden ``/vivo/temperatura``
por tramo que cambia, con los numeros en el motivo.
"""

from __future__ import annotations

import numpy as np

from vivo import reproducir as Rp
from vivo.algoritmos import Algoritmo, Historia
from vivo.estado import TRAMOS, Orden


class TauRejilla(Algoritmo):
    nombre = "tau_rejilla"

    def __init__(self, config, entorno) -> None:
        super().__init__(config, entorno)
        c = self.cfg
        self.ventana_s = float(c.get("ventana_s", 600))
        self.cada_s = float(c.get("cada_s", 120))
        self.paso_tau = float(c.get("paso", 0.05))
        self.tau_min = float(c.get("tau_min", 0.5))
        self.tau_max = float(c.get("tau_max", 2.0))
        self.min_pasos = int(c.get("min_pasos", 500))
        self.margen = float(c.get("margen", 0.01))
        self.exigir_ic = bool(c.get("exigir_ic", True))
        self.mc = int(c.get("mc", 4))
        self.hist = Historia(self.ventana_s, int(c.get("max_filas", 60_000)))
        self.ultimo = -np.inf
        self.decisiones: list[dict] = []

    def paso(self, ventana, estado) -> list:
        self.hist.agregar(ventana)
        if ventana.t1 - self.ultimo < self.cada_s:
            return []
        v = self.hist.junta()
        if v is None:
            return []
        self.ultimo = ventana.t1
        ctx = Rp.Contexto(v.lote, self.entorno.tau_orden, anclas_=v.anclas)
        base_real = Rp.evaluar_real(ctx)
        m = ctx.meta
        ped = m["pedido"].astype(np.int64)
        ordenes = []
        for t, tn in enumerate(TRAMOS):
            sel = (m["tramo"] == t) & (m["grupo"] == 0) & ctx.valido
            if sel.sum() < self.min_pasos:
                continue
            sem = self.entorno.semilla + int(ventana.t1)

            def medir(tau_t):
                e = estado.copia()
                e.tau_tramo[t] = tau_t
                e.alfa_tramo[:] = 0.0  # la tau se juzga sobre los puntajes base
                r, _ = Rp.evaluar(ctx, e, self.mc, sem, sel=sel, base=base_real)
                imp = self.entorno.cota.startswith("importancia")
                return (r.cota(self.entorno.cota)[sel],
                        r.concluyente() if imp else True)

            actual = estado.tau_tramo[t].astype(np.float32).copy()
            el0, _ = medir(actual)
            buenas = []
            for j in range(estado.posiciones):
                for d in (+self.paso_tau, -self.paso_tau):
                    nuevo = actual.copy()
                    nuevo[j] = np.clip(nuevo[j] + d, self.tau_min, self.tau_max)
                    if nuevo[j] == actual[j]:
                        continue
                    val, concl = medir(nuevo)
                    dif = Rp.dif_pareada(val, el0, ped[sel])
                    dif["concluyente"] = concl
                    ok = concl and dif["dif"] >= self.margen and (
                        not self.exigir_ic or dif["ic95"][0] > 0)
                    if ok:
                        buenas.append((dif["dif"], j, nuevo[j], dif))
            if not buenas:
                self.decisiones.append({"t": ventana.t1, "tramo": tn, "cambia": False})
                continue
            buenas.sort(key=lambda x: -x[0])
            por_pos = {}
            for g, j, val, dif in buenas:
                por_pos.setdefault(j, (g, val, dif))
            combinado = actual.copy()
            for j, (_, val, _) in por_pos.items():
                combinado[j] = val
            mejor_g, mejor_j, mejor_val, mejor_dif = buenas[0]
            una = actual.copy()
            una[mejor_j] = mejor_val
            elegido, dif = una, mejor_dif
            if len(por_pos) > 1:
                vc, cc = medir(combinado)
                dc = Rp.dif_pareada(vc, el0, ped[sel])
                if cc and dc["dif"] >= mejor_dif["dif"] and (
                        not self.exigir_ic
                        or dc["ic95"][0] > 0):
                    elegido, dif = combinado, dc
            elegido = np.clip(elegido, actual - self.paso_tau - 1e-6,
                              actual + self.paso_tau + 1e-6)
            motivo = (f"tau_rejilla {tn}: {np.round(actual, 3).tolist()} -> "
                      f"{np.round(elegido, 3).tolist()}; ganancia reproducida "
                      f"{dif['dif']:+.4f} aceptados/paso IC95 "
                      f"[{dif['ic95'][0]:+.4f}, {dif['ic95'][1]:+.4f}] en "
                      f"{dif['n']} pasos ({dif['grupos']} pedidos), {self.mc} muestras")
            self.decisiones.append({"t": ventana.t1, "tramo": tn, "cambia": True,
                                    "de": actual.tolist(), "a": elegido.tolist(),
                                    "dif": dif})
            ordenes.append(Orden("/vivo/temperatura", {
                "tramo": t, "valores": [round(float(x), 4) for x in elegido],
                "motivo": motivo}))
        return ordenes
