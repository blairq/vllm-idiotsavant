"""``tau_rejilla``: tau por tramo que maximiza la aceptacion reproducida en la
ventana reciente, con forma regularizada y validacion en datos posteriores.

Cada ``cada_s`` segundos, por tramo con al menos ``min_pasos`` pasos del grupo vivo
en los ultimos ``ventana_s``:

* candidatos (``forma``): ``escala`` mueve todas las posiciones juntas ``+-paso``
  (un parametro); ``escala_pendiente`` (por defecto) agrega la pendiente
  ``+-paso * (j / (P - 1) - 1/2)`` (dos parametros: tau monotona en j);
  ``posicion`` es la vieja, una posicion por vez (muchas celdas, sobreajusta);
* cada candidato se mide contra la tau vigente con el reproductor (apareado) y pasa
  si es concluyente, gana ``margen`` y, con ``exigir_ic``, el limite inferior del
  intervalo con correccion de Bonferroni por la cantidad de candidatos probados es
  positivo;
* el mejor NO se aplica: queda pendiente y se vuelve a medir en el ciclo siguiente
  solo con filas posteriores a la propuesta; si sigue pasando la misma regla, va la
  orden ``/vivo/temperatura``; si no, se descarta (motivo en ``decisiones``);
* todo queda en ``[TAU_MIN, TAU_MAX]`` de ``vivo.estado`` (los del servidor: 0,1-2,0;
  no se configuran aparte) y cada orden mueve
  a lo sumo ``paso`` por posicion.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from vivo import reproducir as Rp
from vivo.algoritmos import Algoritmo, Historia
from vivo.estado import TAU_MAX, TAU_MIN, TRAMOS, Orden


def candidatos(actual: np.ndarray, paso: float, forma: str, lo: float,
               hi: float) -> list[np.ndarray]:
    """Taus a probar alrededor de ``actual`` [P] segun ``forma``."""
    P = len(actual)
    out = []
    if forma == "posicion":
        for j in range(P):
            for d in (+paso, -paso):
                n = actual.copy()
                n[j] += d
                out.append(n)
    else:
        rampa = (np.arange(P) / max(P - 1, 1) - 0.5).astype(np.float32)
        movs = [(+1, 0), (-1, 0)]
        if forma == "escala_pendiente":
            movs += [(0, +1), (0, -1)]
        elif forma != "escala":
            raise ValueError(f"tau_rejilla.forma {forma!r}")
        for a, b in movs:
            out.append(actual + paso * (a + b * rampa))
    res = []
    for n in out:
        n = np.clip(n, lo, hi).astype(np.float32)
        if not np.allclose(n, actual) and not any(np.allclose(n, r) for r in res):
            res.append(n)
    return res


def pasa(dif: dict, concl: bool, margen: float, exigir_ic: bool, k: int) -> bool:
    """Concluyente, gana ``margen`` y (con ``exigir_ic``) el limite inferior del IC
    con Bonferroni por ``k`` comparaciones supera ``margen``."""
    if not concl or not dif.get("n") or dif["dif"] < margen:
        return False
    if not exigir_ic:
        return True
    se = (dif["ic95"][1] - dif["ic95"][0]) / (2 * 1.959964)
    z = NormalDist().inv_cdf(1 - 0.05 / (2 * max(k, 1)))
    return dif["dif"] - z * se > margen


class TauRejilla(Algoritmo):
    nombre = "tau_rejilla"

    def __init__(self, config, entorno) -> None:
        super().__init__(config, entorno)
        c = self.cfg
        self.ventana_s = float(c.get("ventana_s", 600))
        self.cada_s = float(c.get("cada_s", 120))
        self.paso_tau = float(c.get("paso", 0.05))
        if "tau_min" in c or "tau_max" in c:
            raise ValueError("[tau_rejilla] tau_min/tau_max: el rango sale de "
                             "vivo.estado (TAU_MIN, TAU_MAX, los del servidor); "
                             "sacalos de la configuracion")
        self.tau_min, self.tau_max = TAU_MIN, TAU_MAX
        self.min_pasos = int(c.get("min_pasos", 500))
        self.margen = float(c.get("margen", 0.01))
        self.exigir_ic = bool(c.get("exigir_ic", True))
        self.forma = str(c.get("forma", "escala_pendiente"))
        self.validar = bool(c.get("validar_despues", True))
        self.mc = int(c.get("mc", 4))
        self.hist = Historia(self.ventana_s, int(c.get("max_filas", 60_000)))
        self.ultimo = -np.inf
        self.pendiente: dict[int, dict] = {}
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
        t_fila = m["t_ns"].astype(np.float64) / 1e9
        ordenes = []
        for t, tn in enumerate(TRAMOS):
            base_sel = (m["tramo"] == t) & (m["grupo"] == 0) & ctx.valido
            sem = self.entorno.semilla + int(ventana.t1)
            actual = estado.tau_tramo[t].astype(np.float32).copy()

            def medir(tau_t, sel):
                e = estado.copia()
                e.tau_tramo[t] = tau_t
                e.alfa_tramo[:] = 0.0  # la tau se juzga sobre los puntajes base
                r, _ = Rp.evaluar(ctx, e, self.mc, sem, sel=sel, base=base_real)
                imp = self.entorno.cota.startswith("importancia")
                return (r.cota(self.entorno.cota)[sel],
                        r.concluyente() if imp else True)

            pend = self.pendiente.pop(t, None)
            if pend is not None:
                # validacion: solo filas posteriores a la propuesta
                sel = base_sel & (t_fila > pend["t"])
                if not np.allclose(pend["de"], actual):
                    self.decisiones.append({"t": ventana.t1, "tramo": tn,
                                            "cambia": False, "motivo":
                                            "pendiente descartada: la tau cambio"})
                elif sel.sum() >= self.min_pasos:
                    el0, _ = medir(actual, sel)
                    val, concl = medir(pend["a"], sel)
                    dif = Rp.dif_pareada(val, el0, ped[sel])
                    if pasa(dif, concl, self.margen, self.exigir_ic, 1):
                        ordenes.append(self._orden(t, tn, ventana.t1, actual,
                                                   pend["a"], dif, pend["dif"]))
                    else:
                        self.decisiones.append({
                            "t": ventana.t1, "tramo": tn, "cambia": False,
                            "motivo": "pendiente no se sostuvo en datos posteriores",
                            "dif_eleccion": pend["dif"], "dif_validacion": dif})
                    continue
                else:
                    self.pendiente[t] = pend      # faltan filas nuevas: espera
                    continue
            if base_sel.sum() < self.min_pasos:
                continue
            el0, _ = medir(actual, base_sel)
            cands = candidatos(actual, self.paso_tau, self.forma, self.tau_min,
                               self.tau_max)
            buenas = []
            for nuevo in cands:
                val, concl = medir(nuevo, base_sel)
                dif = Rp.dif_pareada(val, el0, ped[base_sel])
                if pasa(dif, concl, self.margen, self.exigir_ic, len(cands)):
                    buenas.append((dif["dif"], nuevo, dif))
            if not buenas:
                self.decisiones.append({"t": ventana.t1, "tramo": tn, "cambia": False,
                                        "candidatos": len(cands)})
                continue
            g, nuevo, dif = max(buenas, key=lambda x: x[0])
            nuevo = np.clip(nuevo, actual - self.paso_tau - 1e-6,
                            actual + self.paso_tau + 1e-6)
            if not self.validar:
                ordenes.append(self._orden(t, tn, ventana.t1, actual, nuevo, dif,
                                           None))
                continue
            self.pendiente[t] = {"t": ventana.t1, "de": actual, "a": nuevo,
                                 "dif": dif}
            self.decisiones.append({"t": ventana.t1, "tramo": tn, "cambia": False,
                                    "motivo": "propuesta pendiente de validar en "
                                    "datos posteriores", "a": nuevo.tolist(),
                                    "dif": dif})
        return ordenes

    def _orden(self, t, tn, ahora, actual, elegido, dif, dif_eleccion) -> Orden:
        motivo = (f"tau_rejilla {tn}: {np.round(actual, 3).tolist()} -> "
                  f"{np.round(elegido, 3).tolist()} ({self.forma}); ganancia "
                  f"reproducida {dif['dif']:+.4f} aceptados/paso IC95 "
                  f"[{dif['ic95'][0]:+.4f}, {dif['ic95'][1]:+.4f}] en {dif['n']} "
                  f"pasos ({dif['grupos']} pedidos)"
                  + ("" if dif_eleccion is None else
                     f", validada en datos posteriores (al elegir "
                     f"{dif_eleccion['dif']:+.4f})"))
        self.decisiones.append({"t": ahora, "tramo": tn, "cambia": True,
                                "de": actual.tolist(), "a": elegido.tolist(),
                                "dif": dif})
        return Orden("/vivo/temperatura", {
            "tramo": t, "valores": [round(float(x), 4) for x in elegido],
            "motivo": motivo})
