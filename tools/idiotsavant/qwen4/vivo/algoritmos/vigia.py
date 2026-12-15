"""``vigia``: decide que capa carga cada tramo y con que alfa, contra el grupo de
control.

Senal: por sub-ventana de ``sub_s`` segundos, la diferencia entre los aceptados por
paso del grupo vivo (filas que corrieron con el alfa vigente) y los del grupo de
control; sobre las ultimas ``n_sub`` sub-ventanas, la MEDIANA (no el promedio). La
linea de base es la mediana de esa diferencia mientras el tramo esta en el ancla
(alfa 0): los dos grupos no tienen por que rendir igual. Ganancia = mediana en el
nivel actual - linea de base.

Reglas (todos los numeros en ``algoritmos.toml``):

* banda muerta ``|ganancia| < banda``: no se hace nada;
* histeresis: para subir hace falta ``ganancia >= umbral_subir`` y que la mitad o
  mas de las sub-ventanas ganen, ``confirmar`` veces seguidas; para bajar,
  ``ganancia <= -umbral_bajar`` una sola vez (bajada inmediata);
* escalera ``escalera`` (0,1 -> 0,25 -> 0,5 -> 1): un escalon por confirmacion, y
  solo si la sombra del entrenador medida A ESE alfa (con la cota del entorno: el
  juez del texto por defecto, que siempre concluye; con importancia hace falta ESS)
  tiene el limite inferior del 95 % por encima de ``umbral_sombra``; si no, se
  queda en la grada (decision ``quedarse``, una vez por grada); arriba del todo
  queda ``estable`` y la version se marca ``promovida`` (el controlador la copia
  a la carpeta estable);
* desde el ancla se carga una version publicada (``/vivo/externo``) en la grada mas
  chica cuya sombra es concluyente y positiva (ninguna: no se carga); una version
  nueva sobre una capa ya arriba se carga solo si en esa grada supera a la cargada
  por ``margen_version``. Una sombra sin ``gradas`` vale para todos los alfa. El
  juez final sigue siendo el grupo de control en vivo;
* bajada: alfa 0 (el ancla) y cuenta una vuelta atras; ``max_vueltas`` seguidas ->
  ``detenido`` (no vuelve a subir sin intervencion);
* ``min_entre_cambios_s`` entre dos cambios del mismo tramo, salvo la bajada.

Estados (metrica ``vigia_estado``): 0 ancla, 1 subiendo, 2 estable, 3 vuelta atras,
4 detenido. Cada decision va con su motivo y sus numeros, y el estado se publica
por ``/vivo/externo`` (origen ``vigia``).
"""

from __future__ import annotations

import numpy as np

from vivo.algoritmos import Algoritmo
from vivo.estado import NT, TRAMOS, Orden

ANCLA, SUBIENDO, ESTABLE, VUELTA, DETENIDO = range(5)
NOMBRE_ESTADO = ("ancla", "subiendo", "estable", "vuelta_atras", "detenido")


class _T:
    def __init__(self) -> None:
        self.estado = ANCLA
        self.grada = -1               # -1 = ancla
        self.subs: list[tuple[float, float, int]] = []   # (t, dif, pasos)
        self.base: list[float] = []
        self.confirm = 0
        self.ultimo_cambio = -np.inf
        self.vueltas = 0
        self.version = 0
        self.archivo = None
        self.sombra = None
        self.tope = -2                # grada donde ya se anoto que no sube
        self.acum: dict = {"t0": None, "v": [0.0, 0], "c": [0.0, 0]}


class Vigia(Algoritmo):
    nombre = "vigia"

    def __init__(self, config, entorno) -> None:
        super().__init__(config, entorno)
        c = self.cfg
        self.sub_s = float(c.get("sub_s", 60))
        self.n_sub = int(c.get("n_sub", 10))
        self.min_sub = int(c.get("min_sub", 5))
        self.min_pasos_sub = int(c.get("min_pasos_sub", 30))
        self.banda = float(c.get("banda", 0.02))
        self.umbral_subir = float(c.get("umbral_subir", 0.05))
        self.umbral_bajar = float(c.get("umbral_bajar", 0.05))
        self.confirmar = int(c.get("confirmar", 3))
        self.escalera = [float(x) for x in c.get("escalera",
                                                  [0.1, 0.25, 0.5, 1.0])]
        self.umbral_sombra = float(c.get("umbral_sombra", 0.0))
        self.margen_version = float(c.get("margen_version", 0.02))
        self.min_entre = float(c.get("min_entre_cambios_s", 300))
        self.max_vueltas = int(c.get("max_vueltas", 3))
        self.t = [_T() for _ in range(NT)]
        self.decisiones: list[dict] = []

    # --- senal ---------------------------------------------------------------------
    def _sumar(self, v) -> None:
        m = v.lote.meta
        for t in range(NT):
            st = self.t[t]
            alfa = st.grada >= 0 and self.escalera[st.grada] or 0.0
            sel = (m["tramo"] == t) & (m["n_prop"] > 0)
            vivo = sel & (m["grupo"] == 0) & (np.abs(v.alfa - alfa) < 1e-6)
            ctrl = sel & (m["grupo"] == 1)
            if st.acum["t0"] is None:
                st.acum["t0"] = v.t0
            a = st.acum
            a["v"][0] += float(v.acept[vivo].sum())
            a["v"][1] += int(vivo.sum())
            a["c"][0] += float(v.acept[ctrl].sum())
            a["c"][1] += int(ctrl.sum())
            if v.t1 - a["t0"] >= self.sub_s:
                if min(a["v"][1], a["c"][1]) >= self.min_pasos_sub:
                    dif = a["v"][0] / a["v"][1] - a["c"][0] / a["c"][1]
                    st.subs.append((v.t1, dif, a["v"][1]))
                    if st.grada < 0:
                        st.base.append(dif)
                        st.base = st.base[-self.n_sub:]
                st.subs = st.subs[-self.n_sub:]
                st.acum = {"t0": v.t1, "v": [0.0, 0], "c": [0.0, 0]}

    def _reiniciar_nivel(self, st: _T) -> None:
        st.subs = []
        st.confirm = 0
        st.acum = {"t0": None, "v": [0.0, 0], "c": [0.0, 0]}

    # --- decisiones -------------------------------------------------------------------
    def paso(self, ventana, estado) -> list:
        self._sumar(ventana)
        ordenes = []
        for t in range(NT):
            ordenes += self._tramo(t, ventana.t1, estado)
        return ordenes

    def _orden_alfa(self, t, alfa, motivo) -> Orden:
        return Orden("/vivo/alfa", {"tramo": t, "alfa": alfa, "ranura": 1 + t if alfa
                                    else 0, "motivo": motivo})

    def _anotar(self, t, tiempo, decision, motivo, numeros) -> Orden:
        st = self.t[t]
        d = {"t": tiempo, "tramo": TRAMOS[t], "decision": decision, "motivo": motivo,
             "numeros": numeros, "estado": NOMBRE_ESTADO[st.estado],
             "alfa": self.escalera[st.grada] if st.grada >= 0 else 0.0,
             "version": st.version, "vueltas_atras": st.vueltas}
        self.decisiones.append(d)
        return Orden("/vivo/externo", {
            "origen": "vigia", "tramo": t,
            "valores": {"estado": st.estado, "vueltas_atras": st.vueltas,
                        "alfa": d["alfa"], "version": st.version},
            "evento": d, "motivo": motivo})

    def _tramo(self, t: int, ahora: float, estado) -> list:
        st = self.t[t]
        if st.estado == DETENIDO:
            return []
        subs = st.subs
        base = float(np.median(st.base)) if st.base else 0.0
        out: list[Orden] = []
        if st.grada >= 0:
            if len(subs) < self.min_sub:
                return []
            difs = np.array([s[1] for s in subs])
            gan = float(np.median(difs)) - base
            gana = float(((difs - base) > 0).mean())
            nums = {"ganancia_mediana": round(gan, 5), "linea_base": round(base, 5),
                    "fraccion_gana": round(gana, 3), "sub_ventanas": len(subs),
                    "pasos": int(sum(s[2] for s in subs))}
            if gan <= -self.umbral_bajar:
                st.vueltas += 1
                st.grada = -1
                st.estado = DETENIDO if st.vueltas >= self.max_vueltas else VUELTA
                st.ultimo_cambio = ahora
                self._reiniciar_nivel(st)
                motivo = (f"vigia {TRAMOS[t]}: caida contra control {gan:+.4f} <= "
                          f"-{self.umbral_bajar}: alfa 0 (vuelta atras "
                          f"{st.vueltas}/{self.max_vueltas}"
                          + (", detenido" if st.estado == DETENIDO else "") + ")")
                out.append(self._orden_alfa(t, 0.0, motivo))
                out.append(self._anotar(t, ahora, "bajar", motivo, nums))
                return out
            if abs(gan) < self.banda:
                st.confirm = 0
                return []
            if gan >= self.umbral_subir and gana >= 0.5:
                st.confirm += 1
                if st.confirm < self.confirmar or ahora - st.ultimo_cambio < \
                        self.min_entre:
                    return []
                st.confirm = 0
                sig = (self.escalera[st.grada + 1]
                       if st.grada + 1 < len(self.escalera) else None)
                if sig is not None and not self._grada_buena(st.sombra or {}, sig):
                    if st.tope != st.grada:
                        st.tope = st.grada
                        g = self._sombra_grada(st.sombra or {}, sig) or {}
                        motivo = (f"vigia {TRAMOS[t]}: ganancia {gan:+.4f} confirmada"
                                  f" pero la sombra a alfa {sig} no es concluyente y "
                                  f"positiva ({g.get('dif')}, IC95 {g.get('ic95')}, "
                                  f"ESS {g.get('ess')}): se queda en alfa "
                                  f"{self.escalera[st.grada]}")
                        nums["sombra_siguiente"] = g
                        out.append(self._anotar(t, ahora, "quedarse", motivo, nums))
                elif sig is not None:
                    st.grada += 1
                    st.estado = SUBIENDO
                    st.ultimo_cambio = ahora
                    a = self.escalera[st.grada]
                    self._reiniciar_nivel(st)
                    motivo = (f"vigia {TRAMOS[t]}: ganancia {gan:+.4f} >= "
                              f"{self.umbral_subir} confirmada {self.confirmar} veces:"
                              f" alfa {a}")
                    out.append(self._orden_alfa(t, a, motivo))
                    out.append(self._anotar(t, ahora, "subir", motivo, nums))
                elif st.estado != ESTABLE:
                    st.estado = ESTABLE
                    st.vueltas = 0
                    motivo = (f"vigia {TRAMOS[t]}: ganancia {gan:+.4f} confirmada "
                              f"con alfa 1: version {st.version} promovida")
                    nums["promovida"] = True
                    nums["archivo"] = st.archivo
                    nums["sombra"] = st.sombra
                    out.append(self._anotar(t, ahora, "promover", motivo, nums))
            else:
                st.confirm = 0
        cand = estado.externo.get(f"entrenador/{t}") or {}
        sm = cand.get("sombra")
        ver = int(cand.get("version") or 0)
        if not cand.get("archivo") or ver <= st.version or not sm or not sm.get("n"):
            return out
        if ahora - st.ultimo_cambio < self.min_entre:
            return out
        g0 = self._grada_inicial(sm)
        if g0 is None:  # ninguna grada concluyente y positiva en sombra: no se carga
            return out
        gs = self._sombra_grada(sm, self.escalera[g0])
        if st.grada >= 0:
            previo = self._sombra_grada(st.sombra or {}, self.escalera[g0])
            dprev = (previo or {}).get("dif", 0.0) or 0.0
            if gs["dif"] - dprev < self.margen_version:
                return out
        st.version, st.archivo, st.sombra = ver, cand["archivo"], sm
        st.grada = g0
        st.tope = -2
        st.estado = SUBIENDO
        st.ultimo_cambio = ahora
        self._reiniciar_nivel(st)
        a = self.escalera[g0]
        motivo = (f"vigia {TRAMOS[t]}: version {ver} con sombra a alfa {a} "
                  f"{gs['dif']:+.4f} IC95 [{gs['ic95'][0]:+.4f}, {gs['ic95'][1]:+.4f}]"
                  f" > {self.umbral_sombra} (la grada concluyente mas chica): se carga"
                  f" en la ranura {1 + t} con alfa {a}")
        out.append(Orden("/vivo/ranura", {"ranura": 1 + t, "archivo": cand["archivo"],
                                          "version": ver, "motivo": motivo}))
        out.append(self._orden_alfa(t, a, motivo))
        out.append(self._anotar(t, ahora, "cargar", motivo, {"sombra": sm}))
        return out

    # --- sombra por grada ------------------------------------------------------------
    @staticmethod
    def _sombra_grada(sm: dict, alfa: float) -> dict | None:
        """La sombra medida a ``alfa``. Una sombra sin ``gradas`` (medida una sola
        vez) vale para todas."""
        if "gradas" not in sm:
            return sm if sm else None
        return sm["gradas"].get(f"{alfa:g}")

    def _grada_buena(self, sm: dict, alfa: float) -> bool:
        g = self._sombra_grada(sm, alfa)
        return bool(g and g.get("n") and g.get("concluyente") is not False
                    and g["ic95"][0] > self.umbral_sombra)

    def _grada_inicial(self, sm: dict) -> int | None:
        for i, a in enumerate(self.escalera):
            if self._grada_buena(sm, a):
                return i
        return None


    def estado_publico(self) -> dict:
        return {TRAMOS[t]: {"estado": NOMBRE_ESTADO[s.estado], "grada": s.grada,
                            "version": s.version, "vueltas_atras": s.vueltas}
                for t, s in enumerate(self.t)}
