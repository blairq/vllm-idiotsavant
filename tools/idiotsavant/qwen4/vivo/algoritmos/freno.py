"""``freno``: entrenamiento continuo con alfa 1 desde la identidad, sin escalera.

* Al arrancar (``arranque``): por tramo, una capa identidad (``A`` la del
  entrenador recien creada, ``B = 0``: ``A B = 0``) como version 1 en la ranura
  ``1 + t``, y alfa 1 con esa ranura. El engine corre igual que sin capa.
* Cada version que publica el entrenador (``/vivo/externo`` origen
  ``entrenador``) se carga en la ranura libre del tramo (alterna entre ``1 + t`` y
  ``4 + t``: el servidor no deja cargar en una ranura en uso) y el tramo pasa a
  ella con alfa 1.
* Freno: por sub-ventana de ``sub_s`` segundos (con ``min_pasos_sub`` pasos por
  grupo), la aceptacion del grupo vivo con la version vigente (filas de esa
  ranura) menos la del grupo de control. ``caidas_seguidas`` sub-ventanas
  seguidas por debajo de ``-umbral_bajar`` -> el tramo vuelve a la version
  anterior (su ranura, alfa 1) y se sigue entrenando. ``max_vueltas`` vueltas
  sin una sub-ventana buena en el medio -> alfa 0 y el tramo queda detenido.

Cada decision va por ``/vivo/externo`` (origen ``freno``) con su motivo.
"""

from __future__ import annotations

from vivo.algoritmos import Algoritmo
from vivo.estado import NT, TRAMOS, Orden


class _T:
    def __init__(self, t: int) -> None:
        self.ranuras = (1 + t, 4 + t)
        self.actual: tuple[int, int] | None = None     # (ranura, version)
        self.anterior: tuple[int, int] | None = None
        self.max_version = 0                           # la mas nueva ya cargada
        self.caidas = 0
        self.vueltas = 0
        self.detenido = False
        self.acum = {"t0": None, "v": [0.0, 0], "c": [0.0, 0]}
        self.ultima: dict | None = None


class Freno(Algoritmo):
    nombre = "freno"

    def __init__(self, config, entorno) -> None:
        super().__init__(config, entorno)
        c = self.cfg
        self.sub_s = float(c.get("sub_s", 60))
        self.min_pasos_sub = int(c.get("min_pasos_sub", 30))
        self.umbral_bajar = float(c.get("umbral_bajar", 0.05))
        self.caidas_seguidas = int(c.get("caidas_seguidas", 2))
        self.max_vueltas = int(c.get("max_vueltas", 5))
        self.alfa = float(c.get("alfa", 1.0))
        self.t = [_T(t) for t in range(NT)]
        self.decisiones: list[dict] = []

    def arranque(self, archivos: dict[int, str]) -> list[Orden]:
        """Las ordenes de la identidad: ``archivos[t]`` (version 1) en ``1 + t``
        y alfa ``self.alfa``."""
        out = []
        for t, f in archivos.items():
            s = self.t[t].ranuras[0]
            out.append(Orden("/vivo/ranura", {
                "ranura": s, "archivo": f, "version": 1,
                "motivo": f"freno {TRAMOS[t]}: identidad (A B = 0) version 1"}))
            out.append(self._alfa(t, s, f"freno {TRAMOS[t]}: alfa {self.alfa} con la "
                                        f"identidad en la ranura {s}"))
            self.t[t].actual = (s, 1)
            self.t[t].max_version = 1
        return out

    def _alfa(self, t, s, motivo, alfa=None) -> Orden:
        a = self.alfa if alfa is None else alfa
        return Orden("/vivo/alfa", {"tramo": t, "alfa": a, "ranura": s if a else 0,
                                    "motivo": motivo})

    def _anotar(self, t, tiempo, decision, motivo, numeros) -> Orden:
        st = self.t[t]
        d = {"t": tiempo, "tramo": TRAMOS[t], "decision": decision, "motivo": motivo,
             "numeros": numeros, "actual": st.actual, "anterior": st.anterior,
             "vueltas": st.vueltas, "detenido": st.detenido}
        self.decisiones.append(d)
        return Orden("/vivo/externo", {
            "origen": "freno", "tramo": t, "evento": d, "motivo": motivo,
            "valores": {"version": st.actual[1] if st.actual else 0,
                        "ranura": st.actual[0] if st.actual else 0,
                        "vueltas": st.vueltas, "detenido": int(st.detenido)}})

    # --- senal ---------------------------------------------------------------------
    def _sumar(self, v) -> list[int]:
        """Suma la ventana; devuelve los tramos que cerraron una sub-ventana."""
        m = v.lote.meta
        cerradas = []
        for t in range(NT):
            st = self.t[t]
            sel = (m["tramo"] == t) & (m["n_prop"] > 0)
            vivo = sel & (m["grupo"] == 0)
            if st.actual is not None:
                vivo &= m["ranura"] == st.actual[0]
            ctrl = sel & (m["grupo"] == 1)
            a = st.acum
            if a["t0"] is None:
                a["t0"] = v.t0
            a["v"][0] += float(v.acept[vivo].sum())
            a["v"][1] += int(vivo.sum())
            a["c"][0] += float(v.acept[ctrl].sum())
            a["c"][1] += int(ctrl.sum())
            if v.t1 - a["t0"] >= self.sub_s:
                if min(a["v"][1], a["c"][1]) >= self.min_pasos_sub:
                    vv, cc = a["v"][0] / a["v"][1], a["c"][0] / a["c"][1]
                    st.ultima = {"vivo": vv, "control": cc, "dif": vv - cc,
                                 "pasos_vivo": a["v"][1], "pasos_control": a["c"][1],
                                 "t": v.t1}
                    cerradas.append(t)
                st.acum = {"t0": v.t1, "v": [0.0, 0], "c": [0.0, 0]}
        return cerradas

    # --- decisiones -------------------------------------------------------------------
    def paso(self, ventana, estado) -> list:
        cerradas = self._sumar(ventana)
        out: list[Orden] = []
        for t in range(NT):
            st = self.t[t]
            if st.detenido:
                continue
            if t in cerradas:
                out += self._freno(t, ventana.t1)
                if st.detenido:
                    continue
            cand = estado.externo.get(f"entrenador/{t}") or {}
            ver = int(cand.get("version") or 0)
            if not cand.get("archivo") or st.actual is None or ver <= st.max_version:
                continue
            s = next(x for x in st.ranuras if x != st.actual[0])
            st.anterior, st.actual = st.actual, (s, ver)
            st.max_version = ver
            st.acum = {"t0": None, "v": [0.0, 0], "c": [0.0, 0]}
            st.caidas = 0
            motivo = (f"freno {TRAMOS[t]}: version {ver} en la ranura {s}, alfa "
                      f"{self.alfa} (la anterior, {st.anterior[1]}, queda en la "
                      f"ranura {st.anterior[0]})")
            out.append(Orden("/vivo/ranura", {"ranura": s, "archivo": cand["archivo"],
                                              "version": ver, "motivo": motivo}))
            out.append(self._alfa(t, s, motivo))
            out.append(self._anotar(t, ventana.t1, "cargar", motivo,
                                    {"ultima": st.ultima}))
        return out

    def _freno(self, t: int, ahora: float) -> list:
        st = self.t[t]
        u = st.ultima
        if u["dif"] > -self.umbral_bajar:
            st.caidas = 0
            st.vueltas = 0
            return []
        st.caidas += 1
        if st.caidas < self.caidas_seguidas:
            return []
        st.caidas = 0
        st.vueltas += 1
        nums = {"ultima": u}
        if st.vueltas >= self.max_vueltas:
            st.detenido = True
            motivo = (f"freno {TRAMOS[t]}: vivo - control {u['dif']:+.4f} <= "
                      f"-{self.umbral_bajar} {self.caidas_seguidas} sub-ventanas "
                      f"seguidas, vuelta {st.vueltas}/{self.max_vueltas}: alfa 0, "
                      "tramo detenido")
            return [self._alfa(t, 0, motivo, alfa=0.0),
                    self._anotar(t, ahora, "detener", motivo, nums)]
        if st.anterior is None:
            motivo = (f"freno {TRAMOS[t]}: vivo - control {u['dif']:+.4f} <= "
                      f"-{self.umbral_bajar} {self.caidas_seguidas} sub-ventanas "
                      f"seguidas, vuelta {st.vueltas}/{self.max_vueltas}: sin version "
                      f"anterior, sigue la {st.actual[1]} hasta la proxima")
            return [self._anotar(t, ahora, "sin_anterior", motivo, nums)]
        st.actual, st.anterior = st.anterior, None
        motivo = (f"freno {TRAMOS[t]}: vivo - control {u['dif']:+.4f} <= "
                  f"-{self.umbral_bajar} {self.caidas_seguidas} sub-ventanas seguidas:"
                  f" vuelve a la version {st.actual[1]} (ranura {st.actual[0]}), "
                  f"vuelta {st.vueltas}/{self.max_vueltas}")
        st.acum = {"t0": None, "v": [0.0, 0], "c": [0.0, 0]}
        return [self._alfa(t, st.actual[0], motivo),
                self._anotar(t, ahora, "volver", motivo, nums)]
