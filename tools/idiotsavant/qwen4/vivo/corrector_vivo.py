"""Entrenador en vivo de la capa correctora del borrador (DFlash2-plus).

La capa empieza en cero (``w2`` = 0, ``b2`` = 0, ``W1`` al azar chico: g = 0, el
borrador de siempre) y se entrena de cero con lo que el engine va capturando. No
carga nada fuera de linea.

Ciclo:

1. lee los fragmentos cerrados nuevos de la captura liviana
   (``datos/t/borrador_vivo/corrector_vivo/<arranque>/NNNNNN/``); un fragmento que
   desaparece (rotacion) o no se puede leer se saltea;
2. con las ultimas ``--ventana`` filas arma las posiciones verificadas del grupo
   vivo (j < ns, con la p del Qwen4 registrada) y aparta por pedido los mas recientes
   (``--apartar``) para comparar;
3. entrena con la aceptacion esperada sum_k min(p_k, q_k), reproduciendo el orden
   del servicio: ``s' = s + tau_j T clip(g, -G, G)`` (g antes de penalizaciones),
   penalizaciones (repeticion multiplicativa, frecuencia, presencia; la cuenta suma
   lo que el recorrido ya eligio antes de j), filtros (min_p por j, top_k, top_p
   sobre s'/T) y q = softmax(s'' / (T tau_j)); sigue desde los pesos anteriores;
4. compara en lo apartado la aceptacion esperada de los pesos nuevos contra la de
   los que estan en servicio (recalculada con sus pesos; la g capturada se usa de
   control: tiene que coincidir con la tolerancia de f16);
   diferencia apareada por pedido con IC95;
5. si mejora (el extremo inferior del IC sobre ``--margen``) escribe el archivo,
   lo carga en la ranura libre (la que no esta en servicio segun el bloque
   ``corrector`` de ``/vivo/estado``, leido al arrancar y antes de cada carga) y
   lo pone en servicio; si la carga falla, lo servido y la version no cambian;
   si no, lo descarta (los pesos entrenados siguen siendo el punto de partida del
   proximo ciclo);
6. una fila por ciclo.

Formato 2: si los fragmentos traen ``h`` (el estado del DFlash2) y el engine informa
``estado_max`` > 0 (o ``--estado`` fuera de linea), la capa lleva r_j = relu(A h_j +
a), ``A`` al azar chica y la ultima capa en cero al arrancar. Corre con ``--hilos``
(4) y ``--prioridad`` (nice 10) para no competir con el engine.

Modo fuera de linea (``--fragmentos DIR``): el mismo ciclo sobre fragmentos ya
escritos, de a ``--cada`` filas, sin servidor (lo que mejora pasa a ser el
servido de la simulacion). ``--sin-cargar``: en vivo, solo entrena y compara.

Uso (por el panel): ``lanzar_q4.py herramienta vivo_corrector_vivo --fondo --
[--minutos 30] [--cada 4000] [--ventana 200000] [--sin-cargar]`` o ``--
--fragmentos DIR``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import sys
import time


def _hilos_de(argv: list[str], defecto: int = 4) -> int:
    for i, x in enumerate(argv):
        if x == "--hilos" and i + 1 < len(argv):
            return int(argv[i + 1])
        if x.startswith("--hilos="):
            return int(x.split("=", 1)[1])
    return defecto


if __name__ == "__main__":
    # los hilos de numpy se fijan antes de importarlo (no compite con el engine)
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, str(_hilos_de(sys.argv)))

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import borrador as B  # noqa: E402
from vivo.reproducir import dif_pareada  # noqa: E402

RAIZ_REPO = pathlib.Path(__file__).resolve().parents[4]


def _cargar_formato():
    """El modulo compartido con el engine (unico lugar del import). Se carga por
    ruta para no arrastrar el paquete ``vllm`` entero."""
    ruta = RAIZ_REPO / "vllm" / "idiotsavant" / "vivo" / "corrector_formato.py"
    spec = importlib.util.spec_from_file_location("corrector_formato", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FMT = _cargar_formato()
K, P, NT = FMT.K, FMT.P, FMT.NT
G_DEFECTO = 3.0
# el grupo vivo de la captura (``opciones.VIVO``): las filas de otro grupo traen x y g
# viejos del buffer y no se usan
GRUPO_VIVO = 0


def _fila(texto: str) -> None:
    print(f"fila corrector_vivo {texto}", flush=True)


# --- datos ---------------------------------------------------------------------------


class Lector:
    """Lee los fragmentos cerrados nuevos de una raiz, una sola vez cada uno."""

    def __init__(self, raiz: pathlib.Path) -> None:
        self.raiz = pathlib.Path(raiz)
        self.vistos: set[str] = set()
        self.salteados = 0

    def nuevos(self, tope: int | None = None) -> list[dict]:
        out = []
        for d in FMT.fragmentos(self.raiz):
            if d.name in self.vistos:
                continue
            try:
                fr = FMT.leer_fragmento(d)
            except (OSError, ValueError, EOFError):
                # borrado por la rotacion mientras se leia, o ilegible: se saltea
                self.vistos.add(d.name)
                self.salteados += 1
                continue
            fr["_numero"] = int(d.name)
            self.vistos.add(d.name)
            out.append(fr)
            if tope is not None and sum(len(f["meta"]) for f in out) >= tope:
                break
        return out


def juntar(frs: list[dict]) -> dict:
    """Los fragmentos en un solo juego de arreglos; ``h`` solo si todos lo traen."""
    claves = ["meta", *FMT.CAMPOS]
    if frs and all(FMT.CAMPO_H in f for f in frs):
        claves.append(FMT.CAMPO_H)
    d = {k: np.concatenate([f[k] for f in frs]) for k in claves}
    d["orden"] = np.concatenate([f["_numero"] * 100_000 + np.arange(len(f["meta"]))
                                 for f in frs])
    return d


def posiciones(d: dict) -> dict:
    """Las posiciones verificadas del grupo vivo (j < ns, temperatura > 0, alguna p
    registrada), con todo lo que la reproduccion necesita, aplanadas a [M, ...]; con
    el campo ``h``, tambien ``h`` [M, H] en float32."""
    m = d["meta"]
    N = len(m)
    cand = d["cand"].astype(np.int64)
    idx = d["idx"].astype(np.int64)
    elegido = np.where(idx >= 0, np.take_along_axis(cand, np.maximum(idx, 0)[..., None],
                                                    2)[..., 0], -1)
    # cuenta de penalizaciones: la capturada mas lo que el recorrido ya eligio antes
    # de j en este paso
    n = d["pen_cuenta"].astype(np.int64).copy()
    for j in range(1, P):
        n[:, j] += (cand[:, j, :, None] == elegido[:, None, :j]).sum(-1)
    flag = (d["pen_prompt"] != 0) | (n > 0)
    jj = np.broadcast_to(np.arange(P), (N, P))
    lp = d["lp"].astype(np.float64)
    ok = (jj < m["ns"][:, None]) & (m["temp"][:, None] > 0) \
        & np.isfinite(lp).any(-1) & (m["grupo"] == GRUPO_VIVO)[:, None]
    r, j = np.nonzero(ok)
    # p por candidato: primera aparicion de cada id; NaN y -inf -> 0
    c = cand[r, j]
    prim = np.ones(c.shape, bool)
    for i in range(1, K):
        prim[:, i] = (c[:, i:i + 1] != c[:, :i]).all(-1)
    p = np.where(prim, np.nan_to_num(np.exp(lp[r, j]), nan=0.0), 0.0)
    mp = B.minp_efectivo(m["min_p"], m["minp_mult"])
    extra = ({"h": FMT.h_float32(d[FMT.CAMPO_H][r, j])} if FMT.CAMPO_H in d
             else {})
    return {
        **extra,
        "s": d["s"][r, j].astype(np.float32),
        "z": FMT.entrada(d["x"][r, j], np.repeat(m["tramo"][r, j][:, None], K, 1),
                         np.full((len(r), K), 0) + j[:, None]),
        "g_serv": d["g"][r, j].astype(np.float32),
        "n": n[r, j], "flag": flag[r, j], "p": p.astype(np.float32),
        "temp": m["temp"][r].astype(np.float32),
        "tau": m["tau"][r, j].astype(np.float32),
        "rep": m["rep"][r], "frec": m["frec"][r], "pres": m["pres"][r],
        "min_p": mp[r, j], "top_k": m["top_k"][r], "top_p": m["top_p"][r],
        "pedido": m["pedido"][r].astype(np.int64), "orden": d["orden"][r],
        "version": m["version"][r], "j": j, "tramo": m["tramo"][r, j],
    }


def _tomar(pos: dict, sel) -> dict:
    return {k: v[sel] for k, v in pos.items()}


def apartar(pos: dict, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """(entrenar, apartadas): los pedidos mas recientes (por su ultima fila) van
    apartados, al menos uno; el resto a entrenar."""
    ped = pos["pedido"]
    u, inv = np.unique(ped, return_inverse=True)
    ultimo = np.zeros(len(u), np.int64)
    np.maximum.at(ultimo, inv, pos["orden"])
    k = max(1, int(round(frac * len(u))))
    if len(u) < 2:
        return np.zeros(len(ped), bool), np.ones(len(ped), bool)
    recientes = set(u[np.argsort(ultimo)[-k:]].tolist())
    ap = np.isin(ped, list(recientes))
    return ~ap, ap


# --- reproduccion del servicio (numpy) -----------------------------------------------


def inicial(semilla: int, oculta: int, E: int = 0, H: int = 0,
            escala: float = 0.1) -> dict[str, np.ndarray]:
    """Pesos de arranque: la ultima capa en cero (g = 0) y lo demas al azar chico;
    con ``E`` > 0, formato 2 (``A`` [E, H] al azar chica, ``a`` en cero)."""
    w = FMT.cero(semilla, escala, oculta)
    if E:
        r = np.random.default_rng(semilla + 1)
        n = FMT.ENTRADA + E
        w["W1"] = (r.standard_normal((oculta, n)) * escala / np.sqrt(n)).astype(
            np.float32)
        w["A"] = (r.standard_normal((E, H)) * escala / np.sqrt(H)).astype(np.float32)
        w["a"] = np.zeros(E, np.float32)
    return w


def z_de(pesos: dict, z: np.ndarray, h: np.ndarray | None) -> np.ndarray:
    """La entrada de unos pesos: ``z`` [M, 16, 29] y, en el formato 2, r = relu(A h +
    a) [M, E] repetido en los 16."""
    if "A" not in pesos:
        return z
    if h is None:
        raise ValueError("pesos con estado y filas sin h")
    r = FMT.estado_r(pesos, h)
    return np.concatenate([z, np.broadcast_to(r[:, None, :], (*z.shape[:2],
                                                             r.shape[-1]))], -1)


def g_de(pesos: dict | None, z: np.ndarray, G: float,
         h: np.ndarray | None = None) -> np.ndarray:
    """g servida (recortada): 0 sin pesos."""
    if pesos is None:
        return np.zeros(z.shape[:-1], np.float32)
    return np.clip(FMT.g(pesos, z_de(pesos, z, h)), -G, G).astype(np.float32)


def log_q(pos: dict, g: np.ndarray) -> np.ndarray:
    """log q [M, 16] del recorrido con la capa: s' = s + tau T g, penalizaciones,
    filtros sobre s'/T y softmax(s'' / (T tau)); -inf en lo filtrado."""
    esc = (pos["tau"] * pos["temp"]).astype(np.float32)
    s1 = (pos["s"] + esc[:, None] * g).astype(np.float32)
    sp = B.penalizar(s1, pos["flag"], pos["n"], pos["rep"], pos["frec"], pos["pres"])
    sf = B.filtrar(sp, pos["temp"], pos["top_k"], pos["top_p"], pos["min_p"])
    return B.log_softmax(sf / esc[:, None])


def aceptacion(pos: dict, g: np.ndarray) -> np.ndarray:
    """Aceptacion esperada por posicion: sum_k min(p_k, q_k)."""
    return np.minimum(pos["p"], np.exp(log_q(pos, g))).sum(-1)


# --- entrenamiento (torch) -----------------------------------------------------------


def entrenar(pesos: dict, pos: dict, pasos: int, lote: int, lr: float, G: float,
             semilla: int) -> tuple[dict, list[float]]:
    """Adam sobre -sum_k min(p, q) con el mismo orden que ``log_q`` (la mascara de
    los filtros sale de los puntajes sin gradiente). Devuelve (pesos, perdida cada
    100 pasos)."""
    import torch

    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    W = {k: torch.tensor(np.asarray(v, np.float32), requires_grad=True)
         for k, v in pesos.items()}
    opt = torch.optim.Adam(W.values(), lr=lr)
    M = len(pos["p"])
    hist, acum = [], 0.0
    for paso in range(1, pasos + 1):
        b = _tomar(pos, rng.integers(0, M, min(lote, M)))
        z = torch.from_numpy(b["z"])
        if "A" in W:
            r = torch.relu(torch.from_numpy(b["h"]) @ W["A"].T + W["a"])
            z = torch.cat([z, r[:, None, :].expand(-1, z.shape[1], -1)], -1)
        h = torch.relu(z @ W["W1"].T + W["b1"])
        g = torch.clamp(h @ W["w2"] + W["b2"][0], -G, G)
        esc = torch.from_numpy((b["tau"] * b["temp"]).astype(np.float32))[:, None]
        s1 = torch.from_numpy(b["s"]) + esc * g
        rep = torch.from_numpy(b["rep"].astype(np.float32))[:, None]
        fl = torch.from_numpy(b["flag"]) & (rep != 1.0)
        sp = torch.where(fl, torch.where(s1 > 0, s1 / rep, s1 * rep), s1)
        nn_ = torch.from_numpy(b["n"].astype(np.float32))
        sp = sp - torch.from_numpy(b["frec"].astype(np.float32))[:, None] * nn_ \
            - torch.from_numpy(b["pres"].astype(np.float32))[:, None] * (nn_ > 0)
        with torch.no_grad():
            sf = B.filtrar(sp.numpy(), b["temp"], b["top_k"], b["top_p"],
                           b["min_p"])
        vivo = torch.from_numpy(np.isfinite(sf))
        lg = torch.where(vivo, sp / esc, torch.tensor(-float("inf")))
        q = torch.softmax(lg, -1)
        loss = -torch.minimum(torch.from_numpy(b["p"]), q).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        acum += float(loss.detach())
        if paso % 100 == 0:
            hist.append(round(acum / 100, 5))
            acum = 0.0
    return {k: v.detach().numpy().astype(np.float32) for k, v in W.items()}, hist


# --- servidor ------------------------------------------------------------------------


class Servidor:
    """Lee el servicio y carga por ``/vivo/corrector``; la clave se lee como la leen
    las herramientas ``vivo_engine`` y no se escribe ni se imprime."""

    def __init__(self, url: str, mapa: list[tuple[str, str]],
                 clave: str | None = None) -> None:
        from vivo.controlador import Cliente

        if clave is None:
            import vivo_engine

            clave = vivo_engine.clave()
        self.cli = Cliente(url, "VLLM_API_KEY", mapa)
        self.cli._clave = clave

    def servicio(self) -> dict:
        """El bloque ``corrector`` de ``/vivo/estado``: ``{"ranura", "version",
        "archivo"}`` de lo que esta en servicio (ranura 0 = g = 0)."""
        return servicio_de(self.cli.estado(), self.cli.al_host)

    def cargar(self, ranura: int, version: int, archivo: pathlib.Path,
               sha: str, prueba: dict) -> None:
        self.cli._pedido("POST", "/vivo/corrector", {
            "ranura": ranura, "version": version,
            "archivo": self.cli.al_servidor(str(archivo)), "sha256": sha,
            "prueba": prueba})
        self.cli._pedido("POST", "/vivo/corrector", {"usar": ranura})

    def descartar(self, prueba: dict, version: int) -> None:
        self.cli._pedido("POST", "/vivo/corrector",
                         {"descartado": {**prueba, "version": version}})


def servicio_de(estado: dict, al_host=str) -> dict:
    """De ``/vivo/estado``: ``corrector = {"usar": ranura en servicio, "ranuras":
    {ranura: {"version", "archivo"}}}`` (las ranuras como dict con claves texto o
    numero, o lista con su campo ``ranura``)."""
    c = estado.get("corrector")
    if not isinstance(c, dict) or "usar" not in c:
        raise RuntimeError("/vivo/estado sin el bloque corrector (o sin usar)")
    ranura = int(c["usar"])
    # topes del arranque del engine: oculta maxima y E maximo (0 = sin estado)
    topes = {"oculta_max": c.get("oculta_max"),
             "estado_max": int(c.get("estado_max") or 0)}
    if ranura == 0:
        return {"ranura": 0, "version": 0, "archivo": None, **topes}
    rs = c.get("ranuras") or {}
    if isinstance(rs, list):
        rs = {int(x["ranura"]): x for x in rs}
    info = rs.get(ranura) or rs.get(str(ranura))
    if not info or "version" not in info:
        raise RuntimeError(f"/vivo/estado: ranura {ranura} en servicio sin version")
    arch = info.get("archivo")
    return {"ranura": ranura, "version": int(info["version"]),
            "archivo": al_host(arch) if arch else None, **topes}


def codigo_de(e: Exception) -> str:
    m = re.search(r"HTTP (\d+)", str(e))
    return m.group(1) if m else type(e).__name__


# tolerancia del control: la g capturada viaja en f16 (eps 2^-10 relativo)
TOL_ABS, TOL_REL = 1e-3, 2e-3


def control_g(capturada: np.ndarray, calculada: np.ndarray) -> tuple[float, int]:
    """(diferencia maxima, cuantas fuera de la tolerancia de f16)."""
    if capturada.size == 0:
        return 0.0, 0
    d = np.abs(capturada.astype(np.float32) - calculada)
    fuera = d > TOL_ABS + TOL_REL * np.abs(calculada)
    return float(d.max()), int(fuera.sum())


# --- ciclo ---------------------------------------------------------------------------


class Ciclo:
    def __init__(self, a, salida: pathlib.Path, servidor: Servidor | None) -> None:
        self.a = a
        self.salida = salida
        self.servidor = servidor
        # punto de partida del entrenamiento: se arma con los primeros fragmentos
        # (formato 2 si traen h y hay E > 0: el del engine o ``--estado``)
        self.cand: dict | None = None
        self.E: int | None = None
        self.estado_max = a.estado
        self.sin_h = 0                         # fragmentos dejados por no traer h
        self.serv: dict | None = None          # pesos en servicio (None = g = 0)
        self.ranura_serv = 0
        self.version_serv = 0
        self.version = 0                       # la ultima escrita y en servicio
        self.filas: list[dict] = []
        self.n = 0
        self.historia: list[dict] = []
        if servidor is not None:
            self.sincronizar()

    def sincronizar(self) -> None:
        """Toma del engine la ranura y la version en servicio; si la version no es
        la que se tiene en memoria, lee sus pesos del archivo que informa."""
        s = self.servidor.servicio()
        om = s.get("oculta_max")
        if om is not None and self.a.oculta > int(om):
            raise SystemExit(f"--oculta {self.a.oculta}: el engine admite hasta {om}")
        self.estado_max = (min(self.a.estado, s["estado_max"]) if self.a.estado
                           else s["estado_max"])
        if s["version"] != self.version_serv or s["ranura"] == 0:
            if s["ranura"] == 0:
                self.serv = None
            else:
                if not s["archivo"]:
                    raise RuntimeError(f"version {s['version']} en servicio sin "
                                       "archivo: no se puede recalcular su g")
                self.serv = FMT.leer_pesos(
                    pathlib.Path(s["archivo"]).read_bytes())["pesos"]
        self.ranura_serv, self.version_serv = s["ranura"], s["version"]
        self.version = max(self.version, self.version_serv)

    def agregar(self, frs: list[dict]) -> int:
        if frs and self.E is None:
            # el formato se decide con los primeros fragmentos: formato 2 si traen h
            # y hay E > 0
            con_h = all(FMT.CAMPO_H in f for f in frs)
            self.E = int(self.estado_max) if con_h and self.estado_max else 0
            H = frs[0][FMT.CAMPO_H].shape[-1] if self.E else 0
            self.cand = inicial(self.a.semilla, self.a.oculta, self.E, H)
            _fila(f"formato {2 if self.E else 1}: oculta {self.a.oculta}"
                  + (f", estado E {self.E} sobre H {H}" if self.E else ""))
        if self.E:
            antes = len(frs)
            frs = [f for f in frs if FMT.CAMPO_H in f]
            self.sin_h += antes - len(frs)
        else:
            frs = [{k: v for k, v in f.items() if k != FMT.CAMPO_H} for f in frs]
        nuevas = sum(len(f["meta"]) for f in frs)
        self.filas.extend(frs)
        self.n += nuevas
        # ventana: se tiran los fragmentos mas viejos que sobran
        while len(self.filas) > 1 and self.n - len(self.filas[0]["meta"]) \
                >= self.a.ventana:
            self.n -= len(self.filas.pop(0)["meta"])
        return nuevas

    def correr(self, nuevas: int) -> dict:
        a = self.a
        t0 = time.time()
        r: dict = {"ciclo": len(self.historia) + 1, "filas_nuevas": int(nuevas),
                   "filas_ventana": int(self.n)}
        pos = posiciones(juntar(self.filas))
        M = len(pos["p"])
        ent, ap = apartar(pos, a.apartar) if M else (np.zeros(0, bool),) * 2
        r.update({"verificadas": int(M), "entrenar": int(ent.sum()),
                  "apartadas": int(ap.sum()),
                  "pedidos_apartados": int(len(np.unique(pos["pedido"][ap])))})
        if ent.sum() < a.minimo or ap.sum() < a.minimo:
            r["entrenado"] = False
            r["decision"] = "pocas posiciones"
            return self._fin(r, t0)
        if self.servidor is not None:
            # lo servido se compara con lo que el engine tiene ahora
            try:
                self.sincronizar()
            except (RuntimeError, OSError) as e:
                r["entrenado"] = False
                r["decision"] = f"estado ilegible: {codigo_de(e)}"
                return self._fin(r, t0)
        Pe, Pa = _tomar(pos, ent), _tomar(pos, ap)
        nuevo, hist = entrenar(self.cand, Pe, a.pasos, a.lote, a.lr, a.G,
                               a.semilla + len(self.historia))
        self.cand = nuevo
        r["entrenado"] = True
        r["perdida_cada_100"] = hist
        g_new = g_de(nuevo, Pa["z"], a.G, Pa.get("h"))
        g_srv = g_de(self.serv, Pa["z"], a.G, Pa.get("h"))
        a_new, a_srv = aceptacion(Pa, g_new), aceptacion(Pa, g_srv)
        dif = dif_pareada(a_new, a_srv, Pa["pedido"])
        r["aceptacion_nueva"] = float(a_new.mean())
        r["aceptacion_servida"] = float(a_srv.mean())
        r["suma_nueva"], r["suma_servida"] = float(a_new.sum()), float(a_srv.sum())
        r["dif"] = dif
        # control: la g capturada en las filas servidas con la version vigente
        ctl = Pa["version"] == self.version_serv
        r["control_n"] = int(ctl.sum())
        r["control_max"], r["control_fuera"] = control_g(Pa["g_serv"][ctl],
                                                         g_srv[ctl])
        mejora = dif["ic95"] is not None and dif["ic95"][0] > a.margen
        # la medicion previa, tambien para el engine (Prometheus); margen: el extremo
        # inferior del IC95 de la diferencia (lo que decide la carga; un numero)
        prueba = {"nueva": r["aceptacion_nueva"], "anterior": r["aceptacion_servida"],
                  "filas": int(ap.sum()),
                  "margen": None if dif["ic95"] is None else float(dif["ic95"][0])}
        cargar = self.servidor is not None and not a.sin_cargar
        if not mejora:
            r["decision"] = "descartado"
            if cargar:
                try:
                    self.servidor.descartar(prueba, self.version + 1)
                except (RuntimeError, OSError) as e:
                    r["decision"] += f" (aviso al engine fallido: {codigo_de(e)})"
            return self._fin(r, t0)
        if self.servidor is None:
            # fuera de linea: lo que mejora pasa a ser lo servido de la simulacion
            self.version += 1
            self.serv, self.version_serv = nuevo, self.version
            r["archivo"] = str(self._escribir(nuevo, self.version)[0])
            r["decision"] = "mejora (simulado: pasa a servido)"
            return self._fin(r, t0)
        if not cargar:
            r["decision"] = "mejora (sin cargar)"
            return self._fin(r, t0)
        try:
            self.sincronizar()
        except (RuntimeError, OSError) as e:
            r["decision"] = f"carga fallida: estado {codigo_de(e)}"
            return self._fin(r, t0)
        version = self.version + 1
        ranura = 2 if self.ranura_serv == 1 else 1
        ruta, sha = self._escribir(nuevo, version)
        r["archivo"] = str(ruta)
        try:
            self.servidor.cargar(ranura, version, ruta, sha, prueba)
        except (RuntimeError, OSError) as e:
            r["decision"] = f"carga fallida: {codigo_de(e)} (ranura {ranura})"
            return self._fin(r, t0)
        self.version = self.version_serv = version
        self.serv, self.ranura_serv = nuevo, ranura
        r["decision"] = f"cargado en la ranura {ranura}"
        return self._fin(r, t0)

    def _escribir(self, pesos: dict, version: int) -> tuple[pathlib.Path, str]:
        ruta = self.salida / "pesos" / f"v{version:06d}.safetensors"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        return ruta, FMT.escribir_pesos(ruta, pesos, version)

    def _fin(self, r: dict, t0: float) -> dict:
        r["version"] = self.version_serv
        r["segundos"] = round(time.time() - t0, 1)
        self.historia.append(r)
        d = r.get("dif") or {}
        ic = d.get("ic95")
        _fila(
            f"ciclo {r['ciclo']}: filas nuevas {r['filas_nuevas']} (ventana "
            f"{r['filas_ventana']}); posiciones verificadas {r['verificadas']} "
            f"(entrenar {r['entrenar']}, apartadas {r['apartadas']} de "
            f"{r['pedidos_apartados']} pedidos); entrenamiento "
            f"{'si' if r.get('entrenado') else 'no'}"
            + (f"; aceptacion esperada nueva {r['aceptacion_nueva']:.4f} "
               f"({r['suma_nueva']:.1f} de {r['apartadas']}) servida "
               f"{r['aceptacion_servida']:.4f} ({r['suma_servida']:.1f} de "
               f"{r['apartadas']}); dif {d.get('dif'):+.4f} "
               f"[{ic[0]:+.4f}, {ic[1]:+.4f}] ({d.get('grupos')} pedidos); "
               f"control g dif max {r['control_max']:.2e} (fuera de f16 "
               f"{r['control_fuera']} de "
               f"{r['control_n']})"
               if r.get("entrenado") and ic else "")
            + f"; {r['decision']}; version en servicio {r['version']}"
            f" ({r['segundos']} s)")
        (self.salida / "ciclos.json").write_text(json.dumps(
            self.historia, indent=1, ensure_ascii=False, default=float))
        return r


def raiz_en_vivo(base: pathlib.Path) -> pathlib.Path:
    """El arranque mas reciente bajo ``base``."""
    hijos = sorted(d for d in base.iterdir() if d.is_dir()) if base.is_dir() else []
    if not hijos:
        raise SystemExit(f"{base}: sin arranques de la captura liviana")
    return hijos[-1]


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fragmentos", default="",
                    help="modo fuera de linea: carpeta con fragmentos ya escritos")
    ap.add_argument("--raiz", default="",
                    help="raiz de la captura en vivo (por defecto el arranque mas "
                         "reciente de datos/t/borrador_vivo/corrector_vivo)")
    ap.add_argument("--salida", default="",
                    help="carpeta de pesos y ciclos.json (por defecto "
                         "datos/t/borrador_vivo/corrector_vivo_entrenos/<sello>)")
    ap.add_argument("--minutos", type=float, default=30.0)
    ap.add_argument("--espera", type=float, default=10.0,
                    help="segundos entre revisiones de fragmentos nuevos")
    ap.add_argument("--cada", type=int, default=4000,
                    help="filas nuevas para entrenar un ciclo")
    ap.add_argument("--ventana", type=int, default=200_000)
    ap.add_argument("--apartar", type=float, default=0.2)
    ap.add_argument("--minimo", type=int, default=200,
                    help="posiciones minimas para entrenar y para comparar")
    ap.add_argument("--margen", type=float, default=0.0)
    ap.add_argument("--pasos", type=int, default=300)
    ap.add_argument("--lote", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--G", type=float, default=G_DEFECTO)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--sin-cargar", action="store_true")
    ap.add_argument("--servidor", default=os.environ.get("VLLM_Q4_VIVO_URL",
                                                         "http://127.0.0.1:8360"))
    ap.add_argument("--ruta-servidor", action="append", default=[],
                    help="HOST=CONTENEDOR: prefijo de rutas (por defecto iguales)")
    ap.add_argument("--oculta", type=int, default=FMT.OCULTA,
                    help="unidades de la capa oculta (hasta la oculta maxima del "
                         "engine)")
    ap.add_argument("--estado", type=int, default=0,
                    help="E del formato 2 (r_j = relu(A h_j + a)); 0: el estado_max "
                         "del engine en vivo, formato 1 fuera de linea")
    ap.add_argument("--hilos", type=int, default=4,
                    help="hilos de CPU (numpy y torch); no competir con el engine")
    ap.add_argument("--prioridad", type=int, default=10,
                    help="nice del proceso (mas alto = menos prioridad)")
    return ap.parse_args(argv)


def main(argv=None) -> list[dict]:
    a = argumentos(argv)
    import torch

    torch.set_num_threads(a.hilos)
    if a.prioridad:
        os.nice(a.prioridad)
    import candado_gpu

    datos = candado_gpu.datos()
    sello = time.strftime("%Y%m%d-%H%M%S")
    salida = pathlib.Path(a.salida) if a.salida else (
        datos / "t" / "borrador_vivo" / "corrector_vivo_entrenos" / sello)
    salida.mkdir(parents=True, exist_ok=True)
    if a.fragmentos:
        lector = Lector(pathlib.Path(a.fragmentos))
        ciclo = Ciclo(a, salida, None)
        _fila(f"fuera de linea: {a.fragmentos}; salida {salida}")
        while True:
            frs = lector.nuevos(tope=a.cada)
            if not frs:
                break
            ciclo.correr(ciclo.agregar(frs))
        _fila(f"fin: {len(ciclo.historia)} ciclos; fragmentos salteados "
              f"{lector.salteados}; sin h {ciclo.sin_h}; version "
              f"{ciclo.version_serv}")
        return ciclo.historia
    raiz = pathlib.Path(a.raiz) if a.raiz else raiz_en_vivo(
        datos / "t" / "borrador_vivo" / "corrector_vivo")
    mapa = [tuple(x.split("=", 1)) for x in a.ruta_servidor]
    servidor = Servidor(a.servidor, mapa)
    lector = Lector(raiz)
    ciclo = Ciclo(a, salida, servidor)
    _fila(f"en vivo: {raiz}; salida {salida}; {a.minutos} min; "
          f"{'sin cargar' if a.sin_cargar else 'carga lo que mejora'}")
    fin = time.time() + 60 * a.minutos
    pendientes = 0
    while time.time() < fin:
        frs = lector.nuevos()
        pendientes += ciclo.agregar(frs) if frs else 0
        if pendientes >= a.cada:
            ciclo.correr(pendientes)
            pendientes = 0
            continue
        time.sleep(min(a.espera, max(0.0, fin - time.time())))
    _fila(f"fin: {len(ciclo.historia)} ciclos; fragmentos salteados "
          f"{lector.salteados}; sin h {ciclo.sin_h}; version en servicio "
          f"{ciclo.version_serv}")
    return ciclo.historia


if __name__ == "__main__":
    main()
