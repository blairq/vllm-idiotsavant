"""Entrenador en vivo de la capa correctora del borrador (DFlash2-plus).

La capa empieza en cero (``w2`` = 0, ``b2`` = 0, ``W1`` al azar chico: g = 0, el
borrador de siempre) y se entrena de cero con lo que el engine va capturando. No
carga nada fuera de linea.

Ciclo:

1. lee los fragmentos cerrados nuevos de la captura liviana
   (``datos/t/borrador_vivo/corrector_vivo/<arranque>/NNNNNN/``); un fragmento que
   desaparece (rotacion) o no se puede leer se saltea;
2. con las ultimas ``--ventana`` filas arma las posiciones verificadas (j < ns, con
   la p del Qwen4 registrada) y aparta por pedido los mas recientes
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

import numpy as np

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
    claves = ["meta", *FMT.CAMPOS]
    d = {k: np.concatenate([f[k] for f in frs]) for k in claves}
    d["orden"] = np.concatenate([f["_numero"] * 100_000 + np.arange(len(f["meta"]))
                                 for f in frs])
    return d


def posiciones(d: dict) -> dict:
    """Las posiciones verificadas (j < ns, temperatura > 0, alguna p registrada),
    con todo lo que la reproduccion necesita, aplanadas a [M, ...]."""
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
        & np.isfinite(lp).any(-1)
    r, j = np.nonzero(ok)
    # p por candidato: primera aparicion de cada id; NaN y -inf -> 0
    c = cand[r, j]
    prim = np.ones(c.shape, bool)
    for i in range(1, K):
        prim[:, i] = (c[:, i:i + 1] != c[:, :i]).all(-1)
    p = np.where(prim, np.nan_to_num(np.exp(lp[r, j]), nan=0.0), 0.0)
    mp = B.minp_efectivo(m["min_p"], m["minp_mult"])
    return {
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


def g_de(pesos: dict | None, z: np.ndarray, G: float) -> np.ndarray:
    """g servida (recortada): 0 sin pesos."""
    if pesos is None:
        return np.zeros(z.shape[:-1], np.float32)
    return np.clip(FMT.g(pesos, z), -G, G).astype(np.float32)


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
    if ranura == 0:
        return {"ranura": 0, "version": 0, "archivo": None}
    rs = c.get("ranuras") or {}
    if isinstance(rs, list):
        rs = {int(x["ranura"]): x for x in rs}
    info = rs.get(ranura) or rs.get(str(ranura))
    if not info or "version" not in info:
        raise RuntimeError(f"/vivo/estado: ranura {ranura} en servicio sin version")
    arch = info.get("archivo")
    return {"ranura": ranura, "version": int(info["version"]),
            "archivo": al_host(arch) if arch else None}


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
        self.cand = FMT.cero(a.semilla)        # punto de partida del entrenamiento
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
        g_new = g_de(nuevo, Pa["z"], a.G)
        g_srv = g_de(self.serv, Pa["z"], a.G)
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
        # la medicion previa, tambien para el engine (Prometheus)
        prueba = {"nueva": r["aceptacion_nueva"], "anterior": r["aceptacion_servida"],
                  "filas": int(ap.sum()), "margen": dif["ic95"]}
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
    ap.add_argument("--hilos", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> list[dict]:
    a = argumentos(argv)
    if a.hilos:
        import torch

        torch.set_num_threads(a.hilos)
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
              f"{lector.salteados}; version {ciclo.version_serv}")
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
          f"{lector.salteados}; version en servicio {ciclo.version_serv}")
    return ciclo.historia


if __name__ == "__main__":
    main()
