"""Entrenador en vivo de la capa correctora del borrador (DFlash2-plus).

Al arrancar parte de la capa en servicio (lee su archivo); sin capa en servicio o
con ``--desde-cero``, de cero (``w2`` = 0, ``b2`` = 0, ``W1`` al azar chico: g = 0,
el borrador de siempre). Se entrena con lo que el engine va capturando; no carga
nada fuera de linea.

Ciclo:

1. lee los fragmentos cerrados nuevos de la captura liviana del arranque en curso
   (la carpeta que publica ``corrector.captura.carpeta`` en ``/vivo/estado``; se
   espera a que aparezca); un fragmento que desaparece (rotacion) o no se puede leer
   se saltea. Las posiciones se arman una vez por fragmento y se guardan;
2. con las ultimas ``--ventana`` filas junta las posiciones verificadas del grupo
   vivo (j < min(ns, nb), con la p del Qwen4 registrada; -inf = p 0) de pedidos con
   identificador (las de pedido -1 se dejan y se cuentan) y aparta por pedido los
   mas recientes (``--apartar``) para comparar; sin capa en servicio (la primera
   carga, estimacion provisional) el final de cada pedido si asi
   quedarian menos de ``--min-pedidos`` pedidos o mas del 40 % de la ventana;
3. entrena con la aceptacion esperada sum_k min(p_k, q_k), reproduciendo el orden
   del servicio: ``s' = s + tau_j T clip(g, -G, G)`` (g antes de penalizaciones; G
   el tope de la fila o el del engine), penalizaciones (repeticion multiplicativa,
   frecuencia, presencia; la cuenta suma lo que el recorrido ya eligio antes de j),
   filtros (min_p por j, top_k, top_p sobre s'/T) y q = softmax(s'' / (T tau_j));
   parte de la capa en servicio (de cero sin capa en servicio); ``--filtro-gradiente``
   y ``--tope-gradiente`` entrenan las gemelas GF y GT (al engine va G0) con los
   mismos lotes (fila ``ciclo N gemelas``).
   Con verificacion por bloque, sum_k min(p, q)
   es una aproximacion de la aceptacion real;
4. compara en lo apartado la aceptacion esperada de los pesos nuevos contra la de
   los que estan en servicio (recalculada con sus pesos; la g capturada se usa de
   control: tiene que coincidir con la tolerancia de f16); diferencia apareada por
   pedido con IC95. Pedidos consecutivos de una sesion comparten contenido: el IC
   por pedido queda angosto;
5. si mejora (el extremo inferior del IC sobre ``--margen``) escribe el archivo con
   la version siguiente a todas las que el engine conoce (ranuras e historia; >= 1)
   y lo carga en servicio con una sola orden (``POST /vivo/corrector`` con ``usar``);
   si la carga falla, lo servido y la version no cambian; si no mejora, lo descarta
   (los pesos entrenados siguen siendo el punto de partida del proximo ciclo);
6. una fila por ciclo.

``--ciclos doble`` (por defecto ``cada``, lo de arriba): el primer ciclo cuando las
posiciones verificadas leidas desde el arranque llegan a ``--ciclos-primero``
(50.000) y despues cuando se duplican respecto del ultimo ciclo que entreno; la
ventana es todo el arranque (sin ``--ventana``) con un tope de ``--ciclos-memoria``
MB (2048): pasado el tope se tiran los fragmentos mas viejos. Fila ``ciclo N
ventana`` (umbral, proximo, memoria y lo tirado). El resto del ciclo es el mismo.

Formato 2: si los fragmentos traen ``h`` (el estado del DFlash2) y el engine informa
``estado_max`` > 0 (o ``--estado`` fuera de linea), la capa lleva r_j = relu(A h_j +
a), ``A`` al azar chica y la ultima capa en cero al arrancar. ``--crecer``: con al
menos ``--crecer-min`` posiciones verificadas en la ventana entrena aparte una capa
de ``--crecer-oculta`` unidades (hasta la oculta maxima del engine) y la carga solo
si le gana a la servida en la misma comparacion y supera a la chica. Corre con
``--hilos`` (4) y ``--prioridad`` (nice 10) para no competir con el engine.

En vivo, al empezar cada vuelta (antes de leer fragmentos) pide al engine ``volcar``
sin espera: lo perdido en un ``docker stop`` queda acotado a una vuelta (``--espera``)
y lee datos mas frescos; con SIGTERM/SIGINT, un ultimo ``volcar`` con espera y tiempo
corto antes de salir. Un engine caido o con error no corta el ciclo (sale en su
fila). ``--sin-volcar`` lo apaga.

Modo fuera de linea (``--fragmentos DIR``): el mismo ciclo sobre fragmentos ya
escritos, de a ``--cada`` filas, sin servidor (lo que mejora pasa a ser el
servido de la simulacion); no pide nada al engine. ``--sin-cargar``: en vivo, solo
entrena y compara.

Uso (por el panel): ``lanzar_q4.py herramienta vivo_corrector_vivo --fondo --
[--minutos 30] [--cada 4000] [--ventana 30000] [--sin-cargar]`` o ``--
--fragmentos DIR``.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import os
import pathlib
import re
import signal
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
from vivo.reproducir import _t975, dif_pareada  # noqa: E402

# indices de ``tramo`` en la captura (``vllm/idiotsavant/vivo/opciones.TRAMOS``)
TRAMOS = ("pensamiento", "respuesta", "herramienta")
MARGEN_VIVO = 0.002
# ``--mezcla auto``: el termino de -sum p log q suma esta fraccion del empuje
# (norma del gradiente) de la aceptacion, medida en la ventana cada ciclo
MEZCLA_FRACCION = 0.1
# apartar pedidos enteros no puede llevarse mas que esta fraccion de la ventana
APARTAR_MAX = 0.4
# ``--ciclos doble``: el primer entrenamiento (posiciones verificadas leidas desde el
# arranque) y el tope de lo guardado (17-12: ~0,5 KB por posicion, 2 GB son ~4
# millones; cada ciclo arma ademas una copia junta de la ventana)
CICLOS_PRIMERO = 50_000
CICLOS_MEMORIA_MB = 2048.0

RAIZ_REPO = pathlib.Path(__file__).resolve().parents[4]


def _cargar_formato():
    """El modulo compartido con el engine (unico lugar del import). Se carga por
    ruta para no arrastrar el paquete ``vllm`` entero."""
    ruta = RAIZ_REPO / "vllm" / "idiotsavant" / "vivo" / "corrector_formato.py"
    if not ruta.is_file():
        vspec = importlib.util.find_spec("vllm")
        if vspec and vspec.submodule_search_locations:
            ruta = pathlib.Path(vspec.submodule_search_locations[0]) / "idiotsavant" / "vivo" / "corrector_formato.py"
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
# regla de tamano medida en c3 (16-12): la oculta 256 le gana a la 16 recien entre
# ~37 mil y ~89 mil posiciones verificadas de entrenamiento
CRECER_MIN = 90_000
ERRORES = (RuntimeError, OSError, ValueError)
# ``--minutos 0``: minutos sin respuesta del engine (al arrancar, o con el volcado de
# cada vuelta fallando seguido) para darlo por bajado y terminar
CAIDO_MIN = 3.0
# ``volcar`` del modo en vivo: el de cada vuelta (sin espera) y el ultimo, al recibir
# SIGTERM/SIGINT (con espera); tiempos maximos del pedido HTTP
VOLCAR_TOPE_S = 10.0
VOLCAR_FINAL_S = 5.0


def _fila(texto: str) -> None:
    print(f"fila corrector_vivo {texto}", flush=True)


# --- datos ---------------------------------------------------------------------------


class Lector:
    """Lee los fragmentos cerrados nuevos de una raiz, una sola vez cada uno."""

    def __init__(self, raiz: pathlib.Path, x_otra_version: bool = False) -> None:
        self.raiz = pathlib.Path(raiz)
        self.vistos: set[str] = set()
        self.salteados = 0
        self.otra_version = 0      # de esos, por senales de otra version
        # solo para medir lo que no usa las senales (``--filtro``); nunca al entrenar
        self.x_otra_version = x_otra_version

    def nuevos(self, tope: int | None = None) -> list[dict]:
        out = []
        for d in FMT.fragmentos(self.raiz):
            if d.name in self.vistos:
                continue
            try:
                fr = FMT.leer_fragmento(d, self.x_otra_version)
            except FMT.SenalesDeOtraVersion as e:
                # capturado con otra version de las senales: no se lee ni se
                # convierte (la fila sale con el primero)
                self.vistos.add(d.name)
                self.salteados += 1
                self.otra_version += 1
                if self.otra_version == 1:
                    _fila(f"fragmento salteado: {e}")
                continue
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


def _texto_volcado(v: dict | None) -> str:
    """La parte de la fila del ciclo con los ``volcar`` pedidos desde el anterior."""
    if not v:
        return ""
    t = f"; volcado pedido {v.get('ok', 0) + v.get('error', 0)} veces"
    if v.get("error"):
        t += (f" ({v['error']} sin respuesta del engine, el ultimo "
              f"{v['ultimo_error']}: el ciclo sigue con lo que hay en disco)")
    return t


def juntar(frs: list[dict]) -> dict:
    """Los fragmentos en un solo juego de arreglos; ``h`` solo si todos lo traen."""
    claves = ["meta", *FMT.CAMPOS]
    if frs and all(FMT.CAMPO_H in f for f in frs):
        claves.append(FMT.CAMPO_H)
    if frs and all(k in f for f in frs for k in FMT.CAMPOS_ARBOL):
        claves += list(FMT.CAMPOS_ARBOL)
        if all(FMT.CAMPO_IDX_CADENA in f for f in frs):
            claves.append(FMT.CAMPO_IDX_CADENA)
    d = {k: np.concatenate([f[k] for f in frs]) for k in claves}
    d["orden"] = np.concatenate([f["_numero"] * 100_000 + np.arange(len(f["meta"]))
                                 for f in frs])
    return d


def origenes(d: dict) -> dict[str, int]:
    """Con el arbol (``FMT.CAMPOS_ARBOL``): las posiciones del grupo vivo por origen.
    ``bono``: la posicion siguiente a la hoja aceptada (verificada, ya en el camino
    de la fila); ``fuera``: hojas verificadas no aceptadas con el padre aceptado (su
    posicion siguiente, fuera de camino: no se usan); ``sin_padre``:
    hojas con el padre no aceptado (no se usan, como la cola)."""
    if "hoja_origen" not in d:
        return {}
    m = d["meta"]
    vivo = (m["grupo"] == GRUPO_VIVO)[:, None]
    ho = d["hoja_origen"]
    return {"cadena": int((FMT.verificadas(m) & vivo
                           & (d["origen"] == FMT.ORIGEN_CADENA)).sum()),
            "bono": int((FMT.verificadas(m) & vivo
                         & (d["origen"] == FMT.ORIGEN_BONO)).sum()),
            "fuera": int((vivo & (ho == FMT.HOJA_FUERA)).sum()),
            "sin_padre": int((vivo & (ho == FMT.HOJA_SIN_PADRE)).sum()),
            "cierre": int((vivo & (ho == FMT.HOJA_CIERRE)).sum()),
            "sin_correspondencia": int((vivo & (ho == FMT.HOJA_SIN_CORRESPONDENCIA))
                                       .sum())}


# ``origen`` de las posiciones armadas (``posiciones``): los FMT.ORIGEN_*
ORIGENES_POS = (("cadena", FMT.ORIGEN_CADENA), ("bono", FMT.ORIGEN_BONO))


def por_origen(pos: dict, ap: np.ndarray, a_antes: np.ndarray | None = None,
               a_despues: np.ndarray | None = None,
               nombres: tuple[str, str] = ("servida", "nueva")) -> dict:
    """Por origen de la posicion: posiciones (T > 0, las que se usan), apartadas y,
    con las aceptaciones de lo apartado, la esperada de cada una con su nombre
    (``nombres``: servida y nueva; cruda y servida en la fila de la cruda)."""
    og = np.asarray(pos.get("origen", np.zeros(0, np.uint8)))
    oa = og[ap] if len(og) else og
    out = {}
    for nom, v in ORIGENES_POS:
        s = oa == v
        x = {"posiciones": int((og == v).sum()), "apartadas": int(s.sum())}
        if a_antes is not None and s.any():
            x[nombres[0]] = float(a_antes[s].mean())
            x[nombres[1]] = float(a_despues[s].mean())
        out[nom] = x
    return out


def _texto_por_origen(po: dict) -> str:
    partes = []
    for nom, x in po.items():
        t = f"{nom} {x['posiciones']}/{x['apartadas']}"
        if "servida" in x:
            t += f" {x['servida']:.4f} -> {x['nueva']:.4f}"
        partes.append(t)
    return ("; por origen con T > 0 (posiciones/apartadas, aceptacion esperada "
            "servida -> nueva): " + ", ".join(partes))


def _texto_cruda(c: dict) -> str:
    """Cruda (g = 0, la capa en cero) contra la version en servicio en lo apartado."""
    d = c["dif"]
    ic = d.get("ic95")
    t = (f"; cruda (g = 0) -> servida en lo apartado {c['cruda']:.4f} -> "
         f"{c['servida']:.4f}, dif "
         + (f"{d['dif']:+.4f} [{ic[0]:+.4f}, {ic[1]:+.4f}] ({d.get('grupos')} "
            "pedidos)" if ic else "sin intervalo"))
    po = c.get("por_origen") or {}
    partes = [f"{n} {x['cruda']:.4f} -> {x['servida']:.4f}" for n, x in po.items()
              if "cruda" in x]
    return t + (" (por origen: " + ", ".join(partes) + ")" if partes else "")


def _texto_hojas(h: dict) -> str:
    """Las hojas por la regla del residuo desde el arranque (``hojas_residuo``)."""
    partes = []
    for v in sorted({k[0] for k in h}):
        for cambio, nom in ((True, "cambiando el orden"), (False, "sin cambiarlo")):
            c = h.get((v, cambio))
            if not c or not c["n"]:
                continue
            n = c["n"]
            partes.append(
                f"version {v} {nom}: {n} evaluadas, aceptadas {c['aceptadas']} "
                f"(control: suma de la probabilidad de la hoja servida "
                f"{c['prob']:.1f}), esperada con la hoja servida "
                f"{c['servida'] / n:.4f}, con la cruda {c['cruda'] / n:.4f}")
        c = h.get((v, "unica"))
        if c and c["n"]:
            partes.append(
                f"version {v} deterministas (un solo candidato): {c['n']} evaluadas, "
                f"aceptadas {c['aceptadas']} (esperadas r(x2) {c['prob']:.1f})")
    salt = sum(c["saltadas"] for k, c in h.items() if k[1] is None)
    return ("por la regla del residuo (T > 0, mismo corte y mismo r; desde el "
            "arranque): " + "; ".join(partes) + f"; saltadas {salt}")


def posiciones(d: dict, G: float = G_DEFECTO, cola: int = 0) -> tuple[dict, int]:
    """(posiciones, dejadas por pedido -1). Las posiciones verificadas del grupo vivo
    (j < min(ns, nb), temperatura > 0, la p registrada: no todas NaN; -inf es p 0)
    de pedidos con identificador, con lo que la reproduccion necesita, aplanadas a
    [M, ...]:
    las senales ``x`` en f16 (``z_base`` arma la entrada) y, con el campo ``h``,
    sus bits bf16. ``G``: el recorte de g (el de la fila si la captura lo trae).
    ``cola`` > 0: en lugar de las verificadas, las posiciones r + 1 .. r + cola
    despues del rechazo (con ``d``, la distancia al rechazo)."""
    m = d["meta"]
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
    lp = d["lp"]
    # verificadas contra una propuesta (j < min(ns, nb)); las 16 NaN, de defensa
    vista = FMT.verificadas(m)
    if cola:
        # la cola: r + 1 .. r + cola (r = ns - 1, el rechazo), sin pasar de nb; la p
        # del Qwen4 ahi esta condicionada al prefijo del borrador
        jj = np.arange(P)[None, :]
        ns_ = m["ns"].astype(np.int64)[:, None]
        vista = (jj >= ns_) & (jj < ns_ + cola) \
            & (jj < np.minimum(m["nb"].astype(np.int64), P)[:, None])
        if "origen" in d:
            # con la hoja aceptada la cola de la fila es de la cadena, no del camino
            vista &= ~(d["origen"] == FMT.ORIGEN_BONO).any(1)[:, None]
    base = vista & (m["temp"][:, None] > 0) \
        & ~np.isnan(lp).all(-1) & (m["grupo"] == GRUPO_VIVO)[:, None]
    con_pedido = (m["pedido"] >= 0)[:, None]
    sin_pedido = int((base & ~con_pedido).sum())
    r, j = np.nonzero(base & con_pedido)
    # p por candidato: primera aparicion de cada id; NaN y -inf -> 0
    c = cand[r, j]
    prim = np.ones(c.shape, bool)
    for i in range(1, K):
        prim[:, i] = (c[:, i:i + 1] != c[:, :i]).all(-1)
    with np.errstate(over="ignore"):
        p = np.where(prim, np.nan_to_num(np.exp(lp[r, j].astype(np.float64)),
                                         nan=0.0), 0.0)
    mp = B.minp_efectivo(m["min_p"], m["minp_mult"])
    # el tope de la fila (si la captura lo trae y es valido; 0 = sin dato)
    tope = np.full(len(r), G, np.float32)
    if "tope" in (m.dtype.names or ()):
        t_ = m["tope"][r].astype(np.float32)
        tope = np.where(np.isfinite(t_) & (t_ > 0), t_, tope)
    extra = {"h": d[FMT.CAMPO_H][r, j]} if FMT.CAMPO_H in d else {}
    return {
        **extra,
        "x": d["x"][r, j], "s": d["s"][r, j].astype(np.float32),
        "cand": c.astype(np.int32),
        "g_serv": d["g"][r, j],
        "n": np.minimum(n[r, j], np.iinfo(np.int16).max).astype(np.int16),
        "flag": flag[r, j], "p": p.astype(np.float32),
        "temp": m["temp"][r].astype(np.float32),
        "tau": m["tau"][r, j].astype(np.float32),
        "rep": m["rep"][r], "frec": m["frec"][r], "pres": m["pres"][r],
        "min_p": mp[r, j], "top_k": m["top_k"][r], "top_p": m["top_p"][r],
        "min_p_ped": m["min_p"][r].astype(np.float32),
        "pedido": m["pedido"][r].astype(np.int64), "orden": d["orden"][r],
        "fila": r.astype(np.int64),
        "ns": m["ns"][r],
        "version": m["version"][r], "j": j.astype(np.uint8),
        "tramo": m["tramo"][r, j], "G": tope,
        # FMT.ORIGEN_* de la posicion (sin el arbol, todas de la cadena)
        "origen": (d["origen"][r, j] if "origen" in d
                   else np.full(len(r), FMT.ORIGEN_CADENA)).astype(np.uint8),
        **({"d": (j - (m["ns"][r].astype(np.int64) - 1)).astype(np.uint8)} if cola
           else {}),
    }, sin_pedido


def concatenar(lista: list[dict]) -> dict:
    claves = set.intersection(*(set(p) for p in lista)) if lista else set()
    return {k: np.concatenate([p[k] for p in lista]) for k in claves}


def bytes_de(pos: dict) -> int:
    return int(sum(v.nbytes for v in pos.values()))


def z_base(pos: dict) -> np.ndarray:
    """z [M, 16, ENTRADA] (senales, tramo y j uno-calientes) en float32; con
    ``pos["xn"]`` (solo fuera de linea, ``--nuevas``) esas columnas van al final."""
    M = len(pos["x"])
    z = FMT.entrada(pos["x"], np.broadcast_to(pos["tramo"][:, None], (M, K)),
                    np.broadcast_to(pos["j"][:, None], (M, K)))
    if "xn" in pos:
        z = np.concatenate([z, np.asarray(pos["xn"], np.float32)], -1)
    return z


def h_de(pos: dict) -> np.ndarray | None:
    return FMT.h_float32(pos["h"]) if "h" in pos else None


def _tomar(pos: dict, sel) -> dict:
    return {k: v[sel] for k, v in pos.items()}


def apartar_modo(pos: dict, frac: float, min_pedidos: int = 0,
                 con_servida: bool = False) -> str:
    """"pedidos enteros" o "final de cada pedido": este ultimo solo sin capa en
    servicio (``con_servida`` False: la primera carga, estimacion provisional) y
    cuando apartar pedidos enteros daria menos de ``min_pedidos`` pedidos
    (round(frac * n)) o se llevaria mas de ``APARTAR_MAX`` de las posiciones de la
    ventana. Con capa en servicio, siempre pedidos enteros."""
    if con_servida:
        return "pedidos enteros"
    u = np.unique(pos["pedido"])
    if min_pedidos and int(round(frac * len(u))) < min_pedidos:
        return "final de cada pedido"
    _, ap = _apartar_pedidos(pos, frac)
    if len(ap) and ap.mean() > APARTAR_MAX:
        return "final de cada pedido"
    return "pedidos enteros"


def _apartar_pedidos(pos: dict, frac: float) -> tuple[np.ndarray, np.ndarray]:
    ped = pos["pedido"]
    u, inv = np.unique(ped, return_inverse=True)
    if len(u) < 2:
        return np.zeros(len(ped), bool), np.ones(len(ped), bool)
    ultimo = np.zeros(len(u), np.int64)
    np.maximum.at(ultimo, inv, pos["orden"])
    k = max(1, int(round(frac * len(u))))
    recientes = set(u[np.argsort(ultimo)[-k:]].tolist())
    ap = np.isin(ped, list(recientes))
    return ~ap, ap


def apartar(pos: dict, frac: float, min_pedidos: int = 0, con_servida: bool = False
            ) -> tuple[np.ndarray, np.ndarray]:
    """(entrenar, apartadas): los pedidos mas recientes (por su ultima fila) van
    apartados, al menos uno; el resto a entrenar. En el modo «final de cada
    pedido» (``apartar_modo``), en cambio, el final de cada pedido: sus ultimas
    round(frac * filas) filas (por orden de captura; una fila no se parte)."""
    ped = pos["pedido"]
    u, inv = np.unique(ped, return_inverse=True)
    if apartar_modo(pos, frac, min_pedidos, con_servida) == "final de cada pedido":
        ap = np.zeros(len(ped), bool)
        for i in range(len(u)):
            m_ = inv == i
            filas = np.unique(pos["orden"][m_])
            k = int(round(frac * len(filas)))
            if k:
                ap |= m_ & (pos["orden"] > filas[-k - 1] if k < len(filas)
                            else m_)
        return ~ap, ap
    return _apartar_pedidos(pos, frac)


# --- pesos ---------------------------------------------------------------------------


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


def ampliar(pesos: dict, E: int, H: int, semilla: int) -> dict[str, np.ndarray]:
    """Una capa de formato 1 como formato 2 con la misma g: las columnas de r de
    ``W1`` en cero, ``A`` al azar chica y ``a`` en cero."""
    w = {k: np.array(v, np.float32) for k, v in pesos.items()}
    ini = inicial(semilla, FMT.oculta_de(w), E, H)
    w["W1"] = np.concatenate([w["W1"], np.zeros((w["W1"].shape[0], E), np.float32)],
                             1)
    w["A"], w["a"] = ini["A"], ini["a"]
    return w


def desde_servida(serv: dict | None, E: int, H: int, semilla: int
                  ) -> tuple[dict | None, str]:
    """(punto de partida desde la capa en servicio, motivo); None si no sirve."""
    if serv is None:
        return None, "sin capa en servicio"
    e_s, H_s = FMT.estado_de(serv)
    if not E and e_s:
        return None, "la servida tiene estado y la captura no trae h"
    if E and not e_s:
        return ampliar(serv, E, H, semilla), "la servida ampliada al formato 2"
    if E and (e_s, H_s) != (E, H):
        return None, f"la servida tiene E {e_s} H {H_s}; van E {E} H {H}"
    return {k: np.array(v, np.float32) for k, v in serv.items()}, "la servida"


# --- termino cruzado (``--cruzado r``, solo fuera de linea) --------------------------
# Correccion de bajo rango del termino estado x token del selector del borrador:
# ds(j, k) = (P e_k) . (Q h_j), con e_k = successor_codebook[cand_k] (256, el mismo
# codebook que usa el selector del engine, indexado con los ids globales de
# ``cand``) y h_j el estado del borrador; se suma a g antes del recorte.
CODEBOOK = None          # torch bf16 [vocab, 256], ``cargar_codebook``
CRUZADO_PARTE = 4096


def cargar_codebook(dir_borrador: str | pathlib.Path):
    """``candidate_selector.successor_codebook`` del ``model.safetensors`` del
    borrador (tal cual: bf16 [vocab, 256])."""
    global CODEBOOK
    from safetensors import safe_open

    ruta = pathlib.Path(dir_borrador) / "model.safetensors"
    with safe_open(str(ruta), framework="pt") as f:
        CODEBOOK = f.get_tensor("candidate_selector.successor_codebook")
    return CODEBOOK


def con_cruzado(pesos: dict, r: int, H: int, semilla: int,
                escala: float = 0.1, se: float = 1.0) -> dict[str, np.ndarray]:
    """Suma P [r, d] al azar chica y Q [r, H] en cero (ds = 0: arranca igual); con
    ``se`` (normalizar), P chica sobre e_k / se."""
    d = int(CODEBOOK.shape[1])
    rng = np.random.default_rng(semilla + 2)
    w = dict(pesos)
    w["P"] = (rng.standard_normal((r, d)) * escala / np.sqrt(d) / se).astype(
        np.float32)
    w["Q"] = np.zeros((r, H), np.float32)
    return w


def ds_torch(P, Q, cand, h, se: float = 1.0, sh: float = 1.0):
    """ds [M, 16] (torch): ``cand`` [M, 16] ids, ``h`` [M, H] float32; ``se`` y
    ``sh`` dividen e_k y h (``--cruzado-normalizar``; 1: tal cual)."""
    import torch

    e = CODEBOOK[cand.to(torch.int64)].float()                  # [M, 16, d]
    if se != 1.0:
        e = e / se
    if sh != 1.0:
        h = h / sh
    return ((e @ P.T) * (h @ Q.T)[:, None, :]).sum(-1)


def escala_e() -> float:
    """RMS por elemento del ``successor_codebook`` entero."""
    import torch

    return float(torch.cat([CODEBOOK[i:i + 65536].float().pow(2).sum()[None]
                            for i in range(0, CODEBOOK.shape[0], 65536)]).sum()
                 .div(CODEBOOK.numel()).sqrt())


def escala_h(pos: dict, n: int = 8192, semilla: int = 0) -> float:
    """RMS por elemento de h en hasta ``n`` posiciones al azar."""
    M = len(pos["s"])
    sel = np.random.default_rng(semilla).choice(M, min(n, M), replace=False)
    h = FMT.h_float32(pos["h"][np.sort(sel)]).astype(np.float64)
    return float(np.sqrt((h ** 2).mean()))


def ds_de(pesos: dict, pos: dict) -> np.ndarray:
    """ds [M, 16] en float32, por partes."""
    import torch

    M = len(pos["s"])
    out = np.zeros((M, K), np.float32)
    P, Q = torch.from_numpy(pesos["P"]), torch.from_numpy(pesos["Q"])
    with torch.no_grad():
        for i in range(0, M, CRUZADO_PARTE):
            sl = slice(i, i + CRUZADO_PARTE)
            out[sl] = ds_torch(P, Q, torch.from_numpy(pos["cand"][sl]),
                               torch.from_numpy(FMT.h_float32(pos["h"][sl]))).numpy()
    return out


# --- reproduccion del servicio (numpy) -----------------------------------------------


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


def g_de(pesos: dict | None, pos: dict) -> np.ndarray:
    """g servida (recortada con el G de cada fila): 0 sin pesos."""
    M = len(pos["s"])
    if pesos is None:
        return np.zeros((M, K), np.float32)
    g = FMT.g(pesos, z_de(pesos, z_base(pos), h_de(pos)))
    if "Q" in pesos:
        g = g + ds_de(pesos, pos)
    G = pos["G"][:, None]
    return np.clip(g, -G, G).astype(np.float32)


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


def _por_token(cand: np.ndarray, x: np.ndarray) -> np.ndarray:
    """[K]: en la primera aparicion de cada token, la suma de ``x`` sobre sus
    repeticiones entre los candidatos; 0 en las repeticiones."""
    igual = cand[:, None] == cand[None, :]
    prim = ~np.tril(igual, -1).any(1)
    return np.where(prim, (igual * x[None, :]).sum(1), 0.0)


def regla_hoja(p_tau: float, p: np.ndarray, q_srv: np.ndarray, q_otra: np.ndarray,
               k1: int) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """La regla del residuo de la hoja en el nodo del corte (``residuo_q4``), con los
    candidatos ya por token (``_por_token``; el Qwen4 fuera de los 16 suma
    1 - sum p, el borrador no tiene masa ahi):
    r = max(p_tau p - q, 0) / Z con la q servida; la hoja sale de q' = q sin el token
    de la cadena k1, renormalizada; se acepta x2 con min(1, r(x2) / q'(x2)), asi que
    la aceptacion esperada es sum_x min(q'(x), r(x)). Devuelve (esperada con la q'
    servida, esperada con la q' de ``q_otra``, r, q' servida); None si el paso no
    la evalua (Z = 0 o q(k1) = 1, como ``activa``)."""
    res = np.maximum(p_tau * p - q_srv, 0.0)
    Z = res.sum() + p_tau * max(1.0 - float(p.sum()), 0.0)
    if Z <= 0 or q_srv[k1] >= 1:
        return None
    r = res / Z
    out = []
    for q in (q_srv, q_otra):
        q1 = q[k1]
        if q1 >= 1:
            out.append((0.0, np.zeros_like(q)))
            continue
        qp = q.copy()
        qp[k1] = 0.0
        qp /= 1.0 - q1
        out.append((float(np.minimum(qp, r).sum()), qp))
    return out[0][0], out[1][0], r, out[0][1]


HOJA_EVAL_UNICA = 2  # ``hoja_eval`` de una hoja determinista (``arbol_vivo``)


def hojas_residuo(d: dict, pos: dict) -> dict:
    """Por cada hoja evaluada (``hoja_eval``, temperatura > 0) de un fragmento: la
    regla del residuo con la p del Qwen4 de la fila del corte y la del camino (p_tau
    = prod min(p/q, 1) de la cadena aceptada, con la q servida) y la hoja que da la
    q servida contra la que daria la q cruda (g = 0), mismo corte y mismo r.
    Por (version, cambio): ``n``, ``aceptadas`` (observadas), ``prob`` (suma de
    min(1, r(x2) / q'(x2)) de la hoja servida: control contra ``aceptadas``),
    ``servida`` y ``cruda`` (sumas de las esperadas); ``cambio``: la capa cambio el
    orden de los dos primeros de la fila del nodo (como ``[Q4 VIVO ARBOL]``).
    ``saltadas``: sin el camino en ``pos`` o sin el indice de la cadena."""
    out: dict = collections.defaultdict(collections.Counter)
    if "hoja_eval" not in d or not len(pos.get("p", ())):
        return out
    rr, jj = np.nonzero(d["hoja_eval"] != 0)
    if not len(rr):
        return out
    mapa = np.full((len(d["meta"]), P), -1, np.int64)
    mapa[pos["fila"], pos["j"]] = np.arange(len(pos["p"]))
    q_s = np.exp(log_q(pos, pos["g_serv"].astype(np.float32)))
    q_0 = np.exp(log_q(pos, np.zeros_like(pos["s"])))
    icad = d.get(FMT.CAMPO_IDX_CADENA)
    for r_, j_ in zip(rr.tolist(), jj.tolist(), strict=True):
        us = mapa[r_, :j_ + 1]
        acept = int(d["hoja_origen"][r_, j_]) == FMT.HOJA_BONO
        k1 = (int(icad[r_, j_]) if acept and icad is not None
              else -1 if acept else int(d["idx"][r_, j_]))
        kh = int(d["hoja_idx"][r_, j_])
        v = int(d["meta"]["version"][r_])
        if (us < 0).any() or k1 < 0 or kh < 0:
            out[(v, None)]["saltadas"] += 1
            continue
        # p_tau: la cadena aceptada antes del corte
        log_tau = 0.0
        for i in range(j_):
            u = int(us[i])
            c = pos["cand"][u]
            igual = c == c[int(d["idx"][r_, i])]
            px, qx = float(pos["p"][u][igual].sum()), float(q_s[u][igual].sum())
            if px <= 0 or qx <= 0:
                log_tau = -np.inf
                break
            log_tau = min(log_tau + np.log(px) - np.log(qx), 0.0)
        u = int(us[j_])
        c = pos["cand"][u]
        prim1 = int(np.argmax(c == c[k1]))
        prim2 = int(np.argmax(c == c[kh]))
        if int(d["hoja_eval"][r_, j_]) == HOJA_EVAL_UNICA:
            # hoja determinista (un solo candidato vivo, DECISIONES 85): propuesta
            # delta(x2), se acepta con r(x2); la regla de q' no la conoce
            p_tau = float(np.exp(log_tau))
            pu, qu = _por_token(c, pos["p"][u]), _por_token(c, q_s[u])
            res = np.maximum(p_tau * pu - qu, 0.0)
            Z = res.sum() + p_tau * max(1.0 - float(pu.sum()), 0.0)
            cu = out[(v, "unica")]
            cu["n"] += 1
            cu["aceptadas"] += acept
            cu["prob"] += float(res[prim2] / Z) if Z > 0 else 0.0
            continue
        regla = regla_hoja(float(np.exp(log_tau)), _por_token(c, pos["p"][u]),
                           _por_token(c, q_s[u]), _por_token(c, q_0[u]), prim1)
        if regla is None:
            out[(v, None)]["saltadas"] += 1
            continue
        e_s, e_0, r, qp = regla
        esc = float(pos["tau"][u] * pos["temp"][u])
        corr = pos["s"][u] + esc * pos["g_serv"][u].astype(np.float32)
        cambio = bool((np.argsort(-corr, kind="stable")[:2]
                       != np.argsort(-pos["s"][u], kind="stable")[:2]).any())
        cu = out[(v, cambio)]
        cu["n"] += 1
        cu["aceptadas"] += acept
        cu["prob"] += min(1.0, float(r[prim2] / qp[prim2])) if qp[prim2] > 0 else 0.0
        cu["servida"] += e_s
        cu["cruda"] += e_0
    return out


# --- entrenamiento (torch) -----------------------------------------------------------


# Recorte que deja pasar la derivada hacia adentro (``--filtro-gradiente``): el
# valor es el de siempre; con g fuera del tope, la derivada pasa solo si el paso
# (en contra del gradiente) la acerca al tope.
_RECORTE = None


def _recorte(g, G, pasa: bool):
    import torch

    if not pasa:
        return torch.maximum(torch.minimum(g, G), -G)
    global _RECORTE
    if _RECORTE is None:
        class Recorte(torch.autograd.Function):
            @staticmethod
            def forward(ctx, g_, G_):
                ctx.save_for_backward(g_, G_)
                return torch.maximum(torch.minimum(g_, G_), -G_)

            @staticmethod
            def backward(ctx, d):
                g_, G_ = ctx.saved_tensors
                adentro = ((g_.abs() < G_) | ((g_ >= G_) & (d > 0))
                           | ((g_ <= -G_) & (d < 0)))
                return d * adentro, None

        _RECORTE = Recorte
    return _RECORTE.apply(g, G)


def margen_al_corte(x: np.ndarray, queda: np.ndarray) -> tuple[np.ndarray,
                                                               np.ndarray]:
    """(margen [M, 16], filas con algo filtrado [M]): x - corte en unidades de s/T,
    con el corte a mitad de camino entre el menor x que pasa los filtros y el
    mayor que no (min_p, top_k y top_p dejan pasar los de x mas alto)."""
    with np.errstate(invalid="ignore"):
        kmin = np.where(queda, x, np.inf).min(1)
        fmax = np.where(queda, -np.inf, x).max(1)
        hay = np.isfinite(fmax)
        corte = np.where(hay, (kmin + fmax) / 2, 0.0)
    return (x - corte[:, None]).astype(np.float32), hay


def ancho_filtro(pos: dict, pesos: dict | None, parte: int = 8192) -> dict:
    """El ancho de la relajacion del filtro, de la ventana: el desvio del margen al
    corte (``margen_al_corte``, en s/T) de los candidatos filtrados con p > 0, con
    la g de la partida."""
    ms = []
    for i in range(0, len(pos["p"]), parte):
        b = _tomar(pos, slice(i, i + parte))
        esc = (b["tau"] * b["temp"]).astype(np.float32)
        s1 = (b["s"] + esc[:, None] * g_de(pesos, b)).astype(np.float32)
        sp = B.penalizar(s1, b["flag"], b["n"], b["rep"], b["frec"], b["pres"])
        sf = B.filtrar(sp, b["temp"], b["top_k"], b["top_p"], b["min_p"])
        queda = np.isfinite(sf)
        m, hay = margen_al_corte(sp / b["temp"][:, None], queda)
        ms.append(m[~queda & hay[:, None] & (b["p"] > 0)])
    m = np.concatenate(ms) if ms else np.zeros(0, np.float32)
    ancho = float(m.std()) if len(m) > 1 else 0.0
    return {"ancho": ancho if ancho > 0 else 1.0, "n": int(len(m)),
            "medido": bool(ancho > 0),
            "p50": float(np.median(m)) if len(m) else None}


def r_fijo(pesos: dict, pos: dict, parte: int = 8192) -> np.ndarray:
    """``--estado-fijo``: r = relu(A h + a) [M, E] de todas las posiciones, una vez
    por ciclo."""
    out = [FMT.estado_r(pesos, FMT.h_float32(pos["h"][i:i + parte]))
           for i in range(0, len(pos["p"]), parte)]
    return (np.concatenate(out) if out else np.zeros((0, pesos["A"].shape[0]))
            ).astype(np.float32)


def _adelante(W: dict, b: dict, pliegue: dict, se: float, sh: float, op: dict,
              rb=None, t: dict | None = None):
    """(aceptacion [B], -sum_k p log q sin filtrar [B] o None, peso [B] o None):
    el mismo orden que ``log_q``. ``op``: ``ancho`` (None: solo la mascara dura),
    ``tope_pasa``, ``mezcla``; ``rb``: r fijo del lote (``--estado-fijo``)."""
    import torch

    def marca(clave, t0):
        if t is not None:
            t[clave] = t.get(clave, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    t0 = time.perf_counter()
    z = torch.from_numpy(z_base(b))
    hb = None
    if "Q" in W or ("A" in W and rb is None):
        hb = torch.from_numpy(h_de(b))
    t0 = marca("convertir", t0)
    if rb is not None:
        r = torch.from_numpy(rb)
        z = torch.cat([z, r[:, None, :].expand(-1, z.shape[1], -1)], -1)
    elif "A" in W:
        hA = hb / pliegue["A"] if pliegue.get("A", 1.0) != 1.0 else hb
        r = torch.relu(hA @ W["A"].T + W["a"])
        z = torch.cat([z, r[:, None, :].expand(-1, z.shape[1], -1)], -1)
    h = torch.relu(z @ W["W1"].T + W["b1"])
    G = torch.from_numpy(b["G"])[:, None]
    g = h @ W["w2"] + W["b2"][0]
    if "Q" in W:
        g = g + ds_torch(W["P"], W["Q"], torch.from_numpy(b["cand"]), hb, se, sh)
    g = _recorte(g, G, op.get("tope_pasa", False))
    temp = torch.from_numpy(b["temp"].astype(np.float32))[:, None]
    esc = torch.from_numpy((b["tau"] * b["temp"]).astype(np.float32))[:, None]
    s1 = torch.from_numpy(b["s"]) + esc * g
    rep = torch.from_numpy(b["rep"].astype(np.float32))[:, None]
    fl = torch.from_numpy(b["flag"]) & (rep != 1.0)
    sp = torch.where(fl, torch.where(s1 > 0, s1 / rep, s1 * rep), s1)
    nn_ = torch.from_numpy(b["n"].astype(np.float32))
    sp = sp - torch.from_numpy(b["frec"].astype(np.float32))[:, None] * nn_ \
        - torch.from_numpy(b["pres"].astype(np.float32))[:, None] * (nn_ > 0)
    t0 = marca("ida", t0)
    with torch.no_grad():
        sf = B.filtrar(sp.numpy(), b["temp"], b["top_k"], b["top_p"], b["min_p"])
    queda = np.isfinite(sf)
    t0 = marca("filtro", t0)
    vivo = torch.from_numpy(queda)
    q = torch.softmax(torch.where(vivo, sp / esc, torch.tensor(-float("inf"))), -1)
    if op.get("ancho") is not None:
        # la derivada de una mascara blanda (sigmoide del margen al corte, en
        # s/T); el valor sigue siendo el de la mascara dura, igual al engine
        m, hay = margen_al_corte((sp / temp).detach().numpy(), queda)
        x = sp / temp
        corte = x.detach() - torch.from_numpy(m)
        blanda = torch.where(torch.from_numpy(hay)[:, None],
                             torch.nn.functional.logsigmoid((x - corte) / op["ancho"]),
                             torch.zeros_like(x))
        qb = torch.softmax(sp / esc + blanda, -1)
        q = q.detach() + (qb - qb.detach())
    pt = torch.from_numpy(b["p"])
    acep = torch.minimum(pt, q).sum(-1)
    ce = None
    if op.get("mezcla"):
        ce = -(pt * torch.log_softmax(sp / esc, -1)).sum(-1)
    marca("ida", t0)
    return acep, ce, (torch.from_numpy(b["peso"]) if "peso" in b else None)


def _perdida(acep, ce, wb, mezcla: float):
    if wb is None:
        val = -acep.mean() + (mezcla * ce.mean() if ce is not None else 0.0)
    else:
        den = wb.sum().clamp(min=1e-12)
        val = -(wb * acep).sum() / den
        if ce is not None:
            val = val + mezcla * (wb * ce).sum() / den
    return val


def _pesos_torch(pesos: dict, pos: dict, semilla: int, normalizar: bool,
                 normalizar_estado: bool, estado_fijo: bool):
    import torch

    se = sh = 1.0
    if normalizar and "Q" in pesos:
        se, sh = escala_e(), escala_h(pos, semilla=semilla)
    pliegue = {"P": se, "Q": sh}
    if normalizar_estado and "A" in pesos and not estado_fijo:
        # A se entrena sobre h / RMS(h): A' = A * RMS; se pliega al devolver
        pliegue["A"] = escala_h(pos, semilla=semilla)
    fijos = {"A", "a"} if estado_fijo and "A" in pesos else set()
    W = {k: torch.tensor(np.asarray(v, np.float32) * pliegue.get(k, 1.0),
                         requires_grad=True)
         for k, v in pesos.items() if k not in fijos}
    return W, pliegue, se, sh, fijos


def mezcla_auto(pesos: dict, pos: dict, lote: int, semilla: int,
                op: dict, fraccion: float = MEZCLA_FRACCION,
                normalizar_estado: bool = False, estado_fijo: bool = False,
                rf: np.ndarray | None = None) -> dict:
    """ALFA de ``--mezcla auto``, medido en la ventana con los pesos de partida: la
    norma del gradiente de -A y la de -sum p log q (sin filtrar) en un lote, y
    ALFA = ``fraccion`` * |grad A| / |grad CE| (el termino suma esa fraccion del
    empuje de la aceptacion)."""
    import torch

    W, pliegue, se, sh, _ = _pesos_torch(pesos, pos, semilla, False,
                                         normalizar_estado, estado_fijo)
    rng = np.random.default_rng(semilla + 99)
    M = len(pos["p"])
    idx = rng.integers(0, M, min(lote, M))
    b = _tomar(pos, idx)
    acep, ce, wb = _adelante(W, b, pliegue, se, sh, dict(op, mezcla=1.0),
                             None if rf is None else rf[idx])
    ps = list(W.values())
    ga = torch.autograd.grad(_perdida(acep, None, wb, 0.0), ps, retain_graph=True,
                             allow_unused=True)
    gc = torch.autograd.grad(_perdida(acep * 0, ce, wb, 1.0), ps, allow_unused=True)

    def norma(gs):
        return float(torch.sqrt(sum((x ** 2).sum() for x in gs if x is not None)))

    na, nc = norma(ga), norma(gc)
    return {"alfa": fraccion * na / nc if nc > 0 else 0.0, "grad_a": na,
            "grad_ce": nc, "fraccion": fraccion,
            "a": float(acep.mean()), "ce": float(ce.mean())}


def entrenar(pesos: dict, pos: dict, pasos: int, lote: int, lr: float,
             semilla: int, decaimiento_a: float = 0.0,
             decaimiento_cruzado: float = 0.0, lr_cruzado: float = 1.0,
             normalizar: bool = False, lr_estado: float = 1.0,
             normalizar_estado: bool = False, ancho: float | None = None,
             tope_pasa: bool = False, mezcla: float = 0.0,
             estado_fijo: bool = False, rf: np.ndarray | None = None,
             tiempos: dict | None = None) -> tuple[dict, list[float]]:
    """Adam sobre -sum_k min(p, q) con el mismo orden que ``log_q`` (la mascara de
    los filtros sale de los puntajes sin gradiente). ``decaimiento_a`` > 0: AdamW
    con ese decaimiento de pesos solo sobre la proyeccion del estado (A y a);
    ``decaimiento_cruzado`` > 0, lo mismo sobre P y Q del termino cruzado; el
    resto sin decaimiento. ``lr_cruzado``: factor del lr de P y Q. ``normalizar``:
    P y Q se entrenan sobre e_k / RMS(codebook) y h / RMS(h) y la escala se pliega
    al devolverlos (el termino es el mismo con las entradas crudas). ``lr_estado``:
    factor del lr de A y a; ``normalizar_estado``: A se entrena sobre h / RMS(h) y la
    escala se pliega al devolverla (r = relu(A h + a) sobre h crudo).

    ``ancho`` (``--filtro-gradiente``, en s/T) da la derivada de una mascara de los
    filtros blanda y ``tope_pasa`` (``--tope-gradiente``) deja pasar la derivada del
    recorte hacia
    adentro; el valor de q y de g no cambia. ``mezcla``: suma ``mezcla * (-sum_k p
    log q)`` con q sin filtrar (mismas posiciones y pesos). ``estado_fijo``: A y a
    no se entrenan; ``rf`` [M, E], r de todas las posiciones (``r_fijo``). Los
    lotes salen solo de ``semilla`` y del numero de posiciones (mismos indices con
    las mismas filas). ``tiempos``: suma los segundos por parte. Devuelve (pesos,
    perdida cada 100 pasos)."""
    import torch

    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    W, pliegue, se, sh, fijos = _pesos_torch(pesos, pos, semilla, normalizar,
                                             normalizar_estado, estado_fijo)
    if fijos and rf is None:
        rf = r_fijo(pesos, pos)
    grupos = [(("A", "a"), decaimiento_a), (("P", "Q"), decaimiento_cruzado)]
    grupos = [(ks, d) for ks, d in grupos
              if ks[0] in W and (d > 0 or (ks[0] == "P" and lr_cruzado != 1.0)
                                 or (ks[0] == "A" and lr_estado != 1.0))]
    if grupos:
        con = {k for ks, _ in grupos for k in ks}
        opt = torch.optim.AdamW(
            [{"params": [v for k, v in W.items() if k not in con],
              "weight_decay": 0.0}]
            + [{"params": [W[k] for k in ks], "weight_decay": d,
                "lr": lr * {"P": lr_cruzado, "A": lr_estado}[ks[0]]}
               for ks, d in grupos],
            lr=lr)
    else:
        opt = torch.optim.Adam(W.values(), lr=lr)
    op = {"ancho": ancho, "tope_pasa": tope_pasa, "mezcla": mezcla}
    M = len(pos["p"])
    hist, acum = [], 0.0
    t = tiempos if tiempos is not None else {}
    for paso in range(1, pasos + 1):
        t0 = time.perf_counter()
        idx = rng.integers(0, M, min(lote, M))
        b = _tomar(pos, idx)
        t["juntar"] = t.get("juntar", 0.0) + time.perf_counter() - t0
        acep, ce, wb = _adelante(W, b, pliegue, se, sh, op,
                                 None if rf is None else rf[idx], t)
        loss = _perdida(acep, ce, wb, mezcla)
        t0 = time.perf_counter()
        opt.zero_grad()
        loss.backward()
        t1 = time.perf_counter()
        opt.step()
        t2 = time.perf_counter()
        t["vuelta"] = t.get("vuelta", 0.0) + t1 - t0
        t["optimizador"] = t.get("optimizador", 0.0) + t2 - t1
        acum += float(loss.detach())
        if paso % 100 == 0:
            hist.append(round(acum / 100, 5))
            acum = 0.0
    out = {k: (v.detach().numpy() / pliegue.get(k, 1.0)).astype(np.float32)
           for k, v in W.items()}
    out.update({k: np.array(pesos[k], np.float32) for k in fijos})
    return {k: out[k] for k in pesos}, hist


def aceptacion_por_partes(pesos: dict | None, pos: dict,
                          parte: int = 8192) -> np.ndarray:
    """``aceptacion(pos, g_de(pesos, pos))`` por partes (con el estado, h en
    float32 de todo de una vez no entra comodo)."""
    M = len(pos["p"])
    out = [aceptacion(b, g_de(pesos, b)) for b in
           (_tomar(pos, slice(i, i + parte)) for i in range(0, M, parte))]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def iniciar_estado(pesos: dict, pos: dict, semilla: int, n: int = 20000) -> dict:
    """A y a desde las E primeras direcciones principales de h (medidas en ``pos``):
    A h + a = las E componentes de h centradas y divididas por su desvio (escala 1,
    media 0); en crudo, como siempre en el formato 2."""
    E = pesos["A"].shape[0]
    M = len(pos["s"])
    sel = np.sort(np.random.default_rng(semilla).choice(M, min(n, M), replace=False))
    pc = _pca(FMT.h_float32(pos["h"][sel]), E)
    A = (pc["V"] / pc["sd"]).T
    w = dict(pesos)
    w["A"] = A.astype(np.float32)
    w["a"] = (-A @ pc["mu"]).astype(np.float32)
    return w


def escalas_estado(pesos: dict, pos: dict, parte: int = 4096) -> dict:
    """Formato 2: RMS de A h + a, fraccion de r > 0 y de |g| en el tope."""
    M = len(pos["s"])
    s2 = act = tope = lado = 0.0
    for i in range(0, M, parte):
        b = _tomar(pos, slice(i, i + parte))
        pre = FMT.h_float32(b["h"]) @ pesos["A"].T + pesos["a"]
        s2 += float((pre.astype(np.float64) ** 2).sum())
        act += float((pre > 0).sum())
        g = FMT.g(pesos, z_de(pesos, z_base(b), h_de(b)))
        tope += float((np.abs(g) >= b["G"][:, None]).sum())
        Gb = b["G"][:, None]
        lado += float(((g >= Gb).all(1) | (g <= -Gb).all(1)).sum())
    E = pesos["A"].shape[0]
    n = max(M, 1)
    return {"rms_pre": float(np.sqrt(s2 / (n * E))), "activas": act / (n * E),
            "tope": tope / (n * K), "mismo_lado": lado / n}


def escalas(pesos: dict, pos: dict, ref: dict | None = None,
            parte: int = 4096) -> dict:
    """Fuera de linea, con el termino cruzado: norma media de h y de
    successor_codebook[cand], RMS de ds y fraccion de (posicion, candidato) con |g|
    en el tope G, sin el termino (solo el MLP de la misma capa) y con el; con
    ``ref``, la de esa capa."""
    import torch

    M = len(pos["s"])
    acc = dict.fromkeys(("nh", "ne", "ds2", "sin", "con", "ref"), 0.0)
    for i in range(0, M, parte):
        b = _tomar(pos, slice(i, i + parte))
        h = FMT.h_float32(b["h"])
        acc["nh"] += float(np.linalg.norm(h, axis=-1).sum())
        e = CODEBOOK[torch.from_numpy(b["cand"]).to(torch.int64)].float()
        acc["ne"] += float(e.norm(dim=-1).sum())
        ds = ds_de(pesos, b)
        acc["ds2"] += float((ds.astype(np.float64) ** 2).sum())
        G = b["G"][:, None]
        gm = FMT.g(pesos, z_de(pesos, z_base(b), h_de(b)))
        acc["sin"] += float((np.abs(gm) >= G).sum())
        acc["con"] += float((np.abs(gm + ds) >= G).sum())
        if ref is not None:
            gr = FMT.g(ref, z_de(ref, z_base(b), h_de(b)))
            acc["ref"] += float((np.abs(gr) >= G).sum())
    n = max(M, 1)
    return {"norma_h": acc["nh"] / n, "norma_e": acc["ne"] / (n * K),
            "rms_ds": float(np.sqrt(acc["ds2"] / (n * K))),
            "tope_sin": acc["sin"] / (n * K), "tope_con": acc["con"] / (n * K),
            "tope_ref": acc["ref"] / (n * K) if ref is not None else None}


def diagnostico(nuevo: dict, servida: dict | None, Pe: dict, Pa: dict,
                a_new: np.ndarray, a_srv: np.ndarray, ref: dict | None = None
                ) -> dict:
    """Fuera de linea: pesos entrenables; nueva contra servida por tramo en lo
    apartado (IC95 por pedido); aceptacion esperada en todo lo entrenado y en lo
    apartado (nueva y servida en los dos) y la brecha: la mejora en lo entrenado
    menos la mejora en lo apartado (sobreajuste si es grande). Con ``ref``
    (``--referencia``), la nueva contra esa capa en las mismas posiciones
    apartadas (IC95 por pedido)."""
    tr = np.asarray(Pa["tramo"])
    por_tramo = {}
    for i, n in enumerate(TRAMOS):
        m = tr == i
        por_tramo[n] = (dif_pareada(a_new[m], a_srv[m], Pa["pedido"][m])
                        | {"posiciones": int(m.sum())})
    e_new = aceptacion_por_partes(nuevo, Pe)
    e_srv = aceptacion_por_partes(servida, Pe)
    ent = {"nueva": float(e_new.mean()), "servida": float(e_srv.mean())}
    apa = {"nueva": float(a_new.mean()), "servida": float(a_srv.mean())}
    mej_e, mej_a = ent["nueva"] - ent["servida"], apa["nueva"] - apa["servida"]
    return {"pesos": int(sum(np.asarray(v).size for v in nuevo.values())),
            "por_tramo": por_tramo, "entrenado": ent, "apartado": apa,
            "mejora_entrenado": mej_e, "mejora_apartado": mej_a,
            "brecha": mej_e - mej_a} | ({} if ref is None else {
        "contra_referencia": dif_pareada(a_new, aceptacion_por_partes(
            ref, dict(Pa, G=Pa["G_captura"]) if "G_captura" in Pa else Pa),
                                         Pa["pedido"])
        | {"posiciones": int(len(a_new))}})


# --- servidor ------------------------------------------------------------------------


class Servidor:
    """Lee el servicio y carga por ``/vivo/corrector``; la clave se lee como la leen
    las herramientas ``vivo_engine`` y no se escribe ni se imprime."""

    def __init__(self, url: str, mapa: list[tuple[str, str]],
                 clave: str | None = None) -> None:
        from vivo.controlador import Cliente

        if clave is None:
            clave = os.environ.get("VLLM_API_KEY") or None
        if clave is None:
            import vivo_engine

            clave = vivo_engine.clave()
        self.cli = Cliente(url, "VLLM_API_KEY", mapa)
        self.cli._clave = clave

    def servicio(self) -> dict:
        """El bloque ``corrector`` de ``/vivo/estado`` (``servicio_de``)."""
        return servicio_de(self.cli.estado(), self.cli.al_host)

    def cargar(self, version: int, archivo: pathlib.Path, sha: str,
               prueba: dict, ranura: int) -> None:
        """Una sola orden: carga en la ranura libre y la pone en servicio."""
        self.cli._pedido("POST", "/vivo/corrector", {
            "ranura": ranura, "version": version,
            "archivo": self.cli.al_servidor(str(archivo)), "sha256": sha,
            "prueba": prueba, "usar": True})

    def informar(self, nuevas: int, cada: int) -> None:
        """El avance hacia el proximo ciclo (``vllm:q4_vivo_capa_avance``; queda en
        la API). Un engine sin la ruta o caido no corta el entrenador: el primer
        fallo deja una fila."""
        try:
            self.cli._pedido("POST", "/vivo/corrector",
                             {"entrenador": {"nuevas": int(nuevas), "cada": int(cada)}})
        except ERRORES as e:
            if not getattr(self, "_aviso_informe", False):
                self._aviso_informe = True
                _fila(f"avance: informe al engine fallido ({codigo_de(e)}); sigue")

    def volcar(self, esperar: bool, tope: float) -> dict:
        """``POST /vivo/corrector`` ``volcar`` con su propio tiempo maximo: sin
        ``esperar`` el engine cierra el bloque abierto y pide la escritura sin frenar
        el paso; con ``esperar``, la espera a que este en disco (al salir)."""
        viejo = self.cli.tope
        self.cli.tope = tope
        try:
            return self.cli._pedido("POST", "/vivo/corrector",
                                    {"accion": "volcar", "esperar": esperar})
        finally:
            self.cli.tope = viejo

    def descartar(self, prueba: dict, version: int) -> None:
        self.cli._pedido("POST", "/vivo/corrector",
                         {"descartado": {**prueba, "version": version}})


def servicio_de(estado: dict, al_host=str) -> dict:
    """De ``/vivo/estado``: ``corrector = {"usar", "ranuras": {ranura: {"version",
    "archivo"}}, "historia", "tope", "oculta_max", "estado_max", "captura":
    {"carpeta"}}`` (las ranuras como dict con claves texto o numero, o lista con su
    campo ``ranura``). Devuelve la ranura, version y archivo en servicio, los topes
    del arranque, el recorte ``tope``, la carpeta de la captura y ``version_max`` (la
    mayor version que el engine conoce, en ranuras e historia)."""
    c = estado.get("corrector")
    if not isinstance(c, dict) or "usar" not in c:
        raise RuntimeError("/vivo/estado sin el bloque corrector (o sin usar)")
    ranura = int(c["usar"])
    rs = c.get("ranuras") or {}
    if isinstance(rs, list):
        rs = {int(x["ranura"]): x for x in rs}
    versiones = [int(x.get("version") or 0) for x in rs.values()]
    versiones += [int(x.get("version") or 0) for x in c.get("historia") or ()
                  if isinstance(x, dict) and isinstance(x.get("version"), int)]
    cap = c.get("captura")
    carpeta = cap.get("carpeta") if isinstance(cap, dict) else None
    out = {"oculta_max": c.get("oculta_max"),
           "estado_max": int(c.get("estado_max") or 0),
           "tope": None if c.get("tope") is None else float(c["tope"]),
           "carpeta": al_host(carpeta) if carpeta else None,
           "version_max": max(versiones, default=0)}
    if ranura == 0:
        return {"ranura": 0, "version": 0, "archivo": None, **out}
    info = rs.get(ranura) or rs.get(str(ranura))
    if not info or "version" not in info:
        raise RuntimeError(f"/vivo/estado: ranura {ranura} en servicio sin version")
    arch = info.get("archivo")
    return {"ranura": ranura, "version": int(info["version"]),
            "archivo": al_host(arch) if arch else None, **out}


def codigo_de(e: Exception) -> str:
    m = re.search(r"HTTP (\d+)", str(e))
    return m.group(1) if m else type(e).__name__


# tolerancia del control: la g capturada viaja en f16 (eps 2^-10 relativo)
TOL_ABS, TOL_REL = 1e-3, 2e-3


def control_g(capturada: np.ndarray, calculada: np.ndarray,
              cota: np.ndarray | float = 0.0) -> tuple[float, int]:
    """(diferencia maxima, cuantas fuera de la tolerancia de f16 de la salida mas
    ``cota``, lo que puede mover g el redondeo f16 de la entrada: ``cota_entrada``)."""
    if capturada.size == 0:
        return 0.0, 0
    d = np.abs(capturada.astype(np.float32) - calculada)
    fuera = d > TOL_ABS + TOL_REL * np.abs(calculada) + cota
    return float(d.max()), int(fuera.sum())


def cota_entrada(pesos: dict | None, pos: dict) -> np.ndarray:
    """Cota de |g(x) - g(x16)| [M, 16]: el engine calcula g con las senales ``x`` en
    float32 y la captura las guarda en f16 (error <= 2^-11 relativo, 2^-24 en los
    subnormales; el relativo, sobre el valor ya redondeado, con un margen de
    2^-10). Con la ReLU 1-Lipschitz: |w2| . (|W1_x| . |x| 2^-11). El tramo, j y el
    estado h (bits bf16 del engine) entran exactos. 0 sin pesos."""
    M = len(pos["s"])
    if pesos is None:
        return np.zeros((M, K), np.float32)
    x = (np.abs(np.asarray(pos["x"], np.float32)) * (2.0 ** -11 * (1 + 2.0 ** -10))
         + 2.0 ** -24)                                             # [M, K, D]
    dz = x @ np.abs(pesos["W1"][:, :x.shape[-1]]).T                 # [M, K, O]
    return (dz @ np.abs(pesos["w2"])).astype(np.float32)


# --- ciclo ---------------------------------------------------------------------------


class Ciclo:
    def __init__(self, a, salida: pathlib.Path, servidor: Servidor | None) -> None:
        self.a = a
        self.salida = salida
        self.servidor = servidor
        # en vivo cada carga es un cambio de capa en el engine: por defecto pide
        # 0,2 puntos de mejora (extremo inferior del IC95)
        self.margen = (a.margen if a.margen is not None
                       else MARGEN_VIVO if servidor is not None else 0.0)
        # punto de partida del entrenamiento: se arma con los primeros fragmentos
        # (formato 2 si traen h y hay E > 0: el del engine o ``--estado``)
        self.cand: dict | None = None
        self.grande: dict | None = None        # ``--crecer``: la capa mayor aparte
        self.crecio = False
        self.E: int | None = None
        self.H = 0
        self.estado_max = a.estado
        self.oculta_max: int | None = None
        self.G = a.G
        self.carpeta: str | None = None
        self.sin_h = 0                         # fragmentos dejados por no traer h
        self.a_iniciada = False                # A y a ya iniciadas (o de la servida)
        self.sin_pedido = 0                    # posiciones dejadas por pedido -1
        # con el arbol: posiciones por origen (``origenes``)
        self.origenes: collections.Counter = collections.Counter()
        self.serv: dict | None = None          # pesos en servicio (None = g = 0)
        self.ranura_serv = 0
        self.version_serv = 0
        self.version_max = 0                   # la mayor version conocida
        self.bloques: list[tuple[int, dict]] = []   # (filas, posiciones) por fragmento
        self.colas: list[dict] = []        # ``--cola``: su cola por fragmento
        self.filas_cola: list[dict] = []   # y lo de cada fila para medir los pesos
        self.n = 0
        # ``--ciclos doble``: posiciones verificadas leidas desde el arranque, las
        # que habia en el ultimo entrenamiento y lo tirado por el tope de memoria
        self.verif_total = 0
        self.verif_ultimo = 0
        self.verif_intento = 0
        self.tirados: collections.Counter = collections.Counter()
        self.historia: list[dict] = []
        # pedidos de ``volcar`` desde el ciclo anterior (modo en vivo)
        self.volcado: collections.Counter = collections.Counter()
        self.volcado_error = ""
        self.t_inicio = time.time()            # para ``--cargar-desde``
        self.cargadas = 0                      # candidatas cargadas en este arranque
        # hojas evaluadas por la regla del residuo (``hojas_residuo``), por version
        # y por si la capa cambio el orden de los dos primeros: desde el arranque
        self.hojas: dict = collections.defaultdict(collections.Counter)
        # neto contra la version 0 (``neto_sumas``): por (version, tramo), {pedido:
        # [suma, posiciones]} de la esperada con la g capturada (en cero en la
        # version 0), desde el arranque
        self.netos: dict = collections.defaultdict(dict)
        # ``--referencia``: la capa contra la que el diagnostico da la diferencia
        self.ref = (FMT.leer_pesos(pathlib.Path(a.referencia).read_bytes())["pesos"]
                    if a.referencia and servidor is None else None)
        if servidor is not None:
            self.sincronizar()

    def sincronizar(self) -> None:
        """Toma del engine la ranura y la version en servicio, sus topes y la
        carpeta de la captura; si la version no es la que se tiene en memoria, lee
        sus pesos del archivo que informa."""
        s = self.servidor.servicio()
        om = s.get("oculta_max")
        if om is not None:
            self.oculta_max = int(om)
            for o in (self.a.oculta, self.a.crecer_oculta if self.a.crecer else 0):
                if o > self.oculta_max:
                    raise SystemExit(f"oculta {o}: el engine admite hasta {om}")
        self.estado_max = (min(self.a.estado, s["estado_max"]) if self.a.estado
                           else s["estado_max"])
        if s["tope"] is not None:
            self.G = s["tope"]
        self.carpeta = s["carpeta"] or self.carpeta
        if s["version"] != self.version_serv or s["ranura"] == 0:
            if s["ranura"] == 0:
                self.serv = None
                # el engine volvio a cero (orden ``cero``, ``usar`` 0 o vuelta por
                # error): la candidata que seguia a la servida arranca de cero
                if (self.ranura_serv != 0 and self.cand is not None
                        and not self.a.desde_cero):
                    self.a_iniciada = False
                    self.cand = inicial(self.a.semilla, self.a.oculta, self.E or 0,
                                        self.H)
                    _fila(f"el engine paso de la version {self.version_serv} a la "
                          "ranura 0: la candidata vuelve a empezar de cero y se "
                          "compara contra cero")
            else:
                if not s["archivo"]:
                    raise RuntimeError(f"version {s['version']} en servicio sin "
                                       "archivo: no se puede recalcular su g")
                self.serv = FMT.leer_pesos(
                    pathlib.Path(s["archivo"]).read_bytes())["pesos"]
        self.ranura_serv, self.version_serv = s["ranura"], s["version"]
        self.version_max = max(self.version_max, s["version_max"], s["version"])

    def _arrancar(self, frs: list[dict]) -> None:
        """Formato (2 si los primeros fragmentos traen h y hay E > 0) y punto de
        partida: la capa en servicio salvo ``--desde-cero``."""
        con_h = all(FMT.CAMPO_H in f for f in frs)
        self.E = int(self.estado_max) if con_h and self.estado_max else 0
        if self.a.cruzado and not con_h:
            raise SystemExit("--cruzado pide fragmentos con h")
        self.H = (frs[0][FMT.CAMPO_H].shape[-1] if self.E or self.a.cruzado
                  else 0)
        motivo = "--desde-cero"
        if not self.a.desde_cero:
            self.cand, motivo = desde_servida(self.serv, self.E, self.H,
                                              self.a.semilla)
        if self.cand is None:
            self.cand = inicial(self.a.semilla, self.a.oculta, self.E, self.H)
            desde = f"de cero ({motivo})"
        else:
            desde = f"desde la version {self.version_serv} ({motivo})"
        self.a_iniciada = motivo == "la servida"
        if self.a.cruzado:
            self.cand = con_cruzado(
                self.cand, self.a.cruzado, self.H, self.a.semilla,
                se=escala_e() if self.a.cruzado_normalizar else 1.0)
        _fila(f"formato {2 if self.E else 1}: oculta {FMT.oculta_de(self.cand)}"
              + (f", estado E {self.E} sobre H {self.H}" if self.E else "")
              + (f", cruzado r {self.a.cruzado} sobre H {self.H}" if self.a.cruzado
                 else "")
              + f"; {desde}")

    def agregar(self, frs: list[dict]) -> int:
        if frs and self.E is None:
            self._arrancar(frs)
        if self.E or self.a.cruzado:
            antes = len(frs)
            frs = [f for f in frs if FMT.CAMPO_H in f]
            self.sin_h += antes - len(frs)
        else:
            frs = [{k: v for k, v in f.items() if k != FMT.CAMPO_H} for f in frs]
        nuevas = 0
        for f in frs:
            jf = juntar([f])
            pos, sp = posiciones(jf, self.G)
            self._sumar_neto(pos)
            for k_, v_ in origenes(jf).items():
                self.origenes[k_] += v_
            for k_, c_ in hojas_residuo(jf, pos).items():
                self.hojas[k_].update(c_)
            if self.a.tope_forzado:
                # el G de la capa nueva; la referencia se evalua con el capturado
                pos["G_captura"] = pos["G"]
                pos["G"] = np.full_like(pos["G"], self.a.tope_forzado)
            if self.a.cola:
                # la cola (para entrenar) y lo justo por fila para medir sus pesos
                pc, _ = posiciones(jf, self.G, self.a.cola)
                if self.a.tope_forzado:
                    pc["G_captura"] = pc["G"]
                    pc["G"] = np.full_like(pc["G"], self.a.tope_forzado)
                self.colas.append(pc)
                self.filas_cola.append({k: jf[k] for k in FILAS_COLA})
            self.sin_pedido += sp
            self.bloques.append((len(f["meta"]), pos))
            self.n += len(f["meta"])
            self.verif_total += len(pos.get("p", ()))
            nuevas += len(f["meta"])
        if self.a.ciclos == "doble":
            # ventana: todo el arranque; pasado el tope se tiran los mas viejos
            tope = self.a.ciclos_memoria * 2 ** 20
            mem = sum(bytes_de(p) for _, p in self.bloques)
            while len(self.bloques) > 1 and mem > tope:
                filas, p = self.bloques[0]
                mem -= bytes_de(p)
                self.tirados.update(fragmentos=1, filas=filas,
                                    posiciones=len(p.get("p", ())))
                self._tirar_primero()
            return nuevas
        # ventana: se tiran los fragmentos mas viejos que sobran
        while len(self.bloques) > 1 and self.n - self.bloques[0][0] >= self.a.ventana:
            self._tirar_primero()
        return nuevas

    def _tirar_primero(self) -> None:
        self.n -= self.bloques.pop(0)[0]
        if self.a.cola:
            self.colas.pop(0)
            self.filas_cola.pop(0)

    def umbral(self) -> int:
        """``--ciclos doble``: posiciones verificadas leidas desde el arranque con
        las que toca el proximo entrenamiento."""
        return (2 * self.verif_ultimo if self.verif_ultimo
                else self.a.ciclos_primero)

    def toca(self, pendientes: int) -> bool:
        """Si toca correr un ciclo: ``pendientes`` filas nuevas >= ``--cada`` o, con
        ``--ciclos doble``, las posiciones verificadas llegaron al umbral."""
        if self.a.ciclos == "doble":
            # un ciclo que no entreno (pocas posiciones, estado ilegible) se repite
            # solo con posiciones nuevas
            return (self.verif_total >= self.umbral()
                    and self.verif_total > self.verif_intento)
        return pendientes >= self.a.cada

    def avance(self, pendientes: int) -> tuple[int, int]:
        """(hecho, meta) del avance hacia el proximo ciclo que se informa al
        engine: filas nuevas y ``--cada``, o, con ``--ciclos doble``, posiciones
        verificadas desde el arranque y el umbral."""
        if self.a.ciclos == "doble":
            return self.verif_total, self.umbral()
        return pendientes, self.a.cada

    def _sumar_neto(self, pos: dict) -> None:
        """Suma a ``netos`` las posiciones de un fragmento: la esperada con la g
        capturada (la de la version servida en ese paso; en cero en la version 0)."""
        M = len(pos.get("p", ()))
        if not M:
            return
        ver = np.asarray(pos["version"]).astype(np.int64)
        g = np.where((ver == 0)[:, None], np.float32(0.0),
                     pos["g_serv"].astype(np.float32))
        e = _por_partes(pos, g.astype(np.float32))
        tr = np.asarray(pos["tramo"]).astype(np.int64)
        for v in np.unique(ver):
            for t in np.unique(tr):
                m_ = (ver == v) & (tr == t)
                if not m_.any():
                    continue
                d = self.netos[(int(v), int(t))]
                for p_, (s_, n_) in sumas_por_pedido(e[m_], pos["pedido"][m_]).items():
                    x = d.setdefault(p_, [0.0, 0])
                    x[0] += s_
                    x[1] += n_

    def neto(self, v: int) -> dict[str, dict] | None:
        """Por tramo: la version ``v`` con su capa contra la version 0 sin capa
        (``neto_sumas``), con todo lo leido desde el arranque; None con v = 0."""
        if not v:
            return None
        return {t: neto_sumas(self.netos.get((v, i), {}), self.netos.get((0, i), {}))
                for i, t in enumerate(TRAMOS)}

    def _comparar(self, w: dict, Pa: dict, a_srv: np.ndarray) -> dict:
        a_w = aceptacion(Pa, g_de(w, Pa))
        return {"a": a_w, "dif": dif_pareada(a_w, a_srv, Pa["pedido"])}

    def correr(self, nuevas: int) -> dict:
        a = self.a
        t0 = time.time()
        r: dict = {"ciclo": len(self.historia) + 1, "filas_nuevas": int(nuevas),
                   "filas_ventana": int(self.n), "sin_pedido": self.sin_pedido}
        if a.ciclos == "doble":
            self.verif_intento = self.verif_total
            r["ciclos"] = {"verificadas_total": int(self.verif_total),
                           "umbral": int(self.umbral()),
                           "ultimo": int(self.verif_ultimo),
                           "tope_mb": float(a.ciclos_memoria),
                           "tirados": {k: int(self.tirados[k]) for k in
                                       ("fragmentos", "filas", "posiciones")}}
        if self.origenes:
            r["origenes"] = dict(self.origenes)
        if self.volcado:
            r["volcado"] = {**self.volcado, "ultimo_error": self.volcado_error}
            self.volcado, self.volcado_error = collections.Counter(), ""
        pos = concatenar([p for _, p in self.bloques])
        r["memoria_mb"] = round(sum(bytes_de(p) for _, p in self.bloques) / 2 ** 20, 1)
        M = len(pos.get("p", ()))
        tj = time.perf_counter()
        error_estado = None
        if self.servidor is not None and M:
            # lo servido se compara con lo que el engine tiene ahora (y decide el
            # apartado: con capa en servicio, siempre pedidos enteros)
            try:
                self.sincronizar()
            except ERRORES as e:
                error_estado = e
        con_servida = self.serv is not None
        ent, ap = (apartar(pos, a.apartar, a.min_pedidos, con_servida) if M
                   else (np.zeros(0, bool),) * 2)
        r["apartado_modo"] = (apartar_modo(pos, a.apartar, a.min_pedidos, con_servida)
                              if M else "pedidos enteros")
        # el final de cada pedido sobrestima (16-12: ~0,025 en la primera carga):
        # solo sin capa en servicio y la estimacion queda como provisional
        r["provisional"] = r["apartado_modo"] == "final de cada pedido"
        r["apartado_pc"] = float(ap.mean()) if M else 0.0
        r.update({"verificadas": int(M), "entrenar": int(ent.sum()),
                  "apartadas": int(ap.sum()),
                  "pedidos": int(len(np.unique(pos["pedido"]))) if M else 0,
                  "pedidos_apartados": int(len(np.unique(pos["pedido"][ap])))
                  if M else 0})
        if r.get("origenes"):
            r["por_origen"] = por_origen(pos, ap)
        tr = np.asarray(pos.get("tramo", np.zeros(0, np.int64)))
        r["por_tramo"] = {
            n: {"entrenar": int((ent & (tr == i)).sum()) if M else 0,
                "apartadas": int((ap & (tr == i)).sum()) if M else 0}
            for i, n in enumerate(TRAMOS)}
        if error_estado is not None:
            r["entrenado"] = False
            r["decision"] = f"estado ilegible: {codigo_de(error_estado)}"
            return self._fin(r, t0)
        if ent.sum() < a.minimo or ap.sum() < a.minimo:
            r["entrenado"] = False
            r["decision"] = "pocas posiciones"
            return self._fin(r, t0)
        if not a.seguir_candidata:
            # cada ciclo parte de la capa en servicio y, sin capa en servicio, de
            # cero (nunca de la candidata descartada)
            partida, motivo = (desde_servida(self.serv, self.E, self.H, a.semilla)
                               if self.serv is not None and not a.desde_cero
                               else (None, "sin capa en servicio"))
            if partida is None:
                partida = inicial(a.semilla, FMT.oculta_de(self.cand), self.E or 0,
                                  self.H)
                if a.cruzado:
                    partida = con_cruzado(
                        partida, a.cruzado, self.H, a.semilla,
                        se=escala_e() if a.cruzado_normalizar else 1.0)
            # A y a son de la servida solo si la servida los trae (una de formato
            # 1 ampliada trae A al azar)
            self.a_iniciada = motivo == "la servida"
            self.cand = partida
            r["partida"] = (f"version {self.version_serv}" if motivo == "la servida"
                            else f"cero ({motivo})")
        Pe, Pa = _tomar(pos, ent), _tomar(pos, ap)
        if a.estado_normalizar and "A" in self.cand and not self.a_iniciada:
            # A y a desde las direcciones principales de h en lo que se entrena
            self.cand = iniciar_estado(self.cand, Pe, a.semilla)
            self.a_iniciada = True
            r["estado_iniciado"] = True
        semilla = a.semilla + len(self.historia)
        datos = Pe
        gemelas: dict = {}
        if a.cola and self.colas:
            # la cola con los pesos medidos en las filas de entrenamiento
            fuera = np.isin(np.concatenate([f["orden"] for f in self.filas_cola]),
                            pos["orden"][ap])
            ped_ap = np.unique(pos["pedido"][ap])
            if r["apartado_modo"] == "pedidos enteros":
                fuera |= np.isin(np.concatenate([f["meta"]["pedido"]
                                                 for f in self.filas_cola]), ped_ap)
            w_cola, medida = pesos_cola(self.filas_cola, a.cola, fuera)
            cola_v = concatenar(self.colas)
            fuera_c = np.isin(cola_v["orden"], pos["orden"][ap])
            if r["apartado_modo"] == "pedidos enteros":
                fuera_c |= np.isin(cola_v["pedido"], ped_ap)
            Pc = _tomar(cola_v, ~fuera_c)
            wm = w_cola[np.asarray(Pc["tramo"], np.int64),
                        np.asarray(Pc["d"], np.int64) - 1]
            datos = con_cola(Pe, Pc, wm)
            r["cola"] = {"w": w_cola.tolist(), "usadas": int(len(Pc["p"])),
                         "usadas_d": [int((np.asarray(Pc["d"]) == d).sum())
                                      for d in range(1, a.cola + 1)],
                         "comparadas": medida["cola_comparadas"]}
        tiempos: dict = {"juntar": time.perf_counter() - tj}
        rf = None
        if a.estado_fijo and "A" in self.cand:
            t1 = time.perf_counter()
            rf = r_fijo(self.cand, datos)
            tiempos["convertir"] = time.perf_counter() - t1
        partida = self.cand
        mez = 0.0
        if a.mezcla is not None:
            # suelta, sin gemela: el mismo termino en todas las que se entrenan
            if a.mezcla == "auto":
                mz = mezcla_auto(partida, datos, a.lote, semilla, {},
                                 normalizar_estado=a.estado_normalizar,
                                 estado_fijo=a.estado_fijo, rf=rf)
            else:
                mz = {"alfa": float(a.mezcla), "fijo": True}
            r["mezcla"] = mz
            mez = mz["alfa"]
        ops: dict = {"G0": {"mezcla": mez}}
        if a.filtro_gradiente:
            # el ancho de la relajacion, de la ventana con la g de la partida
            an = ancho_filtro(Pe, partida)
            r["filtro_ancho"] = an
            ops["GF"] = {"ancho": an["ancho"], "mezcla": mez}
        if a.tope_gradiente:
            ops["GT"] = {"tope_pasa": True, "mezcla": mez}
        hists = {}
        for nom, op in ops.items():
            # las gemelas: mismo punto, mismos datos, pasos y semilla (mismos lotes)
            gemelas[nom], hists[nom] = entrenar(
                partida, datos, a.pasos, a.lote, a.lr, semilla, a.decaimiento_a,
                a.decaimiento_cruzado, a.lr_cruzado, a.cruzado_normalizar,
                a.lr_estado, a.estado_normalizar, ancho=op.get("ancho"),
                tope_pasa=op.get("tope_pasa", False), mezcla=op.get("mezcla", 0.0),
                estado_fijo=a.estado_fijo, rf=rf, tiempos=tiempos)
        va = "G0"
        nuevo, hist = gemelas[va], hists[va]
        r["va_al_engine"] = va
        r["tiempos"] = {k: round(v, 2) for k, v in tiempos.items()}
        self.cand = nuevo
        r["entrenado"] = True
        if a.ciclos == "doble":
            self.verif_ultimo = self.verif_total
        r["perdida_cada_100"] = hist
        g_srv = g_de(self.serv, Pa)
        a_srv = aceptacion(Pa, g_srv)
        if self.serv is not None:
            # lo que vale la version en servicio contra la capa en cero (g = 0) en
            # lo apartado, apareado por pedido
            a_cero = aceptacion(Pa, np.zeros_like(g_srv))
            r["cruda"] = {"cruda": float(a_cero.mean()), "servida": float(a_srv.mean()),
                          "dif": dif_pareada(a_srv, a_cero, Pa["pedido"]),
                          "por_origen": por_origen(pos, ap, a_cero, a_srv,
                                                   ("cruda", "servida"))
                          if r.get("origenes") else None}
        chica = self._comparar(nuevo, Pa, a_srv)
        a_new, dif = chica["a"], chica["dif"]
        r["aceptacion_nueva"] = float(a_new.mean())
        r["aceptacion_servida"] = float(a_srv.mean())
        r["suma_nueva"], r["suma_servida"] = float(a_new.sum()), float(a_srv.sum())
        r["dif"] = dif
        if r.get("origenes"):
            r["por_origen"] = por_origen(pos, ap, a_srv, a_new)
        if len(gemelas) > 1:
            r["gemelas"] = comparar_gemelas(gemelas, Pa)
        if self.servidor is None:
            # fuera de linea (comparar formatos y entrenamientos con las mismas filas
            # y el mismo apartado): por tramo, y lo entrenado contra lo apartado
            r["diagnostico"] = diagnostico(nuevo, self.serv, Pe, Pa, a_new, a_srv,
                                           self.ref)
        if "A" in nuevo:
            r["escalas_estado"] = escalas_estado(nuevo, Pa)
        if self.servidor is None and "Q" in nuevo:
            r["escalas"] = escalas(nuevo, Pa, self.ref)
        # control: la g capturada en las filas servidas con la version vigente
        ctl = Pa["version"] == self.version_serv
        r["control_n"] = int(ctl.sum())
        # la tolerancia suma lo que puede mover g el redondeo f16 de las senales
        # (``cota_entrada``); sin esa cota, el conteo queda como dato
        cota = cota_entrada(self.serv, Pa)[ctl]
        r["control_cota_max"] = float(cota.max()) if cota.size else 0.0
        _, r["control_fuera_sin_cota"] = control_g(Pa["g_serv"][ctl], g_srv[ctl])
        r["control_max"], r["control_fuera"] = control_g(Pa["g_serv"][ctl],
                                                         g_srv[ctl], cota)
        elegido, cual = nuevo, "chica"
        mejora = dif["ic95"] is not None and dif["ic95"][0] > self.margen
        if a.crecer and not self.crecio and a.crecer_min <= M:
            if self.grande is None:
                self.grande = inicial(a.semilla + 7, a.crecer_oculta, self.E, self.H)
            self.grande, _ = entrenar(self.grande, Pe, a.pasos, a.lote, a.lr, semilla,
                                      a.decaimiento_a, a.decaimiento_cruzado)
            gr = self._comparar(self.grande, Pa, a_srv)
            r["grande"] = {"oculta": a.crecer_oculta,
                           "aceptacion": float(gr["a"].mean()), "dif": gr["dif"]}
            gana = (gr["dif"]["ic95"] is not None
                    and gr["dif"]["ic95"][0] > self.margen)
            if gana and float(gr["a"].mean()) > float(a_new.mean()):
                elegido, cual, dif, a_new, mejora = (self.grande, "grande",
                                                     gr["dif"], gr["a"], True)
        r["elegida"] = cual
        # con pocos pedidos apartados el intervalo agrupado por pedido no es de
        # fiar (pocos grupos): no se carga
        pocos = r["pedidos_apartados"] < a.min_pedidos
        if pocos:
            mejora = False

        def finito(x):
            return None if x is None or not math.isfinite(x) else float(x)

        # la medicion previa, tambien para el engine (Prometheus): margen y superior,
        # los extremos del IC95 de la diferencia (margen decide la carga; un
        # intervalo infinito, con un pedido, va como null); contra: la version
        # servida con la que se comparo
        ic = dif["ic95"] or (None, None)
        prueba = {"nueva": float(a_new.mean()), "anterior": r["aceptacion_servida"],
                  "filas": int(ap.sum()), "posiciones": int(ap.sum()),
                  "pedidos": r["pedidos_apartados"],
                  "margen": finito(ic[0]), "superior": finito(ic[1]),
                  "contra": int(self.version_serv)}
        cargar = self.servidor is not None and not a.sin_cargar
        version = max(self.version_max, self.version_serv) + 1
        if not mejora:
            if pocos:
                motivo = (f"pocos pedidos apartados: {r['pedidos_apartados']} < "
                          f"{a.min_pedidos}")
            elif ic[0] is None:
                motivo = "sin intervalo (un solo pedido apartado)"
            else:
                motivo = (f"extremo inferior {ic[0]:+.4f} no supera "
                          f"{self.margen:+.4f}")
            r["decision"] = f"candidata {version} descartada ({motivo})"
            if cargar:
                try:
                    self.servidor.descartar(prueba, version)
                except ERRORES as e:
                    r["decision"] += f" (aviso al engine fallido: {codigo_de(e)})"
            return self._fin(r, t0)
        if self.servidor is None:
            # fuera de linea: lo que mejora pasa a ser lo servido de la simulacion
            self.serv, self.version_serv = elegido, version
            self.version_max = version
            r["archivo"] = str(self._escribir(elegido, version)[0])
            self._crecio(cual)
            r["decision"] = f"mejora (simulado: pasa a servido; {cual})"
            return self._fin(r, t0)
        if not cargar:
            r["decision"] = f"mejora (sin cargar; {cual})"
            return self._fin(r, t0)
        espera = a.cargar_desde - (time.time() - self.t_inicio)
        if espera > 0:
            # la version en servicio sigue sirviendo hasta ``--cargar-desde``: la
            # misma mezcla de pedidos para comparar las dos con los contadores
            r["decision"] = (f"candidata {version} mejora pero no se carga: faltan "
                             f"{espera:.0f} s de --cargar-desde {a.cargar_desde:.0f}")
            if cargar:
                try:
                    self.servidor.descartar(prueba, version)
                except ERRORES as e:
                    r["decision"] += f" (aviso al engine fallido: {codigo_de(e)})"
            return self._fin(r, t0)
        try:
            self.sincronizar()
        except ERRORES as e:
            r["decision"] = f"carga fallida: estado {codigo_de(e)}"
            return self._fin(r, t0)
        version = max(self.version_max, self.version_serv) + 1
        ranura = 2 if self.ranura_serv == 1 else 1
        ruta, sha = self._escribir(elegido, version)
        r["archivo"] = str(ruta)
        try:
            self.servidor.cargar(version, ruta, sha, prueba, ranura)
        except ERRORES as e:
            r["decision"] = f"carga fallida: {codigo_de(e)} (ranura {ranura})"
            return self._fin(r, t0)
        self.version_serv = self.version_max = version
        self.serv, self.ranura_serv = elegido, ranura
        self._crecio(cual)
        self.cargadas += 1
        r["decision"] = (f"candidata {version} cargada en la ranura {ranura} ({cual}"
                         + ("; primera cargada" if self.cargadas == 1 else "") + ")")
        return self._fin(r, t0)

    def _crecio(self, cual: str) -> None:
        if cual == "grande":
            self.cand, self.grande, self.crecio = self.grande, None, True

    def _escribir(self, pesos: dict, version: int) -> tuple[pathlib.Path, str]:
        if "Q" in pesos:
            # termino cruzado (solo fuera de linea): el engine no lo lee; npz aparte
            ruta = self.salida / "pesos" / f"v{version:06d}_cruzado.npz"
            ruta.parent.mkdir(parents=True, exist_ok=True)
            np.savez(ruta, **pesos)
            return ruta, ""
        ruta = self.salida / "pesos" / f"v{version:06d}.safetensors"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        return ruta, FMT.escribir_pesos(ruta, pesos, version)

    def _fin(self, r: dict, t0: float) -> dict:
        r["version"] = self.version_serv
        # en vivo (fuera de linea la version servida es la de la simulacion, no la
        # de la captura)
        r["neto"] = (self.neto(self.version_serv) if self.servidor is not None
                     else None)
        r["segundos"] = round(time.time() - t0, 1)
        self.historia.append(r)
        d = r.get("dif") or {}
        ic = d.get("ic95")
        gr = r.get("grande")
        _fila(
            f"ciclo {r['ciclo']}: filas nuevas {r['filas_nuevas']} (ventana "
            f"{r['filas_ventana']}, {r['memoria_mb']} MB); posiciones verificadas "
            f"{r['verificadas']} (entrenar {r['entrenar']}, apartadas "
            f"{r['apartadas']} de {r['pedidos_apartados']} pedidos, "
            f"{r.get('apartado_modo', 'pedidos enteros')}, "
            f"{100 * r.get('apartado_pc', 0.0):.1f} % apartado; pedidos distintos "
            f"{r['pedidos']}; sin pedido "
            f"{r['sin_pedido']}); por tramo (entrenar/apartadas) "
            + ", ".join(f"{n} {x['entrenar']}/{x['apartadas']}"
                        for n, x in (r.get("por_tramo") or {}).items())
            + (("; arbol: posiciones de la cadena {cadena}, bono de hoja aceptada "
                "{bono}, fuera de camino con padre aceptado {fuera} (no se usan), "
                "sin padre {sin_padre}, cierre {cierre}, sin "
                "correspondencia {sin_correspondencia}").format_map(
                    collections.defaultdict(int, r["origenes"]))
               if r.get("origenes") else "")
            + (_texto_por_origen(r["por_origen"]) if r.get("por_origen") else "")
            + f"; entrenamiento {'si' if r.get('entrenado') else 'no'}"
            + (f"; aceptacion esperada nueva {r['aceptacion_nueva']:.4f} "
               f"({r['suma_nueva']:.1f} de {r['apartadas']}) servida "
               f"{r['aceptacion_servida']:.4f} ({r['suma_servida']:.1f} de "
               f"{r['apartadas']}); dif {d.get('dif'):+.4f} "
               f"[{ic[0]:+.4f}, {ic[1]:+.4f}] ({d.get('grupos')} pedidos; se carga si "
               f"el extremo inferior supera {self.margen:+.4f} con al menos "
               f"{self.a.min_pedidos} pedidos apartados); "
               f"control g dif max {r['control_max']:.2e} (fuera de f16 de la salida "
               f"y del redondeo de la entrada, cota max {r['control_cota_max']:.2e}: "
               f"{r['control_fuera']} de {r['control_n']}; sin la cota de la entrada "
               f"{r['control_fuera_sin_cota']}, dato)"
               if r.get("entrenado") and ic else "")
            + (f"; grande (oculta {gr['oculta']}) {gr['aceptacion']:.4f}"
               if gr else "")
            + (_texto_cruda(r["cruda"]) if r.get("cruda") else "")
            + (f"; {texto_neto(r['neto'], r['version'])}" if r.get("neto") else "")
            + ("; estimacion PROVISIONAL (apartado del final de cada pedido, sin "
               "capa en servicio: sobrestima)" if r.get("provisional")
               and r.get("entrenado") else "")
            + _texto_volcado(r.get("volcado"))
            + f"; {r['decision']}; en servicio la version {r['version']}"
            + (" (la capa en cero)" if not r["version"] else "")
            + " (cada candidata lleva numero, la descartada tambien)"
            f" ({r['segundos']} s)")
        cc = r.get("ciclos")
        if cc:
            cc["proximo"] = int(self.umbral())
            t = cc["tirados"]
            _fila(f"ciclo {r['ciclo']} ventana: ciclos doble, todo el arranque; "
                  f"posiciones verificadas leidas {cc['verificadas_total']} (umbral "
                  f"de este ciclo {cc['umbral']}, ultimo entrenamiento a "
                  f"{cc['ultimo']}); proximo a {cc['proximo']}; memoria "
                  f"{r['memoria_mb']} MB de tope {cc['tope_mb']:g} MB; tirados por "
                  f"el tope desde el arranque {t['fragmentos']} fragmentos "
                  f"({t['filas']} filas, {t['posiciones']} posiciones)")
        if self.hojas:
            _fila(f"ciclo {r['ciclo']} hojas: " + _texto_hojas(self.hojas))
        dg = r.get("diagnostico")
        if dg:
            def ic(x):
                c = x.get("ic95")
                return ("sin posiciones" if x.get("dif") is None else
                        f"{x['dif']:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] "
                        f"({x.get('grupos')} pedidos, {x['posiciones']} posiciones)")
            _fila(
                f"ciclo {r['ciclo']} diagnostico: pesos entrenables {dg['pesos']}; "
                "nueva contra servida en lo apartado por tramo: "
                + ", ".join(f"{n} {ic(x)}" for n, x in dg["por_tramo"].items())
                + f"; entrenado nueva {dg['entrenado']['nueva']:.4f} servida "
                f"{dg['entrenado']['servida']:.4f} (mejora "
                f"{dg['mejora_entrenado']:+.4f}); apartado nueva "
                f"{dg['apartado']['nueva']:.4f} servida "
                f"{dg['apartado']['servida']:.4f} (mejora "
                f"{dg['mejora_apartado']:+.4f}); brecha {dg['brecha']:+.4f}"
                + (f"; contra la referencia en lo apartado "
                   f"{ic(dg['contra_referencia'])}"
                   if "contra_referencia" in dg else ""))
        rc = r.get("cola")
        if rc:
            w_txt = "; ".join(
                f"{t} " + "/".join(f"{v:.3f}" for v in rc["w"][i])
                for i, t in enumerate(TRAMOS))
            _fila(f"ciclo {r['ciclo']} cola: w por distancia (medidos en las filas de "
                  f"entrenamiento de la ventana, {rc['comparadas']} tokens "
                  f"comparados) {w_txt}; posiciones de cola entrenadas "
                  f"{rc['usadas']} (por distancia "
                  + "/".join(str(x) for x in rc["usadas_d"]) + ")")
        rg = r.get("gemelas")
        if rg:
            an, mz = r.get("filtro_ancho"), r.get("mezcla")
            an_txt = ("" if not an else
                      f"GF: ancho de la relajacion {an['ancho']:.3f} en s/T (desvio "
                      f"del margen al corte de {an['n']} filtrados con p > 0 en lo que "
                      "se entrena, con la g de la partida"
                      + ("" if an.get("medido") else "; sin medida: 1") + "); ")
            if mz is None:
                mz_txt = "sin mezcla"
            elif mz.get("fijo"):
                mz_txt = f"mezcla en todas ALFA {mz['alfa']:.4g} (dado)"
            else:
                mz_txt = (f"mezcla en todas ALFA {mz['alfa']:.4g} = {mz['fraccion']} "
                          f"x |grad A| {mz['grad_a']:.3g} / |grad CE| "
                          f"{mz['grad_ce']:.3g} (en un lote de la ventana, con la "
                          f"partida; A {mz['a']:.3f}, CE {mz['ce']:.3f})")
            _fila(f"ciclo {r['ciclo']} gemelas (mismos datos y lotes; GF = G0 + "
                  "derivada por el filtro, GT = G0 + derivada por el tope): "
                  f"{an_txt}{mz_txt}; "
                  + "; ".join(f"{k}: " + ", ".join(f"{c} {_ic_txt(x)}"
                                                   for c, x in d.items())
                              for k, d in rg["difs"].items())
                  + "; " + "; ".join(
                      f"{k} aceptacion {x['aceptacion']:.4f}, min(p, q) en q0 = 0 "
                      f"{x['min_pq_filtrados']:.4f}, posiciones con un filtrado "
                      f"adentro {100 * x['con_rescate']:.1f} %, |g| en el tope "
                      f"{100 * x['tope']:.1f} %" for k, x in rg["por_gemela"].items())
                  + f"; al engine va {r.get('va_al_engine')} (regla de carga de "
                  "siempre)")
        if r.get("tiempos"):
            _fila(f"ciclo {r['ciclo']} tiempos (s): "
                  + ", ".join(f"{k} {v}" for k, v in r["tiempos"].items())
                  + f"; partida {r.get('partida', '-')}")
        ee = r.get("escalas_estado")
        if ee:
            _fila(f"ciclo {r['ciclo']} estado: "
                  + ("A y a iniciadas desde las direcciones principales de h; "
                     if r.get("estado_iniciado") else "")
                  + ("A y a fijas; " if self.a.estado_fijo else "")
                  + f"RMS de A h + a {ee['rms_pre']:.3f}, r > 0 en "
                  f"{100 * ee['activas']:.1f} %; |g| en el tope "
                  f"{100 * ee['tope']:.2f} %; posiciones con los 16 del mismo lado "
                  f"del tope {100 * ee['mismo_lado']:.2f} %")
        es = r.get("escalas")
        if es:
            ref = ("" if es["tope_ref"] is None
                   else f"; la referencia {100 * es['tope_ref']:.2f} %")
            _fila(f"ciclo {r['ciclo']} escalas: norma media de h {es['norma_h']:.3f}, "
                  f"de successor_codebook[cand] {es['norma_e']:.4f}; RMS de ds "
                  f"{es['rms_ds']:.4f}; |g| en el tope: sin el termino "
                  f"{100 * es['tope_sin']:.2f} %, con el termino "
                  f"{100 * es['tope_con']:.2f} %{ref}")
        (self.salida / "ciclos.json").write_text(json.dumps(
            self.historia, indent=1, ensure_ascii=False, default=float))
        return r


def texto_ciclos(a) -> str:
    """La politica de ciclos, para la fila de arranque."""
    if a.ciclos == "doble":
        return (f"ciclos doble: el primero a {a.ciclos_primero} posiciones "
                "verificadas desde el arranque, despues al duplicarse; ventana todo "
                f"el arranque hasta {a.ciclos_memoria:g} MB")
    return f"ciclos cada {a.cada} filas nuevas; ventana {a.ventana} filas"


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fragmentos", default="",
                    help="modo fuera de linea: carpeta con fragmentos ya escritos")
    ap.add_argument("--raiz", default="",
                    help="carpeta de la captura en vivo (por defecto la que publica "
                         "el engine en corrector.captura.carpeta)")
    ap.add_argument("--salida", default="",
                    help="carpeta de pesos y ciclos.json (por defecto "
                         "datos/t/borrador_vivo/corrector_vivo_pesos/<sello>; "
                         "el engine solo carga archivos bajo datos/t/borrador_vivo)")
    ap.add_argument("--minutos", type=float, default=30.0,
                    help="0: mientras el engine conteste (termina cuando el volcado "
                         f"de cada vuelta falla {CAIDO_MIN:g} min seguidos; pide "
                         "volcar y un --tope del lanzador que alcance)")
    ap.add_argument("--espera", type=float, default=10.0,
                    help="segundos entre revisiones de fragmentos nuevos")
    ap.add_argument("--cada", type=int, default=4000,
                    help="filas nuevas para entrenar un ciclo")
    ap.add_argument("--ventana", type=int, default=30_000,
                    help="filas de captura que se guardan (posiciones armadas por "
                         "fragmento; la fila del ciclo dice cuanto ocupan)")
    ap.add_argument("--ciclos", choices=("cada", "doble"), default="cada",
                    help="cada (por defecto): un ciclo cada --cada filas nuevas, con "
                         "la ventana de --ventana filas; doble: el primero al llegar "
                         "a --ciclos-primero posiciones verificadas leidas desde el "
                         "arranque, despues cuando se duplican respecto del ultimo "
                         "entrenamiento, con la ventana = todo el arranque (sin "
                         "--ventana) hasta --ciclos-memoria MB")
    ap.add_argument("--ciclos-primero", type=int, default=CICLOS_PRIMERO,
                    help="con --ciclos doble: posiciones verificadas del primer "
                         "entrenamiento")
    ap.add_argument("--ciclos-memoria", type=float, default=CICLOS_MEMORIA_MB,
                    help="con --ciclos doble: tope en MB de las posiciones guardadas; "
                         "pasado el tope se tiran los fragmentos mas viejos")
    ap.add_argument("--apartar", type=float, default=0.2)
    ap.add_argument("--minimo", type=int, default=200,
                    help="posiciones minimas para entrenar y para comparar")
    ap.add_argument("--margen", type=float, default=None,
                    help="el extremo inferior del IC95 de la diferencia tiene que "
                         "superarlo para cargar (por defecto 0.002 en vivo, 0 fuera "
                         "de linea)")
    ap.add_argument("--min-pedidos", type=int, default=5,
                    help="pedidos apartados minimos para cargar (con menos, el "
                         "intervalo agrupado por pedido no es de fiar)")
    ap.add_argument("--cargar-desde", type=float, default=0.0,
                    help="en vivo: segundos desde el arranque del entrenador antes "
                         "de cargar una candidata (la que mejora antes se descarta y "
                         "lo dice la fila): la version en servicio sirve ese tiempo "
                         "entero, para comparar versiones con la misma mezcla; 0 (por "
                         "defecto): carga en cuanto mejora")
    ap.add_argument("--pasos", type=int, default=300)
    ap.add_argument("--lote", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--decaimiento-a", type=float, default=0.0,
                    help="formato 2: decaimiento de pesos (AdamW) solo sobre A y a; "
                         "0 (por defecto): Adam sin decaimiento, como siempre")
    ap.add_argument("--cruzado", type=int, default=0,
                    help="solo fuera de linea: rango r del termino cruzado ds = (P e_k)"
                         " . (Q h_j) (e_k del successor_codebook del borrador, h_j el "
                         "estado; Q arranca en cero); pide fragmentos con h y "
                         "--borrador; 0 (por defecto): sin termino")
    ap.add_argument("--decaimiento-cruzado", type=float, default=0.0,
                    help="decaimiento de pesos (AdamW) solo sobre P y Q")
    ap.add_argument("--estado-normalizar", action="store_true",
                    help="formato 2: A se entrena sobre h / RMS(h) (escala plegada "
                         "en A al devolverla) y, en una candidata nueva, A y a parten "
                         "de las E primeras direcciones principales de h en la ventana")
    ap.add_argument("--filtro-gradiente", action="store_true",
                    help="entrena tambien la gemela GF = G0 con la derivada por los "
                         "filtros (mascara blanda, ancho medido en la ventana); el "
                         "valor de q no cambia; al engine va G0")
    ap.add_argument("--tope-gradiente", action="store_true",
                    help="entrena tambien la gemela GT = G0 con la derivada por el "
                         "recorte hacia adentro; el valor de g no cambia; al engine "
                         "va G0")
    ap.add_argument("--mezcla", default=None,
                    help="ALFA (o auto: medido en la ventana): suma ALFA * (-sum p "
                         "log q) con q sin filtrar a la perdida de todas las que se "
                         "entrenan (sin gemela)")
    ap.add_argument("--estado-fijo", action="store_true",
                    help="formato 2: A y a quedan en las direcciones principales "
                         "(pide --estado-normalizar) y no se entrenan; r una vez "
                         "por ciclo")
    ap.add_argument("--lr-estado", type=float, default=1.0,
                    help="factor del lr de A y a (1: el mismo)")
    ap.add_argument("--lr-cruzado", type=float, default=1.0,
                    help="factor del lr para P y Q del termino cruzado (1: el mismo)")
    ap.add_argument("--cruzado-normalizar", action="store_true",
                    help="entrena P y Q sobre e_k y h divididos por su RMS medido; la "
                         "escala se pliega en P y Q (el termino no cambia de forma)")
    ap.add_argument("--borrador", default=None,
                    help="carpeta del checkpoint del borrador que carga el engine "
                         "(su model.safetensors trae el successor_codebook)")
    ap.add_argument("--referencia", default=None,
                    help="fuera de linea: pesos (formato del engine) contra los que "
                         "el diagnostico da la diferencia pareada en lo apartado")
    ap.add_argument("--G", type=float, default=G_DEFECTO,
                    help="recorte de g si ni la fila ni el engine traen el suyo")
    ap.add_argument("--tope", type=float, default=None,
                    help="en vivo: manda la orden tope con este G al empezar y "
                         "verifica que el engine la tomo (fila tope ok/MAL)")
    ap.add_argument("--desde-ahora", action="store_true",
                    help="en vivo: no lee los fragmentos ya cerrados al empezar, solo "
                         "los que la captura cierre desde ahora")
    ap.add_argument("--seguir-candidata", action="store_true",
                    help="cada ciclo sigue la candidata del ciclo anterior aunque "
                         "se haya descartado (lo de antes); por defecto, con una "
                         "capa en servicio, cada ciclo parte de la servida")
    ap.add_argument("--tope-forzado", type=float, default=None,
                    help="fuera de linea: entrena y evalua la capa nueva con este "
                         "recorte G en lugar del de la captura (la referencia, con el "
                         "capturado)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--desde-cero", action="store_true",
                    help="no partir de la capa en servicio")
    ap.add_argument("--sin-cargar", action="store_true")
    ap.add_argument("--sin-volcar", action="store_true",
                    help="en vivo, no pedir al engine ``volcar`` en cada vuelta ni al "
                         "salir (por defecto se pide: lo perdido en un docker stop "
                         "queda acotado a una vuelta); sin efecto con --fragmentos")
    ap.add_argument("--servidor", default=os.environ.get("VLLM_Q4_VIVO_URL",
                                                         "http://127.0.0.1:8360"))
    ap.add_argument("--ruta-servidor", action="append", default=[],
                    help="HOST=CONTENEDOR: prefijo de rutas (por defecto iguales)")
    ap.add_argument("--empujon", default=None,
                    help="carpeta de captura (senales version 3) servida con el "
                         "empujon: aceptacion esperada servida, sin capa, sin "
                         "empujon y sin los dos en las mismas posiciones, con "
                         "--beta-lista y --beta-pares del arranque; termina")
    ap.add_argument("--beta-lista", default=None, metavar="P,R,H",
                    help="--empujon: beta plana por tramo con la que se sirvio")
    ap.add_argument("--beta-pares", type=float, default=0.0,
                    help="--empujon: beta_pares con la que se sirvio")
    ap.add_argument("--palancas", default=None,
                    help="carpeta de captura (senales version 2): P1 largo en j>=2, "
                         "P2 varios candidatos verificados, P3 filtro del borrador, "
                         "P4 aceptacion relajada; termina")
    ap.add_argument("--nuevas", default=None,
                    help="carpeta de captura (senales version 2): las senales "
                         "candidatas N1..N5 (corrector_nuevas): cobertura, aporte al "
                         "R2 de p - q0, tabla condicional y capas pareadas; termina")
    ap.add_argument("--filtro", default=None,
                    help="carpeta de captura: lo que cortan los filtros del borrador "
                         "(techo con el conjunto fijo, masa que las capas servidas "
                         "hicieron entrar, cuanto falta subir); termina")
    ap.add_argument("--medir-cola", default=None,
                    help="carpeta de captura: la cola descartada tras el rechazo "
                         "contra el texto emitido despues en el mismo lugar; termina")
    ap.add_argument("--cola", type=int, default=0,
                    help="entrenar tambien con las N (<= 2) posiciones tras el "
                         "rechazo, pesadas por la coincidencia medida en las filas "
                         "de entrenamiento de la ventana; 0: como siempre")
    ap.add_argument("--relacion", default=None,
                    help="carpeta de captura con h: que explica p - q0 y la aceptacion "
                         "sin capa (senales, lista, h y sus cruces); termina")
    ap.add_argument("--contrastar", default=None,
                    help="carpeta de captura: aceptacion real del engine contra la "
                         "esperada con la capa servida y en cero, en las mismas "
                         "posiciones, por version y tramo; termina")
    ap.add_argument("--orden-cero", action="store_true",
                    help="manda la orden cero (ranura 0, g = 0 en todos los rangos, "
                         "con su marca) y termina")
    ap.add_argument("--cargar-archivo", default=None,
                    help="carga esos pesos ya entrenados (formato del engine) en la "
                         "ranura libre, los pone en servicio con una version nueva y "
                         "termina (sin entrenar)")
    ap.add_argument("--oculta", type=int, default=FMT.OCULTA,
                    help="unidades de la capa oculta (hasta la oculta maxima del "
                         "engine)")
    ap.add_argument("--estado", type=int, default=0,
                    help="E del formato 2 (r_j = relu(A h_j + a)); 0: el estado_max "
                         "del engine en vivo, formato 1 fuera de linea")
    ap.add_argument("--crecer", action="store_true",
                    help="probar aparte una capa mayor con suficientes posiciones")
    ap.add_argument("--crecer-min", type=int, default=CRECER_MIN)
    ap.add_argument("--crecer-oculta", type=int, default=256)
    ap.add_argument("--hilos", type=int, default=4,
                    help="hilos de CPU (numpy y torch); no competir con el engine")
    ap.add_argument("--prioridad", type=int, default=10,
                    help="nice del proceso (mas alto = menos prioridad)")
    a = ap.parse_args(argv)
    if a.mezcla is not None and a.mezcla != "auto":
        try:
            if float(a.mezcla) < 0:
                raise ValueError
        except ValueError:
            ap.error(f"--mezcla {a.mezcla!r}: un numero >= 0 o auto")
    if a.estado_fijo and not a.estado_normalizar:
        ap.error("--estado-fijo pide --estado-normalizar (A y a en las direcciones "
                 "principales)")
    return a


def cargar_archivo(a, salida: pathlib.Path, servidor: Servidor | None = None
                   ) -> dict:
    """``--cargar-archivo``: los pesos de un entrenamiento ya hecho, reescritos con
    la version siguiente a la mayor que conoce el engine (la historia del tablero
    va por version), a la ranura libre y en servicio. Fila con el antes y el
    despues."""
    import hashlib

    fuente = pathlib.Path(a.cargar_archivo)
    datos = fuente.read_bytes()
    pesos = FMT.leer_pesos(datos)["pesos"]
    servidor = servidor or Servidor(a.servidor, [tuple(x.split("=", 1))
                                                 for x in a.ruta_servidor])
    s0 = servidor.servicio()
    version = max(s0["version_max"], s0["version"]) + 1
    ranura = 2 if s0["ranura"] == 1 else 1
    ruta = salida / "pesos" / f"v{version:06d}.safetensors"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sha = FMT.escribir_pesos(ruta, pesos, version)
    servidor.cargar(version, ruta, sha, None, ranura)
    s1 = servidor.servicio()
    ok = s1["version"] == version and s1["ranura"] == ranura
    r = {"fuente": str(fuente), "fuente_sha256": hashlib.sha256(datos).hexdigest(),
         "version": version, "ranura": ranura, "archivo": str(ruta), "sha256": sha,
         "antes": {"version": s0["version"], "ranura": s0["ranura"]},
         "despues": {"version": s1["version"], "ranura": s1["ranura"]}, "ok": ok}
    _fila(f"cargar archivo {'ok' if ok else 'MAL'}: {fuente} (sha256 "
          f"{r['fuente_sha256'][:16]}, "
          f"{sum(np.asarray(v).size for v in pesos.values())}"
          f" pesos) como version {version} en la ranura {ranura}; antes en servicio "
          f"v{s0['version']} ranura {s0['ranura']}, despues v{s1['version']} ranura "
          f"{s1['ranura']}")
    (salida / "cargar.json").write_text(json.dumps(r, indent=1))
    if not ok:
        raise SystemExit(2)
    return r


def orden_cero(a, salida: pathlib.Path, servidor: Servidor | None = None
               ) -> dict:
    """``--orden-cero``: ``POST /vivo/corrector {"accion": "cero"}``; ok si todos
    los rangos quedan en la ranura 0 con la version 0, la marca se escribio y
    ``/vivo/estado`` lo confirma."""
    servidor = servidor or Servidor(a.servidor, [tuple(x.split("=", 1))
                                                 for x in a.ruta_servidor])
    s0 = servidor.servicio()
    r = servidor.cli._pedido("POST", "/vivo/corrector",
                             {"accion": "cero",
                              "motivo": "corrector_vivo --orden-cero"})
    fotos = [x.get("despues") or {} for x in r.get("resultados") or []]
    marca = r.get("marca") or {}
    s1 = servidor.servicio()
    ok = (bool(fotos) and all(x.get("usar") == 0 and x.get("version") == 0
                              for x in fotos)
          and marca.get("ok") is True and s1["ranura"] == 0 and s1["version"] == 0)
    out = {"antes": {"version": s0["version"], "ranura": s0["ranura"]},
           "rangos": [{"usar": x.get("usar"), "version": x.get("version")}
                      for x in fotos],
           "marca": marca, "despues": {"version": s1["version"],
                                       "ranura": s1["ranura"]}, "ok": ok}
    _fila(f"orden cero {'ok' if ok else 'MAL'}: antes en servicio v{s0['version']} "
          f"ranura {s0['ranura']}; rangos {out['rangos']}; marca ok "
          f"{marca.get('ok')} ({marca.get('ruta')}); despues v{s1['version']} "
          f"ranura {s1['ranura']}")
    (salida / "orden_cero.json").write_text(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit(2)
    return out


def _por_partes(pos: dict, g: np.ndarray, parte: int = 8192) -> np.ndarray:
    M = len(pos["p"])
    return (np.concatenate([aceptacion(_tomar(pos, slice(i, i + parte)),
                                       g[i:i + parte]) for i in range(0, M, parte)])
            if M else np.zeros(0, np.float32))


def _corr_por_pedido(a: np.ndarray, b: np.ndarray, pedido: np.ndarray
                     ) -> tuple[float | None, int]:
    """Pearson entre las medias por pedido de ``a`` y ``b`` (None con < 3)."""
    u, inv = np.unique(pedido, return_inverse=True)
    if len(u) < 3:
        return None, int(len(u))
    n = np.bincount(inv).astype(np.float64)
    ma, mb = np.bincount(inv, a) / n, np.bincount(inv, b) / n
    if ma.std() == 0 or mb.std() == 0:
        return None, int(len(u))
    return float(np.corrcoef(ma, mb)[0, 1]), int(len(u))


def sumas_por_pedido(x: np.ndarray, pedido: np.ndarray
                     ) -> dict[int, tuple[float, int]]:
    """{pedido: (suma de ``x``, posiciones)}."""
    u, inv = np.unique(pedido, return_inverse=True)
    s = np.bincount(inv, np.asarray(x, np.float64), len(u))
    n = np.bincount(inv, minlength=len(u))
    return {int(p): (float(a), int(b)) for p, a, b in zip(u, s, n, strict=True)}


def _media_agrupada(sumas: dict[int, tuple[float, int]]
                    ) -> tuple[float, float, int, int]:
    """(media, error agrupado por pedido con G / (G - 1), pedidos, posiciones)."""
    s = np.array([v[0] for v in sumas.values()], np.float64)
    n = np.array([v[1] for v in sumas.values()], np.float64)
    N, G = float(n.sum()), len(s)
    if not N:
        return math.nan, math.inf, 0, 0
    mu = float(s.sum() / N)
    se = (float(np.sqrt(((s - mu * n) ** 2).sum() * G / (G - 1)) / N) if G > 1
          else math.inf)
    return mu, se, G, int(N)


def neto_sumas(con: dict[int, tuple[float, int]], sin: dict[int, tuple[float, int]]
               ) -> dict:
    """Diferencia SIN aparear de medias (``con`` - ``sin``, posiciones distintas) con
    IC95: errores agrupados por pedido de cada lado sumados en cuadratura y t de
    Student con min(G) - 1 grados."""
    ma, sa, ga, na = _media_agrupada(con)
    mb, sb, gb, nb = _media_agrupada(sin)
    out = {"con": ma, "sin": mb, "pedidos": (ga, gb), "posiciones": (na, nb),
           "dif": None, "ic95": None}
    if na and nb:
        dif = ma - mb
        z = _t975(min(ga, gb) - 1)
        se = math.sqrt(sa ** 2 + sb ** 2)
        out["dif"] = dif
        out["ic95"] = ([dif - z * se, dif + z * se] if math.isfinite(z * se)
                       else None)
    return out


def texto_neto(netos: dict[str, dict], v: int) -> str:
    """La parte de una fila con el neto contra la version 0 por tramo."""
    partes = []
    for t, x in netos.items():
        if x["dif"] is None:
            partes.append(f"{t} sin posiciones de "
                          + ("la v0" if not x["posiciones"][1] else f"la v{v}"))
            continue
        ic = x["ic95"]
        partes.append(
            f"{t} {x['sin']:.4f} ({x['posiciones'][1]} pos, {x['pedidos'][1]} ped) -> "
            f"{x['con']:.4f} ({x['posiciones'][0]} pos, {x['pedidos'][0]} ped) "
            f"{x['dif']:+.4f} "
            + (f"[{ic[0]:+.4f}, {ic[1]:+.4f}]" if ic else "sin intervalo"))
    return (f"neto contra la version 0 por tramo (esperada sin capa en las posiciones "
            f"de la v0 -> con la capa en las de la v{v}, sin aparear: otras "
            f"posiciones y otros pedidos; IC95 por pedido): " + "; ".join(partes))


def contraste(pos: dict) -> list[dict]:
    """En las mismas posiciones verificadas, por version servida y por tramo (y
    todos los tramos): aceptacion REAL del engine (la propuesta j aceptada: j <
    ns - 1, o ``pos["real"]`` si viene: con el arbol, la de la cadena sin el
    rescate por la hoja), ESPERADA con la capa servida (la g capturada, ya
    recortada) y ESPERADA en cero; sesgo esperada(servida) - real y ganancia
    esperada(servida) - esperada(cero), con IC95 por pedido, y la correlacion por
    pedido entre esperada(servida) y real; ``neto`` (version > 0): esperada con la
    capa en sus posiciones contra esperada en cero en las de la version 0 del mismo
    tramo (``neto_sumas``). ``por_posicion``: lo mismo en cada posicion j de la
    propuesta (la aceptacion de j dado que se llego a j), con la ganancia apareada
    por pedido."""
    jj = pos["j"].astype(np.int64)
    real = (np.asarray(pos["real"], np.float64) if "real" in pos else
            (jj < pos["ns"].astype(np.int64) - 1).astype(np.float64))
    e_srv = _por_partes(pos, pos["g_serv"].astype(np.float32)).astype(np.float64)
    e_cero = _por_partes(pos, np.zeros((len(real), K), np.float32)).astype(
        np.float64)
    ver, tr, ped = np.asarray(pos["version"]), np.asarray(pos["tramo"]), pos["pedido"]
    # por posicion, solo pedidos enteros de la version: ninguna fila del pedido con
    # otra (la capa no vio nada de ese pedido al entrenarse antes de servirse)
    mezclados = {int(p) for p in np.unique(ped)
                 if len(np.unique(ver[ped == p])) > 1}
    otro = np.isin(ped, np.array(sorted(mezclados), np.int64))
    entero = {int(v): (ver == v) & ~otro for v in np.unique(ver)}
    out = []
    for v in np.unique(ver):
        for t, nombre in [(None, "todos"), *enumerate(TRAMOS)]:
            m = (ver == v) & (True if t is None else tr == t)
            if not m.any():
                continue
            rho, n_ped = _corr_por_pedido(e_srv[m], real[m], ped[m])
            m0 = (ver == 0) & (True if t is None else tr == t)
            neto = (neto_sumas(sumas_por_pedido(e_srv[m], ped[m]),
                               sumas_por_pedido(e_cero[m0], ped[m0]))
                    if v != 0 else None)
            out.append({
                "neto": neto,
                "version": int(v), "tramo": nombre, "posiciones": int(m.sum()),
                "pedidos": n_ped, "real": float(real[m].mean()),
                "esperada_servida": float(e_srv[m].mean()),
                "esperada_cero": float(e_cero[m].mean()),
                "sesgo": dif_pareada(e_srv[m], real[m], ped[m]),
                "ganancia": dif_pareada(e_srv[m], e_cero[m], ped[m]),
                "corr_pedido": rho,
                "pedidos_enteros": int(len(np.unique(ped[m & entero[v]]))),
                "por_posicion": [
                    {"j": int(j), "posiciones": int(mj.sum()),
                     "real": float(real[mj].mean()),
                     "esperada_servida": float(e_srv[mj].mean()),
                     "esperada_cero": float(e_cero[mj].mean()),
                     "ganancia": dif_pareada(e_srv[mj], e_cero[mj], ped[mj])}
                    for j in range(P) for mj in [m & entero[v] & (jj == j)]
                    if mj.any()]})
    return out


def contrastar(a, salida: pathlib.Path) -> list[dict]:
    """``--contrastar DIR``: ``contraste`` sobre todos los fragmentos de una
    carpeta de captura (sin el campo h), una fila por version y tramo. Las
    posiciones y la aceptacion real son las de la cadena (``arbol_diag.
    posiciones_cadena``: con el arbol, fuera las filas de la hoja aceptada y el
    rescate por la hoja no cuenta como aceptacion de la cadena)."""
    from vivo import arbol_diag as AD

    lector = Lector(pathlib.Path(a.contrastar))
    bloques, sin_pedido = [], 0
    while True:
        frs = lector.nuevos(tope=1_000_000)
        if not frs:
            break
        for fr in frs:
            x = AD.posiciones_cadena({k: v for k, v in fr.items()
                                      if k != FMT.CAMPO_H}, a.G)
            if x is None:
                continue
            bloques.append({**x["pos"], "real": x["real"]})
            sin_pedido += x["sin_pedido"]
    pos = concatenar(bloques)
    _fila(f"contraste {a.contrastar}: {len(pos.get('p', ()))} posiciones "
          f"verificadas de la cadena con pedido (con el arbol: sin las filas de la "
          f"hoja aceptada; real = la propuesta de la cadena aceptada, el rescate por "
          f"la hoja no cuenta); dejadas por pedido -1 {sin_pedido}; fragmentos "
          f"salteados {lector.salteados}")
    if not len(pos.get("p", ())):
        raise SystemExit(2)
    filas = contraste(pos)

    def ic(x):
        c = x.get("ic95")
        return (f"{x['dif']:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]" if c else "-")
    for r in filas:
        rho = "-" if r["corr_pedido"] is None else f"{r['corr_pedido']:+.3f}"
        _fila(f"contraste v{r['version']} {r['tramo']}: {r['posiciones']} posiciones, "
              f"{r['pedidos']} pedidos; real {r['real']:.4f}, esperada servida "
              f"{r['esperada_servida']:.4f}, esperada cero {r['esperada_cero']:.4f}; "
              f"sesgo (esperada servida - real) {ic(r['sesgo'])}; ganancia "
              f"(servida - cero) {ic(r['ganancia'])}; correlacion por pedido "
              f"esperada-real {rho}"
              + (f"; {texto_neto({r['tramo']: r['neto']}, r['version'])}"
                 if r.get("neto") else ""))
        _fila(f"contraste v{r['version']} {r['tramo']} por posicion, solo pedidos "
              f"enteros de la version ({r['pedidos_enteros']}; posiciones, real, "
              f"esperada cero -> servida, ganancia con IC95 por pedido): "
              + "; ".join(f"j{x['j']} {x['posiciones']}, real {x['real']:.4f}, "
                          f"{x['esperada_cero']:.4f} -> "
                          f"{x['esperada_servida']:.4f} {ic(x['ganancia'])}"
                          for x in r["por_posicion"]))
    (salida / "contraste.json").write_text(json.dumps(filas, indent=1, default=float))
    return filas


# --- relacion (``--relacion``): que explica lo que no se puede calcular ----------
# Con g = 0 (el DFlash2 sin capa): y(j, k) = p - q0 por candidato (centrado por
# posicion), a(j) = sum_k min(p, q0) y el resultado real (j < ns - 1). Grupos: S (lo
# que sale del borrador, con ``par``: la matriz de pares del propio borrador), L1 (la
# lista del pedido: un token emitido), L2 (pares de lo emitido: dos tokens seguidos,
# tabla de sucesores y n-gramas), H (h_j en sus componentes principales) y los cruces
# H x S, H x L1, H x L2, H x E (E: successor_codebook[cand] en sus componentes
# principales).
S_CAND = ("lq_sin", "par", "sig_qmax", "sig_ent", "sig_lse")
L1_CAND = ("en_lista", "veces", "lejania", "qwen", "lista_lq", "lista_masa",
           "lista_lmasa")
L2_CAND = ("suc", "largo", "veces_par", "sig_n")
REL_NH, REL_NE, REL_NHE = 32, 16, 16
GRUPOS_Y = ("S", "L1", "L2", "HxS", "HxL1", "HxL2", "HxE")
_BASE = ("S", "L1", "L2")
MODELOS_Y = {"S": ("S",), "S+L1": ("S", "L1"), "S+L2": ("S", "L2"),
             "S+L1+L2": _BASE, "S+L+HxS": (*_BASE, "HxS"),
             "S+L+HxL1": (*_BASE, "HxL1"), "S+L+HxL2": (*_BASE, "HxL2"),
             "S+L+HxE": (*_BASE, "HxE"), "todo": GRUPOS_Y}
# tabla condicional de pares en lo apartado (largo L = 8 * x_largo)
GRUPOS_PAR = ("suc", "largo_1", "largo_2_3", "largo_4_8", "par_alguno",
              "lista_sin_par", "ninguno")
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NT_REL = len(TRAMOS)


def _col(nombre: str) -> int:
    return FMT.SENALES_VIVO.index(nombre)


def faltan_senales(nombres) -> list[str]:
    """Las de ``nombres`` que la version de las senales en uso no trae."""
    return [n for n in nombres if n not in FMT.SENALES_VIVO]


def exigir_senales(modo: str, nombres) -> None:
    """Los diagnosticos que leen senales por nombre: con una version de las senales
    que no las trae, fila y salida (no se calcula con columnas de otra cosa)."""
    faltan = faltan_senales(nombres)
    if faltan:
        _fila(f"{modo}: la version {FMT.SENALES_VERSION} de las senales no trae "
              f"{', '.join(faltan)}; no se calcula")
        raise SystemExit(2)


def _pca(X: np.ndarray, n: int) -> dict:
    """Media, componentes [D, n] y desvio de cada una, y la fraccion de varianza
    acumulada (float64)."""
    X = np.asarray(X, np.float64)
    mu = X.mean(0)
    C = (X - mu).T @ (X - mu) / max(len(X) - 1, 1)
    ev, V = np.linalg.eigh(C)
    ev, V = ev[::-1].clip(min=0), V[:, ::-1]
    n = min(n, X.shape[1])
    return {"mu": mu, "V": V[:, :n], "sd": np.sqrt(ev[:n]) + 1e-12,
            "acum": np.cumsum(ev) / max(ev.sum(), 1e-30)}


def _q0(b: dict) -> np.ndarray:
    q = np.exp(log_q(b, np.zeros((len(b["s"]), K), np.float32)))
    return np.nan_to_num(q, nan=0.0)


def _fila_rel(b: dict, q0: np.ndarray) -> np.ndarray:
    """Senales de fila [m, 2 + P + tramos + D]: q_max y entropia/log 16 de q0, j y tramo
    uno-calientes y el promedio con q0 de las senales."""
    x = b["x"].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(q0 > 0, q0 * np.log(q0), 0.0).sum(-1) / np.log(K)
    return np.concatenate([
        q0.max(-1, keepdims=True), ent[:, None],
        np.eye(P, dtype=np.float32)[b["j"].astype(np.int64)],
        np.eye(NT_REL, dtype=np.float32)[b["tramo"].astype(np.int64)],
        np.einsum("mk,mkd->md", q0, x)], -1).astype(np.float32)




class Relacion:
    """Arma los terminos por partes con las PCA ajustadas en entrenar."""

    def __init__(self, pos: dict, ent: np.ndarray, semilla: int,
                 n_pca: int = 20000) -> None:
        rng = np.random.default_rng(semilla)
        idx = np.flatnonzero(ent)
        sel = np.sort(rng.choice(idx, min(n_pca, len(idx)), replace=False))
        self.h = _pca(FMT.h_float32(pos["h"][sel]), REL_NH)
        self.nh = self.h["V"].shape[1]
        self.e = None
        if CODEBOOK is not None:
            import torch

            ids = np.unique(pos["cand"][sel].reshape(-1))
            ids = rng.choice(ids, min(50000, len(ids)), replace=False)
            e = CODEBOOK[torch.from_numpy(ids.astype(np.int64))].float().numpy()
            self.e = _pca(e, REL_NE)
        self.nhe = min(REL_NHE, self.nh)
        self.iS = [_col(n) for n in S_CAND]
        self.iL1 = [_col(n) for n in L1_CAND]
        self.iL2 = [_col(n) for n in L2_CAND]
        ne = 0 if self.e is None else self.e["V"].shape[1]
        tam = {"S": 1 + len(S_CAND), "L1": len(L1_CAND), "L2": len(L2_CAND),
               "HxS": self.nh * (1 + len(S_CAND)), "HxL1": self.nh * len(L1_CAND),
               "HxL2": self.nh * len(L2_CAND), "HxE": self.nhe * ne}
        self.rangos, o = {}, 0
        for gname in GRUPOS_Y:
            self.rangos[gname] = np.arange(o, o + tam[gname])
            o += tam[gname]
        self.F = o

    def hp(self, b: dict) -> np.ndarray:
        h = FMT.h_float32(b["h"]).astype(np.float64)
        return ((h - self.h["mu"]) @ self.h["V"] / self.h["sd"]).astype(np.float32)

    def candidatos(self, b: dict, q0: np.ndarray, hp: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
        """(X [m*16, F] centrado por posicion, y [m*16] centrado por posicion)."""
        m = len(b["s"])
        x = b["x"].astype(np.float32)
        lq0 = np.maximum(np.log(np.maximum(q0, 1e-30)), -30.0) / 10.0
        Sc = np.concatenate([lq0[..., None], x[..., self.iS]], -1)
        L1, L2 = x[..., self.iL1], x[..., self.iL2]
        partes = [Sc, L1, L2,
                  (hp[:, None, :, None] * Sc[:, :, None, :]).reshape(m, K, -1),
                  (hp[:, None, :, None] * L1[:, :, None, :]).reshape(m, K, -1),
                  (hp[:, None, :, None] * L2[:, :, None, :]).reshape(m, K, -1)]
        if self.e is not None:
            import torch

            e = CODEBOOK[torch.from_numpy(b["cand"].astype(np.int64))].float().numpy()
            ep = ((e - self.e["mu"]) @ self.e["V"] / self.e["sd"]).astype(np.float32)
            partes.append((hp[:, None, :self.nhe, None] * ep[:, :, None, :])
                          .reshape(m, K, -1))
        X = np.concatenate(partes, -1)
        X -= X.mean(1, keepdims=True)
        y = (b["p"] - q0).astype(np.float32)
        y -= y.mean(1, keepdims=True)
        return X.reshape(m * K, -1), y.reshape(-1)


def _grupos_par(x: np.ndarray) -> dict[str, np.ndarray]:
    """Mascaras [m, 16] de la tabla condicional: un par visto (``suc``, ``largo``
    por tramos de L) contra la lista sola (un token) y ninguno."""
    suc = x[..., _col("suc")] > 0.5
    L = np.rint(x[..., _col("largo")].astype(np.float32) * 8).astype(np.int64)
    lista = x[..., _col("en_lista")] > 0.5
    par = suc | (L > 0)
    return {"suc": suc, "largo_1": L == 1, "largo_2_3": (L >= 2) & (L <= 3),
            "largo_4_8": L >= 4, "par_alguno": par, "lista_sin_par": lista & ~par,
            "ninguno": ~lista & ~par}


CORTES_J = {"j=0": (0, 0), "j=1": (1, 1), "j=2-3": (2, 3), "j=4-6": (4, 6)}
CORTES_REL = ("todos", *TRAMOS, *CORTES_J)


def _cortes(tr: np.ndarray, j: np.ndarray) -> dict[str, np.ndarray]:
    """Mascaras por posicion: todas, cada tramo y cada corte de j."""
    out = {"todos": np.ones(len(tr), bool)}
    out |= {t: tr == i for i, t in enumerate(TRAMOS)}
    out |= {n: (j >= a) & (j <= b) for n, (a, b) in CORTES_J.items()}
    return out


class TablaPares:
    """Acumula, por corte (``_cortes``) y grupo de ``_grupos_par``: candidatos y
    posiciones con la marca, suma de p y de q0 en esos candidatos, cuantos de ellos
    son el de mayor p de su posicion, y en cuantas posiciones el de mayor p tiene la
    marca."""

    CAMPOS = ("cand", "pos", "p", "q0", "mayor", "cubre")

    def __init__(self) -> None:
        self.n = {t: {g: dict.fromkeys(self.CAMPOS, 0.0) for g in GRUPOS_PAR}
                  for t in CORTES_REL}
        self.pos = dict.fromkeys(CORTES_REL, 0)

    def sumar(self, b: dict, q0: np.ndarray) -> None:
        x = b["x"]
        p = b["p"].astype(np.float64)
        top = p == p.max(-1, keepdims=True)
        imax = p.argmax(-1)
        cortes = _cortes(np.asarray(b["tramo"]), np.asarray(b["j"]))
        for gname, mk in _grupos_par(x).items():
            mt = np.take_along_axis(mk, imax[:, None], -1)[:, 0]
            for t, sel in cortes.items():
                m_ = mk[sel]
                d = self.n[t][gname]
                d["cand"] += float(m_.sum())
                d["pos"] += float(m_.any(-1).sum())
                d["p"] += float((p[sel] * m_).sum())
                d["q0"] += float((q0[sel] * m_).sum())
                d["mayor"] += float((top[sel] & m_).sum())
                d["cubre"] += float(mt[sel].sum())
        for t, sel in cortes.items():
            self.pos[t] += int(sel.sum())

    def resultado(self) -> dict:
        out = {}
        for t, gs in self.n.items():
            n = self.pos[t]
            if not n:
                continue
            out[t] = {"posiciones": n}
            for gname, d in gs.items():
                c = max(d["cand"], 1.0)
                out[t][gname] = {
                    "frac_cand": d["cand"] / (n * K), "frac_pos": d["pos"] / n,
                    "p": d["p"] / c, "q0": d["q0"] / c,
                    "p_sobre_q0": (None if d["q0"] == 0 else d["p"] / d["q0"]),
                    "es_mayor_p": d["mayor"] / c, "cubre_mayor_p": d["cubre"] / n}
        return out


def _gram(X: np.ndarray, y: np.ndarray) -> list:
    X64 = X.astype(np.float64)
    return [X64.T @ X64, X64.T @ y.astype(np.float64),
            float((y.astype(np.float64) ** 2).sum()), len(y)]


def _sumar(a: list | None, b: list) -> list:
    return b if a is None else [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]


def _ridge(G: list, idx: np.ndarray, lam: float) -> np.ndarray:
    """w (crudo) del ridge sobre las columnas ``idx`` estandarizadas (las columnas ya
    estan centradas); lam relativo a la diagonal estandarizada (1 por columna)."""
    A, b, n = G[0][np.ix_(idx, idx)], G[1][idx], max(G[3], 1)
    sd = np.sqrt(np.maximum(np.diag(A) / n, 1e-24))
    As = A / np.outer(sd, sd) / n
    v = np.linalg.solve(As + lam * np.eye(len(idx)), b / sd / n)
    return v / sd


def _sse(G: list, idx: np.ndarray, w: np.ndarray) -> float:
    return G[2] - 2 * w @ G[1][idx] + w @ G[0][np.ix_(idx, idx)] @ w


def _elegir(Gf: list, Gv: list, idx: np.ndarray) -> float:
    return min(LAMBDAS, key=lambda lam: _sse(Gv, idx, _ridge(Gf, idx, lam)))


def _con_intercepto(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X, np.ones((len(X), 1), X.dtype)], -1)


def _ajuste_pos(Xf, yf, Xv, yv, Xa):
    """Ridge con intercepto (sin penalizar el intercepto: columnas centradas con las
    medias del ajuste); lam elegido en la particion interna. Devuelve la prediccion
    en lo apartado."""
    mu, my = Xf.mean(0), yf.mean()

    def G(X, y):
        Z = np.asarray(X - mu, np.float64)
        yy = np.asarray(y - my, np.float64)
        return [Z.T @ Z, Z.T @ yy, float((yy ** 2).sum()), len(y)]
    idx = np.arange(Xf.shape[1])
    lam = _elegir(G(Xf, yf), G(Xv, yv), idx)
    Xt, yt = np.concatenate([Xf, Xv]), np.concatenate([yf, yv])
    mu, my = Xt.mean(0), yt.mean()
    w = _ridge(G(Xt, yt), idx, lam)
    return (Xa - mu) @ w + my, lam


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30))


def _auc(y01: np.ndarray, score: np.ndarray) -> float | None:
    pos_, neg = score[y01 > 0.5], score[y01 <= 0.5]
    if not len(pos_) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.concatenate([pos_, neg]))) + 1
    return float((r[:len(pos_)].sum() - len(pos_) * (len(pos_) + 1) / 2)
                 / (len(pos_) * len(neg)))


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _dist(v: np.ndarray) -> dict:
    v = np.asarray(v, np.float64).reshape(-1)
    q = np.percentile(v, [1, 25, 50, 75, 99])
    return {"media": float(v.mean()), "desvio": float(v.std()),
            "p1": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p99": float(q[4]),
            "no_cero": float((v != 0).mean())}


def relacion(pos: dict, frac: float = 0.2, semilla: int = 0,
             n_ajuste: int = 60000, parte: int = 1024) -> dict:
    """El analisis de ``--relacion`` sobre posiciones con ``h`` (ver arriba)."""
    rng = np.random.default_rng(semilla)
    M = len(pos["s"])
    ent, ap = apartar(pos, frac)
    R = Relacion(pos, ent, semilla)
    # ajuste: una muestra de entrenar, partida por pedido (los mas recientes de la
    # muestra validan lam)
    i_ent = np.flatnonzero(ent)
    i_aj = np.sort(rng.choice(i_ent, min(n_ajuste, len(i_ent)), replace=False))
    sub = _tomar(pos, i_aj)
    f_in, v_in = apartar(sub, 0.2)
    i_ap = np.flatnonzero(ap)

    def recorrer(indices):
        for i in range(0, len(indices), parte):
            sl = indices[i:i + parte]
            b = _tomar(pos, sl)
            q0 = _q0(b)
            yield sl, b, q0, R.hp(b)

    # 1) Gram de los candidatos y filas de posicion para el ajuste
    Gf = Gv = None
    filas = {"f": [], "v": []}
    for parte_, idx_ in (("f", i_aj[f_in]), ("v", i_aj[v_in])):
        for sl, b, q0, hp in recorrer(idx_):
            X, y = R.candidatos(b, q0, hp)
            g = _gram(X, y)
            if parte_ == "f":
                Gf = _sumar(Gf, g)
            else:
                Gv = _sumar(Gv, g)
            filas[parte_].append((_fila_rel(b, q0), hp,
                                  np.minimum(b["p"], q0).sum(-1),
                                  (b["j"].astype(np.int64)
                                   < b["ns"].astype(np.int64) - 1).astype(np.float32)))
    pesos_y = {}
    for nombre, gr in {**MODELOS_Y, **{f"todo-{x}": tuple(z for z in GRUPOS_Y
                                                        if z != x)
                                       for x in GRUPOS_Y}}.items():
        idx = np.concatenate([R.rangos[z] for z in gr])
        if not len(idx):
            continue
        lam = _elegir(Gf, Gv, idx)
        Gt = _sumar(Gf, Gv)
        pesos_y[nombre] = (idx, _ridge(Gt, idx, lam), lam)
    # 2) lo apartado: error por posicion de cada modelo, correlaciones y filas
    se = {n: [] for n in pesos_y}
    sst, ped, tr = [], [], []
    techo_p, techo_f, techo_otro, techo_j = [], [], [], []
    tabla_par = TablaPares()
    filas_a = []
    nombres_c = ["lq0", *FMT.SENALES_VIVO]
    acc_c = np.zeros((len(nombres_c), 3))      # sum xy, sum xx, sum yy (centrados)
    muestra_c = []
    for sl, b, q0, hp in recorrer(i_ap):
        X, y = R.candidatos(b, q0, hp)
        m = len(sl)
        for n, (idx, w, _) in pesos_y.items():
            r_ = (y - X[:, idx] @ w).reshape(m, K)
            se[n].append((r_.astype(np.float64) ** 2).sum(-1))
        sst.append((y.reshape(m, K).astype(np.float64) ** 2).sum(-1))
        ped.append(b["pedido"])
        tr.append(np.asarray(b["tramo"]))
        lq0 = np.maximum(np.log(np.maximum(q0, 1e-30)), -30.0) / 10.0
        xc = np.concatenate([lq0[..., None], b["x"].astype(np.float32)], -1)
        xc = xc - xc.mean(1, keepdims=True)
        yc = y.reshape(m, K, 1)
        acc_c[:, 0] += (xc * yc).sum((0, 1))
        acc_c[:, 1] += (xc ** 2).sum((0, 1))
        acc_c[:, 2] += float((yc ** 2).sum())
        if len(muestra_c) < 40:
            muestra_c.append(np.concatenate([lq0[..., None],
                                             b["x"].astype(np.float32)], -1))
        tabla_par.sumar(b, q0)
        techo_p.append(b["p"].astype(np.float64).sum(-1))
        techo_f.append(np.where(q0 > 0, 0.0, b["p"]).astype(np.float64).sum(-1))
        techo_otro.append(b["p"].argmax(-1) != q0.argmax(-1))
        techo_j.append(np.asarray(b["j"]))
        filas_a.append((_fila_rel(b, q0), hp, np.minimum(b["p"], q0).sum(-1),
                        (b["j"].astype(np.int64)
                         < b["ns"].astype(np.int64) - 1).astype(np.float32)))
    se = {n: np.concatenate(v) for n, v in se.items()}
    sst, ped, tr = np.concatenate(sst), np.concatenate(ped), np.concatenate(tr)
    out: dict = {"posiciones": int(M), "entrenar": int(ent.sum()),
                 "apartadas": int(ap.sum()),
                 "pedidos_apartados": int(len(np.unique(ped))),
                 "h_varianza": {str(n): float(R.h["acum"][min(n, len(R.h["acum"]))
                                                          - 1]) for n in (8, 32, 64)},
                 "h_desvio_pc": R.h["sd"].tolist(),
                 "e_varianza_16": (None if R.e is None
                                   else float(R.e["acum"][min(16, len(R.e["acum"]))
                                                          - 1])),
                 "lambdas": {}}

    def r2y(n, m_=None):
        m_ = slice(None) if m_ is None else m_
        return float(1 - se[n][m_].sum() / max(sst[m_].sum(), 1e-30))
    out["y_r2"] = {"todos": {n: r2y(n) for n in MODELOS_Y if n in se}}
    for i, t in enumerate(TRAMOS):
        m_ = tr == i
        if m_.any():
            out["y_r2"][t] = {n: r2y(n, m_) for n in MODELOS_Y if n in se}
    escala = max(sst.mean(), 1e-30)
    out["y_aporte"] = {}
    for g_ in GRUPOS_Y:
        n = f"todo-{g_}"
        if n in se and "todo" in se:
            out["y_aporte"][g_] = dif_pareada(se[n] / escala, se["todo"] / escala, ped)
    # el mismo aporte propio dentro de cada tramo (R2 del tramo)
    out["y_aporte_tramo"] = {}
    for i, t in enumerate(TRAMOS):
        m_ = tr == i
        if not m_.any() or "todo" not in se:
            continue
        esc_t = max(sst[m_].mean(), 1e-30)
        out["y_aporte_tramo"][t] = {
            g_: dif_pareada(se[f"todo-{g_}"][m_] / esc_t, se["todo"][m_] / esc_t,
                            ped[m_])
            for g_ in GRUPOS_Y if f"todo-{g_}" in se}
    out["pares"] = tabla_par.resultado()
    out["lambdas"] = {n: v[2] for n, v in pesos_y.items()}
    # techo: sin capa, la aceptacion esperada; con q = p restringida a los 16, sum p;
    # y la masa de p en candidatos que el filtro del borrador deja con q0 = 0
    # (los disponibles, sum p - sum min(p, q0), partidos por si el de mayor p es otro
    # que el de mayor q0 o el mismo con menos masa; las dos partes suman el total)
    sp_, pf_ = np.concatenate(techo_p), np.concatenate(techo_f)
    otro_ = np.concatenate(techo_otro)
    a0_ = np.concatenate([x[2] for x in filas_a])
    disp_ = sp_ - a0_
    out["techo"] = {}
    for t, m_ in _cortes(tr, np.concatenate(techo_j)).items():
        if m_.any():
            out["techo"][t] = {"posiciones": int(m_.sum()),
                               "sin_capa": float(a0_[m_].mean()),
                               "techo_16": float(sp_[m_].mean()),
                               "p_filtrada": float(pf_[m_].mean()),
                               "frac_otro": float(otro_[m_].mean()),
                               "disp_otro": float((disp_ * otro_)[m_].mean()),
                               "disp_mismo": float((disp_ * ~otro_)[m_].mean())}
    out["y_corr"] = {n: (None if acc_c[i, 1] == 0 else
                         float(acc_c[i, 0] / np.sqrt(acc_c[i, 1] * acc_c[i, 2])))
                     for i, n in enumerate(nombres_c)}
    # 3) a(j) y el resultado real por posicion
    Ff, Hf, af, rf = (np.concatenate([x[i] for x in filas["f"]]) for i in range(4))
    Fv, Hv, av, rv = (np.concatenate([x[i] for x in filas["v"]]) for i in range(4))
    Fa, Ha, aa, ra = (np.concatenate([x[i] for x in filas_a]) for i in range(4))
    conj = {"fila": (Ff, Fv, Fa), "H": (Hf, Hv, Ha),
            "fila+H": (np.concatenate([Ff, Hf], 1), np.concatenate([Fv, Hv], 1),
                       np.concatenate([Fa, Ha], 1))}
    out["a_r2"], out["real_auc"], pred_a = {}, {}, {}
    for n, (xf, xv, xa) in conj.items():
        pa, lam = _ajuste_pos(xf, af, xv, av, xa)
        pred_a[n] = pa
        out["a_r2"][n] = {"todos": _r2(aa, pa)}
        for i, t in enumerate(TRAMOS):
            m_ = tr == i
            if m_.sum() > 1:
                out["a_r2"][n][t] = _r2(aa[m_], pa[m_])
        pr, _ = _ajuste_pos(xf, rf, xv, rv, xa)
        out["real_auc"][n] = _auc(ra, pr)
    va = max(aa.var(), 1e-30)
    out["a_aporte_H"] = dif_pareada((aa - pred_a["fila"]) ** 2 / va,
                                    (aa - pred_a["fila+H"]) ** 2 / va, ped)
    nombres_f = (["q_max", "entropia"] + [f"j{i}" for i in range(P)]
                 + [f"tramo_{t}" for t in TRAMOS]
                 + [f"media_{n}" for n in FMT.SENALES_VIVO])
    out["fila_corr"] = {n: {"a": _corr(Fa[:, i], aa), "real": _corr(Fa[:, i], ra)}
                        for i, n in enumerate(nombres_f)}
    out["h_corr"] = {f"pc{i}": {"a": _corr(Ha[:, i], aa), "real": _corr(Ha[:, i], ra)}
                     for i in range(Ha.shape[1])}
    # 4) redundancia: las 8 primeras componentes desde las senales de fila, y q_max
    # y entropia desde H
    out["pc_desde_fila"] = {}
    for i in range(min(8, Ha.shape[1])):
        p_, _ = _ajuste_pos(Ff, Hf[:, i], Fv, Hv[:, i], Fa)
        out["pc_desde_fila"][f"pc{i}"] = _r2(Ha[:, i], p_)
    out["fila_desde_h"] = {}
    for i, n in ((0, "q_max"), (1, "entropia")):
        p_, _ = _ajuste_pos(Hf, Ff[:, i], Hv, Fv[:, i], Ha)
        out["fila_desde_h"][n] = _r2(Fa[:, i], p_)
    # 5) distribuciones (muestra de lo apartado)
    mc = np.concatenate(muestra_c).reshape(-1, len(nombres_c))
    out["dist_candidato"] = {n: _dist(mc[:, i]) for i, n in enumerate(nombres_c)}
    out["dist_fila"] = {n: _dist(Fa[:, i]) for i, n in enumerate(nombres_f)}
    hn = np.linalg.norm(FMT.h_float32(pos["h"][i_ap[:20000]]), axis=-1)
    out["dist_h_norma"] = _dist(hn)
    return out


def _ic_txt(x: dict) -> str:
    c = x.get("ic95")
    return (f"{x['dif']:+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]" if c and x.get("dif")
            is not None else "-")


def filas_relacion(r: dict) -> None:
    def f4(v):
        return "-" if v is None else f"{v:.4f}"
    _fila(f"relacion datos: {r['posiciones']} posiciones, entrenar {r['entrenar']}, "
          f"apartadas {r['apartadas']} ({r['pedidos_apartados']} pedidos); h: "
          f"varianza explicada por 8/32/64 componentes "
          + "/".join(f"{r['h_varianza'][k]:.3f}" for k in ("8", "32", "64"))
          + f"; successor_codebook[cand] por 16: {f4(r['e_varianza_16'])}")
    for t, d in r["y_r2"].items():
        _fila(f"relacion y = p - q0 por candidato, R2 en lo apartado ({t}): "
              + ", ".join(f"{n} {v:.4f}" for n, v in d.items()))
    _fila("relacion aporte propio a y (R2 de todo menos sin el grupo, IC95 por "
          "pedido): "
          + ", ".join(f"{g} {_ic_txt(x)}" for g, x in r["y_aporte"].items()))
    for t, d in r["y_aporte_tramo"].items():
        _fila(f"relacion aporte propio a y ({t}): "
              + ", ".join(f"{g} {_ic_txt(x)}" for g, x in d.items()))
    for t, d in r["pares"].items():
        def g_txt(n, v):
            pq = "-" if v["p_sobre_q0"] is None else f"{v['p_sobre_q0']:.2f}"
            return (f"{n}: cand {100 * v['frac_cand']:.2f} %, pos "
                    f"{100 * v['frac_pos']:.1f} %, p {v['p']:.4f} q0 {v['q0']:.4f} "
                    f"(p/q0 {pq}), es el de mayor p {100 * v['es_mayor_p']:.1f} %, "
                    f"el de mayor p la tiene en {100 * v['cubre_mayor_p']:.1f} % "
                    "de las posiciones")
        _fila(f"relacion pares ({t}, {d['posiciones']} posiciones): "
              + "; ".join(g_txt(n, v) for n, v in d.items() if n != "posiciones"))
    for n, d in r["a_r2"].items():
        _fila(f"relacion a(j) R2 en lo apartado con {n}: "
              + ", ".join(f"{t} {v:.4f}" for t, v in d.items())
              + f"; AUC del resultado real {f4(r['real_auc'][n])}")
    for t, d in r["techo"].items():
        _fila(f"relacion techo ({t}, {d['posiciones']} posiciones): sin capa "
              f"{d['sin_capa']:.4f}; techo entre los 16 (q = p en los 16) "
              f"{d['techo_16']:.4f}: disponibles {d['techo_16'] - d['sin_capa']:+.4f}; "
              f"masa de p en candidatos con q0 = 0 (filtrados por el borrador) "
              f"{d['p_filtrada']:.4f}; el de mayor p no es el de mayor q0 en "
              f"{100 * d['frac_otro']:.1f} % de las posiciones: disponibles ahi "
              f"{d['disp_otro']:+.4f}, donde es el mismo con menos masa "
              f"{d['disp_mismo']:+.4f}")
    _fila(f"relacion aporte propio de H a a(j): {_ic_txt(r['a_aporte_H'])}")
    _fila("relacion redundancia: R2 de las componentes de H desde las senales de fila "
          + ", ".join(f"{n} {v:.3f}" for n, v in r["pc_desde_fila"].items())
          + "; desde H: " + ", ".join(f"{n} {v:.3f}"
                                     for n, v in r["fila_desde_h"].items()))
    top = sorted(((n, v) for n, v in r["y_corr"].items() if v is not None),
                 key=lambda x: -abs(x[1]))[:8]
    _fila("relacion correlacion con y (centrado por posicion), las mayores: "
          + ", ".join(f"{n} {v:+.3f}" for n, v in top))
    th = sorted(((n, v["a"], v["real"]) for n, v in r["h_corr"].items()
                 if v["a"] is not None), key=lambda x: -abs(x[1]))[:6]
    _fila("relacion componentes de H con a(j) / real, las mayores: "
          + ", ".join(f"{n} {a:+.3f}/{'-' if b is None else f'{b:+.3f}'}"
                      for n, a, b in th))
    dist = {**r["dist_candidato"], **r["dist_fila"]}
    casi = [n for n, d in dist.items() if d["no_cero"] < 0.01 or d["desvio"] < 1e-3]
    des = sorted((d["desvio"], n) for n, d in dist.items() if d["desvio"] > 0)
    _fila(f"relacion distribuciones: casi constantes {casi or 'ninguna'}; desvio "
          f"menor {des[0][1]} {des[0][0]:.3g}, mayor {des[-1][1]} {des[-1][0]:.3g}; "
          f"norma de h por posicion p1 {r['dist_h_norma']['p1']:.1f} p50 "
          f"{r['dist_h_norma']['p50']:.1f} p99 {r['dist_h_norma']['p99']:.1f}; "
          f"desvio de las componentes de H {r['h_desvio_pc'][0]:.2f} .. "
          f"{r['h_desvio_pc'][-1]:.2f} (tabla en relacion.json)")


def relacionar(a, salida: pathlib.Path) -> dict:
    """``--relacion DIR``: ``relacion`` sobre los fragmentos con h de la carpeta."""
    exigir_senales("relacion", (*S_CAND, *L1_CAND, *L2_CAND, "suc", "largo",
                                "en_lista"))
    if a.borrador:
        cargar_codebook(a.borrador)
    lector = Lector(pathlib.Path(a.relacion))
    bloques, sin_h = [], 0
    while True:
        frs = lector.nuevos(tope=1_000_000)
        if not frs:
            break
        for fr in frs:
            if FMT.CAMPO_H not in fr:
                sin_h += 1
                continue
            bloques.append(posiciones(juntar([fr]), a.G)[0])
    pos = concatenar(bloques)
    _fila(f"relacion {a.relacion}: {len(pos.get('p', ()))} posiciones verificadas con "
          f"pedido y h; fragmentos sin h {sin_h}; successor_codebook "
          f"{'de ' + a.borrador if a.borrador else 'sin cargar (sin H x E)'}")
    if not len(pos.get("p", ())):
        raise SystemExit(2)
    r = relacion(pos, a.apartar, a.semilla)
    filas_relacion(r)
    (salida / "relacion.json").write_text(json.dumps(r, indent=1, default=float))
    return r


# --- cola descartada (``--cola``) ----------------------------------------------------
# En un paso con rechazo en r (= ns - 1 < nb - 1) el borrador recorrio r + 1 .. nb - 1
# y eso se descarta. Con lo emitido de los pasos siguientes del mismo pedido (emit[:ns],
# aceptados + correccion o bonificacion) se rearma el texto y se compara cada token de
# la cola con el del mismo lugar y con los de un lugar antes o despues. Solo cuentan
# los pasos seguidos de una cadena sin huecos: el paso siguiente del pedido es el
# paso del engine + 1 (un paso sin borrador o una fila descartada por la captura no
# tienen fila y cortan la cadena).
DIST_COLA = ("1", "2", "3+")


def cola(d: dict) -> dict:
    """La medicion de ``--cola`` sobre los arreglos de ``juntar``."""
    m = d["meta"]
    nb = np.minimum(m["nb"].astype(np.int64), P)
    ns = m["ns"].astype(np.int64)
    cand = d["cand"].astype(np.int64)
    idx = d["idx"].astype(np.int64)
    eleg = np.where(idx >= 0, np.take_along_axis(cand, np.maximum(idx, 0)[..., None],
                                                 2)[..., 0], -1)
    vivas = (m["grupo"] == GRUPO_VIVO) & (m["pedido"] >= 0)
    lim = np.minimum(ns, nb)
    lp_ok = ~np.isnan(d["lp"]).all(-1)                     # [n, P]
    jj = np.arange(P)[None, :]
    cola_m = vivas[:, None] & (jj >= ns[:, None]) & (jj < nb[:, None])
    out: dict = {
        "filas": int(vivas.sum()),
        "verificadas_por_paso": float(lim[vivas].mean()) if vivas.any() else 0.0,
        "sin_usar_por_paso": float((nb - lim)[vivas].mean()) if vivas.any() else 0.0,
        "pasos_con_cola": float((vivas & (ns < nb)).mean()) if len(m) else 0.0,
        "lp_en_cola": (float(lp_ok[cola_m].mean()) if cola_m.any() else None),
        "lp_en_verificadas": float(lp_ok[vivas[:, None] & (jj < lim[:, None])].mean())
        if vivas.any() else None,
    }
    cuenta = {t: {dd: [0, 0, 0] for dd in DIST_COLA} for t in ("todos", *TRAMOS)}
    seguidas = cortadas = sin_texto = 0
    for ped in np.unique(m["pedido"][vivas]):
        filas = np.flatnonzero(vivas & (m["pedido"] == ped))
        filas = filas[np.lexsort((d["orden"][filas], m["paso"][filas]))]
        texto: list[int] = []
        base = np.zeros(len(filas), np.int64)
        tramo_ok = np.ones(len(filas), bool)    # la cadena sigue sin huecos
        for i, f in enumerate(filas):
            base[i] = len(texto)
            texto.extend(int(t) for t in d["emit"][f, :ns[f]])
            if i and m["paso"][f] != m["paso"][filas[i - 1]] + 1:
                tramo_ok[i] = False
        # fin de la cadena sin huecos que empieza en cada fila
        fin = np.zeros(len(filas), np.int64)
        hasta = len(texto)
        for i in range(len(filas) - 1, -1, -1):
            fin[i] = hasta
            if not tramo_ok[i]:
                hasta = base[i]
        for i, f in enumerate(filas):
            r = ns[f] - 1
            if not (0 <= r < nb[f] - 1):
                continue
            for j in range(r + 1, nb[f]):
                pos_ = base[i] + j
                if pos_ + 1 >= fin[i]:
                    # sin texto siguiente: corta un hueco o se acaba lo capturado
                    if fin[i] < len(texto):
                        cortadas += 1
                    else:
                        sin_texto += 1
                    continue
                seguidas += 1
                tok = int(eleg[f, j])
                dd = DIST_COLA[min(j - r, 3) - 1]
                igual = tok == texto[pos_]
                corrido = tok in (texto[pos_ - 1], texto[pos_ + 1])
                for t in ("todos", TRAMOS[int(m["tramo"][f, j])]):
                    c = cuenta[t][dd]
                    c[0] += 1
                    c[1] += int(igual)
                    c[2] += int(corrido)
    out["cola_comparadas"] = seguidas
    out["cola_sin_texto"] = sin_texto
    out["cola_cortadas"] = cortadas
    out["por_tramo"] = {t: {dd: {"n": c[0], "mismo_lugar": c[1] / max(c[0], 1),
                                 "corrido_1": c[2] / max(c[0], 1)}
                            for dd, c in ds.items()}
                        for t, ds in cuenta.items()}
    return out


# ``--cola N`` en el entrenador: las posiciones r + 1 .. r + N tras el rechazo entran a
# lo que se entrena con w_d = la coincidencia medida (``cola``, en la ventana) del
# token del borrador a distancia d con el texto real en el mismo lugar, por tramo
# (con menos de COLA_MIN tokens en el tramo, la del total). Lo apartado y la
# comparacion contra la servida siguen solo con posiciones verificadas.
FILAS_COLA = ("meta", "cand", "idx", "emit", "lp", "orden")
COLA_MIN = 200


def pesos_cola(filas: list[dict], n: int, fuera: np.ndarray | None = None
               ) -> tuple[np.ndarray, dict]:
    """(w [tramos, n], la medicion de ``cola`` sobre las filas de la ventana);
    ``fuera``: bool por fila (las apartadas), que no entran a la medicion."""
    d = {k: np.concatenate([f[k] for f in filas]) for k in FILAS_COLA}
    if fuera is not None:
        d = {k: v[~fuera] for k, v in d.items()}
    cm = cola(d)
    w = np.zeros((len(TRAMOS), n), np.float32)
    for i, t in enumerate(TRAMOS):
        for dd in range(1, n + 1):
            clave = DIST_COLA[min(dd, 3) - 1]
            v = cm["por_tramo"][t][clave]
            if v["n"] < COLA_MIN:
                v = cm["por_tramo"]["todos"][clave]
            w[i, dd - 1] = v["mismo_lugar"]
    return w, cm


def con_cola(Pe: dict, Pc: dict, w: np.ndarray) -> dict:
    """Lo que se entrena: las verificadas con peso 1 y la cola con ``w``."""
    a = {**Pe, "peso": np.ones(len(Pe["p"]), np.float32)}
    b = {**{k: Pc[k] for k in Pe}, "peso": np.asarray(w, np.float32)}
    return concatenar([a, b])


def comparar_gemelas(gem: dict, Pa: dict) -> dict:
    """Las gemelas en lo apartado verificado: cada una contra la primera (GF - G0,
    GT - G0) con IC95 por pedido, en total y por corte de j; y por gemela, la
    aceptacion, min(p, q) en los candidatos que el filtro deja afuera sin capa
    (q0 = 0), el % de posiciones con alguno de ellos adentro y el % de |g| en el
    tope."""
    ped = Pa["pedido"]
    jj = np.asarray(Pa["j"], np.int64)
    M = len(Pa["p"])
    fuera = ~np.isfinite(_filtrar_partes(Pa, np.zeros((M, K), np.float32),
                                         np.arange(M)))
    p = Pa["p"].astype(np.float64)
    out: dict = {"por_gemela": {}, "difs": {}}
    acep = {}
    for nom, w in gem.items():
        g = g_de(w, Pa)
        q = np.exp(_filtrar_partes(Pa, g, np.arange(M)).astype(np.float64))
        acep[nom] = np.minimum(p, q).sum(1)
        out["por_gemela"][nom] = {
            "aceptacion": float(acep[nom].mean()),
            "min_pq_filtrados": float(np.where(fuera, np.minimum(p, q), 0.0)
                                      .sum(1).mean()),
            "con_rescate": float((fuera & (q > 0)).any(1).mean()),
            "tope": float((np.abs(g) >= Pa["G"][:, None]).mean()),
        }
    noms = list(gem)
    for x, y in ((x, noms[0]) for x in noms[1:]):
        d = {"todos": dif_pareada(acep[x], acep[y], ped)}
        for c, (lo, hi) in CORTES_J.items():
            m_ = (jj >= lo) & (jj <= hi)
            if m_.any():
                d[c] = dif_pareada(acep[x][m_], acep[y][m_], ped[m_])
        out["difs"][f"{x} - {y}"] = d
    return out


def colas(a, salida: pathlib.Path) -> dict:
    """``--medir-cola DIR``: ``cola`` sobre los fragmentos de la carpeta."""
    lector = Lector(pathlib.Path(a.medir_cola))
    frs = []
    while True:
        nuevos = lector.nuevos(tope=1_000_000)
        if not nuevos:
            break
        frs.extend(nuevos)
    if not frs:
        _fila(f"cola {a.medir_cola}: sin fragmentos")
        raise SystemExit(2)
    r = cola(juntar(frs))
    lp_c = "-" if r["lp_en_cola"] is None else f"{100 * r['lp_en_cola']:.1f} %"
    _fila(f"cola {a.medir_cola}: {r['filas']} pasos; posiciones verificadas por paso "
          f"{r['verificadas_por_paso']:.2f}, propuestas sin verificar (cola) por paso "
          f"{r['sin_usar_por_paso']:.2f}; pasos con cola "
          f"{100 * r['pasos_con_cola']:.1f} %; log p del Qwen4 presente en la cola "
          f"{lp_c} (en las verificadas "
          f"{100 * (r['lp_en_verificadas'] or 0):.1f} %); posiciones de cola "
          f"comparadas {r['cola_comparadas']}, sin texto siguiente "
          f"{r['cola_sin_texto']}, con un hueco de captura {r['cola_cortadas']}")
    for t, ds in r["por_tramo"].items():
        _fila(f"cola ({t}): " + "; ".join(
            f"distancia {dd}: {v['n']} tokens, mismo lugar "
            f"{100 * v['mismo_lugar']:.1f} %, corrido un lugar "
            f"{100 * v['corrido_1']:.1f} %" for dd, v in ds.items()))
    (salida / "cola.json").write_text(json.dumps(r, indent=1, default=float))
    return r

# --- --filtro: lo que cortan los filtros del borrador --------------------------------
FILTRO_TOPES = 64.0     # hasta cuantos topes se busca la subida que hace entrar
FILTRO_PARTE = 20_000   # filas por parte (los filtros arman [m, 16, 16])
CLAVES_FILTRO = ("s", "p", "g_serv", "flag", "n", "temp", "tau", "G", "rep", "frec",
                 "pres", "min_p", "top_k", "top_p", "version", "pedido")


def _filtrar_partes(pos: dict, g: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """log q [m, 16] de las filas ``sel`` con g [m, 16], por partes."""
    out = []
    for i in range(0, len(sel), FILTRO_PARTE):
        s_ = sel[i:i + FILTRO_PARTE]
        out.append(log_q(_tomar(pos, s_), g[i:i + FILTRO_PARTE]))
    return np.concatenate(out) if out else np.zeros((0, K), np.float32)


def _entra(pos: dict, k: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """bool [m]: el candidato ``k`` de cada fila pasa los filtros si su s' sube
    ``delta`` (el resto igual; penalizaciones y filtros como el servicio)."""
    s = pos["s"].copy()
    s[np.arange(len(k)), k] += delta
    sp = B.penalizar(s, pos["flag"], pos["n"], pos["rep"], pos["frec"], pos["pres"])
    sf = B.filtrar(sp, pos["temp"], pos["top_k"], pos["top_p"], pos["min_p"])
    return np.isfinite(sf[np.arange(len(k)), k])


def filtro(pos: dict) -> dict:
    """Lo que los filtros del borrador (min_p por j, top_k, top_p sobre s'/T)
    dejan afuera, en las posiciones verificadas:

    * techo libre (sum p en los 16) contra techo con el conjunto que deja pasar
      el filtro sin capa fijo (sum p en los de q0 > 0);
    * por version servida (``meta.version``, con la g capturada): la masa de q en
      los candidatos con q0 = 0 (los que la capa hizo entrar) y la p que habia;
    * por posicion con algun candidato filtrado con p > 0: cuanto tendria que
      subir el s' del filtrado de mayor p (solo el, el resto igual) para pasar
      los filtros, en topes (tau T G: lo maximo que la capa mueve un puntaje)."""
    M = len(pos["s"])
    todas = np.arange(M)
    lq0 = _filtrar_partes(pos, np.zeros((M, K), np.float32), todas)
    fuera = ~np.isfinite(lq0)
    p = pos["p"].astype(np.float64)
    q0 = np.exp(lq0.astype(np.float64))
    a0 = np.minimum(p, q0).sum(1)
    out: dict = {
        "posiciones": M, "pedidos": int(len(np.unique(pos["pedido"]))),
        "techo_libre": float(p.sum(1).mean()),
        "techo_fijo": float(np.where(fuera, 0.0, p).sum(1).mean()),
        "p_filtrada": float(np.where(fuera, p, 0.0).sum(1).mean()),
        "con_filtrado": float(fuera.any(1).mean()),
        "aceptacion_sin": float(a0.mean()),
        "usa_min_p": float((pos["min_p"] > 0).mean()),
        "usa_top_p": float((pos["top_p"] < 1).mean()),
        "usa_top_k": float(((pos["top_k"] > 0) & (pos["top_k"] < K)).mean()),
    }
    gs = pos["g_serv"].astype(np.float32)
    q = np.exp(_filtrar_partes(pos, gs, todas).astype(np.float64))
    out["versiones"] = {}
    for v in np.unique(pos["version"]).tolist():
        m_ = pos["version"] == v
        fu, qv, pv = fuera[m_], q[m_], p[m_]
        out["versiones"][int(v)] = {
            "posiciones": int(m_.sum()),
            "pedidos": int(len(np.unique(pos["pedido"][m_]))),
            "q_en_filtrados": float(np.where(fu, qv, 0.0).sum(1).mean()),
            "p_en_filtrados": float(np.where(fu, pv, 0.0).sum(1).mean()),
            "p_en_rescatados": float(np.where(fu & (qv > 0), pv, 0.0).sum(1).mean()),
            "min_pq_en_filtrados": float(np.where(fu, np.minimum(pv, qv), 0.0)
                                         .sum(1).mean()),
            "con_rescate": float((fu & (qv > 0)).any(1).mean()),
            "aceptacion_servida": float(np.minimum(pv, qv).sum(1).mean()),
            "aceptacion_sin": float(a0[m_].mean()),
            "g_max": float(np.abs(gs[m_]).max()) if m_.any() else 0.0,
        }
    # cuanto tendria que subir el filtrado de mayor p
    sel = np.nonzero((fuera & (p > 0)).any(1))[0]
    us, llegan = [], 0
    for i in range(0, len(sel), FILTRO_PARTE):
        s_ = sel[i:i + FILTRO_PARTE]
        ps = _tomar(pos, s_)
        k = np.argmax(np.where(fuera[s_], p[s_], -1.0), 1)
        unidad = (ps["tau"] * ps["temp"] * ps["G"]).astype(np.float32)
        lo = np.zeros(len(s_), np.float32)
        hi = unidad * np.float32(FILTRO_TOPES)
        llega = _entra(ps, k, hi)
        for _ in range(30):
            mid = (lo + hi) / np.float32(2)
            e = _entra(ps, k, mid)
            hi, lo = np.where(e, mid, hi), np.where(e, lo, mid)
        us.append((hi / unidad)[llega])
        llegan += int(llega.sum())
    u = np.concatenate(us) if us else np.zeros(0, np.float32)
    out["subir"] = {
        "posiciones": int(len(sel)), "llegan": llegan,
        "p_del_filtrado": float(np.where(fuera, p, -1.0)[sel].max(1).mean())
        if len(sel) else None,
        "p50": float(np.percentile(u, 50)) if len(u) else None,
        "p90": float(np.percentile(u, 90)) if len(u) else None,
        "hasta_1_tope": float((u <= 1).mean()) if len(u) else None,
    }
    return out


def filtros(a, salida: pathlib.Path) -> dict:
    """``--filtro DIR``: ``filtro`` sobre los fragmentos de la carpeta (tambien
    capturados con otra version de las senales: no las usa)."""
    lector = Lector(pathlib.Path(a.filtro), x_otra_version=True)
    # fragmento por fragmento, sin h ni x: solo lo que la medicion usa
    partes = []
    while True:
        nuevos = lector.nuevos(tope=1)
        if not nuevos:
            break
        for fr in nuevos:
            fr.pop(FMT.CAMPO_H, None)
            p_, _ = posiciones(juntar([fr]), a.G)
            partes.append({k: p_[k] for k in CLAVES_FILTRO})
    if not partes:
        _fila(f"filtro {a.filtro}: sin fragmentos")
        raise SystemExit(2)
    pos = concatenar(partes)
    r = filtro(pos)

    def pc(x):
        return "-" if x is None else f"{100 * x:.1f} %"

    _fila(f"filtro {a.filtro}: {r['posiciones']} posiciones, {r['pedidos']} pedidos; "
          f"techo libre {r['techo_libre']:.4f}, con lo que deja pasar el filtro sin "
          f"capa fijo {r['techo_fijo']:.4f} (p filtrada {r['p_filtrada']:.4f}, "
          f"posiciones con algo filtrado {pc(r['con_filtrado'])}); aceptacion sin "
          f"capa {r['aceptacion_sin']:.4f}; pedidos con min_p {pc(r['usa_min_p'])}, "
          f"top_p {pc(r['usa_top_p'])}, top_k < 16 {pc(r['usa_top_k'])}")
    for v, x in r["versiones"].items():
        _fila(f"filtro version {v}: {x['posiciones']} posiciones, {x['pedidos']} "
              f"pedidos; q en los filtrados sin capa {x['q_en_filtrados']:.4f} (p "
              f"ahi {x['p_en_filtrados']:.4f}, en los que entraron "
              f"{x['p_en_rescatados']:.4f}, min(p, q) {x['min_pq_en_filtrados']:.4f}; "
              f"posiciones con alguno adentro {pc(x['con_rescate'])}); aceptacion "
              f"servida {x['aceptacion_servida']:.4f} contra sin capa "
              f"{x['aceptacion_sin']:.4f}; |g| max {x['g_max']:.2f}")
    s = r["subir"]
    p50 = "-" if s["p50"] is None else f"{s['p50']:.2f}"
    p90 = "-" if s["p90"] is None else f"{s['p90']:.2f}"
    _fila(f"filtro subir: {s['posiciones']} posiciones con un filtrado con p > 0 "
          f"(p del de mayor p {s['p_del_filtrado'] or 0:.4f}); para que entre, su s' "
          f"tiene que subir p50 {p50} topes, p90 {p90} (tope = tau T G); hasta 1 "
          f"tope {pc(s['hasta_1_tope'])}; no entran con {FILTRO_TOPES:.0f} topes "
          f"{s['posiciones'] - s['llegan']}")
    (salida / "filtro.json").write_text(json.dumps(r, indent=1, default=float))
    return r


# --- --nuevas: senales candidatas nuevas (``corrector_nuevas``) --------------------
NUEVAS_PARTE = 2048


def _cn():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from vivo import corrector_nuevas as CN

    return CN


def _x_base(x: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """[m, 16, F] de S + L1 + L2 (como ``Relacion.candidatos`` sin h)."""
    lq0 = np.maximum(np.log(np.maximum(q0, 1e-30)), -30.0) / 10.0
    cols = [_col(n) for n in (*S_CAND, *L1_CAND, *L2_CAND)]
    return np.concatenate([lq0[..., None], x[..., cols].astype(np.float32)], -1)


def _gram_y(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centrados por posicion y aplanados a [m*16, F] y [m*16]."""
    X = X - X.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return X.reshape(-1, X.shape[-1]), y.reshape(-1)


def tabla_marcas(p: np.ndarray, q0: np.ndarray, marcas: dict[str, np.ndarray],
                 sel_pos: np.ndarray, sel_cand: np.ndarray | None = None) -> dict:
    """Por marca [m, 16]: candidatos marcados (de los ``sel_cand``) en las
    posiciones ``sel_pos``: fraccion, p media, q0 media, fraccion que son el de
    mayor p de su posicion y fraccion de posiciones cuyo mayor p esta marcado."""
    p = p[sel_pos].astype(np.float64)
    q0 = q0[sel_pos].astype(np.float64)
    sc = (np.ones(p.shape, bool) if sel_cand is None else sel_cand[sel_pos])
    top = p == p.max(-1, keepdims=True)
    imax = p.argmax(-1)
    n = max(len(p), 1)
    out = {"posiciones": int(len(p)), "candidatos": int(sc.sum())}
    for g, mk in marcas.items():
        mk = mk[sel_pos] & sc
        c = max(float(mk.sum()), 1.0)
        out[g] = {"frac_cand": float(mk.sum()) / max(float(sc.sum()), 1.0),
                  "p": float((p * mk).sum()) / c, "q0": float((q0 * mk).sum()) / c,
                  "es_mayor_p": float((top & mk).sum()) / c,
                  "cubre_mayor_p": float(np.take_along_axis(mk, imax[:, None], -1)
                                         .sum()) / n}
    return out


def _r2_nuevas(pos: dict, q0: np.ndarray, XN: np.ndarray, ent: np.ndarray,
               ap: np.ndarray, semilla: int, n_ajuste: int = 60000) -> dict:
    """R^2 de y = p - q0 por candidato (centrado por posicion) en lo apartado: S +
    L1 + L2, mas todos los N, mas cada grupo, y todos menos cada grupo (ridge con
    lam elegido en una particion por pedido del entrenamiento). Aporte de todos
    (base contra base + N) y propio de cada grupo (base + N - Ni contra base + N),
    diferencias pareadas por pedido del error por posicion, en total, por tramo y
    por corte de j."""
    CN = _cn()
    rng = np.random.default_rng(semilla)
    i_ent = np.flatnonzero(ent)
    i_aj = np.sort(rng.choice(i_ent, min(n_ajuste, len(i_ent)), replace=False))
    sub = _tomar(pos, i_aj)
    f_in, v_in = _apartar_pedidos(sub, 0.2)
    nb_ = 1 + len(S_CAND) + len(L1_CAND) + len(L2_CAND)
    rb = np.arange(nb_)
    rn = {g: nb_ + np.array(c) for g, c in CN.GRUPOS_N.items()}
    todos_n = np.concatenate(list(rn.values()))
    modelos = {"base": rb, "base+N": np.concatenate([rb, todos_n])}
    for g in rn:
        modelos[f"base+{g}"] = np.concatenate([rb, rn[g]])
        modelos[f"base+N-{g}"] = np.concatenate(
            [rb] + [rn[x] for x in rn if x != g])

    def X_de(sl):
        b = _tomar(pos, sl)
        X = np.concatenate([_x_base(b["x"], q0[sl]), XN[sl]], -1)
        return _gram_y(X, (b["p"] - q0[sl]).astype(np.float32))

    G = {}
    for nom, idx_ in (("f", i_aj[f_in]), ("v", i_aj[v_in])):
        for i in range(0, len(idx_), NUEVAS_PARTE):
            X, y = X_de(idx_[i:i + NUEVAS_PARTE])
            G[nom] = _sumar(G.get(nom), _gram(X, y))
    pesos = {}
    for n, idx in modelos.items():
        lam = _elegir(G["f"], G["v"], idx)
        pesos[n] = (idx, _ridge(_sumar(G["f"], G["v"]), idx, lam), lam)
    i_ap = np.flatnonzero(ap)
    se = {n: [] for n in modelos}
    sst = []
    for i in range(0, len(i_ap), NUEVAS_PARTE):
        sl = i_ap[i:i + NUEVAS_PARTE]
        X, y = X_de(sl)
        m = len(sl)
        for n, (idx, w, _) in pesos.items():
            se[n].append(((y - X[:, idx] @ w).reshape(m, K).astype(np.float64)
                          ** 2).sum(-1))
        sst.append((y.reshape(m, K).astype(np.float64) ** 2).sum(-1))
    se = {n: np.concatenate(v) for n, v in se.items()}
    sst = np.concatenate(sst)
    ped = pos["pedido"][i_ap]
    cortes = _cortes(np.asarray(pos["tramo"])[i_ap], np.asarray(pos["j"])[i_ap])
    out: dict = {"lambdas": {n: v[2] for n, v in pesos.items()}, "r2": {},
                 "aporte_todos": {}, "aporte_propio": {g: {} for g in rn},
                 "aporte_solo": {g: {} for g in rn}}
    for c, m_ in cortes.items():
        if m_.sum() < 2:
            continue
        esc = max(sst[m_].mean(), 1e-30)
        out["r2"][c] = {n: float(1 - se[n][m_].sum() / max(sst[m_].sum(), 1e-30))
                        for n in modelos}
        out["aporte_todos"][c] = dif_pareada(se["base"][m_] / esc,
                                             se["base+N"][m_] / esc, ped[m_])
        for g in rn:
            out["aporte_propio"][g][c] = dif_pareada(
                se[f"base+N-{g}"][m_] / esc, se["base+N"][m_] / esc, ped[m_])
            out["aporte_solo"][g][c] = dif_pareada(
                se["base"][m_] / esc, se[f"base+{g}"][m_] / esc, ped[m_])
    return out


def inicial_ext(semilla: int, oculta: int, extra: int) -> dict:
    """``inicial`` de formato 1 con ``extra`` columnas mas en W1 (en cero): las
    columnas comunes, iguales a las de la capa sin extras de la misma semilla."""
    w = inicial(semilla, oculta)
    if extra:
        w["W1"] = np.concatenate(
            [w["W1"], np.zeros((w["W1"].shape[0], extra), np.float32)], 1)
    return w


def _capas_nuevas(a, pos: dict, XN: np.ndarray, ent: np.ndarray, ap: np.ndarray,
                  grupos: list[str]) -> dict:
    """Entrenamiento fuera de linea pareado (misma particion, pasos, lotes y
    semilla): la capa con las 17 senales contra 17 + todos los N y contra 17 + cada
    grupo de ``grupos``; sin las opciones de gradiente (G0) y con la derivada por
    el filtro (GF). Aceptacion esperada en lo apartado, diferencia pareada por
    pedido contra la de 17 (total, tramo, j) y min(p, q) en los candidatos con q0 =
    0."""
    CN = _cn()
    variantes = {"17": None, "17+N": tuple(range(len(CN.NUEVAS)))}
    for g in grupos:
        variantes[f"17+{g}"] = CN.GRUPOS_N[g]
    base = {k: v for k, v in pos.items() if k != "xn"}

    def con(cols, sel):
        b = _tomar(base, sel)
        if cols is not None:
            b["xn"] = XN[sel][..., list(cols)]
        return b

    Pa0 = con(None, ap)
    M = int(ap.sum())
    lq0 = _filtrar_partes(Pa0, np.zeros((M, K), np.float32), np.arange(M))
    fuera = ~np.isfinite(lq0)
    pa = Pa0["p"].astype(np.float64)
    ped = Pa0["pedido"]
    cortes = _cortes(np.asarray(Pa0["tramo"]), np.asarray(Pa0["j"]))
    an = ancho_filtro(con(None, ent), None)
    a_cero = np.minimum(pa, np.exp(lq0.astype(np.float64))).sum(1)
    out: dict = {"ancho_gf": an, "variantes": list(variantes),
                 "cero": {"aceptacion": float(a_cero.mean()),
                          "posiciones": M, "pedidos": int(len(np.unique(ped)))}}
    for modo in ("G0", "GF"):
        acep, res = {}, {}
        for nom, cols in variantes.items():
            Pe_, Pa_ = con(cols, ent), con(cols, ap)
            w0 = inicial_ext(a.semilla, a.oculta, 0 if cols is None else len(cols))
            w, _ = entrenar(w0, Pe_, a.pasos, a.lote, a.lr, a.semilla,
                            ancho=an["ancho"] if modo == "GF" else None)
            g = g_de(w, Pa_)
            q = np.exp(_filtrar_partes(Pa_, g, np.arange(M)).astype(np.float64))
            acep[nom] = np.minimum(pa, q).sum(1)
            res[nom] = {"aceptacion": float(acep[nom].mean()),
                        "min_pq_filtrados": float(np.where(fuera, np.minimum(pa, q),
                                                           0.0).sum(1).mean()),
                        "con_rescate": float((fuera & (q > 0)).any(1).mean())}
        for nom in variantes:
            if nom == "17":
                continue
            res[nom]["contra_17"] = {
                c: dif_pareada(acep[nom][m_], acep["17"][m_], ped[m_])
                for c, m_ in cortes.items() if m_.sum() > 1}
        res["17"]["contra_cero"] = {
            c: dif_pareada(acep["17"][m_], a_cero[m_], ped[m_])
            for c, m_ in cortes.items() if m_.sum() > 1}
        out[modo] = res
    return out


def nuevas(a, salida: pathlib.Path) -> dict:
    """``--nuevas DIR``: las senales N1..N5 sobre la captura (sin h): cobertura,
    aporte al R^2 de p - q0 sobre S + L1 + L2, tabla condicional y capas pareadas
    con y sin ellas."""
    exigir_senales("nuevas", (*S_CAND, *L1_CAND, *L2_CAND, "suc", "largo",
                              "en_lista"))
    CN = _cn()
    t0 = time.time()
    lector = Lector(pathlib.Path(a.nuevas))
    frs = []
    while True:
        nuevos_ = lector.nuevos(tope=1)
        if not nuevos_:
            break
        for fr in nuevos_:
            fr.pop(FMT.CAMPO_H, None)
        frs.extend(nuevos_)
    if not frs:
        _fila(f"nuevas {a.nuevas}: sin fragmentos (salteados {lector.salteados}, "
              f"de otra version de las senales {lector.otra_version})")
        raise SystemExit(2)
    d = juntar(frs)
    pos, _ = posiciones(d, a.G)
    M = len(pos["p"])
    q0 = np.nan_to_num(np.exp(_filtrar_partes(pos, np.zeros((M, K), np.float32),
                                              np.arange(M)).astype(np.float64)))
    XN = CN.senales_nuevas(d, pos["fila"], pos["j"], pos["p"], q0, GRUPO_VIVO)
    t_sen = time.time() - t0
    ent, ap = _apartar_pedidos(pos, a.apartar)
    r: dict = {"posiciones": M, "pedidos": int(len(np.unique(pos["pedido"]))),
               "pedidos_apartados": int(len(np.unique(pos["pedido"][ap]))),
               "apartadas": int(ap.sum()), "segundos_senales": round(t_sen, 1)}
    act = {g: (XN[..., list(c)] != 0).any(-1) for g, c in CN.ACTIVA_N.items()}
    r["cobertura"] = {g: {"posiciones": float(m_.any(-1).mean()),
                          "candidatos": float(m_.mean())} for g, m_ in act.items()}
    _fila(f"nuevas {a.nuevas}: {M} posiciones, {r['pedidos']} pedidos (apartados "
          f"{r['pedidos_apartados']}, {r['apartadas']} posiciones); senales en "
          f"{t_sen:.0f} s; cobertura (posiciones / candidatos con la senal activa) "
          + ", ".join(f"{g} {100 * x['posiciones']:.1f} % / "
                      f"{100 * x['candidatos']:.2f} %"
                      for g, x in r["cobertura"].items()))
    r["r2"] = _r2_nuevas(pos, q0, XN, ent, ap, a.semilla)
    rr = r["r2"]
    for c in CORTES_REL:
        if c not in rr["r2"]:
            continue
        _fila(f"nuevas r2 ({c}): R2 de p - q0 en lo apartado S+L1+L2 "
              f"{rr['r2'][c]['base']:.4f}, + N1..N5 {rr['r2'][c]['base+N']:.4f}; "
              f"aporte de todos {_ic_txt(rr['aporte_todos'][c])}; propio "
              + ", ".join(f"{g} {_ic_txt(rr['aporte_propio'][g][c])}"
                          for g in CN.GRUPOS_N)
              + "; solo (sobre S+L1+L2) "
              + ", ".join(f"{g} {_ic_txt(rr['aporte_solo'][g][c])}"
                          for g in CN.GRUPOS_N))
    p = pos["p"]
    otro = p.argmax(-1) != q0.argmax(-1)
    r["tabla"] = {
        "todas": tabla_marcas(p, q0, act, np.ones(M, bool)),
        "mayor_p_no_es_mayor_q0": tabla_marcas(p, q0, act, otro),
        "filtrados": tabla_marcas(p, q0, act, np.ones(M, bool), q0 == 0)}
    for ctx, t in r["tabla"].items():
        _fila(f"nuevas tabla ({ctx}; {t['posiciones']} posiciones, {t['candidatos']} "
              "candidatos): " + "; ".join(
                  f"{g} {100 * x['frac_cand']:.2f} % de los candidatos, p "
                  f"{x['p']:.4f} q0 {x['q0']:.4f}, es el de mayor p "
                  f"{100 * x['es_mayor_p']:.1f} %, cubre el mayor p "
                  f"{100 * x['cubre_mayor_p']:.1f} %"
                  for g, x in t.items() if isinstance(x, dict)))
    con_aporte = [g for g in CN.GRUPOS_N
                  if (rr["aporte_propio"][g].get("todos", {}).get("ic95") or
                      (0, 0))[0] > 0]
    r["capas"] = _capas_nuevas(a, pos, XN, ent, ap, con_aporte)
    an = r["capas"]["ancho_gf"]
    for modo in ("G0", "GF"):
        res = r["capas"][modo]
        _fila(f"nuevas capa {modo}"
              + (f" (ancho {an['ancho']:.3f} en s/T, de {an['n']} filtrados)"
                 if modo == "GF" else "")
              + f": grupos con aporte propio {', '.join(con_aporte) or 'ninguno'}; "
              + "; ".join(
                  f"{n} aceptacion {x['aceptacion']:.4f}, min(p, q) en q0 = 0 "
                  f"{x['min_pq_filtrados']:.4f}, con un filtrado adentro "
                  f"{100 * x['con_rescate']:.1f} %"
                  + ("" if "contra_17" not in x else
                     " - 17: " + ", ".join(f"{c} {_ic_txt(v)}"
                                           for c, v in x["contra_17"].items()))
                  for n, x in res.items() if isinstance(x, dict)))
        c0 = r["capas"]["cero"]
        _fila(f"nuevas capa {modo} cero: en los mismos apartados ({c0['posiciones']} "
              f"posiciones, {c0['pedidos']} pedidos) sin capa {c0['aceptacion']:.4f}; "
              "17 - cero: " + ", ".join(f"{c} {_ic_txt(v)}" for c, v in
                                        res["17"]["contra_cero"].items()))
    r["segundos"] = round(time.time() - t0, 1)
    (salida / "nuevas.json").write_text(json.dumps(r, indent=1, default=float))
    return r


# --- --palancas: cuatro mediciones fuera de linea ---------------------------------
PALANCAS_TOP_P = (None, 0.9, 0.95, 0.99, 1.0)        # None = el del pedido
PALANCAS_MINP = (None, 0.5, 0.25, 0.0)  # None = el multiplicador capturado
PALANCAS_LAM = (1.0, 0.9, 0.8, 0.7, 0.5)
PALANCAS_PARTE = 512


def _cp():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from vivo import corrector_palancas as CP

    return CP


def sin_largo_lejos(pos: dict) -> dict:
    """P1: la misma ``pos`` con ``largo`` en 0 para j >= 2 (el resto igual)."""
    x = pos["x"].copy()
    x[np.asarray(pos["j"]) >= 2, :, _col("largo")] = 0
    return {**pos, "x": x}


def log_q_libre(pos: dict, g: np.ndarray) -> np.ndarray:
    """log q [M, 16] sin los filtros del borrador (capa y penalizaciones igual)."""
    esc = (pos["tau"] * pos["temp"]).astype(np.float32)
    s1 = (pos["s"] + esc[:, None] * g).astype(np.float32)
    sp = B.penalizar(s1, pos["flag"], pos["n"], pos["rep"], pos["frec"], pos["pres"])
    return B.log_softmax(sp / esc[:, None])


def q_filtro(pos: dict, top_p: float | None, minp: float | None) -> np.ndarray:
    """P3: q0 (sin capa) con el top_p del borrador (None: el del pedido) y el
    multiplicador del min_p (None: el capturado; si no, min(min_p * m, 1) con m
    fijo en todos los j)."""
    b = dict(pos)
    if top_p is not None:
        b["top_p"] = np.full(len(pos["s"]), top_p, np.float32)
    if minp is not None:
        b["min_p"] = np.minimum(pos["min_p_ped"] * np.float32(minp),
                                np.float32(1.0)).astype(np.float32)
    M = len(pos["s"])
    return np.nan_to_num(np.exp(_filtrar_partes(b, np.zeros((M, K), np.float32),
                                                np.arange(M)).astype(np.float64)))


def _pareadas(a, variantes: dict[str, dict], ent: np.ndarray, ap: np.ndarray
              ) -> dict[str, np.ndarray]:
    """Aceptacion esperada en lo apartado de una capa de formato 1 por variante,
    todas desde los mismos pesos iniciales, con la misma particion, pasos y lotes."""
    out = {}
    for nom, P_ in variantes.items():
        Pe_, Pa_ = _tomar(P_, ent), _tomar(P_, ap)
        w, _ = entrenar(inicial(a.semilla, a.oculta), Pe_, a.pasos, a.lote, a.lr,
                        a.semilla)
        out[nom] = aceptacion_por_partes(w, Pa_)
    return out


def _por_corte(v: np.ndarray, cortes: dict) -> dict:
    return {c: float(v[m_].mean()) for c, m_ in cortes.items() if m_.any()}


def _txt_cortes(d: dict, f: str = "{:.4f}") -> str:
    return ", ".join(f"{c} {f.format(x)}" for c, x in d.items())


def palancas(a, salida: pathlib.Path) -> dict:
    """``--palancas DIR`` (P1..P4, ver ``corrector_palancas`` y COMO_PROBAR)."""
    CP = _cp()
    t0 = time.time()
    lector = Lector(pathlib.Path(a.palancas))
    frs = []
    while True:
        nuevos_ = lector.nuevos(tope=1)
        if not nuevos_:
            break
        for fr in nuevos_:
            fr.pop(FMT.CAMPO_H, None)
        frs.extend(nuevos_)
    if not frs:
        _fila(f"palancas {a.palancas}: sin fragmentos (salteados {lector.salteados})")
        raise SystemExit(2)
    pos, _ = posiciones(juntar(frs), a.G)
    M = len(pos["p"])
    ped = pos["pedido"]
    cortes = _cortes(np.asarray(pos["tramo"]), np.asarray(pos["j"]))
    r: dict = {"posiciones": M, "pedidos": int(len(np.unique(ped)))}
    _fila(f"palancas {a.palancas}: {M} posiciones verificadas, {r['pedidos']} pedidos")
    # P1: largo en j >= 2
    ent, ap = _apartar_pedidos(pos, a.apartar)
    cap = _cortes(np.asarray(pos["tramo"])[ap], np.asarray(pos["j"])[ap])
    acc = _pareadas(a, {"17": pos, "17 sin largo j>=2": sin_largo_lejos(pos)},
                    ent, ap)
    cero = aceptacion(_tomar(pos, ap), np.zeros((int(ap.sum()), K), np.float32))
    pa = ped[ap]
    r["p1"] = {"apartadas": int(ap.sum()), "pedidos_apartados":
               int(len(np.unique(pa))),
               "aceptacion": {n: _por_corte(v, cap) for n, v in acc.items()},
               "cero": _por_corte(cero, cap),
               "con_menos_sin": {c: dif_pareada(acc["17"][m_],
                                                acc["17 sin largo j>=2"][m_], pa[m_])
                                 for c, m_ in cap.items() if m_.sum() > 1},
               "17_menos_cero": {c: dif_pareada(acc["17"][m_], cero[m_], pa[m_])
                                 for c, m_ in cap.items() if m_.sum() > 1}}
    p1 = r["p1"]
    _fila(f"palancas P1 largo j>=2 (capas de formato 1 pareadas, {a.pasos} pasos, "
          f"{p1['apartadas']} posiciones apartadas de {p1['pedidos_apartados']} "
          f"pedidos enteros): 17 {_txt_cortes(p1['aceptacion']['17'])}; sin largo "
          f"en j>=2 {_txt_cortes(p1['aceptacion']['17 sin largo j>=2'])}; cero "
          f"{_txt_cortes(p1['cero'])}; 17 - sin largo: "
          + ", ".join(f"{c} {_ic_txt(v)}" for c, v in p1["con_menos_sin"].items())
          + "; 17 - cero: "
          + ", ".join(f"{c} {_ic_txt(v)}" for c, v in p1["17_menos_cero"].items()))
    # P2 y P4: con la q del engine (la g capturada) sobre todas las verificadas
    acc2 = {"a": [], "b": []}
    relaj = {lam: ([], []) for lam in PALANCAS_LAM}
    ncand = []
    for i in range(0, M, PALANCAS_PARTE):
        b = _tomar(pos, slice(i, i + PALANCAS_PARTE))
        g = b["g_serv"].astype(np.float32)
        q = np.nan_to_num(np.exp(log_q(b, g).astype(np.float64)))
        qu = np.exp(log_q_libre(b, g).astype(np.float64))
        p = b["p"].astype(np.float64)
        acc2["a"].append(CP.multi_borrador(p, q, q, 3)[0])
        acc2["b"].append(CP.multi_borrador(p, q, qu, 3)[0])
        ncand.append((q > 0).sum(-1))
        for lam in PALANCAS_LAM:
            A, tv = CP.relajada(p, q, lam)
            relaj[lam][0].append(A)
            relaj[lam][1].append(tv)
    ncand = np.concatenate(ncand)
    r["p2"] = {"candidatos_en_q": {"media": float(ncand.mean()),
                                   "uno": float((ncand == 1).mean()),
                                   "dos": float((ncand == 2).mean()),
                                   "tres_o_mas": float((ncand >= 3).mean())}}
    for var, nombre in (("a", "todos de la q del engine"),
                        ("b", "primero de la q del engine, siguientes de la q sin "
                              "filtrar")):
        A = np.concatenate(acc2[var])
        res = {}
        for c, m_ in cortes.items():
            if not m_.any():
                continue
            s = A[m_].sum(0)
            res[c] = {"uno": s[0] / m_.sum(), "dos": s[1] / m_.sum(),
                      "tres": s[2] / m_.sum(),
                      "alt_si_rechazo_1": float((s[1] - s[0])
                                                / max(m_.sum() - s[0], 1e-12)),
                      "tercero_si_rechazo_2": float((s[2] - s[1])
                                                    / max(m_.sum() - s[1], 1e-12))}
        r["p2"][var] = res
        _fila(f"palancas P2{var} ({nombre}; exacto por enumeracion, verificadas con "
              "la del rechazo): " + "; ".join(
                  f"{c} 1/2/3 {x['uno']:.4f}/{x['dos']:.4f}/{x['tres']:.4f}, "
                  f"P(acepta el 2.o | rechazo el 1.o) {x['alt_si_rechazo_1']:.4f}, "
                  f"P(el 3.o | rechazo 2) {x['tercero_si_rechazo_2']:.4f}"
                  for c, x in res.items()))
    c_ = r["p2"]["candidatos_en_q"]
    _fila(f"palancas P2 candidatos con q > 0 por posicion: media {c_['media']:.2f}, "
          f"uno {100 * c_['uno']:.1f} %, dos {100 * c_['dos']:.1f} %, tres o mas "
          f"{100 * c_['tres_o_mas']:.1f} %")
    r["p4"] = {}
    for lam in PALANCAS_LAM:
        A, tv = np.concatenate(relaj[lam][0]), np.concatenate(relaj[lam][1])
        r["p4"][str(lam)] = {
            "aceptacion": _por_corte(A, cortes),
            "tv_media": _por_corte(tv, cortes),
            "tv_p90": {c: float(np.percentile(tv[m_], 90))
                       for c, m_ in cortes.items() if m_.any()}}
        x = r["p4"][str(lam)]
        _fila(f"palancas P4 lam {lam} (NO exacta; residuo de siempre): aceptacion "
              f"{_txt_cortes(x['aceptacion'])}; variacion total media "
              f"{_txt_cortes(x['tv_media'])}; p90 {_txt_cortes(x['tv_p90'])}")
    # P3: el filtro del borrador, global y sin capa
    tr = np.asarray(pos["tramo"])
    cortes_t = {"todos": np.ones(M, bool)} | {t: tr == i for i, t in enumerate(TRAMOS)}
    p = pos["p"].astype(np.float64)
    tabla, accs = {}, {}
    for tp in PALANCAS_TOP_P:
        for mm in PALANCAS_MINP:
            nom = (f"top_p {'pedido' if tp is None else tp} / min_p x "
                   f"{'capturado' if mm is None else mm}")
            accs[nom] = np.minimum(p, q_filtro(pos, tp, mm)).sum(-1)
            tabla[nom] = _por_corte(accs[nom], cortes_t)
    actual = "top_p pedido / min_p x capturado"
    mejores = sorted((n for n in tabla if n != actual),
                     key=lambda n: -tabla[n]["todos"])[:3]
    r["p3"] = {"tabla": tabla, "actual": actual, "mejores": mejores,
               "contra_actual": {n: {c: dif_pareada(accs[n][m_], accs[actual][m_],
                                                    ped[m_])
                                     for c, m_ in cortes_t.items() if m_.sum() > 1}
                                 for n in mejores}}
    _fila("palancas P3 filtro del borrador sin capa (aceptacion esperada; total, "
          + ", ".join(TRAMOS) + "): " + "; ".join(
              f"{n} " + "/".join(f"{x[c]:.4f}" for c in cortes_t if c in x)
              for n, x in tabla.items()))
    _fila("palancas P3 las tres mejores contra la actual: " + "; ".join(
        f"{n}: " + ", ".join(f"{c} {_ic_txt(v)}" for c, v in d.items())
        for n, d in r["p3"]["contra_actual"].items()))
    r["segundos"] = round(time.time() - t0, 1)
    _fila(f"palancas fin: {r['segundos']} s")
    (salida / "palancas.json").write_text(json.dumps(r, indent=1, default=float))
    return r


def empujon_w(pos: dict, beta: tuple[float, ...], beta_pares: float) -> np.ndarray:
    """w [M, 16] del empujon de cada candidato reconstruido de lo capturado: la beta
    plana del tramo de la posicion si esta en la lista (senal ``en_lista``) y, en
    j = 0, ``beta_pares`` si es sucesor guardado del ultimo emitido (senal ``suc``);
    sumados, como en ``Memoria.empujar`` (lista y despues pares)."""
    x = pos["x"]
    en = x[:, :, _col("en_lista")].astype(np.float32) > 0.5
    suc = x[:, :, _col("suc")].astype(np.float32) > 0.5
    b = np.asarray(beta, np.float32)[np.asarray(pos["tramo"], np.int64)]
    j0 = (np.asarray(pos["j"]) == 0)[:, None]
    return (b[:, None] * en + np.float32(beta_pares) * (suc & j0)).astype(np.float32)


def _lq_sin(pos: dict, w_lista: np.ndarray) -> np.ndarray:
    """La senal ``lq_sin`` recalculada con s - w de la lista (sin pares), en f16
    como se sirve: control de que w es el del engine."""
    esc = (pos["tau"] * np.where(pos["temp"] > 0, pos["temp"], 1.0)).astype(
        np.float32)
    lq = B.log_softmax((pos["s"] - w_lista) / esc[:, None])
    return (np.maximum(lq, -30.0) / 10.0).astype(np.float16).astype(np.float32)


def empujon(a, salida: pathlib.Path) -> dict:
    """``--empujon DIR``: aceptacion esperada sobre las mismas posiciones
    verificadas en cuatro condiciones (i) como se sirvio (empujon y la g servida),
    (ii) empujon sin capa, (iii) capa sin empujon (s - w), (iv) ni empujon ni capa;
    diferencias pareadas por pedido. Los 16 candidatos son los elegidos CON empujon
    (sin el, otros podrian haber entrado)."""
    exigir_senales("empujon", ("en_lista", "suc", "lq_sin", "par"))
    t0 = time.time()
    beta = beta_de(a.beta_lista)
    bp = float(a.beta_pares or 0.0)
    lector = Lector(pathlib.Path(a.empujon))
    frs = []
    while True:
        nuevos_ = lector.nuevos(tope=1)
        if not nuevos_:
            break
        for fr in nuevos_:
            fr.pop(FMT.CAMPO_H, None)
        frs.extend(nuevos_)
    if not frs:
        _fila(f"empujon {a.empujon}: sin fragmentos (salteados {lector.salteados})")
        raise SystemExit(2)
    pos, _ = posiciones(juntar(frs), a.G)
    M = len(pos["p"])
    ped = pos["pedido"]
    cortes = _cortes(np.asarray(pos["tramo"]), np.asarray(pos["j"]))
    conds = ("i", "ii", "iii", "iv")
    acc = {c: [] for c in conds}
    ctrl_max = ctrl_n = ctrl_fuera = 0.0
    n_w = n_pos_w = n_binada = n_fuera16 = n_pos_fuera16 = 0
    for i in range(0, M, PALANCAS_PARTE):
        b = _tomar(pos, slice(i, i + PALANCAS_PARTE))
        m = len(b["s"])
        w = empujon_w(b, beta, bp)
        w_lista = empujon_w(b, beta, 0.0)
        sin = {**b, "s": (b["s"] - w).astype(np.float32)}
        g = b["g_serv"].astype(np.float32)
        z = np.zeros((m, K), np.float32)
        acc["i"].append(aceptacion(b, g))
        acc["ii"].append(aceptacion(b, z))
        acc["iii"].append(aceptacion(sin, g))
        acc["iv"].append(aceptacion(sin, z))
        # control: lq_sin del engine (s - w de la lista) contra el recalculado
        d_ = np.abs(_lq_sin(b, w_lista) - b["x"][:, :, _col("lq_sin")].astype(
            np.float32))
        ctrl_max = max(ctrl_max, float(d_.max()))
        ctrl_fuera += float((d_ > 2e-3).sum())
        ctrl_n += d_.size
        # unario = s - par * 10 (la senal par); el valor sin empujon cruza de binada
        # de bf16: ahi w puede diferir hasta medio paso del resultado
        u = b["s"] - 10.0 * b["x"][:, :, _col("par")].astype(np.float32)
        con = w > 0
        n_w += int(con.sum())
        n_pos_w += int(con.any(1).sum())
        e1 = np.floor(np.log2(np.maximum(np.abs(u), 1e-30)))
        e0 = np.floor(np.log2(np.maximum(np.abs(u - w), 1e-30)))
        n_binada += int((con & (e1 != e0)).sum())
        # cota de los que entraron solo por el empujon: su valor sin w queda debajo
        # del 16.o con empujon (la misma cuenta que por_beta del engine)
        fuera = con & ((u - w) < u.min(1, keepdims=True))
        n_fuera16 += int(fuera.sum())
        n_pos_fuera16 += int(fuera.any(1).sum())
    A = {c: np.concatenate(v) for c, v in acc.items()}
    r: dict = {"carpeta": str(a.empujon), "posiciones": M,
               "pedidos": int(len(np.unique(ped))), "beta_lista": list(beta),
               "beta_pares": bp,
               "aceptacion": {c: _por_corte(A[c], cortes) for c in conds}}
    difs = {"ii-iv (empujon solo)": ("ii", "iv"),
            "i-iii (empujon con la capa)": ("i", "iii"),
            "i-ii (capa con empujon)": ("i", "ii"),
            "iii-iv (capa sin empujon)": ("iii", "iv"),
            "i-iv (los dos)": ("i", "iv")}
    r["difs"] = {n: {c: dif_pareada(A[x][m_], A[y][m_], ped[m_])
                     for c, m_ in cortes.items() if m_.sum() > 1}
                 for n, (x, y) in difs.items()}
    r["control_lq_sin"] = {"max": ctrl_max, "fuera_2e-3": int(ctrl_fuera),
                           "n": int(ctrl_n)}
    r["candidatos"] = {"con_w": n_w, "posiciones_con_w": n_pos_w,
                       "cruzan_binada_bf16": n_binada,
                       "pudieron_entrar_solo_por_w": n_fuera16,
                       "posiciones_con_alguno": n_pos_fuera16}
    _fila(f"empujon {a.empujon}: {M} posiciones verificadas, {r['pedidos']} pedidos; "
          f"beta por tramo {'/'.join(f'{x:g}' for x in beta)}, beta_pares {bp:g} "
          "(los del arranque: la captura no los trae)")
    nombres = {"i": "(i) servido", "ii": "(ii) empujon sin capa",
               "iii": "(iii) capa sin empujon", "iv": "(iv) ni empujon ni capa"}
    _fila("empujon aceptacion esperada: " + "; ".join(
        f"{nombres[c]} {_txt_cortes(r['aceptacion'][c])}" for c in conds))
    for n, d in r["difs"].items():
        _fila(f"empujon {n}: " + ", ".join(f"{c} {_ic_txt(v)}" for c, v in d.items()))
    c_ = r["candidatos"]
    cl = r["control_lq_sin"]
    _fila(f"empujon candidatos: {c_['con_w']} con w > 0 en {c_['posiciones_con_w']} "
          f"de {M} posiciones; w puede diferir hasta medio paso de bf16 (cruce de "
          f"binada) en {c_['cruzan_binada_bf16']}; control lq_sin recalculado contra "
          f"el servido: max {cl['max']:.2e}, {cl['fuera_2e-3']} de {cl['n']} sobre "
          "2e-3")
    _fila(f"empujon limitacion: los 16 son los elegidos con empujon; sin el, a lo "
          f"sumo {c_['pudieron_entrar_solo_por_w']} candidatos en "
          f"{c_['posiciones_con_alguno']} posiciones pudieron no estar (su valor sin "
          "w queda debajo del 16.o con w; cota, como por_beta del engine) y el que "
          "los habria reemplazado no se conoce: (iii) y (iv) son sobre los mismos 16")
    r["segundos"] = round(time.time() - t0, 1)
    _fila(f"empujon fin: {r['segundos']} s")
    (salida / "empujon.json").write_text(json.dumps(r, indent=1, default=float))
    return r


def beta_de(texto: str | None) -> tuple[float, ...]:
    if texto is None:
        raise SystemExit("--empujon va con --beta-lista P,R,H (los del arranque)")
    b = tuple(float(x) for x in str(texto).split(","))
    if len(b) != len(TRAMOS) or any(x < 0 for x in b):
        raise SystemExit(f"--beta-lista {texto!r}: tres numeros >= 0")
    return b


class Salida(BaseException):
    """SIGTERM o SIGINT en el modo en vivo (despues del ultimo ``volcar``); como
    ``KeyboardInterrupt``, no la toma un ``except Exception``."""


def pedir_volcado(servidor: Servidor, ciclo: Ciclo) -> bool:
    """Al empezar cada vuelta, antes de leer fragmentos: ``volcar`` sin espera (el
    engine cierra el bloque abierto y el escritor lo escribe; se lee en esta vuelta
    o en la siguiente). Un engine caido o que responde con error no corta: se cuenta
    y sale en la fila del ciclo."""
    try:
        servidor.volcar(False, VOLCAR_TOPE_S)
        ciclo.volcado["ok"] += 1
        return True
    except ERRORES as e:
        ciclo.volcado["error"] += 1
        ciclo.volcado_error = codigo_de(e)
        return False


def al_salir(servidor: Servidor):
    """El manejador de SIGTERM/SIGINT: un ultimo ``volcar`` con espera y tiempo
    corto (``VOLCAR_FINAL_S``; sin colgarse si el engine ya no contesta), su fila, y
    ``Salida`` para dejar la vuelta en curso."""
    def manejar(signum, frame):
        try:
            servidor.volcar(True, VOLCAR_FINAL_S)
            _fila(f"senal {signum}: ultimo volcado ok")
        except ERRORES as e:
            _fila(f"senal {signum}: ultimo volcado sin respuesta ({codigo_de(e)})")
        raise Salida(signum)
    return manejar


def main(argv=None) -> list[dict]:
    a = argumentos(argv)
    import torch

    if a.tope_forzado is not None and not (a.fragmentos and a.tope_forzado > 0):
        raise SystemExit("--tope-forzado es solo fuera de linea y > 0")
    if not 0 <= a.cola <= 2:
        raise SystemExit("--cola va de 0 a 2")
    if a.ciclos_primero < 1 or not a.ciclos_memoria > 0:
        raise SystemExit("--ciclos-primero va desde 1 y --ciclos-memoria > 0")
    if a.cruzado and not a.fragmentos:
        raise SystemExit("--cruzado es solo fuera de linea (--fragmentos)")
    if a.cruzado:
        if not a.borrador:
            raise SystemExit("--cruzado pide --borrador")
        cb = cargar_codebook(a.borrador)
        _fila(f"termino cruzado r {a.cruzado}: successor_codebook "
              f"{list(cb.shape)} de {a.borrador}")
    torch.set_num_threads(a.hilos)
    if a.prioridad:
        os.nice(a.prioridad)
    import candado_gpu

    datos = candado_gpu.datos()
    sello = time.strftime("%Y%m%d-%H%M%S")
    salida = pathlib.Path(a.salida) if a.salida else (
        datos / "t" / "borrador_vivo" / "corrector_vivo_pesos" / sello)
    # carpeta propia del entrenador (la del engine, corrector_vivo, es de root en el
    # contenedor): si no se puede escribir, una fila clara y se termina
    try:
        salida.mkdir(parents=True, exist_ok=True)
        prueba = salida / f".escritura.{os.getpid()}"
        prueba.write_bytes(b"")
        prueba.unlink()
    except OSError as e:
        _fila(f"fin: no puedo escribir en {salida} ({type(e).__name__}: {e}); "
              "--salida con una carpeta propia")
        raise SystemExit(2) from None
    if a.empujon:
        return [empujon(a, salida)]
    if a.palancas:
        return [palancas(a, salida)]
    if a.nuevas:
        return [nuevas(a, salida)]
    if a.filtro:
        return [filtros(a, salida)]
    if a.medir_cola:
        return [colas(a, salida)]
    if a.relacion:
        return relacionar(a, salida)
    if a.contrastar:
        return contrastar(a, salida)
    if a.orden_cero:
        return [orden_cero(a, salida)]
    if a.cargar_archivo:
        return [cargar_archivo(a, salida)]
    if a.fragmentos:
        lector = Lector(pathlib.Path(a.fragmentos))
        ciclo = Ciclo(a, salida, None)
        _fila(f"fuera de linea: {a.fragmentos}; salida {salida}; " + texto_ciclos(a)
              + (f"; tope forzado {a.tope_forzado:g} (la referencia con el de la "
                 "captura)" if a.tope_forzado else ""))
        pendientes = 0
        while True:
            frs = lector.nuevos(tope=a.cada)
            if not frs:
                break
            pendientes += ciclo.agregar(frs)
            if a.ciclos == "cada" or ciclo.toca(pendientes):
                ciclo.correr(pendientes)
                pendientes = 0
        _fila(f"fin: {len(ciclo.historia)} ciclos; fragmentos salteados "
              f"{lector.salteados} (de senales de otra version "
              f"{lector.otra_version}); sin h {ciclo.sin_h}; version "
              f"{ciclo.version_serv}")
        return ciclo.historia
    mapa = [tuple(x.split("=", 1)) for x in a.ruta_servidor]
    servidor = Servidor(a.servidor, mapa)
    if a.tope is not None:
        servidor.cli._pedido("POST", "/vivo/corrector",
                             {"accion": "tope", "tope": float(a.tope)})
        s = servidor.servicio()
        # con una capa en servicio el tope nuevo le cambiaria la g sin cambiar de
        # version: solo con la ranura 0
        ok = (s["tope"] is not None and abs(s["tope"] - a.tope) < 1e-6
              and s["ranura"] == 0)
        _fila(f"tope {'ok' if ok else 'MAL'}: pedido {a.tope:g}, el engine dice "
              f"{s['tope']} (ranura en servicio {s['ranura']}, version "
              f"{s['version']})")
        if not ok:
            raise SystemExit(2)
    sin_fin = a.minutos <= 0
    if sin_fin and a.sin_volcar:
        _fila("--minutos 0 pide volcar (el volcado de cada vuelta dice si el engine "
              "sigue arriba)")
        raise SystemExit(2)
    fin = math.inf if sin_fin else time.time() + 60 * a.minutos
    # con el engine abajo (o arrancando) no se cae: espera y reintenta hasta el fin
    # de los minutos (con --minutos 0, hasta CAIDO_MIN); ``--cargar-desde`` cuenta
    # desde que el engine respondio
    fin_arranque = time.time() + 60 * CAIDO_MIN if sin_fin else fin
    ciclo, intentos = None, 0
    while ciclo is None:
        try:
            ciclo = Ciclo(a, salida, servidor)
        except ERRORES as e:
            intentos += 1
            if time.time() >= fin_arranque:
                _fila(f"fin: el engine no respondio en {intentos} intentos "
                      f"({codigo_de(e)})")
                return []
            if intentos == 1:
                _fila(f"engine sin respuesta al arrancar ({codigo_de(e)}): espero y "
                      f"reintento cada {a.espera:g} s")
            time.sleep(min(a.espera, max(0.0, fin_arranque - time.time())))
    if intentos:
        _fila(f"engine respondio despues de {intentos} intentos")
    # la carpeta del arranque en curso: la que publica el engine (se espera)
    raiz = pathlib.Path(a.raiz) if a.raiz else None
    fin_carpeta = time.time() + 60 * CAIDO_MIN if sin_fin else fin
    while raiz is None and time.time() < fin_carpeta:
        if ciclo.carpeta and pathlib.Path(ciclo.carpeta).is_dir():
            raiz = pathlib.Path(ciclo.carpeta)
            break
        _fila("esperando la carpeta de la captura del engine "
              f"({ciclo.carpeta or 'sin publicar'})")
        time.sleep(min(a.espera, max(0.0, fin_carpeta - time.time())))
        try:
            ciclo.sincronizar()
        except ERRORES as e:
            _fila(f"estado ilegible: {codigo_de(e)}")
    if raiz is None:
        _fila("fin: la captura del engine no aparecio")
        return ciclo.historia
    lector = Lector(raiz)
    if a.desde_ahora:
        # solo lo que la captura cierre desde ahora (la sesion en curso)
        lector.vistos = {d.name for d in FMT.fragmentos(raiz)}
        _fila(f"desde ahora: {len(lector.vistos)} fragmentos ya cerrados no se leen")
    dur = (f"mientras el engine conteste (sin respuesta {CAIDO_MIN:g} min: fin)"
           if sin_fin else f"{a.minutos} min")
    _fila(f"en vivo: {raiz}; salida {salida}; {dur}; "
          f"{'sin cargar' if a.sin_cargar else 'carga lo que mejora'}; "
          f"{'sin volcar' if a.sin_volcar else 'volcar en cada vuelta y al salir'}; "
          + texto_ciclos(a))
    previas = {}
    if not a.sin_volcar:
        previas = {s: signal.signal(s, al_salir(servidor))
                   for s in (signal.SIGTERM, signal.SIGINT)}
    pendientes = 0
    caido_desde = None
    try:
        while time.time() < fin:
            if not a.sin_volcar:
                if pedir_volcado(servidor, ciclo):
                    caido_desde = None
                else:
                    caido_desde = caido_desde or time.time()
                    if sin_fin and time.time() - caido_desde >= 60 * CAIDO_MIN:
                        _fila(f"fin: el engine no contesta hace {CAIDO_MIN:g} min "
                              f"({ciclo.volcado_error})")
                        break
            frs = lector.nuevos()
            pendientes += ciclo.agregar(frs) if frs else 0
            # el ciclo se dispara con ``pendientes >= --cada`` (las filas que ya
            # estaban cuentan en el primero) o, con ``--ciclos doble``, con las
            # posiciones verificadas en el umbral: ese es el avance que se informa
            servidor.informar(*ciclo.avance(pendientes))
            if ciclo.toca(pendientes):
                ciclo.correr(pendientes)
                pendientes = 0
                servidor.informar(*ciclo.avance(pendientes))
                continue
            time.sleep(min(a.espera, max(0.0, fin - time.time())))
        if not a.sin_volcar:
            # al terminar los ``--minutos``: el mismo ultimo volcado que con la senal
            try:
                servidor.volcar(True, VOLCAR_FINAL_S)
                _fila("fin de los minutos: ultimo volcado ok")
            except ERRORES as e:
                _fila(f"fin de los minutos: ultimo volcado sin respuesta "
                      f"({codigo_de(e)})")
    except Salida as e:
        _fila(f"senal {e.args[0]}: sale sin terminar la vuelta")
    finally:
        for s, h in previas.items():
            signal.signal(s, h)
    _fila(f"fin: {len(ciclo.historia)} ciclos; fragmentos salteados "
          f"{lector.salteados} (de senales de otra version "
          f"{lector.otra_version}); sin h {ciclo.sin_h}; version en servicio "
          f"{ciclo.version_serv}")
    return ciclo.historia


if __name__ == "__main__":
    main()
