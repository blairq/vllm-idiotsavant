"""Entrenador en vivo de la capa int8 de la cabeza del borrador (CPU; carga por HTTP).

Con el engine de prueba arriba con ``VLLM_Q4_VIVO_CABEZA=1`` (y la captura liviana
del borrador vivo con los campos de la cabeza): lee los fragmentos que cierra la
captura del arranque en curso (nada de capturas anteriores: al iniciar, todo de
cero), entrena una candidata por vueltas acotadas y la pone en servicio por
``POST /vivo/cabeza`` cuando mejora. El cambio es una orden entre pasos: la carga
va a la ranura libre y el uso es un entero en la placa que el grafo lee en el paso
siguiente, asi que la generacion no se corta.

Una vuelta (``--pasos`` pasos o ``--segundos`` de entrenamiento, lo que llegue
antes; la candidata y el estado de Adam siguen de una vuelta a la otra):

1. ``volcar`` sin esperar (la captura cierra el bloque abierto) y los fragmentos
   nuevos (``cabeza_i8_entrenar.leer_posiciones``), con una ventana de las
   ``--ventana`` posiciones mas recientes.
2. Particion por tiempo: los pedidos mas recientes (``--apartar``) quedan
   apartados, salvo los que alguna vuelta ya uso para entrenar.
3. Entrenamiento sobre el resto, exportacion a enteros y la comprobacion de que la
   emulacion entera de lo exportado es la pasada de entrenamiento (si no, no se
   carga).
4. Medicion en las ultimas ``--medir`` posiciones apartadas, con el vocabulario
   entero y la cuenta exacta (``Cadena``): la version en servicio (emulada con sus
   pesos; la 0 es la cabeza de siempre) contra la candidata, pareadas.
5. Decision: «el token real queda primero», diferencia pareada con IC95 agrupado
   por pedido (``reproducir.dif_pareada``); se carga si el limite inferior es > 0
   y las guardas no dan peor: «el token real entre los 16» y log q'(y) (softmax del
   vocabulario entero), cada una con el limite superior de su IC95 >= 0. Si no, la
   orden ``descartado`` (solo se cuenta, para las metricas).

La fidelidad (los 16 de la cadena emulada con la version en servicio contra los
capturados, salvo empates de bf16 en el 16.o) sale en la fila de cada vuelta: es
informativa, no corta.

Si el engine vuelve a la ranura 0 con una version nuestra en servicio, la
candidata se reinicia; si la carpeta de la captura cambia (otro arranque), todo
de cero. El avance va a ``POST /vivo/corrector {"entrenador": ...}`` (las mismas
metricas que la capa correctora). SIGTERM o SIGINT: un ultimo ``volcar`` con
espera («ultimo volcado ok») y fin. ``--minutos 0``: sin limite (mientras el
engine conteste).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import sys
import time

if __name__ == "__main__":
    _h = "4"
    for _i, _x in enumerate(sys.argv):
        if _x == "--hilos" and _i + 1 < len(sys.argv):
            _h = sys.argv[_i + 1]
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, _h)

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import cabeza_i8_entrenar as E  # noqa: E402

CF, FMT = E.CF, E.FMT
ERRORES = (RuntimeError, OSError, ValueError)
CAIDO_MIN = 10.0         # --minutos 0: minutos sin respuesta para darlo por bajado
VOLCAR_TOPE_S = 10
VOLCAR_FINAL_S = 5


def _fila(texto: str) -> None:
    print(f"fila cabeza_i8_vivo {texto}", flush=True)


def codigo_de(e: Exception) -> str:
    import re

    m = re.search(r"HTTP (\d+)", str(e))
    return m.group(1) if m else type(e).__name__


class Salida(BaseException):
    """SIGTERM o SIGINT (despues del ultimo ``volcar``)."""


# --- servidor -------------------------------------------------------------------------


class Servidor:
    """``/vivo/estado``, ``/vivo/cabeza`` y ``/vivo/corrector`` (volcar y avance).
    La clave se lee como la leen las herramientas ``vivo_engine`` y no se escribe
    ni se imprime."""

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
        self._aviso = False

    def servicio(self) -> dict:
        """``{"usar", "version", "archivo", "carpeta"}`` de ``/vivo/estado`` (el
        bloque ``cabeza`` del rango 0 y la carpeta de la captura del corrector)."""
        return servicio_de(self.cli.estado(), self.cli.al_host)

    def cargar(self, version: int, archivo: pathlib.Path, sha: str,
               prueba: dict) -> dict:
        """Una sola orden: a la ranura libre y en servicio."""
        return self.cli._pedido("POST", "/vivo/cabeza", {
            "accion": "cargar", "archivo": self.cli.al_servidor(str(archivo)),
            "version": version, "sha256": sha, "usar": True, "prueba": prueba,
            "motivo": "cabeza_i8_vivo"})

    def descartar(self, version: int, prueba: dict) -> None:
        self.cli._pedido("POST", "/vivo/cabeza", {
            "accion": "descartado", "version": version, "prueba": prueba})

    def informar(self, nuevas: int, cada: int) -> None:
        """El avance hacia la proxima vuelta (``vllm:q4_vivo_capa_avance``). Un
        fallo no corta: la primera vez deja una fila."""
        try:
            self.cli._pedido("POST", "/vivo/corrector",
                             {"entrenador": {"nuevas": int(nuevas), "cada": int(cada),
                                             "origen": "cabeza"}})
        except ERRORES as e:
            if not self._aviso:
                self._aviso = True
                _fila(f"avance: informe al engine fallido ({codigo_de(e)}); sigue")

    def volcar(self, esperar: bool, tope: float) -> dict:
        viejo = self.cli.tope
        self.cli.tope = tope
        try:
            return self.cli._pedido("POST", "/vivo/corrector",
                                    {"accion": "volcar", "esperar": esperar})
        finally:
            self.cli.tope = viejo


def servicio_de(estado: dict, al_host=str) -> dict:
    c = estado.get("cabeza")
    if not isinstance(c, dict) or "usar" not in c:
        raise RuntimeError("/vivo/estado sin el bloque cabeza (el engine no tiene "
                           "VLLM_Q4_VIVO_CABEZA=1)")
    corr = estado.get("corrector") or {}
    cap = corr.get("captura") if isinstance(corr, dict) else None
    carpeta = cap.get("carpeta") if isinstance(cap, dict) else None
    arch = c.get("archivo")
    v_tab = int((estado.get("tabla") or {}).get("version") or 0)
    return {"usar": int(c["usar"]), "version": int(c.get("version") or 0),
            "archivo": al_host(arch) if arch else None,
            "carpeta": al_host(carpeta) if carpeta else None,
            "version_otra": v_tab}


# --- decision -------------------------------------------------------------------------


def _tomar_balanceado_pedidos(ap: np.ndarray, ped: np.ndarray,
                              medir: int) -> np.ndarray:
    """Hasta ``medir`` posiciones de ``ap`` repartidas entre TODOS los pedidos
    apartados (evita que un solo pedido largo de 2000 tokens se coma toda la
    muestra de medicion y dispare el IC95)."""
    idx = np.nonzero(ap)[0]
    if len(idx) <= medir:
        return idx
    u = np.unique(ped[idx])
    por_ped = max(1, medir // len(u))
    sel = []
    for p in u:
        ip = idx[ped[idx] == p]
        sel.append(ip[-por_ped:])
    out = np.sort(np.concatenate(sel))
    return out[-medir:]


def decidir(serv: dict, cand: dict, pedidos: np.ndarray) -> dict:
    """Las tres diferencias pareadas (candidata menos servida, IC95 agrupado por
    pedido) y la decision: mejora significativa (IC95 inferior > 0) en «entre los
    16» (recall@16) o en «primero» (top-1), con las tres metricas sin regresion
    (IC95 superior >= 0)."""
    from vivo.reproducir import dif_pareada

    d1 = dif_pareada(cand["top1"], serv["top1"], pedidos)
    d16 = dif_pareada(cand["en16"], serv["en16"], pedidos)
    dq = dif_pareada(cand["logq"], serv["logq"], pedidos)

    def lo(d):
        return d["ic95"][0] if d["ic95"] else None

    def hi(d):
        return d["ic95"][1] if d["ic95"] else None

    m16 = d16["n"] > 0 and lo(d16) is not None and lo(d16) > 0
    m1 = d1["n"] > 0 and lo(d1) is not None and lo(d1) > 0
    mejora = m16 or m1
    guardas = (hi(d16) is not None and hi(d16) >= 0
               and hi(d1) is not None and hi(d1) >= 0
               and hi(dq) is not None and hi(dq) >= 0)
    empeora = (d16["n"] > 0 and d16["dif"] < 0 and d1["dif"] < 0)
    return {"primero": d1, "en16": d16, "logq": dq, "mejora": bool(mejora),
            "guardas": bool(guardas), "cargar": bool(mejora and guardas),
            "empeora": bool(empeora)}


def prueba_de(dec: dict, contra: int, pedidos: int) -> dict:
    """La ``prueba`` de la orden (``rutas._prueba``): ``nueva``/``anterior`` = «el
    token real entre los 16» de la candidata y de la servida, ``margen``/
    ``superior`` el IC95 de la diferencia."""
    d = dec["en16"]
    ic95 = d["ic95"] or (None, None)
    return {"nueva": d["media_a"], "anterior": d["media_b"],
            "margen": ic95[0], "superior": ic95[1],
            "pedidos": int(pedidos), "posiciones": int(d["n"]), "contra": int(contra)}


def _ic(d: dict, escala: float = 100.0) -> str:
    if not d["n"]:
        return "sin posiciones"
    a, b = d["ic95"]
    return f"{escala * d['dif']:+.2f} [{escala * a:+.2f}, {escala * b:+.2f}]"


# --- datos ----------------------------------------------------------------------------


class Datos:
    """Las posiciones de la captura del arranque en curso (ventana de las mas
    recientes) y los pedidos ya usados para entrenar."""

    def __init__(self, raiz: pathlib.Path, ventana: int) -> None:
        self.raiz = raiz
        self.ventana = ventana
        self.vistos: set[str] = set()
        self.partes: list[dict] = []
        self.c = E.cuentas_vacias()
        self.entrenados: set[int] = set()

    def nuevos(self) -> int:
        n = 0
        for d in FMT.fragmentos(self.raiz):
            if d.name in self.vistos:
                continue
            self.vistos.add(d.name)
            p = E.leer_posiciones(d, self.c)
            if p is not None and len(p["y"]):
                self.partes.append(p)
                n += len(p["y"])
        tot = sum(len(p["y"]) for p in self.partes)
        while len(self.partes) > 1 and tot - len(self.partes[0]["y"]) >= self.ventana:
            tot -= len(self.partes.pop(0)["y"])
        return n

    def posiciones(self) -> dict:
        return E.juntar(self.partes) if self.partes else {}


# --- la vuelta ------------------------------------------------------------------------


def decidir_htarget(serv: dict, cand: dict, pedidos: np.ndarray) -> dict:
    """Decision sin emular lm_head: compara similitud coseno y -MSE normalizado
    contra h_target (IC95 pareado por pedido/bloque). Promueve si coseno mejora
    con IC95 > 0 y -MSE no regresa."""
    from vivo.reproducir import dif_pareada

    dcos = dif_pareada(cand["cos"], serv["cos"], pedidos)
    dmse = dif_pareada(cand["neg_mse"], serv["neg_mse"], pedidos)

    def lo(d):
        return d["ic95"][0] if d["ic95"] else None

    def hi(d):
        return d["ic95"][1] if d["ic95"] else None

    mejora = dcos["n"] > 0 and lo(dcos) is not None and lo(dcos) > 0
    guardas = (hi(dcos) is not None and hi(dcos) >= 0
               and hi(dmse) is not None and hi(dmse) >= 0)
    empeora = dcos["n"] > 0 and dcos["dif"] < 0
    return {"primero": dcos, "en16": dcos, "logq": dmse, "mejora": bool(mejora),
            "guardas": bool(guardas), "cargar": bool(mejora and guardas),
            "empeora": bool(empeora), "modo": "h_target"}


class Vivo:
    def __init__(self, a, salida: pathlib.Path, servidor: Servidor) -> None:
        self.a = a
        self.salida = salida
        self.srv = servidor
        self.dev = None
        self.q = self.s = None
        self.qf = None
        self.cad = None
        self.datos: Datos | None = None
        self.capa = None
        self._estado_servida: dict | None = None
        self.servida: dict | None = None      # pesos de la version en servicio
        self.version_serv = 0
        self.ultima = 0
        self.vueltas: list[dict] = []
        self.cargadas = 0
        self.descartadas = 0
        self._warm_intentado = False
        if getattr(a, "modo_objetivo", "auto") == "lm_head":
            self.q, self.s = E.cabeza_q4(pathlib.Path(a.cabeza_dir))

    def _asegurar_dispositivo(self, usar_htarget: bool = False) -> None:
        """Resuelve ``self.dev`` una vez que el engine ya cargo las GPUs."""
        if self.dev is None:
            self.dev = E.elegir_dispositivo(getattr(self.a, "dispositivo", "auto"))
            _fila(f"dispositivo de entrenamiento/medicion: {self.dev} "
                  f"(objetivo {'h_target sin lm_head' if usar_htarget else 'lm_head'})")
        if not usar_htarget and self.q is None:
            t0 = time.time()
            self.q, self.s = E.cabeza_q4(pathlib.Path(self.a.cabeza_dir))
            _fila(f"lm_head cargado bajo demanda: q {tuple(self.q.shape)} "
                  f"({time.time() - t0:.1f} s)")
        if not usar_htarget and self.cad is None:
            self.cad = E.Cadena(self.q, self.s, dev=self.dev)

    def _ruta_ultimo(self) -> pathlib.Path:
        return self.salida.parent / "ultimo_cabeza.safetensors"

    def _intentar_warm_start(self) -> None:
        if self._warm_intentado or getattr(self.a, "de_cero", False):
            return
        self._warm_intentado = True
        if self.version_serv != 0:
            return
        ult = self._ruta_ultimo()
        if not ult.is_file():
            return
        try:
            leido = CF.leer_pesos(ult.read_bytes())
            p = leido["pesos"]
            version = max(self.ultima + 1, 1)
            ruta = self.salida / f"cabeza_v{version}.safetensors"
            sha = CF.escribir_pesos(ruta, p, version, {
                "warm_start": str(ult), "desde_version": leido["version"]})
            self.srv.cargar(version, ruta, sha, None)
            self.servida, self.version_serv = p, version
            self.ultima = version
            self.cargadas += 1
            _fila(f"warm-start: cargada version {version} desde {ult.name} "
                  f"(era v{leido['version']})")
        except Exception as e:  # noqa: BLE001
            _fila(f"warm-start omitido ({type(e).__name__}: {str(e)[:160]})")

    def _cambiar_a_cpu(self, motivo: str) -> None:
        import torch

        if self.dev.type == "cpu":
            return
        _fila(f"GPU -> CPU ({motivo})")
        self.dev = torch.device("cpu")
        self.qf = None
        self.cad = E.Cadena(self.q, self.s, dev=self.dev) if self.q is not None else None
        self.capa = None
        self._estado_servida = None
        torch.cuda.empty_cache()

    def reiniciar_candidata(self, motivo: str) -> None:
        self.capa = None
        self._estado_servida = None
        _fila(f"candidata de cero: {motivo}")

    def _restaurar_servida(self) -> None:
        if self._estado_servida is not None and self.capa is not None:
            self.capa.restaurar_estado(self._estado_servida)
        else:
            self.capa = None

    def sincronizar(self, s: dict) -> None:
        """El servicio del engine: otra carpeta (otro arranque) = todo de cero; la
        ranura 0 con una version nuestra en servicio = candidata de cero; una
        version que no es la que cargamos = sus pesos desde su archivo."""
        carpeta = pathlib.Path(s["carpeta"]) if s["carpeta"] else None
        if carpeta is not None and (self.datos is None
                                    or self.datos.raiz != carpeta):
            if self.datos is not None:
                _fila(f"otra captura ({carpeta}): otro arranque, todo de cero")
            self.datos = Datos(carpeta, self.a.ventana)
            self.capa = None
            self._estado_servida = None
            self.servida, self.version_serv = None, 0
        for vv in (s["version"], s.get("version_otra") or 0):
            if 0 < vv < 1_000_000:
                self.ultima = max(self.ultima, vv)
        if s["version"] == self.version_serv:
            if self.version_serv == 0:
                self._intentar_warm_start()
            return
        if s["usar"] == 0:
            self.reiniciar_candidata(f"el engine volvio a la ranura 0 (estaba la "
                                     f"version {self.version_serv})")
            self.servida, self.version_serv = None, 0
            return
        # una version que no cargo esta vuelta (otra corrida del entrenador o
        # ``vivo_engine cabeza``): sus pesos desde el archivo que dice el engine
        if not s["archivo"]:
            raise RuntimeError(f"version {s['version']} en servicio sin archivo")
        leido = CF.leer_pesos(pathlib.Path(s["archivo"]).read_bytes())
        if leido["version"] != s["version"]:
            raise RuntimeError(f"{s['archivo']}: version {leido['version']}, el "
                               f"engine dice {s['version']}")
        self.servida, self.version_serv = leido["pesos"], s["version"]
        self._estado_servida = None
        if 0 < s["version"] < 1_000_000:
            self.ultima = max(self.ultima, s["version"])
        _fila(f"en servicio la version {s['version']} ({s['archivo']})")

    def vuelta(self, nuevas: int) -> dict:
        import torch

        a, t0 = self.a, time.time()
        pos = self.datos.posiciones()
        tiene_ht = ("htq" in pos and "sht" in pos
                    and bool((pos["sht"] > 0).sum() >= 400))
        modo_req = getattr(a, "modo_objetivo", "auto")
        usar_ht = (modo_req == "h_target") or (modo_req == "auto" and tiene_ht)
        if usar_ht and not tiene_ht:
            return {"vuelta": None, "motivo": "esperando posiciones con h_target"}
        self._asegurar_dispositivo(usar_htarget=usar_ht)
        ped = pos["pedido"]
        ent, ap = E.apartar(pos, a.apartar)
        ya = np.isin(ped, np.fromiter(self.datos.entrenados, np.int64,
                                      len(self.datos.entrenados)))
        ap &= ~ya
        ent &= ~ap
        ia = _tomar_balanceado_pedidos(ap, ped, a.medir)
        n_ap = len(np.unique(ped[ia]))
        grupos_val = ped[ia]
        min_pos = min(a.minimo, 1200) if self.version_serv == 0 else a.minimo
        # Arranque rapido en trabajos cortos: si hay pocos pedidos distintos pero ya
        # tenemos suficientes posiciones, partir por tiempo y agrupar en bloques de ~200
        if (n_ap < a.pedidos_min or ent.sum() < min_pos) and len(ped) >= min_pos + 400:
            n_tot = len(ped)
            n_val = max(400, min(a.medir, int(round(a.apartar * n_tot))))
            corte = n_tot - n_val
            if corte >= min_pos:
                ent = np.zeros(n_tot, bool)
                ent[:corte] = True
                ia = np.arange(corte, n_tot, dtype=np.int64)
                if len(ia) > a.medir:
                    ia = ia[-a.medir:]
                n_bloq = max(4, len(ia) // 200)
                grupos_val = (np.arange(len(ia)) * n_bloq) // max(len(ia), 1)
                n_ap = int(len(np.unique(grupos_val)))
        if n_ap < a.pedidos_min or ent.sum() < min_pos:
            return {"vuelta": None, "motivo": f"{n_ap} pedidos apartados nuevos y "
                    f"{int(ent.sum())} posiciones para entrenar (faltan)"}
        if self.capa is None:
            self.capa = E.Capa(pos["xq"][np.nonzero(ent)[0][:4096]], a.semilla,
                               dev=self.dev)
            if self.servida is not None:
                self.capa.cargar_pesos(self.servida)
                self._estado_servida = self.capa.clonar_estado()
        t1 = time.time()
        if usar_ht:
            try:
                hist = E.entrenar_htarget(self.capa, pos, ent, a.pasos, a.lote,
                                          a.lr, a.semilla + len(self.vueltas),
                                          hasta=t1 + a.segundos)
            except torch.OutOfMemoryError:
                self._cambiar_a_cpu("OOM en entrenar_htarget")
                return {"vuelta": None, "motivo": "reintento en CPU tras OOM GPU"}
        else:
            cuenta = np.bincount(pos["y"][ent], minlength=self.q.shape[0])
            frec = np.sort(np.argsort(-cuenta, kind="stable")[:a.frecuentes])
            try:
                hist = E.entrenar(self.capa, pos, ent, self.q, self.s, frec, a.pasos,
                                  a.lote, a.lr, a.semilla + len(self.vueltas),
                                  hasta=t1 + a.segundos, qf=self.qf)
            except torch.OutOfMemoryError:
                self._cambiar_a_cpu("OOM en entrenar")
                return {"vuelta": None, "motivo": "reintento en CPU tras OOM GPU"}
        seg = time.time() - t1
        # solo marcar pedidos completos cuando usamos particion por pedido
        if np.array_equal(grupos_val, ped[ia]):
            self.datos.entrenados.update(int(x) for x in np.unique(ped[ent]))
        p = self.capa.exportar()
        pj_a, anc_a = pos["j"][ia], pos["ancla"][ia]
        with torch.no_grad():
            xf = self.capa.adelante(
                torch.from_numpy(pos["xq"][ia].astype(
                    np.float32 if self.dev.type == "cuda" else np.float64)
                ).to(self.dev, self.capa.dt),
                pos_j=pj_a, ancla=anc_a, duro=True)
        xe = CF.emular(pos["xq"][ia], p, pos_j=pj_a, ancla=anc_a)
        coinc = int((xf.cpu().numpy().astype(np.int64) == xe.astype(np.int64)).sum())
        exp_ok = coinc == xe.size
        # la servida (emulada con sus pesos) y la candidata, en las mismas posiciones
        t2 = time.time()
        xs = (pos["xq"][ia] if self.servida is None
              else CF.emular(pos["xq"][ia], self.servida, pos_j=pj_a,
                             ancla=anc_a))
        if usar_ht:
            ok_ht = pos["sht"][ia] > 0
            if not ok_ht.any():
                return {"vuelta": None, "motivo": "sin posiciones apartadas con h_target"}
            serv = E.medir_htarget(xs[ok_ht], pos["sx"][ia][ok_ht],
                                   pos["htq"][ia][ok_ht], pos["sht"][ia][ok_ht])
            cand = E.medir_htarget(xe[ok_ht], pos["sx"][ia][ok_ht],
                                   pos["htq"][ia][ok_ht], pos["sht"][ia][ok_ht])
            seg_medir = time.time() - t2
            dec = decidir_htarget(serv, cand, grupos_val[ok_ht])
            fid_dict = {"posiciones": 0, "empates": 0, "exactos": 0}
        else:
            try:
                serv = self.cad.medir(xs, pos["sx"][ia], pos["y"][ia], cand=pos["cand"][ia])
                cand = self.cad.medir(xe, pos["sx"][ia], pos["y"][ia])
            except torch.OutOfMemoryError:
                self._cambiar_a_cpu("OOM en medir")
                serv = self.cad.medir(xs, pos["sx"][ia], pos["y"][ia], cand=pos["cand"][ia])
                cand = self.cad.medir(xe, pos["sx"][ia], pos["y"][ia])
            seg_medir = time.time() - t2
            misma = pos["cab_version"][ia] == self.version_serv
            dec = decidir(serv, cand, grupos_val)
            fid_dict = {"posiciones": int(misma.sum()),
                        "empates": int(serv["fiel_empates"][misma].sum()),
                        "exactos": int(serv["fiel"][misma].sum())}
        version = self.ultima + 1
        prueba = prueba_de(dec, self.version_serv, n_ap)
        r = {"vuelta": len(self.vueltas) + 1, "posiciones": int(len(ped)),
             "nuevas": int(nuevas), "entrenar": int(ent.sum()), "medidas": int(len(ia)),
             "pedidos_apartados": int(n_ap), "pasos": int(self.capa.pasos_hechos),
             "segundos_entrenar": round(seg, 1), "perdida": hist,
             "exportacion": [coinc, int(xe.size)], "segundos_medir": round(seg_medir, 1),
             "fidelidad": fid_dict, "modo": "h_target" if usar_ht else "lm_head",
             "servida": self.version_serv, "candidata": version,
             "primero": dec["primero"], "en16": dec["en16"], "logq": dec["logq"],
             "decision": None}
        if not exp_ok:
            self._restaurar_servida()
            r["decision"] = "exportacion MAL: no se carga"
        elif dec["cargar"]:
            ruta = self.salida / f"cabeza_v{version}.safetensors"
            sha = CF.escribir_pesos(ruta, p, version, {
                "captura": str(self.datos.raiz), "vuelta": r["vuelta"],
                "contra": self.version_serv})
            try:
                self.srv.cargar(version, ruta, sha, prueba)
                s = self.srv.servicio()
                if s["version"] != version:
                    raise RuntimeError(f"el engine sirve la version {s['version']}")
                self.servida, self.version_serv = p, version
                self._estado_servida = self.capa.clonar_estado()
                self.ultima = version
                self.cargadas += 1
                try:
                    CF.escribir_pesos(self._ruta_ultimo(), p, version, {
                        "captura": str(self.datos.raiz), "vuelta": r["vuelta"]})
                    viejos = sorted(self.salida.glob("cabeza_v*.safetensors"),
                                    key=lambda f: f.stat().st_mtime)
                    for fv in viejos[:-2]:
                        fv.unlink(missing_ok=True)
                except OSError:
                    pass
                r["decision"] = f"cargada version {version} ({ruta.name})"
            except ERRORES as e:
                self._restaurar_servida()
                r["decision"] = f"carga MAL ({codigo_de(e)}: {str(e)[:200]})"
        else:
            if dec.get("empeora"):
                self._restaurar_servida()
            self.ultima = version
            try:
                self.srv.descartar(version, prueba)
            except ERRORES as e:
                _fila(f"descartado: el engine no lo anoto ({codigo_de(e)})")
            self.descartadas += 1
            r["decision"] = ("descartada: " + ("no mejora «entre los 16» ni «primero»" if not dec["mejora"]
                                               else "las guardas dan peor"))
        r["segundos"] = round(time.time() - t0, 1)
        self.vueltas.append(r)
        _fila(texto_vuelta(r))
        return r


def texto_vuelta(r: dict) -> str:
    f = r["fidelidad"]
    fid = (f"fidelidad (informativa) con la version {r['servida']}: "
           + (f"los 16 emulados = capturados salvo empates en {f['empates']} de "
              f"{f['posiciones']} ({100 * f['empates'] / f['posiciones']:.2f} %), "
              f"exactos {f['exactos']}" if f["posiciones"] else "sin posiciones "
              "servidas con esa version"))
    c, t = r["exportacion"]
    return (f"vuelta {r['vuelta']}: posiciones {r['posiciones']} (nuevas "
            f"{r['nuevas']}), entrenar {r['entrenar']}, medidas {r['medidas']} de "
            f"{r['pedidos_apartados']} pedidos apartados; {r['pasos']} pasos en "
            f"{r['segundos_entrenar']:g} s, perdida {r['perdida']}; exportacion "
            f"{'ok' if c == t else 'MAL'} {c} de {t}; {fid}; candidata contra la "
            f"version {r['servida']} (puntos, IC95 por pedido): primero "
            f"{_ic(r['primero'])}, entre los 16 {_ic(r['en16'])}, log q'(y) "
            f"{_ic(r['logq'], 1.0)}; {r['decision']}; {r['segundos']:g} s "
            f"(medir {r['segundos_medir']:g} s)")


# --- principal ------------------------------------------------------------------------


def al_salir(servidor: Servidor):
    def manejar(signum, frame):
        try:
            servidor.volcar(True, VOLCAR_FINAL_S)
            _fila(f"senal {signum}: ultimo volcado ok")
        except ERRORES as e:
            _fila(f"senal {signum}: ultimo volcado sin respuesta ({codigo_de(e)})")
        raise Salida(signum)
    return manejar


def principal(a) -> int:
    import torch

    torch.set_num_threads(a.hilos)
    if a.prioridad:
        os.nice(a.prioridad)
    import candado_gpu

    salida = pathlib.Path(a.salida) if a.salida else (
        candado_gpu.datos() / "t" / "borrador_vivo" / "cabeza_i8_vivo"
        / time.strftime("%Y%m%d-%H%M%S"))
    try:
        salida.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _fila(f"fin: no puedo escribir en {salida} ({type(e).__name__}: {e})")
        return 2
    srv = Servidor(a.servidor, [tuple(x.split("=", 1)) for x in a.ruta_servidor])
    sin_fin = a.minutos <= 0
    fin = float("inf") if sin_fin else time.time() + 60 * a.minutos
    t0 = time.time()
    v = Vivo(a, salida, srv)
    q_info = f"q {tuple(v.q.shape)}" if v.q is not None else "sin lm_head (h_target)"
    _fila(f"cabeza {a.cabeza_dir}: {q_info} ({time.time() - t0:.0f} s); "
          f"dispositivo {a.dispositivo}; objetivo {a.modo_objetivo}; salida {salida}; "
          + ("sin limite (mientras el engine conteste)" if sin_fin
             else f"{a.minutos:g} min") + f"; vuelta {a.pasos} pasos o "
          f"{a.segundos:g} s, medir {a.medir}, cada {a.cada} posiciones nuevas")
    previas = {s: signal.signal(s, al_salir(srv))
               for s in (signal.SIGTERM, signal.SIGINT)}
    caido = None
    esperando = False
    pendientes = 0
    try:
        while time.time() < fin:
            try:
                srv.volcar(False, VOLCAR_TOPE_S)
                v.sincronizar(srv.servicio())
                caido = None
            except ERRORES as e:
                if caido is None:
                    caido = time.time()
                    _fila(f"engine sin respuesta ({codigo_de(e)}: {str(e)[:200]}): "
                          f"espero y reintento cada {a.espera:g} s")
                if sin_fin and time.time() - caido >= 60 * CAIDO_MIN:
                    _fila(f"fin: el engine no contesta hace {CAIDO_MIN:g} min")
                    break
                time.sleep(a.espera)
                continue
            if v.datos is None:
                if not esperando:
                    esperando = True
                    _fila("esperando la carpeta de la captura del engine")
                time.sleep(a.espera)
                continue
            pendientes += v.datos.nuevos()
            cada_eff = min(a.cada, 1200) if v.version_serv == 0 else a.cada
            primera = not v.vueltas
            srv.informar(pendientes, cada_eff)
            if pendientes >= cada_eff or (primera and pendientes >= a.minimo):
                r = v.vuelta(pendientes)
                if r["vuelta"] is not None:
                    pendientes = 0
                    srv.informar(0, cada_eff)
                    continue
                _fila(f"sin vuelta: {r.get('motivo')} (pendientes {pendientes})")
            else:
                _fila(f"espera: {pendientes} posiciones nuevas de {cada_eff}")
            time.sleep(min(a.espera, max(0.0, fin - time.time())))
        try:
            srv.volcar(True, VOLCAR_FINAL_S)
            _fila("fin de los minutos: ultimo volcado ok")
        except ERRORES as e:
            _fila(f"fin de los minutos: ultimo volcado sin respuesta ({codigo_de(e)})")
    except Salida as e:
        _fila(f"senal {e.args[0]}: sale sin terminar la vuelta")
    finally:
        for s, h in previas.items():
            signal.signal(s, h)
    (salida / "vueltas.json").write_text(json.dumps(v.vueltas, indent=1, default=str))
    _fila(f"fin: {len(v.vueltas)} vueltas, cargadas {v.cargadas}, descartadas "
          f"{v.descartadas}, version en servicio {v.version_serv}; "
          f"{salida / 'vueltas.json'}")
    return 0


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--servidor", default=os.environ.get("VLLM_Q4_VIVO_URL",
                                                         "http://127.0.0.1:8360"))
    ap.add_argument("--ruta-servidor", action="append", default=[],
                    help="HOST=CONTENEDOR: prefijo de rutas (por defecto iguales)")
    ap.add_argument("--minutos", type=float, default=0,
                    help="0: sin limite, mientras el engine conteste")
    ap.add_argument("--espera", type=float, default=10.0)
    ap.add_argument("--cada", type=int, default=3000,
                    help="posiciones verificadas nuevas para una vuelta")
    ap.add_argument("--minimo", type=int, default=1200,
                    help="posiciones para entrenar antes de la primera vuelta")
    ap.add_argument("--pedidos-min", type=int, default=3,
                    help="pedidos apartados nuevos minimos para medir")
    ap.add_argument("--ventana", type=int, default=120_000,
                    help="posiciones mas recientes que se guardan")
    ap.add_argument("--pasos", type=int, default=250)
    ap.add_argument("--segundos", type=float, default=40.0,
                    help="tope del entrenamiento de una vuelta")
    ap.add_argument("--medir", type=int, default=1500,
                    help="posiciones apartadas medidas (vocabulario entero)")
    ap.add_argument("--apartar", type=float, default=0.2)
    ap.add_argument("--frecuentes", type=int, default=4096)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--cabeza-dir", default=f"{E.MODELO}/cabeza")
    ap.add_argument("--salida", default="")
    ap.add_argument("--dispositivo", default="auto",
                    help="auto (GPU con mas VRAM libre >=900 MiB, si no cpu), cpu, cuda:N")
    ap.add_argument("--modo-objetivo", default="auto",
                    choices=("auto", "h_target", "lm_head"),
                    help="auto (h_target si existe, si no lm_head), h_target, lm_head")
    ap.add_argument("--de-cero", action="store_true",
                    help="no cargar ultimo_cabeza.safetensors al arrancar")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--prioridad", type=int, default=10)
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(principal(argumentos()))
