"""Controlador del borrador vivo: sigue la corrida, corre los algoritmos y manda las
ordenes al servidor (seccion 5 de BORRADOR_VIVO.md).

    controlador.py [--corrida DIR] --servidor URL [--algoritmos tau_rejilla,vigia]
                   [--config X.toml] [--solo-mirar] [--clave-env VLLM_API_KEY]
                   [--clave-archivo ENGINE/.env]
                   [--ruta-servidor HOST=CONTENEDOR] [--horas 12]
    controlador.py --simular CORRIDA [--nombre N] [--algoritmos ...] [--cada 30]

En vivo:

* lee ``GET /vivo/estado`` (``carpeta`` de la corrida, ``tau_tramo``, ``alfa_tramo``,
  ``ranura_tramo``, ``version_ranura``) y sigue ``pasos/``: los fragmentos cerrados y
  el ``.parcial`` en curso (filas completas, N por tamano), cada ``cada_s``;
* corre los algoritmos (``vivo/algoritmos``) sobre las filas nuevas y manda sus
  ordenes por HTTP (``POST /vivo/temperatura``, ``/vivo/ranura``, ``/vivo/alfa``,
  ``/vivo/externo``), con la clave de la API de la variable de entorno
  ``--clave-env`` (nunca se escribe); ``--solo-mirar`` no manda nada (las anota);
* escribe cada version del entrenador en ``<corrida>/capas/<tramo>/vNNNNNN
  .safetensors`` y, cuando el vigia promueve una, la copia a la carpeta estable
  ``<datos>/t/borrador_vivo/capas/<tramo>/`` con ``vigente.json`` (archivo, version,
  corrida de origen, aceptacion medida); al arrancar vuelve a cargar la vigente de
  cada tramo en su ranura (alfa queda en 0: lo sube el vigia);
* su registro va a ``<corrida>/controlador/<inicio>/controlador.jsonl`` (el servidor
  anota las ordenes en ``eventos.jsonl``).

``--simular CORRIDA``: lo mismo sobre una corrida grabada, sin servidor y sin
esperar: por ventanas de ``--cada`` segundos de la corrida, la aceptacion de cada
fila del grupo vivo se reproduce bajo el estado simulado (``reproducir.evaluar``) y
las ordenes se aplican a ese estado. Escribe ``serie/`` y ``eventos.jsonl``
comparables con los de la corrida en ``CORRIDA/reproducciones/NOMBRE/`` y un
``resumen.json`` con la ganancia contra el borrador sin cambios (apareada).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import sys
import time
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import leer  # noqa: E402
from vivo import reproducir as Rp  # noqa: E402
from vivo.algoritmos import (  # noqa: E402
    NOMBRES,
    TODOS,
    Entorno,
    Ventana,
    crear,
    leer_config,
)
from vivo.estado import (  # noqa: E402
    NT,
    TRAMOS,
    Estado,
    Orden,
    Registro,
    escribir_json,
    fila_evento,
    guardar_capa,
    leer_capa,
)

RAIZ = pathlib.Path(__file__).resolve().parents[4]


def datos() -> pathlib.Path:
    if os.environ.get("DATOS"):
        return pathlib.Path(os.environ["DATOS"])
    return RAIZ.parent / "datos"


def capas_estables() -> pathlib.Path:
    return datos() / "t" / "borrador_vivo" / "capas"


# --- seguir la corrida ----------------------------------------------------------------


class Anclas:
    """Ancla de cada fila entre ventanas (ver ``cabeza.anclas``)."""

    def __init__(self) -> None:
        self.ult: dict[int, tuple[int, int]] = {}

    def de(self, meta: np.ndarray, emit: np.ndarray) -> np.ndarray:
        out = np.full(len(meta), -1, np.int64)
        for i in np.lexsort((meta["paso"], meta["pedido"])):
            ped = int(meta["pedido"][i])
            if ped < 0:
                continue
            paso = int(meta["paso"][i])
            u = self.ult.get(ped)
            if u is not None and u[0] == paso - 1:
                out[i] = u[1]
            ne = int(meta["n_emit"][i])
            if ne > 0:
                self.ult[ped] = (paso, int(emit[i, ne - 1]))
        return out


class Seguidor:
    """Las filas nuevas de ``pasos/`` desde la ultima vez (fragmentos cerrados y el
    ``.parcial`` en curso)."""

    def __init__(self, corrida: leer.Corrida, desde_el_final: bool = False) -> None:
        self.c = corrida
        self.leidas: dict[int, int] = {}
        if desde_el_final:
            for fr in self.c.fragmentos():
                self.leidas[fr.numero] = fr.n

    def nuevos(self, nombres) -> leer.Lote:
        lotes = []
        for fr in self.c.fragmentos():
            ya = self.leidas.get(fr.numero, 0)
            try:
                fr.releer()
                if fr.n > ya:
                    lotes.append(self.c.lote(nombres, [fr],
                                             {fr.numero: slice(ya, fr.n)}))
            except (ValueError, OSError):
                # .parcial a medio escribir: sin filas nuevas de este fragmento
                continue
            if fr.n > ya:
                self.leidas[fr.numero] = fr.n
        # sin fragmentos todavia (la captura arranca con la sesion) o sin filas
        # nuevas: None, se espera a la vuelta siguiente
        return leer.Lote.juntar(lotes) if lotes else None


# --- servidor -------------------------------------------------------------------------


class Cliente:
    def __init__(self, url: str, clave_env: str, mapa: list[tuple[str, str]],
                 tope: float = 30.0, clave_archivo: str | None = None) -> None:
        self.url = url.rstrip("/")
        self.clave_env = clave_env
        self.mapa = mapa
        self.tope = tope
        # la clave del .env del engine (como vivo_carga.leer_clave); nunca se
        # escribe ni se imprime
        self._clave = None
        if clave_archivo:
            from vivo_carga import leer_clave

            self._clave = leer_clave(pathlib.Path(clave_archivo))

    def _pedido(self, metodo: str, ruta: str, cuerpo: dict | None = None) -> dict:
        datos_ = None if cuerpo is None else json.dumps(cuerpo).encode()
        req = urllib.request.Request(self.url + ruta, data=datos_, method=metodo)
        req.add_header("Content-Type", "application/json")
        clave = self._clave or os.environ.get(self.clave_env)
        if clave:
            req.add_header("Authorization", f"Bearer {clave}")
        try:
            with urllib.request.urlopen(req, timeout=self.tope) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            detalle = e.read().decode(errors="replace")[:300]
            raise RuntimeError(f"{metodo} {ruta}: HTTP {e.code} {detalle}") from None

    def estado(self) -> dict:
        return self._pedido("GET", "/vivo/estado")

    def mandar(self, o: Orden) -> dict:
        cuerpo = dict(o.cuerpo)
        if o.tipo == "ranura":
            cuerpo["archivo"] = self.al_servidor(cuerpo["archivo"])
        return self._pedido("POST", o.ruta, cuerpo)

    def al_servidor(self, ruta: str) -> str:
        for host, cont in self.mapa:
            if str(ruta).startswith(host):
                return cont + str(ruta)[len(host):]
        return str(ruta)

    def al_host(self, ruta: str) -> str:
        for host, cont in self.mapa:
            if str(ruta).startswith(cont):
                return host + str(ruta)[len(cont):]
        return str(ruta)


# --- capas estables -------------------------------------------------------------------


def vigente(base: pathlib.Path, t: int) -> dict | None:
    f = base / TRAMOS[t] / "vigente.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text())
    return d if pathlib.Path(d.get("archivo", "")).is_file() else None


def promover(base: pathlib.Path, t: int, archivo: str, version: int, corrida: str,
             aceptacion) -> pathlib.Path:
    dest = base / TRAMOS[t]
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / pathlib.Path(archivo).name
    if pathlib.Path(archivo).resolve() != final.resolve():
        tmp = dest / f".{final.name}.tmp"
        shutil.copyfile(archivo, tmp)
        tmp.replace(final)
    escribir_json(dest / "vigente.json", {
        "archivo": str(final), "version": int(version), "corrida": corrida,
        "aceptacion": aceptacion, "t": time.time()})
    return final


# --- comun a vivo y simulado ----------------------------------------------------------


class Nucleo:
    def __init__(self, nombres_alg, cfg, entorno: Entorno, estables: pathlib.Path,
                 origen_corrida: str) -> None:
        self.algs = [crear(n, cfg, entorno) for n in nombres_alg]
        self.entorno = entorno
        self.estables = estables
        self.corrida = origen_corrida
        self.necesita_h5 = any(a.necesita_h5 for a in self.algs)

    def nombres(self):
        return leer.PASOS if self.necesita_h5 else Rp.SIN_H5

    def correr(self, ventana: Ventana, estado: Estado) -> list[tuple[str, Orden]]:
        out = []
        for a in self.algs:
            for o in a.paso(ventana, estado):
                out.append((a.nombre, o))
        return out

    def despues(self, o: Orden, estado: Estado) -> None:
        """Lo que el controlador hace con una orden ya aplicada."""
        if o.tipo == "alfa" and float(o.cuerpo.get("alfa", 0)) > 0:
            # la capa que queda corriendo en el tramo: contra ella se mide la
            # distancia de la version siguiente
            t = TRAMOS.index(o.cuerpo["tramo"]) if isinstance(
                o.cuerpo["tramo"], str) else int(o.cuerpo["tramo"])
            s = int(o.cuerpo.get("ranura") or estado.ranura_tramo[t])
            pesos = estado.pesos.get(s)
            if pesos is None and estado.archivo_ranura[s]:
                pesos = leer_capa(estado.archivo_ranura[s])
            for a in self.algs:
                if a.nombre == "adaptador_rapido" and pesos is not None:
                    a.vigente(t, *pesos)
        if o.tipo == "externo" and o.cuerpo.get("origen") == "vigia":
            ev = o.cuerpo.get("evento") or {}
            nums = ev.get("numeros") or {}
            if ev.get("decision") == "promover" and nums.get("archivo"):
                promover(self.estables, int(o.cuerpo["tramo"]), nums["archivo"],
                         int(ev.get("version") or 0), self.corrida,
                         {"sombra": nums.get("sombra"),
                          "ganancia_mediana": nums.get("ganancia_mediana")})

    def recargar(self, estado: Estado) -> list[Orden]:
        """Las ordenes para volver a cargar la vigente de cada tramo (alfa 0)."""
        out = []
        for t in range(NT):
            v = vigente(self.estables, t)
            if v is None:
                continue
            out.append(Orden("/vivo/ranura", {
                "ranura": 1 + t, "archivo": v["archivo"], "version": int(v["version"]),
                "motivo": f"vigente de {TRAMOS[t]} al arrancar (corrida "
                          f"{v.get('corrida')})"}))
            sm = (v.get("aceptacion") or {}).get("sombra")
            estado.externo[f"entrenador/{t}"] = {"version": int(v["version"]),
                                                 "archivo": v["archivo"], "sombra": sm}
            for a in self.algs:
                if a.nombre == "adaptador_rapido":
                    a.cargar_vigente(t, v["archivo"])
                    a._tramo(t).version = int(v["version"])
        return out


def _imprimir(texto: str) -> None:
    print(f"fila controlador {texto}", flush=True)


# --- en vivo --------------------------------------------------------------------------


def en_vivo(a) -> None:
    mapa = [tuple(x.split("=", 1)) for x in (a.ruta_servidor or [])]
    cli = Cliente(a.servidor, a.clave_env, mapa, clave_archivo=a.clave_archivo)
    est_srv = cli.estado()
    carpeta = a.corrida or cli.al_host(est_srv.get("carpeta", ""))
    if not carpeta:
        raise SystemExit("no se sabe la carpeta de la corrida (--corrida)")
    c = leer.Corrida(carpeta)
    cfg = leer_config(a.config)
    cada = float(a.cada or cfg.get("controlador", {}).get("cada_s", 30))
    salida = c.ruta / "controlador" / time.strftime("%Y%m%d-%H%M%S")
    reg = Registro(salida)
    entorno = Entorno(c.ruta, lambda: Rp.cabeza_de(c, a), a.semilla, a.tau_orden,
                      a.vocab, a.cota)
    nucleo = Nucleo(a.algoritmos.split(","), cfg, entorno,
                    pathlib.Path(a.capas_estables or capas_estables()), str(c.ruta))
    P = c.posiciones
    estado = Estado.de_json(est_srv, P)
    _imprimir(f"corrida {c.ruta}; servidor {a.servidor} commit "
              f"{est_srv.get('commit')} rama {est_srv.get('rama')}; algoritmos "
              f"{a.algoritmos}; {'solo mirar' if a.solo_mirar else 'manda ordenes'}")

    algs = {x.nombre: x for x in nucleo.algs}
    fr = algs.get("freno")

    def mandar(origen: str, o: Orden, t: float) -> dict:
        if a.solo_mirar:
            res = {"no_enviada": "solo mirar"}
        else:
            try:
                res = cli.mandar(o)
            except Exception as e:  # noqa: BLE001 - se anota y se sigue
                res = {"error": f"{type(e).__name__}: {e}"}
        if "error" not in res:
            antes, despues = estado.aplicar(o, cargar_pesos=o.tipo == "ranura")
            nucleo.despues(o, estado)
        else:
            antes = despues = None
        reg._agregar("controlador.jsonl", {**fila_evento(t, origen, o, antes, despues,
                                                          res), "cuerpo": o.cuerpo})
        _imprimir(f"{origen} {o.ruta} {o.cuerpo.get('motivo', '')} -> "
                  + (f"ERROR {res['error']}" if "error" in res else "ok"))
        if origen == "adaptador_rapido" and o.tipo == "externo":
            _version(o, t)
        return res

    def _version(o: Orden, t: float) -> None:
        """Una fila y una linea de versiones.jsonl por version publicada."""
        ev = o.cuerpo.get("evento") or {}
        if not ev.get("publicada"):
            return
        tr = int(o.cuerpo["tramo"])
        j = (ev.get("validacion") or {}).get("juez") or {}
        u = fr.t[tr].ultima if fr is not None else None
        n = ev.get("norma") or {}
        fila = {"t": t, "tramo": TRAMOS[tr], "version": ev.get("version"),
                "archivo": ev.get("archivo"), "norma": n,
                "distancia_anterior": ev.get("distancia"),
                "distancia_identidad": ev.get("distancia_identidad"),
                "acercada": ev.get("acercada"), "juez": j, "ultima_ventana": u,
                "entra_sale": ev.get("entra_sale")}
        es = ev.get("entra_sale") or {}
        reg._agregar("versiones.jsonl", fila)
        _imprimir(
            f"version {TRAMOS[tr]} v{ev.get('version')}: norma "
            f"{n.get('entrenada', float('nan')):.4f} -> "
            f"{n.get('publicada', float('nan')):.4f}; distancia a la anterior "
            f"{ev.get('distancia', float('nan')):.4f}, a la identidad "
            f"{ev.get('distancia_identidad', float('nan')):.4f}; juez "
            + (f"{j['dif']:+.4f} [{j['ic95'][0]:+.4f}, {j['ic95'][1]:+.4f}]"
               if j.get("n") else "sin filas")
            + f" ({j.get('vocab')})"
            + ("; x* en los 16: entra {:.4f}, sale {:.4f} ({} posiciones)".format(
                es["entra"], es["sale"], es["posiciones"]) if es else "")
            + "; ultima ventana " + (
                f"vivo {u['vivo']:.3f} control {u['control']:.3f} "
                f"({u['dif']:+.3f})" if u else "sin cerrar"))

    def a_cero(motivo: str) -> None:
        """Alfa 0 en los tres tramos (al salir o ante un error del servidor)."""
        if a.solo_mirar:
            return
        for t in range(NT):
            try:
                cli.mandar(Orden("/vivo/alfa", {"tramo": t, "alfa": 0.0,
                                                "ranura": 0, "motivo": motivo}))
                r = "ok"
            except Exception as e:  # noqa: BLE001
                r = f"ERROR {type(e).__name__}: {e}"
            _imprimir(f"salida {TRAMOS[t]} alfa 0 ({motivo}) -> {r}")

    def _sigterm(*_):
        raise SystemExit("SIGTERM")

    def falla(res: dict) -> bool:
        return "error" in res

    signal.signal(signal.SIGTERM, _sigterm)
    motivo_fin = "fin del tiempo (--horas)"
    try:
        for o in nucleo.recargar(estado):
            mandar("controlador", o, time.time())
        if fr is not None:
            ad = algs.get("adaptador_rapido")
            if ad is None:
                raise SystemExit("freno pide adaptador_rapido")
            archivos = {}
            for t, tn in enumerate(TRAMOS):
                tr = ad._tramo(t)
                A = tr.A.detach().numpy()
                ruta = c.ruta / "capas" / tn / "v000001.safetensors"
                guardar_capa(ruta, A, np.zeros((A.shape[1], A.shape[0]), np.float32))
                tr.version = 1
                archivos[t] = str(ruta)
            for o in fr.arranque(archivos):
                if falla(mandar("freno", o, time.time())):
                    motivo_fin = f"el servidor rechazo el arranque ({o.ruta})"
                    return
        seg = Seguidor(c, desde_el_final=not a.desde_el_principio)
        anc = Anclas()
        fin = time.time() + a.horas * 3600
        t_ant = None
        n_dec = 0
        while time.time() < fin:
            lote = seg.nuevos(nucleo.nombres())
            if lote is not None and len(lote):
                m = lote.meta
                t1 = float(m["t_ns"].max()) / 1e9
                t0 = t_ant if t_ant is not None else float(m["t_ns"].min()) / 1e9
                t_ant = t1
                v = Ventana(t0, t1, lote, m["n_acept"].astype(np.float64),
                            m["alfa"].astype(np.float64), anc.de(m, lote["emit"]))
                try:
                    est_srv = cli.estado()
                    externo = estado.externo
                    pesos = estado.pesos
                    estado = Estado.de_json(est_srv, P)
                    estado.externo, estado.pesos = externo, pesos
                except Exception as e:  # noqa: BLE001
                    _imprimir(f"GET /vivo/estado fallo: {type(e).__name__}: {e}")
                _imprimir(_fila_ventana(lote, estado))
                for origen, o in nucleo.correr(v, estado):
                    res = mandar(origen, o, t1)
                    if falla(res) and o.tipo in ("ranura", "alfa", "temperatura",
                                                 "minp"):
                        motivo_fin = (f"el servidor rechazo {o.ruta} de {origen}: "
                                      f"{res['error']}")
                        return
                if fr is not None:
                    for d in fr.decisiones[n_dec:]:
                        _imprimir(f"freno {d['tramo']} {d['decision']}: {d['motivo']}")
                    n_dec = len(fr.decisiones)
            time.sleep(cada)
    except BaseException as e:
        motivo_fin = f"el controlador termina: {type(e).__name__}: {e}"
        raise
    finally:
        a_cero(motivo_fin)


def _fila_ventana(lote, estado: Estado) -> str:
    """Filas nuevas y, por tramo, alfa y ranura vigentes (con su version) y
    aceptados por paso del grupo vivo y del de control en la ventana."""
    m = lote.meta
    partes = []
    for t, tn in enumerate(TRAMOS):
        sel = (m["tramo"] == t) & (m["n_prop"] > 0)
        g = [m["n_acept"][sel & (m["grupo"] == k)] for k in (0, 1)]
        s = int(estado.ranura_tramo[t])
        partes.append(
            f"{tn} alfa {float(estado.alfa_tramo[t]):g} ranura {s} "
            f"v{int(estado.version_ranura[s])} vivo "
            + (f"{g[0].mean():.3f} ({len(g[0])})" if len(g[0]) else "-")
            + " control " + (f"{g[1].mean():.3f} ({len(g[1])})" if len(g[1]) else "-"))
    return f"ventana {len(lote)} filas; " + "; ".join(partes)


# --- simulado -------------------------------------------------------------------------


def simular(a) -> dict:
    c = leer.Corrida(a.simular)
    cfg = leer_config(a.config)
    cada = float(a.cada or cfg.get("controlador", {}).get("cada_s", 30))
    mc = int(a.mc if a.mc is not None else cfg.get("controlador", {}).get("mc", 4))
    nombre = a.nombre or "simular-" + time.strftime("%Y%m%d-%H%M%S")
    salida = c.ruta / "reproducciones" / nombre
    reg = Registro(salida)
    cab = {}

    def cabeza():
        if "c" not in cab:
            cab["c"] = Rp.cabeza_de(c, a)
        return cab["c"]

    entorno = Entorno(salida, cabeza, a.semilla, a.tau_orden, a.vocab, a.cota)
    nucleo = Nucleo(a.algoritmos.split(","), cfg, entorno,
                    salida / "capas_estables", str(c.ruta))
    P = c.posiciones
    estado = Estado(P)
    for o in nucleo.recargar(estado):
        estado.aplicar(o)
    toda = c.meta()
    if not len(toda):
        raise SystemExit(f"{c.ruta}: sin pasos")
    meta_all = toda.meta
    emit_all = c.completar(toda, ("meta", "emit"))["emit"]
    from vivo.cabeza import anclas

    anc_all = anclas(meta_all, emit_all)
    _imprimir(f"simular {c.ruta.name}: {len(meta_all)} filas, ventanas de {cada:.0f} "
              f"s, algoritmos {a.algoritmos}, {mc} muestras")
    # lo observado por fila (vigia, serie) no puede esperar el texto que sigue: el
    # juez del texto decide la politica, la serie usa truncar
    serie = "truncar" if a.cota == "texto" else a.cota
    acum: dict = {}
    pol, base, real, metas = [], [], [], []
    n_ord = 0
    for t0, t1, idx in leer.ventanas(meta_all, cada):
        idx = np.sort(idx)
        lote = c.completar(toda.tomar(idx), nucleo.nombres()
                           if not _hay_capa(estado) else leer.PASOS)
        ctx = Rp.Contexto(lote, a.tau_orden, cabeza() if _hay_capa(estado) else None,
                          a.vocab, anclas_=anc_all[idx])
        r_real = Rp.evaluar_real(ctx)
        r_pol, info = Rp.evaluar(ctx, estado, mc, a.semilla, base=r_real)
        r_base, _ = Rp.evaluar(ctx, Estado(P), mc, a.semilla, base=r_real)
        m = lote.meta
        tr = m["tramo"].astype(np.int64)
        alfa = np.where((m["grupo"] == 0) & (r_pol.metodo == 2),
                        estado.alfa_tramo[tr], 0.0)
        v = Ventana(t0, t1, lote, r_pol.cota(serie), alfa, anc_all[idx])
        val = np.arange(len(m))[m["n_prop"] > 0]
        fila = Rp.valores_serie(m, r_pol.cota(serie), r_pol.pmayor, val, acum,
                                estado)
        for k, x in estado.externo.items():
            o_, t_ = k.split("/")
            if not isinstance(x, dict) or not t_.isdigit():
                continue
            tn = TRAMOS[int(t_)]
            if o_ == "entrenador":
                fila[f"entrenador_perdida{{tramo={tn}}}"] = x.get("perdida")
                fila[f"entrenador_pasos{{tramo={tn}}}"] = x.get("pasos")
            if o_ == "vigia":
                fila[f"vigia_estado{{tramo={tn}}}"] = x.get("estado")
                fila[f"vigia_vueltas_atras{{tramo={tn}}}"] = x.get("vueltas_atras")
        reg.serie(t1, fila)
        pol.append(r_pol.cota(a.cota))
        base.append(r_base.cota(a.cota))
        real.append(m["n_acept"].astype(np.float64))
        metas.append(m)
        for origen, o in nucleo.correr(v, estado):
            antes, despues = estado.aplicar(o)
            nucleo.despues(o, estado)
            reg.evento(fila_evento(t1, origen, o, antes, despues, {"simulado": True}))
            n_ord += 1
            if o.tipo != "externo":
                _imprimir(f"{origen} {o.ruta} {o.cuerpo.get('motivo', '')}")
    meta = np.concatenate(metas)
    el_p, el_b, rl = map(np.concatenate, (pol, base, real))
    val = (meta["n_prop"] > 0) & (meta["grupo"] == 0)
    ped = meta["pedido"].astype(np.int64)
    res = {"corrida": str(c.ruta), "nombre": nombre, "cada_s": cada, "mc": mc,
           "algoritmos": a.algoritmos.split(","), "ordenes": n_ord, "cota": a.cota,
           "estado_final": estado.a_json(),
           "politica_vs_sin_cambios": Rp.dif_pareada(el_p[val], el_b[val], ped[val]),
           "sin_cambios_vs_real": Rp.dif_pareada(el_b[val], rl[val], ped[val]),
           "por_tramo": {}, "aproximaciones": Rp.APROX + Rp.APROX_CAPA}
    for t, tn in enumerate(TRAMOS):
        s = val & (meta["tramo"] == t)
        if s.any():
            res["por_tramo"][tn] = Rp.dif_pareada(el_p[s], el_b[s], ped[s])
    for alg in nucleo.algs:
        if hasattr(alg, "decisiones"):
            res.setdefault("decisiones", {})[alg.nombre] = alg.decisiones[-50:]
        if hasattr(alg, "publicadas"):
            res.setdefault("publicadas", alg.publicadas[-50:])
    escribir_json(salida / "resumen.json", res)
    d = res["politica_vs_sin_cambios"]
    _imprimir(f"simular politica contra sin cambios (vivo, apareado) {Rp._fmt(d)}")
    for tn, dt in res["por_tramo"].items():
        _imprimir(f"simular {tn}: {Rp._fmt(dt)}")
    _imprimir(f"simular {n_ord} ordenes; estado final {estado.a_json()}; salida "
              f"{salida}")
    return res


def _hay_capa(estado: Estado) -> bool:
    return any(estado.capa_de_tramo(t) is not None for t in range(NT))


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corrida", default=None)
    ap.add_argument("--servidor", default=os.environ.get("VLLM_Q4_VIVO_URL",
                                                         "http://127.0.0.1:8360"))
    ap.add_argument("--clave-env", default="VLLM_API_KEY",
                    help="variable de entorno con la clave (no se escribe)")
    ap.add_argument("--clave-archivo", default=None,
                    help=".env del engine con VLLM_API_KEY=... (se lee como "
                    "vivo_carga.leer_clave; no se escribe ni se imprime; pisa "
                    "--clave-env)")
    ap.add_argument("--ruta-servidor", action="append",
                    help="HOST=CONTENEDOR: prefijo de rutas del host y del servidor")
    ap.add_argument("--algoritmos", default=",".join(NOMBRES))
    ap.add_argument("--config", default=None)
    ap.add_argument("--cada", type=float, default=None)
    ap.add_argument("--mc", type=int, default=None)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--solo-mirar", action="store_true")
    ap.add_argument("--horas", type=float, default=12.0)
    ap.add_argument("--desde-el-principio", action="store_true",
                    help="en vivo, leer tambien lo ya escrito al arrancar")
    ap.add_argument("--capas-estables", default=None)
    ap.add_argument("--simular", default=None, metavar="CORRIDA")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--tau-orden", choices=("despues", "antes"), default="despues")
    ap.add_argument("--cota", choices=Rp.COTAS, default="texto",
                    help="aceptados de una variante que se aparta de lo realizado")
    ap.add_argument("--vocab", choices=("reducido", "completo"), default="reducido")
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--borrador", default=None)
    ap.add_argument("--lm-head", default=None)
    ap.add_argument("--selector", default=None)
    ap.add_argument("--hilos", type=int, default=None,
                    help="torch.set_num_threads (sin esto: los de la biblioteca)")
    a = ap.parse_args(argv)
    for n in a.algoritmos.split(","):
        if n not in TODOS:
            ap.error(f"algoritmo {n}: hay {', '.join(TODOS)}")
    return a


def main(argv=None) -> None:
    a = argumentos(argv)
    if a.hilos:
        import torch

        torch.set_num_threads(a.hilos)
        _imprimir(f"hilos: torch {torch.get_num_threads()}")
    if a.simular:
        simular(a)
    else:
        en_vivo(a)


if __name__ == "__main__":
    main()
