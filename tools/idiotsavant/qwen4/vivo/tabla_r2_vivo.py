"""Entrenador en vivo de la tabla R2 del borrador (CPU; carga por HTTP).

Con el engine de prueba arriba con ``VLLM_Q4_VIVO_TABLA=1`` (``vivo_engine subir
--tabla``, sola o con ``--cabeza``): lee los fragmentos que cierra la captura
liviana del arranque en curso (al iniciar, todo de cero), entrena R2 por vueltas
cortas y la pone en servicio por ``POST /vivo/tabla`` cuando mejora; el cambio es
una orden entre pasos (ranura libre y un entero en la placa), sin cortar la
generacion.

R2 y su entrenamiento son los de ``corrector_ablacion`` (``--estudio tokens``,
variante R2): g = C[h(t_k)] + sum_m prim_m A[h(t_m, t_k)] + B[h(x, t_k)], recortada a
+-G; por defecto C, A y B son UNA tabla compartida de 2^10 casillas (``--bits``,
``--separadas`` para las tres del estudio; la del engine tiene que ser la misma);
perdida -log q'(y) (``perdida_token``); Adam lr 0,05 sobre la tabla; las
posiciones y el token anterior x de ``fragmento_estudio`` y ``enlazar``. Una vuelta:

1. ``volcar`` sin esperar y los fragmentos nuevos (ventana de las ``--ventana``
   posiciones mas recientes).
2. Particion por tiempo: los pedidos mas recientes (``--apartar``) quedan
   apartados, salvo los que alguna vuelta ya uso para entrenar.
3. ``--pasos`` pasos o ``--segundos`` (lo que llegue antes; las tablas y Adam
   siguen de una vuelta a la otra), exportacion al vector del engine
   (``tabla_r2_formato``) y la comprobacion de que su g (la cuenta del engine en
   numpy) es la del entrenamiento en las posiciones medidas.
4. En las ultimas ``--medir`` posiciones apartadas: aceptacion esperada
   sum_k min(p, q') de la tabla en servicio y de la candidata (R2 no cambia los 16:
   acá vale), diferencia pareada con IC95 agrupado por pedido; se carga si el
   extremo inferior es > 0; si no, ``descartado``.

Si el engine vuelve a la ranura 0 con una version nuestra en servicio, la
candidata se reinicia; otra carpeta de captura (otro arranque), todo de cero. El
avance va a ``POST /vivo/corrector {"entrenador": ...}``. SIGTERM o SIGINT: un
ultimo ``volcar`` con espera («ultimo volcado ok»). ``--minutos 0``: sin limite.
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vivo import corrector_ablacion as CA  # noqa: E402
from vivo.reproducir import dif_pareada  # noqa: E402

CV = CA.CV
RAIZ_REPO = pathlib.Path(__file__).resolve().parents[4]


def _cargar_modulo(nombre: str):
    """Un modulo de ``vllm/idiotsavant/vivo`` de ESTE arbol, por ruta (con fallback
    a ``site-packages`` cuando corre dentro de la imagen Docker instalada)."""
    import importlib.util

    ruta = RAIZ_REPO / "vllm" / "idiotsavant" / "vivo" / f"{nombre}.py"
    if not ruta.is_file():
        vspec = importlib.util.find_spec("vllm")
        if vspec and vspec.submodule_search_locations:
            ruta = pathlib.Path(vspec.submodule_search_locations[0]) / "idiotsavant" / "vivo" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TF = _cargar_modulo("tabla_r2_formato")
ERRORES = (RuntimeError, OSError, ValueError)
CAIDO_MIN = 10.0
VOLCAR_TOPE_S = 10
VOLCAR_FINAL_S = 5


def _fila(texto: str) -> None:
    print(f"fila tabla_r2_vivo {texto}", flush=True)


class Salida(BaseException):
    """SIGTERM o SIGINT (despues del ultimo ``volcar``)."""


class Distinta(Exception):
    """El engine va con otra disposicion de la tabla."""


def comprobar_formato(d) -> str:
    """El hash y el id reservado del engine son los del estudio (con los bits de
    la disposicion ``d``)."""
    if TF.NO_HAY != CA.NO_HAY:
        raise SystemExit("tabla_r2_formato no coincide con corrector_ablacion "
                         "(NO_HAY)")
    rng = np.random.default_rng(0)
    a = rng.integers(0, CA.VOCAB + 1, 4096)
    b = rng.integers(0, CA.VOCAB + 1, 4096)
    for bits in sorted(set(d.bits.values())):
        if not (np.array_equal(TF.hash_r2(a, bits), CA._hash(a, bits))
                and np.array_equal(TF.hash_r2(a, bits, b), CA._hash(a, bits, b))):
            raise SystemExit(f"el hash del engine no es el del estudio ({bits} bits)")
    return (f"tabla {d.texto()} ({d.ntot} casillas); hash e id reservado iguales "
            f"al estudio")


# --- servidor -------------------------------------------------------------------------


class Servidor(CV.Servidor):
    """El de la correctora (``volcar``, ``informar``, ``servicio`` con la carpeta y
    el tope G) mas ``/vivo/tabla``."""

    def tabla(self) -> dict:
        est = self.cli.estado()
        t = est.get("tabla")
        if not isinstance(t, dict) or "usar" not in t:
            raise RuntimeError("/vivo/estado sin el bloque tabla (el engine no tiene "
                               "VLLM_Q4_VIVO_TABLA=1)")
        arch = t.get("archivo")
        v_cab = int((est.get("cabeza") or {}).get("version") or 0)
        return {"usar": int(t["usar"]), "version": int(t.get("version") or 0),
                "archivo": self.cli.al_host(arch) if arch else None,
                "disposicion": t.get("disposicion"), "version_otra": v_cab}

    def cargar_tabla(self, version: int, archivo: pathlib.Path, sha: str,
                     prueba: dict) -> dict:
        return self.cli._pedido("POST", "/vivo/tabla", {
            "accion": "cargar", "archivo": self.cli.al_servidor(str(archivo)),
            "version": version, "sha256": sha, "usar": True, "prueba": prueba,
            "motivo": "tabla_r2_vivo"})

    def descartar_tabla(self, version: int, prueba: dict) -> None:
        self.cli._pedido("POST", "/vivo/tabla", {
            "accion": "descartado", "version": version, "prueba": prueba})

    def informar(self, nuevas: int, cada: int) -> None:
        try:
            self.cli._pedido("POST", "/vivo/corrector",
                             {"entrenador": {"nuevas": int(nuevas), "cada": int(cada),
                                             "origen": "tabla"}})
        except ERRORES as e:
            if not getattr(self, "_aviso_avance", False):
                self._aviso_avance = True
                _fila(f"avance: informe al engine fallido ({codigo_de(e)}); sigue")


def codigo_de(e: Exception) -> str:
    return CV.codigo_de(e)


# --- datos ----------------------------------------------------------------------------


class Datos:
    """Por fragmento: las posiciones (tau 1) y las filas para ``enlazar``; ventana
    de las ``ventana`` posiciones mas recientes (las dos cosas juntas)."""

    def __init__(self, raiz: pathlib.Path, ventana: int, G: float) -> None:
        import collections

        self.raiz, self.ventana, self.G = raiz, ventana, G
        self.vistos: set[str] = set()
        self.partes: list[tuple[dict | None, dict]] = []
        self.c = collections.Counter()
        self.vers_s = collections.Counter()
        self.versiones = collections.Counter()
        self.entrenados: set[int] = set()

    def _n(self, b) -> int:
        return 0 if b is None else len(b["p"])

    def nuevos(self) -> int:
        n = 0
        for d in CA.FMT.fragmentos(self.raiz):
            if d.name in self.vistos:
                continue
            self.vistos.add(d.name)
            b, t = CA.fragmento_estudio(d, 0, self.G, self.c, self.vers_s,
                                        self.versiones)
            if t is None:
                continue
            self.partes.append((b, t))
            n += self._n(b)
        tot = sum(self._n(b) for b, _ in self.partes)
        while len(self.partes) > 1 and tot - self._n(self.partes[0][0]) >= self.ventana:
            tot -= self._n(self.partes.pop(0)[0])
        return n

    def posiciones(self) -> dict:
        bs = [b for b, _ in self.partes if b is not None]
        if not bs:
            return {}
        pos = CV.concatenar(bs)
        ts = [t for _, t in self.partes]
        T = {k: np.concatenate([t[k] for t in ts]) for k in ts[0]}
        e = CA.enlazar(pos, T)
        pos["xprev"], pos["y"] = e["x"], e["emit"]
        # xprev2 (token en j - 2) para el trigrama (xprev2, xprev, cand)
        o = np.argsort(T["orden"], kind="stable")
        so = T["orden"][o]
        g = o[np.searchsorted(so, pos["orden"])]
        lex = np.lexsort((T["paso"], T["pedido"]))
        a_, b_ = lex[:-1], lex[1:]
        seguido = ((T["pedido"][a_] == T["pedido"][b_])
                   & (T["paso"][b_] == T["paso"][a_] + 1))
        prev = np.full(len(T["orden"]), -1, np.int64)
        prev[b_[seguido]] = a_[seguido]
        src = prev[g]
        s0 = np.maximum(src, 0)
        ns_p = T["ns"][s0]
        j = pos["j"].astype(np.int64)
        anc1 = np.where((src >= 0) & (ns_p >= 1),
                        T["emit"][s0, np.maximum(ns_p - 1, 0)].astype(np.int64),
                        TF.NO_HAY)
        anc2 = np.where((src >= 0) & (ns_p >= 2),
                        T["emit"][s0, np.maximum(ns_p - 2, 0)].astype(np.int64),
                        TF.NO_HAY)
        x2 = np.where(j >= 2, T["emit"][g, np.maximum(j - 2, 0)].astype(np.int64),
                      np.where(j == 1, anc1, anc2))
        pos["xprev2"] = np.where(x2 >= 0, x2, TF.NO_HAY)
        return pos


# --- la tabla ---------------------------------------------------------------------------


def _g(W, b: dict, d):
    """g [M, 16] sin recorte (torch) con el vector entero ``W`` [ntot]: la cuenta
    del engine (``TF.lugares``; A normalizada por sqrt(N_prim) + trigrama T)."""
    import torch

    lu = TF.lugares(b["cand"], b["xprev"], d, b.get("xprev2"))
    pr = torch.from_numpy(lu["prim"].astype(np.float32))
    denom = pr.sum(1, keepdim=True).clamp(min=1.0).sqrt()
    ga = (W[torch.from_numpy(lu["A"])] * pr[:, :, None]).sum(1) / denom
    return (W[torch.from_numpy(lu["C"])] + ga + W[torch.from_numpy(lu["B"])]
            + W[torch.from_numpy(lu["T"])])


def _g_rec(W, d):
    """``g_de(b)`` de ``CA.medir``: g recortada a +-G (numpy)."""
    import torch

    def g_de(b):
        with torch.no_grad():
            return CA._recortar(_g(W, b, d), b).numpy().astype(np.float32)
    return g_de


class Vivo:
    def __init__(self, a, salida: pathlib.Path, srv: Servidor) -> None:
        self.a, self.salida, self.srv = a, salida, srv
        self.datos: Datos | None = None
        self.W = None
        self.opt = None
        self.servida: np.ndarray | None = None
        self.version_serv = 0
        self.ultima = 0
        self.vueltas: list[dict] = []
        self.cargadas = self.descartadas = 0
        self._warm_intentado = False

    def _ruta_ultimo(self) -> pathlib.Path:
        return self.salida.parent / "ultimo_tabla.safetensors"

    def _intentar_warm_start(self) -> None:
        import torch

        if self._warm_intentado or getattr(self.a, "de_cero", False):
            return
        self._warm_intentado = True
        if self.version_serv != 0:
            return
        ult = self._ruta_ultimo()
        if not ult.is_file():
            return
        try:
            leido = TF.leer(ult.read_bytes())
            if leido["disposicion"] != self.a.disp:
                return
            w = leido["w"]
            version = max(self.ultima + 1, 1)
            ruta = self.salida / f"tabla_v{version}.safetensors"
            sha = TF.escribir(ruta, w, version, self.a.disp, {
                "warm_start": str(ult), "desde_version": leido["version"]})
            self.srv.cargar_tabla(version, ruta, sha, None)
            self.servida, self.version_serv = w, version
            self.W = torch.from_numpy(w.copy()).to(torch.float32).requires_grad_()
            self.opt = None
            self.ultima = version
            self.cargadas += 1
            _fila(f"warm-start: cargada version {version} desde {ult.name} "
                  f"(era v{leido['version']})")
        except Exception as e:  # noqa: BLE001
            _fila(f"warm-start omitido ({type(e).__name__}: {str(e)[:160]})")

    def reiniciar(self, motivo: str) -> None:
        self.W = self.opt = None
        _fila(f"candidata de cero: {motivo}")

    def sincronizar(self) -> None:
        s = self.srv.servicio()
        t = self.srv.tabla()
        carpeta = pathlib.Path(s["carpeta"]) if s["carpeta"] else None
        G = float(s["tope"]) if s["tope"] is not None else self.a.G
        if carpeta is not None and (self.datos is None or self.datos.raiz != carpeta):
            if self.datos is not None:
                _fila(f"otra captura ({carpeta}): otro arranque, todo de cero")
            self.datos = Datos(carpeta, self.a.ventana, G)
            self.W = self.opt = None
            self.servida, self.version_serv = None, 0
        if t["disposicion"] not in (None, self.a.disp.texto()):
            raise Distinta(f"el engine va con la tabla {t['disposicion']}; este "
                           f"entrenador con {self.a.disp.texto()}")
        for vv in (t["version"], t.get("version_otra") or 0):
            if 0 < vv < 1_000_000:
                self.ultima = max(self.ultima, vv)
        if t["version"] == self.version_serv:
            if self.version_serv == 0:
                self._intentar_warm_start()
            return
        if t["usar"] == 0:
            self.reiniciar(f"el engine volvio a la ranura 0 (estaba la version "
                           f"{self.version_serv})")
            self.servida, self.version_serv = None, 0
            return
        if not t["archivo"]:
            raise RuntimeError(f"version {t['version']} en servicio sin archivo")
        leido = TF.leer(pathlib.Path(t["archivo"]).read_bytes())
        if leido["disposicion"] != self.a.disp:
            raise Distinta(f"{t['archivo']}: tabla {leido['disposicion'].texto()}")
        if leido["version"] != t["version"]:
            raise RuntimeError(f"{t['archivo']}: version {leido['version']}, el "
                               f"engine dice {t['version']}")
        self.servida, self.version_serv = leido["w"], t["version"]
        if 0 < t["version"] < 1_000_000:
            self.ultima = max(self.ultima, t["version"])
        _fila(f"en servicio la version {t['version']} ({t['archivo']})")

    def _restaurar_servida(self) -> None:
        import torch

        if self.servida is None:
            self.W = None
        else:
            self.W = torch.from_numpy(self.servida.copy()).to(
                torch.float32).requires_grad_()
        self.opt = None

    def _entrenar(self, Pe: dict, semilla: int) -> tuple[int, list[float], float]:
        import torch

        a = self.a
        if self.W is None:
            self.W = torch.zeros(a.disp.ntot, dtype=torch.float32,
                                 requires_grad=True)
        if self.opt is None:
            self.opt = torch.optim.AdamW([self.W], lr=a.lr, weight_decay=0.15)
        for pg in self.opt.param_groups:
            pg["lr"] = a.lr
            pg["initial_lr"] = a.lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=max(1, a.pasos), eta_min=a.lr * 0.1)
        rng = np.random.default_rng(semilla)
        M = len(Pe["p"])
        hist, t0, hechos = [], time.time(), 0
        paso_ema = int(0.6 * a.pasos)
        W_ema = None
        for paso in range(a.pasos):
            if paso and time.time() - t0 >= a.segundos:
                break
            b = CV._tomar(Pe, rng.integers(0, M, min(a.lote, M)))
            g = CA._recortar(_g(self.W, b, a.disp), b)
            loss, _ = CA.perdida_token(g, b)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            sched.step()
            with torch.no_grad():
                self.W.clamp_(-TF.VALOR_MAX, TF.VALOR_MAX)
                if paso >= paso_ema:
                    if W_ema is None:
                        W_ema = self.W.detach().clone()
                    else:
                        W_ema.mul_(0.95).add_(self.W.detach(), alpha=0.05)
            hechos = paso + 1
            if paso % 25 == 0:
                hist.append(round(float(loss.detach()), 4))
        if W_ema is not None:
            with torch.no_grad():
                self.W.copy_(W_ema)
        return hechos, hist, time.time() - t0

    def vuelta(self, nuevas: int) -> dict:
        a, t0 = self.a, time.time()
        pos = self.datos.posiciones()
        if not pos:
            return {"vuelta": None, "motivo": "sin posiciones con tau 1"}
        ped = pos["pedido"]
        ent, ap = CV._apartar_pedidos(pos, a.apartar)
        ya = np.isin(ped, np.fromiter(self.datos.entrenados, np.int64,
                                      len(self.datos.entrenados)))
        ap &= ~ya
        ent &= ~ap
        idx_ap = np.nonzero(ap)[0]
        if len(idx_ap) > a.medir:
            u_ap = np.unique(ped[idx_ap])
            por_p = max(1, a.medir // len(u_ap))
            ia = np.sort(np.concatenate([idx_ap[ped[idx_ap] == p][-por_p:]
                                         for p in u_ap]))[-a.medir:]
        else:
            ia = idx_ap
        n_ap = len(np.unique(ped[ia]))
        grupos_val = ped[ia]
        min_pos = min(a.minimo, 1000) if self.version_serv == 0 else a.minimo
        # Arranque rapido en trabajos cortos: si hay < 4 pedidos apartados pero ya
        # tenemos suficientes posiciones, partir por tiempo y agrupar en bloques de ~200
        if (n_ap < max(a.pedidos_min, 4) or ent.sum() < min_pos) and len(ped) >= min_pos + 400:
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
        Pe, Pa = CV._tomar(pos, ent), CV._tomar(pos, ia)
        hechos, hist, seg = self._entrenar(Pe, a.semilla + len(self.vueltas))
        if np.array_equal(grupos_val, ped[ia]):
            self.datos.entrenados.update(int(x) for x in np.unique(ped[ent]))
        import torch

        disp = a.disp
        w = self.W.detach().numpy().astype(np.float32).copy()
        # exportado = entrenado: la g del engine (numpy, con el vector) contra la
        # del entrenamiento, sin recorte, en las posiciones medidas
        with torch.no_grad():
            g_t = _g(self.W, Pa, disp).numpy()
        g_e = TF.g_ref(w, Pa["cand"], Pa["xprev"], disp, Pa.get("xprev2"))
        dmax = float(np.abs(g_t - g_e).max()) if len(g_e) else 0.0
        exp_ok = dmax <= 1e-4
        t2 = time.time()
        if self.servida is None:
            acc_s, _ = CA.medir(Pa, CA._cero)
        else:
            acc_s, _ = CA.medir(Pa, _g_rec(torch.from_numpy(self.servida), disp))
        acc_c, _ = CA.medir(Pa, _g_rec(self.W, disp))
        seg_medir = time.time() - t2
        d = dif_pareada(acc_c, acc_s, grupos_val)
        mejora = d["n"] > 0 and d["ic95"] is not None and d["ic95"][0] > 0
        version = self.ultima + 1
        ic95 = d["ic95"] or (None, None)
        prueba = {"nueva": d["media_a"], "anterior": d["media_b"],
                  "margen": ic95[0], "superior": ic95[1],
                  "pedidos": int(n_ap), "posiciones": int(d["n"]),
                  "contra": int(self.version_serv)}
        r = {"vuelta": len(self.vueltas) + 1, "posiciones": int(len(ped)),
             "nuevas": int(nuevas), "entrenar": int(ent.sum()), "medidas": len(ia),
             "pedidos_apartados": int(n_ap), "pasos": hechos,
             "segundos_entrenar": round(seg, 1), "perdida": hist,
             "exportacion_dif_max": dmax, "celdas": int(np.count_nonzero(w)),
             "segundos_medir": round(seg_medir, 1), "servida": self.version_serv,
             "candidata": version, "aceptacion": d, "decision": None}
        if not exp_ok:
            self._restaurar_servida()
            r["decision"] = "exportacion MAL: no se carga"
        elif mejora:
            ruta = self.salida / f"tabla_v{version}.safetensors"
            sha = TF.escribir(ruta, w, version, disp,
                              {"captura": str(self.datos.raiz),
                               "vuelta": r["vuelta"], "contra": self.version_serv})
            try:
                self.srv.cargar_tabla(version, ruta, sha, prueba)
                t = self.srv.tabla()
                if t["version"] != version:
                    raise RuntimeError(f"el engine sirve la version {t['version']}")
                self.servida, self.version_serv = w, version
                self.ultima = version
                self.cargadas += 1
                try:
                    TF.escribir(self._ruta_ultimo(), w, version, disp, {
                        "captura": str(self.datos.raiz), "vuelta": r["vuelta"]})
                    viejos = sorted(self.salida.glob("tabla_v*.safetensors"),
                                    key=lambda f: f.stat().st_mtime)
                    for fv in viejos[:-2]:
                        fv.unlink(missing_ok=True)
                    tope_gb = float(os.environ.get("VLLM_Q4_VIVO_CORRECTOR_DISCO_GB", "0.5") or 0.5)
                    CA.FMT.rotar(self.datos.raiz.parent, tope_gb)
                except OSError:
                    pass
                r["decision"] = f"cargada version {version} ({ruta.name})"
            except ERRORES as e:
                self._restaurar_servida()
                r["decision"] = f"carga MAL ({codigo_de(e)}: {str(e)[:200]})"
        else:
            if d["n"] > 0 and d["dif"] < 0:
                self._restaurar_servida()
            self.ultima = version
            try:
                self.srv.descartar_tabla(version, prueba)
            except ERRORES as e:
                _fila(f"descartado: el engine no lo anoto ({codigo_de(e)})")
            self.descartadas += 1
            r["decision"] = "descartada: no mejora la aceptacion esperada"
        r["segundos"] = round(time.time() - t0, 1)
        self.vueltas.append(r)
        _fila(texto_vuelta(r))
        return r


def texto_vuelta(r: dict) -> str:
    d = r["aceptacion"]
    ic = ("sin posiciones" if not d["n"] else
          f"{d['media_a']:.4f} contra {d['media_b']:.4f}: {d['dif']:+.4f} "
          f"[{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] ({d.get('grupos')} pedidos)")
    return (f"vuelta {r['vuelta']}: posiciones {r['posiciones']} (nuevas "
            f"{r['nuevas']}), entrenar {r['entrenar']}, medidas {r['medidas']} de "
            f"{r['pedidos_apartados']} pedidos apartados; {r['pasos']} pasos en "
            f"{r['segundos_entrenar']:g} s, perdida {r['perdida']}; celdas distintas "
            f"de cero {r['celdas']}; exportacion "
            f"{'ok' if r['exportacion_dif_max'] <= 1e-4 else 'MAL'} (g del engine "
            f"contra la del entrenamiento: dif maxima {r['exportacion_dif_max']:.2e}); "
            f"aceptacion esperada candidata contra la version {r['servida']} "
            f"(IC95 por pedido): {ic}; {r['decision']}; {r['segundos']:g} s (medir "
            f"{r['segundos_medir']:g} s)")


# --- principal ------------------------------------------------------------------------


def al_salir(srv: Servidor):
    def manejar(signum, frame):
        try:
            srv.volcar(True, VOLCAR_FINAL_S)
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

    a.disp = TF.Disposicion(not a.separadas, a.bits)
    _fila("formato " + comprobar_formato(a.disp))
    salida = pathlib.Path(a.salida) if a.salida else (
        candado_gpu.datos() / "t" / "borrador_vivo" / "tabla_r2_vivo"
        / time.strftime("%Y%m%d-%H%M%S"))
    try:
        salida.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _fila(f"fin: no puedo escribir en {salida} ({type(e).__name__}: {e})")
        return 2
    srv = Servidor(a.servidor, [tuple(x.split("=", 1)) for x in a.ruta_servidor])
    sin_fin = a.minutos <= 0
    fin = float("inf") if sin_fin else time.time() + 60 * a.minutos
    v = Vivo(a, salida, srv)
    _fila(f"salida {salida}; " + ("sin limite (mientras el engine conteste)"
                                  if sin_fin else f"{a.minutos:g} min")
          + f"; vuelta {a.pasos} pasos o {a.segundos:g} s, lote {a.lote}, lr {a.lr}, "
          f"medir {a.medir}, cada {a.cada} posiciones nuevas, pedidos apartados "
          f"minimos {a.pedidos_min}")
    previas = {s: signal.signal(s, al_salir(srv))
               for s in (signal.SIGTERM, signal.SIGINT)}
    caido, esperando, pendientes, motivo = None, False, 0, None
    try:
        while time.time() < fin:
            try:
                srv.volcar(False, VOLCAR_TOPE_S)
                v.sincronizar()
                caido = None
            except Distinta as e:
                _fila(f"fin: {e}")
                break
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
            cada_eff = min(a.cada, 1000) if v.version_serv == 0 else a.cada
            srv.informar(pendientes, cada_eff)
            if pendientes >= cada_eff:
                r = v.vuelta(pendientes)
                if r["vuelta"] is not None:
                    pendientes, motivo = 0, None
                    srv.informar(0, cada_eff)
                    continue
                if r["motivo"] != motivo:
                    motivo = r["motivo"]
                    _fila(f"sin vuelta: {motivo}")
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
                    help="posiciones nuevas (tau 1) para una vuelta")
    ap.add_argument("--minimo", type=int, default=1000,
                    help="posiciones para entrenar antes de medir")
    ap.add_argument("--de-cero", action="store_true",
                    help="no cargar ultimo_tabla.safetensors al arrancar")
    ap.add_argument("--pedidos-min", type=int, default=2,
                    help="pedidos apartados nuevos minimos para medir")
    ap.add_argument("--ventana", type=int, default=150_000)
    ap.add_argument("--pasos", type=int, default=200)
    ap.add_argument("--segundos", type=float, default=30.0)
    ap.add_argument("--medir", type=int, default=4000)
    ap.add_argument("--apartar", type=float, default=0.2)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--bits", type=int, default=TF.BITS_DEFECTO,
                    help="tabla compartida de 2^bits casillas (10: 1024)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--compartida", dest="separadas", action="store_false",
                   help="una sola tabla para C, A y B (por defecto)")
    g.add_argument("--separadas", dest="separadas", action="store_true",
                   help="las tres del estudio (2^18, 2^20, 2^18)")
    ap.set_defaults(separadas=False)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--G", type=float, default=4.0,
                    help="tope de g si el engine no lo dice (lo dice: el de la "
                         "correctora)")
    ap.add_argument("--salida", default="")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--prioridad", type=int, default=10)
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(principal(argumentos()))
