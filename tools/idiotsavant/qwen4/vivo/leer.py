"""Lectura de una corrida del borrador vivo (seccion 4 de BORRADOR_VIVO.md).

    ficha.json, pasos/NNNNNN[.parcial]/*.npy, pedidos.jsonl, serie/*.jsonl,
    eventos.jsonl

* Los fragmentos se abren con mmap (``np.load(mmap_mode="r")``); solo ``meta`` se
  trae entero a memoria (unos 100 bytes por fila).
* Un fragmento ``.parcial`` (el que se esta escribiendo, o uno que quedo de un corte
  abrupto) puede tener la cabecera atrasada (al dia cada 5 s, o N = 0): N se deduce
  del tamano de cada archivo y se toma el minimo entre los arreglos de pasos, asi
  solo se leen filas completas en todos, sin tocar el archivo. Para cerrar uno
  abandonado, ``leer.py recuperar`` usa ``captura.recuperar_parcial``.
* P (posiciones del borrador) sale de ``ficha.json: posiciones``; nada supone 5.
* ``bf16_a_f32`` decodifica los bits crudos de ``h5`` y ``fc``.

Uso como biblioteca (``from vivo import leer``) y como herramienta
(``leer.py resumen CORRIDA``: fragmentos, filas, tramos, grupos y aceptados por paso
de lo registrado).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

# Arreglos con una fila por paso (los de nivel 2, fc y fc_idx, tienen otra N).
PASOS = ("meta", "h5", "cand", "unario", "pares", "punt", "borr", "emit", "obj_ids",
         "obj_logits")
# Opcionales, una fila por paso (las corridas anteriores no los tienen;
# ``Corrida.lote`` los trae si estan): lo que leen las penalizaciones del walk, y lo
# que usa el muestreo por rechazo del servidor (``sintetica.formas_rechazo``).
OPCIONALES = ("pen_prompt", "pen_cuenta", "obj_lse", "obj_emit", "obj_cand_lp",
              "rch_c", "rch_r", "rch_u", "bor_lse", "minp_m", "mem_beta")
# Opcionales con valor neutro: un fragmento que no los tiene se completa con ese
# valor al juntar (``minp_m``: multiplicador del min_p del borrador, 1 = sin cambio).
NEUTROS = {"minp_m": 1.0}
NIVEL2 = ("fc", "fc_idx")
TRAMOS = ("pensamiento", "respuesta", "herramienta")
GRUPOS = ("vivo", "control")


def bf16_a_f32(bits: np.ndarray) -> np.ndarray:
    """Bits bf16 (int16 o uint16) -> float32 exacto."""
    b = np.asarray(bits).view(np.uint16) if np.asarray(bits).dtype == np.int16 \
        else np.asarray(bits, np.uint16)
    return (b.astype(np.uint32) << 16).view(np.float32)


def f32_a_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> bits bf16 (int16), al par mas cercano (como ``.to(bfloat16)``)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = (u + (((u >> 16) & 1) + 0x7FFF)) >> 16
    nan = np.isnan(np.asarray(x, np.float32))
    r = np.where(nan, 0x7FC0, r)
    return r.astype(np.uint16).view(np.int16)


def redondear_bf16(x: np.ndarray) -> np.ndarray:
    return bf16_a_f32(f32_a_bf16(x))


def _cabecera(ruta: pathlib.Path) -> tuple[tuple, np.dtype, int]:
    """(forma, dtype, bytes de cabecera) de un .npy (1.0 o 2.0)."""
    with ruta.open("rb") as f:
        v = np.lib.format.read_magic(f)
        if v == (1, 0):
            forma, _, dt = np.lib.format.read_array_header_1_0(f)
        else:
            forma, _, dt = np.lib.format.read_array_header_2_0(f)
        return tuple(forma), np.dtype(dt), f.tell()


class Fragmento:
    """Un fragmento ``pasos/NNNNNN`` o ``pasos/NNNNNN.parcial``."""

    def __init__(self, carpeta: pathlib.Path) -> None:
        self.carpeta = carpeta
        self.parcial = carpeta.name.endswith(".parcial")
        self.numero = int(carpeta.name.split(".")[0])
        self._info: dict[str, tuple[tuple, np.dtype, int]] = {}
        self._mm: dict[str, np.ndarray] = {}
        self.n = self._contar()
        self.recuperado = self.parcial

    def _info_de(self, nombre: str):
        if nombre not in self._info:
            self._info[nombre] = _cabecera(self.carpeta / f"{nombre}.npy")
        return self._info[nombre]

    def _filas_por_tamano(self, nombre: str) -> int:
        forma, dt, ini = self._info_de(nombre)
        fila = int(np.prod(forma[1:], dtype=np.int64)) * dt.itemsize
        tam = (self.carpeta / f"{nombre}.npy").stat().st_size - ini
        return max(0, tam // fila) if fila else 0

    def _contar(self) -> int:
        presentes = [n for n in PASOS if (self.carpeta / f"{n}.npy").is_file()]
        if not presentes:
            return 0
        if not self.parcial:
            ns = {self._info_de(n)[0][0] for n in presentes}
            if len(ns) != 1:
                raise ValueError(f"{self.carpeta}: N distinto entre arreglos {ns}")
            if len(presentes) != len(PASOS):
                faltan = sorted(set(PASOS) - set(presentes))
                raise ValueError(f"{self.carpeta}: faltan {faltan}")
            return ns.pop()
        if len(presentes) != len(PASOS):
            return 0  # todavia no se escribio la primera fila de todos
        return min(self._filas_por_tamano(n) for n in presentes)

    def arreglo(self, nombre: str) -> np.ndarray:
        """El arreglo por mmap (las ``n`` filas completas)."""
        if nombre in self._mm:
            return self._mm[nombre]
        ruta = self.carpeta / f"{nombre}.npy"
        forma, dt, ini = self._info_de(nombre)
        if nombre in PASOS or nombre in OPCIONALES:
            n = self.n
        else:
            n = forma[0] if not self.parcial else self._filas_por_tamano(nombre)
        if n == 0:
            a = np.zeros((0, *forma[1:]), dt)
        else:
            a = np.memmap(ruta, dtype=dt, mode="r", offset=ini, shape=(n, *forma[1:]))
        self._mm[nombre] = a
        return a

    def tiene(self, nombre: str) -> bool:
        return (self.carpeta / f"{nombre}.npy").is_file()

    def releer(self) -> int:
        """Para un ``.parcial`` que sigue creciendo: vuelve a contar las filas."""
        self._mm.clear()
        if self.parcial and not self.carpeta.exists():
            final = self.carpeta.with_name(self.carpeta.name.split(".")[0])
            if final.is_dir():
                self.carpeta, self.parcial = final, False
                self._info.clear()
        self.n = self._contar()
        return self.n


@dataclass
class Lote:
    """Filas de pasos juntas (de uno o varios fragmentos). ``origen[i]`` es
    (numero de fragmento, fila dentro del fragmento)."""

    datos: dict[str, np.ndarray]
    origen: np.ndarray

    def __len__(self) -> int:
        return len(self.datos["meta"])

    @property
    def meta(self) -> np.ndarray:
        return self.datos["meta"]

    def __getitem__(self, nombre: str) -> np.ndarray:
        return self.datos[nombre]

    def tomar(self, sel) -> Lote:
        return Lote({k: v[sel] for k, v in self.datos.items()}, self.origen[sel])

    def minp_m(self, filas=None) -> np.ndarray:
        """Multiplicador del min_p del borrador ``[R, P]`` registrado (``filas``:
        None = todas): 1 donde la captura no lo trae (corridas anteriores, o NaN en
        la fila)."""
        filas = slice(None) if filas is None else filas
        P = self.meta["tau"].shape[1]
        if "minp_m" not in self.datos:
            return np.ones((len(np.arange(len(self))[filas]), P), np.float32)
        m = np.asarray(self.datos["minp_m"][filas], np.float32)
        return np.where(np.isfinite(m), m, np.float32(1.0))

    def h5(self) -> np.ndarray:
        """``h5`` en float32 ``[N, P, H]``."""
        return bf16_a_f32(self.datos["h5"])

    @staticmethod
    def juntar(lotes: list[Lote]) -> Lote:
        lotes = [x for x in lotes if len(x)]
        if not lotes:
            return Lote({}, np.zeros((0, 2), np.int64))
        # un opcional que falta en algun fragmento no se junta (todos o ninguno),
        # salvo los NEUTROS: el fragmento que no lo tiene va con el valor neutro
        claves = [k for k in lotes[0].datos if all(k in x.datos for x in lotes)]
        neutros = [k for k in NEUTROS if k not in claves
                   and any(k in x.datos for x in lotes)]
        datos = {k: np.concatenate([x.datos[k] for x in lotes]) for k in claves}
        for k in neutros:
            ej = next(x.datos[k] for x in lotes if k in x.datos)
            datos[k] = np.concatenate([
                x.datos[k] if k in x.datos
                else np.full((len(x), *ej.shape[1:]), NEUTROS[k], ej.dtype)
                for x in lotes])
        return Lote(datos, np.concatenate([x.origen for x in lotes]))


def vacio() -> Lote:
    return Lote({}, np.zeros((0, 2), np.int64))


class Corrida:
    """Una carpeta ``<VLLM_Q4_VIVO_DIR>/<AAAAMMDD-HHMMSS>/`` (o una reproduccion, que
    tiene ``serie/`` y ``eventos.jsonl`` con el mismo formato)."""

    def __init__(self, ruta, fragmentos=None) -> None:
        """``fragmentos``: numeros de fragmento a usar (None: todos); sirve para
        tomar una sola captura de una corrida que tiene varias."""
        self.ruta = pathlib.Path(ruta)
        self.solo = None if fragmentos is None else {int(x) for x in fragmentos}
        if not self.ruta.is_dir():
            raise FileNotFoundError(f"no existe la corrida {self.ruta}")
        f = self.ruta / "ficha.json"
        self.ficha: dict = json.loads(f.read_text()) if f.is_file() else {}
        self._frag: dict[str, Fragmento] = {}

    @property
    def oculto(self) -> int:
        return int(self.ficha.get("oculto") or 2048)

    @property
    def posiciones(self) -> int:
        """P del borrador: ``ficha.json: posiciones``; si la ficha no lo tiene (una
        reproduccion), la forma de ``tau`` en ``meta.npy``."""
        if "posiciones" in self.ficha:
            return int(self.ficha["posiciones"])
        for f in self.fragmentos():
            if f.tiene("meta"):
                return int(f._info_de("meta")[1]["tau"].shape[0])
        raise ValueError(f"{self.ruta}: sin posiciones en la ficha ni pasos")

    def recuperar(self) -> list[pathlib.Path]:
        """Cierra los ``.parcial`` abandonados con ``captura.recuperar_parcial``
        (recorta y renombra: solo para fragmentos que ya nadie escribe)."""
        from vllm.idiotsavant.vivo.captura import recuperar_parcial

        out = [recuperar_parcial(f.carpeta) for f in self.fragmentos() if f.parcial]
        self._frag.clear()
        return out

    def fragmentos(self, parciales: bool = True) -> list[Fragmento]:
        base = self.ruta / "pasos"
        if not base.is_dir():
            return []
        out = []
        for p in sorted(base.iterdir(), key=lambda p: (p.name.split(".")[0], p.name)):
            if not p.is_dir() or not p.name.split(".")[0].isdigit():
                continue
            if p.name.endswith(".parcial") and not parciales:
                continue
            if self.solo is not None and int(p.name.split(".")[0]) not in self.solo:
                continue
            if p.name not in self._frag:
                self._frag[p.name] = Fragmento(p)
            out.append(self._frag[p.name])
        return out

    def lote(self, nombres=PASOS, fragmentos: list[Fragmento] | None = None,
             filas: dict[int, slice] | None = None,
             opcionales: bool = True) -> Lote:
        """Las filas de los fragmentos dados (todos por defecto), en memoria, mas
        los ``OPCIONALES`` que el fragmento tenga (con ``opcionales``).
        ``filas[numero]`` recorta un fragmento."""
        lotes = []
        for fr in (self.fragmentos() if fragmentos is None else fragmentos):
            if fr.n == 0:
                continue
            sl = (filas or {}).get(fr.numero, slice(0, fr.n))
            idx = np.arange(fr.n)[sl]
            if not len(idx):
                continue
            datos = {k: np.asarray(fr.arreglo(k)[sl]) for k in nombres
                     if k not in OPCIONALES or fr.tiene(k)}
            if opcionales:
                datos.update({k: np.asarray(fr.arreglo(k)[sl]) for k in OPCIONALES
                              if k not in datos and fr.tiene(k)})
            origen = np.stack([np.full(len(idx), fr.numero), idx], 1).astype(np.int64)
            lotes.append(Lote(datos, origen))
        return Lote.juntar(lotes)

    def meta(self) -> Lote:
        return self.lote(nombres=("meta",), opcionales=False)

    def completar(self, lote: Lote, nombres=PASOS) -> Lote:
        """Trae los arreglos ``nombres`` de las filas de ``lote`` (por su origen),
        mas los ``OPCIONALES`` que tengan todos sus fragmentos."""
        frs = {f.numero: f for f in self.fragmentos()}
        nums = [int(n) for n in np.unique(lote.origen[:, 0])]
        nombres = list(nombres) + [
            k for k in OPCIONALES if k not in nombres
            and (k in lote.datos or (nums and all(frs[n].tiene(k) for n in nums)))]
        datos = {}
        for k in nombres:
            if k in lote.datos:
                datos[k] = lote.datos[k]
                continue
            partes = []
            for num in np.unique(lote.origen[:, 0]):
                sel = lote.origen[:, 0] == num
                partes.append((sel, np.asarray(frs[int(num)].arreglo(k)[
                    lote.origen[sel, 1]])))
            forma = partes[0][1].shape[1:]
            a = np.empty((len(lote), *forma), partes[0][1].dtype)
            for sel, v in partes:
                a[sel] = v
            datos[k] = a
        return Lote(datos, lote.origen)

    # --- jsonl -------------------------------------------------------------------
    @staticmethod
    def _jsonl(ruta: pathlib.Path) -> list[dict]:
        if not ruta.is_file():
            return []
        out = []
        for linea in ruta.read_text().splitlines():
            linea = linea.strip()
            if not linea:
                continue
            try:
                out.append(json.loads(linea))
            except json.JSONDecodeError:
                continue  # la ultima linea de un corte a medias
        return out

    def pedidos(self) -> list[dict]:
        return self._jsonl(self.ruta / "pedidos.jsonl")

    def eventos(self) -> list[dict]:
        return self._jsonl(self.ruta / "eventos.jsonl")

    def serie(self) -> list[dict]:
        base = self.ruta / "serie"
        out: list[dict] = []
        if base.is_dir():
            for p in sorted(base.glob("*.jsonl")):
                out += self._jsonl(p)
        out.sort(key=lambda r: r.get("t", 0))
        return out


def ventanas(meta: np.ndarray, segundos: float) -> Iterator[tuple[float, float,
                                                                  np.ndarray]]:
    """(t0, t1, indices) de las filas de ``meta`` por ventana de ``segundos``
    (por ``t_ns``, ventanas vacias salteadas)."""
    if not len(meta):
        return
    t = meta["t_ns"].astype(np.float64) / 1e9
    orden = np.argsort(t, kind="stable")
    t0 = np.floor(t[orden[0]] / segundos) * segundos
    k = np.floor((t[orden] - t0) / segundos).astype(np.int64)
    cortes = np.flatnonzero(np.diff(k)) + 1
    for parte in np.split(np.arange(len(orden)), cortes):
        kk = int(k[parte[0]])
        yield t0 + kk * segundos, t0 + (kk + 1) * segundos, orden[parte]


def resumen_meta(meta: np.ndarray) -> dict:
    """Pasos y aceptados por paso registrados, por tramo y grupo."""
    out = {}
    for t, tn in enumerate(TRAMOS):
        for g, gn in enumerate(GRUPOS):
            sel = (meta["tramo"] == t) & (meta["grupo"] == g) & (meta["n_prop"] > 0)
            n = int(sel.sum())
            out[f"{tn}/{gn}"] = {
                "pasos": n,
                "aceptados_por_paso": float(meta["n_acept"][sel].mean()) if n else None,
            }
    return out


def _resumen(a: argparse.Namespace) -> None:
    c = Corrida(a.corrida)
    frs = c.fragmentos()
    print(f"fila leer corrida {c.ruta} formato {c.ficha.get('formato')} commit "
          f"{c.ficha.get('commit')} rama {c.ficha.get('rama')} posiciones "
          f"{c.ficha.get('posiciones')}", flush=True)
    tot = 0
    for fr in frs:
        tot += fr.n
        print(f"fila leer fragmento {fr.carpeta.name} filas {fr.n}"
              + (" (parcial: N por tamano)" if fr.parcial else ""), flush=True)
    m = c.meta().meta
    print(f"fila leer total {tot} filas en {len(frs)} fragmentos; pedidos.jsonl "
          f"{len(c.pedidos())}; eventos {len(c.eventos())}; serie {len(c.serie())}",
          flush=True)
    if len(m):
        dur = (m["t_ns"].max() - m["t_ns"].min()) / 1e9
        print(f"fila leer duracion {dur:.0f} s; pedidos distintos "
              f"{len(np.unique(m['pedido']))}; filas con pedido -1 "
              f"{int((m['pedido'] < 0).sum())}", flush=True)
        for k, v in resumen_meta(m).items():
            app = v["aceptados_por_paso"]
            print(f"fila leer {k:24s} pasos {v['pasos']:8d} aceptados/paso "
                  + ("-" if app is None else f"{app:.3f}"), flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    r = sub.add_parser("resumen", help="fragmentos, filas y aceptacion registrada")
    r.add_argument("corrida")
    rc = sub.add_parser("recuperar", help="cierra los .parcial abandonados "
                        "(captura.recuperar_parcial); no con el servidor escribiendo")
    rc.add_argument("corrida")
    a = ap.parse_args(argv)
    if a.que == "resumen":
        _resumen(a)
    else:
        for p in Corrida(a.corrida).recuperar():
            print(f"fila leer recuperado {p}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import vivo  # noqa: F401  (la raiz del repo primera: el vllm de este arbol)
    main()
