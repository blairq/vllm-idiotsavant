"""Ediciones publicadas de los pesos de Qwen4, aplicadas al cargarlos.

Los modelos "uncensored" que salen del Qwen4-35B-A3B son el mismo checkpoint con una
proyeccion de rango bajo sobre la salida de las matrices que escriben en el residuo
(out_proj / o_proj de la atencion y down_proj de los expertos):

    W' = W - a * B (B^T W)        B [oculto, k] ortonormal, a la fuerza

Algunos publican la edicion aparte, en un safetensors de menos de 2 MB. Con ese archivo
y el BF16 oficial se rehace su checkpoint sin bajarlo. Dos formatos:

    por tensor  <tensor>.B [oculto, k] y <tensor>.s [1]
                (edit.safetensors de OpenUncensored/Qwen4-35B-A3B-Uncensored)
    por capa    layer_<i>.basis [oculto, k], layer_<i>.routed_alpha [expertos] y, en
                los metadatos (params_json), la fuerza de la atencion y del experto
                compartido, la atenuacion por capa y la norma que se conserva
                (edit_basis.safetensors de yanauto/Qwen4-35B-A3B-Heretic)

La cuenta se hace en fp32 sobre el peso como esta en disco y se redondea a su dtype
(BF16): asi queda el checkpoint publicado.

    python tools/idiotsavant/qwen4_looped/edicion.py edit.safetensors
    python tools/idiotsavant/qwen4_looped/edicion.py edit.safetensors \
        --oficial /datos/q4-bf16 --editado /datos/q4-editado --capas 8,20
        # rehace esos tensores y los compara con los del checkpoint publicado
"""

import argparse
import hashlib
import json
import math
import re
import sys

import torch
from safetensors import safe_open

CLASE = {
    "linear_attn.out_proj.weight": "atencion",
    "self_attn.o_proj.weight": "atencion",
    "mlp.shared_expert.down_proj.weight": "compartido",
    "mlp.experts.down_proj": "ruteados",
}
_POR_TENSOR = re.compile(r"(?:.*\.)?layers\.(\d+)\.(.+)\.(B|s)")
_POR_CAPA = re.compile(r"layer_(\d+)\.(basis|routed_alpha)")
_EJE = {"": None, "none": None, "col": -2, "row": -1}


def atenuacion(capa: int, ini: int, fin: int, a: float) -> float:
    """Factor de la capa en el formato por capa: 1 - a en las puntas, 1 al medio."""
    if a <= 1e-6 or fin - ini <= 2:
        return 1.0
    pos = (capa - ini) / max(fin - ini - 1, 1)
    return (1.0 - a) + a * math.sin(math.pi * pos)


def proyectar(w: torch.Tensor, B: torch.Tensor, alfa, norma: str = "") -> torch.Tensor:
    """W' = W - alfa B (B^T W) sobre la dimension de salida.

    La cuenta va en CPU y fp64 (con los hilos fijos de `referencia.determinismo`, los
    mismos bits en cada corrida); sale en fp32 en el dispositivo de `w`.

    Args:
        w: [salida, entrada] o [expertos, salida, entrada].
        B: base [salida, k].
        alfa: la fuerza; en el caso de expertos puede ser un tensor con una por experto.
        norma: "col" devuelve a cada columna (una direccion de entrada) la norma que
            tenia; "row", a cada fila.
    """
    dev = w.device
    x = w.to("cpu", torch.float64)
    B = B.to("cpu", torch.float64)
    if x.ndim == 2:
        y = x - float(alfa) * (B @ (B.T @ x))
    else:
        if torch.is_tensor(alfa) and alfa.numel() > 1:
            alfa = alfa.to("cpu", torch.float64).view(-1, 1, 1)
        else:
            alfa = float(alfa)
        dentro = torch.einsum("hk,ehi->eki", B, x)
        y = x - alfa * torch.einsum("hk,eki->ehi", B, dentro)
    eje = _EJE[norma]
    if eje is not None:
        antes = torch.linalg.vector_norm(x, dim=eje, keepdim=True).clamp_min(1e-8)
        ahora = torch.linalg.vector_norm(y, dim=eje, keepdim=True).clamp_min(1e-8)
        y = y * (antes / ahora)
    return y.to(dev, torch.float32)


def _nula(alfa) -> bool:
    return float(torch.as_tensor(alfa).abs().max()) <= 1e-9


class Edicion:
    """Un archivo de edicion: que escritores de que capas cambia y con que fuerza."""

    def __init__(self, ruta):
        self.ruta = str(ruta)
        with open(ruta, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()
        with safe_open(self.ruta, "pt", device="cpu") as f:
            meta = f.metadata() or {}
            t = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        self.norma, self.cambios = "", {}
        if "params_json" in meta:
            self.formato = "por capa"
            self._por_capa(t, json.loads(meta["params_json"]))
        else:
            self.formato = "por tensor"
            self._por_tensor(t)
        if not self.cambios:
            raise ValueError(f"{self.ruta}: no trae ninguna edicion")
        self.capas = sorted({capa for capa, _ in self.cambios})

    def _por_tensor(self, t: dict) -> None:
        for k in t:
            m = _POR_TENSOR.fullmatch(k)
            if m is None or m.group(2) not in CLASE:
                raise ValueError(f"{self.ruta}: no se que es {k}")
            if m.group(3) == "B":
                fuerza = t[k[:-1] + "s"]
                if not _nula(fuerza):
                    capa, clase = int(m.group(1)), CLASE[m.group(2)]
                    self.cambios[capa, clase] = (t[k], float(fuerza))

    def _por_capa(self, t: dict, p: dict) -> None:
        for k in t:
            if _POR_CAPA.fullmatch(k) is None:
                raise ValueError(f"{self.ruta}: no se que es {k}")
        self.norma = str(p["norm_mode"])
        if self.norma not in _EJE:
            raise ValueError(f"{self.ruta}: norm_mode {self.norma!r}")
        ini, fin = int(p["start_layer"]), int(p["end_layer"])
        for capa in range(ini, fin):
            B = t[f"layer_{capa}.basis"]
            f = atenuacion(capa, ini, fin, float(p["layer_taper"]))
            fuerzas = {
                "atencion": float(p["alpha_attn"]) * f,
                "compartido": float(p["alpha_shared"]) * f,
                "ruteados": t.get(f"layer_{capa}.routed_alpha", 0.0),
            }
            for clase, alfa in fuerzas.items():
                if not _nula(alfa):
                    self.cambios[capa, clase] = (B, alfa)

    def aplicar(self, capa: int, nombre: str, w: torch.Tensor) -> torch.Tensor:
        """El peso `nombre` (dentro de la capa) como queda en el checkpoint editado;
        el mismo tensor si la edicion no lo toca."""
        cambio = self.cambios.get((capa, CLASE.get(nombre)))
        if cambio is None:
            return w
        B, alfa = cambio
        if B.shape[0] != w.shape[-2]:
            raise ValueError(
                f"capa {capa} {nombre}: la base es de {B.shape[0]} y la salida del "
                f"peso de {w.shape[-2]}: la edicion es de otro modelo"
            )
        if torch.is_tensor(alfa) and (w.ndim != 3 or alfa.numel() != w.shape[0]):
            raise ValueError(
                f"capa {capa} {nombre}: {alfa.numel()} fuerzas para {tuple(w.shape)}"
            )
        return proyectar(w, B, alfa, self.norma).to(w.dtype)

    def resumen(self) -> list[str]:
        capas = f"capas {self.capas[0]}..{self.capas[-1]} ({len(self.capas)})"
        lineas = [
            f"{self.ruta}: formato {self.formato}, sha256 {self.sha256[:16]}",
            f"{capas}, {len(self.cambios)} tensores, norma: {self.norma or 'no'}",
        ]
        for clase in ("atencion", "compartido", "ruteados"):
            suyos = [v for (_, c), v in self.cambios.items() if c == clase]
            if not suyos:
                lineas.append(f"  {clase:10s} sin tocar")
                continue
            alfas = torch.cat(
                [torch.as_tensor(a).reshape(-1).float() for _, a in suyos]
            )
            lineas.append(
                f"  {clase:10s} {len(suyos)} tensores, rango {suyos[0][0].shape[1]}, "
                f"fuerza {float(alfas.min()):.3f}..{float(alfas.max()):.3f} "
                f"(media {float(alfas.mean()):.3f})"
            )
        return lineas


def comparar(edicion: Edicion, oficial, editado, capas=None) -> list[dict]:
    """Rehace cada tensor editado desde `oficial` y lo compara con el de `editado`
    (dos `referencia.Pesos`). Una fila por tensor; si el archivo que lo trae no se
    bajo, la fila solo dice cual falta."""
    filas = []
    for capa, clase in sorted(edicion.cambios):
        if capas and capa not in capas:
            continue
        base = f"{oficial.pref}layers.{capa}."
        for nombre in (n for n, c in CLASE.items() if c == clase):
            if base + nombre not in oficial.mapa:
                continue
            fila = {"capa": capa, "tensor": nombre}
            clave = f"{editado.pref}layers.{capa}.{nombre}"
            try:
                w, suyo = oficial.get(base + nombre), editado.get(clave)
            except FileNotFoundError as e:
                filas.append(fila | {"falta": str(e)})
                continue
            mio = edicion.aplicar(capa, nombre, w)
            dif = (mio.float() - suyo.float()).abs()
            filas.append(
                fila
                | {
                    "distintos": int((mio != suyo).sum()),
                    "de": mio.numel(),
                    "dif_max": float(dif.max()),
                    "cambio_max": float((suyo.float() - w.float()).abs().max()),
                }
            )
    return filas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("archivo", help="safetensors de la edicion")
    ap.add_argument("--oficial", default="", help="checkpoint BF16 sin editar")
    ap.add_argument("--editado", default="", help="checkpoint publicado con la edicion")
    ap.add_argument("--capas", default="", help="solo estas capas (8,20,...)")
    a = ap.parse_args()
    edicion = Edicion(a.archivo)
    print("\n".join(edicion.resumen()))
    if not (a.oficial and a.editado):
        return 0
    import referencia

    capas = {int(x) for x in a.capas.split(",") if x}
    filas = comparar(
        edicion, referencia.Pesos(a.oficial), referencia.Pesos(a.editado), capas
    )
    for f in filas:
        if "falta" in f:
            print(f"capa {f['capa']:2d} {f['tensor']:36s} sin comparar: {f['falta']}")
            continue
        print(
            f"capa {f['capa']:2d} {f['tensor']:36s} distintos {f['distintos']} de "
            f"{f['de']}  dif max {f['dif_max']:.3e}  (la edicion mueve hasta "
            f"{f['cambio_max']:.3e})"
        )
    hechas = [f for f in filas if "falta" not in f]
    mal = sum(1 for f in hechas if f["distintos"])
    print(f"{len(hechas)} tensores comparados, {mal} con diferencias")
    return 1 if mal or not hechas else 0


if __name__ == "__main__":
    sys.exit(main())
