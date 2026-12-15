"""Estado del borrador vivo visto desde afuera y las ordenes que lo cambian.

Una ``Orden`` es exactamente lo que se manda a una ruta del servidor (seccion 2 de
BORRADOR_VIVO.md): ``ruta`` (``/vivo/temperatura``, ``/vivo/minp``, ``/vivo/ranura``,
``/vivo/alfa``, ``/vivo/externo``, ``/vivo/captura``) y ``cuerpo`` (el JSON). ``Estado.aplicar``
replica lo que el servidor hace con cada una (para la simulacion sin servidor) y
``Estado.de_json`` lee ``GET /vivo/estado``.

Capas: un ``.safetensors`` con claves ``A`` [2048, r] y ``B`` [r, 2048] en bf16 (el
dtype de las activaciones; r <= 32, el servidor completa con ceros).
"""

from __future__ import annotations

import copy
import json
import pathlib
import time
from dataclasses import dataclass, field

import numpy as np

TRAMOS = ("pensamiento", "respuesta", "herramienta")
NT, RANURAS, RANGO = 3, 8, 32
# Rangos del servidor (``vllm/idiotsavant/vivo/opciones.py``; una prueba de la tanda
# ``vivo`` exige que coincidan). Del lado de las herramientas se leen SOLO de aca.
TAU_MIN, TAU_MAX = 0.1, 2.0
# multiplicador del min_p del borrador por tramo y posicion; 1 = el min_p del pedido
MINP_MIN, MINP_MAX = 1.0, 16.0
RUTAS = ("/vivo/temperatura", "/vivo/ranura", "/vivo/alfa", "/vivo/externo",
         "/vivo/captura", "/vivo/minp")


@dataclass
class Orden:
    ruta: str
    cuerpo: dict

    def __post_init__(self) -> None:
        if self.ruta not in RUTAS:
            raise ValueError(f"ruta {self.ruta!r}: va una de {RUTAS}")

    @property
    def tipo(self) -> str:
        return self.ruta.rsplit("/", 1)[1]

    def a_json(self) -> dict:
        return {"ruta": self.ruta, "cuerpo": self.cuerpo}


def guardar_capa(ruta, A: np.ndarray, B: np.ndarray) -> pathlib.Path:
    import torch
    from safetensors.torch import save_file

    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0] or A.shape[1] > RANGO:
        raise ValueError(f"capa A {A.shape} B {B.shape}: va A [H, r], B [r, H], "
                         f"r <= {RANGO}")
    ruta = pathlib.Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name(f".{ruta.name}.tmp")
    save_file({"A": torch.from_numpy(A).to(torch.bfloat16).contiguous(),
               "B": torch.from_numpy(B).to(torch.bfloat16).contiguous()}, str(tmp))
    tmp.replace(ruta)
    return ruta


def norma_espectral(A: np.ndarray, B: np.ndarray) -> float:
    """``||A @ B||_2`` de la capa tal como se guarda (A y B redondeados a bf16),
    con la cuenta del servidor (``adaptador.norma_espectral``: QR de A, norma 2 de
    ``R B`` en float64)."""
    import torch

    a = torch.from_numpy(np.asarray(A, np.float32)).to(torch.bfloat16)
    b = torch.from_numpy(np.asarray(B, np.float32)).to(torch.bfloat16)
    _, r = torch.linalg.qr(a.to(torch.float64))
    return float(torch.linalg.matrix_norm(r @ b.to(torch.float64), ord=2))


def proyectar_norma(A: np.ndarray, B: np.ndarray, tope: float
                    ) -> tuple[np.ndarray, np.ndarray, float, float]:
    """``(A, B', norma antes, norma despues)`` con ``B' = B * c`` y la norma
    espectral de la capa guardada (bf16) ``<= tope``; sin cambios si ya entra."""
    antes = norma_espectral(A, B)
    B = np.asarray(B, np.float32)
    despues = antes
    c = 1.0
    while despues > tope:
        c *= tope / despues * (1 - 1e-3)
        despues = norma_espectral(A, B * c)
    return np.asarray(A, np.float32), (B * c).astype(np.float32), antes, despues


def leer_capa(ruta) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from safetensors import safe_open

    with safe_open(str(ruta), "pt") as f:
        A = f.get_tensor("A").to(torch.float32).numpy()
        B = f.get_tensor("B").to(torch.float32).numpy()
    return A, B


@dataclass
class Estado:
    """``posiciones`` = P del borrador (``ficha.json: posiciones``)."""

    posiciones: int
    tau_tramo: np.ndarray | None = None
    minp_tramo: np.ndarray | None = None
    alfa_tramo: np.ndarray = field(default_factory=lambda: np.zeros(NT, np.float32))
    ranura_tramo: np.ndarray = field(default_factory=lambda: np.zeros(NT, np.int64))
    version_ranura: np.ndarray = field(default_factory=lambda: np.zeros(
        RANURAS, np.int64))
    archivo_ranura: list = field(default_factory=lambda: [None] * RANURAS)
    # pesos cargados (solo en la simulacion): ranura -> (A, B)
    pesos: dict = field(default_factory=dict)
    externo: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= int(self.posiciones) <= 64:
            raise ValueError(f"posiciones {self.posiciones}")
        if self.tau_tramo is None:
            self.tau_tramo = np.ones((NT, int(self.posiciones)), np.float32)
        if self.minp_tramo is None:
            self.minp_tramo = np.ones((NT, int(self.posiciones)), np.float32)

    @staticmethod
    def de_ficha(ficha: dict) -> Estado:
        if "posiciones" not in ficha:
            raise ValueError("ficha.json sin posiciones")
        return Estado(int(ficha["posiciones"]))

    def copia(self) -> Estado:
        return copy.deepcopy(self)

    def capa_de_tramo(self, t: int):
        """(A, B, alfa) del tramo, o None si alfa = 0 o la ranura no tiene pesos."""
        a = float(self.alfa_tramo[t])
        r = int(self.ranura_tramo[t])
        if a == 0.0 or r == 0 or r not in self.pesos:
            return None
        A, B = self.pesos[r]
        return A, B, a

    def a_json(self) -> dict:
        return {
            "posiciones": int(self.posiciones),
            "tramos": list(TRAMOS),
            "tau_tramo": self.tau_tramo.round(6).tolist(),
            "minp_tramo": self.minp_tramo.round(6).tolist(),
            "alfa_tramo": self.alfa_tramo.round(6).tolist(),
            "ranura_tramo": self.ranura_tramo.tolist(),
            "version_ranura": self.version_ranura.tolist(),
        }

    @staticmethod
    def de_json(d: dict, posiciones: int | None = None) -> Estado:
        """Desde ``GET /vivo/estado`` (los campos de la seccion 2). P sale de
        ``posiciones`` o de la forma de ``tau_tramo``."""
        if "tau_tramo" in d:
            tau = np.asarray(d["tau_tramo"], np.float32)
            P = int(d.get("posiciones") or tau.shape[-1])
            e = Estado(P)
            e.tau_tramo = tau.reshape(NT, P)
        else:
            P = d.get("posiciones") or posiciones
            if not P:
                raise ValueError("/vivo/estado sin tau_tramo ni posiciones")
            e = Estado(int(P))
        if posiciones is not None and e.posiciones != int(posiciones):
            raise ValueError(f"el servidor tiene {e.posiciones} posiciones y la "
                             f"corrida {posiciones}")
        if "minp_tramo" in d:
            e.minp_tramo = np.asarray(d["minp_tramo"], np.float32).reshape(
                NT, e.posiciones)
        if "alfa_tramo" in d:
            e.alfa_tramo = np.asarray(d["alfa_tramo"], np.float32).reshape(NT)
        if "ranura_tramo" in d:
            e.ranura_tramo = np.asarray(d["ranura_tramo"], np.int64).reshape(NT)
        if "version_ranura" in d:
            e.version_ranura = np.asarray(d["version_ranura"], np.int64).reshape(
                RANURAS)
        if "archivo_ranura" in d:
            e.archivo_ranura = list(d["archivo_ranura"])[:RANURAS]
        return e

    def aplicar(self, o: Orden, cargar_pesos: bool = True) -> tuple[dict, dict]:
        """Lo que hace el servidor con la orden (validando como lo haria). Devuelve
        (antes, despues)."""
        c = o.cuerpo
        if o.tipo == "temperatura":
            t = _tramo(c)
            v = np.asarray(c["valores"], np.float32)
            if v.shape != (self.posiciones,):
                raise ValueError(f"valores: van {self.posiciones}")
            antes = {"tau": self.tau_tramo[t].round(6).tolist()}
            self.tau_tramo[t] = np.clip(v, TAU_MIN, TAU_MAX)
            return antes, {"tau": self.tau_tramo[t].round(6).tolist()}
        if o.tipo == "minp":
            ts = ([_tramo({"tramo": x}) for x in c["tramos"]] if "tramos" in c
                  else [_tramo(c)])
            v = np.asarray(c["valores"], np.float32)
            if v.shape != (self.posiciones,) or not (np.isfinite(v) & (v > 0)).all():
                raise ValueError(f"valores: van {self.posiciones} numeros > 0")
            antes = {"minp": {TRAMOS[t]: self.minp_tramo[t].round(6).tolist()
                              for t in ts}}
            for t in ts:
                self.minp_tramo[t] = np.clip(v, MINP_MIN, MINP_MAX)
            return antes, {"minp": {TRAMOS[t]: self.minp_tramo[t].round(6).tolist()
                                    for t in ts}}
        if o.tipo == "ranura":
            r = int(c["ranura"])
            if not 1 <= r < RANURAS:
                raise ValueError(f"ranura {r}: va de 1 a {RANURAS - 1}")
            antes = {"ranura": r, "version": int(self.version_ranura[r]),
                     "archivo": self.archivo_ranura[r]}
            if cargar_pesos:
                self.pesos[r] = leer_capa(c["archivo"])
            self.version_ranura[r] = int(c["version"])
            self.archivo_ranura[r] = str(c["archivo"])
            return antes, {"ranura": r, "version": int(c["version"]),
                           "archivo": str(c["archivo"])}
        if o.tipo == "alfa":
            t = _tramo(c)
            a = float(c["alfa"])
            r = int(c.get("ranura", self.ranura_tramo[t]))
            if not 0.0 <= a <= 1.0 or not 0 <= r < RANURAS:
                raise ValueError(f"alfa {a} ranura {r}: van 0..1 y 0..{RANURAS - 1}")
            antes = {"alfa": float(self.alfa_tramo[t]),
                     "ranura": int(self.ranura_tramo[t])}
            self.alfa_tramo[t], self.ranura_tramo[t] = a, r
            return antes, {"alfa": a, "ranura": r}
        if o.tipo == "externo":
            clave = f"{c.get('origen')}/{c.get('tramo')}"
            antes = self.externo.get(clave)
            self.externo[clave] = c.get("valores")
            return {"valores": antes}, {"valores": c.get("valores")}
        return {}, {}


def _tramo(c: dict) -> int:
    t = c["tramo"]
    t = TRAMOS.index(t) if isinstance(t, str) and t in TRAMOS else int(t)
    if not 0 <= t < NT:
        raise ValueError(f"tramo {t}: va de 0 a {NT - 1}")
    return t


def fila_evento(t: float, origen: str, o: Orden, antes, despues,
                resultado=None) -> dict:
    """Una fila de ``eventos.jsonl`` con los campos de ``corrida.RegistroApi``."""
    return {"t": t, "origen": origen, "tipo": o.tipo, "antes": antes,
            "despues": despues, "motivo": o.cuerpo.get("motivo", ""),
            "resultado": resultado}


def escribir_json(ruta, datos) -> None:
    ruta = pathlib.Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name(f".{ruta.name}.tmp")
    tmp.write_text(json.dumps(datos, indent=1, ensure_ascii=False, default=str))
    tmp.replace(ruta)


class Registro:
    """``serie/AAAAMMDD-HH.jsonl`` y ``eventos.jsonl`` en una carpeta (mismo formato
    que la corrida)."""

    def __init__(self, carpeta) -> None:
        self.carpeta = pathlib.Path(carpeta)
        self.carpeta.mkdir(parents=True, exist_ok=True)

    def _agregar(self, rel, fila: dict) -> None:
        ruta = self.carpeta / rel
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with ruta.open("a") as f:
            f.write(json.dumps(fila, ensure_ascii=False, default=str) + "\n")

    def serie(self, t: float, valores: dict) -> None:
        nombre = time.strftime("%Y%m%d-%H", time.gmtime(t)) + ".jsonl"
        self._agregar(pathlib.Path("serie") / nombre, {"t": t, "valores": valores})

    def evento(self, fila: dict) -> None:
        self._agregar("eventos.jsonl", fila)
