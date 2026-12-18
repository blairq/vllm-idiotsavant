# SPDX-License-Identifier: Apache-2.0
"""Capa dinamica del borrador vivo (A2): tabla de ranuras y alfa por pedido.

Tablas de direccion fija en la placa, creadas por ``preparar`` en
``DFlash2Speculator.__init__`` (antes de compilar y de grabar los grafos) y escritas
EN EL LUGAR entre pasos (nunca se reemplaza el tensor): el grafo grabado lee esas
direcciones, asi que un cambio hecho despues de grabar se ve en el paso siguiente.

* ``A`` ``[RANURAS, H, RANGO]`` y ``B`` ``[RANURAS, RANGO, H]`` en bf16 (``RANURAS`` 8,
  ``RANGO`` 32, H el oculto del borrador); la ranura 0 siempre en cero. Una capa de
  rango ``r < RANGO`` va en las primeras ``r`` columnas de ``A`` y filas de ``B`` y el
  resto queda en cero (sumar ceros no cambia ninguna suma).
* ``alfa_tg`` ``[2 * NT]`` float32 y ``ranura_tg`` ``[2 * NT]`` int32: fila
  ``grupo * NT + tramo``; las filas del grupo de control quedan siempre en 0. Cada
  paso, antes del borrador, ``control.Vivo.armar`` copia la fila de cada pedido a
  ``alfa_req`` / ``ranura_req`` (``[max_num_reqs + 1]``, la ultima es la ranura de
  descarte, que va como control).

Aplicacion (``aplicar``, dentro del grafo de ``_generate_draft``, con operaciones de
torch planas, fuera de los modulos compilados), sobre el estado final ``h``
``[n, P, H]`` bf16 de cada fila, con ``a = alfa_req[pedido]`` y ``s =
ranura_req[pedido]``::

    x  = bf16(h @ A[s])          producto en float32 (acumula en float32)
    d  = bf16(x @ B[s])          idem
    h' = bf16(h + a * d)         a * d en float32, despues la suma en float32 y un
                                 solo redondeo a bf16
    h' = h  donde a == 0 o s == 0 (torch.where: bit a bit, aun con inf/NaN en la
                                   ranura y con -0.0 en h)

Los productos van en float32 sobre valores bf16 (exactos tambien en TF32): el
redondeo a bf16 es uno por etapa, como supone ``tools/.../vivo/cabeza.py``
(``bf16(h + a * bf16(bf16(hA)B))``); el orden de la reduccion de cada producto es el
de cuBLAS (no se garantiza bit a bit contra numpy).

``leer_capa`` valida un ``.safetensors`` (lo usan la API, para contestar 400, y cada
rango antes de cargar): claves exactamente ``A`` ``[H, r]`` y ``B`` ``[r, H]`` en bf16,
``1 <= r <= RANGO``, finitos y norma espectral de ``A @ B`` (el cambio relativo
maximo de ``h`` con alfa 1) bajo el tope ``VLLM_Q4_VIVO_TOPE_NORMA``.
"""

from __future__ import annotations

import hashlib
import pathlib

import numpy as np
import torch

from vllm.idiotsavant.vivo import opciones

NT = len(opciones.TRAMOS)
RANURAS, RANGO = opciones.RANURAS, opciones.RANGO
# Tamano maximo del archivo de una capa (una de 2048 x 32 en bf16 pesa ~260 KB).
MAX_BYTES = 16 << 20


def preparar(spec) -> None:
    """Las tablas ``A`` y ``B`` en ``spec._q4_vivo`` (antes de grabar grafos)."""
    h, dev = int(spec.hidden_size), spec.device
    spec._q4_vivo["A"] = torch.zeros(RANURAS, h, RANGO, dtype=torch.bfloat16,
                                     device=dev)
    spec._q4_vivo["B"] = torch.zeros(RANURAS, RANGO, h, dtype=torch.bfloat16,
                                     device=dev)


def aplicar(h: torch.Tensor, pedido: torch.Tensor, alfa_req: torch.Tensor,
            ranura_req: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
            descarte: int) -> torch.Tensor:
    """``h`` ``[n, P, H]`` bf16; ``pedido`` ``[n]`` ranura de pedido de cada fila (-1
    en relleno, que va a ``descarte``). Devuelve un tensor nuevo; no sincroniza ni
    tiene ``if`` sobre valores (va dentro del grafo CUDA)."""
    if h.dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"VLLM_Q4_VIVO: el adaptador supone el estado final en "
                           f"bf16 o fp16 y el borrador da {h.dtype}")
    dt = h.dtype
    r = torch.where(pedido >= 0, pedido, descarte)
    alfa = alfa_req.index_select(0, r)
    ranura = ranura_req.index_select(0, r)
    a = A.index_select(0, ranura).float()
    b = B.index_select(0, ranura).float()
    hf = h.float()
    x = torch.bmm(hf, a).to(dt)
    d = torch.bmm(x.float(), b).to(dt)
    nuevo = (hf + alfa[:, None, None] * d.float()).to(dt)
    activo = (alfa != 0) & (ranura != 0)
    return torch.where(activo[:, None, None], nuevo, h)


def norma_espectral(A: torch.Tensor, B: torch.Tensor) -> float:
    """``||A @ B||_2`` sin armar la matriz ``[H, H]``: con ``A = QR``, los valores
    singulares de ``A B`` son los de ``R B`` (``[r, H]``)."""
    a64, b64 = A.to(torch.float64), B.to(torch.float64)
    _, r = torch.linalg.qr(a64)
    return float(torch.linalg.matrix_norm(r @ b64, ord=2))


def leer_capa(archivo, tope: float, oculto: int | None = None) -> dict:
    """Lee y valida una capa. ``ValueError`` con el motivo si no sirve.

    Returns:
        ``{"A": [H, r] bf16, "B": [r, H] bf16, "rango": r, "norma": ||AB||_2,
        "sha256": hex de los bytes del archivo, "bytes": tamano}``.
    """
    from safetensors.torch import load as st_load

    if not isinstance(archivo, str) or not archivo:
        raise ValueError("archivo: va la ruta (dentro del contenedor) a un "
                         ".safetensors")
    ruta = pathlib.Path(archivo)
    if not ruta.is_absolute() or ruta.suffix != ".safetensors":
        raise ValueError(f"archivo {archivo!r}: va una ruta absoluta a un "
                         ".safetensors")
    try:
        tam = ruta.stat().st_size
    except OSError as e:
        raise ValueError(f"archivo {archivo!r}: {type(e).__name__}: {e}") from None
    if not 0 < tam <= MAX_BYTES:
        raise ValueError(f"archivo {archivo!r}: {tam} bytes (de 1 a {MAX_BYTES})")
    datos = ruta.read_bytes()
    try:
        t = st_load(datos)
    except Exception as e:  # noqa: BLE001 - el motivo va en el 400
        raise ValueError(f"archivo {archivo!r}: no es un safetensors legible "
                         f"({type(e).__name__}: {e})") from None
    if set(t) != {"A", "B"}:
        raise ValueError(f"archivo {archivo!r}: claves {sorted(t)}; van exactamente "
                         "A y B")
    A, B = t["A"], t["B"]
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError(f"capa A {A.dtype} B {B.dtype}: van en bf16")
    if A.dim() != 2 or B.dim() != 2:
        raise ValueError(f"capa A {tuple(A.shape)} B {tuple(B.shape)}: van A [H, r] "
                         "y B [r, H]")
    h, r = A.shape
    if B.shape != (r, h) or not 1 <= r <= RANGO:
        raise ValueError(f"capa A {tuple(A.shape)} B {tuple(B.shape)}: van A [H, r] "
                         f"y B [r, H] con 1 <= r <= {RANGO}")
    if oculto is not None and h != oculto:
        raise ValueError(f"capa con H = {h}: el borrador tiene {oculto}")
    if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        raise ValueError("capa con valores no finitos")
    norma = norma_espectral(A, B)
    if not norma <= tope:
        raise ValueError(f"capa con norma espectral de A @ B {norma:.4g} > tope "
                         f"{tope:.4g} (VLLM_Q4_VIVO_TOPE_NORMA)")
    return {"A": A, "B": B, "rango": int(r), "norma": norma,
            "sha256": hashlib.sha256(datos).hexdigest(), "bytes": tam}


def suma(*tensores: torch.Tensor) -> str:
    """Suma de verificacion (blake2b de los bytes, en orden) de tensores de la placa
    o del host. Copia a la CPU: sincroniza (solo al aplicar una orden o en
    ``/vivo/estado``)."""
    h = hashlib.blake2b(digest_size=16)
    for t in tensores:
        c = t.detach().contiguous().cpu()
        h.update(str((tuple(c.shape), str(c.dtype))).encode())
        h.update(c.view(torch.uint8).numpy().tobytes() if c.numel() else b"")
    return h.hexdigest()


class Adaptador:
    """alfa y ranura por tramo (y su espejo en el host), version y origen de cada
    ranura. ``A``/``B`` son las tablas de ``spec._q4_vivo`` (None sin borrador)."""

    def __init__(self, device: torch.device, A: torch.Tensor | None,
                 B: torch.Tensor | None) -> None:
        self.alfa_tg = torch.zeros(2 * NT, dtype=torch.float32, device=device)
        self.ranura_tg = torch.zeros(2 * NT, dtype=torch.int32, device=device)
        self.A, self.B = A, B
        self.alfa = np.zeros(NT, np.float32)
        self.ranura = np.zeros(NT, np.int64)
        self.version = [0] * RANURAS
        self.archivo: list[str | None] = [None] * RANURAS
        self.sha256: list[str | None] = [None] * RANURAS
        self.norma = [0.0] * RANURAS
        self.rango = [0] * RANURAS

    def subir(self) -> None:
        """El espejo del host a las filas del grupo vivo (las de control quedan en
        0). Copias en la corriente actual: quedan entre los pasos ya encolados y los
        siguientes."""
        self.alfa_tg[:NT].copy_(torch.from_numpy(self.alfa))
        self.ranura_tg[:NT].copy_(torch.from_numpy(self.ranura.astype(np.int32)))

    def en_uso(self, s: int) -> list[int]:
        """Tramos que usan la ranura ``s`` con alfa > 0."""
        return [t for t in range(NT) if self.ranura[t] == s and self.alfa[t] > 0]

    def cargar(self, s: int, A: torch.Tensor, B: torch.Tensor) -> None:
        """Copia la capa (rango r) a la ranura ``s`` rellenando con ceros."""
        assert self.A is not None and self.B is not None
        r = A.shape[1]
        a = torch.zeros(self.A.shape[1:], dtype=torch.bfloat16)
        b = torch.zeros(self.B.shape[1:], dtype=torch.bfloat16)
        a[:, :r] = A
        b[:r] = B
        self.A[s].copy_(a)
        self.B[s].copy_(b)

    def ranuras(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.A is None or self.B is None:
            return None
        return self.A, self.B

    def suma_ranura(self, s: int) -> str | None:
        if self.A is None or self.B is None:
            return None
        return suma(self.A[s], self.B[s])

    def espejo_ok(self) -> bool:
        """Las tablas de la placa son el espejo del host (y control en cero)."""
        alfa = self.alfa_tg.cpu()
        ranura = self.ranura_tg.cpu()
        return bool(
            torch.equal(alfa[:NT], torch.from_numpy(self.alfa))
            and torch.equal(ranura[:NT],
                            torch.from_numpy(self.ranura.astype(np.int32)))
            and not alfa[NT:].any() and not ranura[NT:].any())

    def foto(self) -> dict:
        return {"alfa_tramo": [float(x) for x in self.alfa],
                "ranura_tramo": [int(x) for x in self.ranura],
                "version_ranura": list(self.version),
                "archivo_ranura": list(self.archivo),
                "sha256_ranura": list(self.sha256),
                "norma_ranura": list(self.norma),
                "rango_ranura": list(self.rango)}
