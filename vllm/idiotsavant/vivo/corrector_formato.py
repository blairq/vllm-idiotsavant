# SPDX-License-Identifier: Apache-2.0
"""Formato compartido de la capa correctora en vivo del borrador (DFlash2-plus):
la fuente unica de las senales, de la normalizacion, del archivo de pesos y de los
fragmentos de la captura liviana. Lo importan el engine (``corrector.py``) y el
entrenador en vivo (``tools/idiotsavant/qwen4/vivo/``). Solo numpy y safetensors.

La capa, en el envoltorio del Qwen4 antes del recorrido (dentro del grafo):

    s'[j, prev, k] = pares[j, prev, k] + tau_j * T * clip(g(z), -G, G)
    g(z) = w2 . relu(W1 z + b1) + b2,  z = [x (D), tramo uno-caliente (3), j (P)]

``pares`` es la matriz del selector [P, 16, 16] con el empujon de la lista ya
sumado en la cabeza; g va ANTES de las penalizaciones, los filtros y tau (que
siguen en el recorrido). En j = 0 solo la fila del ancla (prev = 0) cuenta.
Con ``w2`` y ``b2`` en cero, g = 0 y el borrador es el de siempre (bit a bit).

Senales ``x`` por (j, prev, k), en el orden de ``SENALES_VIVO``. Notacion:
``s_sin = pares[j, prev, :] - w`` (w: el empujon de la lista de cada candidato en
j), ``q = softmax_16(s_sin / (tau_j T))`` (T = 1 si T = 0), sin penalizaciones ni
filtros. Para j >= 1 el contexto mas alla de ``prev`` sale del camino de mayor
puntaje (``CAMINO``).
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

K = 16                 # candidatos por posicion
P = 7                  # posiciones del borrador (7 tokens por paso)
NT = 3                 # tramos: pensamiento, respuesta, herramienta
OCULTA = 16            # unidades de la capa oculta por defecto (las de cero())
OCULTA_MAX = 256       # tope del arranque (VLLM_Q4_VIVO_CORRECTOR_OCULTA, 64 por
                       # defecto): una capa de oculta <= la del arranque entra en
                       # una ranura rellenada con ceros (w2 = 0 no aporta)
LARGO_MAX = 8          # largo de coincidencia: tope

SENALES_VIVO = (
    # base (la lista del pedido y la q del borrador sin empujon)
    "lq_sin",       # 0
    "en_lista",     # 1
    "veces",        # 2
    "lejania",      # 3
    "qwen",         # 4
    "suc",          # 5
    "lista_lq",     # 6
    "lista_masa",   # 7
    "lista_lmasa",  # 8
    # termino de par del selector
    "par",          # 9
    # coincidencia con todo lo emitido en el pedido
    "largo",        # 10
    "veces_par",    # 11
    # la posicion siguiente si se elige k
    "sig_qmax",     # 12
    "sig_ent",      # 13
    "sig_lse",      # 14
    "sig_n",        # 15
    "sig_pri",      # 16
    "sig_pri2",     # 17
    "sig_hay",      # 18
)
D = len(SENALES_VIVO)          # 19
ENTRADA = D + NT + P           # 29: [x, tramo uno-caliente, j uno-caliente]

NORMALIZACION = {
    "lq_sin": "max(log q_k, -30) / 10",
    "en_lista": "1 si k esta en la lista del pedido (la de su tramo o la compartida)",
    "veces": "log2(1 + veces) / 4 * en_lista; veces: apariciones desde que entro",
    "lejania": "log2(1 + d) / 11 * en_lista; d = tokens desde su ultima aparicion "
               "al ancla",
    "qwen": "marca de correccion * en_lista: la ultima vez salio en la posicion del "
            "rechazo (la emitio el Qwen4 en lugar de la propuesta; la bonificacion "
            "no cuenta)",
    "suc": "1 si k esta entre los sucesores guardados de prev (tabla de pares)",
    "lista_lq": "en_lista * lq_sin",
    "lista_masa": "en_lista * masa; masa = sum_k q_k * en_lista_k",
    "lista_lmasa": "en_lista * max(log(masa), -10) / 10",
    "par": "(pares[j, prev, k] - unario[j, k]) / 10 (en j = 0, el del ancla)",
    "largo": "L / 8: el mayor n <= 8 tal que los n tokens anteriores seguidos de k "
             "ya aparecieron en todo lo emitido del pedido (contexto: CAMINO)",
    "veces_par": "log(1 + veces que se vio (anterior, k)) / 5",
    "sig_qmax": "max de q' = softmax_16(pares[j + 1, k, :] / (tau_{j+1} T)); 0 si "
                "j = P - 1",
    "sig_ent": "entropia de q' / log 16; 0 si j = P - 1",
    "sig_lse": "clip(lse_k - media_k' lse_k', -30, 30) / 10, lse de "
               "pares[j + 1, k, :] / (tau_{j+1} T); 0 si j = P - 1",
    "sig_n": "cuantos de los 16 de la fila pares[j + 1, k, :] ya vinieron despues de "
             "k / 16",
    "sig_pri": "1 si el primero de esa fila ya vino despues de k",
    "sig_pri2": "1 si el primero de esa fila ya vino despues de (anterior, k)",
    "sig_hay": "1 si hay posicion siguiente (j < P - 1)",
}

CAMINO = ("j >= 1: la fila (j, prev = p) es exacta en p; lo anterior a p es el camino "
          "de mayor puntaje c*_i = argmax_k pares[i, c*_{i-1}, k] desde la fila del "
          "ancla (c*_{-1}: fila 0), sin penalizaciones: contexto = ultimos tokens "
          "emitidos + c*_0 .. c*_{j-2} + cand[j - 1, p]")

# --- pesos ---------------------------------------------------------------------------
def formas(oculta: int) -> dict[str, tuple[int, ...]]:
    """Formas de los pesos de una capa con ``oculta`` unidades."""
    return {"W1": (oculta, ENTRADA), "b1": (oculta,), "w2": (oculta,), "b2": (1,)}


PESOS = formas(OCULTA)      # nombres y formas por defecto
PESOS_MAX_BYTES = 256 << 10


def entrada(x: np.ndarray, tramo: np.ndarray, j: np.ndarray) -> np.ndarray:
    """z [..., ENTRADA] de las senales ``x`` [..., D], el tramo y la posicion
    (enteros con la forma de ``x[..., 0]``)."""
    x = np.asarray(x, np.float32)
    t = np.eye(NT, dtype=np.float32)[np.asarray(tramo, np.int64)]
    p = np.eye(P, dtype=np.float32)[np.asarray(j, np.int64)]
    return np.concatenate([x, t, p], -1)


def g(pesos: dict[str, np.ndarray], z: np.ndarray) -> np.ndarray:
    """Referencia de g (float32): ``z`` [..., ENTRADA] -> [...]; sin recorte."""
    h = np.maximum(z.astype(np.float32) @ pesos["W1"].T + pesos["b1"], 0.0)
    return h @ pesos["w2"] + pesos["b2"][0]


def cero(semilla: int = 0, escala: float = 0.1,
         oculta: int = OCULTA) -> dict[str, np.ndarray]:
    """Pesos iniciales: la ultima capa en cero (g = 0, el borrador de siempre) y la
    primera al azar chica (para que el entrenamiento pueda moverla)."""
    r = np.random.default_rng(semilla)
    f = formas(oculta)
    return {"W1": (r.standard_normal(f["W1"]) * escala / np.sqrt(ENTRADA))
            .astype(np.float32),
            "b1": np.zeros(f["b1"], np.float32),
            "w2": np.zeros(f["w2"], np.float32),
            "b2": np.zeros(f["b2"], np.float32)}


def oculta_de(pesos: dict[str, np.ndarray]) -> int:
    return int(np.asarray(pesos["W1"]).shape[0])


def metadatos(version: int, oculta: int = OCULTA) -> dict[str, str]:
    return {"senales": ",".join(SENALES_VIVO), "contexto": f"tramo{NT},j{P}",
            "P": str(P), "oculta": str(int(oculta)), "version": str(int(version))}


def escribir_pesos(ruta: str | pathlib.Path, pesos: dict[str, np.ndarray],
                   version: int) -> str:
    """Escribe el safetensors (float32, con los metadatos) y devuelve su sha256.
    Se escribe a un temporal y se renombra (el engine nunca lee uno a medias)."""
    from safetensors.numpy import save

    validar_pesos(pesos)
    datos = save({k: np.ascontiguousarray(pesos[k], np.float32) for k in PESOS},
                 metadata=metadatos(version, oculta_de(pesos)))
    ruta = pathlib.Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_bytes(datos)
    tmp.replace(ruta)
    return hashlib.sha256(datos).hexdigest()


def validar_pesos(pesos: dict[str, np.ndarray],
                  oculta_max: int = OCULTA_MAX) -> int:
    """Claves, formas (oculta de 1 a ``oculta_max``) y valores finitos; devuelve la
    oculta."""
    if set(pesos) != set(PESOS):
        raise ValueError(f"pesos: claves {sorted(pesos)}; van {sorted(PESOS)}")
    w1 = np.asarray(pesos["W1"])
    if w1.ndim != 2:
        raise ValueError(f"pesos: W1 {w1.shape}; va (oculta, {ENTRADA})")
    h = int(w1.shape[0])
    if not 1 <= h <= oculta_max:
        raise ValueError(f"pesos: oculta {h}; va de 1 a {oculta_max}")
    for k, forma in formas(h).items():
        a = np.asarray(pesos[k])
        if a.shape != forma:
            raise ValueError(f"pesos: {k} {a.shape}; va {forma}")
        if not np.isfinite(a).all():
            raise ValueError(f"pesos: {k} con valores no finitos")
    return h


def leer_pesos(datos: bytes, oculta_max: int = OCULTA_MAX) -> dict:
    """De los bytes de un safetensors: ``{"pesos": {..float32..}, "version",
    "oculta", "sha256"}``; ``ValueError`` con el motivo si no sirve (claves, formas,
    tipo, oculta > ``oculta_max``, metadatos distintos de ``metadatos``, valores no
    finitos)."""
    from safetensors.numpy import load

    if not 0 < len(datos) <= PESOS_MAX_BYTES:
        raise ValueError(f"pesos: {len(datos)} bytes (de 1 a {PESOS_MAX_BYTES})")
    try:
        t = load(datos)
        n = int.from_bytes(datos[:8], "little")
        meta = json.loads(datos[8:8 + n]).get("__metadata__") or {}
    except Exception as e:  # noqa: BLE001 - el motivo va en el rechazo
        raise ValueError(f"pesos: no es un safetensors legible ({type(e).__name__}: "
                         f"{e})") from None
    for k in PESOS:
        if k in t and t[k].dtype != np.float32:
            raise ValueError(f"pesos: {k} en {t[k].dtype}; va float32")
    h = validar_pesos(t, oculta_max)
    try:
        version = int(meta.get("version", ""))
    except ValueError:
        raise ValueError("pesos: metadato version ausente o no entero") from None
    esperado = metadatos(version, h)
    for k, v in esperado.items():
        if meta.get(k) != v:
            raise ValueError(f"pesos: metadato {k} {meta.get(k)!r}; va {v!r}")
    return {"pesos": {k: np.asarray(t[k], np.float32) for k in PESOS},
            "version": version, "oculta": h,
            "sha256": hashlib.sha256(datos).hexdigest()}


# --- captura liviana ------------------------------------------------------------------
# Una fila = una propuesta de un pedido unida con su verificacion (solo el rango 0).
META = np.dtype([
    ("t_ns", "<i8"), ("paso", "<i8"), ("pedido", "<i8"), ("tramo", "u1", (P,)),
    ("grupo", "u1"), ("ns", "u1"), ("temp", "<f4"), ("tau", "<f4", (P,)),
    ("ranura", "u1"), ("version", "<i4"), ("rep", "<f4"), ("frec", "<f4"),
    ("pres", "<f4"), ("min_p", "<f4"), ("minp_mult", "<f4", (P,)), ("top_k", "<i4"),
    ("top_p", "<f4"),
])
# {archivo: (forma de una fila, dtype)} de un fragmento (ademas de ``meta.npy``)
CAMPOS = {
    "cand": ((P, K), np.dtype("<i4")),        # candidatos
    "idx": ((P,), np.dtype("i1")),            # indice elegido en cada j
    "s": ((P, K), np.dtype("<f4")),           # pares de la fila recorrida, sin g
    "x": ((P, K, D), np.dtype("<f2")),        # senales servidas de esa fila
    "g": ((P, K), np.dtype("<f2")),           # g servida (ya recortada)
    "pen_cuenta": ((P, K), np.dtype("<i2")),  # conteos de las penalizaciones
    "pen_prompt": ((P, K), np.dtype("u1")),   # bit del prompt
    "lp": ((P, K), np.dtype("<f4")),          # log p del Qwen4 en cand (NaN: no)
    "emit": ((P + 1,), np.dtype("<i4")),      # emitidos (-1 de relleno)
}
FRAGMENTO_FILAS = 2000
DISCO_TOPE_GB = 20.0
PARCIAL = ".parcial"


def bytes_por_fila() -> int:
    return META.itemsize + sum(int(np.prod(f)) * d.itemsize for f, d in CAMPOS.values())


def fragmentos(raiz: str | pathlib.Path) -> list[pathlib.Path]:
    """Los fragmentos cerrados de una raiz (``NNNNNN/``, sin los ``.parcial``), del
    mas viejo al mas nuevo."""
    raiz = pathlib.Path(raiz)
    if not raiz.is_dir():
        return []
    return sorted(d for d in raiz.iterdir()
                  if d.is_dir() and d.name.isdigit() and (d / "meta.npy").exists())


def leer_fragmento(d: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Los arreglos de un fragmento cerrado (``meta`` y ``CAMPOS``), con las formas
    y tipos comprobados."""
    d = pathlib.Path(d)
    out = {"meta": np.load(d / "meta.npy")}
    if out["meta"].dtype != META:
        raise ValueError(f"{d}: meta.npy con otro dtype")
    n = len(out["meta"])
    for k, (forma, dt) in CAMPOS.items():
        a = np.load(d / f"{k}.npy")
        if a.shape != (n, *forma) or a.dtype != dt:
            raise ValueError(f"{d}: {k}.npy {a.shape} {a.dtype}; va {(n, *forma)} "
                             f"{dt}")
        out[k] = a
    return out


def escribir_fragmento(raiz: str | pathlib.Path, numero: int,
                       arreglos: dict[str, np.ndarray]) -> pathlib.Path:
    """Escribe un fragmento entero (``NNNNNN.parcial`` y se renombra al final)."""
    raiz = pathlib.Path(raiz)
    tmp = raiz / f"{numero:06d}{PARCIAL}"
    tmp.mkdir(parents=True, exist_ok=False)
    n = len(arreglos["meta"])
    if arreglos["meta"].dtype != META:
        raise ValueError("meta: otro dtype")
    np.save(tmp / "meta.npy", arreglos["meta"])
    for k, (forma, dt) in CAMPOS.items():
        a = np.ascontiguousarray(arreglos[k])
        if a.shape != (n, *forma) or a.dtype != dt:
            raise ValueError(f"{k}: {a.shape} {a.dtype}; va {(n, *forma)} {dt}")
        np.save(tmp / f"{k}.npy", a)
    fin = raiz / f"{numero:06d}"
    tmp.rename(fin)
    return fin


def _tam(d: pathlib.Path) -> int:
    return sum(f.stat().st_size for f in d.iterdir() if f.is_file())


def _borrar(d: pathlib.Path) -> None:
    for f in d.iterdir():
        f.unlink()
    d.rmdir()


def rotar(base: str | pathlib.Path, tope_gb: float = DISCO_TOPE_GB,
          en_curso: str | pathlib.Path | None = None) -> dict[str, int]:
    """Tope de disco de la captura liviana sobre ``base`` (una carpeta por arranque,
    ``base/<arranque>/NNNNNN``): borra los ``.parcial`` huerfanos (de arranques
    anteriores o caidas; ``en_curso``, el que se esta escribiendo, se respeta) y
    despues los fragmentos cerrados mas viejos (por fecha de cierre, de todos los
    arranques) hasta quedar bajo ``tope_gb``. Devuelve los borrados: ``fragmentos``,
    ``bytes``, ``parciales`` y ``bytes_parciales``."""
    base = pathlib.Path(base)
    out = {"fragmentos": 0, "bytes": 0, "parciales": 0, "bytes_parciales": 0}
    if not base.is_dir():
        return out
    actual = pathlib.Path(en_curso).resolve() if en_curso is not None else None
    cerrados = []
    for arr in sorted(d for d in base.iterdir() if d.is_dir()):
        for d in arr.iterdir():
            if not d.is_dir():
                continue
            if d.name.endswith(PARCIAL):
                if actual is not None and d.resolve() == actual:
                    continue
                t = _tam(d)
                _borrar(d)
                out["parciales"] += 1
                out["bytes_parciales"] += t
            elif d.name.isdigit() and (d / "meta.npy").exists():
                cerrados.append(((d / "meta.npy").stat().st_mtime, d))
    cerrados.sort()
    tams = [_tam(d) for _, d in cerrados]
    total, tope = sum(tams), int(tope_gb * (1 << 30))
    for (_, d), t in zip(cerrados, tams, strict=True):
        if total <= tope:
            break
        _borrar(d)
        total -= t
        out["fragmentos"] += 1
        out["bytes"] += t
    return out
