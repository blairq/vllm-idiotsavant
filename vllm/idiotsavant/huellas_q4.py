"""VLLM_Q4_DIAG_HUELLAS=1 (carpeta en Q4_DIAG_HUELLAS_DIR): una huella entera por paso
de puntos del tronco y del borrador, para decir en que paso y punto se separan dos
arranques (diagnostico del borrador que no propone lo mismo entre arranques;
DECISIONES fila 53). La carpeta va fuera de VLLM_*: cambia con cada corrida y asi no
entra en la clave de torch.compile; la llave en 1 si entra, como toda VLLM_Q4_*.

Huella de un tensor: sus bytes vistos como palabras enteras (int8/16/32/64 segun el
ancho del elemento), llevadas a int64, y dos sumas en int64:

* ``s1`` = suma de las palabras (con signo);
* ``s2`` = suma, mod P, de ``(palabra mod P) * indice mod P``, P = 2**31 - 1, que
  cambia si dos palabras distintas se cambian de lugar.

Solo operaciones enteras de torch: la suma entera da lo mismo en cualquier orden (no
hay redondeo; s1 puede dar la vuelta en 2**64, igual en los dos arranques) y s2 no da
la vuelta (el producto de dos numeros < P es < 2**62 y, tras el ultimo mod P, cada
termino es < 2**31; con a lo sumo ``_TOPE`` = 2**31 terminos la suma es < 2**62). No
hay kernel propio ni PTX.

Cada punto tiene en la placa un anillo [PASOS, 4] int64 (s1, s2, palabras, reloj) y
un contador int64; ``anotar`` escribe la fila ``contador % PASOS`` con
``index_copy_`` y suma 1 al contador, en el stream actual y sin pasar por el host,
asi que queda grabado tal cual en un grafo de CUDA. ``reloj`` es un contador en la
placa que ``paso`` (al final de ``propose`` del borrador, fuera de todo grafo) sube en
1: todo lo anotado en un paso del motor lleva el mismo reloj, se grabe o no en un
grafo. Los anillos se crean fuera de una captura (el primer paso es sin grafo); si
una captura pide un punto sin anillo, error.

El volcado: cada ``CADA`` pasos ``paso`` copia contadores y anillos a memoria fijada
en un stream aparte que espera al actual (el host no espera); en una llamada
siguiente, si esa copia termino (``query``, sin esperar), escribe ``DIR/rango<R>.pt``
con las filas validas de cada punto. Lo anotado despues de la ultima copia no llega
al archivo.
"""

from __future__ import annotations

import os
import pathlib

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

P = 2**31 - 1
PASOS = 16384
CADA = 128
# s2: cada termino es < P (por el ultimo mod P), asi que la suma de n terminos es
# < n * 2**31; con n <= 2**31 queda < 2**62. Un tensor de mas palabras: error.
_TOPE = 2**31
_PALABRA = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

# En el orden de un paso del motor: el tronco verifica (lm_head), muestrea, pasa
# estado al borrador, el borrador corre (lm_head) y propone.
PUNTOS = (
    ("tronco.lm_xq", "tronco.lm_sx", "tronco.lm_logits",
     "tronco.num_muestreados", "tronco.muestreado", "tronco.rechazados",
     "tronco.hidden")
    + tuple(f"tronco.tap{i}" for i in range(8))
    + ("borrador.estado", "borrador.cabeza_in", "borrador.lm_xq", "borrador.lm_sx",
       "borrador.lm_logits", "borrador.candidatos", "borrador.candidatos_val",
       "borrador.propuestos")
)

# Puntos por capa del tronco (VLLM_Q4_DIAG_HUELLAS_CAPAS=1): los declara
# ``volcado_capas_q4.preparar`` al construir cada capa, para que sus anillos se creen
# antes de cualquier captura. Van antes que ``PUNTOS`` en el paso (el tronco corre
# antes que su lm_head).
ETAPAS_CAPA = ("entrada", "ple", "lect_att", "gdn_juntas", "gdn_nucleo", "gdn_q8",
               "gdn_esc8", "gdn_sal", "qsa_ids", "att_pre", "att", "lect_moe", "moe")
_declarados: list[str] = []
# Puntos de estado (``estado_tronco``): fuera de todo grafo, al final del paso.
ESTADO = ("estado.", "relleno.")

_anillos: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_relojes: dict[int, torch.Tensor] = {}
_estado: dict = {"pasos": 0, "copia": None, "visto": False, "stream": None}
# Quien llama al lm_head: lo pone ``como_borrador`` (vale tambien en la captura).
_quien = ["tronco"]


CARPETA = "Q4_DIAG_HUELLAS_DIR"
VENTANA = "Q4_DIAG_HUELLAS_VENTANA"
# Q4_DIAG_HUELLAS_FILAS=N: los puntos por fila del tronco (``por_fila``: por capa,
# lm_head, hidden y taps) solo con sus N primeras filas (con un
# pedido de 8 filas, la cadena de un arbol con 8 - N hojas: compara la cadena de un
# arbol con la de una cadena entera, que solo coinciden en esas filas). Leida una vez.
FILAS = int(os.environ.get("Q4_DIAG_HUELLAS_FILAS", "0") or 0)
# Q4_DIAG_HUELLAS_PARES=1 (``--diag-pares``, con ``--arbol-espejo``): en cada punto
# por capa, cada fila hoja contra su nodo gemelo del mismo paso (la fila de la cadena
# de su profundidad; con la forma [0, 1] completa, 6 contra 1 y 7 contra 2, pero la
# forma cambia con la base), en la placa y sin sincronizar: por punto, [pasos con
# diferencia, elementos distintos]. Los pares y la marca del paso los pone el runner
# con ``fijar_pares`` antes del forward (sin hojas no cuenta). Leida una vez.
PARES = os.environ.get("Q4_DIAG_HUELLAS_PARES", "0") == "1"
NPARES = 2
_pares: dict[tuple[int, str], torch.Tensor] = {}
_pares_flag: dict[int, torch.Tensor] = {}
_pares_idx: dict[int, torch.Tensor] = {}   # [NPARES, 2] (hoja, gemelo); (0, 0) vacio


def fijar_pares(d: torch.device, pares: list[tuple[int, int]]) -> None:
    """Desde el runner, antes del forward del paso: los pares (hoja, gemelo) del
    pedido 0; sin pares el paso no cuenta."""
    if d.index not in _pares_flag:
        return
    p = (list(pares) + [(0, 0)] * NPARES)[:NPARES]
    _pares_idx[d.index].copy_(torch.tensor(p, dtype=torch.int64))
    _pares_flag[d.index].fill_(1 if pares else 0)


def fijar_pares_de(d: torch.device, pares: torch.Tensor, flag: torch.Tensor) -> None:
    """Lo mismo con los pares [NPARES, 2] y la bandera ya en la placa (la forma
    elegida por SK-101, que la CPU no conoce)."""
    if d.index not in _pares_flag:
        return
    _pares_idx[d.index].copy_(pares)
    _pares_flag[d.index].copy_(flag)


def _distintos(punto: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if punto.endswith(".qsa_ids"):
        # como conjunto: los de ``a`` que no estan en ``b``, descontando uno (la
        # ranura propia: base + L en la hoja, base + d en el nodo)
        fuera = ~(a.reshape(-1, 1) == b.reshape(1, -1)).any(1)
        return torch.clamp(fuera.sum() - 1, min=0)
    return (palabras(a) != palabras(b)).sum()


def _contar_pares(punto: str, t: torch.Tensor) -> None:
    clave = (t.device.index, punto)
    if clave not in _pares or t.shape[0] < 8:
        return
    idx = _pares_idx[t.device.index]
    a, b = t[idx[:, 0]], t[idx[:, 1]]
    n = sum(_distintos(punto, a[k], b[k]) for k in range(NPARES))
    f = _pares_flag[t.device.index]
    c = _pares[clave]
    c[0] += (n > 0).long() * f
    c[1] += n * f


def leer_pares(d: torch.device) -> dict[str, tuple[int, int]]:
    """{punto: (pasos con diferencia, elementos distintos)} (sincroniza)."""
    return {p: tuple(int(x) for x in c.tolist())
            for (i, p), c in _pares.items() if i == d.index}


def por_fila(punto: str) -> bool:
    """Los puntos del tronco con una fila por token del paso (los que corta
    ``Q4_DIAG_HUELLAS_FILAS``); los de una fila por pedido no se cortan."""
    return punto.startswith(("tronco.capa", "tronco.tap")) or punto in (
        "tronco.lm_xq", "tronco.lm_sx", "tronco.lm_logits", "tronco.hidden")


def punto_capa(capa: int, etapa: str) -> str:
    if etapa not in ETAPAS_CAPA:
        raise KeyError(f"etapa de huella desconocida: {etapa}")
    return f"tronco.capa{capa:02d}.{etapa}"


def declarar(punto: str) -> None:
    """Un punto por capa que se anotara dentro del tronco compilado (su anillo se
    crea con los de ``PUNTOS``, fuera de una captura)."""
    if not punto.startswith("tronco.capa"):
        raise KeyError(f"solo se declaran puntos por capa: {punto}")
    if punto not in _declarados:
        _declarados.append(punto)


def orden(p: str) -> tuple:
    """Orden de un punto dentro de un paso: capas (por capa y etapa), los de
    ``PUNTOS``, y el estado al final (por nombre)."""
    m = p.startswith("tronco.capa") and p.split(".")
    if m:
        return (0, int(m[1][4:]), ETAPAS_CAPA.index(m[2]), "")
    if p in PUNTOS:
        return (1, PUNTOS.index(p), 0, "")
    if p.startswith(ESTADO):
        return (2, 0, 0, p)
    raise KeyError(f"punto de huella desconocido: {p}")


def ordenados(*volcados: dict) -> list[str]:
    return sorted(set().union(*volcados), key=orden)


def ventana() -> tuple[int, int] | None:
    """Los pasos ``A-B`` (inclusive) de ``Q4_DIAG_HUELLAS_VENTANA`` en los que se
    anota el estado (``estado_tronco``); sin la variable, ninguno."""
    v = os.environ.get(VENTANA, "").strip()
    if not v:
        return None
    a, sep, b = v.partition("-")
    if not sep or not a.isdigit() or not b.isdigit() or int(a) > int(b):
        raise ValueError(f"{VENTANA}={v!r}: se espera A-B con A <= B")
    return int(a), int(b)


def carpeta() -> str:
    """La carpeta de las huellas con VLLM_Q4_DIAG_HUELLAS=1 (vacia si esta apagada).
    Prendida sin ``Q4_DIAG_HUELLAS_DIR``: error, no se anota a ciegas."""
    import vllm.envs as envs

    if not envs.VLLM_Q4_DIAG_HUELLAS:
        return ""
    d = os.environ.get(CARPETA, "")
    if not d:
        raise RuntimeError(f"VLLM_Q4_DIAG_HUELLAS=1 sin {CARPETA}")
    return d


def palabras(t: torch.Tensor) -> torch.Tensor:
    """Los bytes de ``t`` como palabras enteras (con signo, del ancho del elemento),
    en orden de memoria; es una vista si ``t`` es contigua."""
    t = t.detach().contiguous().reshape(-1)
    if t.dtype == torch.bool:
        t = t.view(torch.uint8)
    return t.view(_PALABRA[t.element_size()])


# Palabras por tramo: la cuenta en int64 de un prefill largo (taps de 34k filas) no
# pide de una vez memoria de mas en la placa (~3 x 8 B por palabra del tramo).
TRAMO = 2**21


def huella(t: torch.Tensor) -> torch.Tensor:
    """[s1, s2, palabras] int64 en el dispositivo de ``t``. Por tramos de ``TRAMO``
    palabras: la suma entera no depende de como se parta."""
    w = palabras(t)
    n = w.numel()
    if n > _TOPE:
        raise ValueError(f"huella de {n} palabras: el tope es {_TOPE}")
    s1 = torch.zeros((), dtype=torch.int64, device=w.device)
    s2 = torch.zeros((), dtype=torch.int64, device=w.device)
    for a in range(0, n, TRAMO):
        x = w[a:a + TRAMO].to(torch.int64)
        i = torch.arange(a, a + x.numel(), device=w.device, dtype=torch.int64)
        s1 = s1 + x.sum()
        s2 = (s2 + (torch.remainder(x, P) * i % P).sum()) % P
    return torch.stack([s1, s2, torch.full_like(s1, n)])


def _preparar(d: torch.device) -> None:
    if d.index not in _relojes:
        _relojes[d.index] = torch.zeros(1, dtype=torch.int64, device=d)
    if PARES and d.index not in _pares_flag:
        _pares_flag[d.index] = torch.zeros((), dtype=torch.int64, device=d)
        _pares_idx[d.index] = torch.zeros((NPARES, 2), dtype=torch.int64, device=d)
    for p in PUNTOS + tuple(_declarados):
        _crear(d, p)


def _crear(d: torch.device, p: str) -> None:
    if (d.index, p) not in _anillos:
        _anillos[(d.index, p)] = (
            torch.zeros((PASOS, 4), dtype=torch.int64, device=d),
            torch.zeros(1, dtype=torch.int64, device=d),
        )
        if PARES and p.startswith("tronco.capa"):
            _pares[(d.index, p)] = torch.zeros(2, dtype=torch.int64, device=d)


def anotar(punto: str, t: torch.Tensor) -> None:
    """Escribe la huella de ``t`` en el anillo de ``punto`` (sin pasar por el host)."""
    if not carpeta():
        return
    if punto not in PUNTOS and punto not in _declarados and not punto.startswith(
            ESTADO):
        raise KeyError(f"punto de huella desconocido: {punto}")
    if (t.device.index, punto) not in _anillos:
        if t.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"huellas: {punto} sin anillo dentro de una captura")
        _preparar(t.device)
        _crear(t.device, punto)
    anillo, contador = _anillos[(t.device.index, punto)]
    if PARES and punto.startswith("tronco.capa"):
        _contar_pares(punto, t)
    if FILAS and por_fila(punto) and t.shape[0] > FILAS:
        t = t[:FILAS]
    fila = torch.cat([huella(t), _relojes[t.device.index]])
    anillo.index_copy_(0, torch.remainder(contador, PASOS), fila.view(1, 4))
    contador.add_(1)
    if t.is_cuda:
        anunciar()


class como_borrador:
    """Dentro: los puntos ``lm_*`` del lm_head son del borrador."""

    def __enter__(self):
        _quien.append("borrador")

    def __exit__(self, *exc):
        _quien.pop()


def quien() -> str:
    return _quien[-1]


def _escribir(copia: dict, ruta: pathlib.Path) -> None:
    salida = {}
    for p, (anillo, contador) in copia.items():
        n = int(contador[0])
        if n == 0:
            continue
        desde = max(0, n - PASOS)
        orden = torch.arange(desde, n) % PASOS
        salida[p] = {"total": n, "desde": desde, "filas": anillo[orden].clone()}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    torch.save({"puntos": salida, "pasos": PASOS}, tmp)
    os.replace(tmp, ruta)


def paso(rango: int) -> None:
    """Al final de cada paso, fuera del grafo: sube el reloj; copia y escribe cada
    ``CADA`` pasos."""
    if not carpeta():
        return
    d = torch.cuda.current_device()
    if d not in _relojes:
        _preparar(torch.device("cuda", d))
    _relojes[d].add_(1)
    _estado["pasos"] += 1
    pendiente = _estado["copia"]
    if pendiente is not None and pendiente[0].query():
        _escribir(pendiente[1], pathlib.Path(carpeta()) / f"rango{rango}.pt")
        _estado["copia"] = pendiente = None
    if pendiente is not None or _estado["pasos"] % CADA:
        return
    if _estado["stream"] is None:
        _estado["stream"] = torch.cuda.Stream()
    stream = _estado["stream"]
    stream.wait_stream(torch.cuda.current_stream())
    copia = {}
    with torch.cuda.stream(stream):
        for (dev, p), (anillo, contador) in _anillos.items():
            if dev != d:
                continue
            c = torch.empty(contador.shape, dtype=torch.int64).pin_memory()
            a = torch.empty(anillo.shape, dtype=torch.int64).pin_memory()
            c.copy_(contador, non_blocking=True)
            a.copy_(anillo, non_blocking=True)
            copia[p] = (a, c)
    evento = torch.cuda.Event()
    evento.record(stream)
    _estado["copia"] = (evento, copia)


def leer(ruta: pathlib.Path) -> dict:
    """{punto: {"total", "desde", "filas" [n, 4]}} de un ``rango<R>.pt``."""
    return torch.load(ruta, weights_only=True)["puntos"]


def comparar(a: dict, b: dict) -> tuple[tuple[int, str] | None, str]:
    """((reloj, punto), texto) de la primera diferencia entre dos volcados del mismo
    rango: el menor reloj (paso del motor) con una fila distinta y, en ese paso, el
    primer punto segun ``orden``. (None, texto) si en lo comun son iguales. Las
    filas se aparean por su numero de anotacion en cada punto."""
    primero: tuple[int, tuple, str] | None = None
    iguales = {}
    for p in ordenados(a, b):
        k = orden(p)
        if (p in a) != (p in b):
            cand = (0, k, p, ": el punto esta en un solo volcado")
        else:
            fa, fb = a[p], b[p]
            desde = max(fa["desde"], fb["desde"])
            hasta = min(fa["total"], fb["total"])
            xa = fa["filas"][desde - fa["desde"]:hasta - fa["desde"]]
            xb = fb["filas"][desde - fb["desde"]:hasta - fb["desde"]]
            distintos = (xa != xb).any(dim=1).nonzero().flatten()
            if not len(distintos):
                iguales[p] = hasta - desde
                continue
            j = int(distintos[0])
            ra, rb = xa[j].tolist(), xb[j].tolist()
            cand = (min(ra[3], rb[3]), k, p,
                    f", anotacion {desde + j}: {ra} contra {rb} "
                    "(s1, s2, palabras, reloj)")
        if primero is None or cand[:2] < primero[:2]:
            primero = cand
    if primero is None:
        return None, f"iguales en lo comun ({iguales})"
    reloj, _, p, detalle = primero
    return (reloj, p), f"primera diferencia en el paso {reloj}, {p}{detalle}"


def anunciar() -> None:
    """Una linea por proceso, al cargar el borrador (la busca la fila ``llave diag
    huellas``): el dispositivo y la carpeta."""
    if not carpeta() or _estado["visto"]:
        return
    _estado["visto"] = True
    log.info("[Q4 DIAG HUELLAS] dispositivo cuda:%d: huellas por paso en %s",
             torch.cuda.current_device(), carpeta())
    if _declarados:
        log.info("[Q4 DIAG HUELLAS CAPAS] dispositivo cuda:%d: %d puntos por capa",
                 torch.cuda.current_device(), len(_declarados))


# ------------------------------------------------------------------ ganchos
# Cada tensor es su propio punto: ``huella`` lo aplana, asi que ninguna forma importa
# (ni filas vacias). Los llaman el lm_head int8 y los proponentes de DFlash/DFlash2.


def lm_head(xq: torch.Tensor, sx: torch.Tensor, y: torch.Tensor) -> None:
    if not carpeta():
        return
    q = quien()
    anotar(f"{q}.lm_xq", xq)
    anotar(f"{q}.lm_sx", sx)
    anotar(f"{q}.lm_logits", y)


def entrada_borrador(estado: torch.Tensor, last_hidden_states: torch.Tensor,
                     aux_hidden_states, num_sampled: torch.Tensor,
                     num_rejected: torch.Tensor, last_sampled: torch.Tensor,
                     num_reqs: int, num_target_tokens: int) -> None:
    """Lo que el borrador recibe del tronco en este paso (``propose``, despues de
    combinar los taps): ``estado`` es ``spec.hidden_states``."""
    if not carpeta():
        return
    anotar("tronco.num_muestreados", num_sampled[:num_reqs])
    anotar("tronco.muestreado", last_sampled[:num_reqs])
    anotar("tronco.rechazados", num_rejected[:num_reqs])
    anotar("tronco.hidden", last_hidden_states[:num_target_tokens])
    if aux_hidden_states is None:
        taps = []
    elif isinstance(aux_hidden_states, torch.Tensor):
        taps = [aux_hidden_states]
    else:
        taps = list(aux_hidden_states)
    for i, tap in enumerate(taps):
        anotar(f"tronco.tap{i}", tap[:num_target_tokens])
    anotar("borrador.estado", estado[:num_target_tokens])


def cabeza_borrador(entrada: torch.Tensor, ids: torch.Tensor,
                    valores: torch.Tensor) -> None:
    if not carpeta():
        return
    anotar("borrador.cabeza_in", entrada)
    anotar("borrador.candidatos", ids)
    anotar("borrador.candidatos_val", valores)


# ------------------------------------------------------------------ estado del tronco
# Al final de ``propose`` (fuera de todo grafo), lo que el paso deja para el siguiente
# y que ningun punto de arriba ve: el KV de cada capa de atencion de las peticiones
# del lote (por tabla de bloques, hasta la longitud valida) y, aparte, el relleno del
# ultimo bloque (posiciones >= longitud valida: filas rechazadas y lo que haya de
# antes); el estado de cada capa con MambaSpec (GDN, conv, PLE) en las ranuras de la
# peticion. Forma de cada cache: (bloques, cabezas, tokens, bytes) logica
# (``compute_layer_kv_cache_shape_bytes``); la primera llamada la comprueba y, si no
# es esa, error (no se anota a ciegas). ``estado.seq_len`` (longitud valida) va en
# todos los pasos y lo demas en la ventana (``Q4_DIAG_HUELLAS_VENTANA``; sin ella,
# nada): sincroniza con el host para saber cuantos bloques mirar.


def _tensores(x) -> list[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, list | tuple):
        return [t for y in x for t in _tensores(y)]
    raise TypeError(f"huellas: cache de tipo {type(x).__name__}")


def _plan(capas: dict, kv_cache_config, block_tables) -> list[tuple]:
    """[(gid, mamba, entera, nombre, tensores, kbs, nesp)] comprobando las formas."""
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MambaSpec,
        UniformTypeKVCacheSpecs,
    )

    plan = []
    for gid, g in enumerate(kv_cache_config.kv_cache_groups):
        spec = g.kv_cache_spec
        # un grupo de capas del mismo tipo viene envuelto: el tipo es el de adentro
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.first_spec
        _estado.setdefault("tipos", {})
        _estado["tipos"][type(spec).__name__] = (
            _estado["tipos"].get(type(spec).__name__, 0) + len(g.layer_names))
        kbs = int(block_tables.kernel_block_sizes[gid])
        nkb = kv_cache_config.num_blocks * (spec.block_size // kbs)
        mamba = isinstance(spec, MambaSpec)
        if mamba and spec.mamba_cache_mode != "none":
            raise NotImplementedError(
                f"huellas: estado con mamba_cache_mode={spec.mamba_cache_mode}")
        entera = not mamba and not isinstance(spec, FullAttentionSpec)
        for nombre in g.layer_names:
            if nombre not in capas or not hasattr(capas[nombre], "kv_cache"):
                raise RuntimeError(f"huellas: la capa {nombre} no tiene kv_cache")
            ts = _tensores(capas[nombre].kv_cache)
            for i, t in enumerate(ts):
                if t.shape[0] != nkb:
                    raise RuntimeError(
                        f"huellas: {nombre}[{i}] forma {tuple(t.shape)}: se esperaban "
                        f"{nkb} bloques en la dimension 0")
                if not mamba and not entera and (t.dim() < 3 or t.shape[2] != kbs):
                    raise RuntimeError(
                        f"huellas: {nombre}[{i}] forma {tuple(t.shape)}: se esperaban "
                        f"{kbs} tokens en la dimension 2 (bloques, cabezas, "
                        "tokens, ...)")
            plan.append((gid, mamba, entera, nombre, ts, kbs,
                         getattr(spec, "num_speculative_blocks", 0)))
    return plan


def estado_tronco(capas: dict, kv_cache_config, block_tables, seq_lens: torch.Tensor,
                  num_rejected: torch.Tensor, num_reqs: int) -> None:
    """Huellas del estado que deja el paso (ver arriba). ``capas`` es el
    ``static_forward_context`` (nombre de capa -> modulo con ``kv_cache``)."""
    if not carpeta() or num_reqs == 0:
        return
    v = ventana()
    if v is None:
        return
    largo = (seq_lens[:num_reqs].to(torch.int64)
             - num_rejected[:num_reqs].to(torch.int64))
    anotar("estado.seq_len", largo)
    if "plan" not in _estado:
        _estado["plan"] = _plan(capas, kv_cache_config, block_tables)
    paso_actual = _estado["pasos"]
    if not v[0] <= paso_actual <= v[1]:
        return
    if not _estado.get("estado_visto"):
        _estado["estado_visto"] = True
        plan = _estado["plan"]
        # el dispositivo de los datos ("cuda:N" en la placa), sin llamar a CUDA
        log.info("[Q4 DIAG HUELLAS ESTADO] dispositivo %s paso %d: %d capas de "
                 "atencion y %d de estado (mamba), ventana %d-%d (tipos de cache: %s)",
                 largo.device, paso_actual,
                 sum(not m for _, m, *_ in plan), sum(m for _, m, *_ in plan), *v,
                 _estado.get("tipos"))
    for r, n in enumerate(largo.tolist()):
        for gid, mamba, entera, nombre, ts, kbs, nesp in _estado["plan"]:
            tabla = block_tables.input_block_tables[gid][r]
            nb = 1 + nesp if mamba else -(-n // kbs)
            if nb == 0:
                continue
            ids = tabla[:nb].to(torch.int64)
            for i, t in enumerate(ts):
                x = t.index_select(0, ids)
                if mamba or entera:
                    anotar(f"estado.{nombre}.{i}{'.entero' if entera else ''}", x)
                    continue
                resto = n - (nb - 1) * kbs
                anotar(f"estado.{nombre}.{i}", torch.cat(
                    [x[:-1].reshape(-1), x[-1][:, :resto].reshape(-1)]))
                anotar(f"relleno.{nombre}.{i}", x[-1][:, resto:])
