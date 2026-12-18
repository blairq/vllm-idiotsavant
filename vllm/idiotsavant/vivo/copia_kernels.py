# SPDX-License-Identifier: Apache-2.0
"""Kernels de los contadores de la copia (``copia.py``; la referencia en torch esta
alli). Fuera de los grafos, en todos los rangos, sin sincronizar.

* ``copia_cargar_kernel``: las ventanas de 8 tokens del prompt de una ranura (las
  que terminan en 7 .. ``n`` - 1) a su tabla: lugar = ``_lugar(_plegar(ventana))``,
  valor = la posicion final mas grande (``atomic_max``: la aparicion mas nueva).
* ``copia_paso_kernel``: un programa por fila verificada: revisa que ``todos[L0 -
  1]`` sea el ultimo token muestreado del paso anterior de la ranura (si no,
  ``desfases``), cierra las copias abiertas del anillo, busca la clave del paso
  (los 8 tokens antes de L0), arma la copia nueva (si los 8 tokens de la tabla son
  los mismos; si no, ``colisiones``), agrega las ventanas que terminan en lo ya
  conocido y deja en ``cont``/``lc`` la copia del paso que viene (desde el ancla
  nueva; la leian las senales ``copia`` y ``copia_hay`` de la version 5 de la
  capa; desde la 6, sin lector).
* ``copia_cerrar_kernel``: al quitar el pedido, cierra lo abierto con lo emitido
  hasta ahi (``cortadas``).

L0 es ``req_states.total_len`` de la ranura, leido antes de ``post_update`` (el
largo sin lo de este paso: donde ``post_update`` escribe lo muestreado). Los
tokens de antes de L0 se leen de ``todos`` (``req_states.all_token_ids``, UVA); los
del paso, de lo muestreado. Mezcla de 31 bits, sin desbordar int64:
``h = ((h ^ t) * FNV_P) & M31`` por token desde ``FNV_0``, y al final ``h ^= h >>
15; h = (h * MEZ) & M31; h ^= h >> 12``.
"""

from vllm.triton_utils import tl, triton

VENTANA = tl.constexpr(8)
ANILLO = tl.constexpr(8)
CAMPOS = tl.constexpr(6)  # q, p, lc, a, celda (tramo * 2 + origen), abierta
CEL = tl.constexpr(5)     # copias, m, a, m > a, ganancia
FNV_0 = tl.constexpr(0x2545F491)
FNV_P = tl.constexpr(16777619)
MEZ = tl.constexpr(0x2C1B3C6D)
M31 = tl.constexpr(0x7FFFFFFF)


@triton.jit
def _lugar(h, TAB: tl.constexpr):
    h = h ^ (h >> 15)
    h = (h * MEZ) & M31
    h = h ^ (h >> 12)
    return h & (TAB - 1)


@triton.jit
def _tok(fila, emit, t, L0):
    """El token de la posicion ``t``: de ``todos`` antes de ``L0``, del paso desde
    ``L0``."""
    viejo = t < L0
    a = tl.load(fila + t, mask=viejo, other=0)
    b = tl.load(emit + (t - L0), mask=~viejo, other=0)
    return tl.where(viejo, a, b).to(tl.int64)


@triton.jit
def _evaluar(fila, emit, q, p, lc, L0, disp, LMAX: tl.constexpr):
    """(m, cerrada) de la copia ``todos[p + 1 .. p + lc]`` contra lo emitido desde
    ``q``, conocido hasta ``disp``."""
    o = tl.arange(0, LMAX).to(tl.int64)
    vale = o < lc
    hay = vale & (q + o < disp)
    c = tl.load(fila + p + 1 + o, mask=vale, other=-1).to(tl.int64)
    viejo = q + o < L0
    s1 = tl.load(fila + q + o, mask=hay & viejo, other=-2).to(tl.int64)
    s2 = tl.load(emit + (q + o - L0), mask=hay & (~viejo), other=-2).to(tl.int64)
    igual = hay & (c == tl.where(viejo, s1, s2))
    primero = tl.min(tl.where(igual, LMAX, o), 0)
    m = tl.minimum(primero, lc)
    cerrada = (q + lc <= disp) | ((primero < lc) & (q + primero < disp))
    return m, cerrada


@triton.jit
def _contar(cel_ptr, celda, m, a):
    b = cel_ptr + celda * CEL
    uno = m * 0 + 1
    tl.atomic_add(b, uno)
    tl.atomic_add(b + 1, m)
    tl.atomic_add(b + 2, a)
    tl.atomic_add(b + 3, (m > a).to(tl.int64))
    tl.atomic_add(b + 4, tl.maximum(m - a, 0))


@triton.jit(do_not_specialize=["stride_t", "r", "n"])
def copia_cargar_kernel(tok_ptr, stride_t, tabla_ptr, r, n, TAB: tl.constexpr,
                        BLOQUE: tl.constexpr):
    pid = tl.program_id(0)
    e = 7 + pid.to(tl.int64) * BLOQUE + tl.arange(0, BLOQUE).to(tl.int64)
    vale = e < n
    r = tl.full([], 0, tl.int64) + r
    fila = tok_ptr + r * stride_t
    h = e * 0 + FNV_0
    for k in tl.static_range(VENTANA):
        t = tl.load(fila + e - 7 + k, mask=vale, other=0).to(tl.int64)
        h = ((h ^ t) * FNV_P) & M31
    b = _lugar(h, TAB)
    tl.atomic_max(tabla_ptr + r * TAB + b, e.to(tl.int32), mask=vale)


@triton.jit(do_not_specialize=["stride_s", "stride_t", "P", "KMAX"])
def copia_paso_kernel(idx_ptr, smp_ptr, stride_s, ns_ptr, nb_ptr, tok_ptr, stride_t,
                      tabla_ptr, total_ptr, ultimo_ptr, prompt_ptr, tramo_ptr,
                      anillo_ptr, cuenta_ptr, pasos_ptr, cel_ptr, glob_ptr, cont_ptr,
                      lc_ptr, capa_ptr, P, KMAX, TAB: tl.constexpr,
                      LMAX: tl.constexpr):
    i = tl.program_id(0)
    r = tl.load(idx_ptr + i).to(tl.int64)
    ns = tl.load(ns_ptr + i).to(tl.int64)
    if (r >= 0) & (ns > 0):
        L0 = tl.load(total_ptr + r).to(tl.int64)
        disp = L0 + ns
        fila = tok_ptr + r * stride_t
        emit = smp_ptr + i.to(tl.int64) * stride_s
        # 0. todos[L0 - 1] tiene que ser lo ultimo que se muestreo en la ranura
        u = tl.load(ultimo_ptr + r).to(tl.int64)
        if u >= 0:
            previo = tl.load(fila + L0 - 1).to(tl.int64)
            if previo != u:
                tl.atomic_add(glob_ptr + 3, u * 0 + 1)
        tl.store(ultimo_ptr + r, tl.load(emit + ns - 1).to(tl.int32))
        cu = tl.load(cuenta_ptr + r)
        nuevo = (cu % ANILLO).to(tl.int64)
        # 1. las copias abiertas de pasos anteriores, con lo emitido en este
        pisada = cu * 0
        for e in tl.static_range(ANILLO):
            base = anillo_ptr + (r * ANILLO + e) * CAMPOS
            abierta = tl.load(base + 5) != 0
            q = tl.load(base).to(tl.int64)
            p = tl.load(base + 1).to(tl.int64)
            lc = tl.load(base + 2).to(tl.int64)
            a = tl.load(base + 3).to(tl.int64)
            celda = tl.load(base + 4).to(tl.int64)
            m, cerrada = _evaluar(fila, emit, q, p, lc, L0, disp, LMAX)
            if abierta & cerrada:
                _contar(cel_ptr, celda, m, a)
                tl.store(base + 5, 0)
            pisada = tl.where(abierta & (~cerrada) & (nuevo == e), 1, pisada)
        # 2. la copia de este paso (solo si se verifico un borrador)
        nb = tl.load(nb_ptr + i)
        tr = tl.load(tramo_ptr + r).to(tl.int64)
        a = ns - 1
        if nb > 0:
            tl.atomic_add(pasos_ptr + tr * 2, a * 0 + 1)
            tl.atomic_add(pasos_ptr + tr * 2 + 1, a)
        if (nb > 0) & (L0 > VENTANA):
            k8 = tl.arange(0, VENTANA).to(tl.int64)
            clave = tl.load(fila + L0 - VENTANA + k8).to(tl.int64)
            h = L0 * 0 + FNV_0
            for k in tl.static_range(VENTANA):
                t = tl.sum(tl.where(k8 == k, clave, 0), 0)
                h = ((h ^ t) * FNV_P) & M31
            pe = tl.load(tabla_ptr + r * TAB + _lugar(h, TAB)).to(tl.int64)
            if pe >= 0:
                vieja = tl.load(fila + pe - 7 + k8).to(tl.int64)
                if tl.sum((vieja != clave).to(tl.int32), 0) == 0:
                    lc = tl.minimum(L0 * 0 + P, L0 - 1 - pe)
                    p0 = tl.load(prompt_ptr + r).to(tl.int64)
                    celda = tr * 2 + (pe + 1 >= p0).to(tl.int64)
                    m, cerrada = _evaluar(fila, emit, L0, pe, lc, L0, disp, LMAX)
                    if cerrada:
                        _contar(cel_ptr, celda, m, a)
                    else:
                        if pisada != 0:
                            tl.atomic_add(glob_ptr + 1, a * 0 + 1)
                        base = anillo_ptr + (r * ANILLO + nuevo) * CAMPOS
                        tl.store(base, L0.to(tl.int32))
                        tl.store(base + 1, pe.to(tl.int32))
                        tl.store(base + 2, lc.to(tl.int32))
                        tl.store(base + 3, a.to(tl.int32))
                        tl.store(base + 4, celda.to(tl.int32))
                        tl.store(base + 5, 1)
                        tl.store(cuenta_ptr + r, cu + 1)
                else:
                    tl.atomic_add(glob_ptr, a * 0 + 1)
        # 3. las ventanas que terminan en L0 - 1 .. L0 + ns - 2 (la ultima es la
        # clave del paso que viene: entra despues)
        for j in range(0, KMAX):
            fin = L0 - 1 + j
            if (j < ns) & (fin >= 7):
                h = L0 * 0 + FNV_0
                for k in tl.static_range(VENTANA):
                    t = _tok(fila, emit, fin - 7 + k, L0)
                    h = ((h ^ t) * FNV_P) & M31
                tl.atomic_max(tabla_ptr + r * TAB + _lugar(h, TAB), fin.to(tl.int32))
        # 4. la copia del paso que viene (la leia la capa en la version 5): la ultima
        # aparicion (< ancla) de los 8 tokens que terminan en el ancla nueva, con los
        # 8 comparados; c[o] = token pe + 1 + o, o < lc = min(P, ancla - pe)
        # (lo que el paso 3 acaba de escribir en la tabla, visible para el bloque)
        tl.debug_barrier()
        ancla = disp - 1
        w8 =tl.arange(0, VENTANA).to(tl.int64)
        hay8 = ancla >= 7
        clave4 = _tok(fila, emit, tl.maximum(ancla - 7 + w8, 0), L0)
        h4 = ancla * 0 + FNV_0
        for k in tl.static_range(VENTANA):
            t4 = tl.sum(tl.where(w8 == k, clave4, 0), 0)
            h4 = ((h4 ^ t4) * FNV_P) & M31
        pe4 = tl.load(tabla_ptr + r * TAB + _lugar(h4, TAB), mask=hay8,
                      other=-1).to(tl.int64)
        pe7 = tl.maximum(pe4, 7)
        vieja4 = _tok(fila, emit, pe7 - 7 + w8, L0)
        igual4 = tl.sum((vieja4 != clave4).to(tl.int32), 0) == 0
        lc4 = tl.where(hay8 & (pe4 >= 0) & igual4, tl.minimum(ancla - pe4, P), 0)
        o4 = tl.arange(0, LMAX).to(tl.int64)
        vale4 = o4 < lc4
        c4 = _tok(fila, emit, tl.where(vale4, pe7 + 1 + o4, 0), L0)
        tl.store(cont_ptr + r * P + o4, tl.where(vale4, c4, -1).to(tl.int32),
                 mask=o4 < P)
        tl.store(lc_ptr + r, lc4.to(tl.int32))
        # suma de control de lo que queda para la capa (igual en los rangos)
        tl.atomic_add(capa_ptr, lc4 * 0 + 1)
        tl.atomic_add(capa_ptr + 1, (lc4 > 0).to(tl.int64))
        tl.atomic_add(capa_ptr + 2, lc4)


@triton.jit(do_not_specialize=["stride_t", "r"])
def copia_cerrar_kernel(tok_ptr, stride_t, r, total_ptr, anillo_ptr, cel_ptr,
                        glob_ptr, LMAX: tl.constexpr):
    r = tl.full([], 0, tl.int64) + r
    L = tl.load(total_ptr + r).to(tl.int64)
    fila = tok_ptr + r * stride_t
    for e in tl.static_range(ANILLO):
        base = anillo_ptr + (r * ANILLO + e) * CAMPOS
        abierta = tl.load(base + 5) != 0
        q = tl.load(base).to(tl.int64)
        p = tl.load(base + 1).to(tl.int64)
        lc = tl.load(base + 2).to(tl.int64)
        a = tl.load(base + 3).to(tl.int64)
        celda = tl.load(base + 4).to(tl.int64)
        m, cerrada = _evaluar(fila, fila, q, p, lc, L, L, LMAX)
        if abierta:
            _contar(cel_ptr, celda, m, a)
            tl.atomic_add(glob_ptr + 2, (~cerrada).to(tl.int64))
            tl.store(base + 5, 0)
