# SPDX-License-Identifier: Apache-2.0
"""sk50_gdn_decode y sk50b_gdn_q8 (GDN de Qwen4, decode) en la GPU contra la emulacion.

ESTE TEST NO SE PUDO CORRER DONDE SE ESCRIBIO: la sesion no tenia GPU. Las pruebas
marcadas `gpu` nunca se ejecutaron. Lo unico corrido de este archivo son las tres
pruebas `toolkit` (contrato de punto flotante, recursos de ptxas y forma del PTX), que
no necesitan placa. Hasta que alguien lo corra en una RTX 3090 los kernels estan
comprobados solo en CPU (test_sk50_emu.py: la emulacion contra el oraculo y el fuente
con el asm emulado); no se sabe siquiera si el lanzamiento de 544 hilos arranca.

Que garantiza cuando corre:

- Con claves de UN elemento (k y q con una sola componente no nula) el kernel escribe
  BIT A BIT lo de `sk50_emu`: estado, cinta e y, en dos pasos seguidos (el segundo
  reproduce la cinta que dejo el primero) y en el paso de un token. Ahi cada suma de una
  mma tiene un solo producto no nulo, que entra exacto en fp32: el resultado no depende
  del orden ni del redondeo interno de la HMMA, y todo lo demas del kernel (reparto en
  fragmentos, Gram, caminos del arbol, sistema triangular, cinta, estado, Hadamard,
  norma, mascaras) queda comparado sin tolerancia.
- Con claves densas, lo que no pasa por una mma sigue bit a bit (k~ y e de la cinta, lo
  que no se escribe) y lo que si pasa (d~, estado, y) queda dentro de `COTAS`.
- sk50b escribe bit a bit `sk50_emu.gdn_q8` de la y que le llega, y contra la emulacion
  completa el int8 difiere en un paso como mucho.
- Lanzamientos repetidos dan los mismos bits (una carrera en shared, en la cinta o en
  las barreras se veria como diferencias al azar).
- No escribe fuera de lo suyo: filas, bloque y slot centinela, pedido de relleno.

`COTAS` NO esta medida en GPU. Es 30 veces lo peor que dio en CPU cambiar el modelo de
la suma de la mma por otros cuatro (fp32 secuencial truncada, secuencial redondeada, en
orden inverso, productos primero y acumulador despues) en dos lanzamientos: d~ 0.007 %
de elementos distintos y 6.5e-6 en norma, estado 0.002 % y 1.0e-6, y 3.1e-7 (8.3e-6 del
maximo de la fila en el peor elemento), int8 0.0015 % a un paso, escala 4.9e-7. Si en la
placa la prueba densa pasa con todo en cero, la HMMA suma como el modelo.

Como correr:
    .venv/bin/python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_sk50.py
Con `-s` se ven las diferencias medidas.
"""

import ctypes
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sk50_emu as base  # noqa: E402

E = base.E
FUENTES = ("sk50_gdn_decode.cu", "sk50b_gdn_q8.cu")
SHARED = 43104
CENTINELA = 0x5A5A
GSCALE = 0.37

COTAS = {
    "d_norma": 2e-4,
    "estado_norma": 5e-5,
    "y_norma": 1e-5,
    "y_fila": 2.5e-4,
    "esc": 1.5e-5,
    "distintos": 0.01,
}

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")
toolkit = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")),
    reason="necesita nvcc, ptxas y cuobjdump",
)


def _kernel(archivo):
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    warps = 17 if archivo == FUENTES[0] else 8
    return Kernel(archivo, archivo[:-3], defs=[], warps=warps)


@toolkit
def test_contrato_de_punto_flotante():
    """Los maximos del contrato, sin division entera ni f64, en el PTX y en el SASS."""
    orden = [sys.executable, str(base.RAIZ / "tools/idiotsavant/ptx_sin_fp.py")]
    orden += [str(base.CUDA / x) for x in FUENTES] + ["--estricto"]
    r = subprocess.run(orden, capture_output=True, text=True, cwd=base.RAIZ)
    assert r.returncode == 0, r.stdout + r.stderr
    for archivo in FUENTES:
        fila = next(
            x for x in r.stdout.splitlines() if x.startswith(archivo[:-3] + " ")
        )
        assert "ptx ok, sass ok" in fila, fila
        assert fila.split()[6:8] == ["0", "0"], fila
    tensor = next(x for x in r.stdout.splitlines() if x.startswith("sk50_gdn_decode "))
    assert tensor.split()[4] == "24" and tensor.split()[10] == "24", tensor


@toolkit
def test_recursos_sin_derrame():
    """Sin derrame ni pila; la shared estatica entra sin pedir el atributo de 48 KB."""
    r = _kernel(FUENTES[0]).recursos()
    assert (r["derrame_st"], r["derrame_ld"], r["stack"]) == (0, 0, 0), r
    assert r["smem"] == SHARED < 48 * 1024 and r["registros"] * 544 <= 65536, r
    r = _kernel(FUENTES[1]).recursos()
    assert (r["derrame_st"], r["derrame_ld"], r["stack"]) == (0, 0, 0), r


@toolkit
def test_forma_del_ptx():
    """24 mma, 3 barreras y ninguna llamada (un shfl dentro de un salto las genera)."""
    from vllm.idiotsavant.kernels.ptx_lab import contar_instrucciones

    cuenta = contar_instrucciones(_kernel(FUENTES[0]).ptx())
    assert (cuenta["mma"], cuenta["bar"]) == (24, 3), cuenta
    assert not {"call", "div", "rem"} & set(cuenta), cuenta
    cuenta = contar_instrucciones(_kernel(FUENTES[1]).ptx())
    assert cuenta["bar"] == 1 and not {"call", "div", "rem", "mma"} & set(cuenta)


# --------------------------------------------------------------------------------------
# lanzamiento
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def kernels():
    return _kernel(FUENTES[0]), _kernel(FUENTES[1])


def _a_gpu(x):
    x = np.ascontiguousarray(x)
    if x.dtype == np.uint16:
        x = x.view(np.int16)
    return torch.from_numpy(x.copy()).cuda()


def _con_centinela(x, relleno):
    """Copia en GPU con un bloque centinela antes y otro despues del primer eje."""
    borde = np.full((1, *x.shape[1:]), relleno, x.dtype)
    return _a_gpu(np.concatenate([borde, x, borde]))


def _sin_centinela(t, tipo, relleno):
    x = t.cpu().numpy().view(tipo)
    assert (x[0] == relleno).all() and (x[-1] == relleno).all(), "centinela pisado"
    return x[1:-1]


def lanzar(kernels, lz, gscale=GSCALE):
    """Los dos kernels sobre copias de `lz`. Devuelve h, cinta, y, q8 y esc (numpy).

    El estado y la cinta llevan un bloque y un slot centinela al final (el bloque 0 y
    el slot 0 son los que nadie usa); y, q8 y esc, una fila antes y otra despues.
    """
    k50, k50b = kernels
    tokens, n = lz["a"].shape[0], len(lz["cu"]) - 1
    fijos = [_a_gpu(lz[x]) for x in ("A_log", "dt_bias", "peso", "a", "b")]
    qkv, z = _a_gpu(lz["qkv"]), _a_gpu(lz["z"])
    marca = np.full((1, *lz["h"].shape[1:]), CENTINELA, np.uint16)
    h = _a_gpu(np.concatenate([lz["h"].view(np.uint16), marca]))
    marca = np.full((1, *lz["cinta"].shape[1:]), CENTINELA, np.uint16)
    cinta = _a_gpu(np.concatenate([lz["cinta"], marca]))
    indices = [
        _a_gpu(lz[x]) for x in ("cu", "sidx", "nacc", "slots", "camino", "padre")
    ]
    y = _con_centinela(lz["y"], np.float32(-3.0))

    def puntero(t, elementos):
        return ctypes.c_uint64(t.data_ptr() + 2 * elementos)

    pasos = [ctypes.c_int64(x) for x in (E.HV, base.QKV, base.QKV, base.QKV, 4096)]
    args = [*fijos, puntero(qkv, 0), puntero(qkv, 2048), puntero(qkv, 4096), z, *pasos]
    args += [h, ctypes.c_int64(E.HV * E.VD * E.KD), *indices, cinta, y[1:]]
    k50.lanzar((E.H, n), args, sync=True)

    q8 = torch.full((tokens + 2, E.HV * E.VD), 99, dtype=torch.int8).cuda()
    esc = torch.full((tokens + 2,), -3.0, dtype=torch.float32).cuda()
    escala = torch.tensor([gscale], dtype=torch.float32).cuda()
    k50b.lanzar((tokens, 1), [y[1:], escala, q8[1:], esc[1:]], sync=True)

    bits_h = h.cpu().numpy().view(np.uint16)
    bits_c = cinta.cpu().numpy().view(np.uint16)
    assert (bits_h[-1] == CENTINELA).all() and (bits_c[-1] == CENTINELA).all()
    return {
        "h": bits_h[:-1].view(np.float16),
        "cinta": bits_c[:-1],
        "y": _sin_centinela(y, np.float32, np.float32(-3.0)),
        "q8": _sin_centinela(q8, np.int8, 99),
        "esc": _sin_centinela(esc, np.float32, np.float32(-3.0)),
    }


def emulado(lz, gscale=GSCALE):
    esp = base._copia(lz)
    base.emular(esp)
    esp["q8"], esp["esc"] = E.gdn_q8(esp["y"], gscale)
    return esp


def _bits(x):
    return x.view(np.uint32) if x.dtype == np.float32 else x.view(np.uint16)


def _iguales(sal, esp, nombres=("h", "cinta", "y", "q8", "esc")):
    for nombre in nombres:
        a, b = sal[nombre], esp[nombre]
        if nombre != "q8":
            a, b = _bits(a), _bits(b)
        distintos = np.argwhere(a != b)
        assert distintos.size == 0, (nombre, len(distintos), distintos[0])


# --------------------------------------------------------------------------------------
# casos
# --------------------------------------------------------------------------------------


def de_un_elemento(lz, rng):
    """Deja k y q de cada (token, cabeza K) con una sola componente no nula.

    La columna sale de 3 por (pedido, cabeza) para que las claves de un pedido choquen
    y los coeficientes entre tokens no sean todos cero.
    """
    lz = base._copia(lz)
    tokens = lz["a"].shape[0]
    pedido = np.searchsorted(lz["cu"], np.arange(tokens), side="right") - 1
    columnas = rng.integers(0, E.KD, (len(lz["cu"]), E.H, 3))
    for inicio in (0, 2048):
        bloque = np.zeros((tokens, E.H, E.KD), np.float16)
        cual = rng.integers(0, 3, (tokens, E.H))
        valor = rng.uniform(0.5, 2.0, (tokens, E.H)) * rng.choice(
            [-1, 1], (tokens, E.H)
        )
        for t in range(tokens):
            for ih in range(E.H):
                bloque[t, ih, columnas[pedido[t], ih, cual[t, ih]]] = valor[t, ih]
        lz["qkv"][:, inicio : inicio + 2048] = bloque.reshape(tokens, 2048)
    return lz


def siguiente(lz, sal, rng, aceptados):
    """El lanzamiento que sigue: estado y cinta que quedaron y caminos aceptados."""
    nuevo = base._copia(lz)
    nuevo["h"], nuevo["cinta"] = sal["h"].copy(), sal["cinta"].copy()
    nuevo["y"][:] = 7.0
    for pedido, cam in aceptados.items():
        nuevo["nacc"][pedido] = len(cam)
        slot = nuevo["slots"][pedido]
        nuevo["camino"][slot, : len(cam) - 1] = [t - 1 for t in cam[1:]]
    nuevo.update(base.entradas(rng, lz["a"].shape[0]))
    return nuevo


def un_token(rng):
    ses = base.Sesion(base.parametros(rng), rng=rng)
    return ses.lanzamiento(base.entradas(rng, 2), [1, 2], [-1, -1])


@gpu
def test_claves_de_un_elemento_bit_a_bit_en_dos_pasos(kernels):
    rng = np.random.default_rng(40)
    lz = de_un_elemento(base.caso_del_fuente(41), rng)
    sal, esp = lanzar(kernels, lz), emulado(lz)
    _iguales(sal, esp)
    # el caso hace lo que dice: escribe estado, cinta e y, y no toca el relleno
    assert not np.array_equal(esp["h"][[1, 2, 4]], lz["h"][[1, 2, 4]])
    assert not np.array_equal(esp["cinta"][1], lz["cinta"][1])
    assert (sal["y"][13:15] == 7.0).all() and np.isfinite(sal["y"]).all()
    assert np.array_equal(sal["h"][[0, 3]], lz["h"][[0, 3]])
    assert np.array_equal(sal["cinta"][[0, 3, 4]], lz["cinta"][[0, 3, 4]])
    # segundo paso sobre lo que dejo la GPU: reproduce filas de cinta de un elemento
    aceptados = {0: [0, 2, 5, 6], 1: [0, 2, 3], 3: [0]}
    lz2 = de_un_elemento(siguiente(lz, sal, rng, aceptados), rng)
    _iguales(lanzar(kernels, lz2), emulado(lz2))


@gpu
def test_un_token_de_un_elemento_bit_a_bit(kernels):
    """El paso de siempre: un pedido de un token, sin cinta, y una fila sin pedido."""
    rng = np.random.default_rng(42)
    lz = de_un_elemento(un_token(rng), rng)
    sal = lanzar(kernels, lz)
    _iguales(sal, emulado(lz))
    assert (sal["y"][0] == 7.0).all() and not sal["cinta"].any()


def _norma(x, ref):
    x, ref = x.astype(np.float64), ref.astype(np.float64)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


@gpu
@pytest.mark.parametrize("semilla", [43, 44])
def test_claves_densas_dentro_de_la_cota(kernels, semilla):
    lz = base.caso_del_fuente(semilla)
    sal, esp = lanzar(kernels, lz), emulado(lz)
    # lo que no pasa por una mma: k~ y e de la cinta, y todo lo que no se escribe
    assert np.array_equal(sal["cinta"][:, :, : E.OFF_D], esp["cinta"][:, :, : E.OFF_D])
    assert np.array_equal(sal["cinta"][:, :, E.OFF_E :], esp["cinta"][:, :, E.OFF_E :])
    assert np.array_equal(sal["cinta"][[0, 3, 4]], lz["cinta"][[0, 3, 4]])
    assert np.array_equal(sal["cinta"][2, 3:], lz["cinta"][2, 3:])
    assert np.array_equal(sal["h"][[0, 3]], lz["h"][[0, 3]])
    assert (sal["y"][13:15] == 7.0).all() and np.isfinite(sal["y"]).all()
    # lo que si pasa
    d_sal = sal["cinta"][:, :, E.OFF_D : E.OFF_E].view(np.float16)
    d_esp = esp["cinta"][:, :, E.OFF_D : E.OFF_E].view(np.float16)
    vivas = [1, 2, 4]
    filas = np.r_[0:13, 15]
    medido = {
        "d_norma": _norma(d_sal, d_esp),
        "estado_norma": _norma(sal["h"][vivas], esp["h"][vivas]),
        "y_norma": _norma(sal["y"][filas], esp["y"][filas]),
        "y_fila": float(
            (
                np.abs(sal["y"][filas] - esp["y"][filas]).max(1)
                / np.abs(esp["y"][filas]).max(1)
            ).max()
        ),
        "esc": float(
            (np.abs(sal["esc"] - esp["esc"])[filas] / esp["esc"][filas]).max()
        ),
    }
    partes = {
        "d": float((_bits(d_sal) != _bits(d_esp)).mean()),
        "estado": float((_bits(sal["h"][vivas]) != _bits(esp["h"][vivas])).mean()),
        "q8": float((sal["q8"][filas] != esp["q8"][filas]).mean()),
    }
    print(f"\nsemilla {semilla}: {medido}; fraccion de elementos distintos {partes}")
    for nombre, valor in medido.items():
        assert valor < COTAS[nombre], (nombre, valor)
    assert max(partes.values()) < COTAS["distintos"], partes
    paso = np.abs(sal["q8"][filas].astype(np.int32) - esp["q8"][filas]).max()
    assert paso <= 1, paso
    # sk50b no tiene mma: con la y de la GPU, bit a bit
    q8, esc = E.gdn_q8(sal["y"], GSCALE)
    assert np.array_equal(sal["q8"], q8) and np.array_equal(sal["esc"], esc)


@gpu
def test_lanzamientos_repetidos_dan_los_mismos_bits(kernels):
    lz = base.caso_del_fuente(45)
    primero = lanzar(kernels, lz)
    for _ in range(30):
        _iguales(lanzar(kernels, lz), primero)
