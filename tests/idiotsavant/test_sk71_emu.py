# SPDX-License-Identifier: Apache-2.0
"""Especificacion de SK-71 (GDN de Qwen4 con 1 a 8 filas por pedido) en CPU.

Que garantiza:

- T = 1 es el decode de siempre: con una fila, sk71_emu da los bits de sk70_emu.
- Verificar T filas da BIT A BIT lo mismo que T pasos de 1 fila (tolerancia 0): sobre
  un flujo de tokens, con K = T - 1 borradores fijos por servidor (T = 2, 4, 8),
  pasos con 0, 1, k y todos los borradores aceptados (el resto, al azar, rechazados)
  dan, en las filas aceptadas, la salida de la GDN de 1 fila en esa posicion; y al
  final, reproduciendo la cinta, el estado de la recurrencia y la ventana de la conv
  son los de 1 fila.
- Dos pedidos alternados (bloques y slots propios) no se tocan; una fila de relleno
  (bloque <= 0) sale en cero y no escribe nada.

- El FUENTE de sk71_gdn_verif.cu, compilado para CPU con el emulador de warp de
  test_sk50_emu, da los bits de la emulacion (salida, estado, estado de la conv, cinta)
  en cadena (tres pasos con rechazos, dos pedidos y un relleno, tres ordenes de
  bloques), con T = 1 y en arbol.

No prueba la placa ni el modelo; ver COMO_PROBAR "SK-71".

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sk71_emu.py
"""

import importlib.util
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

import test_sk70_emu as b70

RAIZ = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "sk71_emu", RAIZ / "tools/idiotsavant/qwen4_looped/sk71_emu.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

NB, NSL = 4, 3


def _par(rng):
    par = b70.parametros(rng)
    return par, b70.nega(par)


def _estado(rng, L):
    st = rng.normal(0, 0.05, (NB, 16, 128, 128)).astype(np.float32)
    cs = b70.a_bf16(rng.normal(0, 1, (NB, 4096, L)))
    return cs, st


class Una:
    """Referencia: pasos de 1 fila (estado de la conv de 3 columnas)."""

    def __init__(self, par, nega, cs3, st, blq):
        self.par, self.nega, self.blq = par, nega, blq
        self.cs, self.st = cs3.copy(), st.copy()
        self.cinta = np.zeros((NSL, 1, E.FILA), np.float32)

    def token(self, fila):
        return E.paso(fila[None], self.par["cw"], self.cs, self.st, self.cinta,
                      self.blq, 0, [], self.nega, self.par["dtb"], self.par["nw"])[0]


def test_una_fila_es_sk70():
    rng = np.random.default_rng(30)
    par, nega = _par(rng)
    cs, st = _estado(rng, 3)
    cs2, st2 = cs.copy(), st.copy()
    cinta = np.zeros((NSL, 1, E.FILA), np.float32)
    for _ in range(3):
        x = b70.fila(rng, 1)
        y = E.paso(x, par["cw"], cs, st, cinta, 2, 1, [], nega, par["dtb"], par["nw"])
        y70 = E.E.gdn_decode1(x, x[:, 6144:], par["cw"], cs2, st2,
                              np.array([2], np.int32), nega, par["dtb"], par["nw"])
        assert np.array_equal(y, y70)
    assert np.array_equal(cs, cs2) and np.array_equal(st.view(np.uint32),
                                                       st2.view(np.uint32))


def _materializar(st, cinta, blq, slot, nacc):
    """El estado al ultimo aceptado: estado guardado + nacc - 1 filas de cinta."""
    s = st[blq].copy()
    for f in cinta[slot, :nacc - 1]:
        for hv in range(16):
            h = hv // 2
            s[hv] = E._regla(s[hv], f[h * 128:(h + 1) * 128],
                             f[E.F_V + hv * 128:E.F_V + (hv + 1) * 128],
                             f[E.F_E + hv], f[E.F_B + hv])
    return s


def _aceptados(T, rng, n):
    """0, 1, k y todos los borradores aceptados, y el resto al azar."""
    fijos = [0, min(1, T - 1), (T - 1) // 2, T - 1]
    return fijos + [int(rng.integers(0, T)) for _ in range(n)]


def _correr(rng, par, nega, flujo, T, aceptados, blq, slot, cs, st, cinta, una,
            p=0, nacc=1):
    for a in aceptados:
        filas = np.concatenate([flujo[p:p + 1 + a], b70.fila(rng, T - 1 - a)])
        y = E.paso(filas, par["cw"], cs, st, cinta, blq, slot,
                   list(range(1, nacc)), nega, par["dtb"], par["nw"])
        for i in range(1 + a):
            assert np.array_equal(y[i], una.token(flujo[p + i])), (T, a, i)
        p, nacc = p + 1 + a, 1 + a
    return p, nacc


@pytest.mark.parametrize("T", [2, 4, 8])
def test_verificar_t_filas_igual_a_t_pasos_de_una(T):
    rng = np.random.default_rng(31 + T)
    par, nega = _par(rng)
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    una = Una(par, nega, cs[:, :, :3], st, 1)  # la misma historia de conv y estado
    flujo = b70.fila(rng, 10 * T + 10)
    p, nacc = _correr(rng, par, nega, flujo, T, _aceptados(T, rng, 4), 1, 2, cs, st,
                      cinta, una)
    s = _materializar(st, cinta, 1, 2, nacc)
    assert np.array_equal(s.view(np.uint32), una.st[1].view(np.uint32))
    assert np.array_equal(cs[1][:, nacc - 1:nacc + 2], una.cs[1])


def test_dos_pedidos_alternados_y_relleno():
    rng = np.random.default_rng(32)
    par, nega = _par(rng)
    T = 8
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    unas = {b: Una(par, nega, cs[:, :, :3], st, b) for b in (1, 3)}
    flujos = {1: b70.fila(rng, 100), 3: b70.fila(rng, 100)}
    estado = {1: (0, 1), 3: (0, 1)}
    slots = {1: 0, 3: 2}
    for i, a in enumerate(_aceptados(T, rng, 2)):
        blq = 1 if i % 2 == 0 else 3
        estado[blq] = _correr(rng, par, nega, flujos[blq], T, [a], blq, slots[blq], cs,
                              st, cinta, unas[blq], *estado[blq])
    antes = (cs.copy(), st.copy(), cinta.copy())
    y = E.paso(b70.fila(rng, T), par["cw"], cs, st, cinta, 0, 1, [], nega,
               par["dtb"], par["nw"])
    assert not y.any()
    assert all(np.array_equal(x, z) for x, z in zip(antes, (cs, st, cinta)))


# (borradores aceptados) por paso; None = decode de 1 fila. Un decode solo puede venir
# tras otro decode o tras una verificacion sin borradores aceptados (nacc = 1): ni el
# decode de 1 fila de hoy (Triton) ni SK-70 reproducen la cinta ni leen nacc.
ALTERNADO = [0, None, None, 3, 7, 0, None, 5, 0, None, 2]


def test_alternar_decode_de_una_fila_y_verificacion():
    """Con --gdn-sk71, el decode de 1 fila va por el cuerpo de SK-70 sobre las columnas
    0..2 del estado de la conv de K + 3 columnas, y la verificacion por SK-71.
    Alternando, cada token aceptado da lo de 1 fila, y al final estado y ventana son los
    de 1 fila: SK-70 deja lo que la verificacion siguiente lee con nacc = 1."""
    rng = np.random.default_rng(33)
    par, nega = _par(rng)
    T = 8
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    una = Una(par, nega, cs[:, :, :3], st, 1)
    flujo = b70.fila(rng, 100)
    p, camino = 0, []
    for paso, a in enumerate(ALTERNADO):
        if a is None:
            assert not camino  # la regla de ALTERNADO
            x = flujo[p:p + 1]
            v = cs[:, :, :3].copy()
            y = E.E.gdn_decode1(x, x[:, 6144:], par["cw"], v, st,
                                np.array([1], np.int32), nega, par["dtb"], par["nw"])
            cs[:, :, :3] = v
            assert np.array_equal(y[0], una.token(flujo[p])), paso
            p += 1
            continue
        filas = np.concatenate([flujo[p:p + 1 + a], b70.fila(rng, T - 1 - a)])
        y = E.paso(filas, par["cw"], cs, st, cinta, 1, 2, camino, nega, par["dtb"],
                   par["nw"])
        for i in range(1 + a):
            assert np.array_equal(y[i], una.token(flujo[p + i])), (paso, i)
        p, camino = p + 1 + a, list(range(1, 1 + a))
    s = _materializar(st, cinta, 1, 2, len(camino) + 1)
    assert np.array_equal(s.view(np.uint32), una.st[1].view(np.uint32))
    n = len(camino) + 1
    assert np.array_equal(cs[1][:, n - 1:n + 2], una.cs[1])


# arbol de 8: 0 -> 1 -> 3 -> 6 ; 0 -> 2 -> 4 ; 2 -> 5 -> 7
ARBOL = [-1, 0, 0, 1, 2, 2, 3, 5]


def _camino_hasta(padre, hoja):
    c = [hoja]
    while padre[c[-1]] >= 0:
        c.append(padre[c[-1]])
    return c[::-1]


@pytest.mark.parametrize("hoja", [0, 6, 4, 7])
def test_arbol_igual_a_cada_camino_como_cadena(hoja):
    """Un paso en arbol da, en cada nodo del camino raiz-hoja aceptado, lo que da 1 fila
    por token sobre ese camino; el paso siguiente reproduce ese camino de la cinta y
    sigue igual que la referencia (estado y ventana de la conv, bit a bit)."""
    rng = np.random.default_rng(50 + hoja)
    par, nega = _par(rng)
    T = len(ARBOL)
    cs, st = _estado(rng, T + 2)
    cinta = np.zeros((NSL, T - 1, E.FILA), np.float32)
    una = Una(par, nega, cs[:, :, :3], st, 2)
    filas = b70.fila(rng, T)
    y = E.paso(filas, par["cw"], cs, st, cinta, 2, 1, [], nega, par["dtb"], par["nw"],
               padre=ARBOL)
    camino = _camino_hasta(ARBOL, hoja)
    for nodo in camino:
        assert np.array_equal(y[nodo], una.token(filas[nodo])), nodo
    # paso siguiente en cadena, reproduciendo el camino aceptado
    sig = b70.fila(rng, T)
    y2 = E.paso(sig, par["cw"], cs, st, cinta, 2, 1, camino[1:], nega, par["dtb"],
                par["nw"])
    assert np.array_equal(y2[0], una.token(sig[0]))


# ───────────── el FUENTE del kernel en CPU (emulador de warp de test_sk50_emu) ─────────────

_MAIN = r"""
static struct {
    unsigned short *qkvz, *cw, *cs, *y;
    float *st, *nega, *dtb, *nw, *o32, *cinta;
    int *cu, *sidx, *nacc, *camino, *padre, *slots, *signos;
    unsigned *cnt, *cnt2;
    signed char* q8;
    float *esc8, *gscale;
    int sq, L, cin_slot;
} g;
static void k71() {
    sk71_gdn_verif(g.qkvz, g.qkvz + 6144, g.sq, g.cu, g.cw, g.cs, g.L * 4096, g.L, 1, g.st,
                   16 * 128 * 128, g.sidx, 1, g.nacc, g.camino, g.padre, g.slots, g.cinta,
                   g.cin_slot, g.nega, g.dtb, g.nw, g.o32, g.cnt, g.y, g.signos, g.q8,
                   g.esc8, g.gscale, g.cnt2);
}
"""
_MAIN += "// Buffer alineado" + b70.base._PROGRAMA.split("// Buffer alineado", 1)[1].split(
    "int main", 1)[0]
_MAIN += r"""
int main(int, char** argv) {
    int cab[9];
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(cab, 4, 9, f) != 9) fallo("entrada");
    const size_t N = cab[0], NBL = cab[1], FIL = cab[3], NSL = cab[5];
    g.sq = cab[2]; g.L = cab[4]; g.cin_slot = cab[6];
    const int con_padre = cab[7], con_q8 = cab[8];
    orden = atoi(argv[3]);
    g.qkvz = (unsigned short*)leer(f, 2 * FIL * g.sq);
    g.cw = (unsigned short*)leer(f, 2 * 4096 * 4);
    g.cs = (unsigned short*)leer(f, 2 * NBL * 4096 * g.L);
    g.st = (float*)leer(f, 4 * NBL * 16 * 128 * 128);
    g.cinta = (float*)leer(f, 4 * NSL * g.cin_slot);
    g.cu = (int*)leer(f, 4 * (N + 1));
    g.sidx = (int*)leer(f, 4 * N);
    g.nacc = (int*)leer(f, 4 * N);
    g.camino = (int*)leer(f, 4 * N * 8);
    g.padre = (int*)leer(f, 4 * N * 8);
    g.slots = (int*)leer(f, 4 * N);
    g.nega = (float*)leer(f, 4 * 16);
    g.dtb = (float*)leer(f, 4 * 16);
    g.nw = (float*)leer(f, 4 * 128);
    g.signos = (int*)leer(f, 4 * 2048);
    g.gscale = (float*)leer(f, 4);
    fclose(f);
    if (!con_padre) g.padre = nullptr;
    g.q8 = con_q8 ? (signed char*)reservar(FIL * 2048) : nullptr;
    g.esc8 = (float*)reservar(4 * FIL);
    g.cnt2 = (unsigned*)reservar(4 * N);
    memset(g.cnt2, 0, 4 * N);
    g.o32 = (float*)reservar(4 * FIL * 16 * 128);
    g.cnt = (unsigned*)reservar(4 * N * 8);
    memset(g.cnt, 0, 4 * N * 8);
    g.y = (unsigned short*)reservar(2 * FIL * 16 * 128);
    memset(g.y, 0xAB, 2 * FIL * 16 * 128);
    cuerpo = k71;
    nhilos = 256;
    const int nbl = (int)(64 * N);
    for (int i = 0; i < nbl; ++i) {
        int bl = orden == 1 ? nbl - 1 - i : i;
        if (orden == 2) bl = (int)(((size_t)i * 37 + 11) % nbl);
        blockIdx.x = bl % 8;
        blockIdx.y = (bl / 8) % 8;
        blockIdx.z = bl / 64;
        correr_bloque();
    }
    f = fopen(argv[2], "wb");
    fwrite(g.y, 2, FIL * 16 * 128, f);
    fwrite(g.cs, 2, NBL * 4096 * g.L, f);
    fwrite(g.st, 4, NBL * 16 * 128 * 128, f);
    fwrite(g.cinta, 4, NSL * g.cin_slot, f);
    fwrite(g.cnt, 4, N * 8, f);
    if (con_q8) {
        fwrite(g.q8, 1, FIL * 2048, f);
        fwrite(g.esc8, 4, FIL, f);
        fwrite(g.cnt2, 4, N, f);
    }
    fclose(f);
    return 0;
}
"""


@pytest.fixture(scope="module")
def fuente_en_cpu(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("necesita g++")
    carpeta = tmp_path_factory.mktemp("sk71_cpu")
    texto = (b70.base.CUDA / "sk71_gdn_verif.cu").read_text()
    assert "asm" not in texto and "#include" not in texto
    partes = [b70.base._PRELUDIO, b70._PROGRAMA, texto, _MAIN]
    (carpeta / "sk71_cpu.cpp").write_text("\n".join(partes))
    orden = ["g++", "-std=c++17", "-O1", "-g", "-ffp-contract=off"]
    orden += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    orden += ["-o", "sk71_cpu", "sk71_cpu.cpp"]
    r = subprocess.run(orden, cwd=carpeta, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return carpeta


def correr_fuente(carpeta, par, nega, mundo, pedidos, orden, con_padre, q8=None):
    """``pedidos``: lista de (filas qkvz [T, SQ], bloque, slot, camino, padre)."""
    cs, st, cinta = mundo
    x = np.concatenate([p[0] for p in pedidos])
    n, fil, L = len(pedidos), x.shape[0], cs.shape[2]
    cu = np.cumsum([0] + [p[0].shape[0] for p in pedidos]).astype(np.int32)
    cam = np.zeros((n, 8), np.int32)
    pad = np.zeros((n, 8), np.int32)
    for i, (f, _, _, c, p) in enumerate(pedidos):
        cam[i, :len(c)] = c
        pp = list(range(-1, f.shape[0] - 1)) if p is None else p
        pad[i, :len(pp)] = pp
    cab = np.array([n, cs.shape[0], b70.SQ, fil, L, cinta.shape[0],
                    cinta.shape[1] * E.FILA, int(con_padre), int(q8 is not None)],
                   np.int32)
    signos, gscale = q8 if q8 is not None else (np.ones(2048, np.int32), 1.0)
    datos = [cab, x, par["cw"], cs, st, cinta, cu,
             np.array([p[1] for p in pedidos], np.int32),
             np.array([len(p[3]) + 1 for p in pedidos], np.int32), cam, pad,
             np.array([p[2] for p in pedidos], np.int32), nega,
             par["dtb"].astype(np.float32), par["nw"].astype(np.float32),
             signos.astype(np.int32), np.array([gscale], np.float32)]
    (carpeta / "entrada.bin").write_bytes(
        b"".join(np.ascontiguousarray(d).tobytes() for d in datos))
    r = subprocess.run(["./sk71_cpu", "entrada.bin", "salida.bin", str(orden)],
                       cwd=carpeta, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    crudo = (carpeta / "salida.bin").read_bytes()
    formas = (("y", np.uint16, (fil, 16, 128)), ("cs", np.uint16, cs.shape),
              ("st", np.float32, st.shape), ("cinta", np.float32, cinta.shape),
              ("cnt", np.uint32, (n, 8)))
    if q8 is not None:
        formas += (("q8", np.int8, (fil, 2048)), ("esc8", np.float32, (fil,)),
                   ("cnt2", np.uint32, (n,)))
    sal, pos = {}, 0
    for nombre, tipo, forma in formas:
        cuenta = int(np.prod(forma))
        sal[nombre] = np.frombuffer(crudo, tipo, cuenta, pos).reshape(forma).copy()
        pos += cuenta * np.dtype(tipo).itemsize
    assert pos == len(crudo)
    return sal


def _igual_a_la_emulacion(carpeta, par, nega, mundo, pedidos, orden, con_padre):
    """Corre el fuente y la emulacion sobre copias del mismo mundo; compara bit a bit y
    deja en ``mundo`` lo del fuente para el paso siguiente."""
    sal = correr_fuente(carpeta, par, nega, mundo, pedidos, orden, con_padre)
    cs, st, cinta = (m.copy() for m in mundo)
    ys = [E.paso(f, par["cw"], cs, st, cinta, b, sl, c, nega, par["dtb"], par["nw"],
                 padre=p) for f, b, sl, c, p in pedidos]
    assert np.array_equal(sal["y"], np.concatenate(ys))
    assert np.array_equal(sal["cs"], cs)
    assert np.array_equal(sal["st"].view(np.uint32), st.view(np.uint32))
    assert np.array_equal(sal["cinta"].view(np.uint32), cinta.view(np.uint32))
    assert not sal["cnt"].any()
    for m, nuevo in zip(mundo, (sal["cs"], sal["st"], sal["cinta"])):
        m[...] = nuevo


@pytest.mark.parametrize("orden", [0, 1, 2])
def test_fuente_cadena_igual_a_la_emulacion(fuente_en_cpu, orden):
    """T = 8 en cadena, dos pedidos y uno de relleno, tres pasos con 0, 7 y 3
    borradores aceptados (el camino del paso anterior se reproduce de la cinta)."""
    rng = np.random.default_rng(60 + orden)
    par, nega = _par(rng)
    T = 8
    cs, st = _estado(rng, T + 2)
    mundo = (cs, st, rng.normal(0, 0.1, (NSL, T - 1, E.FILA)).astype(np.float32))
    camino = {1: [], 3: [1, 2, 3]}
    for a in (0, 7, 3):
        pedidos = [(b70.fila(rng, T), 1, 2, camino[1], None),
                   (b70.fila(rng, T), 0, 1, [], None),
                   (b70.fila(rng, T), 3, 0, camino[3], None)]
        _igual_a_la_emulacion(fuente_en_cpu, par, nega, mundo, pedidos, orden, False)
        camino = {1: list(range(1, a + 1)), 3: list(range(1, (a + 2) % T))}


def test_fuente_una_fila_es_sk70(fuente_en_cpu):
    """T = 1 (decode sin especular): los mismos bits que la emulacion de sk70."""
    rng = np.random.default_rng(70)
    par, nega = _par(rng)
    cs, st = _estado(rng, 3)
    mundo = (cs, st, np.zeros((NSL, 1, E.FILA), np.float32))
    pedidos = [(b70.fila(rng, 1), b, 0, [], None) for b in (2, 0, 1)]
    _igual_a_la_emulacion(fuente_en_cpu, par, nega, mundo, pedidos, 0, False)


@pytest.mark.parametrize("orden", [0, 2])
def test_fuente_arbol_igual_a_la_emulacion(fuente_en_cpu, orden):
    """Etapa 2 (arbol): padres por fila y, al paso siguiente, el camino aceptado."""
    rng = np.random.default_rng(80 + orden)
    par, nega = _par(rng)
    T = len(ARBOL)
    cs, st = _estado(rng, T + 2)
    mundo = (cs, st, np.zeros((NSL, T - 1, E.FILA), np.float32))
    pedidos = [(b70.fila(rng, T), 2, 1, [], ARBOL), (b70.fila(rng, T), 1, 0, [], ARBOL)]
    _igual_a_la_emulacion(fuente_en_cpu, par, nega, mundo, pedidos, orden, True)
    pedidos = [(b70.fila(rng, T), 2, 1, _camino_hasta(ARBOL, 7)[1:], ARBOL),
               (b70.fila(rng, T), 1, 0, _camino_hasta(ARBOL, 6)[1:], ARBOL)]
    _igual_a_la_emulacion(fuente_en_cpu, par, nega, mundo, pedidos, orden, True)


def test_fuente_con_q8_igual_a_sk42bf_sobre_la_salida(fuente_en_cpu):
    """[5]: la entrada int8 rotada de out_proj que escribe SK-71 es bit a bit la de
    sk42bf_emu sobre su salida y bf16 (productor fundido = productor + SK-42bf), con
    dos pedidos de T = 8 y uno de relleno; la salida y el resto no cambian."""
    _42 = importlib.util.spec_from_file_location(
        "sk42bf_emu", RAIZ / "tools/idiotsavant/qwen4_looped/sk42bf_emu.py")
    q42 = importlib.util.module_from_spec(_42)
    _42.loader.exec_module(q42)
    rng = np.random.default_rng(95)
    par, nega = _par(rng)
    T = 8
    cs, st = _estado(rng, T + 2)
    mundo = (cs, st, rng.normal(0, 0.1, (NSL, T - 1, E.FILA)).astype(np.float32))
    signos = rng.choice([-1, 1], 2048).astype(np.int32)
    gscale = np.float32(0.37)
    pedidos = [(b70.fila(rng, T), 1, 2, [1, 2], None), (b70.fila(rng, T), 0, 1, [], None),
               (b70.fila(rng, T), 3, 0, [], None)]
    copia = tuple(m.copy() for m in mundo)
    sal = correr_fuente(fuente_en_cpu, par, nega, mundo, pedidos, 2, False,
                        q8=(signos, gscale))
    _igual_a_la_emulacion(fuente_en_cpu, par, nega, copia, pedidos, 2, False)
    q, esc = q42.sk42bf_had_q8(sal["y"].reshape(-1, 2048), signos, gscale)
    vivas = np.r_[0:T, 2 * T:3 * T]  # las filas del pedido de relleno no se rotan
    assert np.array_equal(sal["q8"][vivas], q[vivas].astype(np.int8))
    assert np.array_equal(sal["esc8"][vivas].view(np.uint32),
                          esc[vivas].astype(np.float32).view(np.uint32))
    assert not sal["cnt2"].any()
