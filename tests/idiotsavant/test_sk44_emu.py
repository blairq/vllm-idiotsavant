# SPDX-License-Identifier: Apache-2.0
"""Emulacion entera de sk44_qsa_decode (CPU; no necesita GPU ni torch).

Que garantiza:

- `sk44_emu` (la especificacion bit a bit del kernel) da lo mismo que una atencion en
  float64 sobre la misma KV decuantizada, con el error por fila acotado por lo medido.
- Las keys que no valen (-1, pagina fuera de la tabla, bloque fuera del pool, pedido
  inexistente) no pesan, y una fila sin keys da +0.
- El resultado no depende del orden de la lista y es determinista.
- Rangos extremos de logits: fila plana, fila de un solo pico, salida finita.
- El reciproco sin division y la multiplicacion magica de la pagina son exactos en lo
  que prometen.
- El FUENTE del kernel (sk44_qsa_decode.cu), compilado para CPU con un emulador de warp
  en lugar del tramo PTX, escribe los mismos bits que `sk44_emu`. El emulador usa el
  layout de mma medido en sm_86 (mma_layout.py del repo de prototipos); no prueba el
  hardware, ni el codigo que genera nvcc, ni carreras reales.

Como correr:
    .venv/bin/python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_sk44_emu.py
Con `-s` se ve la tabla de errores medidos.
"""

import importlib.util
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FUENTE = RAIZ / "vllm/idiotsavant/kernels/cuda/sk44_qsa_decode.cu"


def _cargar():
    ruta = RAIZ / "tools/idiotsavant/qwen4_looped/sk44_emu.py"
    spec = importlib.util.spec_from_file_location("sk44_emu", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _cargar()


def _flotante(bits):
    return bits.view(np.float16).astype(np.float64)


def _referencia(args):
    """Atencion en float64 sobre lo que el kernel ve decuantizado: [T, 16, 256]."""
    q8, mqb, _, pool, idx, t2r, bt, refs, bs, blk = args
    filas = []
    for logits, v, val in E.decuantizar(q8, mqb, pool, idx, t2r, bt, refs, bs, blk):
        if not val.any():
            filas.append(np.zeros((E.G, E.QD)))
            continue
        x = np.where(val[None], logits, -np.inf)
        p = np.exp(x - x.max(1, keepdims=True))
        filas.append((p / p.sum(1, keepdims=True)) @ v)
    return np.array(filas).reshape(q8.shape)


def _error_por_fila(args):
    y, r = _flotante(E.sk44_emu(*args)), _referencia(args)
    return np.linalg.norm(y - r, axis=-1) / np.linalg.norm(r, axis=-1)


# Cotas: el doble de lo medido en estos casos (ver el informe de SK-44). El piso de
# ~3e-3 es la parabola de 2^-f de SK-18h (hasta 0.75 % por peso); el caso ancho con un
# pico (desvio de logits 3.2 nats, 2051 keys) suma el redondeo de pesos de 16 bits.
@pytest.mark.parametrize(
    ("temp", "seq", "cota"),
    [(0.3, 700, 8e-3), (1.0, 60, 8e-3), (1.0, 3000, 8e-3), (4.0, 3000, 3.5e-2)],
)
def test_emulacion_contra_float64(temp, seq, cota):
    err = _error_por_fila(E.caso_sintetico(1, tokens=2, seq=seq, temp=temp)["args"])
    print(
        f"\ntemp {temp} seq {seq}: error relativo por fila max {err.max():.3e}", end=""
    )
    print(f" mediana {np.median(err):.3e} min {err.min():.3e}")
    assert err.max() < cota


@pytest.mark.parametrize("keys", [1, 5, 100])
def test_filas_con_menos_keys(keys):
    caso = E.caso_sintetico(2, tokens=2, seq=400, keys=keys)
    assert _error_por_fila(caso["args"]).max() < 8e-3


def test_fila_sin_keys_da_cero():
    args = list(E.caso_sintetico(3, tokens=2, seq=100)["args"])
    args[4] = args[4].copy()
    args[4][1] = -1
    out = E.sk44_emu(*args)
    assert not out[1].any() and out[0].any()


def test_keys_invalidas_no_pesan():
    """Cada condicion de validez equivale a no tener la key en la lista."""
    caso = E.caso_sintetico(4, tokens=2, seq=200, keys=150)
    q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk = caso["args"]
    base = E.sk44_emu(*caso["args"])
    libres = np.flatnonzero(idx[0] < 0)[:4]
    sucio = idx.copy()
    sucio[0, libres] = [-7, bt.shape[1] * bs + 3, (bt.shape[1] - 1) * bs, 1 << 30]
    bt2 = bt.copy()
    bt2[1, -1] = caso["nb"]
    assert np.array_equal(
        E.sk44_emu(q8, mqb, dcap, pool, sucio, t2r, bt2, refs, bs, blk), base
    )
    for pedido in (-1, 2):
        fuera = E.sk44_emu(
            q8, mqb, dcap, pool, idx, t2r * 0 + pedido, bt, refs, bs, blk
        )
        assert not fuera.any()


def test_no_depende_del_orden_de_la_lista():
    args = list(E.caso_sintetico(5, tokens=2, seq=900)["args"])
    base = E.sk44_emu(*args)
    rng = np.random.default_rng(0)
    args[4] = np.stack([rng.permutation(f) for f in args[4]])
    assert np.array_equal(E.sk44_emu(*args), base)


def test_determinista():
    caso = E.caso_sintetico(6, tokens=1, seq=300)
    copia = [a.copy() if isinstance(a, np.ndarray) else a for a in caso["args"]]
    assert np.array_equal(E.sk44_emu(*caso["args"]), E.sk44_emu(*copia))


def test_lista_como_la_arma_la_qsa():
    """Grupos de 4 alineados, cola y -1: la forma de _expand_qsa_indices_kernel."""
    caso = E.caso_sintetico(7, tokens=2, seq=1000)
    args = list(caso["args"])
    rng = np.random.default_rng(1)
    filas = [E.lista_qsa(rng.permutation(250)[:60], pos, 1000) for pos in (997, 998)]
    args[4] = np.stack(filas)
    assert (args[4][0] >= 0).sum() == 60 * 4 + 2 and args[4][0, 242] == -1
    assert _error_por_fila(args).max() < 8e-3


def test_fila_plana_es_el_promedio():
    """q = 0: todos los logits iguales, la salida es el promedio de las V."""
    args = list(E.caso_sintetico(8, tokens=1, seq=500)["args"])
    args[0] = np.zeros_like(args[0])
    y, r = _flotante(E.sk44_emu(*args)), _referencia(args)
    assert np.abs(y - r).max() < 2e-3 * np.abs(r).max()


def test_un_solo_pico_devuelve_esa_v():
    """Logits con desvio de 51 nats: gana una key y la salida es su V en fp16."""
    caso = E.caso_sintetico(9, tokens=1, seq=500, temp=64.0)
    out = E.sk44_emu(*caso["args"])
    y, r = _flotante(out), _referencia(caso["args"])
    err = np.linalg.norm(y - r, axis=-1) / np.linalg.norm(r, axis=-1)
    assert (out & 0x7C00 != 0x7C00).all() and np.median(err) < 1e-3
    assert err.max() < 8e-3


def test_satura_y_subfluye_sin_infinitos():
    u = np.array([0, 1 << 29, 1 << 40, (1 << 63) - 1], np.uint64)
    cero = np.zeros(4, bool)
    assert list(E.q_a_fp16(u, 0, cero)) == [0, 0x7BFF, 0x7BFF, 0x7BFF]
    assert list(E.q_a_fp16(u, -120, cero)) == [0, 0, 0, 0]
    assert list(E.q_a_fp16(u, -40, ~cero)) == [0x8000, 0x9000, 0xBC00, 0xFBFF]


def test_fp16_redondea_como_numpy():
    rng = np.random.default_rng(10)
    u = rng.integers(1 << 29, 1 << 53, 4000).astype(np.uint64)
    for e0 in (-60, -50, -45, -38):
        esperado = np.ldexp(u.astype(np.float64), e0).astype(np.float16)
        sirve = np.isfinite(esperado) & (np.abs(esperado) >= 2.0**-14)
        bits = E.q_a_fp16(u, e0, np.zeros(u.size, bool))
        assert np.array_equal(bits[sirve], esperado.view(np.uint16)[sirve])


def test_reciproco_sin_division():
    rng = np.random.default_rng(11)
    sn = np.concatenate(
        [rng.integers(1 << 31, 1 << 32, 20000), [1 << 31, (1 << 32) - 1]]
    )
    peor = max(abs(E.reciproco_q30(int(s)) * int(s) / 2.0**62 - 1) for s in sn)
    print(f"\nreciproco: error relativo maximo {peor:.3e}")
    assert peor < 2.0**-28
    assert all(E.reciproco_q30(int(s)) <= 1 << 31 for s in sn)


@pytest.mark.parametrize("bs", [2, 3, 16, 24, 100, 4096])
def test_magia_de_la_pagina(bs):
    m = E.magia_bs(bs)
    tok = np.random.default_rng(bs).integers(0, E.POS_MAX, 100000)
    assert np.array_equal((tok * m) >> 32, tok // bs)


# El fuente del kernel en CPU: todo menos el tramo PTX-INICIO..PTX-FIN, que se cambia
# por este emulador. Cada hilo es una fibra; mma, ldmatrix y shfl se resuelven cuando
# los 32 hilos del warp llegaron a la instruccion, la barrera cuando llegaron los 128.
# cp.async copia al emitir (perezoso = 0) o recien en el wait_group (perezoso = 1).
# Los arreglos van entre paginas sin permisos y el binario se arma con UBSan: salirse
# de un arreglo, una carga desalineada o un desborde con signo cortan la corrida.
_PRELUDIO = r"""
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(n)
#define __shared__
#define __align__(n)
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
static inline long long min(long long a, long long b) { return a < b ? a : b; }
static inline long long max(long long a, long long b) { return a > b ? a : b; }
static inline int __clz(int x) { return x ? __builtin_clz((unsigned)x) : 32; }
static inline int __clzll(long long x) { return x ? __builtin_clzll(x) : 64; }
static inline unsigned __umulhi(unsigned a, unsigned b) {
    return (unsigned)(((unsigned long long)a * b) >> 32);
}
struct Dim3 { int x, y, z; };
static Dim3 threadIdx, blockIdx;
alignas(64) unsigned char sm[1 << 17];
static long long sm_bytes, pool_bytes;
static const unsigned char* pool0;
static void fallo(const char* m) {
    fprintf(stderr, "emulador de warp: %s\n", m);
    exit(2);
}

enum { CORRE, EN_MMA, EN_LDM, EN_SHFL, EN_BARRERA, FIN };
struct Copia { unsigned char* dst; const unsigned char* src; int cp, n; };
struct Hilo {
    ucontext_t ctx;
    int estado, x, mascara;
    unsigned a[4], b[2], *r;
    int* c;
    const unsigned char* p;
    std::vector<Copia> abierto;
    std::vector<std::vector<Copia>> grupos;
};
static Hilo hilos[128];
static ucontext_t planificador;
static int actual, perezoso;

static void ceder(int e) {
    hilos[actual].estado = e;
    swapcontext(&hilos[actual].ctx, &planificador);
}
static void hacer(const Copia& k) {
    memcpy(k.dst, k.src, k.n);
    memset(k.dst + k.n, 0, k.cp - k.n);
}
static void copiar(void* dst, const void* src, int cp, int n) {
    unsigned char* d = (unsigned char*)dst;
    const unsigned char* s = (const unsigned char*)src;
    if (d < sm || d + cp > sm + sm_bytes || (d - sm) % cp) fallo("cp.async: destino");
    if (n != 0 && n != cp) fallo("cp.async: bytes de origen");
    if ((s - pool0) % cp) fallo("cp.async: origen desalineado");
    if (n && (s < pool0 || s + n > pool0 + pool_bytes)) fallo("cp.async: pool");
    const Copia k{d, s, cp, n};
    if (perezoso) hilos[actual].abierto.push_back(k); else hacer(k);
}
static void esperar(size_t quedan) {
    Hilo& h = hilos[actual];
    while (h.grupos.size() > quedan) {
        for (const Copia& k : h.grupos.front()) hacer(k);
        h.grupos.erase(h.grupos.begin());
    }
}
static inline void sk44_cp16(void* d, const void* s, int n) { copiar(d, s, 16, n); }
static inline void sk44_cp4(void* d, const void* s, int n) { copiar(d, s, 4, n); }
static inline void sk44_cerrar() {
    Hilo& h = hilos[actual];
    h.grupos.push_back(h.abierto);
    h.abierto.clear();
}
static inline void sk44_esperar1() { esperar(1); }
static inline void sk44_esperar0() { esperar(0); }
static inline void sk44_ldmatrix(unsigned* r, const void* p) {
    hilos[actual].r = r;
    hilos[actual].p = (const unsigned char*)p;
    ceder(EN_LDM);
}
static inline void sk44_mma(int* c, const unsigned* a, const unsigned* b) {
    Hilo& h = hilos[actual];
    memcpy(h.a, a, 16);
    memcpy(h.b, b, 8);
    h.c = c;
    ceder(EN_MMA);
}
static inline int sk44_bfly(int x, int mascara) {
    Hilo& h = hilos[actual];
    h.x = x;
    h.mascara = mascara;
    ceder(EN_SHFL);
    return h.x;
}
static inline void __syncthreads() { ceder(EN_BARRERA); }

// mma m16n8k32 s8 con el layout medido (mma_layout.py): t = lane, per = 4.
static void resolver_mma(Hilo* w) {
    int A[16][32], B[32][8];
    for (int t = 0; t < 32; ++t)
        for (int j = 0; j < 4; ++j) {
            for (int r = 0; r < 4; ++r)
                A[2 * (t / 4) + (r & 1)][(t % 4) * 8 + (r >> 1) * 4 + j] =
                    (int8_t)(w[t].a[r] >> (8 * j));
            for (int r = 0; r < 2; ++r)
                B[(t % 4) * 8 + r * 4 + j][t / 4] = (int8_t)(w[t].b[r] >> (8 * j));
        }
    for (int t = 0; t < 32; ++t)
        for (int e = 0; e < 4; ++e) {
            const int f = 2 * (t / 4) + (e >> 1), col = 2 * (t % 4) + (e & 1);
            long long s = w[t].c[e];
            for (int k = 0; k < 32; ++k) s += A[f][k] * B[k][col];
            if (s > INT32_MAX || s < INT32_MIN) fallo("mma: satura");
            w[t].c[e] = (int)s;
        }
}
// ldmatrix m8n8 x4 b16: el lane 8 m + i da la fila i de la matriz m (16 bytes); el
// hilo recibe de cada matriz los 4 bytes de la fila lane / 4, columna 4 (lane % 4).
static void resolver_ldm(Hilo* w) {
    for (int t = 0; t < 32; ++t)
        if (w[t].p < sm || w[t].p + 16 > sm + sm_bytes || (w[t].p - sm) % 16)
            fallo("ldmatrix: fila fuera de shared o desalineada");
    for (int t = 0; t < 32; ++t)
        for (int m = 0; m < 4; ++m)
            memcpy(&w[t].r[m], w[8 * m + t / 4].p + 4 * (t % 4), 4);
}
static void resolver_shfl(Hilo* w) {
    int x[32];
    for (int t = 0; t < 32; ++t) x[t] = w[t].x;
    for (int t = 0; t < 32; ++t) w[t].x = x[(t ^ w[t].mascara) & 31];
}
static void (*cuerpo)();
static void entrada() {
    cuerpo();
    ceder(FIN);
}
static void correr_bloque() {
    enum { PILA = 1 << 18 };
    static std::vector<char> pilas(128 * PILA);
    for (int i = 0; i < 128; ++i) {
        Hilo& h = hilos[i];
        h.estado = CORRE;
        h.abierto.clear();
        h.grupos.clear();
        getcontext(&h.ctx);
        h.ctx.uc_stack.ss_sp = &pilas[(size_t)i * PILA];
        h.ctx.uc_stack.ss_size = PILA;
        h.ctx.uc_link = nullptr;
        makecontext(&h.ctx, entrada, 0);
    }
    for (;;) {
        for (int i = 0; i < 128; ++i)
            if (hilos[i].estado == CORRE) {
                actual = i;
                threadIdx.x = i;
                swapcontext(&planificador, &hilos[i].ctx);
            }
        int avance = 0, fin = 0, barrera = 0;
        for (int w = 0; w < 4; ++w) {
            Hilo* hw = hilos + 32 * w;
            const int e = hw[0].estado;
            for (int t = 1; t < 32; ++t)
                if (hw[t].estado != e) fallo("el warp no llega junto a la instruccion");
            if (e == EN_BARRERA) { ++barrera; continue; }
            if (e == FIN) { ++fin; continue; }
            if (e == EN_MMA) resolver_mma(hw);
            if (e == EN_LDM) resolver_ldm(hw);
            if (e == EN_SHFL) resolver_shfl(hw);
            for (int t = 0; t < 32; ++t) hw[t].estado = CORRE;
            avance = 1;
        }
        if (fin == 4) return;
        if (barrera == 4) {
            for (int i = 0; i < 128; ++i) hilos[i].estado = CORRE;
            avance = 1;
        }
        if (!avance) fallo("barrera a la que no llegan todos los hilos");
    }
}
"""

_PROGRAMA = r"""
static struct {
    signed char *Q, *pool;
    int *mqb, *dcap, *idx, *t2r, *bt, *refs;
    unsigned short* out;
    int T, BS, MBS, BLK, BTS, NREQ, NB, bytes;
} g;
static void kernel() {
    sk44_qsa_decode(g.Q, g.mqb, g.dcap, g.pool, g.idx, g.t2r, g.bt, g.refs, g.out,
                    g.BS, g.MBS, g.BLK, g.BTS, g.NREQ, g.NB);
}
// Buffer entre dos paginas sin permisos, pegado a la de arriba: leer o escribir fuera
// del arreglo corta la corrida.
static void* reservar(size_t n) {
    const size_t pag = sysconf(_SC_PAGESIZE), tot = (n + pag - 1) / pag * pag;
    void* m = mmap(nullptr, tot + 2 * pag, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) fallo("mmap");
    unsigned char* p = (unsigned char*)m;
    mprotect(p, pag, PROT_NONE);
    mprotect(p + pag + tot, pag, PROT_NONE);
    return p + pag + tot - n;
}
static void* leer(FILE* f, size_t n) {
    void* p = reservar(n);
    if (fread(p, 1, n, f) != n) fallo("entrada corta");
    return p;
}
int main(int, char** argv) {
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(&g.T, 4, 8, f) != 8) fallo("entrada");
    perezoso = atoi(argv[3]);
    g.Q = (signed char*)leer(f, (size_t)g.T * 16 * QD);
    g.mqb = (int*)leer(f, (size_t)g.T * 64);
    g.dcap = (int*)leer(f, (size_t)g.T * 64);
    g.pool = (signed char*)leer(f, g.bytes);
    g.idx = (int*)leer(f, (size_t)g.T * NIDX * 4);
    g.t2r = (int*)leer(f, (size_t)g.T * 4);
    g.bt = (int*)leer(f, (size_t)g.NREQ * g.BTS * 4);
    g.refs = (int*)leer(f, 8);
    fclose(f);
    g.out = (unsigned short*)reservar((size_t)g.T * 16 * QD * 2);
    memset(g.out, 0xEE, (size_t)g.T * 16 * QD * 2);
    pool0 = (const unsigned char*)g.pool;
    pool_bytes = g.bytes;
    sm_bytes = SK44_SHARED;
    cuerpo = kernel;
    for (blockIdx.x = 0; blockIdx.x < g.T; ++blockIdx.x)
        for (blockIdx.y = 0; blockIdx.y < NH; ++blockIdx.y) {
            memset(sm, 0xA5, sizeof sm);
            correr_bloque();
        }
    f = fopen(argv[2], "wb");
    fwrite(g.out, 2, (size_t)g.T * 16 * QD, f);
    fclose(f);
    return 0;
}
"""


@pytest.fixture(scope="module")
def fuente_en_cpu(tmp_path_factory):
    """Ejecutable con el fuente del kernel sobre el emulador de warp."""
    if shutil.which("g++") is None:
        pytest.skip("necesita g++")
    texto = FUENTE.read_text()
    cuerpo, cortes = re.subn(r"// PTX-INICIO.*?// PTX-FIN\n", "", texto, flags=re.S)
    assert cortes == 1 and "asm" not in cuerpo
    carpeta = tmp_path_factory.mktemp("sk44_cpu")
    (carpeta / "sk44_cpu.cpp").write_text(_PRELUDIO + cuerpo + _PROGRAMA)
    orden = ["g++", "-std=c++17", "-O1", "-g", "-fsanitize=undefined"]
    orden += ["-fno-sanitize-recover=all", "-o", "sk44_cpu", "sk44_cpu.cpp"]
    subprocess.run(orden, cwd=carpeta, check=True, capture_output=True, text=True)
    return carpeta


def _correr_fuente(carpeta, args, perezoso):
    q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk = args
    mbs = E.magia_bs(bs)
    cab = [q8.shape[0], bs, mbs - (mbs >> 31 << 32), blk, bt.shape[1], bt.shape[0]]
    cab += [pool.size // blk, pool.size]
    partes = [np.array(cab, np.int32), q8, mqb, dcap, pool, idx, t2r, bt, refs]
    (carpeta / "entrada.bin").write_bytes(b"".join(p.tobytes() for p in partes))
    orden = ["./sk44_cpu", "entrada.bin", "salida.bin", str(perezoso)]
    r = subprocess.run(orden, cwd=carpeta, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return np.fromfile(carpeta / "salida.bin", np.uint16).reshape(q8.shape)


def caso_del_fuente():
    """Tres tokens: lista llena, corta con keys que no valen y pedido inexistente."""
    caso = E.caso_sintetico(12, tokens=3, seq=2500, temp=2.0)
    q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk = caso["args"]
    idx, t2r, bt = idx.copy(), t2r.copy(), bt.copy()
    idx[1, 40:] = -1
    idx[1, 7:10] = [1 << 30, (bt.shape[1] - 1) * bs + 1, -5]
    bt[1, 3] = caso["nb"]
    t2r[2] = 5
    return q8, mqb, dcap, pool, idx, t2r, bt, refs, bs, blk


@pytest.mark.parametrize("perezoso", [0, 1])
def test_fuente_del_kernel_en_cpu(fuente_en_cpu, perezoso):
    """El .cu, con el tramo PTX emulado, escribe los bits de la emulacion."""
    args = caso_del_fuente()
    assert args[0].dtype == np.int8 and args[3].dtype == np.int8
    assert all(args[i].dtype == np.int32 for i in (1, 2, 4, 5, 6, 7))
    esperado = E.sk44_emu(*args)
    assert esperado[0].any() and esperado[1].any() and not esperado[2].any()
    assert np.array_equal(_correr_fuente(fuente_en_cpu, args, perezoso), esperado)


@pytest.mark.parametrize(
    "forma",
    [
        {"tokens": 9, "seq": 2600, "temp": 2.0},
        {"tokens": 1, "seq": 700, "bs": 24, "keys": 600},
        {"tokens": 1, "seq": 500, "temp": 64.0},
        {"tokens": 1, "seq": 400, "keys": 1},
    ],
    ids=["decode_9_tokens", "bloque_24", "un_pico", "una_key"],
)
def test_fuente_del_kernel_en_cpu_otras_formas(fuente_en_cpu, forma):
    """Geometria de decode (9 x 2 bloques), BS que no es potencia de 2 y extremos."""
    args = E.caso_sintetico(13, **forma)["args"]
    assert np.array_equal(_correr_fuente(fuente_en_cpu, args, 1), E.sk44_emu(*args))
