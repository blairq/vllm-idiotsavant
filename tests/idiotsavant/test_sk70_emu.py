# SPDX-License-Identifier: Apache-2.0
"""Emulacion de sk70_gdn_decode1 (GDN de Qwen4 en decode, un token, TP=2) en CPU.

Que garantiza:

- `sk70_emu` (la especificacion del kernel) queda cerca de la cuenta de la cadena de
  hoy (conv + recurrencia + norma de Triton) hecha en fp64 con los mismos redondeos a
  bf16 entre kernels, y el error no crece en 64 pasos seguidos sobre el mismo estado.
  Las cotas y lo medido estan en `COTAS`. No es bit a bit con Triton (otras funciones
  de exp, 1/sqrt y otro orden de sumas; Triton ademas redondea cada producto de la conv
  a bf16).
- El FUENTE del kernel, compilado para CPU con el emulador de warp de test_sk50_emu
  (fibras; shfl y barreras se resuelven cuando llega el warp o el bloque), escribe los
  mismos bits que `sk70_emu` en la salida, el estado y el estado de la conv, con los
  bloques corridos en tres ordenes (el "ultimo bloque" cambia y el resultado no), deja
  el contador en cero y no escribe estado en la fila de relleno.

Como correr:
    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_sk70_emu.py
Con `-s` se ven los errores medidos. Necesita g++ para la prueba del fuente.
"""

import importlib.util
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

import test_sk50_emu as base

RAIZ = pathlib.Path(__file__).resolve().parents[2]
_ruta = RAIZ / "tools/idiotsavant/qwen4_looped/sk70_emu.py"
_spec = importlib.util.spec_from_file_location("sk70_emu", _ruta)
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

SQ = 6144 + 32 + 16  # qkvz | ba | ceros, como la salida del Marlin juntado
NB = 4  # bloques de estado

# Error relativo (norma) maximo contra el oraculo; al lado, lo medido al escribirlo.
COTAS = {
    "y_un_paso": 5e-3,  # 1.6e-3 (un ulp de bf16 en la salida es 3.9e-3)
    "estado_un_paso": 1e-6,  # 6.1e-8
    "y_64_pasos": 5e-3,  # 1.8e-3
    "estado_64_pasos": 1e-6,  # 8.7e-8
}


def a_bf16(x):
    return E.a_bf(np.asarray(x, np.float32))


def parametros(rng):
    return {
        "cw": a_bf16(rng.normal(0, 0.3, (E.DIM, 4))),
        "a_log": rng.uniform(-2, 1, E.NV).astype(np.float32),
        "dtb": E.bf(a_bf16(rng.normal(0, 1, E.NV))),
        "nw": E.bf(a_bf16(rng.uniform(0.5, 1.5, E.VD))),
    }


def estado(rng):
    return {
        "cs": a_bf16(rng.normal(0, 1, (NB, E.DIM, 3))),
        "st": rng.normal(0, 0.05, (NB, E.NV, E.VD, E.KD)).astype(np.float32),
    }


def fila(rng, n):
    x = np.zeros((n, SQ), np.uint16)
    x[:, :6144] = a_bf16(rng.normal(0, 1, (n, 6144)))
    x[:, 6144:6176] = a_bf16(rng.normal(0, 2, (n, 32)))
    return x


def nega(par):
    return (-np.exp(par["a_log"].astype(np.float64))).astype(np.float32)


def rel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def paso_emu(par, est, x, sidx):
    return E.gdn_decode1(x, x[:, 6144:], par["cw"], est["cs"], est["st"], sidx,
                         nega(par), par["dtb"], par["nw"])


def paso_oraculo(par, est, x, sidx):
    return E.oraculo(x, x[:, 6144:], par["cw"], est["cs"], est["st"], sidx,
                     par["a_log"], par["dtb"], par["nw"])


def test_un_paso_cerca_del_oraculo():
    rng = np.random.default_rng(1)
    par, est = parametros(rng), estado(rng)
    otro = {k: v.copy() for k, v in est.items()}
    x, sidx = fila(rng, 2), np.array([1, 3], np.int32)
    y = paso_emu(par, est, x, sidx)
    yo = paso_oraculo(par, otro, x, sidx)
    ey, es = rel(E.bf(y), yo), rel(est["st"][[1, 3]], otro["st"][[1, 3]])
    print(f"un paso: y {ey:.2e}, estado {es:.2e}")
    assert ey < COTAS["y_un_paso"] and es < COTAS["estado_un_paso"]
    assert np.array_equal(est["cs"], otro["cs"])  # el estado de la conv es exacto


def test_64_pasos_el_error_no_crece():
    rng = np.random.default_rng(2)
    par, est = parametros(rng), estado(rng)
    otro = {k: v.copy() for k, v in est.items()}
    sidx = np.array([2], np.int32)
    peor = 0.0
    for _ in range(64):
        x = fila(rng, 1)
        y = paso_emu(par, est, x, sidx)
        peor = max(peor, rel(E.bf(y), paso_oraculo(par, otro, x, sidx)))
    es = rel(est["st"][2], otro["st"][2])
    print(f"64 pasos: y peor {peor:.2e}, estado {es:.2e}")
    assert peor < COTAS["y_64_pasos"] and es < COTAS["estado_64_pasos"]


def test_quien_se_aleja_triton_o_sk70():
    """Los datos de test_sk70.py::test_contra_la_cadena_triton (semilla 11, 32 pasos):
    la emulacion de SK-70 y la cuenta de Triton (productos de la conv en bf16, el resto
    como el oraculo) contra el oraculo fp64. En la placa, SK-70 contra Triton dio y
    7.16e-03 y estado 4.05e-03 (2026-12-07); aca se ve de quien es esa distancia."""
    rng = np.random.default_rng(11)
    par, est = parametros(rng), estado(rng)
    exacto = {k: v.copy() for k, v in est.items()}
    triton = {k: v.copy() for k, v in est.items()}
    sidx = np.array([3], np.int32)
    peor = {"emu": 0.0, "triton": 0.0, "emu_triton": 0.0}
    for _ in range(32):
        x = fila(rng, 1)
        y = E.bf(paso_emu(par, est, x, sidx))
        yo = paso_oraculo(par, exacto, x, sidx)
        yt = E.oraculo(x, x[:, 6144:], par["cw"], triton["cs"], triton["st"], sidx,
                       par["a_log"], par["dtb"], par["nw"], productos_bf16=True)
        yt = E.bf(E.a_bf(yt.astype(np.float32)))  # Triton deja la salida en bf16
        peor["emu"] = max(peor["emu"], rel(y, yo))
        peor["triton"] = max(peor["triton"], rel(yt, yo))
        peor["emu_triton"] = max(peor["emu_triton"], rel(y, yt))
    es = {"emu": rel(est["st"][3], exacto["st"][3]),
          "triton": rel(triton["st"][3], exacto["st"][3]),
          "emu_triton": rel(est["st"][3], triton["st"][3])}
    for k in peor:
        print(f"32 pasos, {k}: y peor {peor[k]:.2e}, estado {es[k]:.2e}")
    assert peor["emu"] < COTAS["y_64_pasos"] and es["emu"] < COTAS["estado_64_pasos"]
    assert es["triton"] > 100 * es["emu"]  # la distancia es de Triton


def test_relleno_sale_en_cero_y_no_toca_estado():
    rng = np.random.default_rng(3)
    par, est = parametros(rng), estado(rng)
    antes = {k: v.copy() for k, v in est.items()}
    y = paso_emu(par, est, fila(rng, 1), np.array([0], np.int32))
    assert not y.any()
    assert all(np.array_equal(est[k], antes[k]) for k in est)


_PROGRAMA = r"""
static __device__ unsigned atomicAdd(unsigned* p, unsigned v) {
    const unsigned o = *p; *p = o + v; return o;
}
static inline void __threadfence() {}
template <class T> static inline T __ldcg(const T* p) { return *p; }
"""

_MAIN = r"""
static struct {
    unsigned short *qkvz, *cw, *cs, *y;
    float *st, *nega, *dtb, *nw, *o32;
    int* sidx;
    unsigned* cnt;
    int sq;
} g;
static void k70() {
    sk70_gdn_decode1(g.qkvz, g.qkvz + 6144, g.sq, g.cw, g.cs, 3 * 4096, 3, 1, g.st,
                     16 * 128 * 128, g.sidx, g.nega, g.dtb, g.nw, g.o32, g.cnt, g.y);
}
"""
# reservar() y leer() del programa de sk50 (buffers pegados a una pagina sin permisos)
_MAIN += "// Buffer alineado" + base._PROGRAMA.split("// Buffer alineado", 1)[1].split(
    "int main", 1)[0]
_MAIN += r"""
int main(int, char** argv) {
    int cab[3];
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(cab, 4, 3, f) != 3) fallo("entrada");
    const size_t N = cab[0], NBL = cab[1];
    g.sq = cab[2];
    orden = atoi(argv[3]);
    g.qkvz = (unsigned short*)leer(f, 2 * N * g.sq);
    g.cw = (unsigned short*)leer(f, 2 * 4096 * 4);
    g.cs = (unsigned short*)leer(f, 2 * NBL * 4096 * 3);
    g.st = (float*)leer(f, 4 * NBL * 16 * 128 * 128);
    g.sidx = (int*)leer(f, 4 * N);
    g.nega = (float*)leer(f, 4 * 16);
    g.dtb = (float*)leer(f, 4 * 16);
    g.nw = (float*)leer(f, 4 * 128);
    fclose(f);
    g.o32 = (float*)reservar(4 * N * 16 * 128);
    g.cnt = (unsigned*)reservar(4 * N * 8);
    memset(g.cnt, 0, 4 * N * 8);
    g.y = (unsigned short*)reservar(2 * N * 16 * 128);
    memset(g.y, 0xAB, 2 * N * 16 * 128);
    cuerpo = k70;
    nhilos = 256;
    const int nbl = (int)(64 * N);
    for (int i = 0; i < nbl; ++i) {
        int bl = orden == 1 ? nbl - 1 - i : i;
        if (orden == 2) bl = (int)(((size_t)i * 37 + 11) % nbl);  // 37 no divide a 64 N
        blockIdx.x = bl % 8;
        blockIdx.y = (bl / 8) % 8;
        blockIdx.z = bl / 64;
        correr_bloque();
    }
    f = fopen(argv[2], "wb");
    fwrite(g.y, 2, N * 16 * 128, f);
    fwrite(g.cs, 2, NBL * 4096 * 3, f);
    fwrite(g.st, 4, NBL * 16 * 128 * 128, f);
    fwrite(g.cnt, 4, N * 8, f);
    fclose(f);
    return 0;
}
"""


@pytest.fixture(scope="module")
def fuente_en_cpu(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("necesita g++")
    carpeta = tmp_path_factory.mktemp("sk70_cpu")
    texto = (base.CUDA / "sk70_gdn_decode1.cu").read_text()
    assert "asm" not in texto and "#include" not in texto
    partes = [base._PRELUDIO, _PROGRAMA, texto, _MAIN]
    (carpeta / "sk70_cpu.cpp").write_text("\n".join(partes))
    orden = ["g++", "-std=c++17", "-O1", "-g", "-ffp-contract=off"]
    orden += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    orden += ["-o", "sk70_cpu", "sk70_cpu.cpp"]
    r = subprocess.run(orden, cwd=carpeta, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return carpeta


def correr_fuente(carpeta, par, est, x, sidx, orden):
    n = x.shape[0]
    cab = np.array([n, NB, SQ], np.int32)
    datos = [cab, x, par["cw"], est["cs"], est["st"], sidx, nega(par),
             par["dtb"].astype(np.float32), par["nw"].astype(np.float32)]
    (carpeta / "entrada.bin").write_bytes(
        b"".join(np.ascontiguousarray(d).tobytes() for d in datos))
    r = subprocess.run(["./sk70_cpu", "entrada.bin", "salida.bin", str(orden)],
                       cwd=carpeta, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    crudo = (carpeta / "salida.bin").read_bytes()
    formas = (("y", np.uint16, (n, 16, 128)), ("cs", np.uint16, est["cs"].shape),
              ("st", np.float32, est["st"].shape), ("cnt", np.uint32, (n, 8)))
    sal, pos = {}, 0
    for nombre, tipo, forma in formas:
        cuenta = int(np.prod(forma))
        sal[nombre] = np.frombuffer(crudo, tipo, cuenta, pos).reshape(forma)
        pos += cuenta * np.dtype(tipo).itemsize
    assert pos == len(crudo)
    return sal


@pytest.mark.parametrize("orden", [0, 1, 2])
def test_fuente_en_cpu_igual_a_la_emulacion(fuente_en_cpu, orden):
    rng = np.random.default_rng(4)
    par, est = parametros(rng), estado(rng)
    x, sidx = fila(rng, 3), np.array([2, 0, 1], np.int32)  # el segundo es relleno
    sal = correr_fuente(fuente_en_cpu, par, est, x, sidx, orden)
    esp = {k: v.copy() for k, v in est.items()}
    y = paso_emu(par, esp, x, sidx)
    assert np.array_equal(sal["y"], y)
    assert np.array_equal(sal["cs"], esp["cs"])
    assert np.array_equal(sal["st"].view(np.uint32), esp["st"].view(np.uint32))
    assert not sal["cnt"].any()
    # el caso ejercita lo que dice: escribio estado de 1 y 2, no el de 0 ni el de 3
    assert not np.array_equal(esp["st"][[1, 2]], est["st"][[1, 2]])
    assert np.array_equal(sal["st"][[0, 3]], est["st"][[0, 3]])
    assert not sal["y"][1].any() and sal["y"][[0, 2]].any()
