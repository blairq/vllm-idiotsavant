# SPDX-License-Identifier: Apache-2.0
"""El auditor de PTX cuenta toda instruccion flotante de una entrada.

Un kernel entero deja de serlo en silencio cuando el compilador mete punto flotante. El
auditor tiene que verlo este donde este: detras de un predicado, dentro de un bloque de
asm en linea o en una funcion que la entrada llama.

    pytest -q tests/idiotsavant/test_ptx_sin_fp.py        # sin GPU y sin nvcc
"""

import importlib.util
import pathlib

_RUTA = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/ptx_sin_fp.py"
_spec = importlib.util.spec_from_file_location("ptx_sin_fp", _RUTA)
ptx_sin_fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ptx_sin_fp)

PTX = """
.version 8.5
.target sm_86
.address_size 64

.func  (.param .b32 func_retval0) ayuda(
    .param .b32 ayuda_param_0
)
{
    .reg .f32 %f<3>;
    rsqrt.approx.ftz.f32 %f2, %f1;
    ret;
}

.visible .entry entero(
    .param .u64 entero_param_0
)
{
    .reg .b32 %r<9>;
    ld.global.nc.u32 %r1, [%rd1];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r1,%r2}, {%r3}, {%r4}, {%r5,%r6};
    @%p1 add.s32 %r2, %r1, 1;
    st.global.u32 [%rd1], %r2;
    ret;
}

.visible .entry mezcla(
    .param .u64 mezcla_param_0
)
{
    .reg .f32 %f<9>;
    ld.global.f32 %f1, [%rd1];
    @%p1 mul.ftz.f32 %f2, %f1, %f1;
    cvt.rn.f64.u64 %fd1, %rd2;
    setp.lt.ftz.f32 %p2, %f1, %f2;
    {add.f16x2 %r1, %r2, %r3; }
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1}, {%r1}, {%r2}, {%f3};
    call.uni (retval0),
    ayuda,
    (param0);
    ret;
}
"""


def test_entrada_entera_da_cero():
    r = ptx_sin_fp.auditar(PTX)["entero"]
    assert r["total"] == 0 and r["f64"] == 0


def test_cuenta_predicadas_asm_en_linea_y_funciones_llamadas():
    r = ptx_sin_fp.auditar(PTX)["mezcla"]
    assert r["aritmetica"] == 3  # mul predicada, add en asm en linea, rsqrt de ayuda
    assert r["conversion"] == 1 and r["f64"] == 1
    assert r["comparacion"] == 1 and r["tensor"] == 1 and r["movimiento"] == 1


def test_contrato_es_un_maximo_por_clase():
    c = ptx_sin_fp.contratos("// PTX-FP entero: 0\n// PTX-FP mezcla: aritmetica=3\n")
    assert all(n == 0 for n in c["entero"].values())
    r = ptx_sin_fp.auditar(PTX)["mezcla"]
    assert [k for k in ptx_sin_fp.CLASES if r[k] > c["mezcla"][k]] == [
        "conversion",
        "comparacion",
        "tensor",
        "movimiento",
    ]
