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


SASS = """
Fatbin elf code:
================
arch = sm_86

		Function : entero
	.headerflags	@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM86"
        /*0000*/         MOV R1, c[0x0][0x28] ; /* 0x00000a0000017a02 */
        /*0010*/         IMMA.16832.S8.S8.SAT R4, R8.reuse.ROW, R2.COL, R4 ;
        /*0020*/         @!P0 IADD3 R0, R0, 0x1, RZ ; /* 0x0000000100008810 */
        /*0030*/         EXIT ; /* 0x000000000000794d */
		Function : divide
        /*0000*/         I2F.U32.RP R0, R5 ; /* 0x0000000500007306 */
        /*0010*/         MUFU.RCP R0, R0 ; /* 0x0000000000007308 */
        /*0020*/         @P0 F2I.FTZ.U32.TRUNC.NTZ R3, R0 ; /* 0x000000000003b305 */
        /*0030*/         HMMA.16816.F32 R8, R4.reuse.ROW, R2.COL, R8 ;
        /*0040*/         FFMA R2, R3, R4, R2 ; /* 0x0000000403027223 */
        /*0050*/         IMAD.HI.U32 R2, R3, R5, R2 ; /* 0x0000000503027c27 */
"""


def test_division_entera_del_ptx_se_cuenta_aparte():
    ptx = PTX.replace("add.s32 %r2, %r1, 1;", "div.u32 %r2, %r1, %r3;")
    r = ptx_sin_fp.auditar(ptx)["entero"]
    assert r["division"] == 1 and r["f64"] == 0
    assert ptx_sin_fp.clase("rem.s64") == "division"
    assert ptx_sin_fp.clase("div.approx.ftz.f32") == "aritmetica"


def test_sass_cuenta_por_funcion_y_no_confunde_enteros():
    r = ptx_sin_fp.auditar_sass(SASS)
    assert [r["entero"][c] for c in ptx_sin_fp.CLASES_SASS] == [0, 0, 0]
    assert [r["divide"][c] for c in ptx_sin_fp.CLASES_SASS] == [2, 2, 1]
    assert r["divide"]["ops"]["F2I.FTZ.U32.TRUNC.NTZ"] == 1  # con predicado delante


def test_contrato_sass_tiene_sus_clases():
    texto = "// SASS-FP divide: aritmetica=2 conversion=1\n// PTX-FP divide: 0\n"
    c = ptx_sin_fp.contratos(texto, "SASS-FP", ptx_sin_fp.CLASES_SASS)["divide"]
    r = ptx_sin_fp.auditar_sass(SASS)["divide"]
    assert ptx_sin_fp.veredicto(r, c, ptx_sin_fp.CLASES_SASS, True) == (
        "SUPERA conversion,tensor",
        True,
    )
    assert ptx_sin_fp.veredicto(r, None, ptx_sin_fp.CLASES_SASS, True)[1]
    assert not ptx_sin_fp.veredicto(r, None, ptx_sin_fp.CLASES_SASS, False)[1]
    assert "divide" in ptx_sin_fp.contratos(texto)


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
