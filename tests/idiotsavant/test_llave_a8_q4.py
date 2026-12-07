# SPDX-License-Identifier: Apache-2.0
"""Fila ``llave A8`` (tools/idiotsavant/qwen4_looped/llave_a8_q4.py) sobre registros
armados con el formato del servidor (sin placa ni modelo).

Que garantiza: ok solo si q4-w4r368 (el de --a8 por defecto) es el modelo servido, los dos rangos validaron el
checkpoint con las cuentas por familia del config (30 GDN, 10 QSA, 40 MoE en
q4-w4r368) y en los dos corrieron la primera entrada int8 y el primer MoE A8. Un rango
que falta, una familia corta, el modelo sin rotar o el aviso de "no es entrada_q4"
dan MAL.

    pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \
        tests/idiotsavant/test_llave_a8_q4.py
"""

import pathlib
import sys

sys.path.insert(
    0,
    str(pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"),
)

import llave_a8_q4 as ll  # noqa: E402
import candado_gpu  # noqa: E402

TIPOS = (["linear_attention"] * 3 + ["full_attention"]) * 10
CFG = {"text_config": {"layer_types": TIPOS, "num_experts": 256}}
ARGS = (
    "(APIServer pid=1) INFO 12-06 [utils.py:1] non-default args: {'model_tag': "
    "'/home/u/datos/{m}', 'tensor_parallel_size': 2}\n"
)


def _validado(
    r,
    cuentas="in_proj_qkvz=30 in_proj_ba=30 qkv_proj=10 "
    "index_qk_proj=10 o_proj=10 out_proj=30 moe=40",
    sueltas=1,
):
    return (
        f"(Worker_TP{r} pid=9) INFO 12-06 [a8_q4.py:1] [Q4 A8] rango {r}: checkpoint "
        f"entrada_q4 v2 validado (signos de la semilla 20260924); int8 rotado en "
        f"{cuentas}; escalas unificadas, cambio maximo 1.10e-02; sin unificar: "
        f"{sueltas} model.layers.0.linear_attn (2.5e-01)\n"
    )


def _corrio(r):
    return (
        f"(Worker_TP{r} pid=9) INFO [a8_q4.py:2] [Q4 A8] rango {r}: primera entrada "
        f"int8 rotada (SK-42bf) (2048 filas)\n"
        f"(Worker_TP{r} pid=9) INFO [a8_q4.py:3] [Q4 A8] rango {r}: primer MoE A8 "
        f"(SK-42bfr + SK-23bf) (2048 filas)\n"
    )


def _log(m="q4-w4r368", rangos=(0, 1), **kw):
    return ARGS.replace("{m}", m) + "".join(
        _validado(r, **kw) + _corrio(r) for r in rangos
    )


def test_esperado():
    assert ll.esperado(CFG) == {
        "in_proj_qkvz": 30,
        "in_proj_ba": 30,
        "out_proj": 30,
        "qkv_proj": 10,
        "index_qk_proj": 10,
        "o_proj": 10,
        "moe": 40,
    }


def test_ok():
    ok, fila = ll.revisar(_log(), CFG)
    assert ok, fila
    assert fila.startswith("llave A8     ok ") and "pares sin unificar [1, 1]" in fila


def test_mal():
    assert not ll.revisar(_log(m="q4-w4"), CFG)[0]
    assert not ll.revisar(_log(rangos=(0,)), CFG)[0]
    corta = (
        "in_proj_qkvz=30 in_proj_ba=30 qkv_proj=10 index_qk_proj=10 o_proj=9 "
        "out_proj=30 moe=40"
    )
    assert not ll.revisar(_log(cuentas=corta), CFG)[0]
    sin_correr = ARGS.replace("{m}", "q4-w4r368") + _validado(0) + _validado(1)
    assert not ll.revisar(sin_correr, CFG)[0]
    aviso = "[Q4 A8] VLLM_Q4_A8=1 pero el checkpoint no es entrada_q4\n"
    assert not ll.revisar(_log() + aviso, CFG)[0]


def test_real_si_esta():
    cfg = candado_gpu.datos() / "q4-w4r368/config.json"
    if cfg.exists():
        import json

        e = ll.esperado(json.loads(cfg.read_text()))
        assert e["in_proj_qkvz"] == 30 and e["qkv_proj"] == 10 and e["moe"] == 40


def test_otro_checkpoint_con_modelo(tmp_path):
    """Con --modelo la fila busca ESE checkpoint en el registro: q4-w4r368 servido da
    ok contra q4-w4r368 y MAL contra otro (y al reves); sin --modelo se espera
    q4-w4r368 (el borrado q4-w4r da MAL); revisar_a8 lee el config de la carpeta
    pedida."""
    import json

    ok, fila = ll.revisar(_log(m="q4-w4r368"), CFG, "q4-w4r368")
    assert ok and "q4-w4r368 servido" in fila, fila
    assert ll.revisar(_log(m="q4-w4r368"), CFG)[0]
    assert not ll.revisar(_log(m="q4-w4r"), CFG)[0]
    assert not ll.revisar(_log(m="q4-w4r368"), CFG, "q4-w4r-otro")[0]
    assert not ll.revisar(_log(m="q4-w4r-otro"), CFG, "q4-w4r368")[0]

    class Panel:
        filas = []

        def anotar(self, f):
            self.filas.append(f)

    ck = tmp_path / "q4-w4r368"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps(CFG))
    log = tmp_path / "servidor.log"
    log.write_text(_log(m="q4-w4r368"))
    p = Panel()
    ll.revisar_a8(log, p, tmp_path / "datos_sin_q4w4r", "base", ck)
    assert p.filas[-1].startswith("llave A8     ok ")
