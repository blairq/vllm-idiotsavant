# SPDX-License-Identifier: Apache-2.0
"""ar_q4 sin GPU: que capas toman la suma por P2P y la fila ``llave AR MoE``.

    .venv/bin/python -m pytest -q --noconftest -p no:cacheprovider \\
        tests/idiotsavant/test_ar_q4_cpu.py
"""

import pathlib
import shutil
import sys
from types import SimpleNamespace

import pytest

from vllm.idiotsavant import ar_q4
import candado_gpu  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[2]
DATOS = candado_gpu.datos()


def test_es_mtp():
    """La capa del MTP lleva el indice num_hidden_layers (mtp.py) y queda afuera."""
    assert not ar_q4.es_mtp("model.layers.39", 40)
    assert not ar_q4.es_mtp("language_model.model.layers.0", 40)
    assert ar_q4.es_mtp("mtp.layers.40", 40)
    assert ar_q4.es_mtp("model.mtp.layers.41", 40)


def _mlp(**kw):
    cfg = SimpleNamespace(skip_final_all_reduce=False, is_sequence_parallel=False,
                          dp_size=1, ep_size=1)
    base = dict(experts=SimpleNamespace(moe_config=cfg),
                replicate_shared_expert=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_motivo_no():
    assert ar_q4.motivo_no(_mlp(), 2) is None
    assert ar_q4.motivo_no(_mlp(q4_moe=True), 2) is None  # moe_q4 deja la suma afuera
    assert ar_q4.motivo_no(_mlp(), 1) is not None
    assert ar_q4.motivo_no(_mlp(replicate_shared_expert=True), 2) is not None
    assert ar_q4.motivo_no(_mlp(experts=None), 2) is not None
    sp = _mlp()
    sp.experts.moe_config.is_sequence_parallel = True
    assert ar_q4.motivo_no(sp, 2) is not None


# ------------------------------------------------- fila "llave AR MoE" de pruebas_q4


def _revisar():
    sys.path.insert(0, str(RAIZ / "tools" / "idiotsavant" / "qwen4_looped"))
    import llaves_q4
    import pruebas_q4

    servido = DATOS / llaves_q4.CANDIDATA["modelo"] / "config.json"
    if not servido.exists():
        pytest.skip(f"sin {servido}")

    return pruebas_q4.revisar_ar_moe_i8


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, t):
        self.filas.append(t)


def _log(tmp_path, capas=(40, 40), excl=(), i8=(0, 1), extra=""):
    lineas = [f"(Worker pid=1) INFO [ar_q4.py:1] [Q4 AR MoE] P2P listo (rank {r}, "
              f"{c} capas, 4352 KB por ranura, int8 desde 64 filas)"
              for r, c in enumerate(capas)]
    lineas += [f"(Worker pid=1) INFO [Q4 AR MoE] mtp.layers.40: capa del MTP "
               f"excluida (rank {r}), sigue la suma del runner" for r in excl]
    lineas += [f"(Worker pid=1) INFO [Q4 AR MoE] primera suma int8 por P2P "
               f"(rank {r}, 2048 filas)" for r in i8]
    p = tmp_path / "servidor.log"
    p.write_text("\n".join(lineas) + "\n" + extra)
    return p


@pytest.mark.parametrize("modo, kw, ok", [
    ("base", {}, True),
    ("base", {"capas": (40, 39)}, False),                   # falta una capa
    ("base", {"i8": (0,)}, False),                          # un rango sin int8
    ("base", {"extra": "[Q4 AR MoE] P2P desactivado, x"}, False),
    ("base", {"extra": "[Q4 AR MoE] model.layers.3: no se puede (x)"}, False),
    ("mtp2", {"excl": (0, 1)}, True),                       # MTP excluida en los dos
    ("mtp2", {}, False),                                    # MTP sin excluir
    ("mtp2", {"excl": (0,)}, False),                        # solo un rango
    ("mtp2", {"capas": (41, 41)}, False),                   # la MTP tomo el op
    ("base", {"excl": (0, 1)}, False),                      # sin MTP no hay que excluir
    ("dflash", {}, True),                                   # el borrador es qwen3 denso
])
def test_revisar_ar_moe_i8(tmp_path, modo, kw, ok):
    if modo.startswith("mtp") and not (DATOS / "q4-w4-mtp" / "config.json").exists():
        pytest.skip("sin datos/q4-w4-mtp/config.json")
    revisar = _revisar()
    panel = _Panel()
    if ok:
        revisar(_log(tmp_path, **kw), panel, DATOS, modo)
        assert panel.filas[-1].startswith("llave AR MoE ok")
    else:
        with pytest.raises(SystemExit):
            revisar(_log(tmp_path, **kw), panel, DATOS, modo)
        assert panel.filas[-1].startswith("llave AR MoE MAL")


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="sin nvcc")
def test_tope_de_espera_solo_con_la_definicion():
    """Sin TOPE_ESPERA_NS el kernel no lleva reloj ni trap (el validado); con la
    definicion, los dos kernels esperan con tope."""
    from vllm.idiotsavant.kernels.ptx_lab import Kernel

    for entrada in ("sk24bf_ar", "sk24bf_ar_i8"):
        sin = Kernel("sk24bf_ar_p2p.cu", entrada, defs=["-DHILOS=256"]).ptx()
        con = Kernel("sk24bf_ar_p2p.cu", entrada,
                     defs=["-DHILOS=256", "-DTOPE_ESPERA_NS=1000000000ULL"]).ptx()
        assert "globaltimer" not in sin and "trap" not in sin
        assert "globaltimer" in con and "trap" in con
