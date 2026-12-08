# SPDX-License-Identifier: Apache-2.0
"""VLLM_Q4_PREFIJO (DECISIONES 53): la caché de prefijos del Qwen4 por la rejilla de
2048, en CPU.

* La rejilla: con bloque 4096 y 2048 tokens por paso, el ``_mamba_block_aligned_split``
  real corta el prefill en los mismos trozos que sin caché (0, 2048, 4096...), desde
  0 y desde un acierto; con el bloque de hoy (2080) no (por eso 4096).
* El tope: con la llave, un gestor de KV híbrido real (atención completa + Mamba en
  modo align, bloque 4096) guarda solo los bloques del prompt y el turno siguiente
  acierta hasta el último bloque entero del prompt; apagada, guarda también los
  bloques hechos por decode, como upstream.
* La validación al arrancar (``prefijo_q4.motivos``) y la rama del planificador
  bajo la llave.
* Herramientas: ``servir_q4.sh`` (apagado igual que antes), la llave ``--prefijo``,
  la fila ``llave prefijo`` y las cuentas de ``prefijo_turnos_q4.py``.
* Bloque 4096 en lo que depende del bloque: las mágicas de la KV int8 de la QSA y el
  anillo del indexador.
"""

import pathlib
import re
import sys
from types import SimpleNamespace

import pytest
import torch

RAIZ = pathlib.Path(__file__).resolve().parents[2]
HERR = RAIZ / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(HERR))

import llave_prefijo_q4 as llave  # noqa: E402
import llaves_q4  # noqa: E402
import prefijo_turnos_q4 as turnos  # noqa: E402

from vllm.idiotsavant import prefijo_q4  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request  # noqa: E402

PASO = 2048
BLOQUE = 4096


# --- La rejilla ---


def _split(request, num_new: int, bloque: int) -> int:
    """El ``Scheduler._mamba_block_aligned_split`` real sobre un self mínimo: un
    pedido por vez, sin especular y sin ``prefix_match_unit``."""
    stub = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=bloque),
        use_eagle=False,
        use_eagle_preserves_target_kv_cache=False,
        max_num_scheduled_tokens=PASO,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=False,
        hash_block_size=bloque,
        mamba_has_prefill_checkpoint_blocks=False,
    )
    return Scheduler._mamba_block_aligned_split(stub, request, num_new)


def _fines(largo: int, desde: int, bloque: int) -> list[int]:
    """Fines de los trozos del prefill de ``largo`` tokens empezando en ``desde``."""
    req = SimpleNamespace(num_computed_tokens=desde, num_prompt_tokens=largo,
                          num_tokens=largo, shared_prefix_boundary=0)
    fines = []
    while req.num_computed_tokens < largo:
        n = _split(req, min(PASO, largo - req.num_computed_tokens), bloque)
        assert n > 0
        req.num_computed_tokens += n
        fines.append(req.num_computed_tokens)
    return fines


def _rejilla(largo: int, desde: int) -> list[int]:
    return [min(x, largo) for x in range(desde + PASO, largo + PASO, PASO)]


@pytest.mark.parametrize("largo", [9_000, 20_011, 38_348, 131_071])
@pytest.mark.parametrize("desde", [0, BLOQUE, 4 * BLOQUE, 9 * BLOQUE])
def test_con_bloque_4096_los_trozos_son_los_de_sin_cache(largo, desde):
    if desde >= largo:
        pytest.skip("acierto más allá del prompt")
    assert _fines(largo, desde, BLOQUE) == _rejilla(largo, desde)


def test_un_acierto_lee_los_mismos_trozos_que_releyendo():
    frio = _fines(38_348, 0, BLOQUE)
    caliente = _fines(38_348, 9 * BLOQUE, BLOQUE)
    assert caliente == [x for x in frio if x > 9 * BLOQUE]


def test_con_el_bloque_de_hoy_no_es_la_rejilla():
    """Con 2080 el modo align mete trozos de 32 (2048 -> 2080): otra cuenta."""
    fines = _fines(9_000, 0, 2080)
    assert fines != _rejilla(9_000, 0)
    assert 2080 in fines


# --- El tope del gestor de KV ---

_hash_listo = False


def _pedido(rid: str, ids: list[int]) -> Request:
    global _hash_listo
    if not _hash_listo:
        init_none_hash(sha256)
        _hash_listo = True
    sp = SamplingParams(max_tokens=1 << 20)
    sp.update_from_generation_config({}, 1)
    return Request(request_id=rid, prompt_token_ids=ids, sampling_params=sp,
                   pooling_params=None, mm_features=None,
                   block_hasher=get_request_block_hasher(BLOQUE, sha256))


def _gestor() -> KVCacheManager:
    config = KVCacheConfig(
        num_blocks=4000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["qsa"], FullAttentionSpec(
                block_size=BLOQUE, num_kv_heads=1, head_size=1,
                dtype=torch.float32)),
            KVCacheGroupSpec(["gdn"], MambaSpec(
                block_size=BLOQUE, shapes=((1, 1),), dtypes=(torch.float32,),
                mamba_cache_mode="align")),
        ],
    )
    return KVCacheManager(config, max_model_len=131_072,
                          scheduler_block_size=BLOQUE, hash_block_size=BLOQUE,
                          enable_caching=True, use_eagle=False)


def _turno1(m: KVCacheManager, prompt: int, total: int) -> Request:
    """Prefill de ``prompt`` tokens en trozos de la rejilla y decode hasta ``total``."""
    r = _pedido("t1", [7 + (i * 31) % 5000 for i in range(prompt)])
    for fin in _fines(prompt, 0, BLOQUE):
        assert m.allocate_slots(r, fin - r.num_computed_tokens) is not None
        r.num_computed_tokens = fin
    while r.num_tokens < total:
        r.append_output_token_ids(11 + r.num_tokens % 997)
        assert m.allocate_slots(r, 1) is not None
        r.num_computed_tokens += 1
    return r


def _guardados(m: KVCacheManager, r: Request) -> int:
    grupo = m.coordinator.single_type_managers[0]
    return sum(b.block_hash is not None for b in grupo.req_to_blocks[r.request_id])


def _acierto(m: KVCacheManager, r1: Request) -> int:
    r2 = _pedido("t2", list(r1.all_token_ids) + [3] * 500)
    return m.get_computed_blocks(r2)[1]


def test_con_la_llave_solo_se_guarda_el_prompt(monkeypatch):
    monkeypatch.setenv("VLLM_Q4_PREFIJO", "1")
    m = _gestor()
    r1 = _turno1(m, 9_000, 12_300)
    assert _guardados(m, r1) == 9_000 // BLOQUE
    assert _acierto(m, r1) == 2 * BLOQUE


def test_apagada_guarda_tambien_el_decode_como_upstream(monkeypatch):
    monkeypatch.delenv("VLLM_Q4_PREFIJO", raising=False)
    m = _gestor()
    assert m._q4_tope_prompt is False
    r1 = _turno1(m, 9_000, 12_300)
    assert _guardados(m, r1) == 12_300 // BLOQUE
    assert _acierto(m, r1) == 3 * BLOQUE


def test_sin_cache_la_llave_no_toca_el_gestor(monkeypatch):
    monkeypatch.setenv("VLLM_Q4_PREFIJO", "1")
    config = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(["qsa"], FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32))])
    m = KVCacheManager(config, max_model_len=128, scheduler_block_size=16,
                       hash_block_size=16, enable_caching=False, use_eagle=False)
    assert m._q4_tope_prompt is False


# --- La validación al arrancar ---


def _config(**cambios):
    c = {"arquitectura": "Qwen4ExpForConditionalGeneration", "prefijos": True,
         "modo": "align", "spec": None, "seqs": 1, "trozos": True, "umbral": 0,
         "bloque": BLOQUE, "kv": None}
    c.update(cambios)
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=[c["arquitectura"]]),
        cache_config=SimpleNamespace(enable_prefix_caching=c["prefijos"],
                                     mamba_cache_mode=c["modo"],
                                     block_size=c["bloque"]),
        scheduler_config=SimpleNamespace(max_num_seqs=c["seqs"],
                                         enable_chunked_prefill=c["trozos"],
                                         long_prefill_token_threshold=c["umbral"]),
        speculative_config=c["spec"], kv_transfer_config=c["kv"])


def test_la_candidata_con_la_rejilla_valida():
    assert prefijo_q4.motivos(_config(), BLOQUE, BLOQUE, PASO) == []
    prefijo_q4.validar(_config(), BLOQUE, BLOQUE, PASO)


@pytest.mark.parametrize(("cambio", "bloque", "hash_", "texto"), [
    ({"spec": SimpleNamespace(method="dflash")}, BLOQUE, BLOQUE, "DFlash2"),
    ({"bloque": 2080}, 2080, 2080, "no es multiplo de 2048"),
    ({"seqs": 2}, BLOQUE, BLOQUE, "--max-num-seqs 2"),
    ({"prefijos": False}, BLOQUE, BLOQUE, "sin --enable-prefix-caching"),
    ({"modo": "all"}, BLOQUE, BLOQUE, "mamba_cache_mode all"),
    ({"umbral": 512}, BLOQUE, BLOQUE, "long_prefill_token_threshold"),
    ({"arquitectura": "Qwen3_5ForConditionalGeneration"}, BLOQUE, BLOQUE,
     "es para el Qwen4"),
    ({}, BLOQUE, 2048, "prefix_match_unit 2048"),
])
def test_lo_que_no_da_la_rejilla_corta_el_arranque(cambio, bloque, hash_, texto):
    with pytest.raises(ValueError, match="VLLM_Q4_PREFIJO=1 pero") as e:
        prefijo_q4.validar(_config(**cambio), bloque, hash_, PASO)
    assert texto in str(e.value)


def test_el_planificador_valida_solo_con_la_llave():
    """La única rama del planificador: dentro de ``if envs.VLLM_Q4_PREFIJO``."""
    src = (RAIZ / "vllm/v1/core/sched/scheduler.py").read_text()
    assert src.count("[Q4-PREFIJO]") == 2
    assert src.count("prefijo_q4") == 2
    rama = src[src.index("if envs.VLLM_Q4_PREFIJO:"):]
    assert rama.index("prefijo_q4.validar(") < rama.index("self.kv_cache_manager =")
    gestor = (RAIZ / "vllm/v1/core/kv_cache_manager.py").read_text()
    assert gestor.count("[Q4-PREFIJO]") == 4
    assert gestor.count("self._q4_tope_prompt") == 3


# --- Herramientas ---


def test_servir_apagado_como_antes_y_con_prefijo_la_rejilla():
    sh = (HERR / "servir_q4.sh").read_text()
    assert "cache=(--no-enable-prefix-caching)" in sh
    assert '"${cache[@]}"' in sh and "--no-enable-prefix-caching \\" not in sh
    rama = sh[sh.index('if [ "${PREFIJO:-0}" = 1 ]'):sh.index("fi\n")]
    assert "--enable-prefix-caching --block-size 4096" in rama
    assert "export VLLM_Q4_PREFIJO=1" in rama
    paso = int(re.search(r"--max-num-batched-tokens (\d+)", sh).group(1))
    assert BLOQUE % paso == 0 and re.search(r"--max-num-seqs 1\b", sh)


def test_la_llave_prefijo():
    ll = next(x for x in llaves_q4.LLAVES if x.sufijo == "prefijo")
    assert ll.variable == "VLLM_Q4_PREFIJO" and ll.modos == ("base",)
    assert ("PREFIJO", "1") in ll.entorno
    assert "prefijo" not in llaves_q4.CANDIDATA["llaves"]


def test_la_fila_llave_prefijo():
    linea = ("(EngineCore pid=1) INFO [prefijo_q4.py:80] [Q4 prefijo] cache de "
             "prefijos por la rejilla de 2048: bloque 4096, se guarda solo el prompt, "
             "aciertos en multiplos de 4096\n")
    ok, fila = llave.revisar_texto(linea)
    assert ok and fila.startswith("llave prefijo ok "), fila
    assert llave.rejilla(linea) == (2048, 4096)
    ok, fila = llave.revisar_texto("nada\n")
    assert not ok and "MAL" in fila


def test_acierto_esperado_del_caso_medido():
    """El pedido de opencode medido: 38.348 tokens, 37.682 compartidos."""
    p1 = list(range(37_682)) + [-1] * 10
    p2 = list(range(37_682)) + [-2] * (38_348 - 37_682)
    assert turnos.comun(p1, p2) == 37_682
    assert turnos.acierto_esperado(p1, p2) == 9 * BLOQUE == 36_864
    # el turno 2 entero igual al 1 más un token: vLLM relee el último
    assert turnos.acierto_esperado(p2[:8192], p2[:8193]) == 8192
    assert turnos.acierto_esperado(p2[:8192], p2[:8192]) == BLOQUE


def test_aciertos_de_metrics():
    texto = ('# HELP x\nvllm:prefix_cache_hits_total{engine="0",model_name="q4"} '
             '16384.0\nvllm:prefix_cache_queries_total{engine="0"} 40000.0\n')
    assert turnos.aciertos(texto) == 16384.0


def test_filas_de_memoria_y_hashes(tmp_path):
    tsv = tmp_path / "pruebas.tsv"
    tsv.write_text("fecha\tmodo\tkv_tokens\tbloque_atencion\n"
                   "d1\tbase+x\t1000000\t2080\nd2\totro\t5\t2080\n"
                   "d3\tbase+x\t1100000\t2080\n")
    ref = turnos.kv_de_referencia(tsv, "base+x")
    assert ref == (1100000, "2080", "d3")
    marca, fila = turnos.fila_memoria(1078000, ref, 4096)
    assert "-22000 tokens (-2.0 %)" in fila
    assert turnos.fila_memoria(None, ref, 4096)[0] == "MAL"
    assert turnos.fila_memoria(5, None, 4096)[0] == "AVISO"
    assert turnos.fila_hashes(dict(turnos.HASHES_HOY))[0] == "ok "
    marca, fila = turnos.fila_hashes({"prosa": "x", "codigo": "e1ec3d5d3c"})
    assert marca == "AVISO" and "no es el criterio" in fila


def test_respuesta_visible():
    assert turnos.respuesta_visible("pienso</think>\n\nla respuesta") == "la respuesta"
    assert turnos.respuesta_visible("") == "(sin respuesta)"


# --- Bloque 4096 en lo que depende del bloque ---


def test_la_kv_int8_de_la_qsa_acepta_bloque_4096():
    from vllm.idiotsavant import qsa_kv_int8_q4 as q4

    mbs, m64 = q4.magias(BLOQUE)   # comprueba la división en todo POS_MAX
    assert BLOQUE <= q4.BS_MAX_PREFILL
    for slot in (0, 1, 4095, 4096, 123_456_789):
        assert (slot * m64) >> 64 == slot // BLOQUE


def test_el_anillo_del_indexador_divide_el_bloque():
    from vllm.models.qwen4_exp.common.qsa_cache import qsa_ring_capacity

    cap = qsa_ring_capacity(4, 0, BLOQUE)
    assert BLOQUE % cap == 0 and cap % 4 == 0
