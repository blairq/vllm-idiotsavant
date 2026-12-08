# SPDX-License-Identifier: Apache-2.0
"""La conexion de la KV int8 de la QSA de Qwen4 (VLLM_Q4_KV_INT8), en CPU.

Que garantiza
-------------
* ``elegir_piezas``: la tabla de (TP, P) por tokens con 82 SMs; P = ceil(33 / TP), y
  con P > 1 los T * P bloques entran de a uno por SM.
* ``ek_de_knorm``: con el peor caso de la cota (k alineada con una columna rotada,
  max|y| = ||k||_2) y con gammas al azar, la skf que escribe sk47_emu no satura.
* ``ek_capa``: calcula y guarda; releido valida y sale "disco"; un archivo tocado o de
  otro formato se reescribe; otros pesos, otra clave.
* ``spec_int8``: 516 B por token, idempotente, y deja igual todo otro spec;
  ``QSAStateBackend.customize_spec`` no cambia nada con la llave apagada (el mismo
  objeto) y da 516 B con la llave prendida.
* La hibrida de una placa del Qwen4 (30 GDN, PLE, 10 QSA con indexador) con la KV int8:
  el agrupado empaquetado de vLLM y ``allocate_kv_cache`` dan vistas que ``bloque``
  acepta (pagina densa de 516 B por token, BLK multiplo de 16) y que no se pisan con
  las otras capas de su grupo (los grupos se superponen por diseno).
* ``revisar_kv_int8`` y ``kv_del_registro`` de pruebas_q4.py sobre registros armados.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q --noconftest \\
        -p no:cacheprovider tests/idiotsavant/test_kv_int8_q4_cpu.py
"""

import importlib.util
import json
import math
import pathlib
import sys
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.idiotsavant import qsa_kv_int8_q4 as q4

RAIZ = pathlib.Path(__file__).resolve().parents[2]
Q4 = RAIZ / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(Q4))
import pruebas_q4 as pq  # noqa: E402


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, Q4 / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _cargar("sk47_emu")


def test_elegir_piezas():
    tabla = {1: (1, 33), 2: (1, 33), 3: (2, 17), 5: (3, 11), 9: (4, 9), 16: (7, 5),
             41: (17, 2), 42: (33, 1), 8192: (33, 1)}
    assert {t: q4.elegir_piezas(t, 82) for t in tabla} == tabla
    for t in range(1, 200):
        tp, p = q4.elegir_piezas(t, 82)
        assert p == -(-33 // tp)
        assert p == 1 or (t * p <= 82 and t <= q4.tokens_partidos(82))


def _skf(k, ek):
    bits = W.a_bf16(k)
    _, umax, e = W.rotar_int8(bits[None])
    return int(W.escala_k(umax, e, ek)[0]), float(
        umax[0] / 127 * 2.0 ** (int(e[0]) - 162))


def test_ek_no_satura_en_el_peor_caso():
    s = W.signos().astype(np.float64)
    for g in (0.5, -0.3, 2.0, 7.0):
        gamma = torch.full((256,), g)
        ek = q4.ek_de_knorm(gamma)
        k = (1 + g) * s                 # rms 1 por (1 + gamma): y = 16 (1+g) e_0
        skf, escala = _skf(k, ek)
        assert escala <= 2.0**ek and skf < 32767, (g, ek, escala, skf)
        assert escala > 2.0 ** (ek - 1) * (1 - 2**-6)   # la cota es justa
    rng = np.random.default_rng(3)
    for _ in range(20):
        gamma = torch.from_numpy(rng.normal(0, 0.4, 256)).float()
        ek = q4.ek_de_knorm(gamma)
        x = rng.standard_normal(256)
        k = x / np.sqrt((x**2).mean()) * (1 + gamma.double().numpy())
        assert _skf(k, ek)[0] < 32767


def test_ek_capa_en_disco(tmp_path):
    peso = torch.linspace(-0.2, 0.9, 256).bfloat16()
    ek, origen = q4.ek_capa(peso, tmp_path)
    assert origen == "calculado" and ek == q4.ek_de_knorm(peso)
    assert q4.ek_capa(peso, tmp_path) == (ek, "disco")
    (archivo,) = tmp_path.glob("ek-*.json")
    dato = json.loads(archivo.read_text())
    archivo.write_text(json.dumps({**dato, "ek": ek + 3}))
    assert q4.ek_capa(peso, tmp_path) == (ek, "calculado")
    archivo.write_text(json.dumps({**dato, "formato": "otro"}))
    assert q4.ek_capa(peso, tmp_path) == (ek, "calculado")
    otro = peso.clone()
    otro[7] = 3.0
    assert q4.ek_capa(otro, tmp_path)[1] == "calculado"
    assert len(list(tmp_path.glob("ek-*.json"))) == 2


def test_spec_int8_y_la_llave(monkeypatch):
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        MLAAttentionSpec,
    )

    uno = FullAttentionSpec(block_size=1, num_kv_heads=1, head_size=256,
                            dtype=torch.bfloat16)
    i8 = q4.spec_int8(uno)
    assert (uno.page_size_bytes, i8.page_size_bytes) == (1024, 516)
    assert q4.spec_int8(i8) is i8
    assert q4.spec_int8(replace(uno, block_size=2080)).page_size_bytes == 516 * 2080
    for otro in (
        replace(uno, num_kv_heads=2),
        MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128,
                         dtype=torch.bfloat16, tokens_per_state=4),
        CircularBufferSpec(block_size=8, num_kv_heads=1, head_size=128, head_size_v=0,
                           dtype=torch.bfloat16),
    ):
        assert q4.spec_int8(otro) is otro

    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
    from vllm.models.qwen4_exp.nvidia import model  # noqa: F401  (orden de imports)

    monkeypatch.delenv("VLLM_Q4_KV_INT8", raising=False)
    assert QSAStateBackend.customize_spec(uno) is uno
    monkeypatch.setenv("VLLM_Q4_KV_INT8", "1")
    assert QSAStateBackend.customize_spec(uno).page_size_bytes == 516


def test_magias():
    for bs in (16, 1056, 2080, 2096, 2224):
        mbs, m64 = q4.magias(bs)
        for x in (0, bs - 1, bs, 7 * bs + 5, q4.POS_MAX - 1):
            assert (x * mbs) >> 32 == x // bs
            assert (x * m64) >> 64 == x // bs


def test_la_hibrida_de_una_placa_con_kv_int8():
    from vllm.config import CacheConfig
    from vllm.v1.core.kv_cache_utils import (
        _get_kv_cache_bytes_per_block,
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        KVCacheLayout,
        MambaSpec,
        MLAAttentionSpec,
    )
    from vllm.v1.worker.utils import allocate_kv_cache

    pag_gdn = 1_073_152
    bs = 16 * math.ceil(pag_gdn / (16 * q4.BYTES_TOKEN))
    pag = bs * q4.BYTES_TOKEN
    specs = {}
    tipos = ["linear_attention"] * 3 + ["full_attention"]
    for i in range(40):
        if tipos[i % 4] == "linear_attention":
            specs[f"model.layers.{i}.linear_attn"] = MambaSpec(
                block_size=bs, shapes=((pag_gdn // 2,),), dtypes=(torch.bfloat16,),
                page_size_padded=pag)
            continue
        a = f"model.layers.{i}.self_attn"
        specs[f"{a}.indexer.raw_key_cache"] = CircularBufferSpec(
            block_size=8, num_kv_heads=1, head_size=128, head_size_v=0,
            dtype=torch.bfloat16)
        specs[f"{a}.indexer.compressed_key_cache"] = MLAAttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=128, dtype=torch.bfloat16,
            tokens_per_state=4)
        specs[f"{a}.attn"] = q4.spec_int8(FullAttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=256, dtype=torch.bfloat16))
    specs["model.layers.0.ple"] = MambaSpec(
        block_size=bs, shapes=((24_576,),), dtypes=(torch.bfloat16,),
        tp_replicated=True, page_size_padded=pag)

    config = MagicMock()
    config.cache_config = CacheConfig()
    config.cache_config.num_gpu_blocks_override = None
    config.cache_config.kv_cache_layout = "BLNHC"
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    config.model_config.max_model_len = 4 * bs
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.cache_config.block_size = bs
    config.cache_config.enable_prefix_caching = False
    config.cache_config.prefix_match_unit = None
    config.cache_config.mamba_cache_mode = "none"

    grupos = get_kv_cache_groups(config, specs)
    por_bloque = _get_kv_cache_bytes_per_block(grupos)
    kv = get_kv_cache_config_from_groups(config, grupos, por_bloque * 3)
    vistas = allocate_kv_cache(kv, torch.device("cpu"), KVCacheLayout.BLNHC, None)
    principales = [n for n in specs if n.endswith(".attn")]
    assert len(principales) == 10
    for marca, n in enumerate(principales, 1):
        v = vistas[n]
        bs_v, blk, nb = q4.bloque(v)
        assert (bs_v, nb) == (bs, kv.num_blocks) and blk % 16 == 0
        assert all(v[b].is_contiguous() for b in range(nb))
        v.fill_(marca)
    # Los grupos se superponen (un bloque es de un grupo por vez): las que no se tienen
    # que pisar son las capas de los grupos donde estan las principales.
    suyos = {n for g in kv.kv_cache_groups if set(g.layer_names) & set(principales)
             for n in g.layer_names}
    assert suyos > set(principales)
    for n, v in vistas.items():
        if n in suyos and n not in principales:
            v.view(torch.int8).fill_(-1)
    for marca, n in enumerate(principales, 1):
        assert (vistas[n] == marca).all(), f"{n} pisada por otra capa"


def _datos(tmp_path, mtp=1):
    for nombre, cfg in ((pq.llaves_q4.CANDIDATA["modelo"], {"text_config": {
            "layer_types": (
            ["linear_attention"] * 3 + ["full_attention"]) * 10}}),
            ("q4-w4-mtp", {"text_config": {"mtp_num_hidden_layers": mtp}})):
        (tmp_path / nombre).mkdir()
        (tmp_path / nombre / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def _registro(rangos=(0, 1), capas=None, mtp=(), ek=None, extra=""):
    capas = range(3, 40, 4) if capas is None else capas
    lineas = ["(EngineCore pid=1) INFO [interface.py:913] Setting attention block "
              "size to 2096 tokens to ensure that attention page size is >= mamba "
              "page size."]
    for r in rangos:
        nombres = [f"model.layers.{i}.self_attn.attn" for i in capas]
        nombres += [f"mtp.layers.{40 + i}.self_attn.attn" for i in mtp]
        for n in nombres:
            e = (ek or {}).get((r, n), -1)
            lineas.append(f"(Worker_TP{r} pid=2) INFO [qsa_kv_int8.py:90] [Q4 KV int8] "
                          f"{n} rank {r}: ek={e} (calculado, formato sk47-v1)")
            lineas.append(f"(Worker_TP{r} pid=2) INFO [qsa_kv_int8.py:96] [Q4 KV int8] "
                          f"{n} rank {r}: KV int8 516 B por token (BS 2096, BLK "
                          f"52323648, 5 bloques)")
    lineas.append("(EngineCore pid=1) INFO [kv_cache_utils.py:2052] GPU KV cache size: "
                  "1,612,345 tokens, Maximum concurrency for 131,072 tokens per "
                  "request: 12.30x")
    return "\n".join(lineas) + "\n" + extra


class PanelFalso:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)


@pytest.mark.parametrize("modo, texto, ok", [
    ("base", _registro(), True),
    ("mtp2", _registro(mtp=[0]), True),
    ("mtp2", _registro(), False),
    ("base", _registro(mtp=[0]), False),
    ("base", _registro(rangos=(0,)), False),
    ("base", _registro(capas=range(3, 36, 4)), False),
    ("base", _registro(ek={(1, "model.layers.7.self_attn.attn"): 0}), False),
    ("base", _registro(extra="RuntimeError: QSA int8: el caché no esta ligado\n"),
     False),
])
def test_revisar_kv_int8(tmp_path, modo, texto, ok):
    datos = _datos(tmp_path)
    log = tmp_path / "s.log"
    log.write_text(texto)
    panel = PanelFalso()
    if ok:
        pq.revisar_kv_int8(log, panel, datos, modo)
        assert panel.filas[0].startswith("llave KV int8 ok ")
    else:
        with pytest.raises(SystemExit):
            pq.revisar_kv_int8(log, panel, datos, modo)
        assert "MAL" in panel.filas[0]
    assert panel.filas[1].startswith(
        "memoria KV   1612345 tokens reservados, bloque 2096")


def test_kv_del_registro(tmp_path):
    log = tmp_path / "s.log"
    assert pq.kv_del_registro(log) == (None, None)
    log.write_text(_registro())
    assert pq.kv_del_registro(log) == (1_612_345, 2096)
