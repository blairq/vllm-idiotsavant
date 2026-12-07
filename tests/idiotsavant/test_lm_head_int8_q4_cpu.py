# SPDX-License-Identifier: Apache-2.0
"""``vllm/idiotsavant/lm_head_int8_q4.py``: el lm_head int8rg del Qwen4, en CPU.

Garantiza:

* la llave elige ``ParallelLMHeadQ4Int8`` (que el enganche de PN139/PN77 no toca) y
  no va con ``VLLM_Q4_LM_HEAD_BF16``;
* ``al_cargar`` deja en la cabeza las filas de vocabulario de la placa (con relleno en
  cero), cambia el ``quant_method``, libera el bf16 y ``describir`` lo dice;
* cada cosa que no valida (carpeta, metodo, Hessiana, forma, lm_head fuente) es un
  error al cargar que dice cual; con el modelo chico (hidden 128) tambien;
* la cuenta de SK-56 (``emular``: SK-42bf + producto entero) contra la del simulador
  (``simular_w4a8.LmHeadServido`` con int8rg): cuantos int8 de la entrada cambian y
  cuanto se mueven los logits.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_lm_head_int8_q4_cpu.py
"""

import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.idiotsavant import lm_head_int8_q4 as li8
from vllm.idiotsavant import lm_head_q4
from vllm.idiotsavant.kernels_legacy.lm_head_fp8_method import (
    maybe_swap_pn77_quant_method,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
V, K = 64, 2048


def _armar(tmp_path, W=None, **meta_cambios):
    """(checkpoint, carpeta, W bf16, q, s): un checkpoint con solo lm_head.weight y su
    carpeta int8rg (q = RTN por fila de W, que alcanza para validar y repartir)."""
    g = torch.Generator().manual_seed(1)
    if W is None:
        W = (torch.randn(V, K, generator=g) * 0.02).to(torch.bfloat16)
    ck = tmp_path / "modelo"
    ck.mkdir(exist_ok=True)
    save_file({"lm_head.weight": W}, str(ck / "model.safetensors"))
    cab = tmp_path / "modelo-cabeza"
    cab.mkdir(exist_ok=True)
    s = W.float().abs().amax(1) / 127
    q = (W.float() / s[:, None]).round().clamp(-127, 127).to(torch.int8)
    save_file({"q": q, "s": s}, str(cab / "lm_head_int8rg.safetensors"))
    meta = {"version": 1, "variante": "int8rg", "bits": 8, "rotar": True, "gptq": True,
            "a8": True, "rotacion": li8.ROTACION, "fuente": li8.huella(W),
            "hessiana": "ab" * 32} | meta_cambios
    (cab / "lm_head_int8rg.json").write_text(json.dumps(meta))
    (cab / "hess_lm_head.pt.json").write_text(json.dumps({"huella": "ab" * 32}))
    return ck, cab, W, q, s


def _cabeza(W, inicio=0, fin=V, filas=V):
    c = lm_head_q4.ParallelLMHeadQ4Int8.__new__(lm_head_q4.ParallelLMHeadQ4Int8)
    nn.Module.__init__(c)
    c.weight = nn.Parameter(W[inicio:fin].clone(), requires_grad=False)
    c.quant_method = UnquantizedEmbeddingMethod()
    c.org_vocab_size, c.embedding_dim = V, K
    c.num_embeddings_per_partition = filas
    c.shard_indices = SimpleNamespace(org_vocab_start_index=inicio,
                                      org_vocab_end_index=fin)
    return c


def test_la_llave_elige_la_clase_y_excluye_bf16(monkeypatch):
    monkeypatch.delenv("VLLM_Q4_LM_HEAD_BF16", raising=False)
    monkeypatch.setenv("VLLM_Q4_LM_HEAD_INT8", "1")
    assert lm_head_q4.clase() is lm_head_q4.ParallelLMHeadQ4Int8
    assert issubclass(lm_head_q4.ParallelLMHeadQ4Int8, ParallelLMHead)
    c = _cabeza(torch.zeros(V, K, dtype=torch.bfloat16))
    assert isinstance(maybe_swap_pn77_quant_method(c, c.quant_method),
                      UnquantizedEmbeddingMethod)
    monkeypatch.setenv("VLLM_Q4_LM_HEAD_BF16", "1")
    with pytest.raises(ValueError, match="se excluyen"):
        lm_head_q4.clase()
    monkeypatch.setenv("VLLM_Q4_LM_HEAD_INT8", "0")
    assert lm_head_q4.clase() is lm_head_q4.ParallelLMHeadQ4Bf16


@pytest.mark.parametrize("inicio,fin,filas", [(0, V, V), (32, V, 32), (32, 48, 32)])
def test_al_cargar_deja_las_filas_de_la_placa(tmp_path, inicio, fin, filas):
    ck, cab, W, q, s = _armar(tmp_path)
    c = _cabeza(W, inicio, fin, filas)
    linea = li8.al_cargar(c, str(ck))
    n = fin - inicio
    assert torch.equal(c.q4i8_q[:n], q[inicio:fin]) and torch.equal(c.q4i8_s[:n],
                                                                    s[inicio:fin])
    assert not c.q4i8_q[n:].any() and not c.q4i8_s[n:].any()
    assert c.q4i8_q.shape == (filas, K) and c.weight.numel() == 0
    assert torch.equal(c.q4i8_signos, li8.signos())
    assert isinstance(c.quant_method, li8.MetodoLmHeadInt8)
    assert linea.startswith(li8.PREFIJO) and f"filas [{inicio}, {fin}) de {V}" in linea
    texto = lm_head_q4.describir(c)
    assert "peso int8rg" in texto and "torch.int8" in texto and "PN139 no" in texto
    assert "entrada int8 rotada por token" in texto


def test_los_signos_son_los_de_cuant():
    import cuant

    assert torch.equal(li8.signos(), cuant.signos(K).int())


@pytest.mark.parametrize("como,dice", [
    ("sin_carpeta", "falta"),
    ("variante", "variante"),
    ("hessiana", "hessiana"),
    ("forma", "se espera"),
    ("fuente", "es de otro lm_head"),
])
def test_lo_que_no_valida_es_error_al_cargar(tmp_path, como, dice):
    ck, cab, W, q, s = _armar(tmp_path)
    if como == "sin_carpeta":
        (cab / "lm_head_int8rg.safetensors").unlink()
    elif como == "variante":
        _armar(tmp_path, W, variante="int8r")
    elif como == "hessiana":
        (cab / "hess_lm_head.pt.json").write_text(json.dumps({"huella": "cd" * 32}))
    elif como == "forma":
        save_file({"q": q[:32].contiguous(), "s": s[:32].contiguous()},
                  str(cab / "lm_head_int8rg.safetensors"))
    elif como == "fuente":
        W2 = W.clone()
        W2[0, 0] += 1
        save_file({"lm_head.weight": W2}, str(ck / "model.safetensors"))
    c = _cabeza(W)
    with pytest.raises(li8.ErrorCabeza, match=dice):
        li8.al_cargar(c, str(ck))
    assert isinstance(c.quant_method, UnquantizedEmbeddingMethod)


def test_carpeta_por_defecto_y_por_variable(monkeypatch):
    monkeypatch.delenv("VLLM_Q4_LM_HEAD_INT8_DIR", raising=False)
    assert li8.carpeta_de("/d/q4-w4r368/") == pathlib.Path("/d/q4-w4r368-cabeza")
    monkeypatch.setenv("VLLM_Q4_LM_HEAD_INT8_DIR", "/otra")
    assert li8.carpeta_de("/d/q4-w4r368") == pathlib.Path("/otra")


def test_modelo_chico_prendido_corta_al_cargar(monkeypatch):
    """El chico tiene hidden 128: con la llave el modelo arma la clase int8 y la carga
    corta con el motivo, sin caer a otro lm_head."""
    import test_q4_vllm_vs_hf as hf

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setenv("VLLM_Q4_LM_HEAD_INT8", "1")
    monkeypatch.delenv("VLLM_Q4_LM_HEAD_BF16", raising=False)
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        oraculo = hf.armar_oraculo()
        fork, vc = hf.armar_fork()
        assert type(fork.lm_head) is lm_head_q4.ParallelLMHeadQ4Int8
        vc.model_config.model = str(hf.CHICO if hasattr(hf, "CHICO") else "/chico")
        fork.load_weights(hf.pesos_como_checkpoint(oraculo))
        with pytest.raises(li8.ErrorCabeza, match="hidden 128"):
            process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))


def test_modelo_chico_apagado_no_lo_toca(monkeypatch):
    import test_q4_vllm_vs_hf as hf

    monkeypatch.delenv("VLLM_Q4_LM_HEAD_INT8", raising=False)
    monkeypatch.delenv("VLLM_Q4_LM_HEAD_BF16", raising=False)
    llamadas = []
    monkeypatch.setattr(li8, "al_cargar", lambda *a, **k: llamadas.append(a))
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        fork, vc = hf.armar_fork()
    # PN77/PN139 cerrados para el Qwen4: sin la llave, la clase bf16 propia.
    assert type(fork.lm_head) is lm_head_q4.ParallelLMHeadQ4Bf16 and not llamadas


def _x(T, g):
    """Estados finales de juguete: normales con unos pocos canales grandes (la
    salida de la norma final tiene picos por canal)."""
    x = torch.randn(T, K, generator=g)
    x[:, :8] *= 30
    return x.to(torch.bfloat16)


def test_emular_contra_la_cuenta_del_simulador():
    """SK-42bf + producto entero (lo que hace la placa) contra LmHeadServido del
    simulador (rotacion fp32 + int8 por token del nucleo + F.linear fp32): los int8
    difieren a lo sumo en 1, en muy pocos elementos, y los logits en bf16 quedan a lo
    sumo a un paso de bf16 salvo donde cambio un int8."""
    import cuant
    import sk42bf_emu
    from simular_w4a8 import LmHeadServido

    g = torch.Generator().manual_seed(3)
    T, N = 64, 512
    q = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
    s = torch.rand(N, generator=g) * 1e-3 + 1e-4
    x = _x(T, g)
    sg = li8.signos()
    xq, sx = sk42bf_emu.sk42bf_had_q8(x.view(torch.int16).numpy().view(np.uint16),
                                      sg.numpy(), np.float32(1.0))
    xq, sx = torch.from_numpy(xq), torch.from_numpy(sx)
    y = li8.emular(xq, sx, q, s)

    xr = cuant.rotar(x.float(), K, cuant.signos(K))
    rq, re_ = cuant.int8_por_token(xr, 1, nucleo=True)
    dq = (xq.int() - rq.int()).abs()
    assert dq.max() <= 1 and dq.float().mean() < 1e-3, (dq.max(), dq.float().mean())
    assert torch.allclose(sx, re_.squeeze(-1), rtol=1e-5, atol=0)

    ref = LmHeadServido(q.float() * s[:, None], True, (K, cuant.signos(K)))(x)
    exacta = ((rq.double() @ q.double().T) * re_.double() * s.double()[None]).to(
        torch.bfloat16)
    iguales = dq.amax(1) == 0
    pasos = ((y.float() - exacta.float()).abs()
             / (exacta.float().abs() * 2**-7).clamp_min(1e-30))[iguales]
    assert pasos.max() <= 1.0, pasos.max()
    assert (pasos == 0).float().mean() > 0.999
    rms = ref.float().pow(2).mean(1, keepdim=True).sqrt()
    d_sim = (y.float() - ref.float()).abs() / rms
    print(f"\nint8 distintos {int((dq > 0).sum())} de {dq.numel()} (a lo sumo 1); "
          f"filas con el mismo int8 {int(iguales.sum())} de {T}: contra la cuenta "
          f"exacta del simulador {float((pasos == 0).float().mean()):.5f} iguales en "
          f"bf16, a lo sumo {float(pasos.max()):.2f} paso; contra LmHeadServido (fp32) "
          f"max |dy|/rms {float(d_sim[iguales].max()):.4f} con el mismo int8, "
          f"{float(d_sim.max()):.4f} en todas")


def test_carpeta_de_la_fuente_con_la_tabla_ple_convertida(monkeypatch, tmp_path):
    """Con el modelo de convertir_ple_q4.py (q4-w4r368-ple4, lm_head enlazado a la
    fuente) y sin <modelo>-cabeza, la cabeza es la de la fuente; si existe la propia,
    gana la propia."""
    monkeypatch.delenv("VLLM_Q4_LM_HEAD_INT8_DIR", raising=False)
    fuente, ple4 = tmp_path / "q4-w4r368", tmp_path / "q4-w4r368-ple4"
    ple4.mkdir()
    (ple4 / "ple_int4g32m.json").write_text(json.dumps({"fuente": str(fuente)}))
    assert li8.carpeta_de(str(ple4)) == tmp_path / "q4-w4r368-cabeza"
    (tmp_path / "q4-w4r368-ple4-cabeza").mkdir()
    assert li8.carpeta_de(str(ple4)) == tmp_path / "q4-w4r368-ple4-cabeza"
