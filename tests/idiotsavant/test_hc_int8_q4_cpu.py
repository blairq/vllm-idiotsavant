# SPDX-License-Identifier: Apache-2.0
"""El cableado de VLLM_Q4_HC_INT8 en CPU, con la emulacion en lugar de los kernels.

Que garantiza
-------------
* La cache de la conversion: la primera vez convierte y escribe, la segunda lee lo
  mismo; otros pesos (otra huella), un archivo roto o de otra VERSION se rehacen.
* Un GatedResidual de la forma real (4 x 2048, rango 256), con y sin inject, despues de
  ``hc_int8_q4.al_cargar``: con 1 fila la lectura va por SK-55 (aca su emulacion bit a
  bit, ``sk53_emu.lectura``) con los pesos convertidos de SU lineal (down/inject o down)
  y da bit a bit lo que da la emulacion llamada a mano; el residuo sin pendiente es el
  de entrada; el inject es None sin combine. Con 3 filas va por el camino bf16 (aca
  referencias en torch de SK-40bbf y SK-41bfm) sin tocar SK-55. La entrada int8 de 1
  fila queda cerca de la bf16 de la misma fila (error de w8fh, no de cableado).
* Con VLLM_Q4_HC_A8=1 la lectura de 1 fila va por SK-80 (aca ``sk80_emu``) y no por
  SK-55; sin la llave nada cambia.
* Las ranuras de SK-55: un contador por stream, el mismo para el mismo stream, la
  siguiente libre para uno nuevo (tambien capturando), None al agotarse.
* El modelo chico (``datos/q4_chico``, HC de 128): con la llave, al_cargar corre al
  cargar y no convierte nada (la forma no es la de los kernels).

    VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant \
        -p no:cacheprovider tests/idiotsavant/test_hc_int8_q4_cpu.py
"""

import os

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

import pathlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

QL = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(QL))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import sk53_emu as emu  # noqa: E402
from sk41bf_emu import a_bf16, a_f32  # noqa: E402

from vllm.idiotsavant import hc_int8_q4 as h8  # noqa: E402

HS, HC, RANGO, EPS = 2048, 4, 256, 1e-6


def _bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def _bf(b):
    return torch.from_numpy(np.ascontiguousarray(b).view(np.int16)).view(torch.bfloat16)


def test_cache(tmp_path):
    g = torch.Generator().manual_seed(1)
    wd = (torch.randn((272, HC * HS), generator=g) * 0.02).bfloat16()
    wu = (torch.randn((HC * HS, RANGO), generator=g) * 0.05).bfloat16()
    a, origen = h8.convertir_con_cache(wd, wu, tmp_path)
    assert origen == "convertido"
    b, origen = h8.convertir_con_cache(wd, wu, tmp_path)
    assert origen == "cache"
    ref = h8.convertir(wd, wu)
    for k in ref:
        assert torch.equal(a[k], ref[k]) and torch.equal(b[k], ref[k]), k
    archivos = sorted(tmp_path.glob("*.pt"))
    assert len(archivos) == 1 and not list(tmp_path.glob("*.tmp"))
    archivos[0].write_bytes(b"roto")
    _, origen = h8.convertir_con_cache(wd, wu, tmp_path)
    assert origen == "convertido"
    d = torch.load(archivos[0], weights_only=True)
    d["version"] = h8.VERSION + 1
    torch.save(d, archivos[0])
    _, origen = h8.convertir_con_cache(wd, wu, tmp_path)
    assert origen == "convertido"
    wd2 = wd.clone()
    wd2[0, 0] = wd2[0, 0] + 1
    _, origen = h8.convertir_con_cache(wd2, wu, tmp_path)
    assert origen == "convertido" and len(list(tmp_path.glob("*.pt"))) == 2


# --- referencias en torch del camino bf16 (SK-40bbf y SK-41bfm), solo para el cableado


def _norma_ref(h, y, iny, w, eps):
    T = h.shape[0]
    hs = h.float().reshape(T, HC, HS)
    if y is not None:
        gate = 2 * torch.sigmoid(iny.float() / 4)
        hs = hs + gate[:, :, None] * y.float()[:, None, :]
    ho = hs.bfloat16()
    v = ho.float()
    xn = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    xn = (xn * (1 + w.float().reshape(HC, HS))).bfloat16()
    return ho.reshape(T, -1), xn.reshape(T, -1)


def _compuerta_ref(z, xn, up):
    T = z.shape[0]
    a = torch.nn.functional.silu(z[:, :RANGO].float() / 4)
    lg = torch.sigmoid(a @ up.float().T).reshape(T, HC, HS)
    return (lg * xn.float().reshape(T, HC, HS)).mean(1).bfloat16()


@pytest.fixture
def cableado(monkeypatch):
    """SK-55 por su emulacion, SK-40bbf y SK-41bfm por las referencias; cuenta llamadas."""
    from vllm.idiotsavant import hc_q4

    llamadas = {"sk55": 0, "bf16": 0}

    def sk55(h, y, iny, w, qd, sd, qu, su, eps):
        llamadas["sk55"] += 1
        T = h.shape[0]
        pe = {"qd": qd.numpy(), "sd": sd.numpy(), "qu": qu.numpy(), "su": su.numpy(),
              "sg_d": h8.signos(HC * HS).numpy(), "sg_u": h8.signos(RANGO).numpy()}
        cy = np.zeros((T, HS), np.uint16) if y is None else _bits(y)
        ci = np.zeros((T, HC), np.uint16) if iny is None else _bits(iny)
        ho, xn, ent, z = emu.lectura(_bits(h), cy, ci, _bits(w), pe, eps)
        zi = _bf(z[:, RANGO : RANGO + HC]) if qd.shape[0] > RANGO else None
        return _bf(ho), _bf(xn), _bf(ent), zi

    def norma(h, y, iny, w, eps):
        llamadas["bf16"] += 1
        return _norma_ref(h, y, iny, w, eps)

    monkeypatch.setattr(h8, "lectura_cuda1", sk55)
    monkeypatch.setattr(hc_q4, "norma_cuda", norma)
    monkeypatch.setattr(hc_q4, "compuerta_cuda", _compuerta_ref)
    return llamadas


def _gated(use_combine):
    import test_q4_vllm_vs_hf as hf

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.qwen4_exp.nvidia.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    cfg = HyperConnectionConfig(hc_count=HC, hidden_size=HS, params_dtype=torch.bfloat16,
                                hc_lowrank=RANGO, rms_norm_eps=EPS,
                                hc_per_branch_norm=True)
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        with set_current_vllm_config(VllmConfig()):
            m = GatedResidual(cfg, use_combine=use_combine)
    g = torch.Generator().manual_seed(7 + use_combine)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        m.hc_norm.weight.mul_(4)
    m.hc_sk = True  # la forma es la de los kernels; en CPU no se pasa por hc_q4.aplica
    return m


@pytest.mark.parametrize("use_combine", [True, False])
def test_lectura_cableada(cableado, tmp_path, use_combine):
    m = _gated(use_combine)
    caja = torch.nn.Module()
    caja.hc = m
    h8.al_cargar(caja, carpeta=tmp_path)
    assert m.hc_int8
    lin = m.input_mix_weight_down_block_inject if use_combine else m.input_mix_weight_down
    ref = h8.convertir(lin.weight.data, m.input_mix_weight_up.weight.data)
    for k in ref:
        assert torch.equal(getattr(m, f"hc_i8_{k}"), ref[k]), k
    g = torch.Generator().manual_seed(3)
    h = (torch.randn((3, HC * HS), generator=g) * 2).bfloat16()
    y = torch.randn((3, HS), generator=g).bfloat16()
    iny = (torch.randn((3, HC), generator=g) * 3).bfloat16()
    with torch.no_grad():
        for args in ((h[:1],), (h[:1], y[:1], iny[:1])):
            metodo = m.mix if len(args) == 1 else m.combine_and_mix
            antes = dict(cableado)
            ho, ent, zi = metodo(*args)
            assert cableado["sk55"] == antes["sk55"] + 1
            assert cableado["bf16"] == antes["bf16"]
            pe = {k: v.numpy() for k, v in ref.items()}
            pe["sg_d"] = h8.signos(HC * HS).numpy()
            pe["sg_u"] = h8.signos(RANGO).numpy()
            cy = _bits(args[1]) if len(args) > 1 else np.zeros((1, HS), np.uint16)
            ci = _bits(args[2]) if len(args) > 1 else np.zeros((1, HC), np.uint16)
            ho_r, _, ent_r, z_r = emu.lectura(_bits(h[:1]), cy, ci, _bits(m.hc_norm.weight),
                                              pe, EPS)
            assert np.array_equal(_bits(ent), ent_r)
            if len(args) == 1:
                assert ho is args[0]
            else:
                assert np.array_equal(_bits(ho), ho_r)
            if use_combine:
                assert np.array_equal(_bits(zi), z_r[:, RANGO : RANGO + HC])
            else:
                assert zi is None
            # la misma fila por el camino bf16 (3 filas): cerca, con el error de w8fh
            antes = dict(cableado)
            ho3, ent3, zi3 = metodo(*(a.expand(3, -1).contiguous() for a in args))
            assert cableado["sk55"] == antes["sk55"]
            assert cableado["bf16"] == antes["bf16"] + 1
            rel = ((a_f32(_bits(ent)) - ent3[:1].float().numpy()).__abs__().max()
                   / np.abs(ent3[:1].float().numpy()).max())
            print(f"\ncombine={use_combine} pendiente={len(args) > 1}: entrada int8 contra "
                  f"bf16 {rel:.2e}")
            assert rel < 3e-2
            if use_combine:
                assert zi3.shape == (3, HC)
                rz = (zi.float() - zi3[:1].float()).abs().max() / zi3.float().abs().max()
                assert rz < 3e-2, rz
            else:
                assert zi3 is None


def _emu_a8(cuenta):
    """SK-80/SK-81 por sk80_emu (T filas, con rep), contando llamadas."""
    import sk80_emu

    def f(h, y, iny, w, qd, sd, qu, su, eps, rep=False, **_):
        cuenta[0] += 1
        T = h.shape[0]
        pe = {"qd": qd.numpy(), "sd": sd.numpy(), "qu": qu.numpy(), "su": su.numpy(),
              "sg_d": h8.signos(HC * HS).numpy(), "sg_u": h8.signos(RANGO).numpy()}
        cy = np.zeros((T, HS), np.uint16) if y is None else _bits(y)
        ci = np.zeros((T, HC), np.uint16) if iny is None else _bits(iny)
        ho, xn, ent, z = sk80_emu.lectura(_bits(h), cy, ci, _bits(w), pe, eps, rep=rep)
        zi = _bf(z[:, RANGO : RANGO + HC]) if qd.shape[0] > RANGO else None
        return _bf(ho), _bf(xn), _bf(ent), zi

    return f


@pytest.mark.parametrize("a8,sirve", [(False, False), (True, False), (True, True)])
def test_hc_a8_elige_sk80(cableado, monkeypatch, tmp_path, a8, sirve):
    """Con VLLM_Q4_HC_A8=1 la lectura de 1 a 8 filas va por SK-81 (aca sk80_emu, bit a
    bit); con _sk81_sirve apagado, 1 fila por SK-80 y 2 a 8 por el camino bf16; 9 filas por
    el camino bf16. Sin la llave, 1 fila por SK-55 y mas por el camino bf16, como siempre."""
    import sk80_emu

    monkeypatch.setattr(h8, "_a8", [False])
    monkeypatch.setattr(h8, "_sk81_sirve", [sirve])
    monkeypatch.setenv("VLLM_Q4_HC_A8", "1" if a8 else "0")
    n80 = [0]

    sk80, sk81 = _emu_a8(n80), _emu_a8(n81 := [0])
    monkeypatch.setattr(h8, "lectura_cuda80", sk80)
    monkeypatch.setattr(h8, "lectura_cuda81", sk81)
    m = _gated(True)
    caja = torch.nn.Module()
    caja.hc = m
    h8.al_cargar(caja, carpeta=tmp_path)
    assert h8._a8[0] is a8
    g = torch.Generator().manual_seed(4)
    h = (torch.randn((1, HC * HS), generator=g) * 2).bfloat16()
    y = torch.randn((1, HS), generator=g).bfloat16()
    iny = (torch.randn((1, HC), generator=g) * 3).bfloat16()
    with torch.no_grad():
        ho, ent, zi = m.combine_and_mix(h, y, iny)
        por81 = int(a8 and sirve)
        assert (n80[0] + n81[0], n81[0], cableado["sk55"]) == (
            (1, por81, 0) if a8 else (0, 0, 1))
        m.combine_and_mix(*(a.expand(3, -1).contiguous() for a in (h, y, iny)))
        assert n80[0] == int(a8 and not sirve) and n81[0] == 2 * por81
        assert cableado["bf16"] == 1 - por81
        m.combine_and_mix(*(a.expand(9, -1).contiguous() for a in (h, y, iny)))
        assert n81[0] == 2 * por81 and cableado["bf16"] == 2 - por81
    if a8:
        pe = {k: getattr(m, f"hc_i8_{k}").numpy() for k in ("qd", "sd", "qu", "su")}
        pe["sg_d"] = h8.signos(HC * HS).numpy()
        pe["sg_u"] = h8.signos(RANGO).numpy()
        _, _, ent_r, _ = sk80_emu.lectura(_bits(h), _bits(y), _bits(iny),
                                          _bits(m.hc_norm.weight), pe, EPS)
        assert np.array_equal(_bits(ent), ent_r)


def test_modelo_chico_con_la_llave(monkeypatch):
    """Con la llave, el modelo chico llama a al_cargar al cargar y no convierte nada."""
    import test_q4_vllm_vs_hf as hf

    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    monkeypatch.setenv("VLLM_Q4_HC_INT8", "1")
    vistos = []
    original = h8.al_cargar
    monkeypatch.setattr(h8, "al_cargar", lambda mod, **kw: (vistos.append(mod),
                                                             original(mod, **kw)))
    with pytest.MonkeyPatch.context() as mp:
        hf.sustituir(mp)
        oraculo = hf.armar_oraculo()
        fork, vc = hf.armar_fork()
        fork.load_weights(hf.pesos_como_checkpoint(oraculo))
        process_weights_after_loading(fork, vc.model_config, torch.device("cpu"))
    assert len(vistos) == 1
    hcs = [m for m in fork.modules() if isinstance(m, GatedResidual)]
    assert hcs and not any(m.hc_int8 for m in hcs)


def test_ranuras_por_stream():
    clave = ("prueba", ())
    h8._ranuras.pop(clave, None)
    h8._lleno.discard(clave)
    assert h8.ranura_sk55(clave, 0xA, False, n=3) == 0
    assert h8.ranura_sk55(clave, 0xB, True, n=3) == 1
    assert h8.ranura_sk55(clave, 0xA, True, n=3) == 0
    assert h8.ranura_sk55(clave, 0xC, False, n=3) == 2
    assert h8.ranura_sk55(clave, 0xD, False, n=3) is None
    assert clave in h8._lleno
    assert h8.ranura_sk55(clave, 0xE, True, n=3) is None
    assert h8.ranura_sk55(clave, 0xB, False, n=3) == 1
    assert h8._ranuras[clave] == {0xA: 0, 0xB: 1, 0xC: 2}


def test_sk80_no_cae_a_otra_receta(monkeypatch, caplog):
    """Con DBO SK-80 es error (no SK-53 + SK-54); el aviso del tope se ve en el registro
    una vez por placa y en cero no dice nada."""
    monkeypatch.setattr(h8, "_sin_sk55", [True])
    h = torch.zeros((1, HC * HS), dtype=torch.bfloat16)
    with pytest.raises(h8.ErrorHcA8):
        h8.lectura_cuda80(h, None, None, h[0], None, None, None, None, EPS)
    monkeypatch.setattr(h8, "_avisado", set())
    aviso = torch.zeros(1, dtype=torch.int32)
    assert not h8.mirar_aviso(7, aviso)
    aviso[0] = 1
    assert h8.mirar_aviso(7, aviso) and h8.mirar_aviso(7, aviso)
    assert h8._avisado == {7}


def test_rep_adentro(cableado, monkeypatch, tmp_path):
    """La primera lectura con h [T, 2048] (el repeat adentro) da lo mismo que con h
    repetida, con 1, 3 y 17 filas, y ho sale [T, 8192] con las 4 copias."""
    monkeypatch.setattr(h8, "_a8", [False])
    monkeypatch.setenv("VLLM_Q4_HC_A8", "1")
    monkeypatch.setattr(h8, "lectura_cuda80", _emu_a8([0]))
    monkeypatch.setattr(h8, "lectura_cuda81", _emu_a8([0]))
    m = _gated(False)
    caja = torch.nn.Module()
    caja.hc = m
    h8.al_cargar(caja, carpeta=tmp_path)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for T in (1, 3, 17):
            h1 = (torch.randn((T, HS), generator=g) * 2).bfloat16()
            hr = h1.repeat(1, HC)
            ho_a, ent_a, _ = m.mix(h1)
            ho_b, ent_b, _ = m.mix(hr)
            assert ho_a.shape == (T, HC * HS) and torch.equal(ho_a, hr), T
            assert torch.equal(ent_a, ent_b), T
