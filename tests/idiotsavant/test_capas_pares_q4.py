"""``capas_pares_q4.py`` sobre estados chicos armados a mano, en CPU.

Garantiza: el error por capa es el de cada version contra w4_32 (y la directa
vllm <-> w4_16), los estados bf16 guardados como int16 se leen bien, y en los logits
la diferencia pareada KL(v||vllm) - KL(v||w4_16) sale con el signo y la mascara
correctos (vllm con mas ruido da > 0; sin ruido extra, 0).

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_capas_pares_q4.py
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                       / "idiotsavant" / "qwen4_looped"))
import capas_pares_q4 as cp  # noqa: E402

S, L, A, V = 2, 512, 16, 11


def _bf16_int16(x):
    return (x.astype(np.float32).view(np.int32) >> 16).astype(np.int16)


def _estados(tmp_path, ruido_vllm):
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (S, L, A)).astype(np.float32)
    w4 = base + rng.normal(0, 0.1, base.shape).astype(np.float32)
    w16 = w4 + rng.normal(0, 0.01, base.shape).astype(np.float32)
    vl = w4 + rng.normal(0, ruido_vllm, base.shape).astype(np.float32)
    for n, x in {"base32": base, "w4_32": w4, "w4_16": w16, "vllm": vl}.items():
        d = tmp_path / n
        d.mkdir()
        np.save(d / "c00p0.npy", _bf16_int16(x) if n == "w4_16" else x)
        np.savez(d / "sub_c00.npz", attn=x[..., :8], mlp=x[..., 8:])
    return {"base32": base, "w4_32": w4, "w4_16": w16, "vllm": vl}


def _logprobs(h):
    W = np.linspace(-1, 1, A * V).reshape(A, V)
    z = h.astype(np.float64) @ W * 3
    z -= z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def test_por_capa_contra_w4_32_y_directa(tmp_path):
    x = _estados(tmp_path, 0.03)
    f = cp.por_capa(tmp_path, 1)[0]
    assert f["res_vllm"] == np.float64(cp.rel(x["vllm"], x["w4_32"]))
    assert abs(f["res_w4_16"] - cp.rel(x["w4_16"], x["w4_32"])) < 1e-3
    assert f["res_vllm"] > 2 * f["res_w4_16"]
    assert abs(f["res_directa"] - cp.rel(x["vllm"], x["w4_16"])) < 1e-3
    assert f["mlp_vllm"] == np.float64(cp.rel(x["vllm"][..., 8:], x["w4_32"][..., 8:]))


def test_diferencia_pareada_en_los_logits(tmp_path):
    for ruido, signo in ((0.03, 1), (0.01, 0)):
        d = tmp_path / str(ruido)
        d.mkdir()
        x = _estados(d, ruido)
        ultimos = {n: cp.leer(d, n, 0) for n in cp.NOMBRES}
        kl = cp.kl_finales(ultimos, _logprobs)
        assert set(kl) == {(v, o) for v in ("base32", "w4_32")
                           for o in ("vllm", "w4_16")}
        m = np.zeros((S, L), bool)
        m[:, 300:] = True
        media, ee, bloques, n = cp.pareado(kl[("w4_32", "vllm")]
                                           - kl[("w4_32", "w4_16")], m)
        assert (bloques, n) == (S * 1, S * (L - 300))
        if signo:
            assert media > 3 * ee > 0
        else:
            assert abs(media) < 3 * max(ee, 1e-9) + 1e-6
    assert x["vllm"].shape == (S, L, A)
