"""Emulación en numpy de SK-51 (ids de n-gramas de la PLE + filas propias + lectura).

Hace lo mismo que ``vllm/idiotsavant/kernels/cuda/sk51_ple_ids.cu``, con la misma
aritmética entera (uint64 con desborde, Barrett para el módulo, módulo de piso para los
negativos), y trae las dos referencias del fork para compararla:

- ``ids_fork``: ``Qwen4ExpNGramEmbedding.compute_ngram_ids`` (ple_layer.py:412-476) tal
  cual, en torch, sobre un objeto con los buffers de la capa.
- ``salida_fork``: lo que deja ``VocabParallelEmbedding.forward`` con FP8 en un rango
  (``get_masked_input_and_mask`` + búsqueda + ``masked_fill``), antes del all-reduce.

No necesita GPU. La usan ``tests/idiotsavant/test_sk51_emu.py`` (CPU) y
``tests/idiotsavant/test_sk51.py`` (placa).
"""

from __future__ import annotations

import numpy as np
import torch

U64 = np.uint64
MASK64 = (1 << 64) - 1


class Constantes:
    """Multiplicadores, primos y desplazamientos de una capa PLE, más el EOS."""

    def __init__(self, mult, primos, desp, eos: int, hpn: int = 8):
        self.mult = [int(x) for x in mult]
        self.primos = [int(x) for x in primos]
        self.desp = [int(x) for x in desp]
        self.eos = int(eos)
        self.hpn = int(hpn)
        assert len(self.mult) == 3 and len(self.primos) == len(self.desp) == 2 * hpn
        self.mb = [MASK64 // p for p in self.primos]

    @classmethod
    def qwen4(cls) -> Constantes:
        """Las de la capa PLE 0 del Qwen4-35B-A3B, calculadas como el fork."""
        from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding as E

        mult = E._make_layer_multipliers(
            ngram_size=3, unigram_vocab_size=248320, seed=1234, ple_dense_layer_id=0
        )
        primos, desp, _ = E._make_vocab_layout(
            ngram_vocab_size_base=10_000_000, ngram_heads=16, ple_dense_layer_id=0
        )
        return cls(mult, primos, desp, eos=248044)

    def defines(self) -> list[str]:
        """Los -D con que se compila SK-51 para estas constantes."""
        d = [f"-DEOS={self.eos}LL"]
        d += [f"-DM{i}={m}ULL" for i, m in enumerate(self.mult)]
        d += [f"-DP{i}={p}ULL" for i, p in enumerate(self.primos)]
        d += [f"-DO{i}={o}ULL" for i, o in enumerate(self.desp)]
        return d


def mod_piso(x: np.ndarray, p: int, mb: int) -> np.ndarray:
    """x mod p de piso para x int64 (en bits uint64), con Barrett como el kernel."""
    x = x.astype(U64)
    neg = (x >> U64(63)) == U64(1)
    a = np.where(neg, ~x, x)
    # umulhi(a, mb) con enteros de Python: numpy no tiene producto de 128 bits.
    q = np.array([(int(v) * mb) >> 64 for v in a.tolist()], dtype=U64)
    with np.errstate(over="ignore"):
        r = a - q * U64(p)
    r = np.where(r >= U64(p), r - U64(p), r)
    return np.where(neg, U64(p - 1) - r, r)


def contexto(ids: np.ndarray, qsl: np.ndarray, ctx: np.ndarray):
    """(t0, a1, s2) por token, int64, como el kernel."""
    ids = np.asarray(ids, np.int64).reshape(-1)
    qsl = np.asarray(qsl, np.int64)
    ctx = np.asarray(ctx, np.int64).reshape(-1, 2)
    R = len(qsl) - 1
    t = np.arange(len(ids))
    r = np.searchsorted(qsl, t, side="right") - 1
    r = np.clip(r, 0, R - 1)
    c = t - qsl[r]
    prev1 = ids[np.maximum(t - 1, 0)]
    prev2 = ids[np.maximum(t - 2, 0)]
    a1 = np.where(c >= 1, prev1, ctx[r, 1])
    a2 = np.where(c >= 2, prev2, ctx[r, np.where(c > 0, 1, 0)])
    return ids, a1, a2, r, c


def ids_emu(K: Constantes, ids, qsl, ctx) -> np.ndarray:
    """Ids [T, 16] int64 de SK-51."""
    t0, a1, a2, _, _ = contexto(ids, qsl, ctx)
    s2 = np.where(a1 == K.eos, K.eos, a2)
    with np.errstate(over="ignore"):
        x2 = (t0.astype(U64) * U64(K.mult[0])) ^ (a1.astype(U64) * U64(K.mult[1]))
        x3 = x2 ^ (s2.astype(U64) * U64(K.mult[2]))
    out = np.empty((len(t0), 2 * K.hpn), np.int64)
    for h in range(2 * K.hpn):
        x = x2 if h < K.hpn else x3
        out[:, h] = (mod_piso(x, K.primos[h], K.mb[h]) + U64(K.desp[h])).astype(
            np.int64
        )
    return out


def fila_sintetica(filas: np.ndarray) -> np.ndarray:
    """128 bytes por fila calculados de su número: una tabla de cualquier tamaño sin
    alojarla (la de verdad son 20 GB)."""
    f = np.asarray(filas, np.uint64)[..., None]
    j = np.arange(128, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = f * U64(0x9E3779B97F4A7C15) + j * U64(0xBF58476D1CE4E5B9)
        x ^= x >> U64(29)
    return (x & U64(0xFF)).astype(np.uint8)


def _filas(tabla, idx: np.ndarray) -> np.ndarray:
    return tabla(idx) if callable(tabla) else np.asarray(tabla)[idx]


def salida_emu(ids_th: np.ndarray, tabla, inicio: int, fin: int) -> np.ndarray:
    """Bytes [T, 16, 128] de SK-51: la fila propia o ceros. ``tabla`` es [filas, 128]
    uint8 o una función fila local -> bytes (``fila_sintetica``)."""
    propia = (ids_th >= inicio) & (ids_th < fin)
    fila = np.where(propia, ids_th - inicio, 0)
    out = _filas(tabla, fila).copy()
    out[~propia] = 0
    return out


class _Capa:
    """Lo que compute_ngram_ids lee de self."""


def capa_fork(K: Constantes, n: int, R: int, device="cpu") -> _Capa:
    """Un objeto con lo que ``compute_ngram_ids`` lee de self, en ``device``."""
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding as E

    f = _Capa()
    f.ngram_size, f.heads_per_ngram, f.eos_token_id = 3, K.hpn, K.eos
    lng = dict(dtype=torch.long, device=device)
    f.layer_multipliers = torch.tensor(K.mult, **lng)
    f.ngram_heads_vocab_sizes = torch.tensor(K.primos, **lng)
    f.ngram_heads_offsets = torch.tensor(K.desp, **lng)
    f.positions_buffer = torch.arange(max(n, 1), **lng)
    f.padded_buffer = torch.full((max(R, 1), max(n, 1)), K.eos, **lng)
    f._shift_precompute, f._shift_apply = E._shift_precompute, E._shift_apply
    f.compute_ngram_ids = lambda *a: E.compute_ngram_ids(f, *a)
    return f


def ids_fork(K: Constantes, ids, qsl, ctx) -> np.ndarray:
    """compute_ngram_ids del fork en torch CPU."""
    n = len(np.asarray(ids).reshape(-1))
    f = capa_fork(K, n, len(qsl) - 1)
    out = f.compute_ngram_ids(
        torch.as_tensor(np.asarray(ids)),
        torch.as_tensor(np.asarray(qsl, np.int32)),
        torch.as_tensor(np.asarray(ctx).reshape(-1, 2)),
    )
    return out.numpy()


def escaladas(filas_por_rango: int, hpn: int = 8) -> Constantes:
    """Constantes como las del Qwen4 pero con una tabla de ~2 x ``filas_por_rango``
    filas: primos después de 2*filas/16, los multiplicadores y el EOS del Qwen4. Con
    el corte en ``filas_por_rango`` el rango 0 tiene los 2-gramas, como en TP=2."""
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding as E

    base = 2 * filas_por_rango // (2 * hpn)
    primos, desp, p = [], [], base
    for _ in range(2 * hpn):
        p = E._nth_prime_after(p, 1)
        primos.append(p)
    acum = 0
    for q in primos:
        desp.append(acum)
        acum += q
    q4 = Constantes.qwen4()
    return Constantes(q4.mult, primos, desp, q4.eos, hpn)


def salida_fork(ids_th: np.ndarray, tabla, inicio: int, fin: int) -> np.ndarray:
    """VocabParallelEmbedding.forward (FP8, un rango) antes del all-reduce."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        get_masked_input_and_mask,
    )

    x = torch.as_tensor(ids_th)
    m, mask = get_masked_input_and_mask(x, inicio, fin, 0, 0, 0)
    out = torch.as_tensor(_filas(tabla, m.long().numpy())).view(torch.int8)
    out.masked_fill_(mask.unsqueeze(-1), 0)
    return out.view(torch.uint8).numpy()
