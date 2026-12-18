# SPDX-License-Identifier: Apache-2.0
"""``hoja_unica_q4`` (``VLLM_Q4_ARBOL_HOJA_UNICA``) en la placa: el segundo candidato
por paso que lanza el recorrido del borrador (``segundo``) contra una referencia en
Python, con y sin penalizaciones (repeticion, frecuencia, presencia; los tokens ya
sorteados en el recorrido cuentan), y ``corregir``: cambia el alternativo solo donde
la fila filtrada no tiene otro candidato vivo y hay temperatura.

La exactitud en distribucion de la hoja determinista va en
``test_arbol_residuo_q4.py`` (``medible_unica``) y la igualdad de SK-104 con la
referencia en ``test_residuo_sk104_q4.py`` (``unica``).

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_hoja_unica_q4.py --fondo
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
SLOTS = 9
R = 6
S = 7  # pasos del borrador
KC = 20  # candidatos
V = 500


def _entrada(gen, penalidades):
    sl = torch.randperm(SLOTS, generator=gen)[:R]
    sim = sl.repeat_interleave(S).to(torch.int32)  # sample_idx_mapping [R*S]
    cand = torch.stack([torch.randperm(V, generator=gen)[:KC] for _ in range(R * S)])
    scores = torch.randn(R * S, KC, KC, generator=gen) * 2
    # empates: el mismo puntaje en dos candidatos de algunas filas
    scores[:, :, 3] = torch.where(torch.rand(R * S, KC, generator=gen) < 0.2,
                                  scores[:, :, 4], scores[:, :, 3])
    params = torch.zeros(5, SLOTS)
    params[0] = 1.0
    if penalidades:
        params[0] = torch.rand(SLOTS, generator=gen) + 0.8
        params[1] = torch.rand(SLOTS, generator=gen) * 0.5
        params[2] = torch.rand(SLOTS, generator=gen) * 0.5
    mask = torch.randint(-2**31, 2**31 - 1, (SLOTS, (V + 31) // 32), generator=gen,
                         dtype=torch.int64).to(torch.int32)
    counts = torch.randint(0, 3, (SLOTS, V), generator=gen, dtype=torch.int32)
    counts *= torch.rand(SLOTS, V, generator=gen) < 0.1
    # tokens del recorrido: un candidato cualquiera de cada paso
    elegido = torch.randint(0, KC, (R * S,), generator=gen)
    tokens = cand.gather(1, elegido[:, None]).squeeze(1)
    return sim, cand, scores, params, mask, counts, tokens


def _referencia(sim, cand, scores, params, mask, counts, tokens, penalidades):
    out = {}
    for r in range(R):
        s0 = int(sim[r * S])
        drafted, previo = [], 0
        for s in range(S):
            f = r * S + s
            x = scores[f, previo].double().clone()
            ids = cand[f]
            tok = int(tokens[f])
            if penalidades:
                rep, fr, pr = (float(params[i, s0]) for i in range(3))
                if rep != 1.0 or fr != 0.0 or pr != 0.0:
                    for i in range(KC):
                        t = int(ids[i])
                        c = int(counts[s0, t]) + drafted.count(t)
                        w = int(mask[s0, t // 32]) & 0xFFFFFFFF
                        en_prompt = (w >> (t % 32)) & 1
                        esc = rep if (en_prompt or c > 0) else 1.0
                        v = float(scores[f, previo, i])
                        if rep != 1.0:
                            v = v / esc if v > 0 else v * esc
                        x[i] = v - fr * c - pr * (c > 0)
            otros = [i for i in range(KC) if int(ids[i]) != tok]
            mejor = max(float(x[i]) for i in otros)
            out[(s0, s)] = int(ids[min(i for i in otros if float(x[i]) == mejor)])
            drafted.append(tok)
            previo = min(i for i in range(KC) if int(ids[i]) == tok)
    return out


@pytest.mark.parametrize("penalidades", [False, True])
def test_segundo_igual_a_la_referencia(penalidades):
    from vllm.idiotsavant import hoja_unica_q4 as hu

    gen = torch.Generator().manual_seed(20261217 + penalidades)
    malos, total = [], 0
    for _ in range(20):
        sim, cand, scores, params, mask, counts, tokens = _entrada(gen, penalidades)
        ref = _referencia(sim, cand, scores, params, mask, counts, tokens,
                          penalidades)
        out = torch.full((SLOTS, hu.KMAX), -7, dtype=torch.int64, device=DEV)
        hu.segundo(scores.to(DEV), cand.to(DEV), tokens.to(DEV), sim.to(DEV),
                   params.to(DEV), mask.to(DEV), counts.to(DEV), out, R, S, KC,
                   penalidades)
        o = out.cpu()
        for (s0, s), t in ref.items():
            total += 1
            if int(o[s0, s]) != t:
                malos.append(((s0, s), int(o[s0, s]), t))
    print(f"penalidades {penalidades}: {total} pasos, distintos {len(malos)}")
    # fp32 en la placa contra fp64: a lo sumo un empate numerico raro
    assert len(malos) <= 1, malos[:5]


def test_corregir_solo_con_un_candidato():
    from vllm.idiotsavant import hoja_unica_q4 as hu

    gen = torch.Generator().manual_seed(7)
    K, TK = 7, 16
    idx = torch.randperm(SLOTS, generator=gen)[:R].to(torch.int32)
    cand = torch.randint(0, V, (SLOTS, K, TK), generator=gen)
    draft = cand[idx.long(), :, 0].clone()  # el de la cadena: el candidato 0
    sc = torch.randn(R, K, TK, generator=gen)
    solo = torch.rand(R, K, generator=gen) < 0.5
    sc[:, :, 1:] = torch.where(solo[..., None], float("-inf"), sc[:, :, 1:])
    temp = torch.ones(SLOTS)
    temp[idx[0].long()] = 0.0
    alt2 = torch.randint(0, V, (SLOTS, hu.KMAX), generator=gen)
    alt2[idx[1].long(), 0] = draft[1, 0]  # x2 = la cadena: no cambia
    alt = torch.full((SLOTS, K), -1, dtype=torch.int64)
    a = alt.to(DEV)
    hu.corregir(sc.to(DEV), cand.to(DEV), draft.to(DEV), idx.to(DEV), temp.to(DEV),
                alt2.to(DEV), a)
    a = a.cpu()
    esperado = alt.clone()
    for r in range(R):
        s0 = int(idx[r])
        for s in range(K):
            if (solo[r, s] and temp[s0] > 0
                    and int(alt2[s0, s]) != int(draft[r, s])):
                esperado[s0, s] = alt2[s0, s]
    assert torch.equal(a, esperado)
    assert int((a != -1).sum()) > 5
