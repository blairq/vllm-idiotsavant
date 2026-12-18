# SPDX-License-Identifier: Apache-2.0
"""El arbol reducido del Qwen4 por el camino de QSA de la candidata, en la placa: KV
int8 (``VLLM_Q4_KV_INT8``: sk47 escribe, sk46 lee) y el preindexador fusionado.

Que garantiza (arbol: cadena 0..5, hojas 6 y 7 colgadas de 2 y 4, posicion = base +
profundidad; seleccion estable, la de la candidata):

- KV int8: cada nodo da los mismos bits que la fila de su profundidad en una cadena de
  8 filas que pasa por su camino (la KV de cada fila escrita por sk47 en la ranura de su
  fila; sk46 da lo mismo para cualquier numero de piezas, asi que la comparacion bit a
  bit vale por construccion);
- preindexador fusionado (``qsa_pre_indexer``) con los metadatos de la opcion
  (``arbol_q4.ajustar_qsa`` sobre las ranuras del anillo y de la cache comprimida que
  arma upstream por fila): la q de cada nodo da los bits de la fila de su profundidad
  en la cadena de su camino; la cache comprimida queda bit a bit como despues de la
  cadena de 6 filas sola (una hoja no cierra grupo) y el anillo de claves crudas
  tambien, salvo las ranuras de las filas de las hojas (base + fila, despues del final
  de la cadena), donde cada hoja deja su clave para la compactacion.

Como correr (por el panel, con la placa libre):
    .venv/bin/python tools/idiotsavant/qwen4/lanzar_q4.py pruebas \
        tests/idiotsavant/test_qsa_arbol_int8_q4.py --fondo
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qsa_arbol_atencion_q4 as A  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita GPU")

DEV = "cuda"
BASE, RATIO, TOPK = A.BASE, A.RATIO, A.TOPK
REDUCIDO = A.REDUCIDO
BS8 = 16
espacio = A.espacio  # fixture


def _prof():
    from vllm.idiotsavant import arbol_q4

    return arbol_q4.profundidades(REDUCIDO)


class Mundo8(A.Mundo):
    """El mundo de ``test_qsa_arbol_atencion_q4`` (cache comprimida y q del
    indexador) con la KV de la atencion en int8, una placa de TP=2."""

    def __init__(self, g):
        from vllm.idiotsavant import qsa_kv_int8_q4 as K8

        super().__init__(g)
        self.K8 = K8
        n = (BASE + 8) // BS8 + 2
        self.kv = torch.zeros(n, 1, BS8, K8.BYTES_TOKEN, dtype=torch.int8,
                              device=DEV)
        self.tabla8 = torch.randperm(n, generator=g).to(torch.int32)[None].to(DEV)
        self.ek = K8.ek_de_knorm(torch.zeros(K8.QD))
        self.mbs, self.m64 = K8.magias(BS8)
        self.esp = K8.espacio(torch.device(DEV), 4096)

        def r(*s, e=1.0):
            return (torch.randn(*s, generator=g) * e).to(torch.bfloat16).to(DEV)

        # el contexto (posiciones 0..base-1), escrito por sk47
        K8.escribir(r(BASE, K8.G, K8.QD), r(BASE, 1, K8.QD, e=0.5),
                    r(BASE, 1, K8.QD), self._ranuras(range(BASE)), self.kv, self.ek,
                    self.esp, self.m64)
        self.kf8, self.vf8 = r(8, 1, K8.QD, e=0.5), r(8, 1, K8.QD)
        self.q8 = r(8, K8.G, K8.QD)
        self.relleno8 = [r(8, 1, K8.QD, e=0.5), r(8, 1, K8.QD), r(8, K8.G, K8.QD)]

    def _ranuras(self, posiciones):
        t = self.tabla8[0].cpu().long()
        return torch.tensor([int(t[p // BS8]) * BS8 + p % BS8 for p in posiciones],
                            dtype=torch.int64, device=DEV)

    def correr8(self, filas, qis, posiciones, propio):
        """``filas`` = [(k, v, q)] de las 8 filas, escritas en base + fila."""
        from vllm.models.qwen4_exp.nvidia.ops import qsa

        K8 = self.K8
        kv = self.kv.clone()
        k = torch.stack([f[0] for f in filas])
        v = torch.stack([f[1] for f in filas])
        q = torch.stack([f[2] for f in filas])
        K8.escribir(q, k, v, self._ranuras(range(BASE, BASE + 8)), kv, self.ek,
                    self.esp, self.m64)
        req = torch.zeros(8, dtype=torch.int32, device=DEV)
        largos = torch.tensor([BASE + 8], dtype=torch.int32, device=DEV)
        idx = qsa.qsa_select_paged_tokens(
            torch.stack(qis), self.comp, self.tabla_c, req,
            torch.tensor(posiciones, dtype=torch.int64, device=DEV), largos, TOPK,
            RATIO, propio=None if propio is None else torch.tensor(
                propio, dtype=torch.int64, device=DEV))
        out = torch.empty(8, K8.G, K8.QD, dtype=torch.bfloat16, device=DEV)
        K8.atender(8, kv, idx, req, self.tabla8.contiguous(), out, self.esp, self.mbs)
        torch.cuda.synchronize()
        return out


def test_kv_int8_cada_nodo_igual_a_su_camino(espacio, monkeypatch):
    monkeypatch.setenv("VLLM_Q4_QSA_TOPK_ESTABLE", "1")
    m = Mundo8(torch.Generator().manual_seed(82))
    prof = _prof()
    arbol = m.correr8([(m.kf8[f], m.vf8[f], m.q8[f]) for f in range(8)],
                      [m.qi[f] for f in range(8)], [BASE + d for d in prof],
                      [BASE + f for f in range(8)])
    rk, rv, rq = m.relleno8
    rqi = m.relleno[3]
    for f in range(8):
        cam = A._camino(REDUCIDO, f)
        filas = [(m.kf8[x], m.vf8[x], m.q8[x]) for x in cam] + [
            (rk[i], rv[i], rq[i]) for i in range(len(cam), 8)]
        qis = [m.qi[x] for x in cam] + [rqi[i] for i in range(len(cam), 8)]
        cadena = m.correr8(filas, qis, [BASE + i for i in range(8)], None)
        assert torch.equal(arbol[f], cadena[prof[f]]), f


# --- preindexador fusionado ---------------------------------------------------------

HQ, D, CR = 4, 128, 4
ANILLO = 16
COMP_PAGE = 4
EPS = 1e-6


class Pre:
    def __init__(self, g):
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.rotary_embedding import get_rope

        with set_current_vllm_config(VllmConfig()), torch.device(DEV):
            self.rope = get_rope(head_size=256, max_position=32768,
                                 rope_parameters={"partial_rotary_factor": 0.25,
                                                  "rope_theta": 10000000,
                                                  "rope_type": "default"},
                                 dtype=torch.bfloat16)

        def r(*s, e=1.0):
            return (torch.randn(*s, generator=g) * e).to(torch.bfloat16).to(DEV)

        self.filas = r(8, (HQ + 1) * D)
        self.relleno = r(8, (HQ + 1) * D)
        self.qw, self.kw = r(D, e=0.2), r(D, e=0.2)
        self.tabla_anillo = torch.zeros(1, 1, dtype=torch.int32, device=DEV)
        nc = (BASE + 8) // CR // COMP_PAGE + 2
        self.tabla_c = torch.randperm(nc, generator=g).to(torch.int32)[None].to(DEV)
        self.anillo = torch.zeros(1, ANILLO, 1, D, dtype=torch.bfloat16, device=DEV)
        for p in range(BASE - 3, BASE):  # la historia que leen los grupos del paso
            self.anillo[0, p % ANILLO, 0] = r(D)
        self.comp = torch.zeros(nc, COMP_PAGE, 1, D, dtype=torch.bfloat16, device=DEV)

    def correr(self, filas, n, retro=None):
        """El preindexador sobre ``n`` filas en base..base + n - 1 (por fila); con
        ``retro`` (fila - profundidad), los metadatos de la opcion."""
        from vllm.idiotsavant import arbol_q4
        from vllm.models.qwen4_exp.common.qsa_cache import (
            circular_qsa_slot_mapping,
            compressed_qsa_slot_mapping,
        )
        from vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer import qsa_pre_indexer

        t2r = torch.zeros(n, dtype=torch.int32, device=DEV)
        qsl = torch.tensor([0, n], dtype=torch.int32, device=DEV)
        por_fila = torch.arange(BASE, BASE + n, dtype=torch.int64, device=DEV)
        anillo_s = circular_qsa_slot_mapping(self.tabla_anillo, t2r, por_fila,
                                             ANILLO, qsl)
        comp_s = compressed_qsa_slot_mapping(self.tabla_c, t2r, por_fila, COMP_PAGE,
                                             CR)
        logical = por_fila.clone()  # el del anillo: queda por fila
        posiciones = por_fila.clone()  # las de RoPE (las del modelo)
        if retro is not None:
            a = arbol_q4.placa(torch.device(DEV))
            a.retro.zero_()
            a.retro[:n] = torch.tensor(retro, device=DEV)
            arbol_q4.ajustar_qsa(logical.device, logical, anillo_s, posiciones=False)
            arbol_q4.ajustar_qsa(logical.device, por_fila.clone(), comp_s,
                                 posiciones=True)
            posiciones -= a.retro[:n]  # base + profundidad (lo arma el runner)
            a.retro.zero_()
        grupos = (BASE + n) // CR - BASE // CR
        trabajo = torch.full(((n + CR - 1) // CR, 2), -1, dtype=torch.int32,
                             device=DEV)
        for i in range(max(grupos, 1)):
            trabajo[i, 0], trabajo[i, 1] = 0, i
        anillo, comp = self.anillo.clone(), self.comp.clone()
        q = torch.empty(n, HQ, D, dtype=torch.bfloat16, device=DEV)
        qsa_pre_indexer(filas[:, : HQ * D], filas[:, HQ * D:], posiciones,
                        self.rope.cos_sin_cache, self.qw, self.kw, EPS, q, anillo,
                        anillo_s, self.tabla_anillo, qsl, logical, comp, comp_s,
                        trabajo, compress_ratio=CR, mrope_section=None,
                        rope_pos_offset=None)
        torch.cuda.synchronize()
        return q, anillo, comp


def test_preindexador_fusionado_con_el_arbol(monkeypatch):
    from vllm.idiotsavant import arbol_q4

    monkeypatch.setattr(arbol_q4, "ACTIVO", True)
    monkeypatch.setattr(arbol_q4, "_placas", {})
    arbol_q4.reservar(1, torch.device(DEV), 64)
    pre = Pre(torch.Generator().manual_seed(83))
    prof = _prof()
    q, anillo, comp = pre.correr(pre.filas, 8, [f - prof[f] for f in range(8)])
    # la q de cada nodo: la de la fila de su profundidad en la cadena de su camino
    for f in range(8):
        cam = A._camino(REDUCIDO, f)
        filas = torch.cat([pre.filas[cam], pre.relleno[len(cam):]])
        qc, _, _ = pre.correr(filas, 8)
        assert torch.equal(q[f], qc[prof[f]]), f
    # el anillo y la cache comprimida: como despues de la cadena 0..5 sola, salvo
    # las ranuras de las filas de las hojas (6 y 7), que tienen su clave
    _, anillo6, comp6 = pre.correr(pre.filas[:6], 6)
    hojas = [(BASE + f) % ANILLO for f in (6, 7)]
    otras = [i for i in range(ANILLO) if i not in hojas]
    assert torch.equal(anillo[:, otras].view(torch.int16),
                       anillo6[:, otras].view(torch.int16))
    assert not torch.equal(anillo[:, hojas], anillo6[:, hojas])
    assert torch.equal(comp.view(torch.int16), comp6.view(torch.int16))
    assert not torch.equal(comp6, pre.comp)  # el paso cerro al menos un grupo
