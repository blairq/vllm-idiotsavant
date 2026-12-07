"""Las cachés de la QSA de Qwen4 a lo largo de pasos de verificación especulativa.

Para la pregunta: con DFlash2 el objetivo verifica T = 2..16 filas por paso y rechaza
parte; ¿qué queda de los tokens rechazados en la KV int8 (sk47), en el anillo de claves
crudas del indexador y en la caché comprimida, y puede una fila aceptada leer algo de
ellos?

Modelo, paso por paso, de lo que hace el código servido (sin la placa):

- KV int8: ``sk47_emu`` escribe K y V de todas las filas del paso en su slot de la tabla
  de bloques (``qsa_kv_int8.py``: ``escribir`` con ``slot_mapping`` entero).
- Anillo de claves crudas: el slot sale de ``circular_qsa_slot_mapping`` (la función del
  fork, en CPU) con la capacidad de ``qsa_ring_capacity``; se escribe después de leer,
  como el trabajo 0 de ``_qsa_pre_indexer_kernel`` (``debug_barrier`` y después solo
  las últimas ``min(T, C)`` filas).
- Caché comprimida: un grupo por fila con (pos + 1) % 4 == 0; los miembros del paso
  salen de las filas del paso y los anteriores del anillo (``pos % C``), como en el
  kernel; el slot sale de ``compressed_qsa_slot_mapping``. La clave comprimida es el
  promedio de los 4 miembros (la norma y la RoPE del kernel son una función fija de
  ellos: no cambian la pregunta).
- Indexador: grupos visibles = min((pos + 1) // 4, seq // 4) (``qsa_mqa_paged``),
  puntaje sum_h relu(q_h · k_g), los 512 mejores (o todos, si hay menos) y la expansión
  de ``_expand_qsa_indices_kernel`` (cola abierta de hasta 3).
- Atención: ``sk45_emu`` (los bits de sk46) sobre la lista.

Cada (posición, token) tiene sus claves fijas (``_vec``), así que dos corridas que
procesan los mismos tokens aceptados en pasos distintos tienen que dar los mismos bits.
"""

import importlib.util
import pathlib

import numpy as np

_AQUI = pathlib.Path(__file__).resolve().parent


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, _AQUI / f"{nombre}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _cargar("sk45_emu")
W = _cargar("sk47_emu")
C57 = _cargar("sk57_emu")

RATIO = 4
BLOQUES_TOPK = 512
DIM_IDX = 16          # dimension de las claves del indexador en el modelo (no importa)
CABEZAS_IDX = 4
BS = 16               # bloque de la KV principal (y de la comprimida)


def _vec(pos, tok, tipo, forma, escala=1.0):
    rng = np.random.default_rng([int(pos), int(tok), tipo])
    return rng.standard_normal(forma) * escala


def expandir(bloques, pos, seq_len):
    """``_expand_qsa_indices_kernel`` para una fila: bloques [512] con -1 de relleno."""
    visibles = min((pos + 1) // RATIO, seq_len // RATIO, BLOQUES_TOPK)
    cols = np.arange(R.NIDX)
    expandidos = visibles * RATIO
    cola_ini = ((pos + 1) // RATIO) * RATIO
    cola = (pos + 1) - cola_ini
    es_exp = cols < expandidos
    b = np.where(es_exp, bloques[np.minimum(cols // RATIO, BLOQUES_TOPK - 1)], -1)
    exp = b * RATIO + cols % RATIO
    desde = cols - expandidos
    es_cola = (cols >= expandidos) & (desde < cola) & (desde < RATIO - 1)
    tok = np.where(es_exp, exp, cola_ini + desde)
    valido = (es_exp | es_cola) & (tok >= 0) & (tok < seq_len)
    return np.where(valido, tok, -1).astype(np.int32)


class CachesQSA:
    """Las tres cachés de una capa QSA (un pedido, TP de una placa)."""

    def __init__(self, capacidad_anillo, max_pos=4096):
        import torch

        self.torch = torch
        self.C = capacidad_anillo
        npag = -(-max_pos // BS)
        self.blk = BS * R.BYTES_TOKEN
        self.bt = np.arange(npag, dtype=np.int32)[None]
        self.pool = np.zeros(npag * self.blk, np.int8)
        self.anillo = np.full((self.C, DIM_IDX), np.nan)
        self.comp = np.full((npag * BS, DIM_IDX), np.nan)
        grupos_max = -(-max_pos // (RATIO * BS))
        self.bt_comp = torch.arange(grupos_max, dtype=torch.int32)[None]

    # --- slots con las funciones del fork ---
    def _slots_anillo(self, pos):
        from vllm.models.qwen4_exp.common.qsa_cache import circular_qsa_slot_mapping

        t = self.torch
        n = len(pos)
        s = circular_qsa_slot_mapping(
            t.zeros(1, 1, dtype=t.int32), t.zeros(n, dtype=t.int32),
            t.as_tensor(pos), self.C, query_start_loc=t.tensor([0, n]))
        return s.numpy()

    def _slots_comp(self, pos):
        from vllm.models.qwen4_exp.common.qsa_cache import compressed_qsa_slot_mapping

        t = self.torch
        return compressed_qsa_slot_mapping(
            self.bt_comp, t.zeros(len(pos), dtype=t.int32), t.as_tensor(pos), BS,
            RATIO).numpy()

    def paso(self, n, tokens, atender=True):
        """Procesa las filas de posiciones n..n+T-1 con esos tokens (un paso del
        objetivo: prefill, decode o verificacion). Devuelve (bits [T,8,256], listas);
        con ``atender=False`` (el prefill del caso) solo escribe las cachés."""
        T = len(tokens)
        pos = np.arange(n, n + T, dtype=np.int64)
        seq = n + T
        crudas = np.stack([_vec(p, k, 0, DIM_IDX) for p, k in zip(pos, tokens)])
        # indexador: comprimir (miembros del paso o del anillo), despues el anillo
        sc = self._slots_comp(pos)
        for i, p in enumerate(pos):
            if (p + 1) % RATIO or p < RATIO - 1 or sc[i] < 0:
                continue
            miembros = []
            for q in range(p - RATIO + 1, p + 1):
                miembros.append(crudas[q - n] if q >= n else self.anillo[q % self.C])
            self.comp[sc[i]] = np.mean(miembros, axis=0)
        sa = self._slots_anillo(pos)
        for i in range(T):
            if sa[i] >= 0:
                self.anillo[sa[i] % self.C] = crudas[i]
        # KV int8 (sk47) de todas las filas
        k = W.a_bf16(np.stack([_vec(p, t, 1, 256, 0.8) for p, t in zip(pos, tokens)]))
        v = W.a_bf16(np.stack([_vec(p, t, 2, 256, 1.5) for p, t in zip(pos, tokens)]))
        q = W.a_bf16(np.stack([_vec(p, t, 3, (8, 256)) for p, t in zip(pos, tokens)]))
        slots = self.bt[0][pos // BS].astype(np.int64) * BS + pos % BS
        W.sk47_emu(q[:0], k, v, slots, 0, self.pool, BS, self.blk)
        q8, mqb = W.sk47_emu(q, k[:0], v[:0], np.zeros(0, np.int64), 0, self.pool, BS,
                             self.blk)
        if not atender:
            return None, None
        # seleccion y atencion
        idx = np.empty((T, R.NIDX), np.int32)
        for i, p in enumerate(pos):
            qi = np.stack([_vec(p, tokens[i], 4 + h, DIM_IDX) for h in
                           range(CABEZAS_IDX)])
            visibles = min((p + 1) // RATIO, seq // RATIO)
            grupos = np.arange(visibles)
            if visibles > BLOQUES_TOPK:
                kc = self.comp[self._slots_grupo(grupos)]
                punt = np.maximum(qi @ kc.T, 0).sum(0)
                grupos = np.sort(np.argsort(-punt, kind="stable")[:BLOQUES_TOPK])
            bloques = np.full(BLOQUES_TOPK, -1, np.int64)
            bloques[: len(grupos)] = grupos
            idx[i] = expandir(bloques, int(p), seq)
        t2r = np.zeros(T, np.int32)
        bits = R.sk45_emu(q8, mqb, self.pool, idx, t2r, self.bt, BS, self.blk)
        return bits, idx

    def _slots_grupo(self, grupos):
        bloques = self.bt_comp[0].numpy()[grupos // BS]
        return bloques.astype(np.int64) * BS + grupos % BS


def correr_verificacion(capacidad, inicio, pasos, semilla=0, max_pos=4096):
    """Prefill de 0..inicio-1 y despues pasos de verificacion (T, aceptados).

    Cada paso procesa [ultimo token comprometido, borradores...]; con ``aceptados`` = j
    quedan comprometidas las filas 0..j del paso y el paso siguiente empieza en
    n + j + 1 con un token nuevo (el corregido). Devuelve (cachés,
    {pos: (bits, lista)} de las filas comprometidas, tokens comprometidos).
    """
    rng = np.random.default_rng(semilla)
    c = CachesQSA(capacidad, max_pos)
    tokens = list(rng.integers(0, 1 << 30, inicio))
    c.paso(0, tokens, atender=False)            # el prefill
    filas = {}
    siguiente = int(rng.integers(0, 1 << 30))
    n = inicio
    for T, j in pasos:
        borradores = list(rng.integers(0, 1 << 30, T - 1))
        lote = [siguiente] + borradores
        bits, idx = c.paso(n, lote)
        for i in range(j + 1):
            filas[n + i] = (bits[i], idx[i])
        tokens += lote[: j + 1]
        siguiente = int(rng.integers(0, 1 << 30))
        while j + 1 < T and siguiente == lote[j + 1]:
            siguiente = int(rng.integers(0, 1 << 30))
        n += j + 1
    return c, filas, tokens


def correr_de_a_uno(capacidad, tokens, inicio, max_pos=4096):
    """La referencia: prefill de 0..inicio-1 y despues un token por paso."""
    c = CachesQSA(capacidad, max_pos)
    c.paso(0, tokens[:inicio], atender=False)
    filas = {}
    for p in range(inicio, len(tokens)):
        bits, idx = c.paso(p, [tokens[p]])
        filas[p] = (bits[0], idx[0])
    return c, filas
