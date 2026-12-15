"""Cabeza del borrador en CPU: los 16 candidatos del ``lm_head`` int8 del modelo y
los puntajes del selector, desde el estado final del borrador (``h5``).

Para las variantes que cambian el estado final (el adaptador). Lo que emula y su
fuente:

* ``lm_head`` int8rg del Qwen4 (``vllm/idiotsavant/lm_head_int8_q4.py``): la entrada
  bf16 se rota y pasa a int8 por token con SK-42bf (``tools/.../sk42bf_emu.py``, su
  especificacion bit a bit) y el producto es el de SK-56 (``emular``: entero exacto,
  fp32 al par, por la escala del token y la de la fila, bf16 al par). Aca el entero
  se arma con dos productos fp32 de 1024 columnas: cada uno es exacto
  (``|acc| <= 127^2 * 1024 < 2^24``), la suma va en float64. Mismos bits que
  ``emular`` (lo comprueba la prueba general).
* ``compute_candidates``: top-16 de esos logits (sin escala ni soft cap en el
  borrador del Qwen4: ``output_multiplier`` 1 y sin ``final_logit_softcapping``; sin
  PN149 ni PN159: el config del borrador no trae ``genesis_rotacion`` y el
  vocabulario recortado no esta activo). Los empates pueden quedar en otro orden.
* ``CandidateSelector`` (``qwen3_dflash2.py``, ``_score_edges``): ``hid =
  bf16(h W^T)``; ``pares[j, p, c] = unario[j, c] + bf16(sum_r bf16(pred[prev_p, r] *
  hid[j, r]) * succ[c, r])`` con ``prev`` = el ancla en la posicion 0 y los candidatos
  de la posicion anterior despues. Los redondeos intermedios a bf16 suponen que
  ``torch.compile`` guarda el producto antes del einsum; la diferencia con lo
  registrado se mide (``reproducir.py fidelidad``).
* Adaptador (seccion 2 del plan): ``h' = bf16(h + alfa * bf16(bf16(h A) B))``. Que
  el servidor vuelva a bf16 despues de sumar es un supuesto sobre A2.

``logits_reducidos`` hace lo mismo sobre un subconjunto del vocabulario: es exacto
en esas filas, pero el top-16 sobre el subconjunto puede no ser el del vocabulario
completo (se mide con ``comparar_reducido``).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

import sk42bf_emu  # noqa: E402

from vivo.leer import bf16_a_f32, f32_a_bf16, redondear_bf16  # noqa: E402

SEMILLA = 20260924
HS = 2048
K = 16
MITAD = 1024
SELECTOR = "candidate_selector."
CABEZA_HF = pathlib.Path("~/Proyectos/hf/qwen4-35b-a3b-idiotsavant").expanduser()


def signos(n: int = HS, semilla: int = SEMILLA) -> np.ndarray:
    """Los de ``cuant.signos`` / ``a8_q4.signos_semilla`` (int32 +-1)."""
    g = torch.Generator(device="cpu").manual_seed(int(semilla))
    s = torch.randint(0, 2, (n,), generator=g, device="cpu")
    return (s * 2 - 1).numpy().astype(np.int32)


def _cargar(ruta: pathlib.Path, nombres: list[str]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    with safe_open(str(ruta), "pt") as f:
        claves = set(f.keys())  # noqa: SIM118
        faltan = [n for n in nombres if n not in claves]
        if faltan:
            raise KeyError(f"{ruta}: faltan {faltan}")
        return {n: f.get_tensor(n) for n in nombres}


class Cabeza:
    """``lm_head`` int8rg y selector del borrador, en CPU."""

    def __init__(self, lm_head: pathlib.Path, selector: pathlib.Path,
                 semilla: int = SEMILLA) -> None:
        w = _cargar(pathlib.Path(lm_head), ["q", "s"])
        self.q = w["q"].contiguous()
        self.s = w["s"].to(torch.float32).contiguous()
        self.V, self.H = self.q.shape
        if self.H != HS:
            raise ValueError(f"lm_head de {self.H} columnas: SK-42bf rota {HS}")
        self._qf = self.q.to(torch.float32)
        sel = _cargar(pathlib.Path(selector), [
            SELECTOR + "hidden_projection.weight", SELECTOR + "predecessor_codebook",
            SELECTOR + "successor_codebook"])
        self.wp = sel[SELECTOR + "hidden_projection.weight"].to(torch.float32)
        self.pred = sel[SELECTOR + "predecessor_codebook"]
        self.succ = sel[SELECTOR + "successor_codebook"]
        if self.pred.shape[0] != self.V:
            raise ValueError(f"selector de {self.pred.shape[0]} tokens, lm_head de "
                             f"{self.V}")
        self.rango = self.wp.shape[0]
        self.sg = signos(HS, semilla)
        self.lm_head_ruta, self.selector_ruta = str(lm_head), str(selector)

    @staticmethod
    def del_modelo(modelo: pathlib.Path | None = None,
                   borrador: pathlib.Path | None = None) -> Cabeza:
        modelo = pathlib.Path(modelo) if modelo else CABEZA_HF
        borrador = pathlib.Path(borrador) if borrador else modelo / "dflash2"
        lm = modelo / "cabeza" / "lm_head_int8rg.safetensors"
        if not lm.is_file():
            lm = pathlib.Path(str(modelo).rstrip("/") + "-cabeza") / \
                "lm_head_int8rg.safetensors"
        return Cabeza(lm, borrador / "model.safetensors")

    # --- lm_head ---------------------------------------------------------------
    def _entrada(self, h_bits: np.ndarray):
        b = np.ascontiguousarray(h_bits).view(np.uint16).reshape(-1, HS)
        xq, esc = sk42bf_emu.sk42bf_had_q8(b, self.sg, np.float32(1.0))
        return torch.from_numpy(xq.astype(np.float32)), torch.from_numpy(
            esc.astype(np.float32))

    def _producto(self, xq: torch.Tensor, esc: torch.Tensor, q: torch.Tensor,
                  s: torch.Tensor) -> torch.Tensor:
        a = (xq[:, :MITAD] @ q[:, :MITAD].T).double()
        a += (xq[:, MITAD:] @ q[:, MITAD:].T).double()
        f = a.to(torch.float32) * esc[:, None]
        return (f * s[None, :]).to(torch.bfloat16).to(torch.float32)

    def logits(self, h_bits: np.ndarray, trozo: int = 128) -> torch.Tensor:
        """bf16 (como float32) [T, V] del lm_head servido para ``h_bits`` [T, H]."""
        xq, esc = self._entrada(h_bits)
        return torch.cat([self._producto(xq[i:i + trozo], esc[i:i + trozo], self._qf,
                                         self.s)
                          for i in range(0, len(xq), trozo)]) if len(xq) else \
            torch.zeros(0, self.V)

    def top16(self, h_bits: np.ndarray, trozo: int = 128):
        """(cand int64 [T, K], unario float32 [T, K]) sobre todo el vocabulario."""
        xq, esc = self._entrada(h_bits)
        ids, vals = [], []
        for i in range(0, len(xq), trozo):
            lg = self._producto(xq[i:i + trozo], esc[i:i + trozo], self._qf, self.s)
            v, k = torch.topk(lg, K, dim=-1)
            ids.append(k)
            vals.append(v)
        if not ids:
            return np.zeros((0, K), np.int64), np.zeros((0, K), np.float32)
        return torch.cat(ids).numpy().astype(np.int64), torch.cat(vals).numpy()

    def logits_reducidos(self, h_bits: np.ndarray, vocab: np.ndarray) -> torch.Tensor:
        """Los mismos logits, solo en las filas ``vocab`` [Vr] -> [T, Vr]."""
        xq, esc = self._entrada(h_bits)
        v = torch.from_numpy(np.asarray(vocab, np.int64))
        return self._producto(xq, esc, self._qf[v], self.s[v])

    # --- selector ----------------------------------------------------------------
    def selector(self, h: np.ndarray, cand: np.ndarray, unario: np.ndarray,
                 ancla: np.ndarray) -> np.ndarray:
        """``pares`` float32 [R, P, K, K] desde ``h`` float32 (valores bf16) [R, P,
        H], ``cand`` [R, P, K], ``unario`` [R, P, K] y el ancla [R]."""
        h = torch.from_numpy(np.ascontiguousarray(h, np.float32))
        hid = (h @ self.wp.T).to(torch.bfloat16).to(torch.float32)
        cand_t = torch.from_numpy(np.asarray(cand, np.int64))
        prev = torch.cat([torch.from_numpy(np.asarray(ancla, np.int64))[:, None, None]
                          .expand(-1, 1, cand_t.shape[2]), cand_t[:, :-1]], 1)
        succ = self.succ[cand_t].to(torch.float32)
        pred = self.pred[prev].to(torch.float32)
        prod = (pred * hid[:, :, None, :]).to(torch.bfloat16).to(torch.float32)
        e = torch.einsum("rjpk,rjck->rjpc", prod, succ).to(torch.bfloat16).to(
            torch.float32)
        u = torch.from_numpy(np.asarray(unario, np.float32))
        return (u[:, :, None, :] + e).numpy()


def aplicar_capa(h_bits: np.ndarray, A: np.ndarray, B: np.ndarray,
                 alfa) -> np.ndarray:
    """``h' = bf16(h + alfa * bf16(bf16(h A) B))`` -> bits bf16. ``alfa`` escalar o
    [R] (por fila, ``h_bits`` [R, P, H])."""
    h = bf16_a_f32(h_bits)
    a = redondear_bf16(np.asarray(A, np.float32))
    b = redondear_bf16(np.asarray(B, np.float32))
    ha = redondear_bf16(h @ a)
    d = redondear_bf16(ha @ b)
    al = np.asarray(alfa, np.float32)
    if al.ndim:
        al = al.reshape(-1, *([1] * (h.ndim - 1)))
    return f32_a_bf16(h + al * d)


def anclas(meta: np.ndarray, emit: np.ndarray) -> np.ndarray:
    """Ancla (token bonus que entra al borrador) de cada fila: el ultimo emitido por
    la fila anterior del mismo pedido, si esa fila es del paso anterior; -1 si no se
    sabe (primera fila del pedido, filas descartadas en el medio o pedido -1)."""
    out = np.full(len(meta), -1, np.int64)
    orden = np.lexsort((meta["paso"], meta["pedido"]))
    for a, b in zip(orden[:-1], orden[1:]):
        if meta["pedido"][a] < 0 or meta["pedido"][a] != meta["pedido"][b]:
            continue
        if int(meta["paso"][b]) != int(meta["paso"][a]) + 1:
            continue
        ne = int(meta["n_emit"][a])
        if ne > 0:
            out[b] = int(emit[a, ne - 1])
    return out


def candidatos(cabeza: Cabeza, h_bits: np.ndarray, vocab: str = "completo",
               extra: np.ndarray | None = None):
    """(cand [R, P, K], unario [R, P, K]) del lm_head para ``h_bits`` [R, P, H].
    ``vocab="reducido"``: top-16 sobre ``extra`` [R, X] (por fila: lo registrado y
    lo emitido) en vez del vocabulario completo."""
    R = h_bits.shape[0]
    P = h_bits.shape[1]
    flat = h_bits.reshape(R * P, HS)
    if vocab == "completo":
        c, u = cabeza.top16(flat)
        return c.reshape(R, P, K), u.reshape(R, P, K)
    if extra is None:
        raise ValueError("vocab reducido pide extra")
    if R > 64:
        partes = [candidatos(cabeza, h_bits[i:i + 64], vocab, extra[i:i + 64])
                  for i in range(0, R, 64)]
        return (np.concatenate([p[0] for p in partes]),
                np.concatenate([p[1] for p in partes]))
    vr = np.unique(extra[extra >= 0])
    lg = cabeza.logits_reducidos(flat, vr).reshape(R, P, -1)
    # cada fila solo ve sus propios tokens
    vr_t = torch.from_numpy(vr)
    m = np.zeros((R, len(vr)), bool)
    filas, cols = np.nonzero(extra >= 0)
    m[filas, np.searchsorted(vr, extra[filas, cols])] = True
    mascara = torch.from_numpy(m)
    lg = torch.where(mascara[:, None, :], lg, torch.tensor(-np.inf))
    v, k = torch.topk(lg, K, dim=-1)
    return vr_t[k].numpy().astype(np.int64), v.numpy()


def unario_de(cabeza: Cabeza, h_bits: np.ndarray, ids: np.ndarray,
              trozo: int = 64) -> np.ndarray:
    """Logits del lm_head emulado de ``ids`` [R, P, K] en cada posicion de
    ``h_bits`` [R, P, H] -> [R, P, K] float32 (el ``unario`` de esos candidatos)."""
    R, P, Kc = ids.shape
    out = np.empty((R, P, Kc), np.float32)
    for i in range(0, R, trozo):
        h = h_bits[i:i + trozo]
        c = np.asarray(ids[i:i + trozo], np.int64)
        r = len(h)
        vr = np.unique(c)
        lg = cabeza.logits_reducidos(h.reshape(r * P, HS), vr).numpy().reshape(
            r, P, -1)
        out[i:i + r] = np.take_along_axis(lg, np.searchsorted(vr, c), -1)
    return out


def comparar_top16(c1, u1, c2, u2) -> dict:
    """Coincidencia por conjunto de dos top-16 [.., 16]."""
    a = np.sort(c1.reshape(-1, K), 1)
    b = np.sort(c2.reshape(-1, K), 1)
    igual = (a == b).all(1)
    du = np.abs(np.sort(u1.reshape(-1, K), 1) - np.sort(u2.reshape(-1, K), 1))
    return {"filas": int(len(a)), "mismo_conjunto": float(igual.mean()) if len(a)
            else None, "max_dif_unario": float(du.max()) if du.size else None}
