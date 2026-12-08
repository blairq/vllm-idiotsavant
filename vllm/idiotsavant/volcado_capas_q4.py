# SPDX-License-Identifier: Apache-2.0
"""Volcado por capa y por etapa de cada prefill (``VLLM_Q4_VOLCADO_CAPAS=DIR``),
diagnostico de la fila 17 del TODO: el mismo pedido en el mismo arranque da otro
prefill; comparando los volcados de dos pasadas se ve en que capa, en que etapa y en
que posicion se separan.

Etapas, en el orden en que corren dentro de la capa ``capa``:

    ple          lo que el PLE le suma al estado (capas con PLE)
    lect_att     la lectura HC de la atencion (entrada de GDN o QSA)
    qsa_ids      los indices de tokens que eligio el indexador QSA (enteros)
    att_ent      la entrada de o_proj / out_proj: la atencion de ESTA placa, antes de
                 la suma entre placas
    att          la salida de la atencion despues de la suma entre placas
    lect_moe     la lectura HC del MoE
    router_ids   los expertos elegidos (enteros) y router_pesos sus pesos
    moe_pre      la salida del MoE de esta placa, antes de la suma entre placas
    moe          la salida del MoE despues de la suma
    salida_h     el estado de varias corrientes que deja la capa
    salida_b     el bloque pendiente que deja la capa

Por etapa se guarda la fila del ULTIMO token real (fp32, o int64 para los enteros) y
una huella de TODAS las filas reales (suma y norma por fila; para enteros, suma y suma
de cuadrados): si la diferencia nace en otra posicion y llega al ultimo token por la
atencion, la huella dice en que posicion nace.

Como corre: el forward eager del modelo (``Qwen4ExpForCausalLM.forward`` y el de la
clase envuelta) llama a ``abrir(query_start_loc)`` antes del tronco compilado y a
``cerrar()`` despues. Las etapas del tronco compilado pasan por el op opaco
``vllm::q4_volcado`` (muta un testigo, asi torch.compile no lo saca); las que viven
dentro de ops opacos (router, QSA) llaman a ``registrar`` directo. Nada sincroniza
durante una captura de grafo CUDA ni con una sola fila (decode): ahi no se hace nada.
``cerrar`` escribe ``DIR/r{rango}_{n:05d}_T{T}.npz``; tope ``TOPE`` archivos por rango
y despues error, no sigue callado.

Apagada (variable vacia) no se registra el op, no se crean testigos y la traza no
cambia.
"""

from __future__ import annotations

import os
import pathlib
import re

import numpy as np
import torch

ACTIVO = bool(os.environ.get("VLLM_Q4_VOLCADO_CAPAS", ""))
# VLLM_Q4_DIAG_HUELLAS_CAPAS=1 (con VLLM_Q4_DIAG_HUELLAS=1): las etapas ple, att, moe
# y qsa_ids de cada capa van tambien a huellas_q4 (una huella entera por paso, en la
# placa, grabable en el grafo) por el op opaco ``vllm::q4_huella``. Esta variable si
# entra en la clave de torch.compile (cambia la traza).
HUELLAS = os.environ.get("VLLM_Q4_DIAG_HUELLAS_CAPAS", "0") == "1"
TOPE = 400
ETAPAS = ("ple", "lect_att", "qsa_ids", "att_ent", "att", "lect_moe", "router_ids",
          "router_pesos", "moe_q1", "moe_e1", "moe_orden", "moe_eids", "moe_c1",
          "moe_q2", "moe_e2", "moe_c3", "moe_pre", "moe", "salida_h", "salida_b")
TODO_MAX = 65536  # una etapa con hasta tantos valores se guarda entera ("todo")
_estado: dict = {"T": None, "n": 0, "destino": ""}
_reg: dict[tuple[int, str], dict[str, np.ndarray]] = {}


def _rango() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank()
    except Exception:
        return 0


def _capturando() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def capa_de(prefijo: str) -> int:
    m = re.search(r"layers\.(\d+)\.", prefijo + ".")
    return int(m.group(1)) if m else -1


def fijar_capa_moe(prefijo: str) -> None:
    """``moe_cuda`` (dentro del op opaco) dice de que capa es el router que sigue."""
    _estado["capa_moe"] = capa_de(prefijo)


def capa_moe() -> int:
    return _estado.get("capa_moe", -1)


def abrir(qsl: torch.Tensor | None, filas: int, destino: str | None = None) -> None:
    """Antes del tronco: T = filas reales del paso, o nada (captura, decode)."""
    _reg.clear()
    _estado["T"] = None
    _estado["destino"] = destino or os.environ.get("VLLM_Q4_VOLCADO_CAPAS", "")
    if _capturando():
        return
    t = int(qsl[-1].item()) if qsl is not None and qsl.numel() else filas
    _estado["T"] = t if t > 1 else None


def vivo() -> bool:
    """Si este paso se vuelca (para no sincronizar antes de ``registrar``)."""
    return _estado["T"] is not None and not _capturando()


def registrar(capa: int, etapa: str, x: torch.Tensor) -> None:
    t = _estado["T"]
    if t is None or _capturando() or x.shape[0] == 0:
        return
    t = min(t, x.shape[0])
    xs = x[:t].reshape(t, -1)
    if xs.numel() <= TODO_MAX:
        completo = xs.float() if xs.dtype.is_floating_point else xs.long()
        todo = {"todo": completo.cpu().numpy()}
    else:
        todo = {}
    if xs.dtype.is_floating_point:
        f = xs.float()
        _reg[(capa, etapa)] = {"fila": f[t - 1].cpu().numpy(),
                               "suma": f.sum(1).cpu().numpy(),
                               "norma": f.norm(dim=1).cpu().numpy(), **todo}
    else:
        e = xs.long()
        _reg[(capa, etapa)] = {"fila": e[t - 1].cpu().numpy(),
                               "suma": e.sum(1).cpu().numpy(),
                               "norma": (e * e).sum(1).cpu().numpy(), **todo}


def cerrar() -> pathlib.Path | None:
    """Despues del tronco: escribe lo registrado en este paso."""
    t = _estado["T"]
    _estado["T"] = None
    if t is None or not _reg:
        _reg.clear()
        return None
    if _estado["n"] >= TOPE:
        raise RuntimeError(f"VLLM_Q4_VOLCADO_CAPAS: mas de {TOPE} prefills volcados")
    carpeta = pathlib.Path(_estado["destino"])
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"r{_rango()}_{_estado['n']:05d}_T{t}.npz"
    datos = {f"{c}|{e}|{k}": v for (c, e), d in _reg.items() for k, v in d.items()}
    np.savez(ruta, T=np.int64(t), **datos)
    _reg.clear()
    _estado["n"] += 1
    return ruta


def preparar(modulo: torch.nn.Module) -> None:
    """El testigo que el op muta (uno por modulo que llama al op) y el op."""
    if not (ACTIVO or HUELLAS):
        return
    _registrar_op()
    if not hasattr(modulo, "q4_testigo"):
        modulo.register_buffer("q4_testigo", torch.zeros(1), persistent=False)
    if HUELLAS and hasattr(modulo, "mlp") and hasattr(modulo, "layer_idx"):
        from vllm.idiotsavant import huellas_q4

        if not huellas_q4.carpeta():
            raise RuntimeError(
                "VLLM_Q4_DIAG_HUELLAS_CAPAS=1 sin VLLM_Q4_DIAG_HUELLAS=1")
        etapas = ["att", "moe"]
        if getattr(modulo, "ple", None) is not None:
            etapas.insert(0, "ple")
        if getattr(modulo, "layer_type", "") == "full_attention":
            etapas.insert(-2, "qsa_ids")
        for e in etapas:
            huellas_q4.declarar(huellas_q4.punto_capa(modulo.layer_idx, e))


def _op(x: torch.Tensor, capa: int, etapa: str, testigo: torch.Tensor) -> None:
    registrar(capa, etapa, x)


def _op_fake(x, capa, etapa, testigo) -> None:
    return None


def huella(capa: int, etapa: str, x: torch.Tensor) -> None:
    """La huella de una etapa (desde el op opaco o desde otro op opaco, como el
    indexador QSA)."""
    from vllm.idiotsavant import huellas_q4

    huellas_q4.anotar(huellas_q4.punto_capa(capa, etapa), x)


def _op_huella(x: torch.Tensor, capa: int, etapa: str,
               testigo: torch.Tensor) -> None:
    huella(capa, etapa, x)


def _registrar_op() -> None:
    if _estado.get("op"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="q4_volcado",
        op_func=_op,
        mutates_args=["testigo"],
        fake_impl=_op_fake,
    )
    direct_register_custom_op(
        op_name="q4_huella",
        op_func=_op_huella,
        mutates_args=["testigo"],
        fake_impl=_op_fake,
    )
    _estado["op"] = True


ETAPAS_HUELLA = ("ple", "att", "moe")


def marcar(modulo: torch.nn.Module, capa: int, etapa: str, x) -> None:
    """Desde el codigo compilado: una etapa por el op opaco (apagada, nada)."""
    if ACTIVO and x is not None:
        torch.ops.vllm.q4_volcado(x, capa, etapa, modulo.q4_testigo)
    if HUELLAS and x is not None and etapa in ETAPAS_HUELLA:
        torch.ops.vllm.q4_huella(x, capa, etapa, modulo.q4_testigo)
