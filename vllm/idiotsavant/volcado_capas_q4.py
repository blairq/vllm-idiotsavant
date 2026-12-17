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

Decode (``VLLM_Q4_VOLCADO_DECODE=DIR``, otra variable; para comparar DOS arranques
con los mismos tokens forzados, p. ej. con y sin VLLM_Q4_MOE_ENTERO): en los pasos de
UNA fila, por capa, las etapas ``ETAPAS_DEC`` (lo que lee la atencion, lo que lee el
MoE y la salida del MoE despues de la suma entre placas) se copian enteras a un anillo
en la placa: [PASOS_DEC, ancho] en el dtype de la etapa y un contador int64, con
``index_copy_`` en el stream actual y sin pasar por el host, asi que queda grabado tal
cual en un grafo CUDA (como huellas_q4.py) y corre en cada repeticion del grafo. Los
anillos se crean al cargar (``preparar_decode``) o en un paso sin grafo; si una captura
pide uno que no existe o de otro ancho, error. Se escriben a ``DIR/dec_r{rango}.npz``
(las ultimas PASOS_DEC anotaciones de cada etapa, en fp32, y el total anotado) en el
primer paso de mas de una fila fuera de un grafo que llegue despues de anotar algo:
quien mide manda un prefill al final. Ese paso espera a la placa: con esta variable
los tiempos de la corrida no valen. Con solo esta variable no se vuelca ningun prefill.
"""

from __future__ import annotations

import os
import pathlib
import re

import numpy as np
import torch

PREFILL = bool(os.environ.get("VLLM_Q4_VOLCADO_CAPAS", ""))
DECODE = os.environ.get("VLLM_Q4_VOLCADO_DECODE", "")
# El op y los testigos van con cualquiera de las dos.
ACTIVO = PREFILL or bool(DECODE)
ETAPAS_DEC = ("lect_att", "lect_moe", "moe")
PASOS_DEC = 128
_anillos: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_dec: dict = {"escrito": -1}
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
    if DECODE and t > 1:
        escribir_decode()
    # sin carpeta de prefill (solo VLLM_Q4_VOLCADO_DECODE) no se vuelca ninguno
    _estado["T"] = t if t > 1 and _estado["destino"] else None


def vivo() -> bool:
    """Si este paso se vuelca (para no sincronizar antes de ``registrar``)."""
    return _estado["T"] is not None and not _capturando()


def _anillo_nuevo(dev: torch.device, capa: int, etapa: str, ancho: int,
                  dtype: torch.dtype) -> None:
    _anillos[(capa, etapa)] = (
        torch.zeros((PASOS_DEC, ancho), dtype=dtype, device=dev),
        torch.zeros(1, dtype=torch.int64, device=dev),
    )


def preparar_decode(dev: torch.device, capas: int, ancho: int,
                    dtype: torch.dtype) -> int:
    """Al cargar el modelo (fuera de todo grafo): los anillos de las ``capas`` capas.
    Devuelve los bytes pedidos a la placa."""
    if not DECODE:
        return 0
    for capa in range(capas):
        for etapa in ETAPAS_DEC:
            _anillo_nuevo(dev, capa, etapa, ancho, dtype)
    return sum(a.numel() * a.element_size() for a, _ in _anillos.values())


def anotar_decode(capa: int, etapa: str, x: torch.Tensor) -> None:
    """Un paso de UNA fila: la fila entera al anillo de (capa, etapa)."""
    if etapa not in ETAPAS_DEC or x.shape[0] != 1:
        return
    fila = x.detach().reshape(1, -1)
    par = _anillos.get((capa, etapa))
    if par is None or par[0].shape[1] != fila.shape[1] or par[0].dtype != fila.dtype:
        if _capturando():
            raise RuntimeError(
                f"VLLM_Q4_VOLCADO_DECODE: capa {capa} {etapa} {tuple(fila.shape)} "
                f"{fila.dtype} sin anillo dentro de una captura")
        _anillo_nuevo(fila.device, capa, etapa, fila.shape[1], fila.dtype)
        par = _anillos[(capa, etapa)]
    anillo, contador = par
    anillo.index_copy_(0, torch.remainder(contador, PASOS_DEC), fila)
    contador.add_(1)


def escribir_decode() -> pathlib.Path | None:
    """Fuera de un grafo: copia los anillos al host (espera a la placa) y escribe
    ``DIR/dec_r{rango}.npz``. Nada si no hay anotaciones nuevas."""
    if not _anillos or _capturando():
        return None
    totales = {k: int(c.item()) for k, (_, c) in _anillos.items()}
    suma = sum(totales.values())
    if suma == 0 or suma == _dec["escrito"]:
        return None
    datos: dict[str, np.ndarray] = {}
    for (capa, etapa), (anillo, _) in _anillos.items():
        n = totales[(capa, etapa)]
        if n == 0:
            continue
        orden = torch.arange(max(0, n - PASOS_DEC), n, device=anillo.device)
        datos[f"{capa}|{etapa}"] = anillo[orden % PASOS_DEC].float().cpu().numpy()
        datos[f"{capa}|{etapa}|total"] = np.int64(n)
    carpeta = pathlib.Path(DECODE)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"dec_r{_rango()}.npz"
    tmp = carpeta / f"dec_r{_rango()}.tmp.npz"
    np.savez(tmp, pasos=np.int64(PASOS_DEC), **datos)
    os.replace(tmp, ruta)
    _dec["escrito"] = suma
    return ruta


def registrar(capa: int, etapa: str, x: torch.Tensor) -> None:
    if DECODE:
        anotar_decode(capa, etapa, x)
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
        etapas = ["lect_att", "att", "lect_moe", "moe"]
        if os.environ.get("VLLM_Q4_AR_ATT", "0") == "1":  # q4_ar_att se prende al cargar
            etapas.insert(etapas.index("att"), "att_pre")
        if getattr(modulo, "layer_type", "") == "full_attention":
            etapas.insert(1, "qsa_ids")
        if getattr(modulo, "ple", None) is not None:
            etapas.insert(0, "ple")
        if modulo.layer_idx == 0:
            etapas.insert(0, "entrada")
            if getattr(modulo, "layer_type", "") == "linear_attention":
                # dentro de la GDN de la capa 0 (gdn_juntas.py); con la salida sin
                # int8 de out_proj, gdn_q8 y gdn_esc8 quedan sin anotar
                i = etapas.index("lect_att") + 1
                etapas[i:i] = ["gdn_juntas", "gdn_nucleo", "gdn_q8", "gdn_esc8",
                               "gdn_sal"]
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


ETAPAS_HUELLA = ("entrada", "ple", "lect_att", "att", "lect_moe", "moe")


def marcar(modulo: torch.nn.Module, capa: int, etapa: str, x) -> None:
    """Desde el codigo compilado: una etapa por el op opaco (apagada, nada)."""
    if ACTIVO and x is not None:
        torch.ops.vllm.q4_volcado(x, capa, etapa, modulo.q4_testigo)
    if HUELLAS and x is not None and etapa in ETAPAS_HUELLA:
        torch.ops.vllm.q4_huella(x, capa, etapa, modulo.q4_testigo)
