# SPDX-License-Identifier: Apache-2.0
"""Qwen4: el lm_head en int8 x int8 con ``VLLM_Q4_LM_HEAD_INT8=1`` (variante int8rg).

Los pesos salen de ``tools/idiotsavant/qwen4/cabeza_q4.py cuantizar`` en la
carpeta ``<modelo>-cabeza/`` (o ``VLLM_Q4_LM_HEAD_INT8_DIR``): ``lm_head_int8rg``
(.safetensors con ``q`` int8 [V, K] y ``s`` fp32 [V]; .json con el metodo, la huella
del lm_head fuente y la de la Hessiana). La cuenta es la de ``simular_w4a8.py``
(``--lm-head int8rg``, ``LmHeadServido``):

    xr  = H2048 (sg * x)                 sg = signos(2048) de la semilla del proyecto
    xq, sx = int8 por token de xr        SK-42bf (punto fijo; ver sk42bf_had_q8.cu)
    y   = bf16((fp32(xq @ q^T) * sx) * s)   SK-56, producto entero, s32

Dos lanzamientos por llamada: SK-42bf (el mismo de A8) y SK-56 (m1 hasta 16 filas,
m2 desde 17). Fundir la rotacion y el int8 en el mezclador final de la HC queda para
despues.

La clase del lm_head (``ParallelLMHeadQ4Int8``) no termina en ``LMHead``: el recorrido
de PN139/PN77 no la toca (ver lm_head_q4.py). Al cargar, ``al_cargar`` valida la
carpeta contra el checkpoint servido, pone ``q`` y ``s`` de las filas de vocabulario
de la placa (TP=2: 124.160 por placa), cambia el ``quant_method`` y libera el peso
bf16. Si algo no valida, error al cargar: no hay otro camino.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import torch

from vllm.logger import init_logger

log = init_logger(__name__)

VARIANTE = "int8rg"
ROTACION = "Hadamard 2048 con cuant.signos"
SEMILLA = 20260924
HS = 2048
HESS = "hess_lm_head.pt"
PREFIJO = "[Q4 lm_head int8]"
FILAS_M1 = 16
NW, NT = 4, 4  # los defines por defecto de sk56_cabeza_i8.cu


class ErrorCabeza(RuntimeError):
    """La carpeta del lm_head int8 falta o no es la del checkpoint servido."""


def carpeta_de(modelo: str) -> pathlib.Path:
    """La carpeta int8rg: VLLM_Q4_LM_HEAD_INT8_DIR, o ``<modelo>-cabeza``; si esa no
    existe y el modelo es una conversion de la tabla PLE (``ple_int4g32m.json``, con
    el lm_head enlazado a su fuente), ``<fuente>-cabeza``. validar() comprueba igual
    que sea la del lm_head servido."""
    import json

    from vllm import envs

    d = envs.VLLM_Q4_LM_HEAD_INT8_DIR
    if d:
        return pathlib.Path(d)
    propia = pathlib.Path(str(modelo).rstrip("/") + "-cabeza")
    man = pathlib.Path(modelo) / "ple_int4g32m.json"
    if not propia.exists() and man.is_file():
        fuente = json.loads(man.read_text()).get("fuente")
        if fuente:
            return pathlib.Path(str(fuente).rstrip("/") + "-cabeza")
    return propia


# ----------------------------------------------------------------- validacion


def huella(t: torch.Tensor) -> str:
    """sha256 de los bytes (bf16 y fp16 como int16): la de cabeza_q4.huella."""
    t = t.contiguous().cpu()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def _archivo_de(modelo: pathlib.Path) -> tuple[pathlib.Path, str]:
    """(archivo, nombre) del lm_head del checkpoint; el embedding si esta atado."""
    mapa: dict[str, str] = {}
    for idx in modelo.glob("*.safetensors.index.json"):
        mapa.update(json.loads(idx.read_text())["weight_map"])
    if not mapa:
        from safetensors import safe_open

        for f in sorted(modelo.glob("*.safetensors")):
            with safe_open(str(f), "pt") as s:
                mapa.update({k: f.name for k in s.keys()})  # noqa: SIM118
    nombre = "lm_head.weight"
    if nombre not in mapa:
        atado = [k for k in mapa if k.endswith("embed_tokens.weight")]
        if len(atado) != 1:
            raise ErrorCabeza(f"{PREFIJO} {modelo}: no hay lm_head.weight ni un "
                              "embed_tokens.weight unico")
        nombre = atado[0]
    return modelo / mapa[nombre], nombre


def huella_checkpoint(modelo) -> str:
    """La huella del lm_head (o del embedding atado) del checkpoint en disco."""
    from safetensors import safe_open

    archivo, nombre = _archivo_de(pathlib.Path(modelo))
    with safe_open(str(archivo), "pt") as f:
        return huella(f.get_tensor(nombre))


def validar(carpeta, modelo, vocab: int, hidden: int) -> dict:
    """Comprueba la carpeta int8rg contra el checkpoint servido y devuelve su .json.

    Raises:
        ErrorCabeza: con lo que falta o no coincide.
    """
    carpeta = pathlib.Path(carpeta)
    st, js = (carpeta / f"lm_head_{VARIANTE}.safetensors",
              carpeta / f"lm_head_{VARIANTE}.json")
    for p in (st, js, carpeta / f"{HESS}.json"):
        if not p.is_file():
            raise ErrorCabeza(f"{PREFIJO} falta {p} (VLLM_Q4_LM_HEAD_INT8=1 pide los "
                              f"pesos de cabeza_q4.py cuantizar --variantes {VARIANTE}; "
                              "carpeta por VLLM_Q4_LM_HEAD_INT8_DIR, por defecto "
                              "<modelo>-cabeza)")
    meta = json.loads(js.read_text())
    esperado = {"variante": VARIANTE, "bits": 8, "rotar": True, "gptq": True,
                "a8": True, "rotacion": ROTACION}
    malos = {k: meta.get(k) for k, v in esperado.items() if meta.get(k) != v}
    if malos:
        raise ErrorCabeza(f"{PREFIJO} {js}: {malos}, se sirve {esperado}")
    hess = json.loads((carpeta / f"{HESS}.json").read_text()).get("huella")
    if not meta.get("hessiana") or meta.get("hessiana") != hess:
        raise ErrorCabeza(f"{PREFIJO} {js}: hessiana {str(meta.get('hessiana'))[:12]}, "
                          f"la de {HESS}.json es {str(hess)[:12]}")
    from safetensors import safe_open

    with safe_open(str(st), "pt") as f:
        formas = {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype())
                  for k in f.keys()}  # noqa: SIM118
    pedidas = {"q": ((vocab, hidden), "I8"), "s": ((vocab,), "F32")}
    if formas != pedidas:
        raise ErrorCabeza(f"{PREFIJO} {st}: {formas}, se espera {pedidas}")
    fuente = huella_checkpoint(modelo)
    if meta.get("fuente") != fuente:
        raise ErrorCabeza(f"{PREFIJO} {js} es de otro lm_head: fuente "
                          f"{str(meta.get('fuente'))[:12]}, el de {modelo} {fuente[:12]}")
    return meta


def leer_filas(carpeta, inicio: int, fin: int, filas: int):
    """(q int8 [filas, K], s fp32 [filas]) con las filas [inicio, fin) del archivo y
    ceros en las de relleno."""
    from safetensors import safe_open

    with safe_open(str(pathlib.Path(carpeta) / f"lm_head_{VARIANTE}.safetensors"),
                   "pt") as f:
        q, s = f.get_slice("q")[inicio:fin], f.get_slice("s")[inicio:fin]
    if fin - inicio < filas:
        q = torch.cat([q, q.new_zeros(filas - (fin - inicio), q.shape[1])])
        s = torch.cat([s, s.new_zeros(filas - (fin - inicio))])
    return q.contiguous(), s.contiguous()


# ----------------------------------------------------------------- cuenta


def signos(n: int = HS) -> torch.Tensor:
    """Los de cuant.signos, int32 +-1 (lo que lee SK-42bf)."""
    from vllm.idiotsavant import a8_q4

    return torch.from_numpy(a8_q4.signos_semilla(n, SEMILLA))


def emular(xq: torch.Tensor, sx: torch.Tensor, q: torch.Tensor,
           s: torch.Tensor) -> torch.Tensor:
    """La cuenta de SK-56, bit a bit, en el dispositivo de los tensores: el producto
    en float64 es el entero exacto (|acc| <= 127^2 K < 2^53), el paso a fp32 es al par
    como el de s32, despues los dos productos fp32 y bf16 al par."""
    acc = xq.double() @ q.double().T
    f = acc.to(torch.float32) * sx.reshape(-1, 1).float()
    return (f * s.reshape(1, -1).float()).to(torch.bfloat16)


_k: dict = {}
_sk56b_visto: list[int] = []


def _kernel(entrada: str):
    clave = (torch.cuda.current_device(), entrada)
    if clave not in _k:
        from vllm.idiotsavant.kernels.ptx_lab import Kernel

        if entrada == "sk56b_cabeza_i8":
            k = Kernel("sk56b_cabeza_i8.cu", entrada, warps=8)
        else:
            k = Kernel("sk56_cabeza_i8.cu", entrada, warps=NW)
        k.cargar()
        _k[clave] = k
    return _k[clave]


def _sk56b() -> bool:
    """VLLM_Q4_LM_HEAD_SK56B: de 1 a 16 filas por SK-56b (mismos bits que SK-56 m1)."""
    import vllm.envs as envs

    if not envs.VLLM_Q4_LM_HEAD_SK56B:
        return False
    if not _sk56b_visto:
        _sk56b_visto.append(1)
        log.info("[Q4 LM HEAD SK56B] dispositivo %d: de 1 a %d filas por SK-56b",
                 torch.cuda.current_device(), FILAS_M1)
    return True


def sk56b(xq: torch.Tensor, sx: torch.Tensor, q: torch.Tensor, s: torch.Tensor,
          y: torch.Tensor | None = None) -> torch.Tensor:
    """SK-56b: lo mismo que SK-56 con 1 a 16 filas, K partida entre 8 warps."""
    T, K = xq.shape
    N = q.shape[0]
    assert 0 < T <= FILAS_M1 and q.shape[1] == K and K % 512 == 0 and N % 32 == 0, (
        xq.shape, q.shape)
    assert xq.is_contiguous() and q.is_contiguous() and sx.is_contiguous()
    if y is None:
        y = torch.empty((T, N), dtype=torch.bfloat16, device=xq.device)
    _kernel("sk56b_cabeza_i8").lanzar((N // 32, 1), [xq, sx, q, s, y, T, N, K, N])
    return y


def sk56(xq: torch.Tensor, sx: torch.Tensor, q: torch.Tensor,
         s: torch.Tensor) -> torch.Tensor:
    """SK-56: bf16 [T, N] de xq int8 [T, K], sx fp32 [T] o [T, 1], q int8 [N, K]."""
    T, K = xq.shape
    N = q.shape[0]
    assert q.shape[1] == K and K % 64 == 0 and N % (8 * NT) == 0, (xq.shape, q.shape)
    assert xq.is_contiguous() and q.is_contiguous() and sx.is_contiguous()
    y = torch.empty((T, N), dtype=torch.bfloat16, device=xq.device)
    if T:
        if T <= FILAS_M1 and K % 512 == 0 and _sk56b():
            return sk56b(xq, sx, q, s, y)
        mt = 1 if T <= FILAS_M1 else 2
        _kernel(f"sk56_cabeza_i8_m{mt}").lanzar(
            ((T + 16 * mt - 1) // (16 * mt), (N + NW * 8 * NT - 1) // (NW * 8 * NT)),
            [xq, sx, q, s, y, T, N, K, N])
    return y


def adelante_cuda(x, q, s, sg, gscale) -> torch.Tensor:
    from vllm.idiotsavant import a8_q4

    xq, sx = a8_q4.q8_cuda(x, sg, gscale)
    y = sk56(xq, sx, q, s)
    _diag_espera()
    from vllm.idiotsavant import huellas_q4

    huellas_q4.lm_head(xq, sx, y)
    return y


_diag_visto: list[int] = []


def _diag_espera() -> None:
    """VLLM_Q4_DIAG_ESPERA_CICLOS: una espera en la placa despues del lm_head, sin tocar
    ningun valor (diagnostico de la carrera del borrador, DECISIONES 52)."""
    import vllm.envs as envs

    ciclos = envs.VLLM_Q4_DIAG_ESPERA_CICLOS
    if ciclos <= 0:
        return
    torch.cuda._sleep(ciclos)
    if not _diag_visto:
        _diag_visto.append(1)
        log.info("[Q4 DIAG ESPERA] dispositivo %d: %d ciclos despues del lm_head",
                 torch.cuda.current_device(), ciclos)


@torch.library.custom_op("idiotsavant::q4_lm_head_i8", mutates_args=())
def adelante(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, sg: torch.Tensor,
             gscale: torch.Tensor) -> torch.Tensor:
    """bf16 [T, N]: SK-42bf (H2048 con signos, int8 por token) y SK-56."""
    return adelante_cuda(x, q, s, sg, gscale)


@adelante.register_fake
def _adelante_fake(x, q, s, sg, gscale):
    return x.new_empty((x.shape[0], q.shape[0]), dtype=torch.bfloat16)


class MetodoLmHeadInt8:
    """``quant_method`` del lm_head con la llave: solo ``apply`` (LogitsProcessor)."""

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        assert bias is None, "lm_head int8 sin bias"
        forma = x.shape
        y = torch.ops.idiotsavant.q4_lm_head_i8(
            x.reshape(-1, forma[-1]), layer.q4i8_q, layer.q4i8_s, layer.q4i8_signos,
            layer.q4i8_gscale)
        return y.reshape(*forma[:-1], -1)

    def process_weights_after_loading(self, layer) -> None:
        pass


def al_cargar(cabeza: torch.nn.Module, modelo, carpeta=None) -> str:
    """Con la llave, despues de cargar: valida, pone los pesos int8 de la placa como
    buffers, cambia el ``quant_method`` y libera el peso bf16. Devuelve la linea del
    registro."""
    vocab = cabeza.org_vocab_size
    hidden = cabeza.embedding_dim
    if hidden != HS:
        raise ErrorCabeza(f"{PREFIJO} hidden {hidden}: SK-42bf rota {HS}")
    carpeta = pathlib.Path(carpeta) if carpeta is not None else carpeta_de(modelo)
    meta = validar(carpeta, modelo, vocab, hidden)
    si = cabeza.shard_indices
    filas = cabeza.num_embeddings_per_partition
    q, s = leer_filas(carpeta, si.org_vocab_start_index, si.org_vocab_end_index, filas)
    if filas % (8 * NT):
        raise ErrorCabeza(f"{PREFIJO} {filas} filas por placa: SK-56 pide multiplo de "
                          f"{8 * NT}")
    dev = cabeza.weight.device
    libre = cabeza.weight.numel() * cabeza.weight.element_size()
    cabeza.register_buffer("q4i8_q", q.to(dev), persistent=False)
    cabeza.register_buffer("q4i8_s", s.to(dev), persistent=False)
    cabeza.register_buffer("q4i8_signos", signos().to(dev), persistent=False)
    cabeza.register_buffer("q4i8_gscale", torch.ones(1, dtype=torch.float32, device=dev),
                           persistent=False)
    cabeza.weight.data = torch.empty((0, hidden), dtype=cabeza.weight.dtype, device=dev)
    cabeza.quant_method = MetodoLmHeadInt8()
    cabeza.q4_int8 = VARIANTE
    if dev.type == "cuda":
        _kernel("sk56_cabeza_i8_m1")
        _kernel("sk56_cabeza_i8_m2")
        if _sk56b():
            _kernel("sk56b_cabeza_i8")
        torch.cuda.empty_cache()
    sub_msg = _preparar_sub_borrador(cabeza, carpeta, vocab, dev)
    usa = q.numel() + s.numel() * 4
    return (f"{PREFIJO} {VARIANTE} de {carpeta} (fuente {meta['fuente'][:12]}, hessiana "
            f"{meta['hessiana'][:12]}): filas [{si.org_vocab_start_index}, "
            f"{si.org_vocab_end_index}) de {vocab}, {usa / 2**20:.1f} MiB por placa, "
            f"peso bf16 liberado ({libre / 2**20:.1f} MiB); entrada SK-42bf (H2048 con "
            f"signos, int8 por token) + SK-56 m1 hasta {FILAS_M1} filas, m2 desde "
            f"{FILAS_M1 + 1}{sub_msg}")


def _preparar_sub_borrador(cabeza: torch.nn.Module, carpeta: pathlib.Path,
                           vocab: int, dev: torch.device) -> str:
    """Con VLLM_Q4_BORRADOR_VOCAB > 0 (p. ej. 65536): arma en ``cabeza`` un subconjunto
    int8 repartido parejo entre rangos TP para la cabeza del borrador (target intacto)."""
    import numpy as np
    from safetensors import safe_open

    import vllm.envs as envs

    tam = int(envs.VLLM_Q4_BORRADOR_VOCAB)
    if tam <= 0 or tam >= vocab:
        return ""
    datos_dir = pathlib.Path(__file__).resolve().parent / "datos"
    orden_path = datos_dir / "q4_vocab_latin.npy"
    if not orden_path.is_file():
        orden_path = datos_dir / "pn159_orden.npy"
    if not orden_path.is_file():
        log.warning("%s VLLM_Q4_BORRADOR_VOCAB=%d ignorado: falta %s", PREFIJO, tam, orden_path)
        return ""
    from vllm.distributed import (get_tensor_model_parallel_rank,
                                  get_tensor_model_parallel_world_size)

    tp = get_tensor_model_parallel_world_size()
    r = get_tensor_model_parallel_rank()
    # Multiplo de 256*tp para que n_sub sea multiplo de 256 (SK-56/SK-56b optimo).
    s_tot = min(vocab, -(-tam // (256 * tp)) * 256 * tp)
    orden = torch.from_numpy(np.load(str(orden_path)).astype("int64"))
    sub_ids = orden[:s_tot][r::tp].contiguous()
    # Leer las filas del safetensors directamente en host (sin all-gather NCCL).
    with safe_open(str(carpeta / f"lm_head_{VARIANTE}.safetensors"), "pt") as f:
        sub_q = f.get_tensor("q").index_select(0, sub_ids).contiguous()
        sub_s = f.get_tensor("s").index_select(0, sub_ids).contiguous()
    id_a_sub = torch.full((vocab,), -1, dtype=torch.int32)
    id_a_sub[sub_ids] = torch.arange(sub_ids.numel(), dtype=torch.int32)
    cabeza.register_buffer("q4i8_sub_q", sub_q.to(dev), persistent=False)
    cabeza.register_buffer("q4i8_sub_s", sub_s.to(dev), persistent=False)
    cabeza.register_buffer("q4i8_sub_ids", sub_ids.to(dev), persistent=False)
    cabeza.register_buffer("q4i8_id_a_sub", id_a_sub.to(dev), persistent=False)
    del sub_q, sub_s, id_a_sub
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    mb = (cabeza.q4i8_sub_q.numel() + cabeza.q4i8_sub_s.numel() * 4) / 2**20
    return f"; borrador recortado {sub_ids.numel()} filas/placa ({s_tot} total, {mb:.1f} MiB)"
