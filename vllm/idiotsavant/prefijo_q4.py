# SPDX-License-Identifier: Apache-2.0
"""Qwen4: cache de prefijos por la rejilla de 2048 (VLLM_Q4_PREFIJO, DECISIONES 53).

El prefill por trozos no da los mismos bits si cambia donde se corta (la GDN cuenta sus
sub-trozos de 64 desde el inicio de cada trozo y las sumas entre placas cambian de
camino con la cantidad de filas), y el decode no da los bits del prefill (fila 48).
Para que un turno con acierto de los MISMOS bits que releyendo todo:

* el bloque es multiplo de ``max_num_batched_tokens`` (servir_q4.sh: 4096 con 2048):
  el modo align de vLLM corta los trozos en 0, 2048, 4096..., igual que sin cache, y un
  acierto (multiplo del bloque) cae en un borde de trozo;
* solo se guardan los bloques del prompt (el tope ``[Q4-PREFIJO]`` de
  ``KVCacheManager``): ninguna KV ni estado hecho por decode entra a la cache, y todo
  bloque guardado salio de trozos completos.

Lo demas es el mecanismo de vLLM (estado GDN y conv de la PLE por borde de bloque, KV
int8 de la QSA y claves comprimidas por bloque; el anillo de la QSA no se guarda y no
hace falta: los aciertos caen en multiplos de 4). Con DFlash2 la materializacion del
estado en los bordes cruzados durante la verificacion pide un kernel nuevo (fase 2):
hasta entonces es error al arrancar.

Apagada la llave, nada de esto se llama.
"""

from __future__ import annotations

from vllm.logger import init_logger

log = init_logger(__name__)


def motivos(vllm_config, block_size: int, hash_block_size: int,
            max_num_scheduled_tokens: int) -> list[str]:
    """Lo que impide la rejilla con esta configuracion (vacio: se puede)."""
    mc, cc, sc = (vllm_config.model_config, vllm_config.cache_config,
                  vllm_config.scheduler_config)
    out = []
    arqs = tuple(getattr(mc, "architectures", None) or ())
    if not any(a.startswith("Qwen4") for a in arqs):
        out.append(f"es para el Qwen4 (arquitectura {arqs})")
    if not cc.enable_prefix_caching:
        out.append("sin --enable-prefix-caching")
    if cc.mamba_cache_mode != "align":
        out.append(f"mamba_cache_mode {cc.mamba_cache_mode} (hace falta align)")
    if vllm_config.speculative_config is not None:
        out.append("con especulacion (DFlash2): la materializacion float32 del estado "
                   "GDN en los bordes es la fase 2, sin hacer")
    if sc.max_num_seqs != 1:
        out.append(f"--max-num-seqs {sc.max_num_seqs} (la rejilla supone un pedido "
                   "por vez: sin mezclar prefill y decode)")
    if not sc.enable_chunked_prefill:
        out.append("sin chunked prefill")
    if sc.long_prefill_token_threshold:
        out.append(f"long_prefill_token_threshold {sc.long_prefill_token_threshold}")
    paso = max_num_scheduled_tokens
    for nombre, b in (("bloque", cc.block_size), ("bloque del planificador",
                                                  block_size)):
        if not b or b % paso:
            out.append(f"{nombre} {b} no es multiplo de {paso} (tokens por paso)")
    if hash_block_size != block_size:
        out.append(f"prefix_match_unit {hash_block_size} distinto del bloque "
                   f"{block_size}")
    if vllm_config.kv_transfer_config is not None:
        out.append("con conector de KV")
    return out


def validar(vllm_config, block_size: int, hash_block_size: int,
            max_num_scheduled_tokens: int) -> None:
    """Corta el arranque si la rejilla no se cumple; si se cumple, lo dice en el
    registro (la fila ``llave prefijo`` lo busca)."""
    m = motivos(vllm_config, block_size, hash_block_size, max_num_scheduled_tokens)
    if m:
        raise ValueError("VLLM_Q4_PREFIJO=1 pero " + "; ".join(m))
    log.info("[Q4 prefijo] cache de prefijos por la rejilla de %d: bloque %d, se "
             "guarda solo el prompt, aciertos en multiplos de %d",
             max_num_scheduled_tokens, block_size, block_size)
