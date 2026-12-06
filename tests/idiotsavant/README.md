# Tests de los kernels del camino sm_86

Guía completa (qué cambió y cómo probarlo paso a paso): [`docs/idiotsavant/CAMBIOS_SM86.md`](../../docs/idiotsavant/CAMBIOS_SM86.md).

Tests y mediciones de los kernels PTX y del Marlin S16 que usa vllm-idiotsavant con
qwen3.8_27b_idiotSavant_sm_86 en 2× RTX 3090. Corren **en la placa**, dentro de la imagen del fork.
No levantan vLLM: arman una capa sintética con las formas del modelo (`atencion_sintetica.py`).

| Archivo | Qué prueba | Cambio que valida |
| --- | --- | --- |
| `tools/idiotsavant/ptx_recursos.py` | registros, derrame, shared y bloques por SM de cada kernel PTX (sin GPU) | todos |
| `tools/idiotsavant/ptx_sin_fp.py` | instrucciones de punto flotante de cada entrada en el PTX y en el SASS (y divisiones enteras, que `ptxas` resuelve en punto flotante), contra los contratos `// PTX-FP` y `// SASS-FP` del fuente (sin GPU) | todos |
| `test_ptx_sin_fp.py` | el auditor ve las flotantes predicadas, en asm en línea y en funciones llamadas, las divisiones enteras y los opcodes flotantes del SASS (sin GPU ni nvcc) | `ptx_sin_fp.py` |
| `test_q4_borrador.py` | borrador DFlash2 en torch: causalidad, ventana, conv por bloque, selector, carga estricta del checkpoint de ejemplo (`Q4_BORRADOR_CKPT`), revisor de config y evaluador de taps (sin GPU) | `qwen4_looped/borrador_ref.py`, `borrador_config.py`, `evaluar_taps.py` |
| `test_q4_calibracion.py` | la calibración de Qwen4 corta en un turno del asistente, se queda con la cola y aparta la evaluación (sin GPU ni tokenizer) | `qwen4_looped/calibracion_q4.py` |
| `test_q4_cuant.py` | biblioteca de cuantización de Qwen4: GPTQ y empaquetado iguales a los del 27B, Hessianas por experto, rotación igual a `sk42`, int8, escalas de Marlin, nombres del cargador del MoE (sin GPU) | `qwen4_looped/cuant.py` |
| `test_q4_referencia.py` | referencia capa por capa de Qwen4 contra el modelo entero de transformers en un config chico: fp32, BF16 y fp16, los dos formatos de checkpoint, PLE en FP8, reanudar, ganchos, NLL/KL y greedy (sin GPU) | `qwen4_looped/referencia.py` |
| `test_q4_loop.py` | loop sobre la referencia: T=1 igual a sin adaptador, adaptador neutro, entrada y mezclador contra la cuenta en numpy, corrida capa por capa contra la composición en memoria, carga del sidecar real de T=3 (`Q4_ADAPTADOR`) (sin GPU) | `qwen4_looped/loop.py` |
| `test_q4_cresta.py` | `cresta.tsv`, conteo de ruteo y volcado de taps contra ganchos en el modelo entero; la rotación medida es la de `cuant.py` (sin GPU) | `qwen4_looped/medir_cresta.py`, `ruteo.py`, `taps.py` |
| `tools/idiotsavant/qwen4_looped/modelo_chico.py` | el modelo chico de Qwen4 que usan todos los tests de modelo entero (`datos/q4_chico`, 15 MB): revisa las sumas, compara lo que da transformers con las salidas guardadas (`--salidas`) y dice si esta máquina lo rehace con los mismos bytes (`--rehacer DIR`) | todos los `test_q4_*` |
| `test_q4_simular.py` | simulación W4A8 sobre la referencia: con todo apagado es la referencia bit a bit, cada interruptor cambia solo las lineales que dice, KV int8, atención entera de `sk44` emulada, Hessianas con y sin las pasadas del loop, línea de comandos completa (sin GPU) | `qwen4_looped/simular_w4a8.py` |
| `test_q4_cuantizar.py` | tubería de cuantización: el checkpoint se relee y da los pesos medidos, cortar y retomar deja los mismos archivos, `estado` y `ensayo` no escriben, config de salida con el bloque de rotación (sin GPU) | `qwen4_looped/cuantizar_q4.py` |
| `test_q4_edicion.py` | ediciones publicadas de los pesos (bases sin censura) aplicadas al cargar: los dos formatos contra transformers con los pesos editados a mano, equivalencia con proyectar la salida del bloque, comparación con un checkpoint editado, lo que copia el cuantizador (sin GPU) | `qwen4_looped/edicion.py` |
| `test_q4_vllm_vs_hf.py` | el modelo de texto de Qwen4 del fork contra `Qwen4MoeForCausalLM` de transformers en CPU, capa por capa, con los kernels sustituidos por torch (necesita el entorno CPU del fork) | `vllm/models/qwen4_exp/` |
| `test_q4_taps.py` | interfaz EAGLE3 de Qwen4: cada candidato de tap contra la misma cantidad calculada con transformers, ids y orden | `[PN179]`, `tap_hc` |
| `test_sk40_emu.py`, `test_sk41_emu.py`, `test_sk42_emu.py` | emulaciones de los kernels de la HC contra los módulos de transformers y contra float64 (sin GPU) | `qwen4_looped/sk4{0,1,2}_emu.py` |
| `test_sk40.py`, `test_sk41.py`, `test_sk42.py` | kernels de la HC contra su emulación bit a bit en la placa | `sk40_hc_norma.cu`, `sk40b_hc_norma_at.cu`, `sk41_hc_compuerta.cu`, `sk42_had_q8.cu` |
| `test_sk43_emu.py`, `test_sk23m_emu.py` | emulaciones del router y de SiLU·mul + Hadamard 512 + int8 del MoE contra los módulos de transformers y el formato de índices que lee Marlin (sin GPU) | `qwen4_looped/sk43_emu.py`, `sk23m_emu.py` |
| `test_sk43.py`, `test_sk23m.py` | kernels del MoE contra su emulación en la placa | `sk43_router.cu`, `sk23m_silu_had_q8.cu` |
| `test_sk50_emu.py` | emulación del kernel de la GDN contra `torch_recurrent_gated_delta_rule` y `Qwen4MoeTextGatedDeltaNet` de transformers (cadena, árbol, cinta), y los fuentes `.cu` compilados con g++ con un emulador de warp, bit a bit contra la emulación (sin GPU; necesita g++) | `sk50_gdn_decode.cu`, `sk50b_gdn_q8.cu`, `qwen4_looped/sk50_emu.py` |
| `test_sk50.py` | contratos PTX y SASS (sin GPU) y kernels de la GDN contra la emulación en la placa | `sk50_gdn_decode.cu`, `sk50b_gdn_q8.cu` |
| `test_sk44_emu.py` | emulación entera de `sk44_qsa_decode` contra la atención en float, y el fuente `.cu` compilado con g++ con un emulador de warp, bit a bit contra la emulación (sin GPU; necesita g++) | `sk44_qsa_decode.cu`, `qwen4_looped/sk44_emu.py` |
| `test_sk44.py` | contratos PTX y SASS en 0 (sin GPU) y kernel contra la emulación bit a bit en la placa, con lanzamientos repetidos | `sk44_qsa_decode.cu` |
| `test_sk30.py` | variantes de SK-30 bit a bit iguales, error contra fp32, tiempos | `SK30_VCG`, `SK30_PING`, `SK30_PHL`, `SK30_NQ`, unroll 1 |
| `test_decuant.py` | `sk18h_decuant_tile` bit a bit igual al kernel viejo, GB/s | `DECUANT_TT` |
| `test_marlin_s16.py` | exactitud del GEMM W4A8 y GB/s del peso por forma y M | `MARLIN_L2_HINT`, `MARLIN_SHARED_JUSTA` |
| `test_prefill_sk30.py` | prefill entero contra decuantizar+FlashInfer: error contra fp32 y ms | `PREFILL_SK30` |

## Orden sugerido

Con el reloj fijo las diferencias chicas se leen mejor:

```bash
sudo nvidia-smi -i 0 -lgc 1400        # y al final: sudo nvidia-smi -i 0 -rgc
```

1. Recursos (sin GPU), para tener la foto de esta rama:

   ```bash
   python3 tools/idiotsavant/ptx_recursos.py --json recursos.json
   ```

   `sk30_decode` tiene que mostrar derrame 0.

2. Exactitud de todo lo que está prendido por defecto:

   ```bash
   pytest -q -s tests/idiotsavant/
   ```

3. Mediciones de lo que está apagado y hay que decidir:

   ```bash
   python3 tests/idiotsavant/test_sk30.py --medir           # ping / phl0 / nq4 contra produccion
   python3 tests/idiotsavant/test_decuant.py --medir
   python3 tests/idiotsavant/test_prefill_sk30.py --medir   # entero contra FlashInfer
   python3 tests/idiotsavant/test_marlin_s16.py --medir > marlin_base.txt
   ```

4. Marlin con defines opcionales: recompilar en un proceso y medir en otro.

   ```bash
   IDIOTSAVANT_MARLIN_DEFS="-DMARLIN_L2_HINT=1" python3 -c \
       "from vllm.idiotsavant import marlin_s16; marlin_s16.construir()"
   pytest -q tests/idiotsavant/test_marlin_s16.py
   python3 tests/idiotsavant/test_marlin_s16.py --medir > marlin_l2.txt
   ```

   La reducción por `atomicAdd` de upstream se prueba con la variable de vLLM, sin recompilar:

   ```bash
   VLLM_MARLIN_USE_ATOMIC_ADD=1 python3 tests/idiotsavant/test_marlin_s16.py --medir
   ```

5. De punta a punta: prender lo que ganó en `vllm/idiotsavant/sk18_attn.py` (o en `build.py`, para
   Marlin), reconstruir la imagen y correr la batería contra el servidor:

   ```bash
   python3 tools/idiotsavant/bateria.py --url http://localhost:8320 --salida despues.json
   ```

   Comparala contra una corrida de la imagen anterior. Mirá sobre todo `det`, `tool` y `largo`.

`tests/idiotsavant/correr_todo.sh` hace los pasos 1 a 3 y deja todo en un directorio.

## Qué decide cada medición

- **`SK30_PING`**: es bit a bit igual. Prenderlo si `ping` mide menos que `produccion` con 60k y
  100k de contexto.
- **`SK30_NQ = 4`**: difiere solo en redondeo. Prenderlo si `nq4` gana.
- **`SK30_PHL = 0`**: cambia la cuenta. Prenderlo solo si gana tiempo **y** la KL contra BF16 y la
  batería no empeoran.
- **`PREFILL_SK30`**: cambia la cuenta (Q en int8 en el prefill). Mismo criterio que `PHL`, más el
  tiempo de prefill en contexto largo (grupo `largo` de la batería).
- **`MARLIN_L2_HINT`** y **`MARLIN_SHARED_JUSTA`**: bit a bit iguales en exactitud. Prenderlos si
  bajan los µs en las formas de decode (M = 9 a 36).
- **`DECUANT_TT`**: ya viene prendido en 32. Si el test bit a bit falla, `DECUANT_TT = 0` vuelve al
  kernel viejo.

Perfilar un kernel en Nsight Compute con atribución a líneas de fuente:

```bash
VLLM_IDIOTSAVANT_PTX_LINEINFO=1 ncu --set full --import-source yes -k regex:sk30_decode -c 10 \
    -o sk30 python3 tests/idiotsavant/test_sk30.py --medir --ctx 60000 --pedidos 1
```
