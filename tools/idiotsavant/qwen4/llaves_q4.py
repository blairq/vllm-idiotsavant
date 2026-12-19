"""Llaves del Qwen4 servido, comunes a pruebas_q4.py y perfil_q4.py.

Una fila de ``LLAVES`` por llave: la opcion de la linea de comandos, la variable de
entorno que prende en el servidor, el sufijo que suma al nombre de la configuracion
(columna ``modo`` de pruebas.tsv, carpeta del perfil) y la funcion de pruebas_q4.py
que, con el servidor arriba, revisa en su registro que la llave llego entera (fila
``llave ...`` del panel). Una llave nueva se agrega aca y la toman los dos scripts.

Tambien el codigo con que se mide (fila ``codigo``: commit y si el arbol del fork tiene
cambios sin commitear; con ``--exigir-limpio`` un arbol sucio es MAL y no se corre),
la tabla de resultados ``pruebas.tsv`` (columnas nuevas al final, filas cortas
rellenadas al leer) y la RAM del host: el servidor fija ~19 GB de RAM con la tabla
PLE; con menos de ``RAM_MINIMA_GIB`` libres no se arranca.

``--modelo DIR`` sirve otro checkpoint: pisa el de la llave (``--a8``: datos/q4-w4r368) y
el de servir_q4.sh (datos/q4-w4), suma ``+NOMBRE`` (el de la carpeta) a la
configuracion y llega a las revisiones como ``modelo`` (la de ``--a8`` busca ese
checkpoint en el registro del servidor). No va con mtpN (servir_q4.sh usa q4-w4-mtp).
"""

import argparse
import importlib
import os
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass

# El vllm es el del arbol de esta herramienta (el .venv instala el principal).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from vllm.idiotsavant.opciones import TAPS_HC  # noqa: E402

RAM_MINIMA_GIB = 20.0
# Con la tabla PLE en la placa o en disco (DECISIONES 62): anon del servidor ~5,3 GiB
# medido el 08-12 tras la carga, 2 GiB de tope residente de la tabla en disco (dos
# rangos) y margen. Estimacion hasta medir una corrida con la llave.
RAM_MINIMA_SIN_TABLA_GIB = 12.0
RAIZ_FORK = pathlib.Path(__file__).resolve().parents[3]

# La candidata: lo decidido, en UN lugar. ``--candidata`` prende estas llaves y sirve
# este checkpoint; con el servidor arriba la fila ``receta`` (receta_q4.py) compara lo
# servido contra el resto. Igual al bloque ``candidata`` de
# docs/idiotsavant/qwen4/DECISIONES.md (tests/idiotsavant/test_decisiones_q4.py
# falla si difieren): una decision nueva se cambia aca y alla en el mismo commit.
CANDIDATA = {
    "llaves": ("a8", "kv_int8", "hc_int8", "hc_a8", "gemm_juntas", "ar_moe_i8",
               "ple_conv_sk", "qsa_prefill_sk", "ple_sk", "ple_int4", "lm_head_int8",
               "gdn_sin_ceros", "gdn_sk71", "gdn_suelta_sk71", "ar_att", "qsa_sig",
               "suma_slots", "router_m", "meta_sin_espera", "ar_ll", "lm_head_sk56b",
               "qsa_topk_estable", "ple_vram", "soltar_carga", "emb_p2p",
               "ple_p2p", "borrador_penal", "borrador_filtros", "topk_sk",
               "moe_entero"),
    "modelo": "q4-w4r368-ple4",
    "huella": "789d3ac0b932",
    "lm_head": "int8rg",
    "hc": "w8a8h16",
    "kv": "int8",
    "ple": "int4g32m",
    "tp": "2",
    "activaciones": "bf16",
}


@dataclass(frozen=True)
class Llave:
    opcion: str
    variable: str
    sufijo: str
    ayuda: str
    # Funcion de revision: nombre en pruebas_q4.py o ``modulo.funcion``.
    revisar: str
    # Argumentos de la funcion de revision, en orden, de: log, panel, datos, modo,
    # modelo (la carpeta de --modelo, o None).
    args: tuple[str, ...]
    # Sufijos de otras llaves que esta prende sola.
    pide: tuple[str, ...] = ()
    # Variables de entorno extra para servir_q4.sh: {datos} es la carpeta datos y
    # {otro} un atributo de los argumentos (p. ej. {sello} y {adjuntos} de pruebas_q4);
    # la llave pisa asi su propia variable (VLLM_Q4_VOLCADO_CAPAS=DIR en vez de 1).
    entorno: tuple[tuple[str, str], ...] = ()
    # Modos con los que va (vacio: todos).
    modos: tuple[str, ...] = ()
    # Sufijos de llaves que no van con esta.
    excluye: tuple[str, ...] = ()


LLAVES = (
    Llave("--hc-sk", "VLLM_Q4_HC_SK", "hc_sk",
          "servir con VLLM_Q4_HC_SK=1 (HC por SK-40bbf + SK-41bfm)",
          "revisar_hc_sk", ("log", "panel", "modo")),
    Llave("--hc-int8", "VLLM_Q4_HC_INT8", "hc_int8",
          "servir con VLLM_Q4_HC_INT8=1 (pesos de la HC en int8 w8fh, 1 fila por SK-55; "
          "prende --hc-sk)",
          "llave_hc_int8_q4.revisar_hc_int8", ("log", "panel", "modo"),
          pide=("hc_sk",)),
    Llave("--hc-a8", "VLLM_Q4_HC_A8", "hc_a8",
          "servir con VLLM_Q4_HC_A8=1 (lectura de 1 a 16 filas de la HC con entrada int8, "
          "SK-81, receta w8a8h16; prende --hc-int8)",
          "llave_hc_int8_q4.revisar_hc_a8", ("log", "panel", "modo"),
          pide=("hc_int8", "hc_sk")),
    Llave("--gemm-juntas", "VLLM_Q4_GEMM_JUNTAS", "gemm_juntas",
          "servir con VLLM_Q4_GEMM_JUNTAS=1 (in_proj_ba e index_qk dentro del Marlin "
          "vecino, PLAN 4.3)",
          "revisar_gemm_juntas", ("log", "panel", "datos", "modelo")),
    Llave("--router-sk", "VLLM_Q4_ROUTER_SK", "router_sk",
          "servir con VLLM_Q4_ROUTER_SK=1 (router SK-43bf y el compartido como "
          "experto 256, PLAN 4.2)",
          "revisar_router_sk", ("log", "panel", "datos", "modo")),
    Llave("--ar-moe-i8", "VLLM_Q4_AR_MOE_I8", "ar_moe_i8",
          "servir con VLLM_Q4_AR_MOE_I8=1 (suma entre placas del MoE por P2P "
          "SK-24bf, int8 desde 64 filas)",
          "revisar_ar_moe_i8", ("log", "panel", "datos", "modo", "modelo")),
    Llave("--kv-int8", "VLLM_Q4_KV_INT8", "kv_int8",
          "servir con VLLM_Q4_KV_INT8=1 (KV de la QSA en int8, sk47 y sk46; "
          "FORMATO_KV.md)",
          "revisar_kv_int8", ("log", "panel", "datos", "modo", "modelo")),
    Llave("--ple-conv-sk", "VLLM_Q4_PLE_CONV_SK", "ple_conv_sk",
          "servir con VLLM_Q4_PLE_CONV_SK=1 (conv corta de la PLE en decode y "
          "verificacion por sk59, hasta 8 filas por pedido)",
          "llave_ple_conv_q4.revisar_ple_conv", ("log", "panel", "datos", "modelo")),
    Llave("--qsa-prefill-sk", "VLLM_Q4_QSA_PREFILL_SK", "qsa_prefill_sk",
          "servir con VLLM_Q4_QSA_PREFILL_SK=1 (atencion del prefill por sk57, filas "
          "con pos <= 2050, y sk58, las otras; mismos bits que sk46; prende --kv-int8)",
          "llave_qsa_prefill_q4.revisar_qsa_prefill",
          ("log", "panel", "datos", "modo", "modelo"),
          pide=("kv_int8",)),
    Llave("--ple-sk", "VLLM_Q4_PLE_SK", "ple_sk",
          "servir con VLLM_Q4_PLE_SK=1 (busqueda de la tabla PLE por SK-51)",
          "revisar_ple_sk", ("log", "panel")),
    Llave("--ple-int4", "VLLM_Q4_PLE_INT4", "ple_int4",
          "servir con VLLM_Q4_PLE_INT4=1 (tabla PLE int4g32m; --modelo con el "
          "checkpoint de convertir_ple_q4.py; la busqueda es SK-90)",
          "revisar_ple_int4", ("log", "panel"),
          # SK-90 entrega fp32 sin escala global y --ple-proy-int8 espera la busqueda
          # FP8 (o bf16) con la escala de la tabla FP8: no estan adaptadas (07-12).
          excluye=("ple_proy_int8",)),
    Llave("--ple-vram", "VLLM_Q4_PLE_VRAM", "ple_vram",
          "servir con VLLM_Q4_PLE_VRAM=1 (la tabla PLE int4g32m de cada rango en la "
          "VRAM de su placa en vez de RAM fijada; la KV se achica y la fila la dice "
          "contra max_model_len x max_num_seqs; prende --ple-int4; DECISIONES 62)",
          "llave_ple_lugar_q4.revisar_ple_vram", ("log", "panel"),
          pide=("ple_int4",), excluye=("ple_disco",)),
    Llave("--ple-disco", "VLLM_Q4_PLE_DISCO", "ple_disco",
          "SOLO PARA PROBAR: servir con VLLM_Q4_PLE_DISCO=1 (la tabla PLE int4g32m "
          "leida por SK-90 desde un archivo plano en datos/t/ple_disco, mapeado sin "
          "fijar; los tiempos de prefill no valen; prende --ple-int4; DECISIONES 62)",
          "llave_ple_lugar_q4.revisar_ple_disco", ("log", "panel"),
          pide=("ple_int4",), excluye=("ple_vram",)),
    Llave("--soltar-carga", "VLLM_Q4_SOLTAR_CARGA", "soltar_carga",
          "servir con VLLM_Q4_SOLTAR_CARGA=1 (load_weights del Qwen4 suelta la cache "
          "de pagina del checkpoint mientras carga: baja el pico de RAM; mismos "
          "bytes; DECISIONES 62)",
          "llave_ple_lugar_q4.revisar_soltar_carga", ("log", "panel")),
    Llave("--lm-head-bf16", "VLLM_Q4_LM_HEAD_BF16", "lm_head_bf16",
          "servir con VLLM_Q4_LM_HEAD_BF16=1 (el lm_head en bf16, sin PN139 ni PN77; "
          "vllm/idiotsavant/lm_head_q4.py)",
          "revisar_lm_head_bf16", ("log", "panel"), excluye=("lm_head_int8",)),
    Llave("--lm-head-int8", "VLLM_Q4_LM_HEAD_INT8", "lm_head_int8",
          "servir con VLLM_Q4_LM_HEAD_INT8=1 (el lm_head int8rg de <modelo>-cabeza, "
          "entrada rotada e int8 por token: SK-42bf + SK-56; "
          "vllm/idiotsavant/lm_head_int8_q4.py)",
          "revisar_lm_head_int8", ("log", "panel"), excluye=("lm_head_bf16",)),
    Llave("--ple-proy-int8", "VLLM_Q4_PLE_PROY_INT8", "ple_proy_int8",
          "servir con VLLM_Q4_PLE_PROY_INT8=1 (key_proj y value_proj de la PLE juntas "
          "en int8, W R por fila, entrada rotada e int8 por token: SK-42bf + SK-56; "
          "vllm/idiotsavant/ple_proy_int8_q4.py)",
          "revisar_ple_proy_int8", ("log", "panel"), excluye=("ple_int4",)),
    Llave("--gdn-sin-ceros", "VLLM_Q4_GDN_SIN_CEROS", "gdn_sin_ceros",
          "servir con VLLM_Q4_GDN_SIN_CEROS=1 (GDN en decode sin los dos rellenos de "
          "la salida, bit a bit; prende --gemm-juntas)",
          "llave_gdn_q4.revisar_gdn_sin_ceros", ("log", "panel"),
          pide=("gemm_juntas",)),
    Llave("--gdn-sk70", "VLLM_Q4_GDN_SK70", "gdn_sk70",
          "servir con VLLM_Q4_GDN_SK70=1 (GDN en decode en un kernel, SK-70: conv, "
          "recurrencia y norma; no bit a bit; prende --gemm-juntas)",
          "llave_gdn_q4.revisar_gdn_sk70", ("log", "panel"),
          pide=("gemm_juntas",)),
    Llave("--gdn-sk71", "VLLM_Q4_GDN_SK71", "gdn_sk71",
          "servir con VLLM_Q4_GDN_SK71=1 (GDN de 1 a 8 filas por pedido en un kernel, "
          "SK-71: decode y verificacion de dflash en cadena; prende --gemm-juntas)",
          "llave_gdn_q4.revisar_gdn_sk71", ("log", "panel"),
          pide=("gemm_juntas",)),
    Llave("--gdn-sk71-q8", "VLLM_Q4_GDN_SK71_Q8", "gdn_sk71_q8",
          "servir con VLLM_Q4_GDN_SK71_Q8=1 (rotacion fundida: SK-71 escribe la "
          "entrada int8 rotada de out_proj W4A8; perdio con varias filas; prende "
          "--gdn-sk71 y --a8)",
          "llave_gdn_q4.revisar_gdn_sk71_q8", ("log", "panel"),
          pide=("gdn_sk71", "a8")),
    Llave("--gdn-suelta-sk71", "VLLM_Q4_GDN_SUELTA_SK71", "gdn_suelta_sk71",
          "servir con VLLM_Q4_GDN_SUELTA_SK71=1 (la capa GDN que no se junta, con "
          "--a8 la 0 de un rango, tambien por SK-71/97 con [qkvz | ba] de sus dos "
          "proyecciones; la piden las hojas del arbol, DECISIONES 82; sin hojas es la "
          "cadena de referencia de --igual-que; prende --gdn-sk71)",
          "llave_gdn_q4.revisar_gdn_suelta", ("log", "panel"),
          pide=("gdn_sk71",)),
    Llave("--a8", "VLLM_Q4_A8", "a8",
          "servir datos/q4-w4r368 (u otro rotado con --modelo) con VLLM_Q4_A8=1 (int8 "
          "rotado en las lineales int4; prende --router-sk; base y dflash: con "
          "mtpN falta q4-w4r-mtp)",
          "llave_a8_q4.revisar_a8", ("log", "panel", "datos", "modo", "modelo"),
          pide=("router_sk",), entorno=(("MODELO", "{datos}/q4-w4r368"),),
          modos=("base", "dflash")),
    Llave("--ar-att", "VLLM_Q4_AR_ATT", "ar_att",
          "servir con VLLM_Q4_AR_ATT=1 (la suma entre placas de o_proj / out_proj en "
          "el decoder del Qwen4: menos de 64 filas por P2P SK-24bf en vez de NCCL)",
          "llave_ar_att_q4.revisar_ar_att", ("log", "panel", "datos", "modelo")),
    Llave("--gemv", "VLLM_Q4_GEMV", "gemv",
          "servir con VLLM_Q4_GEMV=1 (lineales W4A8 de 1 o 2 filas en un lanzamiento "
          "por SK-60; prende --a8 y --gemm-juntas)",
          "llave_gemv_q4.revisar_gemv", ("log", "panel", "datos", "modelo"),
          pide=("a8", "router_sk", "gemm_juntas"), modos=("base",)),
    Llave("--qsa-sig", "VLLM_Q4_QSA_SIG", "qsa_sig",
          "servir con VLLM_Q4_QSA_SIG=1 (compuerta de la QSA + entrada int8 de "
          "o_proj en un lanzamiento, SK-61bf; prende --a8)",
          "llave_qsa_sig_q4.revisar_qsa_sig", ("log", "panel", "datos", "modelo"),
          pide=("a8", "router_sk"), modos=("base", "dflash")),
    Llave("--suma-slots", "VLLM_Q4_SUMA_SLOTS", "suma_slots",
          "servir con VLLM_Q4_SUMA_SLOTS=1 (suma de los 9 slots del MoE y entre "
          "placas en un lanzamiento, SK-24bfs; prende --a8 y --ar-moe-i8)",
          "llave_suma_slots_q4.revisar_suma_slots", ("log", "panel", "datos", "modelo"),
          pide=("a8", "router_sk", "ar_moe_i8"), modos=("base", "dflash")),
    Llave("--router-m", "VLLM_Q4_ROUTER_M", "router_m",
          "servir con VLLM_Q4_ROUTER_M=1 (router de 1 a 8 filas por SK-43bfm, "
          "mismas salidas que SK-43bf; prende --router-sk)",
          "llave_router_m_q4.revisar_router_m", ("log", "panel"),
          pide=("router_sk",)),
    Llave("--moe-entero", "VLLM_Q4_MOE_ENTERO", "moe_entero",
          "servir con VLLM_Q4_MOE_ENTERO=1 (expertos del MoE de 1 a 16 filas por "
          "SK-94: suma entera y una conversion por salida, la fila no depende del "
          "lote; cambia el redondeo contra Marlin; prende --a8)",
          "llave_moe_entero_q4.revisar_moe_entero", ("log", "panel"),
          pide=("a8", "router_sk"), modos=("base", "dflash")),
    Llave("--meta-sin-espera", "VLLM_Q4_META_SIN_ESPERA", "meta_sin_espera",
          "servir con VLLM_Q4_META_SIN_ESPERA=1 (con DFlash2, los indices del paso "
          "especulativo de la PLE por copia fijada, sin sincronizar el stream; "
          "DECISIONES 52)",
          "llave_meta_sin_espera_q4.revisar_meta_sin_espera", ("log", "panel"),
          modos=("dflash",)),
    Llave("--ar-ll", "VLLM_Q4_AR_LL", "ar_ll",
          "servir con VLLM_Q4_AR_LL=1 (sumas exactas entre placas de menos de 64 "
          "filas en un solo viaje, SK-24ll; prende --ar-moe-i8)",
          "llave_rapidas_q4.revisar_ar_ll", ("log", "panel"), pide=("ar_moe_i8",)),
    Llave("--emb-p2p", "VLLM_Q4_EMB_P2P", "emb_p2p",
          "servir con VLLM_Q4_EMB_P2P=1 (la suma del embedding entre placas con "
          "menos de 64 filas por P2P propio, SK-24bf / SK-24ll, mismos bits; prende "
          "--ar-moe-i8)",
          "llave_rapidas_q4.revisar_emb_p2p", ("log", "panel"), pide=("ar_moe_i8",)),
    Llave("--ple-p2p", "VLLM_Q4_PLE_P2P", "ple_p2p",
          "servir con VLLM_Q4_PLE_P2P=1 (la suma de bytes de la tabla de n-gramas "
          "entre placas con menos de 64 filas por SK-96, mismos bits; prende "
          "--ple-int4)",
          "llave_rapidas_q4.revisar_ple_p2p", ("log", "panel"), pide=("ple_int4",)),
    Llave("--borrador-penal", "VLLM_Q4_BORRADOR_PENAL", "borrador_penal",
          "servir con VLLM_Q4_BORRADOR_PENAL=1 (el recorrido del borrador DFlash2 con "
          "las penalizaciones repetition/frequency/presence del pedido, las mismas "
          "cuentas que la verificacion; vllm/idiotsavant/borrador_muestreo_q4.py)",
          "llave_rapidas_q4.revisar_borrador_penal", ("log", "panel"),
          modos=("dflash",)),
    Llave("--borrador-filtros", "VLLM_Q4_BORRADOR_FILTROS", "borrador_filtros",
          "servir con VLLM_Q4_BORRADOR_FILTROS=1 y el borrador probabilistico "
          "(BORRADOR_MUESTREO=probabilistic en servir_q4.sh: draft_sample_method): "
          "min_p, top_k y top_p del pedido sobre los K candidatos del borrador; "
          "vllm/idiotsavant/borrador_muestreo_q4.py)",
          "llave_rapidas_q4.revisar_borrador_filtros", ("log", "panel"),
          entorno=(("BORRADOR_MUESTREO", "probabilistic"),), modos=("dflash",)),
    Llave("--borrador-sorteado", "BORRADOR_MUESTREO", "borrador_sorteado",
          "servir con el borrador DFlash2 sorteando sus propuestas "
          "(BORRADOR_MUESTREO=probabilistic en servir_q4.sh: draft_sample_method), "
          "sin los filtros (con --candidata va con --borrador-penal, DECISIONES 69): "
          "la referencia de --borrador-filtros",
          "llave_rapidas_q4.revisar_borrador_sorteado", ("log", "panel"),
          entorno=(("BORRADOR_MUESTREO", "probabilistic"),), modos=("dflash",),
          excluye=("borrador_filtros",)),
    Llave("--sin-borrador-w8", "VLLM_Q4_BORRADOR_W8", "sin_borrador_w8",
          "servir con VLLM_Q4_BORRADOR_W8=0: el borrador DFlash2 del Qwen4 sin "
          "Marlin W8A16 ni la suma propia (vllm/idiotsavant/borrador_w8_q4.py, "
          "prendido por defecto con el Qwen4); la referencia para medir la "
          "aceptacion por posicion con y sin el W8",
          "llave_rapidas_q4.revisar_sin_borrador_w8", ("log", "panel"),
          entorno=(("VLLM_Q4_BORRADOR_W8", "0"),), modos=("dflash",)),
    Llave("--sin-desalojo-sesion", "VLLM_ISV_PN172_DESALOJO_SESION",
          "sin_desalojo_sesion",
          "servir con VLLM_ISV_PN172_DESALOJO_SESION=0: sin el desalojo del "
          "prefix cache por rol (PN172, vllm/idiotsavant/desalojo_sesion.py, "
          "prendido por defecto con el Qwen4)",
          "llave_rapidas_q4.revisar_sin_desalojo_sesion", ("log", "panel"),
          entorno=(("VLLM_ISV_PN172_DESALOJO_SESION", "0"),)),
    Llave("--lm-head-sk56b", "VLLM_Q4_LM_HEAD_SK56B", "lm_head_sk56b",
          "servir con VLLM_Q4_LM_HEAD_SK56B=1 (lm_head int8 de 1 a 16 filas por "
          "SK-56b, mismos bits que SK-56; prende --lm-head-int8)",
          "llave_rapidas_q4.revisar_sk56b", ("log", "panel"), pide=("lm_head_int8",)),
    Llave("--prefijo", "VLLM_Q4_PREFIJO", "prefijo",
          "servir con cache de prefijos por la rejilla de 2048 (PREFIJO=1 en "
          "servir_q4.sh: --enable-prefix-caching --block-size 4096 y "
          "VLLM_Q4_PREFIJO=1, solo se guarda el prompt; DECISIONES 58); sin DFlash2 "
          "(fase 2)",
          "llave_prefijo_q4.revisar_prefijo", ("log", "panel"),
          entorno=(("PREFIJO", "1"),), modos=("base",)),
    Llave("--diag-espera", "VLLM_Q4_DIAG_ESPERA_CICLOS", "diag_espera",
          "servir con VLLM_Q4_DIAG_ESPERA_CICLOS=255000 (diagnostico: ~150 us de "
          "espera en la placa despues de cada lm_head int8, sin cambiar ningun valor; "
          "si cambia la aceptacion del borrador hay una carrera; DECISIONES 52)",
          "llave_rapidas_q4.revisar_diag_espera", ("log", "panel"),
          pide=("lm_head_int8",),
          entorno=(("VLLM_Q4_DIAG_ESPERA_CICLOS", "255000"),), modos=("dflash",)),
    Llave("--diag-huellas", "VLLM_Q4_DIAG_HUELLAS", "diag_huellas",
          "servir con VLLM_Q4_DIAG_HUELLAS=1 y Q4_DIAG_HUELLAS_DIR=DIR (diagnostico: "
          "una huella entera por paso de puntos del tronco y del borrador, sin cambiar "
          "ningun valor; dos arranques se comparan con lanzar_q4.py herramienta "
          "comparar_huellas; DIR = datos/t/adj/SELLO_huellas, fuera de la clave de "
          "torch.compile)",
          "llave_rapidas_q4.revisar_diag_huellas", ("log", "panel"),
          entorno=(("Q4_DIAG_HUELLAS_DIR", "{adjuntos}/{sello}_huellas"),),
          modos=("dflash",)),
    Llave("--diag-huellas-capas", "VLLM_Q4_DIAG_HUELLAS_CAPAS", "diag_huellas_capas",
          "servir con VLLM_Q4_DIAG_HUELLAS_CAPAS=1 y Q4_DIAG_HUELLAS_VENTANA=600-700 "
          "(diagnostico, prende --diag-huellas: ademas huellas por capa del tronco, "
          "ple, qsa_ids, att y moe, en todos los pasos, y del estado que deja cada "
          "paso de la ventana: KV de cada capa hasta la longitud valida, relleno del "
          "ultimo bloque y estado GDN/conv/PLE; cambia la traza del Qwen4)",
          "llave_rapidas_q4.revisar_diag_huellas_capas", ("log", "panel"),
          pide=("diag_huellas",),
          entorno=(("Q4_DIAG_HUELLAS_VENTANA", "600-700"),), modos=("dflash",)),
    Llave("--diag-huellas-filas", "Q4_DIAG_HUELLAS_FILAS", "huellas_6filas",
          "servir con Q4_DIAG_HUELLAS_FILAS=6 (diagnostico del arbol, prende "
          "--diag-huellas-capas: los puntos por capa con sus 6 primeras filas, la "
          "cadena del arbol de --arbol-hojas; con --arbol compara la misma cadena)",
          "llave_rapidas_q4.revisar_diag_huellas_capas", ("log", "panel"),
          pide=("diag_huellas_capas", "diag_huellas"),
          entorno=(("Q4_DIAG_HUELLAS_FILAS", "6"),), modos=("dflash",)),
    # Determinismo (fila 17 del TODO). --qsa-topk-estable es de la candidata desde
    # DECISIONES 56; las demas, diagnostico.
    Llave("--qsa-topk-estable", "VLLM_Q4_QSA_TOPK_ESTABLE", "qsa_topk_estable",
          "servir con VLLM_Q4_QSA_TOPK_ESTABLE=1 (la seleccion del indexador QSA "
          "estable, empates por indice menor, por SK-95 en la placa; no "
          "persistent_topk, que reparte los empates del corte por atomicAdd; "
          "DECISIONES 56 y 61)",
          "llave_determinismo_q4.revisar_qsa_topk", ("log", "panel")),
    Llave("--arbol", "VLLM_Q4_ARBOL", "arbol",
          "servir con VLLM_Q4_ARBOL=1 (arbol reducido del borrador, DECISIONES 81: "
          "SK-97/98/99 y la expansion de QSA del arbol con sus buffers; sin hojas la "
          "forma es la cadena y tiene que dar los mismos hashes que sin la opcion; "
          "prende --gdn-sk71)",
          "llave_arbol_q4.revisar_arbol", ("log", "panel"), pide=("gdn_sk71",),
          modos=("dflash",)),
    Llave("--arbol-hojas", "VLLM_Q4_ARBOL_HOJAS", "arbol_hojas",
          "servir con VLLM_Q4_ARBOL_HOJAS=0,1 (forma fija a mano: una hoja colgada "
          "del ancla y otra del nodo 1, en los pasos greedy; prende --arbol): en "
          "greedy, los mismos hashes que la cadena y hojas aceptadas > 0",
          "llave_arbol_q4.revisar_arbol", ("log", "panel"),
          pide=("arbol", "gdn_sk71", "gdn_suelta_sk71"),
          entorno=(("VLLM_Q4_ARBOL_HOJAS", "0,1"),), modos=("dflash",),
          excluye=("vivo",)),
    Llave("--arbol-forma", "VLLM_Q4_ARBOL_FORMA", "arbol_forma",
          "servir con VLLM_Q4_ARBOL_FORMA=1 (forma elegida en la placa, etapa B de la "
          "fila 81: SK-101 elige por pedido y por paso entre 8 formas fijas la de mas "
          "aceptados esperados y SK-102 la aplica, en los pasos greedy; prende "
          "--arbol y la capa suelta): en greedy, los mismos hashes que la cadena; "
          "filas arbol forma y arbol calibracion",
          "llave_arbol_q4.revisar_arbol", ("log", "panel"),
          pide=("arbol", "gdn_sk71", "gdn_suelta_sk71"), modos=("dflash",),
          excluye=("arbol_hojas", "vivo_captura")),
    Llave("--arbol-forma-recalibrar", "VLLM_Q4_ARBOL_FORMA_RECALIBRAR",
          "arbol_forma_recalibrar",
          "servir con VLLM_Q4_ARBOL_FORMA_RECALIBRAR=1 (desactivada por defecto; prende "
          "--arbol-forma): las tablas f y g de SK-101 se rehacen en la placa cada 256 "
          "pasos con arbol con los contadores de este arranque (aceptados / propuestos "
          "por posicion y tramo, con al menos 32; si no, el valor inicial)",
          "llave_arbol_q4.revisar_arbol", ("log", "panel"),
          pide=("arbol_forma", "arbol", "gdn_sk71", "gdn_suelta_sk71"),
          modos=("dflash",), excluye=("arbol_hojas", "vivo_captura")),
    Llave("--aceptar-coincidencia", "VLLM_Q4_ARBOL_COINCIDENCIA",
          "aceptar_coincidencia",
          "diagnostico: servir con VLLM_Q4_ARBOL_COINCIDENCIA=1 (desactivada por "
          "defecto; etapa T1 de la fila 81; prende --arbol): cada fila sortea el token "
          "del modelo con la semilla del pedido y su posicion real y el borrador se "
          "acepta si coincide (cadena y, con --arbol-forma, arbol, con penalidades "
          "por rama). El texto no depende del borrador: con --muestreo opencode-corto, "
          "cadena y arbol dan los mismos hashes (--igual-que). Acepta menos que el "
          "bloque: no es para produccion",
          "llave_arbol_q4.revisar_arbol", ("log", "panel"),
          pide=("arbol",), modos=("dflash",), excluye=("vivo",)),
    Llave("--arbol-residuo", "VLLM_Q4_ARBOL_RESIDUO", "arbol_residuo",
          "servir con VLLM_Q4_ARBOL_RESIDUO=1 (desactivada por defecto; etapa T2 de la "
          "fila 81; prende --arbol-forma): con temperatura, la cadena por el bloque de "
          "upstream y la hoja del nodo de corte contra el residuo del bloque (un paso "
          "de rechazo recursivo), SK-101 con la regla medible y la hoja sorteada de "
          "q'. En greedy, lo mismo que --arbol-forma (mismos hashes que la cadena)",
          "llave_arbol_q4.revisar_arbol", ("log", "panel"),
          pide=("arbol_forma", "arbol", "gdn_sk71", "gdn_suelta_sk71"),
          modos=("dflash",), excluye=("aceptar_coincidencia", "arbol_hojas",
                                      "vivo_captura")),
    Llave("--arbol-hoja-unica", "VLLM_Q4_ARBOL_HOJA_UNICA", "arbol_hoja_unica",
          "servir con VLLM_Q4_ARBOL_HOJA_UNICA=1 (desactivada por defecto; prende "
          "--arbol-residuo, --arbol-forma-recalibrar y --borrador-filtros): donde el "
          "filtro del borrador deja "
          "vivo solo el token de la cadena, la hoja es el segundo candidato por el "
          "puntaje antes de los filtros (con la capa y las penalizaciones), una "
          "propuesta determinista que SK-104 acepta con r(x2) "
          "(vllm/idiotsavant/hoja_unica_q4.py)",
          "llave_arbol_q4.revisar_hoja_unica", ("log", "panel"),
          pide=("arbol_residuo", "arbol_forma_recalibrar", "borrador_filtros",
                "arbol_forma", "arbol",
                "gdn_sk71", "gdn_suelta_sk71"),
          modos=("dflash",), excluye=("aceptar_coincidencia", "arbol_hojas",
                                      "vivo_captura")),
    Llave("--arbol-presupuesto", "VLLM_Q4_ARBOL_PRESUPUESTO", "arbol_presupuesto",
          "servir con VLLM_Q4_ARBOL_PRESUPUESTO=1 (desactivada por defecto; prende "
          "--arbol-forma): thinking_token_budget en los pasos con arbol, el kernel "
          "de upstream con el camino de cada fila "
          "(arbol_runner_q4._instalar_presupuesto); los pedidos con presupuesto ya no "
          "mandan el paso a la cadena",
          "llave_arbol_q4.revisar_presupuesto", ("log", "panel"),
          pide=("arbol_forma", "arbol", "gdn_sk71", "gdn_suelta_sk71"),
          modos=("dflash",), excluye=("arbol_hojas",)),
    Llave("--topk-sk", "VLLM_Q4_TOPK_SK", "topk_sk",
          "servir con VLLM_Q4_TOPK_SK=1 (desactivada por defecto): el top-k/top-p del "
          "muestreo por SK-103 (grilla ancha, la misma mascara que el Triton de "
          "upstream; top_k de 1 a 64, el resto por upstream), en la cadena y en el "
          "arbol; linea [Q4 TOPK SK-103] con las filas por ruta",
          "llave_arbol_q4.revisar_topk", ("log", "panel"),
          pide=("gdn_sk71",)),
    Llave("--arbol-sin-aceptar", "VLLM_Q4_ARBOL_SIN_ACEPTAR", "arbol_sin_aceptar",
          "diagnostico: servir con VLLM_Q4_ARBOL_SIN_ACEPTAR=1 (las hojas de "
          "--arbol-hojas se calculan y escriben su KV y su anillo, pero ninguna se "
          "acepta: la cadena acortada; prende --arbol-hojas): mismos hashes que la "
          "cadena y 0 hojas aceptadas en pasos con hojas",
          "llave_arbol_q4.revisar_sin_aceptar", ("log", "panel"),
          pide=("arbol_hojas", "arbol", "gdn_sk71", "gdn_suelta_sk71"),
          entorno=(("VLLM_Q4_ARBOL_HOJAS", "0,1"),), modos=("dflash",)),
    Llave("--arbol-espejo", "VLLM_Q4_ARBOL_ESPEJO", "arbol_espejo",
          "diagnostico: servir con VLLM_Q4_ARBOL_ESPEJO=1 (cada hoja de "
          "--arbol-hojas lleva el token del nodo de la cadena de su profundidad y se "
          "acepta en su lugar; prende --arbol-hojas): mismos hashes que la cadena y "
          "hojas aceptadas > 0",
          "llave_arbol_q4.revisar_espejo", ("log", "panel"),
          pide=("arbol_hojas", "arbol", "gdn_sk71", "gdn_suelta_sk71"),
          entorno=(("VLLM_Q4_ARBOL_HOJAS", "0,1"),), modos=("dflash",)),
    Llave("--diag-pares", "Q4_DIAG_HUELLAS_PARES", "diag_pares",
          "diagnostico: con --arbol-espejo, en cada punto por capa "
          "(entrada, ple, lect_att, qsa_ids, att, lect_moe, moe) cada hoja contra su "
          "nodo gemelo del mismo paso, en los pasos con hojas; linea "
          "[Q4 ARBOL PARES] con el primer punto distinto (prende --diag-huellas-capas)",
          "llave_rapidas_q4.revisar_diag_huellas_capas", ("log", "panel"),
          pide=("diag_huellas_capas", "diag_huellas"), modos=("dflash",)),
    Llave("--arbol-tiempos", "VLLM_Q4_ARBOL_TIEMPOS", "arbol_tiempos",
          "diagnostico: servir con VLLM_Q4_ARBOL_TIEMPOS=1 (tiempo de CPU y de la "
          "placa de cada tramo del runner del arbol, en pasos con hojas y de cadena "
          "(sin hojas: el muestreo y el borrador de la cadena), "
          "y el paso entero; linea [Q4 ARBOL TIEMPOS] cada 256 pasos con hojas; no "
          "sincroniza; prende --arbol)",
          "llave_arbol_q4.revisar_tiempos_carga", ("panel",),
          pide=("arbol", "gdn_sk71"), modos=("dflash",)),
    Llave("--moe-generico", "VLLM_Q4_MOE_GENERICO", "moe_generico",
          "servir con VLLM_Q4_MOE_GENERICO=1 (a sabiendas: un MoE que no va por el "
          "propio del Qwen4 va por el de vLLM, orden por atomicAdd, no determinista; "
          "sin esto la carga falla; no va con --candidata; DECISIONES fila 41)",
          "llave_determinismo_q4.revisar_moe_generico", ("log", "panel")),
    Llave("--triton-fijo", "VLLM_TRITON_FORCE_FIRST_CONFIG", "triton_fijo",
          "servir con VLLM_TRITON_FORCE_FIRST_CONFIG=1 (diagnostico, de vLLM: cada "
          "autotune de Triton toma su primera config valida, sin medir)",
          "llave_determinismo_q4.revisar_triton_fijo", ("log", "panel")),
    Llave("--volcado-capas", "VLLM_Q4_VOLCADO_CAPAS", "volcado_capas",
          "servir con VLLM_Q4_VOLCADO_CAPAS=DIR (diagnostico: por capa y etapa de "
          "cada prefill, el ultimo token y una huella de todas las filas; la fila "
          "volcado dice donde se separan las pasadas de prosa; DIR = "
          "datos/t/adj/SELLO_volcado)",
          "llave_determinismo_q4.revisar_volcado", ("log", "panel"),
          entorno=(("VLLM_Q4_VOLCADO_CAPAS", "{adjuntos}/{sello}_volcado"),),
          modos=("base",)),
    Llave("--volcado-decode", "VLLM_Q4_VOLCADO_DECODE", "volcado_decode",
          "servir con VLLM_Q4_VOLCADO_DECODE=DIR (diagnostico, con --kl --kl-decode: "
          "por capa, lo que leen la atencion y el MoE y la salida del MoE de los "
          "ultimos pasos de decode de 1 fila; dos corridas se comparan con la "
          "herramienta comparar_decode; los tiempos de la corrida no valen; DIR = "
          "datos/t/adj/SELLO_decode)",
          "volcado_decode_q4.revisar", ("log", "panel"),
          entorno=(("VLLM_Q4_VOLCADO_DECODE", "{adjuntos}/{sello}_decode"),),
          modos=("base",)),
    # Borrador vivo (docs/idiotsavant/qwen4/BORRADOR_VIVO.md, vllm/idiotsavant/vivo/):
    # fuera de CANDIDATA; las corridas de prueba escriben en datos/t/borrador_vivo/.
    Llave("--vivo", "VLLM_Q4_VIVO", "vivo",
          "servir con VLLM_Q4_VIVO=1 (borrador vivo: tramo por pedido, grupo de "
          "control, metricas vllm:q4_vivo_*, rutas /vivo/estado y /vivo/captura, "
          "registro de la corrida; no cambia la salida)",
          "llave_rapidas_q4.revisar_vivo", ("log", "panel"), modos=("dflash",)),
    Llave("--vivo-captura", "VLLM_Q4_VIVO_CAPTURA", "vivo_captura",
          "servir con VLLM_Q4_VIVO_CAPTURA=1 (captura de pasos del borrador desde el "
          "arranque, nivel 1; prende --vivo)",
          "llave_rapidas_q4.revisar_vivo", ("log", "panel"), pide=("vivo",),
          modos=("dflash",)),
    Llave("--vivo-sin-control", "VLLM_Q4_VIVO_CONTROL", "vivo_sin_control",
          "servir con VLLM_Q4_VIVO_CONTROL=0 (sin grupo de control: todos los "
          "pedidos en el grupo vivo; prende --vivo)",
          "llave_rapidas_q4.revisar_vivo", ("log", "panel"), pide=("vivo",),
          entorno=(("VLLM_Q4_VIVO_CONTROL", "0"),), modos=("dflash",)),
    Llave("--vivo-memoria", "VLLM_Q4_VIVO_MEMORIA_N", "vivo_memoria",
          "servir con VLLM_Q4_VIVO_MEMORIA_N=512 (memoria corta del borrador: lista "
          "de lo emitido por pedido y empujon beta en la cabeza antes de los 16 "
          "candidatos, por /vivo/memoria; con beta 0 no cambia la salida; prende "
          "--vivo)",
          "llave_rapidas_q4.revisar_vivo", ("log", "panel"), pide=("vivo",),
          entorno=(("VLLM_Q4_VIVO_MEMORIA_N", "512"),), modos=("dflash",)),
    Llave("--vivo-dir-prueba", "VLLM_Q4_VIVO_DIR", "vivo_dir_prueba",
          "servir con VLLM_Q4_VIVO_DIR=datos/t/borrador_vivo/pruebas (las corridas de "
          "una prueba aparte de las del engine; prende --vivo)",
          "llave_rapidas_q4.revisar_vivo", ("log", "panel"), pide=("vivo",),
          entorno=(("VLLM_Q4_VIVO_DIR", "{datos}/t/borrador_vivo/pruebas"),),
          modos=("dflash",)),
    Llave("--vivo-corrector-dir-prueba", "VLLM_Q4_VIVO_CORRECTOR_DIR",
          "vivo_corr_dir_prueba",
          "servir con VLLM_Q4_VIVO_CORRECTOR_DIR=datos/t/borrador_vivo/pruebas/"
          "corrector_vivo (la captura de la capa de una prueba aparte de la del "
          "engine; solo una ruta; prende --vivo)",
          "llave_rapidas_q4.revisar_vivo", ("log", "panel"), pide=("vivo",),
          entorno=(("VLLM_Q4_VIVO_CORRECTOR_DIR",
                    "{datos}/t/borrador_vivo/pruebas/corrector_vivo"),),
          modos=("dflash",)),
    Llave("--vivo-corrector", "VLLM_Q4_VIVO_CORRECTOR", "vivo_corrector",
          "servir con VLLM_Q4_VIVO_CORRECTOR=1 (capa correctora en vivo con su "
          "captura liviana, en la ranura 0: g = 0 hasta que el entrenador cargue "
          "una; prende --vivo, --vivo-memoria, --vivo-dir-prueba y "
          "--vivo-corrector-dir-prueba; con --arbol-forma, la captura del arbol y "
          "la fila 'vivo arbol' al final; DECISIONES 84)",
          "llave_rapidas_q4.revisar_vivo_corrector", ("log", "panel"),
          pide=("vivo", "vivo_memoria", "vivo_dir_prueba", "vivo_corr_dir_prueba"),
          modos=("dflash",)),
)


def destino(llave: Llave) -> str:
    return llave.opcion.lstrip("-").replace("-", "_")


def agregar(ap: argparse.ArgumentParser, con_borrador: bool = False) -> None:
    """Suma las opciones de las llaves y ``--tap-hc`` al parser; ``--borrador`` solo en
    las herramientas que lo sirven (``con_borrador``: pruebas_q4, perfil_q4,
    verif_exacta_q4); en las demas argparse lo rechaza."""
    for ll in LLAVES:
        ap.add_argument(ll.opcion, action="store_true", help=ll.ayuda)
    ap.add_argument("--modelo", metavar="DIR",
                    help="checkpoint a servir: pisa el de la llave (--a8: q4-w4r368) y el "
                    "de servir_q4.sh (q4-w4); suma +NOMBRE a la configuracion; no va "
                    "con mtpN")
    ap.add_argument("--candidata", action="store_true",
                    help="lo decidido (CANDIDATA, DECISIONES.md): sus llaves y su "
                    "checkpoint, y la fila receta con el servidor arriba")
    ap.add_argument("--candidata-sin", action="append", default=[], metavar="LLAVE",
                    help="con --candidata: deja apagada esa llave de la candidata "
                    "(su sufijo, p. ej. topk_sk), para medir la candidata con y sin "
                    "ella; la receta compara contra lo pedido")
    ap.add_argument("--llaves-candidata", action="store_true",
                    help="las llaves de la candidata sobre OTRO checkpoint "
                    "(--modelo, obligatorio): sin la fila receta, que compara "
                    "contra el checkpoint decidido (evaluacion de un LoRA)")
    ap.add_argument("--exigir-limpio", action="store_true",
                    help="con cambios sin commitear en el fork: MAL y no se corre")
    ap.add_argument("--tap-hc", choices=TAPS_HC,
                    help="solo dflash: el borrador con dflash_config.tap_hc=TAP, "
                    "armado en datos/t/q4-dflash2-TAP (el original no se toca)")
    if not con_borrador:
        return
    ap.add_argument("--borrador", metavar="DIR",
                    help="solo dflash: otro borrador (p. ej. uno reentrenado en "
                    "datos/t/q4-dflash2-v2-*) en vez de datos/q4-dflash2; con --tap-hc "
                    "se arma su copia con el tap; suma +borr_NOMBRE a la configuracion")


def candidata_para(modo: str | None) -> tuple[str, ...]:
    """Las llaves de la candidata que van con ``modo``: las de un solo modo (p. ej.
    --meta-sin-espera, solo con DFlash2) quedan fuera de los otros. Las de varios
    modos (--a8: base y dflash) quedan siempre: con mtpN, ``validar`` corta."""
    llaves = {ll.sufijo: ll for ll in LLAVES}
    return tuple(s for s in CANDIDATA["llaves"]
                 if len(llaves[s].modos) != 1 or modo in llaves[s].modos)


def aplicar_candidata(a: argparse.Namespace,
                      datos: pathlib.Path | None = None) -> None:
    """Con ``--candidata``: prende las llaves de CANDIDATA y, sin ``--modelo``, pone su
    checkpoint (``datos/<modelo>``). Con otro ``--modelo``, corta. Se llama justo
    despues de ``parse_args``; sin ``--candidata`` no cambia nada.

    ``--llaves-candidata``: solo las llaves, sobre el ``--modelo`` pedido (que es
    obligatorio); no va con ``--candidata``."""
    if getattr(a, "llaves_candidata", False):
        if getattr(a, "candidata", False):
            raise SystemExit("--llaves-candidata no va con --candidata")
        if not getattr(a, "modelo", None):
            raise SystemExit("--llaves-candidata pide --modelo (el checkpoint a "
                             "evaluar)")
        if getattr(a, "moe_generico", False):
            raise SystemExit("--llaves-candidata no va con --moe-generico")
        for sufijo in candidata_para(getattr(a, "modo", None)):
            ll = next(x for x in LLAVES if x.sufijo == sufijo)
            setattr(a, destino(ll), True)
        return
    sin = set(getattr(a, "candidata_sin", None) or ())
    if not getattr(a, "candidata", False):
        if sin:
            raise SystemExit("--candidata-sin va con --candidata")
        return
    if getattr(a, "moe_generico", False):
        raise SystemExit("--candidata no va con --moe-generico: el MoE de vLLM no es "
                         "determinista (DECISIONES fila 41)")
    propias = candidata_para(getattr(a, "modo", None))
    if sin - set(propias):
        raise SystemExit(f"--candidata-sin: {', '.join(sorted(sin - set(propias)))} "
                         "no es llave de la candidata en este modo")
    for sufijo in propias:
        if sufijo in sin:
            continue
        ll = next(x for x in LLAVES if x.sufijo == sufijo)
        setattr(a, destino(ll), True)
    import candado_gpu
    datos = datos or candado_gpu.datos()
    propio = datos / CANDIDATA["modelo"]
    if getattr(a, "modelo", None) and modelo_pedido(a, datos) != propio.resolve():
        raise SystemExit(f"--candidata sirve {propio}: no va con --modelo {a.modelo}")
    a.modelo = str(propio)


def esperadas(a: argparse.Namespace) -> set[str]:
    """Las variables que prenden las llaves pedidas (y las que estas piden): casi todas
    VLLM_Q4_*, alguna de diagnostico de vLLM (VLLM_TRITON_FORCE_FIRST_CONFIG)."""
    return {ll.variable for ll in prendidas(a)}


def valores_propios(a: argparse.Namespace,
                    datos: pathlib.Path | None = None) -> dict[str, str]:
    """{variable: valor} de las llaves pedidas que ponen su propia variable en otro
    valor que "1" (``entorno``; p. ej. VLLM_Q4_VOLCADO_CAPAS=DIR), formateado como en
    ``prender``: la receta exige ese valor exacto."""
    valores = {**vars(a), "datos": datos}
    return {var: valor.format(**valores) for ll in prendidas(a)
            for var, valor in ll.entorno if var == ll.variable}


def prendidas(a: argparse.Namespace) -> list[Llave]:
    """Las llaves pedidas y las que esas piden, en el orden de ``LLAVES``."""
    sufijos = {ll.sufijo for ll in LLAVES if getattr(a, destino(ll), False)}
    for ll in LLAVES:
        if ll.sufijo in sufijos:
            sufijos.update(ll.pide)
    return [ll for ll in LLAVES if ll.sufijo in sufijos]


def configuracion(a: argparse.Namespace) -> str:
    """Nombre de la configuracion: modo + llaves + tap (p. ej. base+hc_sk)."""
    nombre = a.modo + "".join(f"+{ll.sufijo}" for ll in prendidas(a))
    if getattr(a, "modelo", None):
        nombre += f"+{pathlib.Path(a.modelo).name}"
    if getattr(a, "borrador", None):
        nombre += f"+borr_{pathlib.Path(a.borrador).name}"
    return nombre + (f"+tap_{a.tap_hc}" if getattr(a, "tap_hc", None) else "")


def validar(a: argparse.Namespace, ya_arriba: bool,
            datos: pathlib.Path | None = None) -> None:
    """Las combinaciones de llaves, modo, tap y modelo que no se pueden servir: corta
    con SystemExit sin tocar el entorno. Las herramientas lo llaman justo despues de
    ``aplicar_candidata``, antes del panel y de la placa (``prender`` lo repite)."""
    sufijos = {ll.sufijo for ll in prendidas(a)}
    for ll in prendidas(a):
        if sufijos & set(ll.excluye):
            raise SystemExit(f"{ll.opcion} no va con "
                             f"{', '.join(sorted(sufijos & set(ll.excluye)))}")
        if ya_arriba:
            raise SystemExit(f"{ll.opcion} levanta el servidor: no va con --ya-arriba")
        if ll.modos and a.modo not in ll.modos:
            raise SystemExit(f"{ll.opcion} va solo con {', '.join(ll.modos)}")
        if ll.entorno and datos is None:
            raise SystemExit(f"{ll.opcion} necesita la carpeta datos")
    if getattr(a, "tap_hc", None) and (a.modo != "dflash" or ya_arriba):
        raise SystemExit("--tap-hc va solo con dflash y levanta el servidor")
    if getattr(a, "borrador", None):
        if a.modo != "dflash" or ya_arriba:
            raise SystemExit("--borrador va solo con dflash y levanta el servidor")
        b = pathlib.Path(a.borrador)
        if not (b / "config.json").is_file() or not (b / "model.safetensors").exists():
            raise SystemExit(f"--borrador {b}: faltan config.json o model.safetensors")
    ruta = modelo_pedido(a, datos)
    if ruta is not None:
        if ya_arriba:
            raise SystemExit("--modelo levanta el servidor: no va con --ya-arriba")
        if a.modo.startswith("mtp"):
            raise SystemExit("--modelo no va con mtpN: servir_q4.sh sirve q4-w4-mtp")
        if not (ruta / "config.json").is_file():
            raise SystemExit(f"--modelo {ruta}: no hay config.json")


def prender(a: argparse.Namespace, ya_arriba: bool,
            datos: pathlib.Path | None = None) -> None:
    """Pone en el entorno las variables de las llaves pedidas (las hereda vLLM)."""
    import string

    validar(a, ya_arriba, datos)
    valores = {**vars(a), "datos": datos}
    for ll in prendidas(a):
        os.environ[ll.variable] = "1"
        for var, valor in ll.entorno:
            for _, campo, _, _ in string.Formatter().parse(valor):
                if campo and valores.get(campo) is None:
                    raise SystemExit(f"{ll.opcion} necesita {campo} (para {var})")
            os.environ[var] = valor.format(**valores)
    ruta = modelo_pedido(a, datos)
    if ruta is not None:
        os.environ["MODELO"] = str(ruta)


def config_servido(datos: pathlib.Path,
                   modelo: pathlib.Path | str | None = None) -> dict:
    """``text_config`` del checkpoint que se sirve: ``modelo`` (la carpeta de
    ``--modelo``; con ``--candidata``, la de CANDIDATA) o, sin el, el de la
    candidata. Sin ruta fija a un checkpoint viejo (q4-w4 y q4-fp8 se borraron el
    08-12). Lo que leen las revisiones (layer_types, ple_layer_ids, mlp_only_layers)
    es del tronco, igual en todos los checkpoints del Qwen4."""
    import json

    carpeta = pathlib.Path(modelo) if modelo else datos / CANDIDATA["modelo"]
    cfg = json.loads((carpeta / "config.json").read_text())
    return cfg.get("text_config", cfg)


def modelo_pedido(a: argparse.Namespace,
                  datos: pathlib.Path | None = None) -> pathlib.Path | None:
    """La carpeta de ``--modelo`` como ruta absoluta, o None sin ``--modelo``. Un
    nombre sin barra (``--modelo q4-w4r368``) es una carpeta de datos
    (candado_gpu.datos()), no del directorio de trabajo."""
    m = getattr(a, "modelo", None)
    if not m:
        return None
    if "/" not in m:
        if datos is None:
            import candado_gpu
            datos = candado_gpu.datos()
        return (datos / m).resolve()
    return pathlib.Path(m).resolve()


def revisar(a: argparse.Namespace, funciones: dict, log: pathlib.Path, panel,
            datos: pathlib.Path, propias: dict[str, str] | None = None) -> None:
    """Corre la revision de cada llave prendida (funciones de pruebas_q4.py).
    ``propias``: {variable: valor} de diagnostico que la herramienta pone sola en ese
    arranque (no es una llave; p. ej. verif_exacta_q4 con VLLM_Q4_VERIF_VOLCAR): para
    la receta cuentan como pedidas, solo con ese valor exacto; lo demas, como siempre."""
    valores = {"log": log, "panel": panel, "datos": datos, "modo": a.modo,
               "modelo": modelo_pedido(a)}
    for ll in prendidas(a):
        if "." in ll.revisar:
            modulo, nombre = ll.revisar.rsplit(".", 1)
            funcion = getattr(importlib.import_module(modulo), nombre)
        else:
            funcion = funciones[ll.revisar]
        funcion(*(valores[k] for k in ll.args))
    if getattr(a, "candidata", False):
        import receta_q4

        propias = propias or {}
        receta_q4.revisar(log, panel, datos, dict(os.environ), CANDIDATA,
                          esperadas(a) | set(propias),
                          valores_propios(a, datos) | propias)


def ram_libre_gib(meminfo: pathlib.Path = pathlib.Path("/proc/meminfo")) -> float:
    for linea in meminfo.read_text().splitlines():
        if linea.startswith("MemAvailable:"):
            return int(linea.split()[1]) / 1024 ** 2
    raise SystemExit(f"sin MemAvailable en {meminfo}")


def ram_minima(entorno: dict | None = None) -> tuple[float, str]:
    """(GiB libres que pide el arranque, por que): sin RAM fijada para la tabla PLE
    (``VLLM_Q4_PLE_VRAM`` o ``VLLM_Q4_PLE_DISCO`` en el entorno, que ``prender``
    pone antes) basta ``RAM_MINIMA_SIN_TABLA_GIB``."""
    entorno = os.environ if entorno is None else entorno
    for var, donde in (("VLLM_Q4_PLE_VRAM", "en la placa"),
                       ("VLLM_Q4_PLE_DISCO", "en disco")):
        if entorno.get(var) == "1":
            return RAM_MINIMA_SIN_TABLA_GIB, f"la tabla PLE {donde}, no fija RAM"
    return RAM_MINIMA_GIB, "la tabla PLE fija ~19 GB"


def revisar_ram(panel, minimo: float | None = None,
                meminfo: pathlib.Path = pathlib.Path("/proc/meminfo")) -> float:
    """Fila ``RAM host``: libre al empezar; corta si no llega a ``minimo`` (sin
    ``minimo``, el de ``ram_minima``)."""
    libre = ram_libre_gib(meminfo)
    motivo = "pedido"
    if minimo is None:
        minimo, motivo = ram_minima()
    ok = libre >= minimo
    panel.anotar(f"RAM host     {'ok ' if ok else 'MAL'} {libre:.1f} GiB libres "
                 f"(min {minimo:.0f}: {motivo})")
    if not ok:
        raise SystemExit(f"RAM del host: {libre:.1f} GiB libres, se piden "
                         f"{minimo:.0f}; no se arranca el servidor")
    return libre


def estado_codigo(raiz: pathlib.Path = RAIZ_FORK) -> dict:
    """Commit corto de HEAD y archivos seguidos con cambios sin commitear del fork."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(raiz), *args], capture_output=True,
                              text=True, check=True).stdout

    cambios = [ln[3:] for ln in git("status", "--porcelain",
                                    "--untracked-files=no").splitlines() if ln.strip()]
    return {"commit": git("rev-parse", "--short", "HEAD").strip(),
            "sucio": int(bool(cambios)), "cambios": cambios}


def revisar_vllm(panel, raiz: pathlib.Path = RAIZ_FORK) -> pathlib.Path:
    """Fila ``vllm``: de donde se importo vllm; MAL y corta si no es el arbol desde el
    que se lanzo la herramienta (el .venv instala el arbol principal: desde un
    worktree, la herramienta tiene que poner su raiz primera en sys.path)."""
    import vllm

    ruta = pathlib.Path(vllm.__file__).resolve()
    ok = ruta.is_relative_to((raiz / "vllm").resolve())
    panel.anotar(f"vllm         {'ok ' if ok else 'MAL'} {ruta.parent} (lanzado desde "
                 f"{raiz})")
    if not ok:
        raise SystemExit(f"vllm de {ruta.parent}, no del arbol {raiz}: no se mide")
    return ruta


SERVIDOR_VLLM = re.compile(r"^servir_q4: vllm de (\S+) \(lanzado desde (\S+)\)",
                           re.M)


def revisar_vllm_servidor(log: pathlib.Path, panel,
                          raiz: pathlib.Path = RAIZ_FORK) -> None:
    """Fila ``vllm serv``: el vllm que importo el servidor (la linea que escribe
    servir_q4.sh antes de levantarlo) es el del arbol desde el que se lanzo; MAL y
    corta si es de otro o si falta la linea."""
    m = SERVIDOR_VLLM.search(log.read_text(errors="replace"))
    ruta = pathlib.Path(m.group(1)).resolve() if m else None
    ok = ruta is not None and ruta == (raiz / "vllm").resolve()
    panel.anotar(f"vllm serv    {'ok ' if ok else 'MAL'} "
                 f"{ruta if m else 'sin la linea de servir_q4.sh'} (lanzado desde "
                 f"{raiz})")
    if not ok:
        raise SystemExit(f"el servidor no cargo el vllm del arbol {raiz}: ver {log}")


def revisar_codigo(panel, exigir: bool, raiz: pathlib.Path = RAIZ_FORK) -> dict:
    """Fila ``codigo``: ok con el arbol limpio, AVISO con cambios sin commitear (una
    medida asi cuenta como no medida); con ``exigir``, MAL y corta."""
    c = estado_codigo(raiz)
    if not c["sucio"]:
        panel.anotar(f"codigo       ok  commit {c['commit']} arbol limpio")
        return c
    archivos = " ".join(c["cambios"][:8]) + (" ..." if len(c["cambios"]) > 8 else "")
    marca = "MAL" if exigir else "AVISO"
    panel.anotar(f"codigo       {marca} commit {c['commit']} con cambios sin "
                 f"commitear: {archivos}")
    if exigir:
        panel.cerrar()
        raise SystemExit(f"--exigir-limpio: {len(c['cambios'])} archivos con cambios "
                         "sin commitear en el fork")
    return c


def agregar_fila(registro: pathlib.Path, columnas: list[str], fila: dict) -> None:
    """Agrega una fila a un TSV de resultados. Si la cabecera del archivo es un prefijo
    de ``columnas`` (columnas nuevas al final) se cambia solo la cabecera; las filas
    viejas no se tocan y quedan cortas. Si la cabecera del archivo tiene mas columnas
    (otro script mas nuevo) se escribe con las de ella."""
    cabecera = "\t".join(columnas)
    viejo = registro.read_text() if registro.exists() else ""
    primera, _, resto = viejo.partition("\n")
    if not viejo:
        registro.write_text(cabecera + "\n")
    elif primera != cabecera and cabecera.startswith(primera):
        tmp = registro.with_name(f".{registro.name}.tmp")
        tmp.write_text(cabecera + "\n" + resto)
        os.replace(tmp, registro)
    elif primera != cabecera and primera.startswith(cabecera):
        columnas = primera.split("\t")
    with registro.open("a") as f:
        f.write("\t".join(str(fila.get(c, "")) for c in columnas) + "\n")


def leer_filas(registro: pathlib.Path) -> list[dict]:
    """Filas de un TSV de resultados como dict; las cortas (de antes de una columna
    nueva, o de una corrida vieja que escribio despues del cambio) van con ''."""
    lineas = registro.read_text().splitlines()
    if not lineas:
        return []
    columnas = lineas[0].split("\t")
    filas = []
    for ln in lineas[1:]:
        if not ln.strip():
            continue
        campos = ln.split("\t")
        campos += [""] * (len(columnas) - len(campos))
        filas.append(dict(zip(columnas, campos)))
    return filas
