# SPDX-License-Identifier: Apache-2.0
"""Borrador vivo del Qwen4 (DFlash2 que se mide y se captura en el servidor).

Contrato: ``docs/idiotsavant/qwen4/BORRADOR_VIVO.md``. Todo apagado sin
``VLLM_Q4_VIVO=1``: ningun modulo de aca agrega operaciones al camino de siempre ni a
los grafos CUDA. A1 (este paquete) solo observa: tramo por pedido, grupo de control,
captura de pasos, registro de la corrida, metricas y rutas de lectura y de captura.
"""
