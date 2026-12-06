# Looped-Qwen4-35B-A3B en sm86

Trabajo para llevar las técnicas de idiotSavant (rotación, GPTQ int4, activaciones int8,
KV int8, kernels PTX) a `sliderforthewin/Looped-Qwen4-35B-A3B` y servirlo con este fork en
2× RTX 3090.

- [ESTADO.md](ESTADO.md): **leer primero**. Decisiones tomadas, qué hay y qué no, qué
  hacer ahora y las reglas del trabajo.
- [PRUEBAS_GPU.md](PRUEBAS_GPU.md): orden de pruebas en la máquina con GPU, con sus
  comandos.
- [ANALISIS.md](ANALISIS.md): arquitectura, qué se traslada y qué no, diseño de la
  rotación, presupuestos de memoria, bytes y disco, qué kernels fundir y pasar a PTX, y
  el borrador DFlash2 (§12).
- [PLAN.md](PLAN.md): fases, entregables, puertas de decisión y comandos del primer día.
  La fase 5 es el borrador DFlash2: hacer andar el ejemplo de RadixArk y armar el
  nuestro.
- `tools/idiotsavant/qwen4_looped/verificar_rotacion.py`: chequeo en CPU de que la
  rotación va en la entrada de la subcapa y no en el residuo.

- `tools/idiotsavant/ptx_sin_fp.py`: audita el PTX y el SASS de cada kernel y falla si
  hay punto flotante fuera de lo que el fuente declara.

Estado: herramientas, simulador, cuantizador y varios kernels escritos y probados en
CPU. Nada se midió en GPU ni con los pesos reales.
