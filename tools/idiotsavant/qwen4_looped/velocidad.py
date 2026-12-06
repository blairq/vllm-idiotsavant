"""Velocidad del Qwen4 servido con el fork: pp y tg, en prosa y en codigo.

Un mismo documento de diseno de un RPG chico (~1.500 tokens de prompt) con dos
pedidos al final: un relato en prosa y el juego entero en Python. Cada pedido corre
solo, ``--corridas`` veces, sin cache de prefijos (para que cada corrida haga el
prefill entero), y el motor atiende un pedido por vez (``max_num_seqs=1``). Los
tiempos salen de las marcas del motor de cada pedido:

- pp = tokens del prompt / (primer token - agendado)
- tg = (tokens generados - 1) / (ultimo token - primer token)

Antes de medir hace una pasada de calentamiento que no se cuenta. Separa el
razonamiento de la respuesta por el token ``</think>`` (el texto detokenizado lo
esconde) y cuenta los dos; de la respuesta de codigo extrae el bloque ``python`` y
mira si compila. Guarda los textos y un ``velocidad.json`` en ``--salida``.

La tabla PLE (19 GiB en FP8) va en RAM fijada y se lee por UVA (``ple_en_ram``), para
dejar la VRAM a la KV; ``--ple-vram`` la deja en las placas. ``--mtp N`` especula con
la cabeza MTP del checkpoint, N tokens por paso (el checkpoint tiene que traerla).

    python tools/idiotsavant/qwen4_looped/velocidad.py \\
        --modelo datos/q4-w4 --tokenizer datos/q4-tok-oficial --salida datos/t/velocidad
"""

import argparse
import json
import pathlib
import re
import statistics
import time

FIN_RAZONAMIENTO = 248069

DOCUMENTO = """\
# Las Brasas de Velmora — documento de diseño

## Premisa

Velmora es un pueblo minero construido sobre una grieta que respira calor. Hace cuarenta
años la Compañía del Hierro Gris selló las galerías profundas después de que una
cuadrilla entera desapareció en el nivel siete. Ahora las brasas del fondo volvieron a
encenderse: de noche, los pozos ventilan un humo naranja y los perros del pueblo no
paran de ladrar. El jugador es Ilse Carrán, hija de una de las mineras desaparecidas,
que vuelve al pueblo con una lámpara de aceite, una pica vieja y la libreta de su madre.

## Tono

Melancólico pero no desesperado. El pueblo está cansado, no muerto: hay un almacén que
fía, una cantina donde todavía se canta los viernes y un cura que sabe más de geología
que de teología. El peligro es real, pero el juego premia la curiosidad y la paciencia
más que la fuerza.

## Personajes

- **Ilse Carrán** (jugadora): 28 años, cartógrafa. Empieza con 30 puntos de vida, 6 de
  ataque, 3 de defensa y 2 de suerte. Sabe leer los mapas viejos de la Compañía.
- **Tobías Lenz**: dueño del almacén. Vende vendas (curan 8), aceite para la lámpara y
  una pica reforzada (+3 de ataque) por 40 monedas. Le debe un favor a la madre de Ilse.
- **La hermana Odila**: monja y ex ingeniera de minas. Si Ilse le lleva tres muestras de
  mineral distintas, le explica qué hay en el nivel siete y le da un amuleto de cuarzo
  (+2 de defensa).
- **Ramiro "el Sordo"**: único sobreviviente de la cuadrilla. No habla; dibuja. Si Ilse
  le muestra la libreta, dibuja el camino a la cámara sellada.
- **El Capataz de Ceniza**: lo que quedó del capataz de la cuadrilla. Jefe final, en el
  nivel siete. 60 puntos de vida, 11 de ataque, 5 de defensa. Cada tres turnos respira
  brasas: 6 de daño que ignora la defensa, salvo que la lámpara esté apagada ese turno.

## Mapa

El juego tiene cinco lugares conectados así:

1. **Plaza de Velmora** → almacén, capilla, boca de la mina.
2. **Almacén de Lenz** → plaza.
3. **Capilla** → plaza.
4. **Galerías altas (niveles 1 a 3)** → boca de la mina, galerías bajas.
5. **Galerías bajas (niveles 4 a 7)** → galerías altas; la cámara sellada del nivel 7
   solo se abre con el dibujo de Ramiro.

Ramiro está en la plaza, sentado al lado del pozo seco.

## Enemigos

| Enemigo | Dónde | Vida | Ataque | Defensa | Monedas | Suelta |
| --- | --- | --- | --- | --- | --- | --- |
| Rata de hollín | galerías altas | 8 | 3 | 0 | 2 | — |
| Murciélago de brasa | galerías altas | 10 | 4 | 1 | 3 | muestra de azufre |
| Minero hueco | galerías bajas | 18 | 6 | 2 | 6 | muestra de pirita |
| Escarabajo de magma | galerías bajas | 22 | 7 | 4 | 8 | muestra de obsidiana |

En cada paso por una galería hay 60 % de probabilidad de encuentro. En las altas salen
ratas y murciélagos con la misma probabilidad; en las bajas, mineros huecos y
escarabajos.

## Combate

Por turnos. En su turno Ilse elige: atacar, usar una venda, apagar o encender la
lámpara, o huir.

- **Atacar**: daño = ataque + un dado de 1 a 4 − defensa del enemigo, mínimo 1. Con
  probabilidad igual a suerte × 5 %, el golpe es crítico y hace el doble.
- **Venda**: cura 8 sin pasar de la vida máxima. Gasta el turno.
- **Lámpara**: apagarla hace que los enemigos tengan 30 % de errar, pero Ilse también
  pega con −2. Encenderla de nuevo gasta el turno.
- **Huir**: 50 % de éxito; no se puede huir del Capataz.

El enemigo ataca con la misma fórmula. Si Ilse llega a 0, el juego termina con un
epílogo corto que dice hasta qué nivel llegó.

## Progresión

Cada enemigo da experiencia igual a su vida inicial. Cada 30 de experiencia Ilse sube de
nivel: +5 de vida máxima, +1 de ataque y se cura entera. El nivel máximo es 5.

## Objetivo y finales

Para ganar hay que juntar las tres muestras (azufre, pirita y obsidiana), llevarlas a la
hermana Odila, mostrarle la libreta a Ramiro y vencer al Capataz en la cámara sellada.

- **Final bueno**: si Ilse le habló a Ramiro antes de bajar, al vencer al Capataz
  encuentra la placa de identificación de su madre y una carta. El pueblo vuelve a
  cantar.
- **Final amargo**: si no le habló, vence igual, pero la cámara se derrumba y no
  recupera nada.

## Interfaz

Texto en la terminal, en castellano. Cada pantalla muestra el lugar, la vida, las
monedas, el nivel y las opciones numeradas. Los diálogos son cortos, de dos o tres
líneas, y cada personaje tiene una muletilla propia. Nada de colores ni dependencias
fuera de la biblioteca estándar. Tiene que poder jugarse entero en 15 o 20 minutos.
"""

PEDIDOS = {
    "prosa": (
        "Con este documento, escribí en prosa el prólogo del juego: la noche en que "
        "Ilse vuelve a Velmora, desde que baja del tren hasta que ve el humo naranja "
        "salir de la boca de la mina. Unas 700 palabras, en castellano rioplatense, "
        "con los personajes y el tono del documento. Solo el relato, sin títulos ni "
        "notas."
    ),
    "codigo": (
        "Implementá el juego completo que describe este documento, en un solo archivo"
        " de Python 3 que se juegue en la terminal: mapa, personajes con sus "
        "diálogos, tienda, enemigos, combate con la lámpara, experiencia y niveles, "
        "el Capataz y los dos finales. Respetá los números del documento. Usá solo la"
        " biblioteca estándar. Devolvé únicamente el código en un bloque ```python."
    ),
}


def prompt_ids(tk, pedido: str) -> list[int]:
    ids = tk.apply_chat_template(
        [{"role": "user", "content": DOCUMENTO + "\n---\n\n" + pedido}],
        add_generation_prompt=True,
        tokenize=True,
        reasoning_effort="low",
    )
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def compila(texto: str) -> bool | None:
    bloques = re.findall(r"```python\n(.*?)```", texto, re.S)
    if not bloques:
        return None
    try:
        compile(max(bloques, key=len), "juego.py", "exec")
        return True
    except SyntaxError:
        return False


def medir(llm, sp, ids, tk) -> dict:
    out = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
    m, o = out.metrics, out.outputs[0]
    gen = list(o.token_ids)
    n = len(gen)
    corte = gen.index(FIN_RAZONAMIENTO) + 1 if FIN_RAZONAMIENTO in gen else n
    pp_s = m.first_token_ts - m.scheduled_ts
    tg_s = m.last_token_ts - m.first_token_ts
    return {
        "prompt": len(ids),
        "generados": n,
        "razonamiento": corte,
        "respuesta": n - corte,
        "fin": o.finish_reason,
        "pp_s": pp_s,
        "tg_s": tg_s,
        "pp_tok_s": len(ids) / pp_s,
        "tg_tok_s": (n - 1) / tg_s if n > 1 else None,
        "texto": tk.decode(gen[:corte]) + "\n\n=====\n\n" + tk.decode(gen[corte:]),
        "texto_respuesta": tk.decode(gen[corte:], skip_special_tokens=True),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--corridas", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--largo", type=int, default=131072, help="max_model_len")
    ap.add_argument("--lote", type=int, default=2048, help="max_num_batched_tokens")
    ap.add_argument("--memoria", type=float, default=0.96)
    ap.add_argument("--eager", action="store_true", help="sin CUDA graphs ni compilar")
    ap.add_argument("--ple-vram", action="store_true", help="tabla PLE en las placas")
    ap.add_argument("--mtp", type=int, default=0, help="tokens por paso del MTP")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from vllm import LLM, SamplingParams

    salida = pathlib.Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    tk = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    t0 = time.time()
    llm = LLM(
        model=a.modelo,
        tokenizer=a.tokenizer,
        trust_remote_code=True,
        tensor_parallel_size=a.tp,
        max_model_len=a.largo,
        max_num_batched_tokens=a.lote,
        max_num_seqs=1,
        gpu_memory_utilization=a.memoria,
        enforce_eager=a.eager,
        enable_prefix_caching=False,
        disable_log_stats=False,
        hf_overrides={"text_config": {"ple_en_ram": not a.ple_vram}},
        speculative_config=(
            {"method": "mtp", "num_speculative_tokens": a.mtp} if a.mtp else None
        ),
    )
    carga = time.time() - t0
    sp = SamplingParams(
        max_tokens=a.max_tokens, temperature=0, stop_token_ids=[248044, 248046]
    )
    ids = {k: prompt_ids(tk, v) for k, v in PEDIDOS.items()}
    medir(llm, SamplingParams(max_tokens=32, temperature=0), ids["prosa"], tk)

    filas = []
    for i in range(a.corridas):
        for tipo in PEDIDOS:
            r = medir(llm, sp, ids[tipo], tk)
            r.update(tipo=tipo, corrida=i + 1)
            if tipo == "codigo":
                r["compila"] = compila(r["texto_respuesta"])
            del r["texto_respuesta"]
            (salida / f"{tipo}_{i + 1}.md").write_text(r.pop("texto"))
            filas.append(r)
            print(
                f"{tipo:6s} #{r['corrida']}  prompt {r['prompt']:5d}  "
                f"pp {r['pp_tok_s']:8.1f} tok/s  "
                f"gen {r['generados']:5d} = {r['razonamiento']} razon. + "
                f"{r['respuesta']} resp. ({r['fin']})  tg {r['tg_tok_s']:6.1f} tok/s"
                + (f"  compila {r['compila']}" if tipo == "codigo" else ""),
                flush=True,
            )

    resumen = {}
    for tipo in PEDIDOS:
        fs = [f for f in filas if f["tipo"] == tipo]
        resumen[tipo] = {
            k: statistics.median(f[k] for f in fs) for k in ("pp_tok_s", "tg_tok_s")
        }
        print(
            f"MEDIANA {tipo:6s}  pp {resumen[tipo]['pp_tok_s']:8.1f} tok/s  "
            f"tg {resumen[tipo]['tg_tok_s']:6.1f} tok/s",
            flush=True,
        )
    config = {k: v for k, v in vars(a).items()}
    (salida / "velocidad.json").write_text(
        json.dumps(
            {"config": config, "carga_s": carga, "corridas": filas, "mediana": resumen},
            indent=1,
            ensure_ascii=False,
        )
    )
    print(f"CARGA {carga:.0f}s  -> {salida}/velocidad.json", flush=True)


if __name__ == "__main__":
    main()
