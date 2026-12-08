"""Fila ``llave A8`` de pruebas_q4.py: VLLM_Q4_A8 llego entero al servidor.

Con el servidor arriba, lee su registro y comprueba, EN LOS DOS RANGOS de TP:

* que el modelo servido es el checkpoint rotado (``datos/q4-w4r368``, u otro con
  ``--modelo``; el que nombra la linea de argumentos de vLLM) y que su
  ``residual_rotation`` se valido (linea
  ``[Q4 A8] rango R: checkpoint entrada_q4 ...`` de vllm/idiotsavant/a8_q4.py);
* cuantas lineales de cada familia tomaron el int8 rotado, contra ``layer_types``
  del config de q4-w4r: in_proj_qkvz, in_proj_ba y out_proj una por capa GDN;
  qkv_proj, index_qk_proj y o_proj una por capa QSA; un MoE por capa;
* que el int8 rotado CORRIO: la primera entrada por SK-42bf y el primer MoE A8 (el
  perfilado de memoria, antes de capturar los grafos);
* cuantos pares de lineales quedaron sin escala unificada (y por eso sin juntar con
  ``--gemm-juntas``): se informa, no es MAL.

Esta en su propio archivo porque pruebas_q4.py y servir_q4.sh se estan rehaciendo
(llaves_q4.py); el enganche son dos lineas, descritas en ESTADO.md ("W4A8").
"""

import json
import pathlib
import re

import registro_servidor

TP = 2
MODELO = "q4-w4r368"
FAMILIAS = (
    "in_proj_qkvz",
    "in_proj_ba",
    "qkv_proj",
    "index_qk_proj",
    "o_proj",
    "out_proj",
    "moe",
)
_VALIDADO = re.compile(
    r"\[Q4 A8\] rango (\d+): checkpoint entrada_q4 v\d+ validado .*?; int8 rotado en "
    r"((?:\w+=\d+ ?)+); escalas unificadas, cambio maximo \S+; sin unificar: (\d+)"
)
_PRIMERA = re.compile(r"\[Q4 A8\] rango (\d+): primera entrada int8 rotada")
_MOE = re.compile(r"\[Q4 A8\] rango (\d+): primer MoE A8")


def esperado(cfg: dict) -> dict[str, int]:
    """Lineales por familia que tienen que tomar el int8 rotado, por rango."""
    cfg = cfg.get("text_config", cfg)
    tipos = cfg["layer_types"]
    gdn = sum(t == "linear_attention" for t in tipos)
    qsa = sum(t == "full_attention" for t in tipos)
    solo_mlp = set(cfg.get("mlp_only_layers") or [])
    paso = cfg.get("decoder_sparse_step") or 1
    moe = sum(1 for i in range(len(tipos)) if i not in solo_mlp and (i + 1) % paso == 0)
    return {
        "in_proj_qkvz": gdn,
        "in_proj_ba": gdn,
        "out_proj": gdn,
        "qkv_proj": qsa,
        "index_qk_proj": qsa,
        "o_proj": qsa,
        "moe": moe,
    }


def leer(texto: str, modelo: str = MODELO) -> dict:
    """Lo que el registro dice por rango: cuentas, pares sin unificar y si corrio."""
    rangos: dict = {}
    for r, cuentas, sueltas in _VALIDADO.findall(texto):
        rangos[int(r)] = {
            "cuentas": {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", cuentas)},
            "sueltas": int(sueltas),
        }
    corrio = {int(r) for r in _PRIMERA.findall(texto)}
    moe = {int(r) for r in _MOE.findall(texto)}
    modelo = (
        re.search(r"non-default args: \{'model_tag': '[^']*/" + re.escape(modelo)
                  + "'", texto)
        is not None
    )
    return {"rangos": rangos, "corrio": corrio, "moe": moe, "modelo": modelo}


def revisar(texto: str, cfg: dict, modelo: str = MODELO) -> tuple[bool, str]:
    """(ok, fila del panel) para el registro del servidor y el config del checkpoint
    ``modelo`` (nombre de su carpeta; por defecto q4-w4r368)."""
    esp = esperado(cfg)
    d = leer(texto, modelo)
    todos = set(range(TP))
    bien = [r for r, v in d["rangos"].items() if v["cuentas"] == esp]
    ok = (
        d["modelo"]
        and set(bien) == todos
        and set(d["rangos"]) == todos
        and d["corrio"] == todos
        and d["moe"] == todos
        and "[Q4 A8] VLLM_Q4_A8=1 pero" not in texto
    )
    cuentas = d["rangos"].get(0, {}).get("cuentas", {})
    sueltas = [d["rangos"].get(r, {}).get("sueltas", "?") for r in sorted(todos)]
    fila = (
        f"llave A8     {'ok ' if ok else 'MAL'} VLLM_Q4_A8=1: {modelo} "
        f"{'servido' if d['modelo'] else 'NO servido'}, validado en "
        f"{len(d['rangos'])} de {TP} rangos, familias bien en {len(bien)} "
        f"(rango 0: {' '.join(f'{k}={cuentas.get(k, 0)}/{esp[k]}' for k in FAMILIAS)})"
        f", int8 corrio en {len(d['corrio'])} y MoE A8 en {len(d['moe'])} rangos,"
        f" pares sin unificar {sueltas}"
    )
    return ok, fila


def revisar_a8(log: pathlib.Path, panel, datos: pathlib.Path, modo: str,
               modelo: pathlib.Path | None = None) -> None:
    """Con la firma de las revisiones de pruebas_q4.py: anota la fila y corta si MAL.
    ``modelo``: la carpeta de --modelo (None: datos/q4-w4r368)."""
    ruta = modelo or datos / MODELO
    cfg = json.loads((ruta / "config.json").read_text())
    ok, fila = revisar(registro_servidor.leer(log), cfg, ruta.name)
    panel.anotar(fila)
    if not ok:
        raise SystemExit(f"VLLM_Q4_A8=1 no llego entero al modelo: ver {log}")
