"""Sirve la candidata sin el panel: el engine del orquestador (contenedor) la levanta asi.

    servir_candidata_q4.py [MODO] [--imprimir] [-- ARGUMENTOS DE vllm serve]

Mismas llaves, checkpoint y borrador que ``pruebas_q4.py dflash --candidata --tap-hc
attn_in_next``, por las mismas funciones (``llaves_q4.aplicar_candidata``/``prender`` y
``pruebas_q4.borrador_pedido``), y al final ``exec servir_q4.sh MODO ARGUMENTOS``: no
hay una segunda lista de opciones. MODO: ``dflash`` (por defecto) o ``base``.

Punteros por entorno (el script del RSI los cambia sin tocar el compose):
  Q4_MODELO    checkpoint a servir en vez del de la candidata (las llaves no cambian).
  Q4_BORRADOR  borrador DFlash2 en vez de datos/q4-dflash2 (con el tap se arma su copia
               en datos/t; dentro del contenedor datos es de solo lectura: armarla antes).
  Q4_TAP_HC    tap del borrador (por defecto attn_in_next; vacio = el de su config).
Con ``<checkpoint>/cabeza`` (la disposicion del repo HF, repo_hf_q4.py) pone
VLLM_Q4_LM_HEAD_INT8_DIR ahi; TOKENIZADOR pasa tal cual a servir_q4.sh.

``--imprimir``: escribe las variables y el comando y no levanta nada (en el host, por
``lanzar_q4.py herramienta servir_candidata --fondo -- --imprimir``). Sin
``--imprimir`` levanta el servidor solo con SIN_VENV=1 (el contenedor): en el host la
candidata se sirve por el panel.
"""

import argparse
import os
import pathlib
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import candado_gpu  # noqa: E402
import llaves_q4  # noqa: E402

PROPIAS = ("MODELO", "BORRADOR", "BORRADOR_MUESTREO", "PREFIJO", "AGENTE", "PUERTO",
           "SIN_VENV", "DATOS", "TOKENIZADOR")


def main() -> None:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        corte = argv.index("--")
        argv, extra = argv[:corte], argv[corte + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", nargs="?", default="dflash", choices=("dflash", "base"))
    ap.add_argument("--imprimir", action="store_true")
    llaves_q4.agregar(ap, con_borrador=True)
    a = ap.parse_args(argv)
    a.candidata = True
    datos = (pathlib.Path(os.environ["DATOS"]) if os.environ.get("DATOS")
             else candado_gpu.datos())
    llaves_q4.aplicar_candidata(a, datos)
    if os.environ.get("Q4_MODELO"):
        a.modelo = os.environ["Q4_MODELO"]
    if a.modo == "dflash":
        a.tap_hc = a.tap_hc or os.environ.get("Q4_TAP_HC", "attn_in_next") or None
        a.borrador = a.borrador or os.environ.get("Q4_BORRADOR") or None
    llaves_q4.prender(a, False, datos)
    # Disposicion del repo HF (repo_hf_q4.py): la cabeza int8rg en <modelo>/cabeza.
    cabeza = pathlib.Path(a.modelo) / "cabeza"
    if cabeza.is_dir() and not os.environ.get("VLLM_Q4_LM_HEAD_INT8_DIR"):
        os.environ["VLLM_Q4_LM_HEAD_INT8_DIR"] = str(cabeza)
    if a.modo == "dflash":
        import pruebas_q4
        borrador = pruebas_q4.borrador_pedido(a, datos)
        if borrador is not None:
            os.environ["BORRADOR"] = str(borrador)
    guion = AQUI / "servir_q4.sh"
    if a.imprimir:
        for var in sorted(os.environ):
            if var.startswith("VLLM_Q4_") or var in PROPIAS:
                print(f"{var}={os.environ[var]}")
        print("configuracion " + llaves_q4.configuracion(a))
        print(" ".join([str(guion), a.modo, *extra]))
        return
    if os.environ.get("SIN_VENV") != "1":
        raise SystemExit("fuera del contenedor (SIN_VENV=1) la candidata se sirve por el "
                         "panel (pruebas_q4.py, con el candado); aca solo --imprimir")
    os.execv(str(guion), [str(guion), a.modo, *extra])


if __name__ == "__main__":
    main()
