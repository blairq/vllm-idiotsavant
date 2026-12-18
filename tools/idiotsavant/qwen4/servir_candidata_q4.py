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
  Q4_SIN       opciones de la candidata a apagar, por sufijo y con coma (p. ej.
               ple_vram: la tabla de n-gramas int4g32m vuelve a la RAM fijada); corta
               si otra que queda la pide.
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
           "SIN_VENV", "DATOS", "TOKENIZADOR", "MAX_LEN")


def quitar(a: argparse.Namespace, sin: str) -> list[str]:
    """Apaga las opciones de la candidata nombradas en ``sin`` (sufijos de LLAVES
    separados por coma). Corta si alguna no es de la candidata o si otra que queda
    prendida la pide (``pide``): las dependencias las resuelve llaves_q4."""
    pedidas = [s.strip() for s in sin.split(",") if s.strip()]
    llaves = {ll.sufijo: ll for ll in llaves_q4.LLAVES}
    for s in pedidas:
        if s not in llaves_q4.candidata_para(a.modo):
            raise SystemExit(f"Q4_SIN={s}: no es una opcion de la candidata en {a.modo}")
        setattr(a, llaves_q4.destino(llaves[s]), False)
    quedan = {ll.sufijo: ll for ll in llaves_q4.prendidas(a)}
    for s in pedidas:
        if s in quedan:
            quien = [x for x, ll in quedan.items() if s in ll.pide]
            raise SystemExit(f"Q4_SIN={s}: la piden {', '.join(quien)}; "
                             "quitarlas tambien")
    return pedidas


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
    quitadas = quitar(a, os.environ.get("Q4_SIN", ""))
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
    print("servir_candidata: quitadas de la candidata: "
          f"{', '.join(quitadas) or 'ninguna'}", flush=True)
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
    _lanzar_entrenadores(datos)
    os.execv(str(guion), [str(guion), a.modo, *extra])


def _lanzar_entrenadores(datos: pathlib.Path) -> None:
    """Lanza los entrenadores CPU en vivo que correspondan a las capas activadas
    (``VLLM_Q4_VIVO_CABEZA``, ``VLLM_Q4_VIVO_TABLA``), salvo que
    ``VLLM_Q4_VIVO_ENTRENADORES=0`` los apague."""
    import subprocess

    if os.environ.get("VLLM_Q4_VIVO", "0") in ("", "0"):
        return
    if os.environ.get("VLLM_Q4_VIVO_ENTRENADORES", "1") in ("", "0"):
        return
    puerto = os.environ.get("PUERTO", "8320")
    url = f"http://127.0.0.1:{puerto}"
    hilos = os.environ.get("VLLM_Q4_VIVO_ENTRENADOR_HILOS", "4")
    activos = [
        ("VLLM_Q4_VIVO_CABEZA", "cabeza_i8_vivo", AQUI / "vivo" / "cabeza_i8_vivo.py"),
        ("VLLM_Q4_VIVO_TABLA", "tabla_r2_vivo", AQUI / "vivo" / "tabla_r2_vivo.py"),
    ]
    for env_var, nombre, script in activos:
        if os.environ.get(env_var, "0") in ("", "0") or not script.is_file():
            continue
        log_dir = datos / "t" / "borrador_vivo" / nombre
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "live.log"
        f_log = open(log_path, "wb")
        cmd = [sys.executable, str(script), "--servidor", url, "--minutos", "0",
               "--hilos", hilos]
        env_sub = os.environ.copy()
        if nombre == "cabeza_i8_vivo":
            disp = os.environ.get("VLLM_Q4_VIVO_CABEZA_DISPOSITIVO", "auto")
            cmd.extend(["--dispositivo", disp])
            env_sub.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f_log,
                             stderr=subprocess.STDOUT, start_new_session=True,
                             env=env_sub)
        print(f"servir_candidata: entrenador {nombre} iniciado (PID {p.pid}, "
              f"log {log_path})", flush=True)


if __name__ == "__main__":
    main()
