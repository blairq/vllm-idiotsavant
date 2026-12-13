"""Imagen de la rama y prueba de un compose tal cual (por ``lanzar_q4.py herramienta
contenedor``, que toma la placa).

    contenedor_q4.py imagen --etiqueta vllm-idiotsavant:qwen4-unif
    contenedor_q4.py probar --compose docker/idiotsavant/X.yml --env-file DATOS/t/X/.env
        --modelo NOMBRE [--tope-arranque 3600] [--dejar]

``imagen``: arma el contexto con ``vllm/``, ``docker/`` y
``tools/idiotsavant/qwen4_looped/`` de lo versionado (con los
cambios sin commit de los archivos versionados) en ``datos/t/contenedor/contexto`` y
construye ``docker/Dockerfile.idiotsavant``. ``probar``: ``docker compose up`` del
compose sin tocarlo (variables por ``--env-file``), espera ``healthy`` (el healthcheck
del compose genera), un pedido de chat con una herramienta (``tool_calls`` y
``reasoning_content``) y uno de codigo y uno de prosa con los tokens por paso del
borrador (de ``/metrics``); al final ``docker compose down`` (salvo ``--dejar``) y el
registro del contenedor en ``datos/t/contenedor/``. Filas ``fila ...``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[3]
SALIDA = candado_gpu.datos() / "t" / "contenedor"


def fila(texto: str) -> None:
    print(f"fila {texto}", flush=True)


def correr(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def imagen(a: argparse.Namespace) -> None:
    ref = subprocess.run(["git", "stash", "create"], cwd=RAIZ, capture_output=True,
                         text=True, check=True).stdout.strip()
    sucio = bool(ref)
    ref = ref or "HEAD"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ,
                            capture_output=True, text=True, check=True).stdout.strip()
    ctx = SALIDA / "contexto"
    shutil.rmtree(ctx, ignore_errors=True)
    ctx.mkdir(parents=True)
    arch = subprocess.Popen(["git", "archive", ref, "--", "vllm", "docker",
                             "tools/idiotsavant/qwen4_looped"], cwd=RAIZ,
                            stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(ctx)], stdin=arch.stdout, check=True)
    if arch.wait() != 0:
        raise SystemExit("git archive fallo")
    fila(f"contexto ok commit {commit}{' + cambios sin commit' if sucio else ''} "
         f"en {ctx}")
    t0 = time.time()
    correr(["docker", "build", "-f", str(ctx / "docker/Dockerfile.idiotsavant"),
            "-t", a.etiqueta, "--label", f"vllm-idiotsavant.commit={commit}"
            + ("-sucio" if sucio else ""), str(ctx)])
    tam = subprocess.run(["docker", "image", "inspect", "-f", "{{.Size}}",
                          a.etiqueta], capture_output=True, text=True,
                         check=True).stdout.strip()
    fila(f"imagen ok {a.etiqueta} {int(tam) / 1e9:.1f} GB en "
         f"{(time.time() - t0) / 60:.1f} min")


def leer_env(ruta: pathlib.Path) -> dict:
    out = {}
    for linea in ruta.read_text().splitlines():
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)", linea)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def pedir(url: str, clave: str, cuerpo: dict | None = None, tope: float = 600):
    req = urllib.request.Request(
        url, data=None if cuerpo is None else json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {clave}"})
    with urllib.request.urlopen(req, timeout=tope) as r:
        texto = r.read().decode()
    return texto if cuerpo is None else json.loads(texto)


def metricas(base: str, clave: str) -> dict:
    out: dict[str, float] = {}
    for linea in pedir(f"{base}/metrics", clave).splitlines():
        m = re.match(r"(vllm:spec_decode_num_(?:drafts|accepted_tokens|draft_tokens)"
                     r"_total)\{[^}]*\} (\S+)", linea)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


HERRAMIENTA = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"}},
        "required": ["city"]}}}]
PEDIDOS = {
    "codigo": "Write a Python function that parses an ISO 8601 date string without "
              "using datetime, with type hints, docstring and three unit tests.",
    "prosa": "Write a short essay (about 300 words) on why lighthouses were "
             "important for coastal trade in the nineteenth century.",
}


def probar(a: argparse.Namespace) -> None:
    env = leer_env(a.env_file)
    base = f"http://127.0.0.1:{env.get('PORT', '8000')}"
    clave = env.get("VLLM_API_KEY", "idiotsavantftw")
    compose = ["docker", "compose", "-p", a.proyecto, "--env-file", str(a.env_file),
               "-f", str(a.compose)]
    nombre = subprocess.run(compose + ["config", "--format", "json"],
                            capture_output=True, text=True, check=True).stdout
    nombre = json.loads(nombre)["services"]["vllm-server"]["container_name"]
    imagen_usada = env.get("VLLM_IDIOTSAVANT_IMAGE", "(la del compose)")
    fila(f"compose {a.compose.name} imagen {imagen_usada} contenedor {nombre}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    registro = SALIDA / f"{nombre}_{time.strftime('%m%d_%H%M%S')}.log"

    def al_term(*_):
        raise SystemExit("terminado")
    signal.signal(signal.SIGTERM, al_term)
    try:
        correr(compose + ["up", "-d", "vllm-server"])
        t0, estado = time.time(), ""
        while time.time() - t0 < a.tope_arranque:
            estado = subprocess.run(
                ["docker", "inspect", "-f",
                 "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}"
                 "{{end}} {{.RestartCount}}", nombre],
                capture_output=True, text=True).stdout.strip()
            print(f"estado {estado} {time.time() - t0:.0f}s", flush=True)
            if estado.startswith("running healthy"):
                break
            if not estado.startswith("running") or estado.split()[-1] != "0":
                break
            time.sleep(15)
        bien = estado.startswith("running healthy")
        fila(f"arranque {'ok ' if bien else 'MAL'} {estado} en "
             f"{(time.time() - t0) / 60:.1f} min")
        if not bien:
            raise SystemExit(f"no quedo healthy: {estado}; ver {registro}")

        r = pedir(f"{base}/v1/chat/completions", clave, {
            "model": a.modelo, "max_tokens": 2048, "temperature": 0.6,
            "top_p": 0.95, "top_k": 20, "tools": HERRAMIENTA,
            "messages": [{"role": "user",
                          "content": "What's the weather in Montevideo right now?"}]})
        msj = r["choices"][0]["message"]
        llamadas = msj.get("tool_calls") or []
        razon = msj.get("reasoning_content") or msj.get("reasoning") or ""
        args = llamadas[0]["function"] if llamadas else {}
        bien = bool(llamadas) and args.get("name") == "get_weather" and bool(razon)
        fila(f"herramienta {'ok ' if bien else 'MAL'} llamadas {len(llamadas)} "
             f"{args.get('name')} {args.get('arguments')} razonamiento "
             f"{len(razon)} car; contenido {(msj.get('content') or '')[:60]!r}")

        for tipo, texto in PEDIDOS.items():
            m0 = metricas(base, clave)
            r = pedir(f"{base}/v1/chat/completions", clave, {
                "model": a.modelo, "max_tokens": 1024, "temperature": 0.6,
                "top_p": 0.95, "top_k": 20,
                "messages": [{"role": "user", "content": texto}]})
            m1 = metricas(base, clave)
            gen = r["usage"]["completion_tokens"]
            d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
            pasos = d.get("vllm:spec_decode_num_drafts_total", 0)
            acep = d.get("vllm:spec_decode_num_accepted_tokens_total", 0)
            tps = 1 + acep / pasos if pasos else 0.0
            msj = r["choices"][0]["message"]
            fila(f"borrador {tipo} {'ok ' if pasos and tps > 1.5 else 'MAL'} "
                 f"{tps:.2f} tok/paso ({int(acep)} aceptados en {int(pasos)} pasos; "
                 f"{gen} generados; {r['choices'][0]['finish_reason']}); "
                 f"respuesta {(msj.get('content') or '')[:60]!r}")
    finally:
        with registro.open("w") as f:
            subprocess.run(["docker", "logs", nombre], stdout=f,
                           stderr=subprocess.STDOUT)
        fila(f"registro {registro}")
        if not a.dejar:
            subprocess.run(compose + ["down"])
            fila(f"bajado {nombre}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="que", required=True)
    i = sub.add_parser("imagen")
    i.add_argument("--etiqueta", required=True)
    p = sub.add_parser("probar")
    p.add_argument("--compose", type=pathlib.Path, required=True)
    p.add_argument("--env-file", type=pathlib.Path, required=True)
    p.add_argument("--modelo", required=True, help="nombre servido para los pedidos")
    p.add_argument("--proyecto", default="q4prueba")
    p.add_argument("--tope-arranque", type=float, default=3600)
    p.add_argument("--dejar", action="store_true", help="no bajar el contenedor")
    a = ap.parse_args()
    imagen(a) if a.que == "imagen" else probar(a)


if __name__ == "__main__":
    main()
