"""Revision del dashboard (spark-dashboard) antes de commitear: formato, clippy,
pruebas de Rust, compilacion y pruebas del frontend, en CPU, sin instalar nada.

    lanzar_q4.py herramienta dashboard_q4 --fondo [-- --arbol DIR]

Por defecto sobre el worktree ``wt/spark-borrador-vivo``. Pasos (fila ``ok|MAL`` por
paso, salida completa en un adjunto de ``datos/t/adj/``):

* ``cargo fmt --all -- --check``;
* ``cargo clippy --all-targets --locked -- -D warnings``;
* ``cargo test --locked``;
* ``npm run build`` (``tsc -b && vite build``, con ``--outDir`` propio);
* ``npm test -- --run``.

No baja nada: cargo va con ``--offline`` (si falta una dependencia, el paso da MAL
con el motivo) y si no estan ``frontend/node_modules`` corta sin correr el frontend.
Compila en una carpeta propia (``CARGO_TARGET_DIR`` y ``--outDir`` bajo
``datos/t/dashboard_q4/``): no toca el ``target`` ni el ``dist`` del arbol ni el
contenedor del dashboard.

    lanzar_q4.py herramienta dashboard_q4 --fondo --tope 3600 -- reconstruir
        [--commit HASH] [--tope-esperado N]

``reconstruir`` (solo con el visto bueno del dueno): sobre la carpeta del dashboard en
uso (``~/Proyectos/spark-dashboard``; limpia y, con ``--commit``, en ese commit, si no
no hace nada) corre ``ai rebuild spark dashboard``; salida en un adjunto con las
lineas que podrian tener una clave tapadas. Filas: ``arbol`` (commit), ``rebuild``,
``contenedor`` (sano, hasta 5 min), ``healthz`` (200), ``frontend`` (los
``assets/*.js`` servidos tienen «Lista de tokens») y ``lista``: la historia del borrador
vivo (``/api/borrador-vivo/historia``, solo GET) trae el bloque ``memoria`` y su
``tope`` es ``--tope-esperado``. No toca el compose, el ``.env`` ni el engine.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

# junto a la carpeta datos del proyecto (la misma desde el arbol principal y wt/*)
ARBOL = candado_gpu.datos().parent / "wt" / "spark-borrador-vivo"
# el dashboard en uso: la carpeta que construye ``ai rebuild spark dashboard``
# (``spark-dashboard.conf``: ENGINE_COMPOSE_DIR bajo AI_PROJECTS_BASE), su
# contenedor, su direccion fija en la red de los engines y el engine que declara
DASHBOARD = pathlib.Path("~/Proyectos/spark-dashboard").expanduser()
CONTENEDOR = "spark-dashboard"
URL_DASHBOARD = "http://172.20.0.231:3000"
ENGINE_DASHBOARD = "http://vllm-server:8320"
# texto de la seccion de la lista en el tab del borrador vivo
TEXTO_TAB = "Lista de tokens"


def fila(texto: str) -> None:
    print(f"fila {texto}", flush=True)


def ultima_linea_util(salida: str) -> str:
    for ln in reversed(salida.strip().splitlines()):
        ln = ln.strip()
        if ln:
            return ln[:200]
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modo", nargs="?", default="revisar",
                    choices=("revisar", "reconstruir"))
    ap.add_argument("--arbol", type=pathlib.Path, default=None,
                    help="revisar: el worktree (por defecto wt/spark-borrador-vivo); "
                    "reconstruir: la carpeta del dashboard en uso")
    ap.add_argument("--commit", default=None,
                    help="reconstruir: commit que tiene que tener el arbol")
    ap.add_argument("--tope-esperado", type=float, default=None,
                    help="reconstruir: memoria.tope que tiene que traer la historia")
    ap.add_argument("--texto-frontend", default=TEXTO_TAB,
                    help="reconstruir: texto que tiene que estar en el js servido "
                    "(marca de que corre el frontend nuevo)")
    ap.add_argument("--engine", default=ENGINE_DASHBOARD)
    ap.add_argument("--url", default=URL_DASHBOARD)
    a = ap.parse_args(argv)
    if a.modo == "reconstruir":
        return reconstruir(a)
    return revisar(a)


def revisar(a: argparse.Namespace) -> int:
    arbol = (a.arbol or ARBOL).resolve()
    if not (arbol / "Cargo.toml").is_file():
        fila(f"dashboard MAL no hay Cargo.toml en {arbol}")
        return 1
    datos = candado_gpu.datos() / "t"
    sello = time.strftime("%Y%m%d-%H%M%S")
    salida = datos / "dashboard_q4" / sello
    salida.mkdir(parents=True, exist_ok=True)
    adj = datos / "adj" / f"dashboard_q4_{sello}.log"
    adj.parent.mkdir(parents=True, exist_ok=True)
    rama = subprocess.run(["git", "-C", str(arbol), "rev-parse", "--abbrev-ref",
                           "HEAD"], capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "-C", str(arbol), "rev-parse", "--short",
                             "HEAD"], capture_output=True, text=True).stdout.strip()
    fila(f"dashboard    arbol {arbol} rama {rama} commit {commit}; adjunto {adj}")
    env = {**os.environ, "CARGO_TARGET_DIR": str(salida / "target"),
           "CARGO_NET_OFFLINE": "true", "CI": "1"}
    front = arbol / "frontend"
    pasos = [
        ("cargo fmt", ["cargo", "fmt", "--all", "--", "--check"], arbol),
        ("cargo clippy", ["cargo", "clippy", "--all-targets", "--locked", "--offline",
                          "--", "-D", "warnings"], arbol),
        ("cargo test", ["cargo", "test", "--locked", "--offline"], arbol),
        ("npm build", ["npm", "run", "build", "--", "--outDir",
                       str(salida / "dist"), "--emptyOutDir"], front),
        ("npm test", ["npm", "test", "--", "--run"], front),
    ]
    malos = 0
    with adj.open("w") as f:
        for nombre, cmd, cwd in pasos:
            if nombre.startswith("npm") and not (front / "node_modules").is_dir():
                fila(f"{nombre:12s} MAL falta {front / 'node_modules'} (no se instala)")
                malos += 1
                continue
            t0 = time.time()
            f.write(f"\n===== {nombre}: {' '.join(cmd)} (en {cwd})\n")
            f.flush()
            r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
            texto = (r.stdout or "") + (r.stderr or "")
            f.write(texto)
            f.write(f"\n===== {nombre}: salida {r.returncode}\n")
            f.flush()
            dur = time.time() - t0
            if r.returncode == 0:
                fila(f"{nombre:12s} ok  ({dur:.0f} s) {ultima_linea_util(texto)}")
            else:
                malos += 1
                fila(f"{nombre:12s} MAL ({dur:.0f} s, salida {r.returncode}) "
                     f"{ultima_linea_util(texto)}")
    fila(f"dashboard    {'ok ' if not malos else 'MAL'} {len(pasos) - malos} de "
         f"{len(pasos)} pasos; detalle en {adj}")
    return 1 if malos else 0


# --- reconstruir ------------------------------------------------------------------

# lo que en una linea de salida puede ser una clave: la linea va tapada al adjunto
TAPAR = re.compile(r"(?i)(key|token|secret|passw|bearer|authorization|htpasswd|"
                   r"apr1|credential)")


def _git(arbol: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(arbol), *args], capture_output=True,
                          text=True).stdout.strip()


def _get_texto(url: str, tope: float = 10.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=tope) as r:  # noqa: S310 - IP fija
        return r.status, r.read().decode(errors="replace")


def _get_json(url: str, tope: float = 10.0):
    st, texto = _get_texto(url, tope)
    return st, json.loads(texto or "null")


def _frontend_con(url: str, texto: str) -> tuple[bool, str]:
    """Si el frontend servido (los ``assets/*.js`` que carga ``index.html``)
    contiene ``texto``."""
    _, html = _get_texto(f"{url}/")
    scripts = re.findall(r'src="(/assets/[^"]+\.js)"', html)
    if not scripts:
        return False, "index.html sin assets/*.js"
    for s in scripts:
        if texto in _get_texto(f"{url}{s}", 30.0)[1]:
            return True, s
    return False, ", ".join(scripts)


def _estado_contenedor() -> str:
    r = subprocess.run(["docker", "ps", "--filter", f"name=^/{CONTENEDOR}$",
                        "--format", "{{.Status}}"], capture_output=True, text=True)
    return r.stdout.strip()


def reconstruir(a: argparse.Namespace) -> int:
    """``ai rebuild spark dashboard`` sobre la carpeta del dashboard en uso, y
    comprobacion: contenedor sano, ``/healthz`` y la historia del borrador vivo con
    el bloque de la lista (solo GET; no genera nada en el engine)."""
    arbol = (a.arbol or DASHBOARD).resolve()
    datos = candado_gpu.datos() / "t"
    sello = time.strftime("%Y%m%d-%H%M%S")
    adj = datos / "adj" / f"dashboard_q4_reconstruir_{sello}.log"
    adj.parent.mkdir(parents=True, exist_ok=True)
    commit = _git(arbol, "rev-parse", "--short", "HEAD")
    rama = _git(arbol, "rev-parse", "--abbrev-ref", "HEAD")
    sucio = _git(arbol, "status", "--short")
    fila(f"arbol        {arbol} commit {commit} ({rama}); adjunto {adj}")
    if sucio:
        fila(f"arbol        MAL hay cambios sin commit ({len(sucio.splitlines())} "
             "archivos): no se reconstruye")
        return 1
    if a.commit and not _git(arbol, "rev-parse", "HEAD").startswith(a.commit):
        fila(f"arbol        MAL esta en {commit}, se pidio {a.commit}: no se "
             "reconstruye")
        return 1
    fila("arbol        ok  limpio" + (f", en {a.commit}" if a.commit else ""))

    t0 = time.time()
    r = subprocess.run(["ai", "rebuild", "spark", "dashboard"], capture_output=True,
                       text=True, stdin=subprocess.DEVNULL)
    texto = (r.stdout or "") + (r.stderr or "")
    tapadas = 0
    with adj.open("w") as f:
        f.write(f"===== ai rebuild spark dashboard (arbol {arbol} en {commit})\n")
        for ln in texto.splitlines():
            if TAPAR.search(ln):
                tapadas += 1
                f.write("[linea tapada: podia tener una clave]\n")
            else:
                f.write(ln + "\n")
        f.write(f"===== salida {r.returncode}\n")
    ult = ultima_linea_util("\n".join(ln for ln in texto.splitlines()
                                      if not TAPAR.search(ln)))
    if r.returncode != 0:
        fila(f"rebuild      MAL ({time.time() - t0:.0f} s, salida {r.returncode}) "
             f"{ult}; para volver: git -C {arbol} checkout main y ai rebuild spark "
             "dashboard")
        return 1
    fila(f"rebuild      ok  ({time.time() - t0:.0f} s; {tapadas} lineas tapadas) {ult}")

    # contenedor sano (hasta 5 min)
    limite = time.time() + 300
    est = _estado_contenedor()
    while "healthy" not in est or "unhealthy" in est:
        if time.time() > limite:
            fila(f"contenedor   MAL {CONTENEDOR}: {est or 'no esta'} a los 5 min; "
                 f"para volver: git -C {arbol} checkout main y ai rebuild spark "
                 "dashboard")
            return 1
        time.sleep(5)
        est = _estado_contenedor()
    fila(f"contenedor   ok  {CONTENEDOR}: {est}")
    try:
        st, cuerpo = _get_texto(f"{a.url}/healthz")
    except OSError as e:
        fila(f"healthz      MAL {type(e).__name__}: {e}")
        return 1
    fila(f"healthz      {'ok ' if st == 200 else 'MAL'} {st} {cuerpo.strip()[:60]}")
    if st != 200:
        return 1
    try:
        hay, donde = _frontend_con(a.url, a.texto_frontend)
    except OSError as e:
        hay, donde = False, f"{type(e).__name__}: {e}"
    fila(f"frontend     {'ok ' if hay else 'MAL'} «{a.texto_frontend}» "
         f"{'en' if hay else 'no esta en'} {donde}")
    if not hay:
        return 1

    # la historia del borrador vivo con el bloque de la lista (hasta 3 min: la
    # primera ventana se cierra 5 s despues de la primera lectura)
    desde = int(time.time() * 1000) - 600_000
    # con el engine declarado y, si no da nada, sin engine (con uno solo, el backend
    # toma ese)
    consultas = [urllib.parse.urlencode({"engine": a.engine, "desde": desde,
                                         "paso": 5}),
                 urllib.parse.urlencode({"desde": desde, "paso": 5})]
    limite = time.time() + 180
    ultimo = "sin muestras"
    vuelta = 0
    while time.time() < limite:
        q = consultas[vuelta % 2]
        vuelta += 1
        try:
            st, cuerpo = _get_json(f"{a.url}/api/borrador-vivo/historia?{q}")
            ms = [m for m in (cuerpo or {}).get("muestras", []) if m.get("memoria")]
            if ms:
                mem = ms[-1]["memoria"]
                tope = mem.get("tope")
                cuentas = sum(len(c) for pt in (mem.get("tokens") or {}).values()
                              for c in pt.values())
                bien = a.tope_esperado is None or tope == a.tope_esperado
                fila(f"lista        {'ok ' if bien else 'MAL'} {len(ms)} muestras con "
                     f"la lista; tope {tope}"
                     + (f" (se esperaba {a.tope_esperado:g})"
                        if a.tope_esperado is not None else "")
                     + f", lectura_ok {mem.get('lectura_ok')}, n "
                     f"{mem.get('n')}, {cuentas} cuentas de tokens")
                return 0 if bien else 1
            ultimo = f"{len((cuerpo or {}).get('muestras', []))} muestras sin la lista"
        except (OSError, ValueError) as e:
            ultimo = f"{type(e).__name__}: {e}"
        time.sleep(10)
    fila(f"lista        MAL a los 3 min: {ultimo}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
