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
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import candado_gpu  # noqa: E402

# junto a la carpeta datos del proyecto (la misma desde el arbol principal y wt/*)
ARBOL = candado_gpu.datos().parent / "wt" / "spark-borrador-vivo"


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
    ap.add_argument("--arbol", type=pathlib.Path, default=ARBOL)
    a = ap.parse_args(argv)
    arbol = a.arbol.resolve()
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


if __name__ == "__main__":
    raise SystemExit(main())
