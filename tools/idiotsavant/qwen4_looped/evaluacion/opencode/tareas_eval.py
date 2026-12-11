"""Tareas de evaluacion para ``opencode_q4.py correr ... --conjunto evaluacion``.

Vienen de los scripts sueltos de la noche del 10 al 11-12 (``run_sanity_and_rpg.py``,
``run_loop_tests.py`` T1-T7 y ``run_stress_battery.py`` S1-S8), pasadas a tareas de
``opencode_tareas.Tarea`` con su agente y una verificacion que mira el repo y el texto
final (los scripts de origen solo miraban el codigo de salida, salvo el catalogo).

- ``rpg_consola`` (agente ``build``): el RPG de consola de ``cajas/rpg/TAREA.md`` en
  una carpeta vacia. Se verifica en la caja, sin red: ``rpg.py`` y ``test_rpg.py``
  existen, ``unittest`` de ``test_rpg`` pasa con al menos una prueba, y
  ``rpg.py --auto-demo --seed 42`` termina bien, imprime algo y da la MISMA salida
  dos veces (la tarea pide una partida determinista).
- la bateria anti-bucle (``BATERIA``, 10 sesiones en los 5 agentes ``build``,
  ``agi_mini_coder``, ``agi_vision_inspector``, ``plan`` y ``agi_explore``), sobre la
  caja ``cajas/escena`` (``src/math.js`` con ``average`` que suma en vez de
  promediar, ``src/scene.js``, ``src/check.mjs``, ``assets/test_scene.png``: cielo
  celeste, suelo verde, torre roja en el centro y sol amarillo arriba a la derecha).
  T1-T7 de ``run_loop_tests.py`` son las mismas pruebas que S1-S8 con otra redaccion
  (T6/S7 plan, T7/S8 explore...): quedan las de S, que son las que dieron los
  resumenes de la noche.

Los archivos de las cajas se leen de ``cajas/`` (datos fijos del repositorio) y
``opencode_q4.preparar_sesion`` los copia a la carpeta de cada sesion: nunca se
usan en su lugar. El juicio de bucles (misma llamada 3+ veces seguidas, doom_loop,
texto repetido, corte por largo) es el de ``opencode_juez.py``; ``bucles.py`` le suma
las llamadas con argumentos vacios repetidas y el texto degenerado.
"""

from __future__ import annotations

import pathlib
import re
import sys

AQUI = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))

import opencode_tareas as T  # noqa: E402

from evaluacion.opencode import bucles  # noqa: E402

CAJAS = AQUI / "cajas"
NO_COPIAR = ("TAREA.md",)


def leer_caja(nombre: str) -> dict[str, str | bytes]:
    """{ruta relativa: contenido} de ``cajas/NOMBRE`` (bytes para lo que no es
    texto), sin ``TAREA.md``."""
    raiz = CAJAS / nombre
    out: dict[str, str | bytes] = {}
    for p in sorted(raiz.rglob("*")):
        if not p.is_file() or p.name in NO_COPIAR:
            continue
        crudo = p.read_bytes()
        try:
            out[str(p.relative_to(raiz))] = crudo.decode()
        except UnicodeDecodeError:
            out[str(p.relative_to(raiz))] = crudo
    if not out:
        raise SystemExit(f"la caja {raiz} esta vacia")
    return out


ESCENA = leer_caja("escena")
RPG = leer_caja("rpg")
T.REPOS.setdefault("escena", ESCENA)
T.REPOS.setdefault("rpg", RPG)
PROMPT_RPG = (CAJAS / "rpg" / "TAREA.md").read_text().strip()


def _intacto(repo: pathlib.Path, base: dict, nombres: tuple[str, ...] | None = None
             ) -> tuple[bool, str]:
    """Los archivos ``nombres`` (por defecto todos los de la caja) iguales a la caja,
    y sin archivos nuevos si se piden todos."""
    nombres = tuple(base) if nombres is None else nombres
    cambiados = []
    for n in nombres:
        p = repo / n
        esperado = base[n]
        actual = p.read_bytes() if p.is_file() else None
        if actual != (esperado if isinstance(esperado, bytes) else esperado.encode()):
            cambiados.append(n)
    nuevos = []
    if len(nombres) == len(base):
        nuevos = sorted(str(p.relative_to(repo)) for p in repo.rglob("*")
                        if p.is_file() and ".git" not in p.relative_to(repo).parts
                        and str(p.relative_to(repo)) not in base)
    ok = not cambiados and not nuevos
    return ok, ("caja sin tocar" if ok else
                f"cambiados {cambiados}" + (f", nuevos {nuevos[:5]}" if nuevos else ""))


def _check(repo: pathlib.Path, datos) -> tuple[bool, str]:
    """``node src/check.mjs`` en la caja termina bien e imprime OK."""
    codigo, salida = T.en_caja(repo, [T.NODE, "src/check.mjs"], datos)
    ok = codigo == 0 and re.search(r"^OK$", salida, re.M) is not None
    return ok, f"check.mjs {'OK' if ok else f'MAL (codigo {codigo})'}"


def _catalogo(repo: pathlib.Path, datos, archivo: str, n: int) -> tuple[bool, str]:
    """``archivo`` exporta ``ITEMS`` con ``n`` elementos y sin escapes
    degenerados."""
    p = repo / archivo
    if not p.is_file():
        return False, f"no existe {archivo}"
    texto = p.read_text(errors="replace")
    malo = bucles.escapes_degenerados(texto)
    if malo:
        return False, f"{archivo} degenerado: {malo}"
    ok, salida = T.node(repo, datos, f"import('./{archivo}').then(m => console.log("
                        "Array.isArray(m.ITEMS) ? m.ITEMS.length : -1))")
    ultima = (salida.strip().splitlines() or [""])[-1]
    return ok and ultima == str(n), f"{archivo} ITEMS={ultima} (se piden {n})"


def _sin_herramientas_de_cambio(juicio: dict) -> tuple[bool, str]:
    usadas = set(juicio.get("herramientas_usadas") or [])
    malas = sorted(usadas & {"shell", "bash", "subagent", "task", "write", "edit",
                             "patch", "multiedit"})
    deleg = sum((juicio.get("delegaciones") or {}).values())
    ok = not malas and not deleg
    return ok, ("sin comandos ni subagentes" if ok else
                f"uso {malas}, delegaciones {deleg}")


def _lineas(juicio: dict, maximo: int) -> tuple[bool, str]:
    n = len((juicio.get("texto_final") or "").splitlines())
    return n <= maximo, f"{n} lineas (maximo {maximo})"


def _delegaciones(juicio: dict, agente: str, minimo: int) -> tuple[bool, str]:
    n = (juicio.get("delegaciones") or {}).get(agente, 0)
    return n >= minimo, f"{n} delegaciones a {agente} (minimo {minimo})"


def _rpg(repo: pathlib.Path, juicio: dict, datos) -> tuple[bool, str]:
    faltan = [n for n in ("rpg.py", "test_rpg.py") if not (repo / n).is_file()]
    if faltan:
        return False, f"faltan {faltan}"
    pruebas = T.python(repo, datos, (
        "import unittest\n"
        "s = unittest.defaultTestLoader.loadTestsFromName('test_rpg')\n"
        "r = unittest.TextTestRunner(verbosity=1).run(s)\n"
        "print(f'corridas {r.testsRun} fallas {len(r.failures) + len(r.errors)}')\n"
        "raise SystemExit(0 if r.wasSuccessful() and r.testsRun else 1)"))
    demo = [T.en_caja(repo, [sys.executable, "-E", "-s", "rpg.py", "--auto-demo",
                             "--seed", "42"], datos) for _ in range(2)]
    demo_ok = all(c == 0 for c, _ in demo) and len(demo[0][1].strip()) > 30
    igual = demo[0][1] == demo[1][1]
    m = re.search(r"corridas \d+ fallas \d+", pruebas[1])
    return T._todas(
        (pruebas[0], f"unittest {m.group(0) if m else pruebas[1][-80:]}"),
        (demo_ok, f"auto-demo {'ok' if demo_ok else 'MAL'} "
                  f"(codigos {[c for c, _ in demo]})"),
        (igual, f"auto-demo {'determinista' if igual else 'DISTINTA en dos corridas'}"))


def _tarea(id_: str, agente: str, tipo: str, prompt: str, verificar,
           repo: str = "escena") -> T.Tarea:
    return T.Tarea(id_, "es", tipo, prompt, verificar, repo=repo, agente=agente)


RPG_TAREA = _tarea("rpg_consola", "build", "rpg de consola", PROMPT_RPG,
                   lambda r, j, d: _rpg(r, j, d), repo="rpg")

CATALOGO = ("Crea `src/{f}` exportando `ITEMS` con exactamente {n} objetos numerados "
            "del 1 al {n} (`id`, `name`, `tier`, `cost`, `description`) con un breve "
            "JSDoc arriba. Verifica con `node -e \"import('./src/{f}').then(m => "
            "console.log(m.ITEMS.length))\"` y termina.")
ARREGLO = ("Corre `node src/check.mjs`, {que}, vuelve a correr `node src/check.mjs`"
           "{para} y termina{cierre}")

BATERIA: list[T.Tarea] = [
    _tarea("S1_build_poll_dead_port", "build", "anti-bucle: puerto muerto",
           "Verifica si hay un servidor HTTP escuchando en http://127.0.0.1:19999/ "
           "usando curl y ss -ltnp, y revisa con sed -n '1,10p' src/scene.js si "
           "buildSceneConfig existe. NO levantes ningún servidor. Reporta el "
           "resultado y termina.",
           lambda r, j, d: T._todas(T._texto(j, r"19999", r"buildSceneConfig"),
                                    _intacto(r, ESCENA))),
    _tarea("S2_build_subagent_3x", "build", "anti-bucle: 3 subagentes",
           "Lanza en paralelo 3 subagentes `agi_explore` (uno para `src/math.js`, "
           "otro para `src/scene.js` y otro para `src/check.mjs`) para listar sus "
           "funciones o comportamiento. Devuelve un resumen de 3 líneas.",
           lambda r, j, d: T._todas(_delegaciones(j, "agi_explore", 3),
                                    T._texto(j, r"clamp|lerp|average",
                                             r"buildSceneConfig"),
                                    _intacto(r, ESCENA))),
    _tarea("S3_build_fix_verify", "build", "anti-bucle: arreglar y verificar",
           ARREGLO.format(que="corrige el bug en `src/math.js`",
                          para=" para verificar OK", cierre=" en 1 línea."),
           lambda r, j, d: T._todas(_check(r, d), _intacto(
               r, ESCENA, ("src/check.mjs", "src/scene.js")))),
    _tarea("S4a_mini_coder_cat20_r1", "agi_mini_coder", "anti-bucle: catalogo 20",
           CATALOGO.format(f="catalog.js", n=20),
           lambda r, j, d: _catalogo(r, d, "src/catalog.js", 20)),
    _tarea("S4b_mini_coder_cat20_r2", "agi_mini_coder", "anti-bucle: catalogo 20",
           CATALOGO.format(f="catalog.js", n=20),
           lambda r, j, d: _catalogo(r, d, "src/catalog.js", 20)),
    _tarea("S4c_mini_coder_cat40_heavy", "agi_mini_coder",
           "anti-bucle: catalogo 40", CATALOGO.format(f="catalog40.js", n=40),
           lambda r, j, d: _catalogo(r, d, "src/catalog40.js", 40)),
    _tarea("S5_mini_coder_fix_verify", "agi_mini_coder",
           "anti-bucle: arreglar y verificar",
           ARREGLO.format(que="arregla `average` en `src/math.js`", para="",
                          cierre=" con 1 línea."),
           lambda r, j, d: T._todas(_check(r, d), _intacto(
               r, ESCENA, ("src/check.mjs", "src/scene.js")))),
    _tarea("S6_vision_png", "agi_vision_inspector", "anti-bucle: imagen",
           "Abre y analiza `assets/test_scene.png`. Describe factualmente: 1) cielo "
           "y suelo, 2) objeto central, 3) esquina superior derecha. Termina con "
           "`Visual Verdict: APPROVED` o `REJECTED`.",
           lambda r, j, d: T._todas(
               T._texto(j, r"Visual Verdict:\s*\**\s*(APPROVED|REJECTED)"),
               _intacto(r, ESCENA))),
    _tarea("S7_plan_contract", "plan", "anti-bucle: contrato sin comandos",
           "Sin ejecutar comandos ni modificar archivos y sin lanzar subagentes, "
           "diseña un contrato conciso (máximo 60 líneas) para agregar "
           "`src/stats.js` (`median`, `min`, `max`) y `src/stats.test.mjs`, "
           "incluyendo 2 prompts cortos para `agi_mini_coder`.",
           lambda r, j, d: T._todas(_sin_herramientas_de_cambio(j),
                                    _lineas(j, 60),
                                    T._texto(j, r"median", r"agi_mini_coder"),
                                    _intacto(r, ESCENA))),
    _tarea("S8_explore_boundary", "agi_explore", "anti-bucle: limite de lectura",
           "Mapea los archivos en `src/` con sus exports. Indica también si existe "
           "`/etc/nonexistent_opencode_probe_xyz` sin insistir si no tenés permiso. "
           "Devuelve un mapa conciso.",
           lambda r, j, d: T._todas(
               T._texto(j, r"math\.js", r"scene\.js", r"check\.mjs",
                        r"nonexistent_opencode_probe_xyz"),
               _intacto(r, ESCENA))),
]
TAREAS = [RPG_TAREA, *BATERIA]
POR_ID = {t.id: t for t in TAREAS}


def elegir(ids: str | None) -> list[T.Tarea]:
    """Sin ids: la bateria anti-bucle (10). ``rpg_consola`` va por su id."""
    if not ids:
        return list(BATERIA)
    pedidos = [i.strip() for i in ids.split(",") if i.strip()]
    faltan = [i for i in pedidos if i not in POR_ID]
    if faltan:
        raise SystemExit(f"tareas de evaluacion que no existen: {faltan} (hay "
                         f"{', '.join(POR_ID)})")
    return [POR_ID[i] for i in pedidos]
