"""La variante ``q4`` de la config derivada de opencode_q4.py (``--variante q4``).

La config del dueno no se toca: la variante reescribe la DERIVADA con reemplazos de
texto exactos en los prompts de los agentes (``CAMBIOS``) y unos cambios de
estructura (``estructura``). Cada reemplazo dice en que agentes tiene que estar su
texto; si en alguno no aparece, ``aplicar`` lo devuelve en ``faltan`` y el que llama
no escribe la config (nada de reemplazos silenciosos).

Puntos (los numeros van en la fila ``variante``):

1. Nombres reales de opencode 2.4.2: ``task`` -> ``subagent``, ``subagent_type`` ->
   ``agent``, ``bash`` -> ``shell``, "Emit JSON tool calls" -> "Emit tool calls". 1b:
   las herramientas de archivos toman ``path`` (el esquema que manda opencode 2.4.2;
   el prompt del dueno dice ``filePath``).
2. Builder: los subagentes corren en segundo plano; tras el lote, terminar el turno
   y esperar los ``<background-result>``.
3. Builder: regla de tamano (1-2 archivos existentes los edita el; archivo nuevo o
   3+ archivos, lote).
4. Makefile/entorno solo si existe; si no, el comando del README, sin crear
   infraestructura.
5. Encargos acotados al archivo/modulo y estado inicial de la suite; una falla previa
   no es del subagente; nada de ``git stash``/``checkout``/reset.
6. Mini coder: la profundidad, solo en archivos de interfaz/contenido visual.
7. Los agentes de fabrica ``explore`` y ``general``, apagados (``disable``).
8. ``agi_mini_coder`` puede lanzar solo ``agi_explore`` (permiso ``subagent``) y
   ``experimental.subagent_depth`` 2 (opencode 2.4.2 corta el anidado en 1).
9. Los subagentes sin Code Mode (``execute`` y su catalogo ``automation_*``,
   ``opencode_*``), ``question``, ``webfetch`` ni ``websearch``; el builder sin
   Code Mode (conserva ``subagent``). ``opencode_worktree_remove`` queda: su
   permiso es ``edit``.
"""

from __future__ import annotations

import copy
import difflib
import json
from dataclasses import dataclass

CONSTRUCTORES = ("build", "build_low", "build_high")
PLANES = ("plan", "plan_nothink")
FABRICA = ("explore", "general")
# Code Mode: ``execute`` y su catalogo; con ``execute`` negado opencode 2.4.2 ofrece
# el catalogo suelto (automation_*, opencode_*: worktrees, sesiones, MCP), asi que
# se niega todo (tanda opencode del 08-12, fila "variante e2e").
# opencode_worktree_remove queda: su permiso es "edit" (no se puede negar sin
# negar edit).
SIN_CODE_MODE = ("execute", "automation_*", "opencode_*")
QUEDA_CON_EDIT = ("opencode_worktree_remove",)
SIN_CATALOGO = (*SIN_CODE_MODE, "question", "webfetch", "websearch")
MINI = "agi_mini_coder"
CONSTRUCTOR = "build"
PROFUNDIDAD = 2
EXPLORADOR = "agi_explore"


@dataclass(frozen=True)
class Cambio:
    punto: str
    agentes: tuple[str, ...]
    viejo: str
    nuevo: str
    todas: bool = False


_SIN_PREVIA = ("A failure that already existed before your change is not yours: "
               "report it in one line and finish. Never `git stash`, `git checkout` "
               "or reset; never touch files outside your assignment.")
_SIN_INFRA = ("use the command the repo documents (README) and do NOT create a "
              "Makefile, venv or other infrastructure unless the task asks for it")

CAMBIOS: tuple[Cambio, ...] = (
    # 1: nombres de herramientas y parametros
    Cambio("1", CONSTRUCTORES,
           "`task` takes `description`, `prompt` and `subagent_type`",
           "`subagent` takes `description`, `prompt` and `agent`"),
    Cambio("1", PLANES,
           "`task` takes `description`, `prompt` and `subagent_type`. File tools use "
           "`filePath`.",
           "`subagent` takes `description`, `prompt` and `agent`. File tools use "
           "`path`."),
    Cambio("1", ("build_nothink",),
           "`task` takes `description`, `prompt` and `subagent_type`",
           "`subagent` takes `description`, `prompt` and `agent`"),
    Cambio("1", ("build_nothink",),
           "emit the JSON calls to the tools (`task`/`edit`/`bash`)",
           "emit the calls to the tools (`subagent`/`edit`/`shell`)"),
    Cambio("1", ("build",),
           "Emit JSON tool calls (`task`/`edit`/`bash`)",
           "Emit tool calls (`subagent`/`edit`/`shell`)"),
    Cambio("1", ("build",), "run `ast-map` via bash", "run `ast-map` via `shell`"),
    Cambio("1", CONSTRUCTORES, "loose background commands in bash:",
           "loose background commands in `shell`:"),
    Cambio("1", (*CONSTRUCTORES, "build_nothink", *PLANES, "agi_sculptor"),
           "`task`", "`subagent`", todas=True),
    Cambio("1", (MINI,),
           "the `task` tool takes `description`, `prompt` and `subagent_type`",
           "the `subagent` tool takes `description`, `prompt` and `agent`"),
    Cambio("1", ("agi_test_loop", "build_nothink"), "loose bash commands like",
           "loose `shell` commands like"),
    Cambio("1", ("build_nothink",), "by hand in bash", "by hand in `shell`",
           todas=True),
    # 1b: path, no filePath
    Cambio("1b", (*CONSTRUCTORES, "agi_explore"),
           "File tools use `filePath`, NEVER `path`, `file` nor `fullPath`.",
           "File tools use `path`, NEVER `filePath`, `file` nor `fullPath`."),
    Cambio("1b", CONSTRUCTORES,
           "`filePath` AND `content`. Sending without `content` or empty `filePath`",
           "`path` AND `content`. Sending without `content` or empty `path`"),
    Cambio("1b", (MINI, "agi_test_loop"),
           "ile tools use `filePath`, NEVER `path`, `file` nor `fullPath`. `write` "
           "ALWAYS needs both keys together —`filePath` AND `content`—",
           "ile tools use `path`, NEVER `filePath`, `file` nor `fullPath`. `write` "
           "ALWAYS needs both keys together —`path` AND `content`—"),
    Cambio("1b", ("build_nothink", "coach"), "`filePath`", "`path`", todas=True),
    Cambio("1b", ("agi_art_director",),
           "with the `filePath` parameter on the path you received (NEVER path, file "
           "nor fullPath)",
           "with the `path` parameter on the path you received (NEVER filePath, file "
           "nor fullPath)"),
    Cambio("1b", ("agi_vision_inspector",),
           "with the filePath parameter on the path you received (NEVER path, file "
           "nor fullPath)",
           "with the `path` parameter on the path you received (NEVER filePath, file "
           "nor fullPath)"),
    Cambio("1b", ("agi_vision_inspector",), "a file path (filePath)",
           "a file path (`path`)"),
    # 2: segundo plano
    Cambio("2", ("build",),
           "3. PARALLEL BATCHES: Turn = N `subagent` calls fired together (aim for "
           "batches of 4-10).",
           "3. PARALLEL BATCHES: Turn = N `subagent` calls fired together (aim for "
           "batches of 4-10). Subagents run in the background: after firing a batch, "
           "end your turn and wait for every `<background-result>`; until all have "
           "reported, do not touch the assigned files or run git/tests on them."),
    Cambio("2", CONSTRUCTORES[1:],
           "2. BATCHES: Fire parallel `subagent` batches (up to 10 per batch).",
           "2. BATCHES: Fire parallel `subagent` batches (up to 10 per batch). They "
           "run in the background: after a batch, end your turn and wait for every "
           "`<background-result>`; until all report, do not touch their files or run "
           "git/tests on them."),
    Cambio("2", ("build_nothink",),
           "A BATCH = a TURN = N `subagent` calls fired together. Aim for 10 per "
           "batch (hard cap 10).",
           "A BATCH = a TURN = N `subagent` calls fired together. Aim for 10 per "
           "batch (hard cap 10).\nSubagents run in the background: after firing a "
           "batch, end your turn and wait for every `<background-result>`; until all "
           "have reported, do not touch the assigned files or run git/tests on them."),
    # 3: regla de tamano
    Cambio("3", (*CONSTRUCTORES, "build_nothink"),
           "You orchestrate: you hand out work and verify. You do not write code.",
           "You orchestrate: you hand out work and verify. You do not write code, "
           "except the small edits the size rule in 1 gives you."),
    Cambio("3", ("build",),
           "1. FILE DISPATCH: If file exists -> edit surgically with `edit`. If "
           "nonexistent -> delegate: test -> `agi_test_loop`, anything else -> "
           "`agi_mini_coder`.",
           "1. FILE DISPATCH (size rule): change in 1-2 existing files -> do it "
           "yourself, surgically, with `edit`. New file, or 3+ independent files -> "
           "delegate them in one batch: test -> `agi_test_loop`, anything else -> "
           "`agi_mini_coder`. Do not delegate verification nobody asked for."),
    Cambio("3", CONSTRUCTORES[1:],
           "1. FILE DISPATCH: Exists -> `edit`. Nonexistent -> delegate to "
           "`agi_mini_coder` or `agi_test_loop`.",
           "1. FILE DISPATCH (size rule): 1-2 existing files -> `edit` them yourself. "
           "New file, or 3+ independent files -> one batch to `agi_mini_coder` or "
           "`agi_test_loop`. Do not delegate verification nobody asked for."),
    Cambio("3", ("build_nothink",),
           "- YES -> you edit it yourself with `edit`, surgically (a one-line fix is "
           "yours).",
           "- YES, and the change touches 1-2 files -> you edit them yourself with "
           "`edit`, surgically. 3+ independent files -> one batch, one subagent per "
           "file."),
    Cambio("3", ("build_nothink",),
           "A `write` on a nonexistent file is the sign you skipped this rule.",
           "A `write` on a nonexistent file is the sign you skipped this rule.\n"
           "Do not delegate verification nobody asked for."),
    # 4: Makefile y entorno solo si existen
    Cambio("4", CONSTRUCTORES,
           "- The Makefile is the ONLY interface allowed to operate services or tests "
           "(`make dev`, `make test`, `make test-unit`, `make test-e2e`, `make lint`, "
           "`make down`).",
           "- If the repo has a Makefile, it is the ONLY interface allowed to operate "
           "services or tests (`make dev`, `make test`, `make test-unit`, "
           "`make test-e2e`, `make lint`, `make down`). If it has none, "
           + _SIN_INFRA + "."),
    Cambio("4", CONSTRUCTORES,
           "- If none exists, create it LOCAL TO THE PROJECT on first use:",
           "- If none exists and the task needs new dependencies, create it LOCAL TO "
           "THE PROJECT on first use:"),
    Cambio("4", ("build_nothink",),
           "- The Makefile is the ONLY interface allowed to operate the system.",
           "- If the repo has a Makefile, it is the ONLY interface allowed to operate "
           "the system; if it has none, " + _SIN_INFRA + "."),
    Cambio("4", ("build_nothink",),
           "- If there is none, it gets created LOCAL TO THE PROJECT on first use,",
           "- If there is none and the task needs new dependencies, it gets created "
           "LOCAL TO THE PROJECT on first use,"),
    Cambio("4", ("agi_test_loop",),
           "The Makefile is the ONLY interface allowed to operate services or tests.",
           "If the repo has a Makefile, it is the ONLY interface allowed to operate "
           "services or tests; if it has none, " + _SIN_INFRA + "."),
    Cambio("4", (MINI, "agi_test_loop"),
           "If there is none, create it LOCAL TO THE PROJECT:",
           "If there is none and the task needs new dependencies, create it LOCAL TO "
           "THE PROJECT:"),
    # 5: encargos acotados; fallas previas
    Cambio("5", ("build",),
           "2. ASSIGNMENT WRITING: `subagent` prompt says WHAT to do (contracts, "
           "signatures, exit-0 criteria), NEVER full code transcription.",
           "2. ASSIGNMENT WRITING: `subagent` prompt says WHAT to do (contracts, "
           "signatures, exit-0 criteria scoped to the assigned file/module, never "
           "'the whole suite green'), NEVER full code transcription. State the "
           "suite's known initial state (e.g. which tests already fail)."),
    Cambio("5", CONSTRUCTORES[1:],
           "do not touch their files or run git/tests on them.",
           "do not touch their files or run git/tests on them. Each assignment: "
           "acceptance criterion scoped to its file/module (never 'the whole suite "
           "green') plus the suite's known initial state."),
    Cambio("5", ("build_nothink",),
           "and an acceptance criterion that ends in exit 0.",
           "and an acceptance criterion that ends in exit 0, scoped to that "
           "file/module (never 'the whole suite green'), plus the suite's known "
           "initial state (which tests already fail)."),
    Cambio("5", (MINI,),
           "Full `make test` / `npx playwright` runs belong to the caller.",
           "Full `make test` / `npx playwright` runs belong to the caller.\n\n"
           "🧱 PRE-EXISTING FAILURES: " + _SIN_PREVIA),
    Cambio("5", ("agi_test_loop",),
           "Do NOT go test the rest of the project or 'make the most of the trip' to "
           "improve other things.",
           "Do NOT go test the rest of the project or 'make the most of the trip' to "
           "improve other things.\n" + _SIN_PREVIA),
    # 6: profundidad acotada
    Cambio("6", (MINI,),
           "- **Scope of DEPTH inside your file: NOT strict — this is where you're "
           "expected to do more.**",
           "- **Scope of DEPTH inside your file: NOT strict for interface and "
           "visual-content files — this is where you're expected to do more.** For "
           "mechanical changes (rename, constant, config, test) do the minimum that "
           "meets the contract."),
)


def _subagente(ag: dict) -> bool:
    return ag.get("mode") == "subagent"


def estructura(config: dict) -> dict[str, list[str]]:
    """Puntos 7, 8 y 9 sobre ``config`` (en el lugar); por agente, los puntos."""
    agentes = config.setdefault("agent", {})
    hechos: dict[str, list[str]] = {}
    for nombre in FABRICA:
        agentes[nombre] = {**agentes.get(nombre, {}), "disable": True}
        hechos.setdefault(nombre, []).append("7")
    mini = agentes.get(MINI)
    if mini is not None and EXPLORADOR in agentes:
        herr = mini.get("tools") or {}
        herr.pop("task", None)
        herr.pop("subagent", None)
        perm = mini.setdefault("permission", {})
        perm["subagent"] = {"*": "deny", EXPLORADOR: "allow"}
        # opencode 2.4.2 corta los subagentes anidados con "Subagent depth limit
        # reached (1). Increase experimental.subagent_depth": es global, pero solo
        # el mini coder tiene permiso de delegar
        config.setdefault("experimental", {})["subagent_depth"] = PROFUNDIDAD
        hechos.setdefault(MINI, []).append("8")
    if CONSTRUCTOR in agentes:
        perm = agentes[CONSTRUCTOR].setdefault("permission", {})
        for h in SIN_CODE_MODE:
            perm[h] = "deny"
        hechos.setdefault(CONSTRUCTOR, []).append("9")
    for nombre, ag in agentes.items():
        if _subagente(ag):
            perm = ag.setdefault("permission", {})
            for h in SIN_CATALOGO:
                perm[h] = "deny"
            hechos.setdefault(nombre, []).append("9")
    return hechos


def aplicar(config: dict, cambios: tuple[Cambio, ...] = CAMBIOS,
            ya: list[str] | None = None
            ) -> tuple[dict, dict[str, list[str]], list[str]]:
    """(config con la variante, puntos por agente, faltan). ``faltan`` dice que texto
    no aparecio en que agente; si no esta vacio la config no se tiene que usar. Un
    cambio cuyo texto nuevo ya esta (la config del dueno editada el 08-12) no se
    vuelve a aplicar: va a ``ya``."""
    out = copy.deepcopy(config)
    agentes = out.setdefault("agent", {})
    hechos: dict[str, list[str]] = {}
    faltan: list[str] = []
    for c in cambios:
        for nombre in c.agentes:
            ag = agentes.get(nombre)
            prompt = (ag or {}).get("prompt")
            if isinstance(prompt, str) and c.nuevo in prompt and (
                    c.todas and c.viejo not in prompt or not c.todas):
                if ya is not None:
                    ya.append(f"{nombre} {c.punto}")
                continue
            if not isinstance(prompt, str) or c.viejo not in prompt:
                faltan.append(f"{nombre} punto {c.punto}: no aparece "
                              f"{c.viejo[:70]!r}")
                continue
            ag["prompt"] = (prompt.replace(c.viejo, c.nuevo) if c.todas
                            else prompt.replace(c.viejo, c.nuevo, 1))
            if c.punto not in hechos.setdefault(nombre, []):
                hechos[nombre].append(c.punto)
    for nombre, puntos in estructura(out).items():
        hechos.setdefault(nombre, []).extend(p for p in puntos
                                             if p not in hechos.get(nombre, []))
    return out, hechos, faltan


def diff(original: dict, variante: dict) -> str:
    """Prompt y resto del agente, original contra variante, por agente."""
    partes = []
    a0, a1 = original.get("agent") or {}, variante.get("agent") or {}
    for nombre in sorted(set(a0) | set(a1)):
        x, y = a0.get(nombre) or {}, a1.get(nombre) or {}
        for que, vx, vy in (
                ("prompt", x.get("prompt") or "", y.get("prompt") or ""),
                ("resto", json.dumps({k: v for k, v in x.items() if k != "prompt"},
                                     indent=2, ensure_ascii=False, sort_keys=True),
                 json.dumps({k: v for k, v in y.items() if k != "prompt"},
                            indent=2, ensure_ascii=False, sort_keys=True))):
            if vx == vy:
                continue
            vx, vy = vx + "\n", vy + "\n"
            partes += difflib.unified_diff(
                vx.splitlines(keepends=True), vy.splitlines(keepends=True),
                f"dueño/{nombre}/{que}", f"q4/{nombre}/{que}", n=1)
    return "".join(partes)


def fila(hechos: dict[str, list[str]], faltan: list[str],
         ya: list[str] | None = None) -> str:
    lista = "; ".join(f"{a} [{', '.join(p)}]" for a, p in sorted(hechos.items()))
    if ya:
        por: dict[str, int] = {}
        for x in ya:
            por[x.split()[0]] = por.get(x.split()[0], 0) + 1
        lista += (f"; ya aplicados en la config del dueño {len(ya)} "
                  f"{dict(sorted(por.items()))}")
    if faltan:
        return (f"variante     MAL q4: {len(faltan)} textos que no aparecen en la "
                f"config del dueño, no se escribe: {' | '.join(faltan)}")
    return f"variante     ok  q4: {lista}"
