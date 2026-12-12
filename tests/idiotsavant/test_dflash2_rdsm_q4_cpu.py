# SPDX-License-Identifier: Apache-2.0
"""The unattended DFlash2 retraining against the rdsm model (dflash2_rdsm_q4.py), on
CPU: the scaffolding, not the work.

What it guards:

* resume: a stage with a mark is skipped on relaunch; ``entradas`` (disk and board
  again) and ``resumen`` always run;
* a real run stops at the first MAL; a dry run (``--seco``) goes on with the stages
  that do not depend on a failed one and returns the failed list;
* the SWE-rebench source of the 27B recipe: bank lines to agent items, the eval bank
  held out whole, captured with the declared opencode profile (coder) and its seed;
* the opencode source keeps only the rdsm runs (``--opencode-corridas``);
* the commands it would launch: capture against rdsm with the candidate's keys,
  training from exp2 into a ``q4-dflash2-v2-*`` folder that the trainer accepts (never
  the published draft nor exp2), ``--retomar`` only with a checkpoint, and the
  measurement with the same sampling for both drafts.

    lanzar_q4.py pruebas test_dflash2_rdsm_q4_cpu.py --cpu --fondo
"""

import argparse
import json
import pathlib
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import captura_dflash2_q4 as C  # noqa: E402
import dflash2_datos as D  # noqa: E402
import dflash2_rdsm_q4 as M  # noqa: E402


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)

    def etapa(self, fase, tope):
        pass


def _corrida(tmp_path, seco=False):
    a = M.parser().parse_args(["--seco"] if seco else [])
    datos = tmp_path / "datos"
    (datos / "t").mkdir(parents=True)
    c = M.Corrida(a, datos)
    c.panel = _Panel()
    return c


def test_resume_skips_marked_stages_but_inputs_and_summary(tmp_path):
    c = _corrida(tmp_path)
    assert M.pendientes(c) == list(M.NOMBRES)
    for n in ("entradas", "preparar", "planear"):
        c.marcar(n, {"texto": "x"})
    assert M.pendientes(c) == ["entradas", "capturar", "entrenar", "medir_exp2",
                               "medir_nuevo", "resumen"]
    for n in M.NOMBRES:
        c.marcar(n, {"texto": "x"})
    assert M.pendientes(c) == ["entradas", "resumen"]
    assert json.loads(c.marca("planear").read_text())["etapa"] == "planear"


def _falsas(monkeypatch, falla):
    llamadas = []

    def hacer(nombre):
        def f(c, tope):
            llamadas.append(nombre)
            if nombre == falla:
                raise SystemExit(f"{nombre} broke")
            return "bien", {}
        return f

    monkeypatch.setattr(M, "FUNCIONES", {n: hacer(n) for n in M.NOMBRES})
    return llamadas


def test_real_run_stops_at_first_mal_and_marks_what_passed(tmp_path, monkeypatch):
    c = _corrida(tmp_path)
    llamadas = _falsas(monkeypatch, "capturar")
    with pytest.raises(SystemExit, match="capturar"):
        M.correr(c)
    assert llamadas == ["entradas", "preparar", "planear", "capturar"]
    assert c.hecha("planear") and not c.hecha("capturar")
    assert any(f.startswith("capturar") and " MAL " in f for f in c.panel.filas)
    # relaunch: the marked stages are skipped, capture runs again
    llamadas.clear()
    with pytest.raises(SystemExit):
        M.correr(c)
    assert llamadas == ["entradas", "capturar"]


def test_dry_run_goes_on_and_lists_failures(tmp_path, monkeypatch):
    c = _corrida(tmp_path, seco=True)
    llamadas = _falsas(monkeypatch, "capturar")
    falladas = M.correr(c)
    # entrenar and medir_nuevo depend on the capture; medir_exp2 and resumen not
    assert falladas == ["capturar", "entrenar", "medir_nuevo"]
    assert llamadas == ["entradas", "preparar", "planear", "capturar", "medir_exp2",
                        "resumen"]
    assert not c.hecha("capturar") and not c.hecha("medir_exp2")


def test_dry_run_resume_check_with_fake_marks(tmp_path):
    c = _corrida(tmp_path, seco=True)
    texto, _ = M.reanudar_en_seco(c)
    assert "capturar" in texto
    assert not c.marcas.exists()          # fake marks live in their own folder


def test_swe_bank_to_held_out_agent_items_with_coder_profile(tmp_path):
    import perfiles_q4 as PF

    banco = tmp_path / "eval.jsonl"
    filas = [{"id": f"t{k}", "repo": f"org/r{k}", "messages": [
        {"role": "user", "content": "fix it"}], "tools": [{"type": "function"}]}
        for k in range(2)]
    banco.write_text("\n".join(json.dumps(f) for f in filas))
    vistos = []

    def prompt_de(mensajes, herramientas):
        vistos.append((mensajes, herramientas))
        return [1, 2, 3]

    items = D.de_swe(banco, prompt_de, True)
    assert [x.id for x in items] == ["swe-t0", "swe-t1"]
    assert all(x.grupo == "agente" and x.apartado and x.resp is None for x in items)
    assert [x.tarea for x in items] == ["org/r0", "org/r1"]
    assert vistos[0][1] == [{"type": "function"}]
    a = C.parser().parse_args(["planear"])
    assert C.perfil_de(items[0], a) == ("coder", "declared")
    assert C.muestreo_de(items[0], a) == {
        **PF.PERFILES_OPENCODE["coder"]["muestreo"],
        "seed": PF.semilla_de("swe-t0", C.SEMILLA)}


def test_opencode_source_keeps_only_the_rdsm_runs(tmp_path):
    for corrida in ("base+q4-w4r368-ple4+qwen4", "dflash+engine_q4-rdsm-w4r368-ple4"):
        d = tmp_path / corrida / "sesiones" / "tarea"
        d.mkdir(parents=True)
        sse = 'data: {"prompt_token_ids": [1, 2]}\n'
        (d / "pedidos.jsonl").write_text(json.dumps({
            "ruta": "/v1/chat/completions", "estado": 200, "sse": sse,
            "respuesta": {"token_ids": [len(corrida)]}}))
    todos, _ = D.de_opencode(tmp_path)
    solo, cuenta = D.de_opencode(tmp_path, M.CORRIDAS_RDSM)
    assert len(todos) == 2 and len(solo) == 1 and cuenta["archivos"] == 1


def test_commands_target_rdsm_from_exp2_into_a_new_folder(tmp_path):
    import entrenar_dflash2_q4 as E

    c = _corrida(tmp_path)
    cap = M.cmd_captura(c)
    assert cap[2] == "capturar" and "--llaves-candidata" in cap
    assert cap[cap.index("--modelo") + 1] == str(c.datos / M.MODELO)
    a = C.parser().parse_args(cap[2:])
    assert a.llaves_candidata and a.salida == str(c.captura)
    ent = M.cmd_entrenar(c, 3600)
    resto = ent[ent.index("--") + 1:]
    e = E.parser().parse_args(resto)
    assert e.borrador == str(c.datos / M.EXP2) and not e.retomar
    assert e.cabeza == str(c.datos / M.MODELO / "cabeza")
    E.revisar_salida(pathlib.Path(e.salida), pathlib.Path(e.borrador), c.datos)
    for malo in (c.datos / "q4-dflash2", c.datos / M.EXP2):
        with pytest.raises(SystemExit):
            E.revisar_salida(malo, pathlib.Path(e.borrador), c.datos)
    c.nuevo.mkdir(parents=True)
    (c.nuevo / "punto.pt").write_bytes(b"")
    assert "--retomar" in M.resto_entrenar(c)
    m1, m2 = M.cmd_medir(c, c.exp2), M.cmd_medir(c, c.nuevo)
    sin = [x for x in m1 if x != str(c.exp2)]
    assert sin == [x for x in m2 if x != str(c.nuevo)]       # same sampling and K
    assert m1[m1.index("--muestreo") + 1] == "opencode"


def test_summary_reads_both_measurements(tmp_path):
    c = _corrida(tmp_path)
    fila = {"tokens_por_paso": "3.5", "tpp_prosa": "2.1", "tpp_agente": "4.2",
            "fecha": "2026-12-12 10:00:00"}
    texto, datos = M.fila_de_medicion(fila, c.nuevo)
    assert "total 3.5" in texto and datos["tpp"]["agente"] == "4.2"
    with pytest.raises(SystemExit):
        M.fila_de_medicion({"tpp_prosa": "1"}, c.nuevo)
    c.marcar("medir_exp2", {"tpp": datos["tpp"]})
    c.marcar("medir_nuevo", {"tpp": datos["tpp"]})
    texto, _ = M.resumen(c, 60)
    assert str(c.nuevo) in texto and "exp2 total 3.5" in texto
    assert json.loads((c.salida / "resumen.json").read_text())["nuevo"]["total"] \
        == "3.5"


def test_cli_defaults():
    a = M.parser().parse_args([])
    assert isinstance(a, argparse.Namespace)
    assert (a.n_entreno + a.n_eval, a.max_tokens) == (840, 4096)
    assert M.TOPE_TOTAL == 24 * 3600 and M.TOPE_SECO <= 300
