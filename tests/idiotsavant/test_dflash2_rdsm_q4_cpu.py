# SPDX-License-Identifier: Apache-2.0
"""The DFlash2 rounds against the rdsm model (dflash2_rdsm_q4.py), on CPU: the
scaffolding, not the work.

What it guards:

* the written adopt/discard rule (dflash2_vueltas.decidir): adopt only if the agent
  average with opencode sampling drops at most ``tol_agente`` and the generic
  average rises at least ``margen_generico``; stop (no decision) without enough
  measured requests per type or with MAL requests;
* resume by round and stage: marked stages are skipped, ``entradas`` and ``resumen``
  always run, nothing of a later round runs after a round that did not adopt, and
  each round starts from the last adopted draft;
* a real run stops at the first MAL; a dry run goes on and lists the failures;
* the held-out measurement bank (fixed, never trained) and the accumulated training
  set (base capture + every round, refusing a held-out sample not marked as such);
* the new generic sources (dflash2_genericos.py): filters, fixed seed, the long
  documents in range without repeated files, held-out first and the rest round-robin
  across rounds, and their capture items with the declared profile;
* per-stage disk and RAM limits; the commands it would launch.

    lanzar_q4.py pruebas --tanda dflash2_rdsm --cpu --fondo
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
import dflash2_genericos as G  # noqa: E402
import dflash2_rdsm_q4 as M  # noqa: E402
import dflash2_vueltas as V  # noqa: E402


class _Panel:
    def __init__(self):
        self.filas = []

    def anotar(self, texto):
        self.filas.append(texto)

    def etapa(self, fase, tope):
        pass


def _corrida(tmp_path, *args):
    a = M.parser().parse_args(list(args))
    datos = tmp_path / "datos"
    (datos / "t").mkdir(parents=True, exist_ok=True)
    c = M.Corrida(a, datos)
    c.panel = _Panel()
    return c


def _medicion(agente, gen, n=3, malos=0, falta=None):
    p = {"agente": agente, "codigo": gen, "prosa": gen, "10k": gen}
    if falta:
        p.pop(falta)
    cuenta = {t: (0 if t == falta else n) for t in V.TIPOS}
    return {"promedios": {m: dict(p) for m in V.MUESTREOS},
            "n": {m: dict(cuenta) for m in V.MUESTREOS}, "malos": malos}


# ----------------------------------------------------------------- the rule


def test_rule_adopts_only_within_agent_tolerance_and_over_generic_margin():
    vig = _medicion(4.00, 2.40)
    assert V.decidir(vig, _medicion(3.95, 2.50))["decision"] == "adoptar"
    # exactly at the limits still adopts
    assert V.decidir(vig, _medicion(3.90, 2.45))["decision"] == "adoptar"
    # agent drops more than the tolerance
    d = V.decidir(vig, _medicion(3.85, 2.80))
    assert d["decision"] == "descartar" and "baja mas que" in d["motivo"]
    # generic does not rise enough
    d = V.decidir(vig, _medicion(4.20, 2.44))
    assert d["decision"] == "descartar" and "no llega a" in d["motivo"]
    # the parameters travel with the decision
    d = V.decidir(vig, _medicion(3.95, 2.50), tol_agente=0.01)
    assert d["decision"] == "descartar"
    assert d["parametros"] == {"tol_agente": 0.01, "margen_generico": 0.05,
                               "min_por_tipo": 2, "muestreo": "opencode"}


def test_rule_uses_opencode_sampling_and_equal_weight_per_generic_type():
    vig, can = _medicion(4.0, 2.4), _medicion(4.0, 2.4)
    can["promedios"]["greedy"] = {t: 9.0 for t in V.TIPOS}      # greedy is ignored
    assert V.decidir(vig, can)["decision"] == "descartar"
    can["promedios"]["opencode"]["10k"] = 2.4 + 0.15             # +0.05 on average
    d = V.decidir(vig, can)
    assert d["decision"] == "adoptar"
    assert d["cifras"]["delta_generico"] == pytest.approx(0.05)


def test_rule_stops_when_in_doubt():
    vig = _medicion(4.0, 2.4)
    d = V.decidir(vig, _medicion(4.0, 3.0, n=1))
    assert d["decision"] == "parar" and "minimo 2" in d["motivo"]
    d = V.decidir(vig, _medicion(4.0, 3.0, falta="10k"))
    assert d["decision"] == "parar" and "10k" in d["motivo"]
    d = V.decidir(_medicion(4.0, 2.4, malos=1), _medicion(4.0, 3.0))
    assert d["decision"] == "parar" and "MAL" in d["motivo"]


def test_summary_of_a_measurement_counts_only_ok_requests():
    rs = [{"id": "a", "tipo": "agente", "muestreo": "opencode", "tpp": 4.0,
           "ok": True},
          {"id": "b", "tipo": "agente", "muestreo": "opencode", "tpp": 2.0,
           "ok": True},
          {"id": "c", "tipo": "agente", "muestreo": "opencode", "tpp": 9.0,
           "ok": False},
          {"id": "a", "tipo": "agente", "muestreo": "greedy", "tpp": 5.0,
           "ok": True}]
    r = V.resumir(rs)
    assert r["promedios"]["opencode"]["agente"] == 3.0
    assert r["promedios"]["greedy"]["agente"] == 5.0
    assert r["n"]["opencode"]["agente"] == 2 and r["malos"] == 1
    assert "prosa" not in r["promedios"]["opencode"]


def test_round_report_has_the_table_rule_and_decision():
    vig, can = _medicion(4.0, 2.4), _medicion(3.95, 2.5)
    d = V.decidir(vig, can)
    texto = V.informe(1, "vig", "cand", vig, can, d, {"Captura": "x"})
    assert "| opencode | agente | 3 | 4.00 | 3.95 | -0.05 |" in texto
    assert "generico (media)" in texto and "Decision: adoptar" in texto
    assert "0.1" in texto and "0.05" in texto
    d = V.decidir(vig, _medicion(3.0, 2.5))
    assert "se descarta y la corrida termina" in V.informe(1, "v", "c", vig, can, d,
                                                           {})


# ----------------------------------------------------------------- resume


def test_stages_resume_by_round_and_stop_after_a_round_that_did_not_adopt(tmp_path):
    c = _corrida(tmp_path)
    todas = [cl for cl, *_ in M.etapas(2)]
    assert M.pendientes(c) == todas
    assert todas[:4] == list(M.GLOBALES) and todas[-1] == "resumen"
    assert todas[4:11] == [f"v1/{n}" for n in M.POR_VUELTA]
    for n in M.GLOBALES:
        c.marcar(n, {"texto": "x"})
    for n in M.POR_VUELTA[:3]:
        c.marcar(f"v1/{n}", {"texto": "x"})
    assert M.pendientes(c)[:2] == ["entradas", "v1/entrenar"]
    assert c.vigente(1) == c.vigente0
    for n in M.POR_VUELTA[3:]:
        c.marcar(f"v1/{n}", {"texto": "x", "decision": "adoptar"})
    assert c.vigente(2) == c.candidato(1)
    assert M.pendientes(c) == ["entradas", *[f"v2/{n}" for n in M.POR_VUELTA],
                               "resumen"]
    c.marcar("v1/decidir", {"texto": "x", "decision": "descartar"})
    assert M.pendientes(c) == ["entradas", "resumen"]
    assert c.vigente(2) == c.vigente0
    assert M.parada(c) == (1, "descartar")


def test_dry_run_resume_check_with_fake_marks(tmp_path):
    c = _corrida(tmp_path, "--seco")
    texto, _ = M.reanudar_en_seco(c)
    assert "v2/acumular" in texto and "q4-dflash2-v2-rdsm-v1" in texto
    assert not c.marcas.exists()          # fake marks live in their own folder


def _falsas(monkeypatch, falla=None, decisiones=None):
    llamadas = []
    decisiones = decisiones or {}

    def hacer(nombre):
        def f(c, k, tope):
            cl = M.clave(nombre, k)
            llamadas.append(cl)
            if cl == falla:
                raise SystemExit(f"{cl} broke")
            if nombre == "decidir":
                return "dec", {"decision": decisiones.get(k, "adoptar")}
            return "bien", {}
        return f

    monkeypatch.setattr(M, "FUNCIONES", {n: hacer(n) for n in M.TOPES})
    monkeypatch.setattr(M, "revisar_topes", lambda c, n, k: "")
    return llamadas


def test_real_run_stops_at_first_mal_and_resumes_there(tmp_path, monkeypatch):
    c = _corrida(tmp_path)
    llamadas = _falsas(monkeypatch, "v1/capturar")
    with pytest.raises(SystemExit, match="v1/capturar"):
        M.correr(c)
    assert llamadas[-2:] == ["v1/planear", "v1/capturar"]
    assert c.hecha("v1/planear") and not c.hecha("v1/capturar")
    llamadas2 =_falsas(monkeypatch, decisiones={1: "adoptar", 2: "descartar"})
    M.correr(c)
    assert llamadas2[:2] == ["entradas", "v1/capturar"]
    assert llamadas2[-1] == "resumen" and "v2/decidir" in llamadas2


def test_a_discarded_round_ends_the_run(tmp_path, monkeypatch):
    c = _corrida(tmp_path, "--vueltas", "3")
    llamadas = _falsas(monkeypatch, decisiones={1: "adoptar", 2: "descartar"})
    M.correr(c)
    assert "v2/decidir" in llamadas and not any(x.startswith("v3/")
                                                for x in llamadas)
    assert any("v3/planear" in f and "no se corre" in f for f in c.panel.filas)
    assert llamadas[-1] == "resumen"


def test_dry_run_goes_on_and_lists_failures(tmp_path, monkeypatch):
    c = _corrida(tmp_path, "--seco")
    llamadas = _falsas(monkeypatch, "v1/capturar")
    falladas = M.correr(c)
    assert falladas[:5] == ["v1/capturar", "v1/acumular", "v1/entrenar",
                            "v1/medir_candidato", "v1/decidir"]
    assert "v1/medir_vigente" in llamadas and llamadas[-1] == "resumen"


def test_stage_limits_for_disk_and_ram(tmp_path, monkeypatch):
    c = _corrida(tmp_path)
    monkeypatch.setattr(M, "libre_gb", lambda r: 100.0)
    monkeypatch.setattr(M, "ram_disponible_gb", lambda: 10.0)
    assert "RAM 10 GB" in M.revisar_topes(c, "planear", 1)
    with pytest.raises(SystemExit, match="RAM 10 GB disponibles, la etapa declara 12"):
        M.revisar_topes(c, "entrenar", 1)
    # the capture declares what its plan estimated, with --tope-gb as ceiling
    monkeypatch.setattr(M, "libre_gb", lambda r: 50.0)
    c.marcar("v1/planear", {"texto": "x", "gb_estimado": 90.0})
    with pytest.raises(SystemExit, match="puede escribir 40"):
        M.revisar_topes(c, "capturar", 1)
    c.marcar("v1/planear", {"texto": "x", "gb_estimado": 20.0})
    assert "escribe hasta 20" in M.revisar_topes(c, "capturar", 1)
    assert M.disco_necesario(c.a) == 2 * (40 + 2) + 15


# ----------------------------------------------------------------- data


def test_held_out_bank_spreads_agent_lengths_and_maps_generic_types():
    plan = [{"id": f"swe-{k}", "grupo": "agente", "apartado": True,
             "prompt": [1] * (10 + k), "muestreo": {"perfil": "coder"}}
            for k in range(10)]
    plan.append({"id": "swe-train", "grupo": "agente", "apartado": False,
                 "prompt": [1]})
    gen = [{"id": "gc-codigo-a", "grupo": "codigo_suelto", "apartado": True,
            "prompt": [2], "muestreo": {"perfil": "coder"}},
           {"id": "gc-prosa-a", "grupo": "prosa_chat", "apartado": True,
            "prompt": [3], "muestreo": {"perfil": "primary"}},
           {"id": "gc-largo-a", "grupo": "largo", "apartado": True,
            "prompt": [4], "muestreo": {"perfil": "primary"}},
           {"id": "gc-largo-b", "grupo": "largo", "apartado": False, "prompt": [5]}]
    banco = V.banco_medicion(plan, gen, 3)
    ag = [x for x in banco if x["tipo"] == "agente"]
    assert [x["id"] for x in ag] == ["swe-0", "swe-4", "swe-9"]
    assert {x["tipo"]: x["perfil"] for x in banco if x["tipo"] != "agente"} == {
        "codigo": "coder", "prosa": "primary", "10k": "primary"}
    assert "gc-largo-b" not in {x["id"] for x in banco}


def _muestra(carpeta, id_, apartado, grupo="agente"):
    import torch
    from safetensors.torch import save_file

    carpeta.mkdir(parents=True, exist_ok=True)
    save_file({"tokens": torch.zeros(2, dtype=torch.int64)},
              str(carpeta / D.nombre_muestra(id_)),
              metadata={"id": id_, "grupo": grupo, "apartado": apartado})


def test_accumulated_links_base_and_rounds_and_guards_held_out(tmp_path):
    c = _corrida(tmp_path)
    _muestra(c.base_captura, "swe-a", "0")
    _muestra(c.base_captura, "swe-eval", "1")
    _muestra(c.captura(1), "gc-codigo-x", "0", "codigo_suelto")
    _muestra(c.captura(2), "gc-prosa-y", "0", "prosa_chat")
    c.marcar("medicion", {"texto": "x", "ids": ["swe-eval", "gc-largo-z"]})
    texto, d = M.acumular(c, 2, 60)
    assert d["muestras"] == 4 and d["por_fuente"] == {"base": 2, "v1": 1, "v2": 1}
    assert all(p.is_symlink() for p in c.acumulado(2).iterdir())
    assert d["por_grupo"]["agente"] == [1, 1]
    # rebuilt from scratch on resume
    assert M.acumular(c, 2, 60)[1]["muestras"] == 4
    # a held-out sample that is not marked as held out stops the stage
    _muestra(c.captura(1), "gc-largo-z", "0", "largo")
    with pytest.raises(SystemExit, match="banco apartado"):
        M.acumular(c, 1, 60)


def test_generic_bank_held_out_first_then_round_robin():
    textos = {t: [(f"{t} text {k}", f"src#{k}") for k in range(7)] for t in G.TIPOS}
    apart = {"codigo_suelto": 2, "prosa_chat": 2, "largo": 1}
    banco = G.repartir(textos, apart, 2)
    cod = [x for x in banco if x["tipo"] == "codigo_suelto"]
    assert [x["vuelta"] for x in cod] == [0, 0, 1, 2, 1, 2, 1]
    assert all(x["apartado"] == (x["vuelta"] == 0) for x in banco)
    assert {x["perfil"] for x in banco if x["tipo"] != "codigo_suelto"} == {"primary"}
    assert cod[0]["id"].startswith("gc-codigo-") and cod[0]["perfil"] == "coder"
    assert banco == G.repartir(textos, apart, 2)                  # deterministic


def test_generic_filters_english_length_and_no_code_in_prose():
    largo = "Explain how a hash map handles collisions, with an example please."
    assert G.candidato("codigo_suelto", largo, 20, 4000) == largo
    assert G.candidato("codigo_suelto", "short", 20, 4000) is None
    assert G.candidato("codigo_suelto", "Explicá cómo funciona un árbol AVL " * 3,
                       20, 4000) is None
    chino = "这是一个很长的中文问题，关于数据结构和算法的解释" * 3
    assert G.candidato("codigo_suelto", chino, 20, 4000) is None
    msgs = [{"role": "system", "content": "detailed thinking on"},
            {"role": "user", "content": largo + " /think"},
            {"role": "assistant", "content": "..."}]
    assert G.candidato("prosa_chat", msgs, 20, 4000) == largo
    con_codigo = [{"role": "user", "content": largo + "\n```py\nx=1\n```"}]
    assert G.candidato("prosa_chat", con_codigo, 20, 4000) is None


def test_generic_parquet_sampling_is_seeded_and_checks_the_column(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ruta = tmp_path / "x.parquet"
    filas = [f"Write a Python function number {k} that sorts a list of tuples."
             for k in range(40)]
    pq.write_table(pa.table({"input": filas}), ruta, row_group_size=10)
    f = G.FUENTES["opencodeinstruct"]
    a = G.de_parquet("codigo_suelto", f, ruta, 5, 7)
    assert len(a) == 5 and a == G.de_parquet("codigo_suelto", f, ruta, 5, 7)
    assert a != G.de_parquet("codigo_suelto", f, ruta, 5, 8)
    assert all(fuente.startswith("nvidia/OpenCodeInstruct@8f3ba5ba:")
               for _, fuente in a)
    with pytest.raises(SystemExit, match="messages"):
        G.de_parquet("prosa_chat", G.FUENTES["nemotron_v2"], ruta, 5, 7)
    # the perfectblend source keeps only the ultrachat rows and reads from/value
    conv = [[{"from": "human", "value": f"Tell me about the history of city {k}."},
             {"from": "gpt", "value": "..."}] for k in range(20)]
    fuente = ["HuggingFaceH4/ultrachat_200k" if k % 2 else "meta-math/MetaMathQA"
              for k in range(20)]
    ruta2 = tmp_path / "pb.parquet"
    pq.write_table(pa.table({"conversations": conv, "source": fuente}), ruta2,
                   row_group_size=5)
    motivos = {}
    b = G.de_parquet("prosa_chat", G.FUENTES["perfectblend"], ruta2, 20, 7, 20,
                     motivos=motivos)
    assert len(b) == 10 and motivos["filtro"] == 10
    assert all(int(fu.rsplit("#", 1)[1]) % 2 for _, fu in b)


def test_long_documents_in_range_without_repeated_files(tmp_path):
    docs = tmp_path / "docs"
    for k in range(30):
        d = docs / ("idiotsavant" if k % 10 == 0 else "features")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"f{k:02d}.md").write_text(("word " * 1000) + f"end {k}")

    def contar(t):
        return len(t.split())

    def cortar(t, k):
        return " ".join(t.split()[:k])

    out = G.documentos_largos(docs, contar, cortar, 5, 3, 2500, 3200)
    assert len(out) == 5
    vistos = []
    for texto, fuente, tokens in out:
        assert 2500 <= tokens <= 3200
        assert texto.rstrip().split("Question: ")[1] in G.PREGUNTAS
        archivos = fuente[len("fork:"):].split(",")
        assert not any("idiotsavant" in x for x in archivos)
        vistos += archivos
    assert len(vistos) == len(set(vistos))
    assert out == G.documentos_largos(docs, contar, cortar, 5, 3, 2500, 3200)


def test_generic_capture_items_by_round_with_declared_profile(tmp_path):
    import perfiles_q4 as PF

    banco = tmp_path / "banco.jsonl"
    filas = G.repartir({t: [(f"{t} {k}", f"s{k}") for k in range(4)]
                        for t in G.TIPOS},
                       {"codigo_suelto": 1, "prosa_chat": 1, "largo": 1}, 2)
    banco.write_text("".join(json.dumps(x) + "\n" for x in filas))
    vistos = []

    def prompt_de(mensajes, perfil):
        vistos.append(perfil)
        return [1, 2]

    v1 = D.de_genericos(banco, prompt_de, 1, True)
    v2 = D.de_genericos(banco, prompt_de, 2, False)
    solo = D.de_genericos(banco, prompt_de, 0, False)
    assert {x.apartado for x in v2} == {False} and len(solo) == 3
    assert {x.id for x in solo} <= {x.id for x in v1}
    assert not {x.id for x in v1 if not x.apartado} & {x.id for x in v2}
    a = C.parser().parse_args(["planear"])
    prosa = next(x for x in v1 if x.grupo == "prosa_chat")
    assert C.perfil_de(prosa, a) == ("primary", "declared")
    assert C.muestreo_de(prosa, a) == {**PF.PERFILES_OPENCODE["primary"]["muestreo"],
                                       "seed": PF.semilla_de(prosa.id, C.SEMILLA)}
    cod = next(x for x in v1 if x.grupo == "codigo_suelto")
    assert C.perfil_de(cod, a) == ("coder", "declared")
    malo = dict(filas[0], apartado=False)
    banco.write_text(json.dumps(malo) + "\n")
    with pytest.raises(ValueError, match="apartado"):
        D.de_genericos(banco, prompt_de, 0, False)


def test_download_mapping_and_command():
    assert G.fuentes_de("nemotron_v2") == {"codigo_suelto": "opencodeinstruct",
                                           "prosa_chat": "nemotron_v2"}
    assert G.FUENTES["perfectblend"].filtro == ("source", "ultrachat")
    with pytest.raises(SystemExit):
        G.fuentes_de("nemotron_v1")      # its chat split ships empty user turns
    assert "bajar --prosa perfectblend" in G.comando_bajar("perfectblend")
    assert sum(G.FUENTES[n].bytes for n in G.fuentes_de("nemotron_v2").values()) \
        < 5e9


# ----------------------------------------------------------------- commands


def test_commands_train_from_the_current_draft_over_the_accumulated_set(tmp_path):
    import entrenar_dflash2_q4 as E
    import pruebas_q4

    c = _corrida(tmp_path)
    ent = M.cmd_entrenar(c, 1, 3600)
    assert ent[ent.index("--memoria") + 1] == "12G"
    e = E.parser().parse_args(ent[ent.index("--") + 1:])
    assert e.borrador == str(c.vigente0) and e.captura == str(c.acumulado(1))
    assert e.salida == str(c.candidato(1)) and not e.retomar
    E.revisar_salida(pathlib.Path(e.salida), pathlib.Path(e.borrador), c.datos)
    c.marcar("v1/decidir", {"texto": "x", "decision": "adoptar"})
    e2 = E.parser().parse_args(M.resto_entrenar(c, 2))
    assert e2.borrador == str(c.candidato(1))
    c.candidato(2).mkdir(parents=True)
    (c.candidato(2) / "punto.pt").write_bytes(b"")
    assert "--retomar" in M.resto_entrenar(c, 2)
    m1 = M.cmd_medir(c, c.vigente0, c.json_medir(1, "vigente"))
    m2 = M.cmd_medir(c, c.candidato(1), c.json_medir(1, "candidato"))
    cambian = {str(c.vigente0), str(c.candidato(1)), str(c.json_medir(1, "vigente")),
               str(c.json_medir(1, "candidato"))}
    assert [x for x in m1 if x not in cambian] == [x for x in m2 if x not in cambian]
    a = pruebas_q4.parser().parse_args(m1[2:])
    assert a.banco_apartado == str(c.banco_med) and a.muestreo == "greedy"
    cap = C.parser().parse_args(M.cmd_captura(c, 1)[2:])
    assert cap.llaves_candidata and cap.salida == str(c.captura(1))
    pl = C.parser().parse_args(M.cmd_planear(c, c.captura(1), 1, True)[2:])
    assert pl.fuentes == "genericos" and pl.genericos_apartados
    assert pl.esfuerzo_genericos == "high" and pl.genericos_vuelta == 1


def test_measurement_reuse_and_validation(tmp_path):
    c = _corrida(tmp_path)
    c.marcar("v1/decidir", {"texto": "x", "decision": "adoptar"})
    previa = c.json_medir(1, "candidato")
    previa.parent.mkdir(parents=True)
    m = {"borrador": str(c.candidato(1)), "banco": str(c.banco_med), "k": "5",
         **_medicion(4.0, 2.5)}
    previa.write_text(json.dumps(m))
    c.json_medir(2, "vigente").parent.mkdir(parents=True)
    texto, d = M.medir_vigente(c, 2, 60)
    assert "reusada" in texto and d["reusada"] == str(previa)
    assert c.json_medir(2, "vigente").is_file()
    assert M.leer_medicion(c, previa, c.candidato(1), 0)["k"] == "5"
    with pytest.raises(SystemExit, match="borrador"):
        M.leer_medicion(c, previa, c.vigente0, 0)
    with pytest.raises(SystemExit, match="no la escribio"):
        M.leer_medicion(c, previa, c.candidato(1), previa.stat().st_mtime + 10)


def test_cli_defaults():
    a = M.parser().parse_args([])
    assert isinstance(a, argparse.Namespace)
    assert (a.vueltas, a.tol_agente, a.margen_generico) == (2, 0.10, 0.05)
    assert (a.n_codigo, a.n_prosa, a.n_largo) == (300, 150, 50)
    assert (a.max_tokens, a.prosa) == (16384, "nemotron_v2")
    assert M.TOPE_SECO <= 300 and M.K_BORRADOR == "5"
