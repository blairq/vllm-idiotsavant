"""Puntaje de ``pruebas_q4.py --kl`` (``kl_servido_q4.py``), en CPU, sin servidor.

    .venv/bin/python -m pytest -q --confcutdir=tests/idiotsavant -p no:cacheprovider \\
        tests/idiotsavant/test_kl_servido_q4.py
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"
                       / "idiotsavant" / "qwen4_looped"))
import kl_servido_q4 as ks  # noqa: E402

DATOS = pathlib.Path(__file__).resolve().parents[3] / "datos"
REF, SIM = DATOS / "t" / "ref_ed.npz", DATOS / "t" / "sim" / "hc_fp_bf16.npz"
EVAL = DATOS / "calib.eval.npy"


def _lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _respuesta(lp_pos, ventana, k):
    """Lo que devuelve vLLM en prompt_logprobs: None en 0; en p+1 el top-k (rango) y
    el token real aunque este fuera."""
    plp = [None]
    for p, fila in enumerate(lp_pos):
        orden = np.argsort(-fila)
        d = {str(int(t)): {"logprob": float(fila[t]), "rank": r + 1}
             for r, t in enumerate(orden[:k])}
        real = int(ventana[p + 1])
        d.setdefault(str(real), {"logprob": float(fila[real]),
                                 "rank": int(np.where(orden == real)[0][0]) + 1})
        plp.append(d)
    return plp


def _top(lp, k):
    ids = np.argsort(-lp, -1)[:, :k]
    return ids.astype(np.int32), np.take_along_axis(lp, ids, -1)


@pytest.fixture
def caso():
    rng = np.random.default_rng(0)
    L, V = 40, 64
    ventana = rng.integers(0, V, L)
    ref = _lsm(rng.normal(0, 2, (L - 1, V)))
    srv = _lsm(ref + rng.normal(0, 0.5, (L - 1, V)))
    return ventana, ref, srv


def test_de_respuesta_ordena_el_top_k_y_saca_real_y_piso(caso):
    ventana, _, srv = caso
    a = ks.de_respuesta(_respuesta(srv, ventana, 5), ventana, 5)
    ids, lp = _top(srv, 5)
    assert (a["top_ids"] == ids).all() and np.allclose(a["top_lp"], lp, atol=1e-6)
    assert np.allclose(a["lp_real"], srv[np.arange(len(srv)), ventana[1:]], atol=1e-6)
    assert np.allclose(a["piso"], lp[:, -1])
    plp = _respuesta(srv, ventana, 5)
    plp[7] = None
    with pytest.raises(ValueError, match="posicion 6 sin logprobs"):
        ks.de_respuesta(plp, ventana, 5)
    plp = _respuesta(srv, ventana, 5)
    plp[3].pop(str(int(ventana[3])))
    with pytest.raises(ValueError, match="falta el token real"):
        ks.de_respuesta(plp, ventana, 5)


def test_con_cobertura_completa_da_la_kl_de_referencia_py(caso):
    """Si el servidor devolvio todos los ids del top-K de la referencia, la KL
    recortada es la de kl_topk con el vocabulario entero; si falta alguno, da de menos
    y la cobertura lo dice."""
    import torch
    from referencia import kl_topk

    ventana, ref, srv = caso
    ri, rl = _top(ref, 4)
    exacta = kl_topk(ri, rl.astype(np.float16), torch.from_numpy(srv).float()).numpy()
    ancho = ks.de_respuesta(_respuesta(srv, ventana, 64), ventana, 64)
    kl, cob = ks.kl_recortada(ri, rl.astype(np.float16), ancho, ventana[1:])
    assert np.allclose(kl, exacta, atol=1e-5) and np.allclose(cob, 1)
    angosto = ks.de_respuesta(_respuesta(srv, ventana, 2), ventana, 2)
    kl2, cob2 = ks.kl_recortada(ri, rl.astype(np.float16), angosto, ventana[1:])
    assert (kl2 <= exacta + 1e-5).all() and (cob2 < 1).any() and kl2.mean() < kl.mean()


def test_tramos_cuentan_las_posiciones_y_el_top1():
    W, L1 = 2, 4095
    servido = {"top_ids": np.zeros((W, L1, 3), np.int32),
               "top_lp": np.full((W, L1, 3), -1.0, np.float32),
               "lp_real": np.full((W, L1), -1.0, np.float32),
               "piso": np.full((W, L1), -1.0, np.float32)}
    contra = {"top_ids": np.zeros((W, L1, 3), np.int32),
              "top_lp": np.full((W, L1, 3), -1.0, np.float16),
              "lp_real": np.full((W, L1), -2.0, np.float32)}
    contra["top_ids"][:, 2048:, 0] = 1
    ventanas = np.zeros((W, L1 + 1), np.int64)
    filas = {f["tramo"]: f for f in ks.puntuar(servido, contra, ventanas, W)}
    assert [f["tramo"] for f in ks.por_tramo({"x": np.zeros((1, L1))})] == [
        "0-64", "64-512", "512-1024", "1024-2048", "2048-4095", "448-512", "512-576",
        "1984-2048", "2048-2112"]
    assert filas["2048-4095"]["posiciones"] == W * 2047
    assert filas["1984-2048"]["top1"] == 1 and filas["2048-2112"]["top1"] == 0
    assert filas["0-64"]["nll_servido"] == 1 and filas["0-64"]["nll_contra"] == 2


@pytest.mark.skipif(not (REF.exists() and SIM.exists() and EVAL.exists()),
                    reason="sin datos/t/ref_ed.npz, el simulador o calib.eval.npy")
def test_en_los_arreglos_guardados_el_camino_del_servidor_da_lo_del_estimador():
    """Una ventana del simulador hecha respuesta de vLLM (su top-20 y el real) y
    puntuada contra ref_ed da lo mismo que el sesgo del estimador, y queda por debajo
    de la KL exacta que guardo el simulador."""
    ref, sim = np.load(REF), np.load(SIM)
    ev = np.load(EVAL).astype(np.int64)
    ventana = ev[0]
    lp = np.full((ventana.size - 1, int(sim["top_ids"].max()) + 2), -60.0, np.float32)
    filas = np.arange(ventana.size - 1)
    lp[filas, ventana[1:]] = sim["lp_real"][0]
    lp[filas[:, None], sim["top_ids"][0]] = sim["top_lp"][0].astype(np.float32)
    servido = ks.de_respuesta(_respuesta(lp, ventana, 20), ventana, 20)
    iguales = np.sort(servido["top_ids"], -1) == np.sort(sim["top_ids"][0], -1)
    assert iguales.all(-1).mean() > 0.99
    pila = {k: v[None] for k, v in servido.items()}
    res = {f["tramo"]: f for f in ks.puntuar(pila, ref, ev, 1)}
    sesgo = {f["tramo"]: f for f in ks.sesgo_del_estimador(ref, sim, ev, 1)}
    for tramo, f in res.items():
        assert f["kl"] == pytest.approx(sesgo[tramo]["kl_recortada"], rel=2e-3)
        assert f["kl"] <= sesgo[tramo]["kl_exacta"] + 1e-6
        assert f["cobertura"] > 0.9


class _Panel:
    def __init__(self):
        self.filas, self.prueba = [], ""

    def anotar(self, t):
        self.filas.append(t)

    def etapa(self, *a):
        pass

    def cerrar(self):
        self.filas.append("cerrado")


@pytest.mark.skipif(not (REF.exists() and SIM.exists() and EVAL.exists()),
                    reason="sin datos/t/ref_ed.npz, el simulador o calib.eval.npy")
def test_modo_kl_de_pruebas_q4_con_un_servidor_falso(tmp_path):
    """preparar_kl + bateria_kl con un servidor que contesta lo del simulador: filas
    ok (eco, posiciones, cobertura), el TSV y el .npz; un eco distinto corta."""
    import argparse

    import pruebas_q4 as pq

    sim = np.load(SIM)
    ev = np.load(EVAL).astype(np.int64)

    class Falso:
        def __init__(self, panel, romper=False):
            self.panel, self.romper = panel, romper

        def _post(self, ruta, cuerpo, timeout):
            ids = cuerpo["prompt"]
            w = next(i for i in range(len(ev)) if (ev[i] == ids).all())
            lp = np.full((len(ids) - 1, int(sim["top_ids"].max()) + 2), -60.0,
                         np.float32)
            filas = np.arange(len(ids) - 1)
            lp[filas, ev[w, 1:]] = sim["lp_real"][w]
            lp[filas[:, None], sim["top_ids"][w]] = sim["top_lp"][w].astype(
                np.float32)
            eco = list(ids)
            if self.romper:
                eco[5] += 1
            return {"choices": [{"prompt_token_ids": eco, "prompt_logprobs":
                                 _respuesta(lp, ev[w], cuerpo["prompt_logprobs"])}]}

    a = argparse.Namespace(kl_ref=[str(REF)], kl_eval=[str(EVAL)], kl_ventanas=1,
                           kl_k=20, sim=[str(SIM)], segundos_kl=600)
    panel = _Panel()
    kd = pq.preparar_kl(a, tmp_path, panel)
    assert panel.filas[0].startswith("kl entradas ok  1 de 16 ventanas de 4096")
    assert sum("kl estimador hc_fp_bf16" in f for f in panel.filas) == 9
    fila = {"fecha": "f", "modo": "base", "commit": "c", "sucio": 0}
    pq.bateria_kl(Falso(panel), a, kd, fila, tmp_path, "base")
    assert sum(f.startswith("kl resumen   calib.eval ") for f in panel.filas) == 2
    ventana = [f for f in panel.filas if f.startswith("kl ventana")]
    assert ventana[0].startswith("kl ventana 1/1 ok  eco 4096/4096 ids iguales, 4095 ")
    puntos = [f for f in panel.filas if f.startswith(("kl ref", "kl hc_fp_bf16"))]
    assert len(puntos) == 18 and all(" ok  " in f for f in puntos)
    tsv = (tmp_path / "t" / "kl_servido.tsv").read_text().splitlines()
    assert len(tsv) == 19 and tsv[0].split("\t") == pq.COLUMNAS_KL
    assert (tmp_path / "t" / "kl" / "servido_base.npz").exists()
    with pytest.raises(SystemExit, match="eco distinto"):
        pq.bateria_kl(Falso(_Panel(), romper=True), a, kd, fila, tmp_path, "base")


@pytest.mark.skipif(not EVAL.exists(), reason="sin calib.eval.npy")
def test_leer_servido_valida_el_npz_guardado(tmp_path):
    ev = np.load(EVAL).astype(np.int64)
    W, L1, k = 1, ev.shape[1] - 1, 3
    lp = np.sort(np.random.default_rng(1).normal(-3, 1, (W, L1, k)), -1)[..., ::-1]
    z = {"top_ids": np.zeros((W, L1, k), np.int32), "top_lp": lp.astype(np.float32),
         "lp_real": np.full((W, L1), -2.0, np.float32),
         "piso": lp[..., -1].astype(np.float32), "ventanas": ev[:W]}
    np.savez(tmp_path / "s.npz", **z)
    assert ks.leer_servido(tmp_path / "s.npz", ev, k)["top_ids"].shape == (W, L1, k)
    np.savez(tmp_path / "m.npz", **{**z, "ventanas": ev[1:2]})
    with pytest.raises(ValueError, match="ventanas distintas"):
        ks.leer_servido(tmp_path / "m.npz", ev, k)
    np.savez(tmp_path / "p.npz", **{**z, "piso": z["piso"] - 1})
    with pytest.raises(ValueError, match="piso distinto"):
        ks.leer_servido(tmp_path / "p.npz", ev, k)


def _conjunto(tmp_path, nombre, semilla, N=2, L=4080, V=64, k=3):
    """Ventanas [N, L] y una referencia con top-k [N, L-1, k] cuyo top-1 es el token
    real (como las de verdad: la validacion pide top-1 = real > 0,4)."""
    rng = np.random.default_rng(semilla)
    ev = rng.integers(0, V, (N, L))
    lp = _lsm(rng.normal(0, 2, (N, L - 1, V)))
    lp[np.arange(N)[:, None], np.arange(L - 1)[None], ev[:, 1:]] += 8
    lp = _lsm(lp)
    ids = np.argsort(-lp, -1)[..., :k].astype(np.int32)
    ref = {"top_ids": ids, "top_lp": np.take_along_axis(lp, ids, -1),
           "lp_real": np.take_along_axis(lp, ev[:, 1:, None], -1)[..., 0]}
    np.save(tmp_path / f"{nombre}.npy", ev)
    np.savez(tmp_path / f"ref_{nombre}.npz", **ref)
    return ev, lp


def test_varios_conjuntos_en_un_arranque(tmp_path):
    """--kl-eval A B --kl-ref a b: los dos se validan antes de levantar; por conjunto
    su .npz (servido_CONFIG+NOMBRE), sus filas en el TSV con la columna eval y su fila
    de resumen; el servidor contesta la referencia, asi que la KL da ~0."""
    import argparse

    import pruebas_q4 as pq

    k = 3
    datos = {n: _conjunto(tmp_path, n, i) for i, n in enumerate(("eval_a", "eval_b"))}

    class Falso:
        def __init__(self, panel):
            self.panel, self.pedidos = panel, []

        def _post(self, ruta, cuerpo, timeout):
            ids = np.array(cuerpo["prompt"])
            for n, (ev, lp) in datos.items():
                w = [i for i in range(len(ev)) if (ev[i] == ids).all()]
                if w:
                    break
            self.pedidos.append(n)
            return {"choices": [{"prompt_token_ids": list(cuerpo["prompt"]),
                                 "prompt_logprobs": _respuesta(lp[w[0]], ev[w[0]], k)}]}

    a = argparse.Namespace(
        kl_eval=[str(tmp_path / "eval_a.npy"), str(tmp_path / "eval_b.npy")],
        kl_ref=[str(tmp_path / "ref_eval_a.npz"), str(tmp_path / "ref_eval_b.npz")],
        kl_ventanas=2, kl_k=k, sim=[], segundos_kl=600)
    panel = _Panel()
    conjuntos = pq.preparar_kl(a, tmp_path, panel)
    assert [c["nombre"] for c in conjuntos] == ["eval_a", "eval_b"]
    assert sum(f.startswith("kl entradas ok  2 de 2 ventanas de 4080") for f in
               panel.filas) == 2
    srv = Falso(panel)
    fila = {"fecha": "f", "modo": "base+x", "commit": "c", "sucio": 0}
    pq.bateria_kl(srv, a, conjuntos, fila, tmp_path, "base+x")
    assert srv.pedidos == ["eval_a"] * 2 + ["eval_b"] * 2
    for n in datos:
        z = np.load(tmp_path / "t" / "kl" / f"servido_base+x+{n}.npz")
        assert (z["ventanas"] == datos[n][0]).all() and z["top_ids"].shape == (
            2, 4079, k)
    assert not (tmp_path / "t" / "kl" / "servido_base+x.npz").exists()
    resumen = [f for f in panel.filas if f.startswith("kl resumen")]
    assert [f.split()[2] for f in resumen] == ["eval_a", "eval_b"]
    assert all("en 8158 posiciones" in f for f in resumen), resumen
    puntos = [f for f in panel.filas if f.startswith("kl ref")]
    assert len(puntos) == 18 and all(" ok  " in f for f in puntos), puntos
    assert all(float(f.split("KL(ref||servido) ")[1].split()[0]) < 1e-3
               for f in puntos)
    import llaves_q4

    tsv = llaves_q4.leer_filas(tmp_path / "t" / "kl_servido.tsv")
    assert len(tsv) == 18 and list(tsv[0]) == pq.COLUMNAS_KL
    assert [r["eval"] for r in tsv] == ["eval_a"] * 9 + ["eval_b"] * 9


def test_varios_conjuntos_mal_armados_cortan_antes_de_levantar(tmp_path):
    import argparse

    import pruebas_q4 as pq

    for n in ("eval_a", "eval_b"):
        _conjunto(tmp_path, n, 0)
    base = dict(kl_eval=[str(tmp_path / "eval_a.npy"), str(tmp_path / "eval_b.npy")],
                kl_ref=[str(tmp_path / "ref_eval_a.npz")], kl_ventanas=2, kl_k=3,
                sim=[], segundos_kl=600)
    casos = [({}, "van de a pares"),
             ({"kl_ref": [str(tmp_path / "ref_eval_a.npz")] * 2,
               "sim": ["x.npz"]}, "un solo conjunto"),
             ({"kl_eval": [str(tmp_path / "eval_a.npy")] * 2,
               "kl_ref": [str(tmp_path / "ref_eval_a.npz")] * 2}, "mismo nombre")]
    for cambio, motivo in casos:
        panel = _Panel()
        with pytest.raises(SystemExit, match=motivo):
            pq.preparar_kl(argparse.Namespace(**{**base, **cambio}), tmp_path, panel)
        assert panel.filas[-2].startswith("kl entradas MAL") and panel.filas[-1] == (
            "cerrado")


def _paso_decode(fila, generado, k):
    """Un paso de ``logprobs`` del endpoint de completions con
    ``return_tokens_as_token_ids``: el top-k y el generado (aunque este fuera)."""
    orden = np.argsort(-fila)[:k]
    d = {f"token_id:{int(t)}": float(fila[t]) for t in orden}
    d.setdefault(f"token_id:{int(generado)}", float(fila[generado]))
    return d


def _metricas(uno, total, tokens):
    return (f'vllm:iteration_tokens_total_bucket{{engine="0",le="1.0"}} {uno}\n'
            f'vllm:iteration_tokens_total_bucket{{engine="0",le="8.0"}} {total}\n'
            f'vllm:iteration_tokens_total_count{{engine="0"}} {total}\n'
            f'vllm:iteration_tokens_total_sum{{engine="0"}} {tokens}\n')


def test_kl_decode_con_un_servidor_falso(tmp_path):
    """--kl-decode: por ventana un pedido con prompt ventana[:P] y el resto forzado; el
    servidor falso contesta los logprobs de la referencia, asi que la KL da ~0; filas de
    eco, de uno por vez (de /metrics) y el .npz con el prefill antes de P-1. Un
    generado distinto del forzado corta."""
    import argparse

    import pruebas_q4 as pq

    k, P = 3, 64
    ev, lp = _conjunto(tmp_path, "eval_a", 0)
    W, L = ev.shape

    class Falso:
        def __init__(self, panel, romper=False):
            self.panel, self.romper = panel, romper
            self.pedidos, self.m = [], [0.0, 0.0, 0.0]

        def texto_metricas(self):
            return _metricas(*self.m)

        def _post(self, ruta, cuerpo, timeout):
            ids = np.array(cuerpo["prompt"])
            w = next(i for i in range(W) if (ev[i, :len(ids)] == ids).all())
            if "prompt_logprobs" in cuerpo:
                return {"choices": [{"prompt_token_ids": list(cuerpo["prompt"]),
                                     "prompt_logprobs": _respuesta(lp[w], ev[w], k)}]}
            self.pedidos.append(cuerpo)
            forzar = cuerpo["vllm_xargs"]["trace_decode_token_ids"]
            gen = list(forzar)
            if self.romper:
                gen[3] += 1
            pasos = [_paso_decode(lp[w, P - 1 + t], g, k) for t, g in enumerate(gen)]
            n = len(gen)
            self.m = [self.m[0] + n - 1, self.m[1] + n, self.m[2] + P + n - 1]
            return {"choices": [{"token_ids": gen, "logprobs": {
                "top_logprobs": pasos,
                "token_logprobs": [float(lp[w, P - 1 + t, g])
                                   for t, g in enumerate(gen)]}}]}

    a = argparse.Namespace(
        kl_eval=[str(tmp_path / "eval_a.npy")],
        kl_ref=[str(tmp_path / "ref_eval_a.npz")],
        kl_ventanas=W, kl_k=k, sim=[], segundos_kl=600, kl_decode=True,
        kl_decode_prompt=P, kl_decode_lote=True, segundos_decode=600)
    panel = _Panel()
    conjuntos = pq.preparar_kl(a, tmp_path, panel)
    srv = Falso(panel)
    fila = {"fecha": "f", "modo": "base", "commit": "c", "sucio": 0}
    pq.bateria_kl(srv, a, conjuntos, fila, tmp_path, "base")
    assert len(srv.pedidos) == 2 * W
    c = srv.pedidos[0]
    assert c["prompt"] == list(ev[0, :P]) and c["max_tokens"] == L - P
    assert c["logprobs"] == k and c["ignore_eos"] and c["return_tokens_as_token_ids"]
    filas = panel.filas
    assert sum(f.startswith(f"eco decode ok {W}/{W}") for f in filas) == 2
    assert any(f.startswith(f"decode uno por vez ok  {W * (L - P - 1)} pasos")
               for f in filas), filas
    for que in ("decode", "decode_lote"):
        z = np.load(tmp_path / "t" / "kl" / f"servido_base+{que}.npz")
        assert int(z["desde"]) == P - 1 and z["top_ids"].shape == (W, L - 1, k)
        pre = np.load(tmp_path / "t" / "kl" / "servido_base.npz")
        assert (z["top_ids"][:, : P - 1] == pre["top_ids"][:, : P - 1]).all()
        assert np.allclose(z["lp_real"], pre["lp_real"], atol=1e-5)
    resumen = [f for f in filas if f.startswith("kl resumen")]
    assert [f.split()[2] for f in resumen] == [
        "eval_a", "eval_a+decode", "eval_a+decode_lote"]
    assert all(float(f.split("||servido) ")[1].split()[0]) < 1e-3 for f in resumen)
    with pytest.raises(SystemExit, match="eco distinto"):
        pq.bateria_kl(Falso(_Panel(), romper=True), a, conjuntos, fila, tmp_path, "b")


def test_trace_replay_por_el_protocolo_de_completions():
    """vllm_xargs["trace_decode_token_ids"] pasa a SamplingParams y sale de extra_args;
    un pedido sin la clave da los mismos SamplingParams que antes (sin traza, sus
    vllm_xargs intactos y sin copiar)."""
    pytest.importorskip("vllm.entrypoints.openai.completion.protocol")
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    r = CompletionRequest(model="q4", prompt=[1, 2], max_tokens=3,
                          vllm_xargs={"otra": 1})
    sp = r.to_sampling_params(3)
    assert sp.trace_decode_token_ids is None and sp.extra_args == {"otra": 1}
    assert sp.extra_args is r.vllm_xargs
    r = CompletionRequest(model="q4", prompt=[1, 2], max_tokens=3, logprobs=20,
                          vllm_xargs={"trace_decode_token_ids": [5, 6, 7], "otra": 1})
    sp = r.to_sampling_params(3)
    assert sp.trace_decode_token_ids == [5, 6, 7] and sp.extra_args == {"otra": 1}
    assert r.vllm_xargs == {"trace_decode_token_ids": [5, 6, 7], "otra": 1}
    sp = CompletionRequest(model="q4", prompt=[1], max_tokens=2, vllm_xargs={
        "trace_decode_token_ids": [5, 6]}).to_sampling_params(2)
    assert sp.trace_decode_token_ids == [5, 6] and sp.extra_args is None


def test_validacion_del_pedido_de_decode():
    """El pedido de --kl-decode pasa la validacion de SamplingParams del trace replay
    (n=1, sin prompt_logprobs, ids del vocabulario); con prompt_logprobs o un id
    fuera del vocabulario, no."""
    pytest.importorskip("vllm.sampling_params")
    from types import SimpleNamespace

    import pruebas_q4 as pq

    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    mc = SimpleNamespace(get_vocab_size=lambda: 100)
    cuerpo = pq.pedido_decode(list(range(70)), 64, 20)
    sp = CompletionRequest(**cuerpo).to_sampling_params(cuerpo["max_tokens"])
    assert sp.trace_decode_token_ids == list(range(64, 70)) and sp.logprobs == 20
    sp._validate_trace_replay(mc, None)
    with pytest.raises(ValueError, match="prompt_logprobs"):
        CompletionRequest(**{**cuerpo, "prompt_logprobs": 1}).to_sampling_params(
            6)._validate_trace_replay(mc, None)
    malo = {**cuerpo, "vllm_xargs": {"trace_decode_token_ids": [1, 200]}}
    with pytest.raises(Exception, match="out-of-vocab"):
        CompletionRequest(**malo).to_sampling_params(2)._validate_trace_replay(
            mc, None)
