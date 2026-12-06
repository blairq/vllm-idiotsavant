# SPDX-License-Identifier: Apache-2.0
"""La referencia capa por capa de Qwen4 contra el modelo entero de transformers.

``tools/idiotsavant/qwen4_looped/referencia.py`` carga una capa por vez desde los
shards y deja los estados en disco. Con un modelo chico de pesos al azar que conserva
toda la estructura del 35B (4 streams, 2 x [3 GDN + 1 QSA con indexador y seleccion
rala], MoE de 8 expertos top-2 con experto compartido, PLE en la capa 1) garantiza:

- el estado despues de cada capa y los logits finales son los de
  ``Qwen4MoeForCausalLM.forward`` (fp32), con el checkpoint como lo escribe transformers
  y con la disposicion del publicado (prefijo ``model.language_model.``, expertos
  fundidos, ``text_config``, tensores de vision y MTP de mas);
- el embedding y la tabla PLE se leen por filas y dan lo mismo que las tablas en
  memoria, tambien con la tabla PLE en FP8 (F8_E4M3 + escala) en otro directorio;
- una corrida interrumpida se retoma sin rehacer lo hecho y da el mismo resultado;
- los ganchos ven la entrada de cada lineal, reemplazarla equivale a cambiar el peso,
  y los expertos que informa el router son los del modelo;
- NLL, KL y la continuacion greedy coinciden con transformers;
- los nombres del indice real de ``Qwen/Qwen4-35B-A3B`` son los que la referencia
  carga (se saltea si no esta el indice bajado).

No prueba pesos reales, GPU ni BF16 contra el modelo publicado.

    python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_referencia.py
"""

import copy
import importlib.util
import json
import os
import pathlib
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

q4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

RAIZ = pathlib.Path(__file__).resolve().parents[2]
DESCARGAS = pathlib.Path(
    os.environ.get("Q4_DESCARGAS", "/tmp/claude-0/s/377669440716/scratchpad/dl")
)
EOS = 7


def herramienta(nombre: str):
    """Un modulo de tools/idiotsavant/qwen4_looped, una sola vez por proceso."""
    ruta = RAIZ / "tools/idiotsavant/qwen4_looped" / f"{nombre}.py"
    previo = sys.modules.get(nombre)
    if previo is not None and getattr(previo, "__file__", "") == str(ruta):
        return previo
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


referencia = herramienta("referencia")


def config_chica():
    return q4.Qwen4MoeTextConfig(
        vocab_size=320,
        hidden_size=64,
        num_hidden_layers=8,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        heads_per_ngram=8,
        ngram_size=3,
        ngram_vocab_size_base=50,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        max_position_embeddings=4096,
        eos_token_id=EOS,
        bos_token_id=EOS,
        output_gate_type="sigmoid",
    )


def modelo_chico(semilla: int = 1):
    """El oraculo: ``Qwen4MoeForCausalLM`` chico con TODOS los parametros al azar (el
    inicio de transformers deja en cero las normas y la conv del PLE)."""
    modelo = q4.Qwen4MoeForCausalLM(config_chica()).eval()
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for nombre, p in modelo.named_parameters():
            if nombre.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 16, generator=g).log())
            elif nombre.endswith("dt_bias"):
                p.copy_(1 + 0.5 * torch.randn(p.shape, generator=g))
            elif p.ndim == 1:
                p.add_(0.3 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
    return modelo


def ventanas(n: int = 3, largo: int = 40, semilla: int = 5) -> np.ndarray:
    g = torch.Generator().manual_seed(semilla)
    ids = torch.randint(0, 320, (n, largo), generator=g)
    ids[0, 10] = EOS
    ids[-1, 20:23] = EOS
    return ids.numpy()


@torch.no_grad()
def oraculo(modelo, ids: np.ndarray):
    """(estado despues de cada capa, log p del siguiente token) del modelo entero."""
    estados, asas = {}, []
    for i, capa in enumerate(modelo.model.layers):
        asas.append(
            capa.register_forward_hook(
                lambda _m, _a, sal, i=i: estados.__setitem__(i, sal.detach().clone())
            )
        )
    logits = modelo(input_ids=torch.from_numpy(ids)).logits
    for a in asas:
        a.remove()
    return estados, logits.float().log_softmax(-1)


def publicar(modelo, destino, dir_fp8=None) -> None:
    """Escribe el modelo con la disposicion del checkpoint publicado: prefijo
    ``model.language_model.``, expertos fundidos (son los parametros del modulo), tabla
    PLE en ``shard_K``, ``text_config`` y tensores de vision y MTP que no son de texto.
    Con ``dir_fp8`` la tabla PLE va solo ahi, en F8_E4M3 con su escala, como en el repo
    FP8; devuelve entonces la tabla descuantizada."""
    destino = pathlib.Path(destino)
    destino.mkdir(parents=True)
    cfg = modelo.config
    archivos: dict[str, dict] = {}
    mapa, mapa_fp8, tabla_fp8 = {}, {}, None
    for clave, t in modelo.state_dict().items():
        clave = clave.replace("model.", "model.language_model.", 1)
        capa = clave.split("layers.")[1].split(".")[0] if "layers." in clave else "x"
        archivo = f"model-{capa}.safetensors"
        if not clave.endswith("ngram_embedding.weight"):
            archivos.setdefault(archivo, {})[clave] = t.contiguous()
            mapa[clave] = archivo
            continue
        base = clave[: -len("weight")]
        partes = t.chunk(cfg.split_ngram_parts, 0)
        for k, parte in enumerate(partes):
            mapa[f"{base}shard_{k}.weight"] = "model-ple.safetensors"
        if dir_fp8 is None:
            archivos["model-ple.safetensors"] = {
                f"{base}shard_{k}.weight": p.contiguous() for k, p in enumerate(partes)
            }
            continue
        escala = (t.abs().max() / 448.0).to(torch.bfloat16)
        cuant = [(p / escala.float()).to(torch.float8_e4m3fn) for p in partes]
        tabla_fp8 = torch.cat([c.float() for c in cuant]) * escala.float()
        dir_fp8 = pathlib.Path(dir_fp8)
        dir_fp8.mkdir(parents=True)
        for k, c in enumerate(cuant):
            nombre = f"{base}shard_{k}.weight"
            save_file({nombre: c}, dir_fp8 / f"ple-{k}.safetensors")
            mapa_fp8[nombre] = f"ple-{k}.safetensors"
        save_file(
            {f"{base}weight_scale": escala.reshape(1)}, dir_fp8 / "escala.safetensors"
        )
        mapa_fp8[f"{base}weight_scale"] = "escala.safetensors"
        mapa_fp8["model.language_model.embed_tokens.weight"] = "no-bajado.safetensors"
        (dir_fp8 / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": mapa_fp8})
        )
    otros = {
        "model.visual.patch_embed.proj.weight": torch.randn(3, 5),
        "mtp.layers.0.mlp.gate.weight": torch.randn(4, 4),
    }
    archivos["model-otros.safetensors"] = otros
    mapa.update(dict.fromkeys(otros, "model-otros.safetensors"))
    for archivo, tensores in archivos.items():
        save_file(tensores, destino / archivo)
    (destino / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": mapa})
    )
    (destino / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": cfg.to_dict()})
    )
    return tabla_fp8


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(scope="module")
def chico(tmp_path_factory):
    """Oraculo, su checkpoint en varios shards y unas ventanas."""
    d = tmp_path_factory.mktemp("q4_chico")
    modelo = modelo_chico()
    modelo.save_pretrained(d, max_shard_size="400KB")
    ids = ventanas()
    estados, lp = oraculo(modelo, ids)
    return types.SimpleNamespace(dir=d, modelo=modelo, ids=ids, estados=estados, lp=lp)


def correr(chico, trabajo, **kw):
    kw.setdefault("micro", len(chico.ids))
    mod = referencia.Modelo(
        kw.pop("dir", chico.dir), kw.pop("ple", None), "cpu", "fp32"
    )
    return referencia.Corrida(mod, kw.pop("ids", chico.ids), trabajo, **kw)


def todos(n: int = 8) -> list[str]:
    return [p.nombre for p in referencia.plan_base(n)]


def comparar(c, estados, lp, tol: float) -> None:
    for i, esperado in estados.items():
        mio = torch.from_numpy(np.array(c.estado(f"c{i:02d}p0")))
        assert float((mio - esperado).abs().max()) <= tol, f"capa {i}"
    mio = torch.stack([c.logprobs(s) for s in range(c.N)])
    assert float((mio - lp).abs().max()) <= tol


def test_capa_por_capa_igual_al_modelo_entero(chico, tmp_path):
    shards = sorted(chico.dir.glob("model-*.safetensors"))
    assert len(shards) >= 4, "el checkpoint tiene que venir en varios archivos"
    cfg = chico.modelo.config
    assert chico.ids.shape[1] > cfg.indexer_budget + 2 * cfg.indexer_compress_ratio
    c = correr(chico, tmp_path / "a", conservar=todos()).correr()
    comparar(c, chico.estados, chico.lp, 1e-6)
    assert c.estado("c07p0").dtype == np.float32
    assert c.estado("c07p0").shape == (3, 40, cfg.hc_count * cfg.hidden_size)
    # De a una ventana cambia el orden de las sumas del BLAS, no la cuenta.
    c1 = correr(chico, tmp_path / "b", micro=1, conservar=todos()).correr()
    comparar(c1, chico.estados, chico.lp, 2e-4)


def test_sin_conservar_solo_queda_el_ultimo_estado(chico, tmp_path):
    c = correr(chico, tmp_path).correr()
    assert sorted(p.name for p in tmp_path.glob("*.npy")) == ["c07p0.npy"]
    with pytest.raises(FileNotFoundError):
        c.estado("c03p0")


def test_disposicion_publicada_y_ple_fp8(chico, tmp_path):
    # Tabla PLE en BF16 en el mismo directorio.
    publicar(chico.modelo, tmp_path / "bf16")
    c = correr(
        chico, tmp_path / "t1", dir=tmp_path / "bf16", conservar=todos()
    ).correr()
    assert c.mod.P.pref == "model.language_model."
    comparar(c, chico.estados, chico.lp, 1e-6)

    # Tabla PLE solo en el directorio FP8: el oraculo es el modelo con esa tabla.
    tabla = publicar(chico.modelo, tmp_path / "sin_ple", tmp_path / "fp8")
    assert not (tmp_path / "sin_ple" / "model-ple.safetensors").exists()
    otro = copy.deepcopy(chico.modelo)
    emb = otro.model.layers[1].ple.ple_embedding.ngram_embedding
    assert float((emb.weight.data - tabla).abs().max()) > 1e-3, "el FP8 se nota"
    emb.weight.data.copy_(tabla)
    estados, lp = oraculo(otro, chico.ids)
    c = correr(
        chico,
        tmp_path / "t2",
        dir=tmp_path / "sin_ple",
        ple=tmp_path / "fp8",
        conservar=todos(),
    ).correr()
    assert c.mod.tabla_ple(1).tipo == "F8_E4M3"
    comparar(c, estados, lp, 1e-6)
    with pytest.raises(FileNotFoundError, match="no se bajo"):
        correr(chico, tmp_path / "t3", dir=tmp_path / "sin_ple").correr()


def test_e4m3_igual_a_torch():
    bytes_ = torch.arange(256, dtype=torch.uint8)
    esperado = bytes_.view(torch.float8_e4m3fn).float().numpy()
    np.testing.assert_array_equal(referencia.e4m3_a_fp32(), esperado)


def test_tabla_lee_cada_tipo_de_safetensors(tmp_path):
    g = torch.Generator().manual_seed(0)
    t = 3 * torch.randn(50, 6, generator=g)
    tipos = {
        "F32": t,
        "F16": t.half(),
        "BF16": t.to(torch.bfloat16),
        "F8_E4M3": t.to(torch.float8_e4m3fn),
    }
    save_file(tipos, tmp_path / "t.safetensors")
    ruta = str(tmp_path / "t.safetensors")
    idx = np.array([[49, 0, 7], [7, 7, 31]])
    for tipo, x in tipos.items():
        tabla = referencia.Tabla([(ruta, tipo)])
        assert (tabla.tipo, tabla.filas_total, tabla.dim) == (tipo, 50, 6)
        np.testing.assert_array_equal(tabla.filas(idx), x.float().numpy()[idx])
    escalada = referencia.Tabla([(ruta, "F8_E4M3")], 0.25)
    np.testing.assert_array_equal(
        escalada.filas(idx), 0.25 * tipos["F8_E4M3"].float().numpy()[idx]
    )
    # Varias partes: las filas siguen de largo; tipos mezclados no.
    doble = referencia.Tabla([(ruta, "BF16"), (ruta, "BF16")])
    np.testing.assert_array_equal(doble.filas([3, 53]), doble.filas([3, 3]))
    with pytest.raises(ValueError, match="mezcla"):
        referencia.Tabla([(ruta, "BF16"), (ruta, "F16")])


def test_tablas_por_filas_igual_a_la_tabla_en_memoria(chico):
    mod = referencia.Modelo(chico.dir, None, "cpu", "fp32")
    ple = chico.modelo.model.layers[1].ple.ple_embedding.ngram_embedding.weight
    tabla = mod.tabla_ple(1)
    assert len(tabla.mm) == chico.modelo.config.split_ngram_parts
    assert (tabla.filas_total, tabla.dim) == tuple(ple.shape)
    g = np.random.default_rng(0)
    borde = int(tabla.ini[1])
    idx = np.concatenate(
        [g.integers(0, len(ple), 300), [0, borde - 1, borde, borde, len(ple) - 1]]
    ).reshape(5, 61)
    np.testing.assert_array_equal(tabla.filas(idx), ple.detach().numpy()[idx])
    with pytest.raises(IndexError):
        tabla.filas([len(ple)])

    emb = chico.modelo.model.embed_tokens.weight.detach()
    esperado = emb[torch.from_numpy(chico.ids)].repeat(1, 1, 4)
    assert torch.equal(mod.embeber(chico.ids), esperado)

    # La capa con PLE no guarda la tabla: la busca en disco.
    perezosa = mod.capa(1).ple.ple_embedding.ngram_embedding
    assert isinstance(perezosa, referencia.EmbeddingPerezosa)
    assert perezosa.weight.numel() == 0
    ids = torch.from_numpy(idx)
    assert torch.equal(perezosa(ids), ple.detach()[ids])


class Corta(referencia.Observador):
    """Cuenta los pasos que se cargan y corta la corrida al llegar a uno."""

    def __init__(self, en: str = ""):
        self.en, self.cargados = en, []

    def al_cargar(self, paso, modulo):
        if paso.nombre == self.en:
            raise KeyboardInterrupt
        self.cargados.append(paso.nombre)


def test_retomar_da_lo_mismo_y_no_rehace(chico, tmp_path):
    entera = correr(chico, tmp_path / "entera").correr()
    with pytest.raises(KeyboardInterrupt):
        correr(chico, tmp_path / "r", observadores=[Corta("c05p0")]).correr()
    estado = json.loads((tmp_path / "r" / "estado.json").read_text())
    assert estado["hechos"] == ["emb", *todos()[:5]]
    assert not (tmp_path / "r" / "c07p0.npy").exists()

    cuenta = Corta()
    retomada = correr(chico, tmp_path / "r", observadores=[cuenta]).correr()
    assert cuenta.cargados == todos()[5:]
    np.testing.assert_array_equal(retomada.estado("c07p0"), entera.estado("c07p0"))
    a, b = retomada.final(k=5), entera.final(k=5)
    assert all(np.array_equal(a[k], b[k]) for k in a)

    # Otras ventanas en el mismo directorio de trabajo: no se mezclan.
    with pytest.raises(SystemExit):
        correr(chico, tmp_path / "r", ids=chico.ids[:, ::-1])


class Mira(referencia.Observador):
    """Guarda lo que pasa por los ganchos y, si se pide, cambia una entrada."""

    def __init__(self, cambio=None):
        self.cambio, self.entradas, self.rutas, self.pesos = cambio, {}, {}, {}

    def entrada(self, paso, nombre, x, experto=None):
        self.entradas.setdefault((paso.nombre, nombre, experto), []).append(x)
        if self.cambio is not None:
            return self.cambio(paso, nombre, x, experto)
        return x.clone()

    def ruteo(self, paso, indices, pesos):
        self.rutas[paso.nombre] = indices
        self.pesos[paso.nombre] = pesos


def test_los_ganchos_ven_las_entradas_y_el_ruteo_del_modelo(chico, tmp_path):
    mira = Mira()
    c = correr(chico, tmp_path, observadores=[mira], conservar=todos()).correr()
    # Reemplazar cada entrada por una copia de si misma no cambia nada.
    comparar(c, chico.estados, chico.lp, 1e-6)

    # Los expertos elegidos son los del router del modelo entero.
    elegidos, asas = {}, []
    for i, capa in enumerate(chico.modelo.model.layers):
        asas.append(
            capa.mlp.gate.register_forward_hook(
                lambda _m, _a, sal, i=i: elegidos.__setitem__(i, sal[2])
            )
        )
    with torch.no_grad():
        chico.modelo(input_ids=torch.from_numpy(chico.ids))
    for a in asas:
        a.remove()
    for i in range(8):
        assert torch.equal(mira.rutas[f"c{i:02d}p0"], elegidos[i])
        assert mira.pesos[f"c{i:02d}p0"].shape == (3 * 40, 2)

    # Cada lineal de la capa aparece con su nombre, y las de una familia reciben el
    # mismo tensor (los expertos, las filas de sus tokens).
    for i, tipo in enumerate(chico.modelo.config.layer_types):
        paso = f"c{i:02d}p0"
        vistas = {n for p, n, _ in mira.entradas if p == paso}
        propia = "linear_attn." if tipo == "linear_attention" else "self_attn."
        ajena = "self_attn." if tipo == "linear_attention" else "linear_attn."
        esperadas = {
            n
            for n in referencia.FAMILIAS
            if n.split(".")[0] not in ("hyper_connection_mixer", "lm_head", "ple")
            and not n.startswith(ajena)
        }
        if i == 1:
            esperadas |= {"ple.key_proj", "ple.value_proj"}
        assert vistas == esperadas, paso
        assert any(n.startswith(propia) for n in vistas)
        por_familia = {}
        for (p, n, e), xs in mira.entradas.items():
            if p == paso and e is None:
                por_familia.setdefault(referencia.FAMILIAS[n], []).append(xs[0])
        for familia, xs in por_familia.items():
            assert all(torch.equal(x, xs[0]) for x in xs), (paso, familia)
        moe = mira.entradas[paso, "mlp.gate", None][0]
        for e in range(8):
            filas = (mira.rutas[paso] == e).any(-1)
            sube = mira.entradas[paso, "mlp.experts.gate_up_proj", e][0]
            baja = mira.entradas[paso, "mlp.experts.down_proj", e][0]
            assert sube.shape == (int(filas.sum()), 64) and baja.shape[1] == 32
            assert torch.equal(sube.sort(0).values, moe[filas].sort(0).values)

    # El paso final tambien pasa por los ganchos.
    finales = {n for p, n, _ in mira.entradas if p == "final"}
    assert finales == {
        "hyper_connection_mixer.input_mix_weight_down",
        "hyper_connection_mixer.input_mix_weight_up",
        "lm_head",
    }


def test_cambiar_una_entrada_equivale_a_cambiar_el_peso(chico, tmp_path):
    """Doblar la entrada de una lineal (o de un experto) es doblar su peso."""

    def doblar(paso, nombre, x, experto):
        if (paso.capa, nombre) == (3, "self_attn.o_proj"):
            return 2 * x
        if (paso.capa, nombre, experto) == (2, "mlp.experts.down_proj", 5):
            return 2 * x
        if (paso.capa, nombre) == (4, "attn_hyper_connection.input_mix_weight_up"):
            return 2 * x

    otro = copy.deepcopy(chico.modelo)
    capas = otro.model.layers
    with torch.no_grad():
        capas[3].self_attn.o_proj.weight.mul_(2)
        capas[2].mlp.experts.down_proj[5].mul_(2)
        capas[4].attn_hyper_connection.input_mix_weight_up.weight.mul_(2)
    estados, lp = oraculo(otro, chico.ids)
    assert float((estados[7] - chico.estados[7]).abs().max()) > 1e-2

    c = correr(chico, tmp_path / "a", observadores=[Mira(doblar)], conservar=todos())
    comparar(c.correr(), estados, lp, 2e-5)

    class CambiaPesos(referencia.Observador):
        def al_cargar(self, paso, modulo):
            if paso.capa == 3 and paso.tipo == "capa":
                modulo.self_attn.o_proj.weight.data.mul_(2)
            if paso.capa == 2 and paso.tipo == "capa":
                modulo.mlp.experts.down_proj.data[5].mul_(2)
            if paso.capa == 4 and paso.tipo == "capa":
                modulo.attn_hyper_connection.input_mix_weight_up.weight.data.mul_(2)

    c = correr(chico, tmp_path / "b", observadores=[CambiaPesos()], conservar=todos())
    comparar(c.correr(), estados, lp, 1e-6)


def test_nll_kl_y_salida_final(chico, tmp_path):
    c = correr(chico, tmp_path / "a").correr()
    ids = torch.from_numpy(chico.ids)
    r = c.final(k=320)
    logits = chico.lp
    np.testing.assert_array_equal(r["siguiente"], logits.argmax(-1).numpy())
    real = logits[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    np.testing.assert_allclose(r["lp_real"], real.numpy(), atol=1e-5)
    np.testing.assert_array_equal(r["top_ids"][..., 0], r["siguiente"][:, :-1])
    assert r["top_lp"].dtype == np.float16 and r["top_ids"].dtype == np.int32

    nll = referencia.nll(logits[0], ids[0])
    esperada = F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction="none")
    assert torch.allclose(nll, esperada, atol=1e-5)
    res = referencia.resumen(r, chico.ids)
    assert res["posiciones"] == 3 * 39
    assert res["nll"] == pytest.approx(float(-real.mean()), abs=1e-5)
    assert res["ppl"] == pytest.approx(float(torch.exp(-real.mean())), rel=1e-4)

    # KL exacta, con mascara, y la del soporte top-K (con K = V es la misma).
    g = torch.Generator().manual_seed(3)
    p, q = torch.randn(6, 320, generator=g), torch.randn(6, 320, generator=g)
    lp_, lq = p.log_softmax(-1), q.log_softmax(-1)
    por_pos = (lp_.exp() * (lp_ - lq)).sum(-1)
    assert float(referencia.kl(p, p)) == pytest.approx(0, abs=1e-7)
    assert torch.allclose(referencia.kl(p, q), por_pos.mean())
    mascara = torch.tensor([True, False, False, True, False, False])
    assert torch.allclose(referencia.kl(p, q, mascara), por_pos[mascara].mean())
    v, ix = lp_.topk(320, -1)
    topk = referencia.kl_topk(ix.numpy(), v.numpy(), lq)
    assert torch.allclose(topk, por_pos, atol=1e-5)

    m = referencia.mascara_respuesta(3, 40, [4, 0, 39])
    assert m.sum(1).tolist() == [4, 0, 39] and m[0, -4:].all() and not m[0, :-4].any()

    # KL entre dos corridas: cero consigo misma, positiva si se toca una entrada.
    def tocar(paso, nombre, x, experto):
        if (paso.capa, nombre) == (6, "linear_attn.out_proj"):
            return 0.5 * x

    tocada = correr(chico, tmp_path / "b", observadores=[Mira(tocar)]).correr()
    assert float(np.abs(referencia.kl_corridas(c, c)).max()) < 1e-6
    entre = referencia.kl_corridas(c, tocada)
    assert entre.shape == (3, 39) and entre.min() > -1e-6 and entre.mean() > 1e-4
    lp_t = torch.stack([tocada.logprobs(s) for s in range(3)])
    exacta = (logits.exp() * (logits - lp_t)).sum(-1)[:, :-1]
    np.testing.assert_allclose(entre, exacta.numpy(), atol=1e-5)


def test_greedy_igual_a_transformers(chico, tmp_path, monkeypatch, capsys):
    """La continuacion greedy de ``generate`` (con cache, token por token) es el argmax
    de la referencia sobre la secuencia entera: lo que cuenta --greedy (PLAN 0.3a)."""
    inicio, nuevos = 12, 16
    with torch.no_grad():
        sec = chico.modelo.generate(
            torch.from_numpy(chico.ids[:2, :inicio]),
            max_new_tokens=nuevos,
            min_new_tokens=nuevos,
            do_sample=False,
        )
    assert sec.shape == (2, inicio + nuevos)
    np.save(tmp_path / "greedy.npy", sec.numpy())
    argv = ["referencia.py", "--modelo", str(chico.dir), "--dispositivo", "cpu"]
    argv += ["--ventanas", str(tmp_path / "greedy.npy"), "--dtype", "fp32"]
    argv += ["--trabajo", str(tmp_path / "t"), "--greedy", str(inicio)]
    monkeypatch.setattr(sys, "argv", argv)
    referencia.main()
    assert f"greedy desde {inicio}: 32/32 iguales" in capsys.readouterr().out


def test_bf16_y_fp16(chico, tmp_path):
    """En BF16 y fp16 la cuenta es la de ``from_pretrained(dtype=...)``, y los estados
    BF16 van a disco como int16 y vuelven sin perdida."""
    for nombre, dtype, en_disco in (
        ("bf16", torch.bfloat16, np.int16),
        ("fp16", torch.float16, np.float16),
    ):
        otro = q4.Qwen4MoeForCausalLM.from_pretrained(chico.dir, dtype=dtype).eval()
        ids = chico.ids[:2, :24]
        estados, lp = oraculo(otro, ids)
        assert estados[7].dtype == dtype
        mod = referencia.Modelo(chico.dir, None, "cpu", nombre)
        c = referencia.Corrida(mod, ids, tmp_path / nombre, micro=2).correr()
        crudo = c.estado("c07p0")
        assert crudo.dtype == en_disco
        mio = c.a_torch(crudo)
        assert mio.dtype == dtype and torch.equal(mio, estados[7])
        np.testing.assert_array_equal(c.a_numpy(mio), np.array(crudo))
        mio_lp = torch.stack([c.logprobs(s) for s in range(2)])
        assert float((mio_lp - lp).abs().max()) < 1e-5


def test_cli(chico, tmp_path, monkeypatch, capsys):
    np.save(tmp_path / "v.npy", chico.ids.astype(np.int32))
    np.save(tmp_path / "v_resp.npy", np.array([5, 0, 12]))
    comun = ["referencia.py", "--modelo", str(chico.dir), "--ventanas"]
    comun += [str(tmp_path / "v.npy"), "--dispositivo", "cpu", "--dtype", "fp32"]
    comun += ["--micro", "3", "--k", "7"]
    salida = str(tmp_path / "ref.npz")
    monkeypatch.setattr(
        sys, "argv", [*comun, "--trabajo", str(tmp_path / "t"), "--salida", salida]
    )
    referencia.main()
    r = np.load(salida)
    assert r["top_ids"].shape == (3, 39, 7) and r["lp_real"].shape == (3, 39)
    np.testing.assert_array_equal(r["siguiente"], chico.lp.argmax(-1).numpy())
    texto = capsys.readouterr().out
    assert "respuesta" in texto and "[17 pos]" in texto and "[117 pos]" in texto

    # Contra si misma: KL ~ 0 (queda lo que no entra en el top-7) y top-1 identico.
    monkeypatch.setattr(
        sys, "argv", [*comun, "--trabajo", str(tmp_path / "t"), "--ref"]
    )
    sys.argv += [salida, "--salida", str(tmp_path / "otra.npz")]
    referencia.main()
    otra = np.load(tmp_path / "otra.npz")
    assert np.abs(otra["kl"]).max() < 1e-3
    assert "top-1 acuerdo 1.0000" in capsys.readouterr().out


def test_nombres_del_indice_real():
    """Cada tensor de texto del indice publicado tiene su lugar en lo que carga la
    referencia, y no falta ninguno; lo demas es vision y MTP."""
    indice, config = DESCARGAS / "q4_index.json", DESCARGAS / "q4_config.json"
    if not (indice.exists() and config.exists()):
        pytest.skip(f"faltan {indice} y {config}")
    mapa = json.loads(indice.read_text())["weight_map"]
    cfg = q4.Qwen4MoeTextConfig.from_dict(json.loads(config.read_text())["text_config"])
    pref, usadas = "model.language_model.", set()
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            capa = q4.Qwen4MoeTextDecoderLayer(cfg, i)
        esperadas = set(capa.state_dict())
        base = f"{pref}layers.{i}."
        disco = {k[len(base) :] for k in mapa if k.startswith(base)}
        shards = {k for k in disco if ".ngram_embedding.shard_" in k}
        if capa.ple is not None:
            esperadas.discard("ple.ple_embedding.ngram_embedding.weight")
            assert len(shards) == cfg.split_ngram_parts
        assert disco - shards == esperadas, f"capa {i}"
        usadas |= {base + k for k in disco}
    with torch.device("meta"):
        final = set(referencia.Final(cfg).state_dict())
    mezcla = {k for k in mapa if k.startswith(pref + "hyper_connection_mixer.")}
    assert {k[len(pref) :] for k in mezcla} | {"lm_head.weight"} == final
    usadas |= mezcla | {"lm_head.weight", pref + "embed_tokens.weight"}
    assert usadas <= set(mapa)
    resto = {k.split(".")[0] + "." + k.split(".")[1] for k in set(mapa) - usadas}
    assert all(k == "model.visual" or k.startswith("mtp.") for k in resto), resto
