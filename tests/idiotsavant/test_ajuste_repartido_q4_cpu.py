# SPDX-License-Identifier: Apache-2.0
"""``entrenar_ajuste_q4.py --modo repartido`` (``ajuste_repartido_q4.py``) en CPU con el
modelo chico de Qwen4 y un W4 suyo armado como el servido: expertos rotados (familia
``moe`` con signos, ``down_proj`` sin signos) y redondeados a W4 g128 con
``cuant.rtn``, y la tabla de n-gramas en ``int4g32m`` con ``empaquetar`` del servidor.

Garantiza:

- los pesos que decuantiza ``ExpertosW4`` son, bit a bit, los de
  ``simular_w4a8.pesos_efectivos`` (en la base rotada), y la rotación de su entrada es
  ``cuant.rotar`` con la familia del ``residual_rotation``: con el peso sin redondear,
  la lineal rotada da lo mismo que la original;
- ``PleInt4`` da, bit a bit, lo que da ``Qwen4ExpPLEInt4g32mMethod.embedding`` del
  servidor con la tabla entera;
- la atención rala por trozos (sin máscara L×L) da lo mismo que ``sdpa`` con la máscara
  entera de la selección, y su gradiente también;
- con la LoRA en cero, el forward del modelo repartido (dos "placas" en CPU, recálculo,
  expertos W4, tabla int4g32m, atención rala) coincide con el forward de referencia del
  modelo W4 (transformers con los pesos efectivos de ``pesos_efectivos``, la entrada de
  los expertos rotada con ``cuant.rotar`` y la tabla del servidor) en fp32: logits
  ≤ 1e-4 de diferencia absoluta con 0 selecciones distintas (enrutador e indexador), con
  la diferencia por capa en la fila; y la pérdida es la entropía cruzada solo en las
  posiciones con máscara 1;
- el gradiente de la LoRA por el camino del entrenador (pasada sin gradiente con
  entradas guardadas y recálculo capa por capa de la última a la primera, entre dos
  dispositivos) coincide con diferencias finitas centradas en fp64, con las
  selecciones del punto base fijas por módulo (el recálculo elige lo mismo que la
  pasada: la fila lo cuenta);
- con el checkpoint real (si está en ``datos/``): un experto de ``q4-w4r368``
  decuantizado por este camino es el de ``cuant``, y la lineal rotada con la familia
  del config aproxima la de la base bf16 (error de W4, no de rotación); las filas de
  ``q4-w4r368-ple4`` que lee ``PleInt4`` son las del servidor; y la cuenta de memoria
  por placa (pesos exactos de las cabeceras; activaciones ESTIMADAS) para ventanas de
  20 480 tokens.

No prueba la placa, bf16 ni velocidad.

    lanzar_q4.py pruebas test_ajuste_repartido_q4_cpu.py --cpu --fondo
"""

import contextlib
import json
import pathlib
import sys
import types

import pytest
import torch
import torch.nn.functional as F

q4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

AQUI = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(AQUI))

import adaptador_q4 as ad  # noqa: E402
import ajuste_repartido_q4 as ar  # noqa: E402  (importa referencia: antes de topk)
import candado_gpu  # noqa: E402
import cuant  # noqa: E402
import entrenar_ajuste_q4 as ea  # noqa: E402
import modelo_chico as fijo  # noqa: E402
import referencia  # noqa: E402
import simular_w4a8 as sim  # noqa: E402
import test_entrenar_ajuste_q4_cpu as te  # noqa: E402
import topk_q4  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from vllm.idiotsavant import ple_int4g32m as fmt  # noqa: E402

CPU = torch.device("cpu")
BLOQUE_MOE, BLOQUE_DOWN = 128, 64
TOL_LOGITS = 1e-4


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(autouse=True)
def _instalado():
    """La selección del servidor y la atención rala, como el entrenador."""
    previo = q4.select_topk_indices
    topk_q4.instalar()
    ar.instalar_atencion()
    assert ar.atencion_instalada()
    yield
    q4.select_topk_indices = previo


@pytest.fixture(scope="module")
def w4(tmp_path_factory) -> pathlib.Path:
    """W4 del chico con la forma del servido: capa_NN.safetensors con los expertos,
    config con ``residual_rotation`` y la tabla de n-gramas int4g32m con su
    manifiesto."""
    d = tmp_path_factory.mktemp("w4")
    P = referencia.Pesos(fijo.DIR)
    cfg = fijo.config()
    sg = cuant.signos(cfg.hidden_size)
    for i in range(cfg.num_hidden_layers):
        p = f"{P.pref}layers.{i}.mlp.experts."

        def de(e, n, p=p):
            return P.get(f"{p}{e}.{n}.weight", dtype=torch.float32)

        E = range(cfg.num_experts)
        gu = torch.stack([torch.cat([de(e, "gate_proj"), de(e, "up_proj")]) for e in E])
        dn = torch.stack([de(e, "down_proj") for e in E])
        Qgu, Sgu = cuant.rtn(cuant.rotar(gu, BLOQUE_MOE, sg))
        Qd, Sd = cuant.rtn(cuant.rotar(dn, BLOQUE_DOWN))
        save_file(cuant.tensores_expertos(f"{sim.PREF}layers.{i}.mlp.experts", Qgu,
                                          Sgu, Qd, Sd), d / f"capa_{i:02d}.safetensors")
    familias = {
        "moe": {"lineales": list(sim.LINEALES_FAMILIA["moe"]), "ancho": len(sg),
                "bloque": BLOQUE_MOE, "signos": sim.signos_hex(sg),
                "por_placa": False},
        "down_proj": {"lineales": list(sim.LINEALES_FAMILIA["down_proj"]),
                      "ancho": None, "bloque": BLOQUE_DOWN, "signos": None,
                      "por_placa": False}}
    (d / "config.json").write_text(json.dumps(
        {"residual_rotation": {"modo": "entrada_q4", "familias": familias}}))
    trozos, tens = {}, {}
    base = f"{P.pref}layers.1.ple.ple_embedding.ngram_embedding."
    for k in range(4):
        clave = f"{base}shard_{k}.weight"
        x = P.get(clave, dtype=torch.float32)
        u8, _ = fmt.empaquetar(x)
        tens[clave] = u8
        trozos[str(k)] = {"clave": clave, "filas": u8.shape[0], "dim": x.shape[1],
                          "bytes_fila": u8.shape[1], "archivo": "ple4.safetensors"}
    save_file(tens, d / "ple4.safetensors")
    (d / "ple_int4g32m.json").write_text(json.dumps(
        {"formato": fmt.FORMATO, "escala_global": 1.0, "trozos": trozos}))
    return d


def _rot(d: pathlib.Path):
    fam = json.loads((d / "config.json").read_text())["residual_rotation"]["familias"]
    return sim.rotacion_de_familia(fam["moe"]), sim.rotacion_de_familia(
        fam["down_proj"])


def _repartido(w4, dtype=torch.float32, corte=3, trozo=7):
    return ar.ModeloRepartido(fijo.DIR, w4, w4, [CPU, CPU], dtype, corte, "cpu", trozo)


def test_expertos_w4_son_los_de_pesos_efectivos(w4):
    cfg = fijo.config()
    (bm, sgm), (bd, sgd) = _rot(w4)
    fam = json.loads((w4 / "config.json").read_text())["residual_rotation"]["familias"]
    rm = ar.rotacion_de_familia(fam["moe"])
    assert rm[0] == bm and torch.equal(rm[1], sgm) and sgd is None
    assert ar.rotacion_de_familia(fam["down_proj"]) == (bd, None)
    n, peor_rot = 0, 0.0
    P = referencia.Pesos(fijo.DIR)
    for i in range(cfg.num_hidden_layers):
        ex = ar.ExpertosW4.leer(w4, i, cfg, rm, (bd, sgd), CPU)
        ef = sim.pesos_efectivos(load_file(w4 / f"capa_{i:02d}.safetensors"), i,
                                 sim.EXPERTOS)
        for e in range(cfg.num_experts):
            gu = ar.decuant_w4(ex.gu_p[e], ex.gu_s[e], torch.float32)
            dn = ar.decuant_w4(ex.d_p[e], ex.d_s[e], torch.float32)
            assert torch.equal(gu, ef[sim.EXPERTOS[0]][e]), (i, e)
            assert torch.equal(dn, ef[sim.EXPERTOS[1]][e]), (i, e)
            n += 2
        # convención: x' = rotar(x) y W' = rotar(W) en la entrada dan la misma lineal
        x = torch.randn(5, cfg.hidden_size, dtype=torch.float64)
        W = P.get(f"{P.pref}layers.{i}.mlp.experts.0.gate_proj.weight",
                  dtype=torch.float64)
        assert torch.allclose(ex.rot_moe(x), cuant.rotar(x, bm, sgm), atol=1e-12)
        y = F.linear(ex.rot_moe(x), cuant.rotar(W, bm, sgm))
        peor_rot = max(peor_rot, float((y - F.linear(x, W)).abs().max()))
        xm = torch.randn(5, cfg.moe_intermediate_size, dtype=torch.float64)
        assert torch.allclose(ex.rot_down(xm), cuant.rotar(xm, bd), atol=1e-12)
    assert peor_rot < 1e-12
    print(f"fila ajuste prueba expertos-w4 ok {n} matrices decuantizadas iguales bit a "
          f"bit a pesos_efectivos; rotación de entrada = cuant.rotar (moe bloque {bm} "
          f"con signos, down bloque {bd}); lineal rotada contra la original "
          f"{peor_rot:.1e}")


def _ple_servidor(d: pathlib.Path):
    man = json.loads((d / "ple_int4g32m.json").read_text())
    trozos = [man["trozos"][str(k)] for k in range(len(man["trozos"]))]
    u8 = torch.cat([load_file(d / t["archivo"])[t["clave"]] for t in trozos])
    capa = types.SimpleNamespace(weight=u8, ple_dim=trozos[0]["dim"])
    met = fmt.Qwen4ExpPLEInt4g32mMethod(lugar="ram")
    return lambda ids: met.embedding(capa, ids)


def test_ple_int4_es_la_del_servidor(w4):
    cfg = fijo.config()
    with torch.device("meta"):
        capa = q4.Qwen4MoeTextDecoderLayer(cfg, 1)
    ng = capa.ple.ple_embedding.ngram_embedding
    ple = ar.PleInt4(w4, 1, ng.num_embeddings, ng.embedding_dim, torch.float32)
    servidor = _ple_servidor(w4)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, ng.num_embeddings, (2, 33, 5), generator=g)
    ids[0, 0, :] = torch.tensor([0, ng.num_embeddings - 1, 0, 7, 7])
    nuestro = ple(ids)
    esperado = servidor(ids)
    assert nuestro.shape == (*ids.shape, ng.embedding_dim)
    assert torch.equal(nuestro, esperado.float())
    with pytest.raises(IndexError):
        ple(torch.tensor([ng.num_embeddings]))
    print(f"fila ajuste prueba ple-int4 ok {ids.numel()} búsquedas iguales bit a bit "
          f"a Qwen4ExpPLEInt4g32mMethod.embedding ({ng.num_embeddings} filas de "
          f"{ng.embedding_dim}, {len(ple.mm)} trozos por mmap)")


def test_atencion_rala_igual_a_la_mascara_entera():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import build_selection_mask

    g = torch.Generator().manual_seed(2)
    B, H, KV, L, D, K = 1, 4, 2, 37, 16, 9
    q = torch.randn(B, H, L, D, generator=g, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, KV, L, D, generator=g, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, KV, L, D, generator=g, dtype=torch.float64, requires_grad=True)
    # causal, con -1 donde no hay tanto pasado (como select_compression_indices)
    idx = torch.full((B, L, K), -1, dtype=torch.long)
    for t in range(L):
        elegidos = torch.randperm(t + 1, generator=g)[:K]
        idx[0, t, : len(elegidos)] = elegidos
    modulo = types.SimpleNamespace(num_key_value_groups=H // KV, is_causal=False,
                                   _trozo_rala=5)
    esperado = sdpa_attention_forward(
        modulo, q, k, v, build_selection_mask(idx, L).unsqueeze(1), dropout=0.0,
        scaling=D**-0.5, is_causal=False)[0]
    rala, _ = ar.atencion_rala(modulo, q, k, v, None, scaling=D**-0.5, indices=idx)
    assert rala.shape == esperado.shape
    dif = float((rala - esperado).abs().max())
    w = torch.randn(esperado.shape, generator=g, dtype=torch.float64)
    g_e = torch.autograd.grad((esperado * w).sum(), (q, k, v))
    g_r = torch.autograd.grad((rala * w).sum(), (q, k, v))
    dif_g = max(float((a - b).abs().max()) for a, b in zip(g_e, g_r, strict=True))
    assert dif <= 1e-12 and dif_g <= 1e-12, (dif, dif_g)
    print(f"fila ajuste prueba atencion-rala ok por trozos de 5 contra sdpa con la "
          f"máscara entera en fp64: salida {dif:.1e}, gradiente {dif_g:.1e}")


def _referencia_w4(w4):
    """transformers con los pesos W4 efectivos: la verdad del forward del W4."""
    modelo = ea.cargar_modelo(fijo.DIR, CPU, torch.float32, "ram")
    (bm, sgm), (bd, sgd) = _rot(w4)

    def entrada(nombre, x, e):
        return cuant.rotar(x, bm, sgm) if nombre == "gate_up_proj" else cuant.rotar(
            x, bd, sgd)

    for i, capa in enumerate(modelo.model.layers):
        ex = capa.mlp.experts
        ef = sim.pesos_efectivos(load_file(w4 / f"capa_{i:02d}.safetensors"), i,
                                 sim.EXPERTOS)
        with torch.no_grad():
            ex.gate_up_proj.copy_(ef[sim.EXPERTOS[0]])
            ex.down_proj.copy_(ef[sim.EXPERTOS[1]])
        ex.forward = lambda x, ix, p, ex=ex: referencia._expertos(ex, entrada, x, ix, p)
        if capa.ple is not None:
            servidor = _ple_servidor(w4)
            capa.ple.ple_embedding.ngram_embedding.forward = (
                lambda ids, s=servidor: s(ids).float())
    return modelo


@contextlib.contextmanager
def _anotar_elecciones(capas):
    """{(capa, "router"|"indexador"): índices} de la última pasada."""
    vistas, asas = {}, []
    for i, capa in enumerate(capas):
        for sub in capa.modules():
            if isinstance(sub, q4.Qwen4MoeTextTopKRouter):
                asas.append(sub.register_forward_hook(
                    lambda _m, _a, s, i=i: vistas.__setitem__((i, "router"), s[2])))
            if isinstance(sub, q4.Qwen4MoeTextQSAIndexer):
                asas.append(sub.register_forward_hook(
                    lambda _m, _a, s, i=i: vistas.__setitem__((i, "indexador"), s)))
    try:
        yield vistas
    finally:
        for a in asas:
            a.remove()


def _distintas(a: dict, b: dict) -> dict:
    assert a.keys() == b.keys()
    out = {"router": 0, "indexador": 0}
    for k in a:
        x, y = a[k].sort(-1).values, b[k].sort(-1).values
        out[k[1]] += int((x != y).reshape(-1, x.shape[-1]).any(-1).sum())
    return out


def test_lora_en_cero_igual_al_forward_w4_de_referencia(w4):
    ref = _referencia_w4(w4)
    mr = _repartido(w4)
    loras = ad.poner(mr.raiz, 16, 32, 0)
    assert len(loras) == 50
    v = te._ventana(largo=40, semilla=3)
    ids = v.ids[None]
    estados_ref = {}
    with torch.no_grad(), _anotar_elecciones(ref.model.layers) as el_ref:
        asas = [c.register_forward_hook(
            lambda _m, _a, s, i=i: estados_ref.__setitem__(i, s.clone()))
            for i, c in enumerate(ref.model.layers)]
        logits_ref = ref(input_ids=ids).logits[0]
        for a in asas:
            a.remove()
        el_ref = dict(el_ref)
    with torch.no_grad(), _anotar_elecciones(mr.capas) as el_mr:
        h, entradas, _ = mr.adelante(ids, guardar=True)
        logits = mr.final(h)[0]
        el_mr = dict(el_mr)
        s, aciertos = mr.perdida(v, tanda=3, con_acierto=True)
    distintas = _distintas(el_ref, el_mr)
    salidas = [*entradas[1:], h]
    por_capa = [float((salidas[i] - estados_ref[i]).abs().max())
                for i in range(len(salidas))]
    dif = float((logits - logits_ref).abs().max())
    directa = F.cross_entropy(logits_ref[v.pos], v.tgt, reduction="sum")
    dif_ce = abs(float(s) - float(directa))
    texto = ", ".join(f"{x:.1e}" for x in por_capa)
    print(f"fila ajuste prueba w4-forward {'ok ' if dif <= TOL_LOGITS else 'MAL'} "
          f"logits del repartido (LoRA en cero) contra la referencia W4: {dif:.1e} "
          f"(tolerancia {TOL_LOGITS:g}); por capa {texto}; selecciones distintas: "
          f"{distintas['router']} tokens del enrutador, {distintas['indexador']} "
          f"consultas del indexador; pérdida en {v.n} posiciones con máscara 1 contra "
          f"la directa {dif_ce:.1e}")
    assert sum(distintas.values()) == 0, distintas
    assert dif <= TOL_LOGITS
    assert v.n < v.ids.numel() - 1
    assert dif_ce <= 1e-5 * float(directa)
    assert aciertos == int((logits_ref[v.pos].argmax(-1) == v.tgt).sum())


class _VigiaSalvoFp16(te._VigiaSimple):
    """Como en la prueba de una placa, salvo fp16: es el tipo en que están guardadas
    las escalas W4 y las S' de la tabla int4g32m (índices y vistas de esos buffers),
    que se suben a fp64 antes de operar."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, tuple | list) else (out,):
            if (isinstance(t, torch.Tensor) and t.is_floating_point()
                    and t.dtype not in (torch.float64, torch.float16)):
                self.simples.setdefault(getattr(func, "__qualname__", str(func)),
                                        str(t.dtype))
        return out


@contextlib.contextmanager
def _todo_en_doble():
    viejos = torch.float32, torch.float, torch.Tensor.float
    torch.float32 = torch.float = torch.float64
    torch.Tensor.float = lambda self, *a, **k: self.to(torch.float64)
    vigia = _VigiaSalvoFp16()
    try:
        with vigia:
            yield vigia
    finally:
        torch.float32, torch.float, torch.Tensor.float = viejos


class _FijasPorModulo:
    """Las elecciones del enrutador y del indexador por capa (no por orden: el
    recálculo va de la última a la primera). ``anotar`` guarda; ``fijar`` impone (el
    peso de cada experto sale igual de los logits del enrutador, con su gradiente);
    ``comprobar`` deja elegir y cuenta las que difieren de las anotadas."""

    def __init__(self, capas):
        self.capas, self.modo, self.anotadas = capas, "anotar", {}
        self.distintas = {"router": 0, "indexador": 0}
        self.actual = None

    def _ver(self, clave, idx):
        if self.modo == "anotar":
            if clave not in self.anotadas:
                self.anotadas[clave] = idx.detach().clone()
            return idx
        ref = self.anotadas[clave]
        if self.modo == "fijar":
            return ref
        x, y = idx.sort(-1).values, ref.sort(-1).values
        self.distintas[clave[1]] += int((x != y).reshape(-1, x.shape[-1]).any(-1).sum())
        return idx

    @contextlib.contextmanager
    def puesto(self):
        router_orig = q4.Qwen4MoeTextTopKRouter.forward
        topk_orig = q4.select_topk_indices
        sel, viejos = self, []

        def router(modulo, hidden_states):
            logits, top, idx = router_orig(modulo, hidden_states)
            elegidos = sel._ver((modulo._capa_sel, "router"), idx)
            if elegidos is idx:
                return logits, top, idx
            probs = F.softmax(logits, dtype=torch.float, dim=-1)
            top = probs.gather(-1, elegidos)
            if modulo.norm_topk_prob:
                top = top / top.sum(dim=-1, keepdim=True)
            return logits, top.to(logits.dtype), elegidos

        def topk(scores, budget, deterministic=False):
            idx = topk_orig(scores, budget, deterministic)
            return sel._ver((sel.actual, "indexador"), idx)

        for i, capa in enumerate(self.capas):
            capa.mlp.gate._capa_sel = i
            if capa.layer_type != "linear_attention":
                ix = capa.self_attn.indexer
                previo = ix.forward

                def envuelto(*a, i=i, previo=previo, **k):
                    sel.actual = i
                    return previo(*a, **k)

                viejos.append((ix, previo))
                ix.forward = envuelto
        q4.Qwen4MoeTextTopKRouter.forward = router
        q4.select_topk_indices = topk
        try:
            yield self
        finally:
            q4.Qwen4MoeTextTopKRouter.forward = router_orig
            q4.select_topk_indices = topk_orig
            for ix, previo in viejos:
                ix.forward = previo


def test_gradiente_del_recalculo_contra_diferencias_finitas_en_doble(w4):
    mr = _repartido(w4, dtype=torch.float64, corte=4, trozo=6)
    loras = ad.poner(mr.raiz, 4, 8, 1)
    for lo in loras.values():
        lo.double()
    te._azar_b(loras, escala=0.05)
    mr.train(True)
    v = te._ventana(largo=36, semilla=11)
    params = ad.parametros(loras)
    assert all(p.dtype == torch.float64 for p in params)
    g = torch.Generator().manual_seed(5)
    direcciones = {"todos": [torch.randn(p.shape, generator=g, dtype=torch.float64)
                             for p in params]}
    for corto in te.MODULOS_FD:
        nombre = f"model.layers.{corto}"
        assert nombre in loras, nombre
        for lado in ("A", "B"):
            p = getattr(loras[nombre], f"lora_{lado}")
            direcciones[f"{corto}.{lado}"] = [
                torch.randn(q.shape, generator=g, dtype=torch.float64) if q is p
                else torch.zeros_like(q) for q in params]
    sel = _FijasPorModulo(mr.capas)

    def en(dirs, eps):
        with torch.no_grad():
            for p, d in zip(params, dirs, strict=True):
                p.add_(eps * d)
            val = float(mr.perdida(v, tanda=4)[0])
            for p, d in zip(params, dirs, strict=True):
                p.sub_(eps * d)
        return val

    filas, malos = [], []
    with _todo_en_doble() as vigia, sel.puesto():
        sel.modo = "anotar"
        s0 = float(mr.perdida(v, tanda=4)[0])
        assert {k[1] for k in sel.anotadas} == {"router", "indexador"}
        sel.modo = "comprobar"
        s = mr.perdida_y_gradiente(v, 1.0, tanda=4)
        grad = [p.grad.clone() for p in params]
        assert sel.distintas == {"router": 0, "indexador": 0}, sel.distintas
        sel.modo = "fijar"
        for clave, dirs in direcciones.items():
            an = sum(float((a * d).sum()) for a, d in zip(grad, dirs, strict=True))
            rels = []
            for eps in te.EPS_FD:
                nu = (en(dirs, eps) - en(dirs, -eps)) / (2 * eps)
                rels.append(abs(an - nu) / max(abs(an), 1e-12))
            filas.append((clave, an, rels))
            if min(rels) > 1e-6:
                malos.append(clave)
    assert not vigia.simples, vigia.simples
    assert s == s0
    for clave, an, rels in filas:
        print(f"fila ajuste prueba recalculo-{clave} "
              f"{'MAL' if clave in malos else 'ok '} analítica {an:.6e}; dif. rel. "
              "por eps " + ", ".join(f"{e:.0e}:{r:.1e}" for e, r in zip(
                  te.EPS_FD, rels, strict=True)))
    assert not malos, f"gradiente distinto de las diferencias finitas en {malos}"
    peor = max(min(r) for _, _, r in filas)
    print(f"fila ajuste prueba recalculo ok gradiente del recálculo capa por capa "
          f"(capas 0-{mr.corte - 1} | {mr.corte}-{len(mr.capas) - 1}, entradas en CPU, "
          f"expertos W4, atención rala por trozos de 6) contra diferencias finitas en "
          f"fp64 con las elecciones fijas por capa: {len(filas)} direcciones, peor "
          f"mejor dif. rel. {peor:.1e}; el recálculo eligió lo mismo que la pasada "
          "(0 distintas)")


def _correr(w4, datos, salida, *extra):
    return ea.main(["--modo", "repartido", "--base", str(fijo.DIR), "--w4", str(w4),
                    "--ple4", str(w4), "--placas", "cpu,cpu", "--corte", "3",
                    "--trozo-atencion", "7", "--datos", str(datos), "--salida",
                    str(salida), "--dtype", "fp32", "--acumulacion", "2", "--pasos",
                    "3", "--guardar-cada", "1", "--validar-ventanas", "2",
                    "--tanda-perdida", "7", "--hilos", "1", *extra])


def test_lazo_repartido_cortado_y_retomado(w4, tmp_path, capsys):
    """El entrenador entero con ``--modo repartido`` en dos "placas" de CPU: filas,
    adaptador con los nombres del checkpoint, y cortado y retomado bit a bit."""
    datos = te._datos(tmp_path / "datos")
    _correr(w4, datos, tmp_path / "a")
    out = capsys.readouterr().out
    _correr(w4, datos, tmp_path / "b", "--tiempo-max-min", "1e-9")
    assert "fila ajuste tiempo ok" in capsys.readouterr().out
    _correr(w4, datos, tmp_path / "b")
    retomada = capsys.readouterr().out
    assert "fila ajuste retoma ok  desde el paso 1 de 3" in retomada
    ca, ta = ad.leer(tmp_path / "a" / "adaptador")
    cb, tb = ad.leer(tmp_path / "b" / "adaptador")
    assert ca == cb and sorted(ta) == sorted(tb) and len(ca["target_modules"]) == 50
    for n in ta:
        assert torch.equal(ta[n][0], tb[n][0]) and torch.equal(ta[n][1], tb[n][1]), n
    assert any(float(b.abs().max()) > 0 for _, b in ta.values())
    for linea in ("fila ajuste topk ok  topk_q4.topk_estable",
                  "fila ajuste atencion ok  rala_q4",
                  "fila ajuste modelo ok  repartido",
                  "fila ajuste validacion paso 0 ok", "fila ajuste paso 3/3 ok",
                  "fila ajuste resumen ok "):
        assert linea in out, linea
    with pytest.raises(SystemExit, match="otra corrida"):
        _correr(w4, datos, tmp_path / "b", "--trozo-atencion", "7", "--tasa", "2e-4")
    assert ea.main(["--modo", "repartido", "--base", str(fijo.DIR), "--w4", str(w4),
                    "--ple4", str(w4), "--placas", "cpu,cpu", "--solo-cuenta"]) == 0
    cuenta = capsys.readouterr().out
    assert "fila ajuste cuenta placa 1 ok" in cuenta and "(estimado)" in cuenta
    pasos = [json.loads(x) for x in (tmp_path / "a" / "metricas.jsonl").read_text()
             .splitlines() if '"paso"' in x]
    print(f"fila ajuste prueba lazo-repartido ok 3 pasos en cpu,cpu (corte 3); "
          f"cortada en el 1 y retomada: {len(ta)} pares A/B iguales bit a bit; "
          f"pérdida {pasos[0]['perdida']:.4f} -> {pasos[-1]['perdida']:.4f}")


def test_cuenta_de_memoria_del_chico(w4):
    c = ar.cuenta_memoria(fijo.DIR, w4, w4, 2, 3, 40, 16, 8, "cpu")
    assert c["corte"] == 3 and len(c["placas"]) == 2
    assert c["placas"][0]["capas"] == "0-2" and c["placas"][1]["capas"] == "3-7"
    mr = _repartido(w4)
    loras = ad.poner(mr.raiz, 16, 32, 0)
    assert c["lora_parametros"] == sum(p.numel() for p in ad.parametros(loras))
    exp = sum(b.numel() * b.element_size() for n, b in mr.raiz.named_buffers()
              if n.rsplit(".", 1)[-1] in ("gu_p", "gu_s", "d_p", "d_s"))
    assert abs(c["expertos_gib"] * 2**30 - exp) < 1
    print(f"fila ajuste prueba cuenta ok expertos {exp:,} bytes y LoRA "
          f"{c['lora_parametros']:,} parámetros iguales a los del modelo armado")


# ------------------------------------------------------------------ checkpoint real

DATOS = candado_gpu.datos()
REAL_W4, REAL_PLE4, REAL_BASE = (DATOS / "q4-w4r368", DATOS / "q4-w4r368-ple4",
                                 DATOS / "q4-base")
hay_real = pytest.mark.skipif(
    not all((d / "config.json").is_file() for d in (REAL_W4, REAL_PLE4, REAL_BASE)),
    reason="sin el checkpoint real en datos/")


@hay_real
def test_real_expertos_y_rotacion():
    """Capa 0, expertos 0 y 255: decuantizado igual que cuant y, con la rotación de la
    familia del config, la lineal W4 aproxima la de la base bf16 (con la rotación mal
    tratada el error relativo sería ~1)."""
    fam = json.loads((REAL_W4 / "config.json").read_text())["residual_rotation"][
        "familias"]
    rm, rd = ar.rotacion_de_familia(fam["moe"]), ar.rotacion_de_familia(
        fam["down_proj"])
    rot_m, rot_d = ar.Rotacion(*rm), ar.Rotacion(*rd)
    P = referencia.Pesos(REAL_BASE)
    filas = []
    with safe_open(str(REAL_W4 / "capa_00.safetensors"), "pt") as f:
        for e in (0, 255):
            b = f"{sim.PREF}layers.0.mlp.experts.{e}."
            for n, nb, rot in (("gate_proj", 0, rot_m), ("up_proj", 1, rot_m),
                               ("down_proj", None, rot_d)):
                pk = f.get_tensor(b + n + ".weight_packed")
                sc = f.get_tensor(b + n + ".weight_scale")
                forma = f.get_tensor(b + n + ".weight_shape")
                W4 = ar.decuant_w4(pk, sc, torch.float32)
                assert torch.equal(W4, cuant.decuant(cuant.desempaquetar(pk, forma),
                                                     sc)), (e, n)
                clave = f"{P.pref}layers.0.mlp.experts." + (
                    "gate_up_proj" if nb is not None else "down_proj")
                with safe_open(P.ruta(clave), "pt") as fb:
                    t = fb.get_slice(clave)[e]
                W = t.float()
                if nb is not None:
                    medio = W.shape[0] // 2
                    W = W[:medio] if nb == 0 else W[medio:]
                x = torch.randn(64, W.shape[1], generator=torch.Generator()
                                .manual_seed(e))
                y = F.linear(x, W)
                y4 = F.linear(rot(x), W4)
                rel = float((y4 - y).norm() / y.norm())
                sin = float((F.linear(x, W4) - y).norm() / y.norm())
                filas.append((e, n, rel, sin))
                assert rel < 0.3 and sin > 0.8, (e, n, rel, sin)
    print("fila ajuste prueba real-expertos ok capa 0 de q4-w4r368 contra q4-base: "
          + "; ".join(f"e{e} {n} error rel. {r:.3f} (sin rotar {s:.2f})"
                      for e, n, r, s in filas))


@hay_real
def test_real_ple_y_cuenta():
    man = json.loads((REAL_PLE4 / "ple_int4g32m.json").read_text())
    t0 = man["trozos"]["0"]
    filas_total = sum(t["filas"] for t in man["trozos"].values())
    ple = ar.PleInt4(REAL_PLE4, 1, filas_total, t0["dim"], torch.float32)
    g = torch.Generator().manual_seed(4)
    met = fmt.Qwen4ExpPLEInt4g32mMethod(lugar="ram")
    n = 0
    for k in torch.randint(0, len(man["trozos"]), (6,), generator=g).tolist():
        t = man["trozos"][str(k)]
        ini = sum(man["trozos"][str(j)]["filas"] for j in range(k))
        r = int(torch.randint(0, t["filas"] - 4, (1,), generator=g))
        with safe_open(str(REAL_PLE4 / t["archivo"]), "pt") as f:
            u8 = f.get_slice(t["clave"])[r:r + 4]
        capa = types.SimpleNamespace(weight=u8, ple_dim=t["dim"])
        esperado = met.embedding(capa, torch.arange(4))
        assert torch.equal(ple(torch.arange(ini + r, ini + r + 4)), esperado.float())
        n += 4
    c = ar.cuenta_memoria(REAL_BASE, REAL_W4, REAL_PLE4, 2, None, 20480, 16, 2048,
                          "cpu")
    print(f"fila ajuste prueba real-ple ok {n} filas de q4-w4r368-ple4 iguales a las "
          f"del servidor ({len(man['trozos'])} trozos, {filas_total:,} filas)")
    print(f"fila ajuste prueba real-cuenta ok ESTIMADA, ventanas de 20 480 tokens, "
          f"corte {c['corte']}: " + "; ".join(
              f"placa {r} capas {p['capas']}: pesos {p['pesos_gib']:.2f} + LoRA "
              f"{p['lora_gib']:.2f} + activaciones {p['activaciones_gib']:.2f} = "
              f"{p['total_gib']:.2f} GiB" for r, p in enumerate(c["placas"]))
          + f"; RAM entradas {c['ram']['entradas_gib']:.2f} GiB, tabla PLE mmap "
          f"{c['ram']['tabla_ple_mmap_gib']:.2f} GiB")
