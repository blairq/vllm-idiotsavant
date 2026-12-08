# SPDX-License-Identifier: Apache-2.0
"""entrenar_ajuste_q4.py (--modo una-placa) y fusionar_ajuste_q4.py en CPU con el modelo
chico de Qwen4 (``tests/idiotsavant/datos/q4_chico``: 8 capas con GDN, atención rala con
indexador, MoE con experto compartido, PLE y HC de 4 flujos).

Garantiza:

- con B = 0 la LoRA no cambia nada (logits idénticos bit a bit) y está en las 10
  lineales de la receta de cada capa, y en ninguna otra;
- la pérdida por tandas del lm_head es la entropía cruzada en las posiciones cuyo token
  siguiente tiene máscara 1, y su gradiente es el de la cuenta directa sin recálculo;
- el gradiente de la LoRA coincide con diferencias finitas centradas en doble precisión
  (todo el modelo en fp64, incluidas las cuentas que transformers sube a fp32), por
  direcciones de A y de B en módulos de GDN, de atención y del experto compartido. Las
  selecciones discretas (expertos del enrutador, top-k del indexador) quedan fijas en
  las del punto base durante la comprobación: la pérdida es constante a trozos en
  ellas, y la fila cuenta cuántas cambian si se dejan libres;
- el lazo entero: filas, métricas, adaptador en formato peft, y una corrida cortada y
  retomada da el mismo adaptador, bit a bit, que una sin cortar; un estado de otra
  corrida se rechaza;
- la selección del indexador que el entrenador instala en transformers es la del
  servidor (``topk_estable`` de ``ops/qsa.py`` y SK-95), empates incluidos;
- la fusión (por índice y completa) da en el forward lo mismo que base + LoRA (fp64 con
  elecciones impuestas ≤ 1e-10; fp32 libre ≤ 1e-4 sin elecciones distintas), y escribe
  solo lo tocado (por índice).

No prueba la placa, bf16, el checkpoint real ni la tabla PLE en la RAM con una placa.

    lanzar_q4.py pruebas test_entrenar_ajuste_q4_cpu.py --cpu --fondo
"""

import contextlib
import json
import pathlib
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

q4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

AQUI = pathlib.Path(__file__).resolve().parents[2] / "tools/idiotsavant/qwen4_looped"
sys.path.insert(0, str(AQUI))

import adaptador_q4 as ad  # noqa: E402
import entrenar_ajuste_q4 as ea  # noqa: E402
import fusionar_ajuste_q4 as fa  # noqa: E402
import modelo_chico as fijo  # noqa: E402
import referencia  # noqa: E402,F401  (cambia el top-k al importarse: antes de instalar)
import topk_q4  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


@pytest.fixture(autouse=True)
def _topk_del_servidor():
    """Todos los forwards de este archivo con la selección del servidor, como el
    entrenador."""
    previo = q4.select_topk_indices
    topk_q4.instalar()
    yield
    q4.select_topk_indices = previo


def test_topk_igual_al_servidor():
    """``topk_q4.topk_estable`` (la que el entrenador pone en transformers) elige el
    mismo conjunto que ``topk_estable`` del servidor y que la emulación de SK-95, con
    empates en 0.0 y -0.0, largos menores y mayores que k y basura fuera del largo; y
    es la que llama el forward de transformers."""
    import sk95_emu

    from vllm.models.qwen4_exp.nvidia.ops import qsa as Q

    g = torch.Generator().manual_seed(0)
    filas, cols, empatadas = 0, 0, 0
    for k, ancho in ((8, 40), (128, 300), (512, 1100)):
        n = 64
        vals = torch.randn(n, ancho, generator=g).relu()  # mitad en 0.0
        pocos = torch.randint(0, 3, (n, ancho), generator=g).float()
        vals = torch.where(torch.rand(n, ancho, generator=g) < 0.5, vals, pocos)
        vals[torch.rand(n, ancho, generator=g) < 0.2] = -0.0
        largos = torch.randint(0, ancho + 1, (n,), generator=g, dtype=torch.int32)
        largos[:4] = torch.tensor([0, 1, k, k + 1], dtype=torch.int32)
        col = torch.arange(ancho)
        fuera = col[None, :] >= largos[:, None]
        basura = vals.masked_fill(fuera, 1e9)  # el servidor no mira fuera del largo
        puntajes = vals.masked_fill(fuera, float("-inf"))  # como transformers
        topk_q4.reiniciar()
        nuestro = topk_q4.topk_estable(puntajes, k)
        empatadas += topk_q4.EMPATES["empatan"]
        kk = min(k, ancho)
        nuestro = torch.where(nuestro < 0, ancho, nuestro).sort(-1).values
        nuestro = torch.where(nuestro == ancho, -1, nuestro).to(torch.int32)
        servidor = torch.empty(n, kk, dtype=torch.int32)
        Q.topk_estable(basura, largos, k, servidor)
        sk95 = sk95_emu.seleccion(basura.numpy(), largos.numpy(), k)[:, :kk]
        assert torch.equal(nuestro, servidor), k
        assert np.array_equal(nuestro.numpy(), sk95), k
        filas += n
        cols += ancho
    assert empatadas > 0, "la prueba no tiene empates en el corte"
    assert q4.select_topk_indices is topk_q4.topk_estable
    # el forward de transformers pasa por ella
    topk_q4.reiniciar()
    with torch.no_grad():
        _modelo()(input_ids=torch.from_numpy(np.load(fijo.DIR / "ventanas.npy")))
    e = dict(topk_q4.EMPATES)
    assert e["consultas"] > 0 and e["eligen"] > 0
    print(f"fila ajuste prueba topk ok igual al servidor (ops/qsa.py topk_estable) y a "
          f"SK-95 (emulación) en {filas} filas, {empatadas} con empate en el corte; "
          f"forward del chico: {topk_q4.texto_empates()}")


def _modelo(base=fijo.DIR, dtype=torch.float32):
    return ea.cargar_modelo(pathlib.Path(base), CPU, dtype, "ram")


def _ventana(largo=40, semilla=3, frac=0.3) -> ea.Ventana:
    g = torch.Generator().manual_seed(semilla)
    ids = torch.randint(0, fijo.VOCAB, (largo,), generator=g)
    m = (torch.rand(largo - 1, generator=g) < frac).long()
    m[-1] = 1
    pos = m.nonzero().squeeze(1)
    return ea.Ventana(f"v{semilla}", ids, pos, ids[pos + 1])


def _azar_b(loras, escala=0.02, semilla=7):
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for n in sorted(loras):
            b = loras[n].lora_B
            b.copy_(escala * torch.randn(b.shape, generator=g, dtype=torch.float64)
                    .to(b.dtype))


def test_lora_en_cero_no_cambia_nada():
    modelo = _modelo()
    ids = torch.from_numpy(np.load(fijo.DIR / "ventanas.npy"))
    with torch.no_grad():
        antes = modelo(input_ids=ids).logits
    loras = ad.poner(modelo, 16, 32, 0)
    with torch.no_grad():
        despues = modelo(input_ids=ids).logits
    assert torch.equal(antes, despues)
    tipos = modelo.config.layer_types
    esperado = sum(3 if t == "linear_attention" else 4 for t in tipos) + 3 * len(tipos)
    assert len(loras) == esperado == 50
    hojas = {n.split(".", 3)[-1] for n in loras}
    assert hojas == set(ad.MODULOS)
    assert all(p.requires_grad == ("lora_" in n) for n, p in modelo.named_parameters())
    print(f"fila ajuste prueba lora-cero ok logits iguales bit a bit con B = 0; "
          f"{len(loras)} lineales, {sum(p.numel() for p in ad.parametros(loras)):,} "
          "entrenables")


def _ce_directa(modelo, v: ea.Ventana) -> torch.Tensor:
    logits = modelo(input_ids=v.ids[None]).logits[0].float()
    return F.cross_entropy(logits[v.pos], v.tgt, reduction="sum")


def test_perdida_por_tandas_y_su_gradiente():
    modelo = _modelo()
    loras = ad.poner(modelo, 16, 32, 0)
    _azar_b(loras)
    v = _ventana()
    params = ad.parametros(loras)
    directa = _ce_directa(modelo, v)
    g_dir = torch.autograd.grad(directa, params)
    ea.recalcular_por_capa(modelo)
    modelo.train()
    tandas, _ = ea.perdida_ventana(modelo, v, CPU, tanda=3)
    g_tan = torch.autograd.grad(tandas, params)
    with torch.no_grad():
        evaluada, aciertos = ea.perdida_ventana(modelo, v, CPU, 5, con_acierto=True)
        logits = modelo(input_ids=v.ids[None]).logits[0]
    assert v.n > 5
    assert float((tandas - directa).abs()) <= 1e-5 * float(directa.abs())
    assert float((evaluada - directa).abs()) <= 1e-5 * float(directa.abs())
    assert aciertos == int((logits[v.pos].argmax(-1) == v.tgt).sum())
    num = max(float((a - b).abs().max()) for a, b in zip(g_tan, g_dir, strict=True))
    den = max(float(b.abs().max()) for b in g_dir)
    assert num <= 1e-5 * den, (num, den)
    print(f"fila ajuste prueba perdida ok tandas de 3 contra logits completos: "
          f"pérdida {float(tandas):.6f}, gradiente con recálculo dif. rel. "
          f"{num / den:.1e} en {v.n} posiciones")


@contextlib.contextmanager
def _todo_en_doble():
    """transformers sube a fp32 adentro (normas, regla delta, ruteo, indexador): para
    la verdad en fp64 esas subidas pasan a fp64 mientras dura."""
    viejos = torch.float32, torch.float, torch.Tensor.float
    torch.float32 = torch.float = torch.float64
    torch.Tensor.float = lambda self, *a, **k: self.to(torch.float64)
    vigia = _VigiaSimple()
    try:
        with vigia:
            yield vigia
    finally:
        torch.float32, torch.float, torch.Tensor.float = viejos


class _VigiaSimple(torch.overrides.TorchFunctionMode):
    """Anota cada operación que devuelve un tensor de coma flotante que no es fp64:
    si alguna queda, la verdad en doble no es tal."""

    def __init__(self):
        super().__init__()
        self.simples: dict[str, str] = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, tuple | list) else (out,):
            if (isinstance(t, torch.Tensor) and t.is_floating_point()
                    and t.dtype != torch.float64):
                self.simples.setdefault(getattr(func, "__qualname__", str(func)),
                                        str(t.dtype))
        return out


class _Selecciones:
    """Las elecciones discretas del forward: los expertos del enrutador por token y los
    índices del top-k del indexador, en el orden en que se hacen. ``anotar`` las guarda
    como las del punto base; ``libre`` las deja elegir y las guarda en ``vistas``;
    ``fijar`` impone las anotadas (el peso de cada experto sigue saliendo de los logits
    del enrutador, con su gradiente). Sin recálculo por capa: el replay es por orden."""

    def __init__(self):
        self.modo = "libre"
        self.anotadas: dict = {}
        self.vistas: dict = {}
        self.cuenta: dict = {}

    def reiniciar(self, modo: str) -> "_Selecciones":
        self.modo, self.vistas, self.cuenta = modo, {}, {}
        return self

    def _clave(self, tipo):
        n = self.cuenta.get(tipo, 0)
        self.cuenta[tipo] = n + 1
        return tipo, n

    def _guardar(self, clave, idx):
        self.vistas[clave] = idx.detach().clone()
        if self.modo == "anotar":
            self.anotadas[clave] = idx.detach().clone()

    def distintas(self) -> dict[str, int]:
        """Por tipo, cuántas filas (token o consulta) eligieron otra cosa que en la
        anotación."""
        out = {"router": 0, "indexador": 0}
        for clave, idx in self.vistas.items():
            ref = self.anotadas[clave]
            out[clave[0]] += int((idx.sort(-1).values != ref.sort(-1).values)
                                 .reshape(-1, idx.shape[-1]).any(-1).sum())
        return out

    @contextlib.contextmanager
    def puesto(self):
        router_orig = q4.Qwen4MoeTextTopKRouter.forward
        topk_orig = q4.select_topk_indices
        sel = self

        def router(modulo, hidden_states):
            clave = sel._clave("router")
            if sel.modo != "fijar":
                out = router_orig(modulo, hidden_states)
                sel._guardar(clave, out[2])
                return out
            h = hidden_states.reshape(-1, modulo.hidden_dim)
            logits = F.linear(h, modulo.weight)
            probs = F.softmax(logits, dtype=torch.float, dim=-1)
            idx = sel.anotadas[clave]
            top = probs.gather(-1, idx)
            if modulo.norm_topk_prob:
                top = top / top.sum(dim=-1, keepdim=True)
            sel._guardar(clave, idx)
            return logits, top.to(logits.dtype), idx

        def topk(scores, budget, deterministic=False):
            clave = sel._clave("indexador")
            if sel.modo == "fijar":
                idx = sel.anotadas[clave]
            else:
                idx = topk_orig(scores, budget, deterministic)
            sel._guardar(clave, idx)
            return idx

        q4.Qwen4MoeTextTopKRouter.forward = router
        q4.select_topk_indices = topk
        try:
            yield self
        finally:
            q4.Qwen4MoeTextTopKRouter.forward = router_orig
            q4.select_topk_indices = topk_orig


# (capa, módulo) de cada tipo: GDN, atención completa y experto compartido (la capa 1
# es la del PLE)
MODULOS_FD = ("0.linear_attn.in_proj_qkv", "4.linear_attn.out_proj",
              "3.self_attn.q_proj", "7.self_attn.v_proj",
              "1.mlp.shared_expert.down_proj", "5.mlp.shared_expert.gate_proj")
EPS_FD = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def test_gradiente_contra_diferencias_finitas_en_doble():
    modelo = _modelo()
    # grouped_mm no acepta fp64: el bucle por experto de transformers (la misma cuenta)
    modelo.set_experts_implementation("eager")
    loras = ad.poner(modelo, 4, 8, 1)
    modelo.double()
    _azar_b(loras, escala=0.05)
    modelo.train()
    v = _ventana(largo=36, semilla=11)
    params = ad.parametros(loras)
    g = torch.Generator().manual_seed(5)
    # dirección global (todos los A y B) y, por módulo, una solo en A y otra solo en B
    direcciones = {"todos": [torch.randn(p.shape, generator=g, dtype=torch.float64)
                             for p in params]}
    for corto in MODULOS_FD:
        nombre = f"model.layers.{corto}"
        assert nombre in loras, nombre
        for lado in ("A", "B"):
            p = getattr(loras[nombre], f"lora_{lado}")
            direcciones[f"{corto}.{lado}"] = [
                torch.randn(q.shape, generator=g, dtype=torch.float64) if q is p
                else torch.zeros_like(q) for q in params]
    sel = _Selecciones()

    def perdida(modo):
        sel.reiniciar(modo)
        s, _ = ea.perdida_ventana(modelo, v, CPU, tanda=4)
        return s

    def en(dirs, eps, modo):
        with torch.no_grad():
            for p, d in zip(params, dirs, strict=True):
                p.add_(eps * d)
            val = float(perdida(modo))
            for p, d in zip(params, dirs, strict=True):
                p.sub_(eps * d)
        return val, sel.distintas()

    filas, malos = [], []
    with _todo_en_doble() as vigia, sel.puesto():
        s = perdida("anotar")
        grad = torch.autograd.grad(s, params)
        base = sel.anotadas.copy()
        assert sum(k[0] == "router" for k in base) >= 1
        assert sum(k[0] == "indexador" for k in base) >= 1
        # (b) libre: cuántas elecciones cambian en x ± eps (dirección global)
        libres = []
        for eps in EPS_FD:
            mas, cm = en(direcciones["todos"], eps, "libre")
            menos, cn = en(direcciones["todos"], -eps, "libre")
            libres.append((eps, (mas - menos) / (2 * eps),
                           {k: cm[k] + cn[k] for k in cm}))
        # (a) y (c) con las elecciones del punto base fijas
        for clave, dirs in direcciones.items():
            an = sum(float((a * d).sum()) for a, d in zip(grad, dirs, strict=True))
            rels = []
            for eps in EPS_FD:
                mas, cm = en(dirs, eps, "fijar")
                menos, cn = en(dirs, -eps, "fijar")
                assert not any(cm.values()) and not any(cn.values())
                nu = (mas - menos) / (2 * eps)
                rels.append(abs(an - nu) / max(abs(an), 1e-12))
            filas.append((clave, an, rels))
            if min(rels) > 1e-6:
                malos.append(clave)
    assert s.dtype == torch.float64
    assert not vigia.simples, vigia.simples
    an_todos = filas[0][1]
    print("fila ajuste prueba diferencias-libre --- dirección global, elecciones "
          f"libres: analítica {an_todos:.9f}; " + "; ".join(
              f"eps {e:.0e}: {nu:.9f} ({c['router']} tokens con otros expertos, "
              f"{c['indexador']} consultas con otro top-k)" for e, nu, c in libres))
    for clave, an, rels in filas:
        print(f"fila ajuste prueba diferencias-{clave} "
              f"{'MAL' if clave in malos else 'ok '} analítica {an:.6e}; dif. rel. "
              "por eps " + ", ".join(f"{e:.0e}:{r:.1e}" for e, r in zip(EPS_FD, rels,
                                                                       strict=True)))
    assert not malos, f"gradiente distinto de las diferencias finitas en {malos}"
    peor = max(min(r) for _, _, r in filas)
    print(f"fila ajuste prueba diferencias ok en fp64 con las elecciones discretas del "
          f"punto base fijas: {len(filas)} direcciones (global y A, B de "
          f"{len(MODULOS_FD)} módulos de GDN, atención y experto compartido); peor "
          f"mejor dif. rel. {peor:.1e} en el barrido de eps 1e-4 a 1e-8")


def _datos(d: pathlib.Path, n_entr=6, n_val=2) -> pathlib.Path:
    d.mkdir(parents=True)
    for nombre, n, sem in (("entrenamiento", n_entr, 100), ("validacion", n_val, 200)):
        ids, mascara, vent = [], [], []
        for k in range(n):
            v = _ventana(largo=24 + 4 * k, semilla=sem + k)
            m = np.zeros(v.ids.numel(), np.uint8)
            m[v.pos.numpy() + 1] = 1
            vent.append({"id": v.id, "inicio": sum(map(len, ids)),
                         "largo": v.ids.numel(), "entrenados": int(m.sum())})
            ids.append(v.ids.numpy().astype(np.uint32))
            mascara.append(m)
        np.save(d / f"{nombre}.ids.npy", np.concatenate(ids))
        np.save(d / f"{nombre}.mascara.npy", np.concatenate(mascara))
        (d / f"{nombre}.ventanas.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in vent))
    return d


def _correr(datos, salida, *extra):
    return ea.main(["--base", str(fijo.DIR), "--datos", str(datos), "--salida",
                    str(salida), "--dispositivo", "cpu", "--dtype", "fp32",
                    "--acumulacion", "2", "--pasos", "3", "--guardar-cada", "1",
                    "--validar-ventanas", "2", "--tanda-perdida", "7", "--hilos", "1",
                    *extra])


def test_lazo_cortado_y_retomado_da_lo_mismo(tmp_path, capsys):
    datos = _datos(tmp_path / "datos")
    vs = ea.leer_particion(datos, "entrenamiento")
    assert len(vs) == 6 and all(v.n > 0 for v in vs)
    m = np.load(datos / "entrenamiento.mascara.npy")
    assert vs[0].pos.tolist() == (np.nonzero(m[1:vs[0].ids.numel()])[0]).tolist()
    _correr(datos, tmp_path / "a")
    out = capsys.readouterr().out
    _correr(datos, tmp_path / "b", "--tiempo-max-min", "1e-9")
    corte = capsys.readouterr().out
    assert "fila ajuste tiempo ok" in corte and "paso 1/3" in corte
    assert not (tmp_path / "b" / "adaptador").exists()
    _correr(datos, tmp_path / "b")
    retomada = capsys.readouterr().out
    assert "fila ajuste retoma ok  desde el paso 1 de 3" in retomada
    assert "paso 1/3" not in retomada and "paso 3/3 ok" in retomada
    ca, ta = ad.leer(tmp_path / "a" / "adaptador")
    cb, tb = ad.leer(tmp_path / "b" / "adaptador")
    assert ca == cb and sorted(ta) == sorted(tb)
    for n in ta:
        assert torch.equal(ta[n][0], tb[n][0]) and torch.equal(ta[n][1], tb[n][1]), n
    assert ca["r"] == 16 and ca["lora_alpha"] == 32 and len(ca["target_modules"]) == 50
    assert any(float(b.abs().max()) > 0 for _, b in ta.values())
    assert q4.select_topk_indices is topk_q4.topk_estable
    for linea in ("fila ajuste topk ok  topk_q4.topk_estable",
                  "fila ajuste datos ok  6 ventanas", "fila ajuste modelo ok ",
                  "fila ajuste validacion paso 0 ok", "fila ajuste paso 3/3 ok",
                  "fila ajuste validacion paso 3 ok", "fila ajuste resumen ok "):
        assert linea in out, linea
    pasos = [json.loads(x) for x in (tmp_path / "a" / "metricas.jsonl").read_text()
             .splitlines() if '"paso"' in x]
    assert [p["paso"] for p in pasos] == [1, 2, 3]
    assert all(p["tokens_s"] > 0 and p["rss_gib"] > 0 for p in pasos)
    assert all(p["indexador"]["consultas"] > 0 for p in pasos)
    assert sorted(p.name for p in (tmp_path / "a" / "estado").glob("paso-*")) == [
        "paso-00001", "paso-00002", "paso-00003"]
    with pytest.raises(SystemExit, match="otra corrida"):
        _correr(datos, tmp_path / "b", "--tasa", "2e-4")
    with pytest.raises(SystemExit, match="pide --w4 y --ple4"):
        _correr(datos, tmp_path / "c", "--modo", "repartido")
    print(f"fila ajuste prueba lazo ok 3 pasos; cortada en el 1 y retomada: "
          f"{len(ta)} pares A/B iguales bit a bit; pérdida "
          f"{pasos[0]['perdida']:.4f} -> {pasos[-1]['perdida']:.4f}")


def _cargar_por_indice(d: pathlib.Path, dtype=torch.float32):
    """Cada tensor del archivo que dice el índice (como ``referencia.Pesos``), con los
    expertos y la tabla PLE armados como los arma ``referencia``."""
    import re

    from safetensors import safe_open

    mapa = json.loads((d / fa.INDICE).read_text())["weight_map"]
    sd, trozos = {}, {}
    for k, archivo in mapa.items():
        with safe_open(str(d / archivo), "pt") as f:
            t = f.get_tensor(k)
        m = re.fullmatch(r"(.*ngram_embedding)\.shard_(\d+)\.weight", k)
        if m:
            trozos.setdefault(m.group(1), {})[int(m.group(2))] = t
        else:
            sd[k] = t
    for pref, partes in trozos.items():
        sd[pref + ".weight"] = torch.cat([partes[i] for i in sorted(partes)])
    sd = referencia._fundir_expertos(sd)
    cfg = q4.Qwen4MoeTextConfig.from_pretrained(d)
    m = q4.Qwen4MoeForCausalLM(cfg).to(dtype)
    m.load_state_dict(sd, strict=True)
    return m.eval()


def _fusionados(d: pathlib.Path, dtype):
    """Base del chico en ``dtype`` con una LoRA al azar (A y B en ``dtype``), y las dos
    fusiones: por índice (leída como ``referencia.Pesos``) y completa (leída con
    from_pretrained). Devuelve (base+LoRA, base sola, {nombre: fusionado})."""
    base = d / "base"
    _modelo(dtype=dtype).save_pretrained(base, max_shard_size="1MB")
    modelo = _modelo(base, dtype)
    loras = ad.poner(modelo, 16, 32, 0)
    modelo.to(dtype)
    _azar_b(loras, escala=0.05)
    ad.guardar(d / "adaptador", loras, 16, 32, "chico")
    for nombre, extra in (("indice", []), ("completo", ["--completo"])):
        fa.main(["--base", str(base), "--adaptador", str(d / "adaptador"),
                 "--salida", str(d / nombre), "--libre-min-gib", "0", *extra])
    fus = {"indice": _cargar_por_indice(d / "indice", dtype),
           "completo": _modelo(d / "completo", dtype)}
    sola = _modelo(base, dtype)
    if dtype == torch.float64:  # grouped_mm no acepta fp64
        for m in (modelo, sola, *fus.values()):
            m.set_experts_implementation("eager")
    return modelo, sola, fus


def _logits(modelo, ids, sel: "_Selecciones", modo: str):
    assert q4.select_topk_indices is topk_q4.topk_estable, topk_q4.descripcion()
    with sel.puesto(), torch.no_grad():
        sel.reiniciar(modo)
        return modelo(input_ids=ids).logits


def test_fusion_da_lo_que_base_mas_lora(tmp_path, capsys):
    """Criterio (aprobado el 08-12): el mismo top-k (el del servidor) en todos los
    forwards; en fp64 (pesos, adaptador, fusión y forward), con las elecciones discretas
    de base+LoRA impuestas, logits a ≤ 1e-10; en fp32, sin imponer nada, 0 elecciones
    distintas y logits a ≤ 1e-4. Las dos salidas, por índice y completa."""
    ids = torch.from_numpy(np.load(fijo.DIR / "ventanas.npy"))
    sel = _Selecciones()
    # fp32, elecciones libres
    modelo, sola, fus = _fusionados(tmp_path / "fp32", torch.float32)
    out = capsys.readouterr().out
    esperado = _logits(modelo, ids, sel, "anotar")
    efecto = float((esperado - _logits(sola, ids, _Selecciones(), "libre")).abs().max())
    d32, dist32 = {}, {}
    for nombre, m in fus.items():
        d32[nombre] = float((_logits(m, ids, sel, "libre") - esperado).abs().max())
        dist32[nombre] = sel.distintas()
    # fp64, elecciones de base+LoRA impuestas
    modelo64, _, fus64 = _fusionados(tmp_path / "fp64", torch.float64)
    sel64 = _Selecciones()
    d64, dist64 = {}, {}
    with _todo_en_doble() as vigia:
        esperado64 = _logits(modelo64, ids, sel64, "anotar")
        for nombre, m in fus64.items():
            libre = _logits(m, ids, sel64, "libre")
            dist64[nombre] = sel64.distintas()
            d64[nombre] = (float((_logits(m, ids, sel64, "fijar") - esperado64)
                                 .abs().max()),
                           float((libre - esperado64).abs().max()))
    print(f"fila ajuste prueba fusion-medida --- efecto de la LoRA {efecto:.4f}; fp32 "
          "libre: " + ", ".join(f"{n} {d32[n]:.2e} ({dist32[n]})" for n in d32)
          + "; fp64 impuestas (libre): " + ", ".join(
              f"{n} {d64[n][0]:.2e} ({d64[n][1]:.2e}, {dist64[n]})" for n in d64))
    assert efecto > 1e-2, "la LoRA no cambia nada: la prueba no prueba"
    assert not vigia.simples, vigia.simples
    for n in fus:
        assert not any(dist32[n].values()), (n, dist32[n])
        assert d32[n] <= 1e-4, (n, d32[n])
        assert d64[n][0] <= 1e-10, (n, d64[n])
    d = tmp_path / "fp32" / "indice"
    escritos = [p for p in d.iterdir() if not p.is_symlink()]
    nuevos = [p for p in escritos if p.name.startswith("ajuste-")]
    assert nuevos and all(p.name in (fa.INDICE, "manifiesto_ajuste.json") or p in nuevos
                          for p in escritos)
    man = json.loads((d / "manifiesto_ajuste.json").read_text())
    assert len(man["cambio_relativo"]) == 50 and man["escala"] == 2.0
    assert "fila fusion salida ok  50 tensores" in out
    peor64 = max(x[0] for x in d64.values())
    print(f"fila ajuste prueba fusion ok fusionado contra base+LoRA, mismo top-k (el "
          f"del servidor): fp64 con elecciones impuestas {peor64:.1e} (≤ 1e-10); "
          f"fp32 libre {max(d32.values()):.1e} (≤ 1e-4) con 0 elecciones "
          f"distintas; por índice y completo; efecto de la LoRA {efecto:.2f}; "
          f"{len(nuevos)} archivos nuevos y el resto enlazado")
