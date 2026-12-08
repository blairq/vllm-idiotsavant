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
  (todo el modelo en fp64, incluidas las cuentas que transformers sube a fp32);
- el lazo entero: filas, métricas, adaptador en formato peft, y una corrida cortada y
  retomada da el mismo adaptador, bit a bit, que una sin cortar; un estado de otra
  corrida se rechaza;
- la fusión (por índice y completa) da en el forward lo mismo que base + LoRA, y escribe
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

CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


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


def test_gradiente_contra_diferencias_finitas_en_doble():
    modelo = _modelo()
    # grouped_mm no acepta fp64: el bucle por experto de transformers (la misma cuenta)
    modelo.set_experts_implementation("eager")
    loras = ad.poner(modelo, 4, 8, 1)
    modelo.double()
    _azar_b(loras, escala=0.05)
    ea.recalcular_por_capa(modelo)
    modelo.train()
    v = _ventana(largo=36, semilla=11)
    params = ad.parametros(loras)
    g = torch.Generator().manual_seed(5)
    dirs = [torch.randn(p.shape, generator=g, dtype=torch.float64) for p in params]
    with _todo_en_doble() as vigia:
        s, _ = ea.perdida_ventana(modelo, v, CPU, tanda=4)
        grad = torch.autograd.grad(s, params)
        analitica = sum(float((a * d).sum()) for a, d in zip(grad, dirs, strict=True))

        def en(eps):
            with torch.no_grad():
                for p, d in zip(params, dirs, strict=True):
                    p.add_(eps * d)
                val, _ = ea.perdida_ventana(modelo, v, CPU, tanda=4)
                for p, d in zip(params, dirs, strict=True):
                    p.sub_(eps * d)
            return float(val)

        eps = 1e-5
        numerica = (en(eps) - en(-eps)) / (2 * eps)
        otra = (en(10 * eps) - en(-10 * eps)) / (20 * eps)
        print(f"fila ajuste prueba diferencias-detalle --- analítica {analitica:.9f}; "
              f"numérica {numerica:.9f} (eps 1e-5), {otra:.9f} (eps 1e-4); fuera "
              f"de fp64: {vigia.simples or 'nada'}")
        # una coordenada de A y una de B, sueltas
        sueltas = []
        for k, (i, j) in ((0, (0, 3)), (1, (2, 1))):
            p = params[k]
            with torch.no_grad():
                p[i, j] += eps
                mas, _ = ea.perdida_ventana(modelo, v, CPU, tanda=4)
                p[i, j] -= 2 * eps
                menos, _ = ea.perdida_ventana(modelo, v, CPU, tanda=4)
                p[i, j] += eps
            sueltas.append((float(grad[k][i, j]),
                            (float(mas) - float(menos)) / (2 * eps)))
    assert s.dtype == torch.float64
    assert not vigia.simples, vigia.simples
    rel = abs(analitica - numerica) / abs(numerica)
    assert rel < 1e-6, (analitica, numerica)
    for an, nu in sueltas:
        assert abs(an - nu) <= 1e-6 * max(abs(nu), 1e-3), (an, nu)
    print(f"fila ajuste prueba diferencias ok en fp64: derivada direccional "
          f"{analitica:.9f} contra {numerica:.9f} (dif. rel. {rel:.1e}); 2 "
          "coordenadas sueltas de A y B")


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
    for linea in ("fila ajuste datos ok  6 ventanas", "fila ajuste modelo ok ",
                  "fila ajuste validacion paso 0 ok", "fila ajuste paso 3/3 ok",
                  "fila ajuste validacion paso 3 ok", "fila ajuste resumen ok "):
        assert linea in out, linea
    pasos = [json.loads(x) for x in (tmp_path / "a" / "metricas.jsonl").read_text()
             .splitlines() if '"paso"' in x]
    assert [p["paso"] for p in pasos] == [1, 2, 3]
    assert all(p["tokens_s"] > 0 and p["rss_gib"] > 0 for p in pasos)
    assert sorted(p.name for p in (tmp_path / "a" / "estado").glob("paso-*")) == [
        "paso-00001", "paso-00002", "paso-00003"]
    with pytest.raises(SystemExit, match="otra corrida"):
        _correr(datos, tmp_path / "b", "--tasa", "2e-4")
    with pytest.raises(SystemExit, match="pendiente"):
        _correr(datos, tmp_path / "c", "--modo", "repartido")
    print(f"fila ajuste prueba lazo ok 3 pasos; cortada en el 1 y retomada: "
          f"{len(ta)} pares A/B iguales bit a bit; pérdida "
          f"{pasos[0]['perdida']:.4f} -> {pasos[-1]['perdida']:.4f}")


def _cargar_por_indice(d: pathlib.Path):
    """Cada tensor del archivo que dice el índice (como ``referencia.Pesos``), con los
    expertos y la tabla PLE armados como los arma ``referencia``."""
    import re

    import referencia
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
    m = q4.Qwen4MoeForCausalLM(cfg).float()
    m.load_state_dict(sd, strict=True)
    return m.eval()


def test_fusion_da_lo_que_base_mas_lora(tmp_path, capsys):
    base = tmp_path / "base32"
    _modelo().save_pretrained(base, max_shard_size="1MB")
    modelo = _modelo(base)
    loras = ad.poner(modelo, 16, 32, 0)
    _azar_b(loras, escala=0.05)
    ad.guardar(tmp_path / "adaptador", loras, 16, 32, "chico")
    ids = torch.from_numpy(np.load(fijo.DIR / "ventanas.npy"))
    with torch.no_grad():
        esperado = modelo(input_ids=ids).logits
        sin = _modelo(base)(input_ids=ids).logits
    fa.main(["--base", str(base), "--adaptador", str(tmp_path / "adaptador"),
             "--salida", str(tmp_path / "f"), "--libre-min-gib", "0"])
    fa.main(["--base", str(base), "--adaptador", str(tmp_path / "adaptador"),
             "--salida", str(tmp_path / "fc"), "--completo", "--libre-min-gib", "0"])
    out = capsys.readouterr().out
    with torch.no_grad():
        por_indice = _cargar_por_indice(tmp_path / "f")(input_ids=ids).logits
        completo = _modelo(tmp_path / "fc")(input_ids=ids).logits
    efecto = float((esperado - sin).abs().max())
    d1 = float((por_indice - esperado).abs().max())
    d2 = float((completo - esperado).abs().max())
    assert efecto > 1e-2, "la LoRA no cambia nada: la prueba no prueba"
    assert d1 <= 1e-4 and d2 <= 1e-4, (d1, d2)
    escritos = [p for p in (tmp_path / "f").iterdir() if not p.is_symlink()]
    nuevos = [p for p in escritos if p.name.startswith("ajuste-")]
    assert nuevos and all(p.name in (fa.INDICE, "manifiesto_ajuste.json") or p in nuevos
                          for p in escritos)
    man = json.loads((tmp_path / "f" / "manifiesto_ajuste.json").read_text())
    assert len(man["cambio_relativo"]) == 50 and man["escala"] == 2.0
    assert "fila fusion salida ok  50 tensores" in out
    print(f"fila ajuste prueba fusion ok base+LoRA contra fusionado: dif. máx "
          f"{d1:.1e} (por índice), {d2:.1e} (completo); efecto de la LoRA {efecto:.2f}"
          f"; {len(nuevos)} archivos nuevos y el resto enlazado")
