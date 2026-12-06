# SPDX-License-Identifier: Apache-2.0
"""Ediciones publicadas de los pesos de Qwen4 (bases "uncensored") al cargarlos.

``tools/idiotsavant/qwen4_looped/edicion.py`` lee el safetensors chico que publican
algunos de esos modelos y rehace sus pesos desde el checkpoint sin editar. Con el
modelo chico fijo y ediciones sinteticas en los dos formatos garantiza:

- ``proyectar``: con fuerza 1 al peso no le queda componente en la base; con norma
  "col" cada columna conserva su norma; con una fuerza por experto, el de fuerza 0 no
  cambia;
- la referencia con ``edicion=`` da, capa por capa, lo que da transformers con el modelo
  entero y los pesos editados a mano con otra escritura de la cuenta, tanto con el
  checkpoint guardado (expertos de a uno) como con la disposicion publicada (fundidos);
- el formato por capa aplica la atenuacion, no toca al experto compartido si su
  fuerza es 0 y usa una fuerza por experto;
- el formato por tensor equivale a proyectar la salida del bloque MLP (lo que haria
  falta para aplicarla al servir); con norma conservada, no;
- una corrida empezada sin edicion no se retoma con edicion, y un archivo de otro
  ancho o con tensores desconocidos se rechaza;
- lo que el cuantizador copia sin cuantizar sale editado.

No prueba que rehacer un checkpoint publicado de bit a bit: eso pide los pesos reales
(``edicion.py --oficial --editado``).

    python -m pytest -q --noconftest -p no:cacheprovider \
        tests/idiotsavant/test_q4_edicion.py
"""

import importlib.util
import json
import math
import pathlib

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "q4_base", _AQUI / "test_q4_referencia.py"
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
referencia = base.referencia
edicion = base.herramienta("edicion")

INI, FIN = 2, 6
PREF = "model.language_model."
PARAMETROS = {
    "start_layer": INI,
    "end_layer": FIN,
    "basis_rank": 3,
    "alpha_attn": 1.6,
    "alpha_shared": 0.0,
    "norm_mode": "col",
    "layer_taper": 0.18,
}


@pytest.fixture(scope="module", autouse=True)
def _un_hilo():
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(hilos)


def base_ortonormal(g, oculto: int, k: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(oculto, k, generator=g))[0].contiguous()


def escritor(capa):
    """Nombre dentro de la capa de la matriz de salida de su atencion."""
    if hasattr(capa, "linear_attn"):
        return "linear_attn.out_proj.weight"
    return "self_attn.o_proj.weight"


def parametro(capa, nombre: str) -> torch.nn.Parameter:
    return dict(capa.named_parameters())[nombre]


@pytest.fixture(scope="module")
def por_tensor(tmp_path_factory):
    """Formato de OpenUncensored: la misma base de rango 2 y fuerza 1,5 para los tres
    escritores de cada capa."""
    modelo, g = base.modelo_chico(), torch.Generator().manual_seed(11)
    oculto, t, bases = modelo.config.hidden_size, {}, {}
    for i in range(INI, FIN):
        bases[i] = base_ortonormal(g, oculto, 2)
        nombres = (
            escritor(modelo.model.layers[i]),
            "mlp.experts.down_proj",
            "mlp.shared_expert.down_proj.weight",
        )
        for nombre in nombres:
            t[f"{PREF}layers.{i}.{nombre}.B"] = bases[i].clone()
            t[f"{PREF}layers.{i}.{nombre}.s"] = torch.tensor([1.5])
    ruta = tmp_path_factory.mktemp("edicion") / "edit.safetensors"
    save_file(t, ruta, metadata={"description": "prueba"})
    return ruta, bases


@pytest.fixture(scope="module")
def por_capa(tmp_path_factory):
    """Formato de yanauto: base de rango 3, una fuerza por experto ruteado (uno en
    cero), compartido sin tocar, atenuacion por capa y norma por columna."""
    modelo, g = base.modelo_chico(), torch.Generator().manual_seed(12)
    cfg, t, bases, ruteados = modelo.config, {}, {}, {}
    for i in range(INI, FIN):
        bases[i] = base_ortonormal(g, cfg.hidden_size, 3)
        ruteados[i] = 0.2 + 3 * torch.rand(cfg.num_experts, generator=g)
        ruteados[i][i % cfg.num_experts] = 0.0
        t[f"layer_{i}.basis"] = bases[i]
        t[f"layer_{i}.routed_alpha"] = ruteados[i]
    ruta = tmp_path_factory.mktemp("edicion") / "edit_basis.safetensors"
    save_file(t, ruta, metadata={"params_json": json.dumps(PARAMETROS)})
    return ruta, bases, ruteados


ESCRITORES = ("mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight")


def a_mano(w: torch.Tensor, B: torch.Tensor, alfa: float, norma: bool) -> torch.Tensor:
    """La edicion de una matriz [salida, entrada], columna por columna y en float64."""
    w64, B = w.double(), B.double()
    nuevo = torch.empty_like(w64)
    for j in range(w64.shape[1]):
        col = w64[:, j]
        v = col - alfa * sum(B[:, k] * (B[:, k] @ col) for k in range(B.shape[1]))
        nuevo[:, j] = v * (col.norm() / v.norm()) if norma else v
    return nuevo.to(torch.bfloat16).to(torch.float32)


def esperados(fuerzas, norma: bool) -> dict:
    """fuerzas: capa -> (B, atencion, compartido, una por experto). Devuelve
    (capa, nombre) -> peso editado a mano desde el modelo sin editar."""
    modelo, out = base.modelo_chico(), {}
    for i, (B, atencion, compartido, ruteados) in fuerzas.items():
        capa = modelo.model.layers[i]
        nombre = escritor(capa)
        out[i, nombre] = a_mano(parametro(capa, nombre).detach(), B, atencion, norma)
        w = capa.mlp.shared_expert.down_proj.weight.detach()
        out[i, ESCRITORES[1]] = a_mano(w, B, compartido, norma) if compartido else w
        w = capa.mlp.experts.down_proj.detach()
        out[i, ESCRITORES[0]] = torch.stack(
            [
                a_mano(w[e], B, float(a), norma) if float(a) else w[e]
                for e, a in enumerate(ruteados)
            ]
        )
    return out


def cargados(mod, capas) -> dict:
    """(capa, nombre) -> peso de los escritores como los deja la referencia."""
    out = {}
    for i in capas:
        capa = mod.capa(i)
        for nombre in (escritor(capa), *ESCRITORES):
            out[i, nombre] = parametro(capa, nombre).detach().clone()
    return out


def mismos_pesos(mios: dict, otros: dict) -> None:
    """Iguales salvo, en pocos elementos, un paso de BF16: la cuenta en fp32 y en
    float64 redondean distinto justo en el borde (y cerca de cero, donde el paso de
    BF16 es mas fino que el error de fp32)."""
    assert set(mios) == set(otros)
    for clave, w in otros.items():
        dif = (mios[clave] - w).abs()
        assert float((dif > 0).float().mean()) < 1e-3, clave
        assert bool((dif <= w.abs() * 2.0**-6 + 1e-6).all()), clave


def oraculo_con(pesos: dict):
    """transformers con el modelo entero y esos pesos puestos a mano."""
    modelo = base.modelo_chico()
    with torch.no_grad():
        for (i, nombre), w in pesos.items():
            parametro(modelo.model.layers[i], nombre).copy_(w)
    return base.oraculo(modelo, base.ventanas())


def correr(ruta, trabajo, d=base.DATOS, ids=None):
    mod = referencia.Modelo(d, None, "cpu", "fp32", ruta)
    ids = base.ventanas() if ids is None else ids
    return referencia.Corrida(
        mod, ids, trabajo, conservar=base.todos(), micro=len(ids)
    ).correr()


def test_proyectar():
    g = torch.Generator().manual_seed(3)
    B = base_ortonormal(g, 32, 3)
    w = torch.randn(32, 20, generator=g)
    assert float((B.T @ edicion.proyectar(w, B, 1.0)).abs().max()) < 1e-5
    y = edicion.proyectar(w, B, 1.7, "col")
    assert torch.allclose(y.norm(dim=0), w.norm(dim=0), rtol=1e-5)
    assert float((y - w).abs().max()) > 0.05
    expertos = torch.randn(4, 32, 20, generator=g)
    alfas = torch.tensor([1.2, 0.0, 0.4, 2.5])
    y = edicion.proyectar(expertos, B, alfas, "col")
    assert torch.equal(y[1], expertos[1])
    for e in (0, 2, 3):
        uno = edicion.proyectar(expertos[e], B, float(alfas[e]), "col")
        assert torch.allclose(y[e], uno, atol=1e-6)


def test_atenuacion():
    assert edicion.atenuacion(9, 8, 34, 0.0) == 1.0
    assert edicion.atenuacion(8, 8, 34, 0.18) == pytest.approx(0.82)
    assert edicion.atenuacion(33, 8, 34, 0.18) == pytest.approx(0.82, abs=1e-12)
    medio = 0.82 + 0.18 * math.sin(math.pi * 12 / 25)
    assert edicion.atenuacion(20, 8, 34, 0.18) == pytest.approx(medio)


@pytest.mark.parametrize("publicada", [False, True])
def test_por_tensor_igual_a_transformers_editado(por_tensor, tmp_path, publicada):
    ruta, bases = por_tensor
    ed = edicion.Edicion(ruta)
    assert (ed.formato, ed.capas, ed.norma) == ("por tensor", [2, 3, 4, 5], "")
    assert len(ed.cambios) == 12
    d = base.DATOS
    if publicada:
        d = tmp_path / "publicado"
        base.publicar(base.modelo_chico().to(torch.bfloat16), d)
    c = correr(ruta, tmp_path / "t", d)
    n = c.mod.cfg.num_experts
    pesos = cargados(c.mod, ed.capas)
    mismos_pesos(
        pesos, esperados({i: (B, 1.5, 1.5, [1.5] * n) for i, B in bases.items()}, False)
    )
    estados, lp = oraculo_con(pesos)
    base.comparar(c, estados, lp, 2e-5)
    sin_editar, _ = base.fijo.guardadas()
    assert float((estados[1] - sin_editar[1]).abs().max()) <= base.fijo.TOLERANCIA
    assert float((estados[7] - sin_editar[7]).abs().max()) > 1e-2


def test_por_capa_igual_a_transformers_editado(por_capa, tmp_path):
    ruta, bases, ruteados = por_capa
    ed = edicion.Edicion(ruta)
    assert (ed.formato, ed.capas, ed.norma) == ("por capa", [2, 3, 4, 5], "col")
    assert {clase for _, clase in ed.cambios} == {"atencion", "ruteados"}
    fuerzas = {
        i: (B, 1.6 * edicion.atenuacion(i, INI, FIN, 0.18), 0.0, ruteados[i])
        for i, B in bases.items()
    }
    assert fuerzas[2][1] == pytest.approx(1.6 * 0.82)
    c = correr(ruta, tmp_path)
    pesos, a_mano_ = cargados(c.mod, ed.capas), esperados(fuerzas, True)
    mismos_pesos(pesos, a_mano_)
    estados, lp = oraculo_con(pesos)
    base.comparar(c, estados, lp, 2e-5)
    original = base.modelo_chico().model.layers[3]
    e = 3 % c.mod.cfg.num_experts
    ruteado = pesos[3, ESCRITORES[0]]
    assert torch.equal(ruteado[e], original.mlp.experts.down_proj[e])
    assert not torch.equal(ruteado[e + 1], original.mlp.experts.down_proj[e + 1])
    compartido = original.mlp.shared_expert.down_proj.weight
    assert torch.equal(pesos[3, ESCRITORES[1]], compartido)


def _salida_mlp(capa, x):
    with torch.no_grad():
        return capa.mlp(x)


def test_por_tensor_es_proyectar_la_salida_del_bloque(por_tensor, por_capa):
    """Con la misma base y fuerza en los expertos ruteados y el compartido, y sin
    norma, editar los pesos es restarle a la salida del bloque su parte en la base:
    y' = y - s B (B^T y). Asi se podria aplicar al servir, sobre pesos sin editar."""
    ruta, bases = por_tensor
    sin = referencia.Modelo(base.DATOS, None, "cpu", "fp32").capa(4)
    x = torch.randn(2, 9, 128, generator=torch.Generator().manual_seed(4))
    y, B = _salida_mlp(sin, x), bases[4]
    proyectada = y - 1.5 * (y @ B) @ B.T
    escala = float(y.abs().max())
    assert float((y - proyectada).abs().max()) > 0.02 * escala
    exacta = referencia.Modelo(base.DATOS, None, "cpu", "fp32").capa(4)
    with torch.no_grad():
        for nombre in ESCRITORES:
            p = parametro(exacta, nombre)
            p.copy_(edicion.proyectar(p, B, 1.5))
    assert float((proyectada - _salida_mlp(exacta, x)).abs().max()) < 1e-5 * escala
    # los pesos del checkpoint editado estan redondeados a BF16
    con = referencia.Modelo(base.DATOS, None, "cpu", "fp32", ruta).capa(4)
    assert float((proyectada - _salida_mlp(con, x)).abs().max()) < 1e-2 * escala
    ruta, bases, _ = por_capa
    con = referencia.Modelo(base.DATOS, None, "cpu", "fp32", ruta).capa(4)
    editada, B = _salida_mlp(con, x), bases[4]
    en_base = (editada @ B).abs().max() / (y @ B).abs().max()
    assert float(en_base) > 0.05, "con norma conservada no es una proyeccion"


def test_no_se_retoma_con_otra_edicion(por_tensor, por_capa, tmp_path):
    ids = base.ventanas()[:1]
    sin = referencia.Modelo(base.DATOS, None, "cpu", "fp32")
    referencia.Corrida(sin, ids, tmp_path).correr()
    with pytest.raises(SystemExit, match="otra corrida"):
        correr(por_tensor[0], tmp_path, ids=ids)
    correr(por_tensor[0], tmp_path / "e", ids=ids)
    with pytest.raises(SystemExit, match="otra corrida"):
        correr(por_capa[0], tmp_path / "e", ids=ids)


def test_archivos_que_no_son_de_este_modelo(tmp_path):
    g = torch.Generator().manual_seed(5)
    nombre = f"{PREF}layers.2.linear_attn.out_proj.weight"
    otro_ancho = tmp_path / "ancho.safetensors"
    save_file(
        {f"{nombre}.B": base_ortonormal(g, 64, 2), f"{nombre}.s": torch.ones(1)},
        otro_ancho,
    )
    mod = referencia.Modelo(base.DATOS, None, "cpu", "fp32", otro_ancho)
    with pytest.raises(ValueError, match="otro modelo"):
        mod.capa(2)
    raro = tmp_path / "raro.safetensors"
    save_file({f"{PREF}layers.2.mlp.gate.weight.B": torch.ones(128, 2)}, raro)
    with pytest.raises(ValueError, match="no se que es"):
        edicion.Edicion(raro)
    vacio = tmp_path / "vacio.safetensors"
    save_file(
        {f"{nombre}.B": base_ortonormal(g, 128, 2), f"{nombre}.s": torch.zeros(1)},
        vacio,
    )
    with pytest.raises(ValueError, match="ninguna edicion"):
        edicion.Edicion(vacio)


def test_comparar_con_el_checkpoint_editado(por_capa, tmp_path):
    """`comparar` rehace los tensores desde el original y dice si son los del
    checkpoint editado: iguales con el suyo, distintos con otro."""
    ruta, bases, ruteados = por_capa
    modelo = base.modelo_chico().to(torch.bfloat16)
    base.publicar(modelo, tmp_path / "original")
    ed = edicion.Edicion(ruta)
    with torch.no_grad():
        for i in ed.capas:
            capa = modelo.model.layers[i]
            for nombre in (escritor(capa), "mlp.experts.down_proj"):
                p = parametro(capa, nombre)
                p.copy_(ed.aplicar(i, nombre, p.detach().clone()))
    base.publicar(modelo, tmp_path / "editado")
    original = referencia.Pesos(tmp_path / "original")
    filas = edicion.comparar(ed, original, referencia.Pesos(tmp_path / "editado"))
    assert len(filas) == 8 and {f["capa"] for f in filas} == {2, 3, 4, 5}
    assert all(f["distintos"] == 0 and f["cambio_max"] > 0 for f in filas)
    filas = edicion.comparar(ed, original, original, {3})
    assert len(filas) == 2 and all(f["distintos"] > 0 for f in filas)
    (tmp_path / "editado" / "model-3.safetensors").unlink()
    filas = edicion.comparar(ed, original, referencia.Pesos(tmp_path / "editado"))
    assert sorted(f["capa"] for f in filas if "falta" in f) == [3, 3]
    assert sum(1 for f in filas if f.get("distintos") == 0) == 6


def test_el_resto_del_cuantizador_sale_editado(por_tensor):
    cuantizar_q4 = base.herramienta("cuantizar_q4")
    ruta, bases = por_tensor
    mod = referencia.Modelo(base.DATOS, None, "cpu", "fp32", ruta)
    sin = referencia.Modelo(base.DATOS, None, "cpu", "fp32")
    clave = "linear_attn.out_proj.weight"
    nombre = f"{cuantizar_q4.sim.PREF}layers.4.{clave}"
    editado = cuantizar_q4.resto_capa(mod, 4, ())[nombre]
    original = cuantizar_q4.resto_capa(sin, 4, ())[nombre]
    assert editado.dtype == original.dtype == torch.bfloat16
    esperado = edicion.proyectar(original, bases[4], 1.5).to(torch.bfloat16)
    assert torch.equal(editado, esperado)
    assert not torch.equal(editado, original)
    otra = f"{cuantizar_q4.sim.PREF}layers.4.linear_attn.in_proj_qkv.weight"
    assert torch.equal(
        cuantizar_q4.resto_capa(mod, 4, ())[otra],
        cuantizar_q4.resto_capa(sin, 4, ())[otra],
    )
    assert np.isfinite(editado.float().numpy()).all()
