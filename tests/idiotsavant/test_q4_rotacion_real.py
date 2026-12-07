"""Rotacion del checkpoint W4A8 de Qwen4 sobre pesos reales (sin modelo ni vLLM).

Lee de `datos/q4-base` solo los tensores de las capas 3 (atencion con indexer) y 4
(GDN) que hacen falta, en CPU, y comprueba para cada familia de
`simular_w4a8.rotaciones_receta` (ESTUDIO_A8 §3):

- (W.R)(R^T x) = W x: en fp64 al redondeo (< 1e-12) y en fp32 dentro de 1e-5;
- el bloque `residual_rotation` que escribe cuantizar_q4.py, pasado por JSON,
  reconstruye la misma R que usa el GPTQ (bloque y signos), con los signos por placa
  repetidos en cada placa;
- el router y shared_expert_gate guardados como gate.R dan los mismos logits del
  router sobre la entrada rotada;
- la KV int8 rotada por token-cabeza (signos de sk44) vuelve a la base original.

Se saltea si no estan los pesos. Dura segundos (la carga del gate_up de los expertos,
1 GiB, es lo mas lento).
"""

import importlib.util
import json
import pathlib

import pytest
import torch
import candado_gpu  # noqa: E402

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

_AQUI = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "q4_ref", _AQUI / "test_q4_referencia.py"
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
referencia = base.referencia
sim = base.herramienta("simular_w4a8")
cuant = sim.cuant

MODELO = candado_gpu.datos() / "q4-base"
pytestmark = pytest.mark.skipif(
    not (MODELO / "config.json").exists(), reason=f"faltan los pesos en {MODELO}"
)
ATENCION, GDN = 3, 4


@pytest.fixture(scope="module")
def real():
    modelo = referencia.Modelo(MODELO, None, "cpu", "fp32")
    P, cfg = modelo.P, modelo.cfg
    assert cfg.layer_types[ATENCION] != "linear_attention"
    assert cfg.layer_types[GDN] == "linear_attention"

    def get(i, nombre):
        return P.get(f"{P.pref}layers.{i}.{nombre}").float()

    W = {}
    for n in sim.LINEALES["indexed_attention"] + sim.COMPARTIDO + sim.HC:
        W[n] = get(ATENCION, n + ".weight")
    for n in sim.LINEALES["linear_attention"]:
        W[n] = get(GDN, n + ".weight")
    for n in sim.ROUTER:
        W[n] = get(ATENCION, n + ".weight")
    # Un experto: el tensor fundido entero pesa 1 GiB en bf16.
    W["mlp.experts.gate_up_proj"] = get(ATENCION, "mlp.experts.gate_up_proj")[0]
    W["mlp.experts.down_proj"] = get(ATENCION, "mlp.experts.down_proj")[0]
    # La receta a servir, con la HC cuantizada para tener tambien sus rotaciones.
    receta = sim.Receta(n0=64.0, hc="w4a8")
    return cfg, W, sim.Plan(receta, cfg)


ESPERADO = {
    "linear_attn.in_proj_qkv": (2048, True),
    "linear_attn.in_proj_z": (2048, True),
    "linear_attn.in_proj_a": (2048, True),
    "linear_attn.in_proj_b": (2048, True),
    "self_attn.q_proj": (2048, True),
    "self_attn.k_proj": (2048, True),
    "self_attn.v_proj": (2048, True),
    "self_attn.indexer.index_qk_proj": (2048, True),
    "mlp.experts.gate_up_proj": (2048, True),
    "mlp.shared_expert.gate_proj": (2048, True),
    "mlp.shared_expert.up_proj": (2048, True),
    "mlp.gate": (2048, True),
    "mlp.shared_expert_gate": (2048, True),
    "self_attn.o_proj": (2048, True),
    "linear_attn.out_proj": (2048, True),
    "mlp.experts.down_proj": (256, False),
    "mlp.shared_expert.down_proj": (256, False),
    "attn_hyper_connection.input_mix_weight_down": (8192, True),
    "attn_hyper_connection.block_inject_weight": (8192, True),
    "attn_hyper_connection.input_mix_weight_up": (256, True),
    "mlp_hyper_connection.input_mix_weight_down": (8192, True),
    "mlp_hyper_connection.input_mix_weight_up": (256, True),
}


def _entrada(n: int, filas: int = 64, semilla: int = 0) -> torch.Tensor:
    """Activaciones con canales atipicos, como las de B7 (cresta 14-38 sin rotar)."""
    g = torch.Generator().manual_seed(semilla)
    x = torch.randn(filas, n, generator=g, dtype=torch.float64)
    x[:, torch.randint(0, n, (max(1, n // 256),), generator=g)] *= 40
    return x


def test_cada_familia_rota_lo_que_dice_el_estudio(real):
    """Bloque y signos de cada lineal, y (W.R)(R^T x) = W x con sus pesos reales."""
    cfg, W, pl = real
    vistos = set()
    for nombre, (bloque, con_signos) in ESPERADO.items():
        rot = pl.rotacion(nombre)
        assert rot is not None, nombre
        b, sg = rot
        assert b == bloque and (sg is not None) == con_signos, (nombre, b)
        w = W[nombre]
        assert w.shape[-1] % b == 0, (nombre, w.shape)
        x = _entrada(w.shape[-1])
        assert cuant.error_rotacion(w, x, b, sg) < 1e-12, nombre
        # fp32: lo que hace GPTQ (W.R en fp32) y el kernel (R^T x).
        y = x.float() @ w.mT
        yr = cuant.rotar(x.float(), b, sg) @ cuant.rotar(w, b, sg).mT
        assert float((yr - y).norm() / y.norm()) < 1e-5, nombre
        vistos.add(nombre)
    assert vistos == set(ESPERADO)


def test_o_proj_y_out_proj_rotan_cada_placa_por_separado(real):
    """H2048 por placa con TP=2: R es diagonal por bloques de la mitad de la
    entrada y los dos bloques llevan los mismos signos (los de `por_placa`)."""
    cfg, W, pl = real
    for nombre in ("self_attn.o_proj", "linear_attn.out_proj"):
        b, sg = pl.rotacion(nombre)
        n = W[nombre].shape[-1]
        assert n == 4096 and b == n // 2
        assert torch.equal(sg[:b], sg[b:]) and torch.equal(sg[:b], cuant.signos(b))
        # Cada placa rota solo su mitad: lo de la otra no se mezcla.
        x = _entrada(n)
        x2 = x.clone()
        x2[:, b:] = 0
        assert torch.equal(cuant.rotar(x2, b, sg)[:, b:], torch.zeros_like(x[:, b:]))


def test_el_bloque_del_config_reproduce_cada_r(real):
    cfg, W, pl = real
    bloque = json.loads(json.dumps(sim.bloque_rotacion(pl)))
    assert bloque["modo"] == "entrada_q4" and bloque["tp"] == 2
    assert "had_entrada" not in bloque and "bloque_down" not in bloque
    repres = {
        "in_proj_qkvz": "linear_attn.in_proj_qkv",
        "qkv_proj": "self_attn.q_proj",
        "indexer": "self_attn.indexer.index_qk_proj",
        "moe": "mlp.gate",
        "o_proj": "self_attn.o_proj",
        "out_proj": "linear_attn.out_proj",
        "down_proj": "mlp.experts.down_proj",
        "xn_attn": "attn_hyper_connection.input_mix_weight_down",
        "up_attn": "attn_hyper_connection.input_mix_weight_up",
        "xn_mlp": "mlp_hyper_connection.input_mix_weight_down",
        "up_mlp": "mlp_hyper_connection.input_mix_weight_up",
    }
    assert set(bloque["familias"]) == set(repres)
    for fam, nombre in repres.items():
        f = bloque["familias"][fam]
        b, sg = sim.rotacion_de_familia(f)
        b2, sg2 = pl.rotacion(nombre)
        assert b == b2, fam
        assert (sg is None and sg2 is None) or torch.equal(sg, sg2), fam
        assert f["por_placa"] == (fam in ("o_proj", "out_proj"))
        # Con la R del config (sin este codigo de Plan) el peso guardado da W x.
        w = W[nombre]
        x = _entrada(w.shape[-1], semilla=1)
        assert cuant.error_rotacion(w, x, b, sg) < 1e-12, fam
    # Los signos salen de la semilla con el generador que dice el bloque.
    f = bloque["familias"]["qkv_proj"]
    assert torch.equal(
        sim.signos_de_hex(f["signos"], 2048), cuant.signos(2048, bloque["semilla"])
    )


def test_router_guardado_como_gate_r_da_los_mismos_logits(real):
    """El router queda en bf16 como gate.R: sobre la entrada rotada da sus logits
    con el error de redondeo de bf16, y el mismo top-8 salvo empates."""
    cfg, W, pl = real
    gate = W["mlp.gate"].bfloat16()
    b, sg = pl.rotacion("mlp.gate")
    guardado = cuant.rotar(gate.float(), b, sg).bfloat16()
    x = _entrada(2048, filas=256, semilla=2).float()
    ref = x @ gate.float().mT
    rot = cuant.rotar(x, b, sg) @ guardado.float().mT
    err = float((rot - ref).norm() / ref.norm())
    assert err < 1e-2, err
    iguales = rot.topk(8).indices.sort().values == ref.topk(8).indices.sort().values
    assert float(iguales.all(-1).float().mean()) > 0.9


def test_kv_rotada_vuelve_a_su_base():
    """K/V int8 por (token, cabeza) en la base rotada (signos de sk44 y H256) y
    desrotada: cerca de la original, y mejor que sin rotar con un canal atipico."""
    g = torch.Generator().manual_seed(3)
    k = torch.randn(1, 2, 128, 256, generator=g)
    k[..., 7] *= 30
    sin = sim.kv_int8_rotada(k, False)
    con = sim.kv_int8_rotada(k, True)
    e_sin = float((sin - k).norm() / k.norm())
    e_con = float((con - k).norm() / k.norm())
    assert e_con < 0.02 and e_con < e_sin
    assert torch.equal(
        sim.signos_kv(256),
        torch.from_numpy(sim.sk44_emu.signos_defecto()).to(torch.int8),
    )


def test_aviso_de_down_con_tp2(real):
    """La receta (H256) cabe en la placa con TP=2; la H512 de cuant.rotacion_de
    cruza placas con la MoE partida, salvo con TP=1."""
    cfg, _, _ = real
    assert sim.Receta(n0=64.0).bloque_down == 256
    assert sim.aviso_tp(sim.Receta(n0=64.0), cfg) == ""
    assert "cruza placas" in sim.aviso_tp(sim.Receta(n0=64.0, bloque_down=512), cfg)
    assert sim.aviso_tp(sim.Receta(n0=64.0, bloque_down=512, tp=1), cfg) == ""
