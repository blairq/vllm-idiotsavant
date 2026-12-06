"""El modelo chico de Qwen4 con pesos al azar: uno solo, guardado, para todos los tests.

Vive en tests/idiotsavant/datos/q4_chico. Tiene la forma del Qwen4-35B-A3B achicada
(8 capas = 2 x [3 GDN + 1 QSA], 4 flujos, 8 expertos de a 2 mas el compartido, PLE en
la capa 1, indexador con presupuesto 8) y anchos multiplos de 128, que es el grupo de
GPTQ y lo que pide Marlin: el mismo modelo se puede cuantizar y servir. Los pesos
estan en BF16, como el checkpoint publicado.

Junto al modelo van unas ventanas de tokens y lo que transformers da con ellas en
fp32 (estado despues de cada capa y log p del token siguiente), para comparar en otra
maquina sin depender de que su torch saque los mismos numeros al azar. Son con el
desempate del top-k del indexador que fija referencia.py (gana el indice menor).

    python tools/idiotsavant/qwen4_looped/modelo_chico.py            # revisa las sumas
    python tools/idiotsavant/qwen4_looped/modelo_chico.py --salidas  # y las salidas
    python tools/idiotsavant/qwen4_looped/modelo_chico.py --rehacer DIR
        # lo arma de nuevo en DIR y dice si esta maquina da los mismos bytes
"""

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

RAIZ = pathlib.Path(__file__).resolve().parents[3]
DIR = RAIZ / "tests/idiotsavant/datos/q4_chico"
SUMAS = "SHA256SUMS"
VOCAB, EOS, SEMILLA = 320, 319, 1
TOLERANCIA = 1e-4


def _q4():
    """transformers por la referencia, que fija el desempate del top-k del indexador:
    las salidas guardadas son con esa regla."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import referencia

    return referencia.q4


def config():
    return _q4().Qwen4MoeTextConfig(
        vocab_size=VOCAB,
        hidden_size=128,
        num_hidden_layers=8,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        attention_bias=False,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=8,
        num_experts_per_tok=2,
        hc_count=4,
        hc_lowrank=128,
        ple_layer_ids=[2],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        heads_per_ngram=8,
        ngram_size=3,
        ngram_vocab_size_base=50,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        max_position_embeddings=4096,
        eos_token_id=EOS,
        bos_token_id=EOS,
        output_gate_type="sigmoid",
        tie_word_embeddings=False,
    )


def armar(semilla: int = SEMILLA):
    """Todos los parametros al azar y redondeados a BF16 (el inicio de transformers
    deja en cero las normas y la conv del PLE)."""
    modelo = _q4().Qwen4MoeForCausalLM(config()).eval()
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
    return modelo.to(torch.bfloat16)


def ventanas(n: int = 3, largo: int = 40, semilla: int = 5) -> np.ndarray:
    g = torch.Generator().manual_seed(semilla)
    ids = torch.randint(0, VOCAB, (n, largo), generator=g)
    ids[0, 10] = EOS
    ids[-1, 20:23] = EOS
    return ids.numpy()


def cargar(d=DIR, dtype=torch.float32):
    return _q4().Qwen4MoeForCausalLM.from_pretrained(d, dtype=dtype).eval()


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


def guardadas(d=DIR):
    """Lo que dio transformers en fp32 con ventanas.npy: (estados, log p)."""
    t = load_file(pathlib.Path(d) / "salidas.safetensors")
    estados = {int(k[-2:]): v for k, v in t.items() if k.startswith("estado_")}
    return estados, t["logprobs"]


def sumas(d) -> dict[str, str]:
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(pathlib.Path(d).iterdir())
        if f.is_file() and f.name != SUMAS
    }


def anotadas(d=DIR) -> dict[str, str]:
    lineas = (pathlib.Path(d) / SUMAS).read_text().splitlines()
    return {nombre: suma for suma, nombre in (x.split("  ", 1) for x in lineas)}


def escribir(d) -> None:
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for viejo in d.iterdir():
        viejo.unlink()
    armar().save_pretrained(d, max_shard_size="2MB")
    # transformers guarda indexed_attention; el config publicado dice full_attention
    cfg = json.loads((d / "config.json").read_text())
    cfg["layer_types"] = [
        t.replace("indexed_attention", "full_attention") for t in cfg["layer_types"]
    ]
    (d / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    ids = ventanas()
    np.save(d / "ventanas.npy", ids)
    estados, lp = oraculo(cargar(d), ids)
    salidas = {f"estado_{i:02d}": e.contiguous() for i, e in estados.items()}
    save_file(salidas | {"logprobs": lp.contiguous()}, d / "salidas.safetensors")
    (d / SUMAS).write_text(
        "".join(f"{suma}  {nombre}\n" for nombre, suma in sumas(d).items())
    )


def diferencia_salidas(d=DIR) -> float:
    """Mayor diferencia entre lo que da transformers aca y lo guardado."""
    estados, lp = oraculo(cargar(d), np.load(pathlib.Path(d) / "ventanas.npy"))
    estados_g, lp_g = guardadas(d)
    return max(
        float((lp - lp_g).abs().max()),
        *(float((estados[i] - estados_g[i]).abs().max()) for i in estados_g),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(DIR))
    ap.add_argument("--salidas", action="store_true", help="comparar con transformers")
    ap.add_argument("--rehacer", help="armarlo de nuevo en este directorio y comparar")
    ap.add_argument("--escribir", action="store_true", help="pisar el guardado")
    a = ap.parse_args()
    if a.escribir:
        escribir(a.dir)
        print(f"escrito {a.dir}")
        return 0
    mal = {n for n, s in sumas(a.dir).items() if anotadas(a.dir).get(n) != s}
    mal |= set(anotadas(a.dir)) - set(sumas(a.dir))
    print(f"sumas: {'bien' if not mal else 'DISTINTAS ' + ', '.join(sorted(mal))}")
    if a.salidas:
        dif = diferencia_salidas(a.dir)
        print(f"salidas: diferencia maxima {dif:.3e} (tolerancia {TOLERANCIA:.0e})")
        mal |= {"salidas"} if dif > TOLERANCIA else set()
    if a.rehacer:
        escribir(a.rehacer)
        otros = {n for n, s in sumas(a.rehacer).items() if anotadas(a.dir).get(n) != s}
        print(
            "rehecho: "
            + ("mismos bytes" if not otros else "distintos " + ", ".join(sorted(otros)))
        )
    return 1 if mal else 0


if __name__ == "__main__":
    sys.exit(main())
