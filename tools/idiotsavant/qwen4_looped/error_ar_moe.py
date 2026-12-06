"""Error que agrega la suma int8 entre placas, en la salida del MoE y de la atencion.

Lee las capturas de capas_q4 (``datos/t/capas/<ref>/sub_cXX.npz``: salida de la
atencion y del MoE de cada capa, 2 ventanas x 2048 tokens, ya sumadas) y el residuo
(``cXXp0.npy``, los 4 flujos de la HC en bf16). Solo CPU, sin modelo.

Las capturas tienen la salida SUMADA, no la parte de cada placa. Aproximacion: las dos
partes valen y/2 (exacto en bf16). Con eso los errores de cuantizado de las dos partes
son iguales y se suman en fase, o sea que el error es el de cuantizar y una vez. Con
partes de verdad (distintas, y a veces mas grandes que y/2 por cancelacion) el error
puede ser otro: la cifra sirve para COMPARAR MoE contra atencion con la misma cuenta,
no como valor absoluto.

Cuentas:
  bf16      redondear y a bf16 (el piso de la suma bf16 exacta de hoy; da 0 si la
            captura ya viene en bf16, como w4_16)
  pn120     la de ar_int8.py tal como esta escrita: escala bf16 = amax/127,
            q = round(v/s) con s bf16, suma de q*s en bf16 (la ruta de la atencion
            en el prefill)
  sk24bf    la de sk24bf_ar_i8: escala fp32, q = rint(v/s), bf16(q0*s0 + q1*s1)

    .venv/bin/python tools/idiotsavant/qwen4_looped/error_ar_moe.py [--ref w4_16]
"""

import argparse
import pathlib

import numpy as np
import torch

G = 64


def _cuant_pn120(p: torch.Tensor):
    m, h = p.shape
    v = p.view(m, h // G, G)
    s = (v.abs().amax(-1).clamp_min(1e-6) / 127.0).to(torch.bfloat16)
    q = (v / s.unsqueeze(-1)).round().clamp(-127, 127)
    return q, s


def pn120(p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    m, h = p0.shape
    out = None
    for p in (p0, p1):
        q, s = _cuant_pn120(p)
        t = q.to(torch.bfloat16) * s.unsqueeze(-1)
        out = t if out is None else out + t
    return out.view(m, h)


def sk24bf(p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
    m, h = p0.shape
    r = []
    for p in (p0, p1):
        v = p.float().view(m, h // G, G)
        s = v.abs().amax(-1, keepdim=True).clamp_min(1e-20) / 127.0
        q = torch.round(v / s).clamp(-127, 127)
        r.append(q * s)
    return (r[0] + r[1]).to(torch.bfloat16).view(m, h)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default="w4_16")
    a = ap.parse_args()
    raiz = pathlib.Path(__file__).resolve().parents[4] / "datos" / "t" / "capas"
    d = raiz / a.ref
    capas = sorted(d.glob("sub_c*.npz"))
    if len(capas) != 40:
        raise SystemExit(f"{d}: {len(capas)} capas, se esperaban 40")
    print(f"ref {a.ref}: error relativo ||y' - y|| / ||y|| (y en fp32) y, entre "
          "parentesis, contra el rms de un flujo del residuo")
    print(f"{'capa':>4} {'lado':>5} {'bf16':>9} {'pn120':>9} {'sk24bf':>9} "
          f"{'sk24bf/res':>11}")
    tot: dict = {}
    for f in capas:
        i = int(f.stem[5:])
        z = np.load(f)
        res = np.load(d / f"c{i:02d}p0.npy", mmap_mode="r")
        res = torch.from_numpy(np.ascontiguousarray(res)).view(torch.bfloat16).float()
        rms_res = res.view(-1, 4, 2048).pow(2).mean(-1).sqrt().mean().item()
        for lado in ("attn", "mlp"):
            y = torch.from_numpy(z[lado]).reshape(-1, 2048)
            parte = (y / 2).to(torch.bfloat16)
            ny = y.norm().item()
            e = {
                "bf16": (y.to(torch.bfloat16).float() - y).norm().item() / ny,
                "pn120": (pn120(parte, parte).float() - y).norm().item() / ny,
                "sk24bf": (sk24bf(parte, parte).float() - y).norm().item() / ny,
            }
            rms_err = (sk24bf(parte, parte).float() - y).pow(2).mean().sqrt().item()
            e["res"] = rms_err / rms_res
            for k, v in e.items():
                tot.setdefault((lado, k), []).append(v)
            print(f"{i:4d} {lado:>5} {e['bf16']:9.2e} {e['pn120']:9.2e} "
                  f"{e['sk24bf']:9.2e} {e['res']:11.2e}")
    print("\nresumen (media / maximo de las 40 capas)")
    for lado in ("attn", "mlp"):
        print(f"  {lado:>4}: " + "  ".join(
            f"{k} {np.mean(tot[(lado, k)]):.2e} / {np.max(tot[(lado, k)]):.2e}"
            for k in ("bf16", "pn120", "sk24bf", "res")))


if __name__ == "__main__":
    main()
