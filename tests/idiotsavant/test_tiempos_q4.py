# SPDX-License-Identifier: Apache-2.0
"""tiempos_q4.py en CPU: cada lector saca de la salida de su fuente (con el formato
de sus print) las filas esperadas, la validacion marca MAL una fuente que fallo o que
dio menos filas, y cada fuente apunta a una prueba o un benchmark que existe."""

import json
import pathlib
import re
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "tools/idiotsavant/qwen4_looped"))
import tiempos_q4 as tq  # noqa: E402

# Con el formato de los print de test_umbral_de_filas y test_prefetch_l2.
HC = "\n" + "\n".join(
    f"filas {n:5d}  {k:8s} frio {3.1 * n:7.1f} us  tibio {2.0 * n:7.1f} us  |  "
    f"{ref:12s} frio {9.5:7.1f} us  tibio {12.25:7.1f} us"
    for n in (1, 2, 3, 4, 8, 16, 64, 2048)
    for k, ref in (("sk41bf", "silu+up+mix"), ("sk41bfm", "silu+up+mix"),
                   ("sk40bbf", "combine_norm"))) + "\n.\n" + "\n".join(
    f"prefetch_l2  {c:34s} frio {20.5:7.1f} us por lectura"
    for c in ("sin prefetch", "prefetch up (2 kernels antes)",
              "prefetch down (kernel siguiente)", "prefetch up y down en dos tandas",
              "solo norma", "solo GEMM down", "solo compuerta")) + "\n.\n2 passed\n"
MOE = ("\nrouter    fork  9 lanzamientos   31.2 us | moe_q4  1 lanzamientos    6.1 us\n"
       "   fork:   a, b\n   moe_q4: c\n"
       "capa MoE  fork 14 lanzamientos   98.0 us | moe_q4  5 lanzamientos   61.5 us\n"
       "   fork:   a\n   moe_q4: c\n.\n1 passed in 9.1s\n")
GEMM = ("\ngdn, 1 fila, us por paso: grande 12.5, chica 14.5, las dos 27.4, juntas "
        "12.8; juntar: 0.41 ms por capa\n.\n"
        "\nqsa, 1 fila, us por paso: grande 10.4, chica 9.2, las dos 20.2, juntas "
        "11.1; juntar: 0.33 ms por capa\n.\n2 passed\n")
SK43 = ("\nM  1: fase 1   3.0 us, hasta 2   4.1, completo   5.2\n"
        "M  9: fase 1   3.3 us, hasta 2   4.4, completo   5.9\n"
        "M 36: fase 1   4.0 us, hasta 2   5.5, completo   7.7\n")
AR = ("custom_ar no disponible: x\n"
      " filas   modo   sk24bf_i8      sk24bf     nccl_ar  nccl_ag_i8   custom_ar   "
      "(us por llamada, promedio de los 2 rangos)\n"
      + "".join(f"{m:6d} {'grafo' if m <= 64 else 'eager':>6} {5.0:11.1f} {6.0:11.1f}"
                f" {20.0:11.1f} {30.0:11.1f} "
                + (f"{'-':>11}" if m <= 64 else f"{40.0:11.1f}") + "\n"
                + "       bloques de sk24bf_i8: 8=5.1  16=5.0\n"
                for m in (1, 4, 16, 64, 256, 1024, 2048)))
PLE = ("tabla 8,388,645 filas (1.00 GiB, fijada+UVA)\n"
       " filas    fork µs    sk51 µs\n     1       88.0        4.3\n"
       "     8       90.1        4.6\n  2048      410.2       52.0\n")
SK45 = json.dumps({"commit": "abc1234", "sucio": 0, "placas_antes": "0, 1 MiB",
                   **{f"{k} {r}": {"us_mediana": 10.0, "us_min": 9.0}
                      for k in ["sk44 (1 cabeza KV)", "sk45", "sk47 (T=1)",
                                *(f"sk46 T=1 TP={t} P={-(-33 // t)}"
                                  for t in (1, 2, 3, 4, 33)),
                                "sk46 T=9 TP=4 P=9", "sk46 T=9 TP=33 P=1",
                                "sk44 (2 cabezas KV)"]
                      for r in ("caliente", "frio")}})

A8 = ("\nA8 tiempo T=1: sk42bf | 1 fila | us 3.10 | per_token_quant_int8 sin rotar "
      "us 4.20\n"
      "A8 tiempo T=1: sk42bfr | 1 fila (+ bf16 rotada) | us 3.50 | sk42bf us 3.10\n"
      "A8 tiempo T=1: sk23bf | 9 filas x 512 | us 2.90 | silu_and_mul + "
      "per_token_quant_int8 us 5.00\n"
      + "".join(f"A8 tiempo T=1: marlin w4a8 | {n} 2048x{c} | us 9.00 | "
                "marlin w4a16 us 10.00\n"
                for n, c in (("qkvz", 6272), ("o", 2048), ("x", 64)))
      + "A8 tiempo T=1: moe a8 | capa entera (sin all-reduce) | us 50.00 | moe_q4 "
        "bf16 us 61.00\n.\n1 passed\n")

_FORMAS60 = (("o", 2048), ("qsa", 5248), ("gdn", 6272))
SK60 = ("".join(f"SK60 tiempo T={t}: {f} 2048x{n} (1.00 MB, 300 GB/s) | us 3.{t}0 | "
                f"sk42bf + marlin us 9.50\n"
                for t in (1, 2, 4, 8, 16) for f, n in _FORMAS60)
        + "1 passed\n")

SK61 = ("".join(f"sk61 T={t}: SK-61bf 3.{t}0 us | Inductor + SK-42bf 7.00 us | "
                f"SK-42bf solo 3.50 us\n" for t in (1, 2, 4, 8)) + "1 passed\n")

MOE8 = ("".join(f"moe8 T={t}: nucleo 40.{t}0 us | marlin 2{t}.00 us ({8 * t + 1} "
                f"expertos) | marlin filas iguales 21.00 us (9 expertos)\n"
                for t in (1, 2, 4, 8)) + "1 passed\n")

CASOS = {"sk60": SK60, "sk61": SK61, "moe8": MOE8,
         "a8": A8, "hc": HC, "moe": MOE, "gemm": GEMM, "sk43bf": SK43, "ar": AR,
         "ple": PLE,
         "sk45": SK45}


def test_cada_lector_da_sus_filas():
    for nombre, texto in CASOS.items():
        _, lector, esperadas, _, _ = tq.FUENTES[nombre]
        filas = tq.validar(lector(texto), esperadas, 0)
        assert len(filas) >= esperadas, nombre
        assert all(f["estado"] == "ok" for f in filas), nombre
        assert all(set(f) <= set(tq.COLUMNAS) for f in filas), nombre


def test_valores_leidos():
    hc = tq.leer_hc(HC)
    assert len(hc) == 8 * 3 * 2 + 7
    assert hc[0] == {"kernel": "sk41bf", "config": "1 filas frio", "us": "3.1",
                     "referencia": "fork silu+up+mix", "us_referencia": "9.5"}
    assert hc[3] == {"kernel": "sk41bfm", "config": "1 filas tibio", "us": "2.0",
                     "referencia": "fork silu+up+mix", "us_referencia": "12.2"}
    assert hc[47]["kernel"] == "sk40bbf" and hc[47]["config"] == "2048 filas tibio"
    assert hc[-1]["config"] == "solo compuerta frio" and hc[-1]["us"] == "20.5"
    assert hc[49]["config"] == "prefetch up (2 kernels antes) frio"
    moe = tq.leer_moe(MOE)
    assert [f["kernel"] for f in moe] == ["moe_q4 router", "moe_q4 capa MoE"]
    assert moe[1]["us"] == "61.5" and moe[1]["nota"] == "lanzamientos 5 (fork 14)"
    gemm = tq.leer_gemm(GEMM)
    assert gemm[0]["us"] == "12.8" and gemm[0]["us_referencia"] == "27.4"
    ar = tq.leer_ar(AR)
    assert len(ar) == 4 * 4 + 3 * 5
    i8 = [f for f in ar if f["kernel"] == "sk24bf_i8" and f["config"].startswith("1 ")]
    assert i8 == [{"kernel": "sk24bf_i8", "config": "1 filas x 2048 grafo",
                   "us": "5.0", "referencia": "nccl_ar", "us_referencia": "20.0"}]
    assert tq.leer_ple(PLE)[2] == {"kernel": "sk51", "config": "2048 filas",
                                   "us": "52.0", "referencia": "fork",
                                   "us_referencia": "410.2"}
    a8 = tq.leer_a8(A8)
    assert a8[0] == {"kernel": "sk42bf", "config": "1 fila", "us": "3.10",
                     "referencia": "per_token_quant_int8 sin rotar",
                     "us_referencia": "4.20"}
    assert a8[-1]["referencia"] == "moe_q4 bf16" and len(a8) == 7
    sk60 = tq.leer_sk60(SK60)
    assert len(sk60) == 15 and sk60[-1]["kernel"] == "sk60 T=16" and sk60[3] == {
        "kernel": "sk60 T=2", "config": "o 2048x2048 (1.00 MB, 300 GB/s)",
        "us": "3.20", "referencia": "sk42bf + marlin", "us_referencia": "9.50"}
    sk61 = tq.leer_sk61(SK61)
    assert len(sk61) == 4 and sk61[3] == {
        "kernel": "sk61bf T=8", "config": "compuerta + int8 2048", "us": "3.80",
        "referencia": "inductor sigmoide + sk42bf", "us_referencia": "7.00",
        "nota": "sk42bf solo 3.50 us"}
    moe8 = tq.leer_moe8(MOE8)
    assert len(moe8) == 4 and moe8[3] == {
        "kernel": "moe8 T=8", "config": "2 marlin moe w4a8 + sk23bf, 65 expertos",
        "us": "28.00", "referencia": "moe a8 entero", "us_referencia": "40.80",
        "nota": "filas iguales 21.00 us (9 expertos)"}
    sk45 = tq.leer_sk45(SK45)
    assert len(sk45) == 22 and {"kernel": "sk45", "config": "KV frio", "us": "10.00",
                                "nota": "minimo 9.00 us, mediana por lanzamiento"
                                } in sk45


def test_fuente_que_fallo_o_corta_es_mal():
    assert {f["estado"] for f in tq.validar(tq.leer_gemm(GEMM), 2, 1)} == {"MAL"}
    assert {f["estado"] for f in tq.validar(tq.leer_gemm(GEMM)[:1], 2, 0)} == {"MAL"}
    assert tq.leer_ar("nada") == [] and tq.leer_ple("1 2 3") == []
    assert tq.leer_sk45("{no es json") == []
    filas = tq.validar([{"us": "nan"}, {"us": "0"}, {"us": "3"}], 1, 0)
    assert [f["estado"] for f in filas] == ["MAL", "MAL", "ok"]


def test_las_fuentes_existen():
    for nombre, (comando, *_rest) in tq.FUENTES.items():
        nodos = [c for c in comando if "::" in c]
        for nodo in nodos:
            archivo, prueba = nodo.split("::")
            fuente = (RAIZ / archivo).read_text()
            assert re.search(rf"^def {prueba}\(", fuente, re.M), nombre
        if not nodos:
            assert pathlib.Path(RAIZ / comando[1]).exists(), nombre
