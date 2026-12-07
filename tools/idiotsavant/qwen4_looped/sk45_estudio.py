"""De donde sale el error de la ruta entera de sk44 y que formato lo arregla (sk45).

Sobre las capturas reales del estudio A8 (`datos/t/estudio_a8/cap_cXX.pt`, capas QSA
3, 19 y 39; q, K y V despues de norma y RoPE, ventana 1; la ventana 0 solo fija las
referencias 2^ek y 2^ev de los formatos nuevos), con las mismas 64 consultas de la
segunda mitad que `estudio_a8.comparar_kv`.

Una emulacion vectorizada de la ruta entera de sk44 con llaves, una por paso que
redondea: entrada (fp16 / bf16), escala de K, q int8 o exacta, exponente del softmax
en Q8 o exacto, 2^-f por la cuadratica de sk44, por tabla exacta Q15 o exacto, peso
truncado o exacto, escala de V (VSH 11, VSH 15, 11 bits de significando sin referencia
o exacta), producto peso x escala de V con desplazamiento fijo (sk44) o por fila
(maximo de la escala de V de las keys de la fila) en 16 o 24 bits, V rotada o no, y la
salida en fp16 o bf16. Con las llaves de sk44 reproduce `sk44_emu` bit a bit (se
comprueba al empezar, sobre 4 consultas por capa, y si no da corta).

Mide, contra la atencion exacta en float64 sobre q, K y V en fp32: el error de P.V y
el de la subcapa (compuerta y o_proj). Las referencias: el mismo formato en float
(K y V int8 con escalas exactas, q exacta, softmax en float64).

    .venv/bin/python tools/idiotsavant/qwen4_looped/sk45_estudio.py

Analisis en CPU sobre archivos ya hechos (sin GPU ni modelo), ~1 min. Salida:
datos/t/sk45/estudio.tsv y el registro datos/t/sk45/estudio.log.
"""

import math
import os
import pathlib
import sys

import numpy as np
import torch

AQUI = pathlib.Path(__file__).resolve().parent
import candado_gpu  # noqa: E402
DATOS = candado_gpu.datos()
CAPTURAS = DATOS / "t" / "estudio_a8"
SALIDA = DATOS / "t" / "sk45"
CAPAS = (3, 19, 39)
CONSULTAS = 64
CAL, EVAL = 0, 1

sys.path.insert(0, str(AQUI))
import sk44_emu as E  # noqa: E402


def _h256() -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 256:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


H = _h256()
SG = torch.from_numpy(E.signos_defecto()).double()


def rotar(x):
    return (x * SG) @ H / 16


def desrotar(y):
    return (y @ H / 16) * SG


def rnd(x):
    """Redondeo al entero mas cercano, el medio lejos de cero (como los kernels)."""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def int8_fila(y):
    umax = y.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    return rnd(127 * y / umax), umax[..., 0] / 127


def bitlen(x):
    """floor(log2 x) + 1 para x > 0 (el bit_length de un entero)."""
    return torch.floor(torch.log2(x)) + 1


def significando(x, bits):
    """x redondeado a `bits` de significando (como un fp16 con 11)."""
    e = torch.floor(torch.log2(x.clamp_min(1e-30))) - (bits - 1)
    return rnd(x / 2.0**e) * 2.0**e


def entrada(x, tipo):
    return x.half().double() if tipo == "fp16" else x.bfloat16().double()


BASE44 = {
    "entrada": "fp16", "escritor": "sk44", "rot_v": False, "skf": "int16",
    "q": "int8", "t": "q8", "pot": "cuad", "w": "piso", "svf": "vsh11",
    "wp": "fijo", "planos": 16, "salida": "fp16",
}


def _referencias(k, v, rot_v):
    """ek, ev como sk44_emu.referencias (margenes 16 y 64), con o sin V rotada."""
    sk = float(rotar(k).abs().amax()) / 127
    vv = rotar(v) if rot_v else v
    sv = float(vv.abs().amax()) / 127
    return math.ceil(math.log2(sk * E.MARGEN_K)), math.ceil(math.log2(sv * E.MARGEN))


def cuantizar(d, op):
    """Enteros que ve el lector: q8, mqb, k8, skf, v8, s (escala de V) y su unidad."""
    k = entrada(d["k"], op["entrada"])
    v = entrada(d["v"], op["entrada"])
    q = entrada(d["q"], op["entrada"])
    ek, ev = d["refs44"] if op["escritor"] == "sk44" else d["refs_cal"][op["rot_v"]]
    r = {"ek": ek, "ev": ev}
    if op["escritor"] == "sk44":
        kn = k.numpy().transpose(1, 0, 2)
        vn = v.numpy().transpose(1, 0, 2)
        k8, v8, skf, svf = E.cuantizar_kv(kn, vn, (ek, ev))
        q8, mqb, _ = E.preparar_q(q.numpy(), ek)
        r.update(k8=torch.from_numpy(k8.transpose(1, 0, 2).astype(np.float64)),
                 v8=torch.from_numpy(v8.transpose(1, 0, 2).astype(np.float64)),
                 skf=torch.from_numpy(skf.T.astype(np.float64)),
                 svf_int=torch.from_numpy(svf.T.astype(np.float64)),
                 q8=torch.from_numpy(q8.astype(np.float64)),
                 mqb=torch.from_numpy(mqb.astype(np.float64)))
        # La escala verdadera (para las llaves que cambian el formato de la de V).
        r["sv"] = v.abs().amax(-1) / 127
        r["q_real"] = r["q8"]
        return r
    k8, sk = int8_fila(rotar(k))
    vv = rotar(v) if op["rot_v"] else v
    v8, sv = int8_fila(vv)
    yq = rotar(q)
    q8, sq = int8_fila(yq)
    qmax_q8 = rnd(yq.abs().amax(-1) * 256)
    mqb = torch.floor(qmax_q8 * E.MQ / 2.0 ** (27 - ek))
    r.update(k8=k8, v8=v8, q8=q8, mqb=mqb, q_real=yq / sq[..., None], sv=sv, sk=sk)
    skf = sk * 32767 / 2.0**ek
    r["skf"] = torch.clamp(rnd(skf), max=32767) if op["skf"] == "int16" else skf
    r["recorte_k"] = float((skf > 32767.5).double().mean())
    return r


def escala_v(r, op):
    """(s, unidad): la escala de V en las unidades enteras del formato (s * unidad)."""
    sv, ev = r["sv"], r["ev"]
    if op["svf"] == "vsh11":
        if "svf_int" in r:
            return r["svf_int"], 2.0**ev / 32767
        return torch.clamp(rnd(sv * 32767 / 2.0**ev), max=2048), 2.0**ev / 32767
    if op["svf"] == "vsh15":
        u = 2.0**ev / (32767 * 16)
        return torch.clamp(rnd(sv / u), max=32767), u
    if op["svf"] == "sig11":
        return significando(sv, 11), 1.0
    assert op["svf"] == "exacta"
    return sv, 1.0


def _pesos_sk44(dd, r, op):
    """Pesos de sk44: t en Q8 de octava, 2^-f cuadratica (o tabla), Q15 truncado."""
    t = dd * r["mqb"][..., None] / 2.0**16
    if op["t"] == "q8":
        t = torch.floor(t + 0.5)
    t = t.clamp(0, E.TMAX)
    if op["pot"] == "cuad":
        pot = torch.from_numpy(E.pot2neg_q15(t.long().numpy())).double()
    elif op["pot"] == "tabla":
        pot = torch.floor(32768 * 2.0 ** (-t / 256) + 0.5)
    else:
        pot = 32768 * 2.0 ** (-t / 256)
    pot = torch.where(t >= E.TMAX, torch.zeros_like(pot), pot)
    w = pot * E.WCAP / 2.0**15
    return torch.floor(w) if op["w"] == "piso" else w


WCAP23 = 127 << 16


def _pesos_q23(dd, r, op):
    """Pesos de 23 bits: t en Q`tq` de octava, tabla de 2^tq entradas de
    round(WCAP23 * 2^-f) y desplazamiento redondeado por la parte entera; 0 desde
    `toct` octavas."""
    tq, toct = op.get("tq", 8), op.get("toct", 24)
    t = dd * r["mqb"][..., None] / 2.0 ** (24 - tq)
    if op["t"] == "q8":
        t = torch.floor(t + 0.5)
    t = t.clamp(0, toct * 2**tq)
    if op["pot"] == "real":
        w = WCAP23 * 2.0 ** (-t / 2**tq)
    else:
        n = torch.floor(t / 2**tq)
        tab = torch.floor(WCAP23 * 2.0 ** (-(t - n * 2**tq) / 2**tq) + 0.5)
        w = torch.where(n > 0, torch.floor((tab + 2.0 ** (n - 1)) / 2.0**n), tab)
    return torch.where(t >= toct * 2**tq, torch.zeros_like(w), w)


def atencion_entera(d, op, r):
    """Salida [R, 16, 256] (float64, ya redondeada a la salida) de la ruta entera."""
    pos = d["pos"]
    L = r["k8"].shape[1]
    hk = torch.arange(16) // 8
    qv = r["q8"] if op["q"] == "int8" else r["q_real"]
    acc = torch.einsum("rgd,gld->rgl", qv, r["k8"][hk])
    z = acc * r["skf"][hk][None] / 2.0**E.ZSH
    if op["q"] == "int8" and op["skf"] == "int16":
        z = torch.floor(z)
    val = (torch.arange(L)[None, :] <= pos[:, None])[:, None, :]
    zm = torch.where(val, z, torch.tensor(-1e300, dtype=torch.float64))
    m = zm.amax(-1, keepdim=True)
    dd = m - z
    if op.get("wb", 15) == 15:
        w = _pesos_sk44(dd, r, op)
    else:
        w = _pesos_q23(dd, r, op)
    w = torch.where(val, w, torch.zeros_like(w))
    S = w.sum(-1)
    s, unidad = escala_v(r, op)
    sk_ = s[hk][None]  # [1, 16, L]
    if op["wp"] == "fijo":
        U = torch.full_like(S, 2.0 ** (11 if op["svf"] == "vsh11" else 15))
        U = U[..., None]
    else:
        smax = torch.where(val, sk_, torch.zeros_like(sk_)).amax(-1, keepdim=True)
        planos = 16 if op["planos"] == "real" else op["planos"]
        U = 2.0 ** (bitlen(smax) - (planos - 16) + (op.get("wb", 15) - 15))
    wp = w * sk_ / U
    if op["planos"] != "real":
        wp = torch.floor(wp + 0.5)
        cota = 32639 if op["planos"] == 16 else 8355711  # hi <= 127
        if float(wp.max()) > cota:
            raise OverflowError(f"wp {float(wp.max())} > {cota} con {op}")
    o_suma = torch.einsum("rgl,gld->rgd", wp, r["v8"][hk])
    out = o_suma * (U * unidad) / S.clamp_min(1)[..., None]
    if op["rot_v"]:
        out = desrotar(out)
    tipo = torch.float16 if op["salida"] == "fp16" else torch.bfloat16
    return out.to(tipo).double(), o_suma, S, U


def atencion_float(d, k, v, q):
    """Softmax en float64 sobre las filas: [R, 16, 256]."""
    pos = d["pos"]
    L = k.shape[1]
    hk = torch.arange(16) // 8
    s = torch.einsum("rgd,gld->rgl", q, k[hk]) / 16.0
    val = (torch.arange(L)[None, :] <= pos[:, None])[:, None, :]
    s = s.masked_fill(~val, float("-inf"))
    return torch.einsum("rgl,gld->rgd", s.softmax(-1), v[hk])


def errores(d, out):
    o0 = d["o0"]
    pv = float((out - o0).norm() / o0.norm())
    y1 = (out.reshape(out.shape[0], -1) * d["puerta"]) @ d["Wo"].T
    sub = float((y1 - d["y0"]).norm() / d["y0"].norm())
    return pv, sub


def anclar(d, op, r):
    """Bits de la emulacion vectorizada contra sk44_emu en 4 consultas."""
    _, o_suma, S, U = atencion_entera(d, op, r)
    n = 4
    ev = r["ev"]
    bits = np.empty((n, 16, 256), np.uint16)
    for i in range(n):
        for g in range(16):
            sx = max(int(S[i, g]), 1)
            ls = 32 - sx.bit_length()
            y = E.reciproco_q30(sx << ls)
            o = o_suma[i, g].numpy().astype(np.int64)
            u = np.abs(o).astype(np.uint64) * np.uint64(y >> 1)
            u = u + (u >> np.uint64(15))
            bits[i, g] = E.q_a_fp16(u, ev + ls - 65, o < 0)
    ek = r["ek"]
    L = r["k8"].shape[1]
    bs = 16
    blk = bs * E.NH * E.BYTES_TOKEN_CABEZA
    npag = -(-L // bs)
    pool = np.zeros(npag * blk, np.int8)
    kn = entrada(d["k"], "fp16").numpy().transpose(1, 0, 2)
    vn = entrada(d["v"], "fp16").numpy().transpose(1, 0, 2)
    E.escribir_kv(pool, kn, vn, np.arange(L), (ek, ev), bs, blk)
    q8, mqb, dcap = E.preparar_q(entrada(d["q"][:n], "fp16").numpy(), ek)
    idx = np.full((n, E.NIDX), -1, np.int32)
    for j, p in enumerate(d["pos"][:n].tolist()):
        idx[j, : p + 1] = np.arange(p + 1)
    esperado = E.sk44_emu(q8, mqb, dcap, pool, idx, np.zeros(n, np.int32),
                          np.arange(npag, dtype=np.int32)[None],
                          np.array((ek, ev), np.int32), bs, blk)
    return int((bits != esperado).sum())


def cargar(i):
    cap = torch.load(CAPTURAS / f"cap_c{i:02d}.pt", weights_only=False)
    att = {w: (q, k, v) for w, q, k, v, _ in cap["att"]}
    q, k, v = (x[0].double() for x in att[EVAL])
    qc, kc, vc = (x[0].double() for x in att[CAL])
    L = q.shape[1]
    filas = torch.linspace(L // 2, L - 1, CONSULTAS).long()
    puerta = cap["puerta"][EVAL].reshape(L, 16, 512)[..., 256:].reshape(L, -1)
    d = {
        "q": q[:, filas].transpose(0, 1).contiguous(), "k": k, "v": v, "pos": filas,
        "puerta": torch.sigmoid(puerta.double())[filas],
        "Wo": cap["pesos_bf16"]["self_attn.o_proj.weight"].double(),
    }
    d["o0"] = atencion_float(d, k, v, d["q"])
    d["y0"] = (d["o0"].reshape(CONSULTAS, -1) * d["puerta"]) @ d["Wo"].T
    kn = entrada(k, "fp16").numpy().transpose(1, 0, 2)
    vn = entrada(v, "fp16").numpy().transpose(1, 0, 2)
    d["refs44"] = E.referencias(kn, vn)
    d["refs_cal"] = {rv: _referencias(entrada(kc, "bf16"), entrada(vc, "bf16"), rv)
                     for rv in (False, True)}
    return d


def variantes():
    """(nombre, llaves): sk44, un cambio por vez, los acumulados hasta sk45 y lo que
    cuesta cada decision de sk45 (un cambio por vez sobre sk45, salida fp16)."""
    nuevo = dict(BASE44, entrada="bf16", escritor="nuevo")
    sk45 = dict(nuevo, rot_v=True, svf="sig11", wp="fila", planos=24, pot="tabla",
                wb=23, toct=24, salida="bf16")
    sk45f = dict(sk45, salida="fp16")
    v = [("sk44 tal cual", BASE44)]
    for nombre, cambio in (
        ("sk44 + VSH 15", {"svf": "vsh15"}),
        ("sk44 + wp por fila, 16 bits", {"wp": "fila"}),
        ("sk44 + wp por fila, 24 bits (3 planos)", {"wp": "fila", "planos": 24}),
        ("sk44 + wp exacto", {"wp": "fila", "planos": "real"}),
        ("sk44 + 2^-f por tabla Q15", {"pot": "tabla"}),
        ("sk44 + 2^-f y t exactos", {"pot": "real", "t": "real"}),
        ("sk44 + peso sin truncar", {"w": "real"}),
    ):
        v.append((nombre, dict(BASE44, **cambio)))
    v.append(("escritor nuevo, entrada bf16 (resto sk44)", nuevo))
    acum = dict(nuevo)
    for nombre, cambio in (
        ("+ escala de V sig11 + wp por fila 24 bits", {"svf": "sig11", "wp": "fila",
                                                       "planos": 24}),
        ("+ peso 23 bits por tabla, 24 octavas", {"wb": 23, "toct": 24,
                                                  "pot": "tabla"}),
        ("+ V rotada = sk45 con salida fp16", {"rot_v": True}),
    ):
        acum.update(cambio)
        v.append((nombre, dict(acum)))
    assert acum == sk45f
    v.append(("sk45 (formato final, salida bf16)", sk45))
    for nombre, cambio in (
        ("sk45f con peso Q15 truncado (sk44)", {"wb": 15, "w": "piso"}),
        ("sk45f con peso 23 bits, 16 octavas", {"toct": 16}),
        ("sk45f con wp 16 bits (2 planos)", {"planos": 16}),
        ("sk45f con t Q10", {"tq": 10}),
        ("sk45f con 2^-f y t exactos", {"pot": "real", "t": "real"}),
        ("sk45f con VSH 15 (referencia ev)", {"svf": "vsh15"}),
        ("sk45f con escala de V exacta", {"svf": "exacta"}),
        ("sk45f con escala de K exacta", {"skf": "exacta"}),
        ("sk45f con q exacta", {"q": "exacta"}),
    ):
        v.append((nombre, dict(sk45f, **cambio)))
    return v


def flotantes(d):
    """Los esquemas en float: mismo formato, escalas exactas, softmax float64."""
    filas = []
    k = entrada(d["k"], "bf16")
    v = entrada(d["v"], "bf16")
    q = entrada(d["q"], "bf16")
    k8, sk = int8_fila(rotar(k))
    kq = desrotar(k8 * sk[..., None])
    v8, sv = int8_fila(rotar(v))
    vq_h = desrotar(v8 * sv[..., None])
    v8t, svt = int8_fila(v)
    vq_t = v8t * svt[..., None]
    q8, sq = int8_fila(rotar(q))
    q8f = desrotar(q8 * sq[..., None])
    for nombre, kk, vv, qq in (
        ("float: K bf16, V bf16", k, v, q),
        ("float: K thH, V th", kq, vq_t, q),
        ("float: K thH, V th, q int8", kq, vq_t, q8f),
        ("float: K thH, V thH (formato)", kq, vq_h, q),
        ("float: K thH, V thH, q int8", kq, vq_h, q8f),
    ):
        filas.append((nombre, errores(d, atencion_float(d, kk, vv, qq))))
    o = atencion_float(d, kq, vq_h, q).bfloat16().double()
    filas.append(("float: K thH, V thH (formato), salida bf16", errores(d, o)))
    return filas


def main() -> None:
    from panel_q4 import Panel, al_fondo

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    al_fondo(SALIDA / "estudio.log")
    SALIDA.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    panel = Panel("sk45_estudio", SALIDA / "estudio.log")
    tabla = {}
    try:
        for i in CAPAS:
            panel.etapa(f"capa {i}", 5 * 60)
            ruta = CAPTURAS / f"cap_c{i:02d}.pt"
            if not ruta.exists():
                raise SystemExit(f"falta {ruta}: correr antes estudio_a8.py todo")
            d = cargar(i)
            r44 = cuantizar(d, BASE44)
            dif = anclar(d, BASE44, r44)
            panel.anotar(f"{'ok' if dif == 0 else 'MAL'} c{i} ancla: emulacion "
                         f"vectorizada contra sk44_emu, {dif} bits distintos de "
                         f"{4 * 16 * 256}")
            if dif:
                raise SystemExit("la emulacion vectorizada no reproduce sk44_emu")
            for nombre, (pv, sub) in flotantes(d):
                tabla.setdefault(nombre, {})[i] = (pv, sub)
            for nombre, op in variantes():
                r = cuantizar(d, op)
                out = atencion_entera(d, op, r)[0]
                pv, sub = errores(d, out)
                tabla.setdefault(nombre, {})[i] = (pv, sub)
                extra = (f", ek {r['ek']} ev {r['ev']}, recorte K "
                         f"{r.get('recorte_k', 0):.1e}")
                panel.anotar(f"ok c{i} {nombre}: P.V {pv:.3e}, subcapa {sub:.3e}"
                             + extra)
        with open(SALIDA / "estudio.tsv", "w") as f:
            f.write("esquema\t" + "\t".join(
                f"pv_c{i}\tsub_c{i}" for i in CAPAS) + "\n")
            for nombre, fila in tabla.items():
                f.write(nombre + "\t" + "\t".join(
                    f"{fila[i][0]:.3e}\t{fila[i][1]:.3e}" for i in CAPAS) + "\n")
        panel.prueba = f"terminado: {SALIDA / 'estudio.tsv'}"
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
