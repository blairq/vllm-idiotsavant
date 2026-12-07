"""Estudio HC int8 (PLAN 4.1, antes de C3): ¿la HC tiene que ir en BF16?

Las 81 lecturas de la HC (attn y mlp de las 40 capas y el mezclador final) sobre
activaciones reales, en CPU y sin la placa. Se arma la entrada de cada lectura desde
los residuos de la referencia base en fp32 (`datos/t/capas/base32`): la de attn de la
capa i es c(i-1) (la embedding en la capa 0) mas la PLE de la capa, la de mlp suma la
salida de la atencion guardada (`sub_cXX.npz`) por las compuertas de inject; c(i) se
rearma igual y se compara con el guardado (fila `validacion`: tiene que dar ~1e-6).

Por lectura y variante, contra la cuenta fp32 (R, la de base32) y con los pesos BF16
del checkpoint:

  bf16      el camino servido: residuo, xn y z redondeados a bf16
  w8f       pesos down/inject y up int8 RTN con una escala por fila; activaciones bf16
  w8g       pesos int8 RTN g128
  w8f_down  w8f solo en down/inject (up en BF16); w8f_up al reves
  w8fh      w8f con los pesos rotados (Hadamard, como abajo) y activaciones bf16
  w4g       pesos int4 RTN g128 (simetrico, [-7, 7])
  w4gh      w4g con los pesos rotados
  w8a8      w8f + xn int8 (una escala por token y stream) + a int8 (por token)
  w8a8h     igual con Hadamard de 2048 (signos) en xn y en down, y de 256 en a y up
  w8a8h16   w8a8h con a en int16 (la compuerta de sk41i: up int8, a int16)
  w8fh_down, w8fh_up, x8h (solo xn int8), a16h (solo a int16), a8h16 (xn int8 y a
            int16, pesos BF16), w8a8h16t (w8a8h16 con una escala de xn por token):
            las partes de w8a8h16 por separado

Sesgo (columnas sesgo_*, por variante, del error de la entrada e = ent' - ent):
sesgo_media = ||media sobre tokens de e|| / rms de ||e|| (ruido independiente por
token: ~1/sqrt(512) = 0.044); sesgo_ganancia = <e, ent> / ||ent||^2 sumado (error de
escala de la entrada); sesgo_cos = coseno de e con ent; comp_sesgo = media de
(comp' - comp) / media de |comp' - comp|; g_sesgo = lo mismo para las compuertas de
inject. La fila "ruido" es la entrada bf16 mas un ruido gaussiano de la norma del
error de w8a8h16 (lo de --hc-ruido archivo:): el control.

Columnas: error relativo de z (down) y de los logits de inject, cambio de la compuerta
comp (max y medio), de las compuertas de inject g = 2 sigma(iny/4) (max), error de la
entrada a la subcapa, error de la escritura al residuo out * g (relativo al aporte y
al residuo) y error de los pesos ||Wq - W|| / ||W|| (lo que informe_q4.json llama
error_pesos). En `rangos.tsv`: rangos de pesos, xn, z, a, logits de la compuerta.

    .venv/bin/python tools/idiotsavant/qwen4_looped/estudio_hc_int8.py todo --fondo

Salida en datos/t/estudio_hc_int8/: lecturas.tsv, rangos.tsv, avance.log.
"""

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

AQUI = pathlib.Path(__file__).resolve().parent
import candado_gpu  # noqa: E402
DATOS = candado_gpu.datos()
BASE32 = DATOS / "t" / "capas" / "base32"
SALIDA = DATOS / "t" / "estudio_hc_int8"
EDICION = DATOS / "q4-ediciones" / "yanauto" / "edit_basis.safetensors"
VENTANA = 1
PASO_TOKENS = 4  # 512 de los 2048 tokens de la ventana
HC, HS, RANGO = 4, 2048, 256

sys.path.insert(0, str(AQUI))


def _hc8():
    """vllm/idiotsavant/hc_int8_q4.py de este mismo arbol, por ruta: la aritmetica de
    la conversion de los pesos es una sola (la del arranque de vLLM)."""
    import importlib.util

    if "hc_int8_q4" not in sys.modules:
        ruta = AQUI.parents[2] / "vllm" / "idiotsavant" / "hc_int8_q4.py"
        spec = importlib.util.spec_from_file_location("hc_int8_q4", ruta)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["hc_int8_q4"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["hc_int8_q4"]

# variante: (pesos down, pesos up, rotar, bits de xn, bits de a). Pesos: None = BF16,
# (bits, grupo o None). Rotar: Hadamard de 2048 con signos en xn y down, de 256 en a y
# up; los pesos se cuantizan ya rotados.
VARIANTES = {
    "bf16": (None, None, False, None, None),
    "w8f": ((8, None), (8, None), False, None, None),
    "w8f_down": ((8, None), None, False, None, None),
    "w8f_up": (None, (8, None), False, None, None),
    "w8g": ((8, 128), (8, 128), False, None, None),
    "w8fh": ((8, None), (8, None), True, None, None),
    "w4g": ((4, 128), (4, 128), False, None, None),
    "w4gh": ((4, 128), (4, 128), True, None, None),
    "w8a8": ((8, None), (8, None), False, 8, 8),
    "w8a8h": ((8, None), (8, None), True, 8, 8),
    "w8a8h16": ((8, None), (8, None), True, 8, 16),
    # Las partes de w8a8h16 por separado (pesos BF16 rotados donde no se cuantizan)
    "w8fh_down": ((8, None), None, True, None, None),
    "w8fh_up": (None, (8, None), True, None, None),
    "x8h": (None, None, True, 8, None),
    "a16h": (None, None, True, None, 16),
    "a8h16": (None, None, True, 8, 16),
    "w8a8h16t": ((8, None), (8, None), True, 8, 16),
    # El arreglo (b): Wu en BF16 (sin el desplazamiento fijo), lo demas int8
    "w8a8h16_upbf": ((8, None), None, True, 8, 16),
}
# Escalas de xn por token: 1 = una para los 4 streams juntos; por defecto una por
# stream (HC).
PARTES_XN = {"w8a8h16t": 1}


def bf(x):
    return x.bfloat16().float()


def q_pesos(W, bits, grupo=None):
    """RTN simetrico, escala absmax / qmax por fila (o por fila y grupo de columnas):
    hc_int8_q4.rtn_filas."""
    q, s = _hc8().rtn_filas(W, bits, grupo)
    return (q * s).reshape(W.shape)


def q_act(x, bits=8, partes=1):
    """Una escala por token (y por parte de la fila), absmax / qmax, RTN."""
    qmax = 2 ** (bits - 1) - 1
    xg = x.reshape(x.shape[0], partes, -1)
    s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-30) / qmax
    return (torch.round(xg / s).clamp(-qmax, qmax) * s).reshape(x.shape)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


class Lectura:
    """Pesos de una GatedResidual en fp32 (valores BF16) y su cuenta por variante."""

    def __init__(self, hc, variantes=tuple(VARIANTES)):
        self.w = hc.hc_norm.weight.detach().float()
        self.eps = hc.hc_norm.eps
        Wd = hc.input_mix_weight_down.weight.detach().float()
        self.inject = hc.block_inject_weight is not None
        if self.inject:
            Wd = torch.cat([Wd, hc.block_inject_weight.weight.detach().float()])
        self.Wd = Wd
        self.Wu = hc.input_mix_weight_up.weight.detach().float()
        import cuant

        self.sg_d = cuant.signos(HC * HS)
        self.sg_u = cuant.signos(RANGO)
        self.rot = cuant.rotar
        self.pesos = {}
        for v in variantes:
            self.pesos[v] = self._pesos(v)

    def _pesos(self, v):
        """Pesos de la variante; rotados (W' = W R) si la variante rota."""
        qd, qu, rot, _, _ = VARIANTES[v]
        Wd, Wu = self.Wd, self.Wu
        if rot:
            # La rotacion de los pesos, la de la conversion de vLLM (float64)
            Wd = _hc8().rotar(Wd, HS, self.sg_d)
            Wu = _hc8().rotar(Wu, RANGO, self.sg_u)
        if qd is not None:
            Wd = q_pesos(Wd, *qd)
        if qu is not None:
            Wu = q_pesos(Wu, *qu)
        return Wd, Wu

    def norma(self, h):
        x = h.reshape(h.shape[0], HC, HS)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.reshape(h.shape) * (1.0 + self.w)

    def cuenta(self, h, v, correccion=None):
        """(xn, z [n, 256 (+4)], logits de la compuerta, comp, entrada, g o None).
        ``correccion`` [HS] se resta de la entrada en fp32, antes de pasarla a bf16
        (como un sesgo en el epilogo del kernel)."""
        if v == "ref":
            xn = self.norma(h)
            Wd, Wu = self.Wd, self.Wu
            rot = bx = ba = None
        else:
            xn = bf(self.norma(bf(h)))
            Wd, Wu = self.pesos[v]
            _, _, rot, bx, ba = VARIANTES[v]
        xd = self.rot(xn, HS, self.sg_d) if rot else xn
        if bx:
            xd = q_act(xd, bx, PARTES_XN.get(v, HC))
        z = xd @ Wd.T
        if v != "ref":
            z = bf(z)
        a = torch.nn.functional.silu(z[:, :RANGO] / HC)
        if rot:
            a = self.rot(a, RANGO, self.sg_u)
        if ba:
            a = q_act(a, ba)
        lg = a @ Wu.T
        comp = torch.sigmoid(lg)
        ent = (comp.reshape(-1, HC, HS) * xn.reshape(-1, HC, HS)).mean(1)
        if correccion is not None:
            ent = ent - correccion.to(ent.device, ent.dtype)
        if v != "ref":
            ent = bf(ent)
        g = 2 * torch.sigmoid(z[:, RANGO : RANGO + HC] / HC) if self.inject else None
        return xn, z, lg, comp, ent, g


def forward_variante(hc, variante: str, registro: dict | None = None,
                     ruido: float = 0.0, semilla: int = 0,
                     correccion: torch.Tensor | None = None):
    """El ``forward`` de una GatedResidual de transformers hecho con
    ``Lectura.cuenta`` en la variante: lo que cuelga ``simular_w4a8.py
    --hc-lectura``. Devuelve lo mismo que el original: la entrada mezclada y, si
    combina, (entrada, residuo, compuertas de inject).

    Con ``registro`` (un dict) cuenta las llamadas y las filas, y mide en cada una
    la entrada y las compuertas de inject contra la cuenta fp32 sobre la misma h
    (sumas de cuadrados del error y de la referencia, y el maximo de |g' - g|).

    Con ``ruido`` > 0 le suma a la entrada mezclada un ruido gaussiano fijo (de
    ``semilla``, el mismo en cada llamada de la misma forma) de norma relativa
    ``ruido`` por token: la perturbacion sintetica para medir cuanto amplifica el
    modelo. El registro mide ademas la entrada con el ruido contra fp32
    (``err2_total``).

    Con ``correccion`` (un vector [HS]) se lo resta a la entrada de la variante
    en fp32, antes de pasarla a bf16 y de medirla: la correccion de sesgo (la media del error de la entrada en
    ventanas de calibracion). El registro suma ademas el error de la entrada por
    columna (``suma_e``, contra fp32 y antes del ruido): su media por token es el
    sesgo de la lectura (``--hc-sesgo-guardar``)."""
    lec = Lectura(hc, (variante,))

    def forward(hyper_input):
        forma = hyper_input.shape
        h = hyper_input.reshape(-1, forma[-1]).float()
        _, _, _, _, ent, g = lec.cuenta(h, variante, correccion)
        if registro is not None:
            _, _, _, _, ent_r, g_r = lec.cuenta(h, "ref")
            registro["variante"] = variante
            registro["llamadas"] = registro.get("llamadas", 0) + 1
            registro["filas"] = registro.get("filas", 0) + h.shape[0]
            registro["err2"] = registro.get("err2", 0.0) + float(
                (ent.double() - ent_r.double()).square().sum())
            registro["ref2"] = registro.get("ref2", 0.0) + float(
                ent_r.double().square().sum())
            e = (ent.double() - ent_r.double()).sum(0)
            registro["suma_e"] = registro["suma_e"] + e if "suma_e" in registro else e
            if g is not None:
                registro["g_max"] = max(registro.get("g_max", 0.0),
                                        float((g - g_r).abs().max()))
        if ruido:
            gen = torch.Generator(device=ent.device).manual_seed(semilla)
            z = torch.randn(ent.shape, generator=gen, device=ent.device)
            z = z / z.norm(dim=-1, keepdim=True) * ent.norm(dim=-1, keepdim=True)
            ent = ent + ruido * z
            if registro is not None:
                registro["ruido"] = ruido
                registro["err2_total"] = registro.get("err2_total", 0.0) + float(
                    (ent.to(hyper_input.dtype).double() - ent_r.double()).square()
                    .sum())
        ent = ent.reshape(*forma[:-1], HS).to(hyper_input.dtype)
        if g is None:
            return ent
        g = g.reshape(*forma[:-1], HC).to(hyper_input.dtype)
        return ent, hyper_input, g

    return forward


def sesgos(ent2, ent, comp2=None, comp=None, g2=None, g=None):
    """Columnas sesgo_* (ver el docstring del modulo) y la media de e por tokens."""
    e, ent = (ent2 - ent).double(), ent.double()
    media = e.mean(0)
    f = {
        "sesgo_media": f"{float(media.norm() / e.pow(2).sum(-1).mean().sqrt()):.3e}",
        "sesgo_ganancia": f"{float((e * ent).sum() / ent.pow(2).sum()):+.3e}",
        "sesgo_cos": f"{float((e * ent).sum() / (e.norm() * ent.norm())):+.3e}",
        "comp_sesgo": "-", "g_sesgo": "-",
    }
    for col, a, b in (("comp_sesgo", comp2, comp), ("g_sesgo", g2, g)):
        if a is not None and b is not None:
            d = (a - b).double()
            f[col] = f"{float(d.mean() / d.abs().mean().clamp_min(1e-300)):+.3e}"
    return f, media.float()


def medir(nombre, lec, h, sal, panel, filas, rangos, medias=None):
    r = lec.cuenta(h, "ref")
    xn, z, lg, comp, ent, g = r
    a = torch.nn.functional.silu(z[:, :RANGO] / HC)
    tok = xn.reshape(-1, HC, HS)
    crest = (tok.abs().amax(-1) / tok.pow(2).mean(-1).sqrt()).max()
    canal = xn.abs().amax(0)

    def cresta_filas(W):
        return float((W.abs().amax(1) / W.pow(2).mean(1).sqrt()).max())

    col = lec.Wd[:RANGO].norm(dim=0)
    rangos.append({
        "lectura": nombre,
        "xn_absmax": f"{xn.abs().max():.3g}",
        "xn_rms": f"{xn.pow(2).mean().sqrt():.3g}",
        "xn_cresta_token_stream_max": f"{crest:.3g}",
        "xn_canal_max/mediana": f"{canal.max() / canal.median():.3g}",
        "z_absmax": f"{z[:, :RANGO].abs().max():.3g}",
        "z_rms": f"{z[:, :RANGO].pow(2).mean().sqrt():.3g}",
        "iny_min": f"{z[:, RANGO:].min():.3g}" if lec.inject else "-",
        "iny_max": f"{z[:, RANGO:].max():.3g}" if lec.inject else "-",
        "a_absmax": f"{a.abs().max():.3g}",
        "logit_min": f"{lg.min():.3g}",
        "logit_max": f"{lg.max():.3g}",
        "comp<0.05": f"{(comp < 0.05).float().mean():.3f}",
        "comp>0.95": f"{(comp > 0.95).float().mean():.3f}",
        "g_min": f"{g.min():.3g}" if g is not None else "-",
        "g_max": f"{g.max():.3g}" if g is not None else "-",
        "Wd_absmax": f"{lec.Wd.abs().max():.3g}",
        "Wd_cresta_fila_max": f"{cresta_filas(lec.Wd):.3g}",
        "Wd_col_max/mediana": f"{col.max() / col.median():.3g}",
        "Wu_absmax": f"{lec.Wu.abs().max():.3g}",
        "Wu_cresta_fila_max": f"{cresta_filas(lec.Wu):.3g}",
    })
    escr = None if g is None else sal[:, None, :] * g[:, :, None]
    for v in VARIANTES:
        xn2, z2, lg2, comp2, ent2, g2 = lec.cuenta(h, v)
        Wd, Wu = lec.pesos[v]
        if VARIANTES[v][2]:
            import cuant

            Wd = cuant.desrotar(Wd, HS, lec.sg_d)
            Wu = cuant.desrotar(Wu, RANGO, lec.sg_u)
        f = {
            "lectura": nombre, "variante": v,
            "err_z": f"{rel(z2[:, :RANGO], z[:, :RANGO]):.3e}",
            "err_iny": f"{rel(z2[:, RANGO:], z[:, RANGO:]):.3e}" if lec.inject else "-",
            "comp_max": f"{(comp2 - comp).abs().max():.3e}",
            "comp_medio": f"{(comp2 - comp).abs().mean():.3e}",
            "comp_>0.05": f"{((comp2 - comp).abs() > 0.05).float().mean():.2e}",
            "g_max": f"{(g2 - g).abs().max():.3e}" if g is not None else "-",
            "err_entrada": f"{rel(ent2, ent):.3e}",
            "err_escritura": "-", "err_residuo": "-",
            "err_pesos_down": f"{rel(Wd, lec.Wd):.3e}",
            "err_pesos_up": f"{rel(Wu, lec.Wu):.3e}",
        }
        if g is not None:
            d = sal[:, None, :] * (g2 - g)[:, :, None]
            f["err_escritura"] = f"{float(d.norm() / escr.norm()):.3e}"
            hn = h.reshape(-1, HC, HS) + escr
            f["err_residuo"] = f"{float(d.norm() / hn.norm()):.3e}"
        s, m = sesgos(ent2, ent, comp2, comp, g2, g)
        f.update(s)
        filas.append(f)
        if medias is not None:
            medias[f"{nombre}|{v}"] = m.numpy()
        if v == "bf16":
            ent_bf = ent2
        if v == "w8a8h16":
            err8 = rel(ent2, ent)
    # El control: la entrada bf16 mas ruido de la norma del error de w8a8h16,
    # como lo pone --hc-ruido archivo: (semilla del nombre de la lectura).
    import zlib

    gen = torch.Generator().manual_seed(zlib.crc32(nombre.encode()))
    zr = torch.randn(ent_bf.shape, generator=gen)
    zr = zr / zr.norm(dim=-1, keepdim=True) * ent_bf.norm(dim=-1, keepdim=True)
    ent_r = bf(ent_bf + err8 * zr)
    s, m = sesgos(ent_r, ent)
    f = {k: "-" for k in filas[-1]}
    f.update(lectura=nombre, variante="ruido", err_entrada=f"{rel(ent_r, ent):.3e}",
             **s)
    filas.append(f)
    if medias is not None:
        medias[f"{nombre}|ruido"] = m.numpy()
    fila = {f["variante"]: f for f in filas if f["lectura"] == nombre}
    panel.anotar(
        f"ok {nombre}: entrada bf16 {fila['bf16']['err_entrada']} w8f "
        f"{fila['w8f']['err_entrada']} w8fh {fila['w8fh']['err_entrada']} w4g "
        f"{fila['w4g']['err_entrada']} w8a8h16 {fila['w8a8h16']['err_entrada']}"
    )
    return r


def escribir(ruta, filas):
    if not filas:
        return
    cols = list(filas[0])
    with open(ruta, "w") as f:
        f.write("\t".join(cols) + "\n")
        for x in filas:
            f.write("\t".join(str(x[c]) for c in cols) + "\n")


def todo(panel):
    import capas_q4
    import referencia as ref
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    ids = capas_q4.ids_de_prueba()
    firma = json.loads((BASE32 / "estado.json").read_text())["firma"]
    if firma["dtype"] != "fp32" or firma["ventanas"][:2] != list(ids.shape):
        raise SystemExit("base32 no es de estas ventanas o no esta en fp32")
    modelo = ref.Modelo(DATOS / "q4-bf16", DATOS / "q4-fp8", "cpu", "fp32", EDICION)
    cfg = modelo.cfg
    pref = modelo.P.pref
    w = VENTANA
    sel = slice(0, ids.shape[1], PASO_TOKENS)
    ctx = modelo.contexto(ids[w : w + 1])
    filas, rangos, val, medias = [], [], [], {}
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def gr(nombre, combinar=True):
        with torch.device("meta"):
            m = q4.Qwen4MoeTextGatedResidual(cfg, combinar)
        return modelo._cargar(m, nombre, "", -1)  # la edicion no toca la HC

    h = modelo.embeber(ids[w : w + 1]).float()
    with torch.no_grad():
        for i in range(cfg.num_hidden_layers):
            with torch.device("meta"):
                capa = q4.Qwen4MoeTextDecoderLayer(cfg, i)
            if capa.ple is not None:
                emb = capa.ple.ple_embedding
                emb.ngram_embedding = ref.EmbeddingPerezosa(
                    modelo.tabla_ple(i), modelo.dtype
                )
                ple = modelo._cargar(
                    capa.ple, f"{pref}layers.{i}.ple.", ".ngram_embedding.", -1
                )
                h = h + ple(h, ctx["ple_input_ids"], None, conv_mask=None)
            sub = np.load(BASE32 / f"sub_c{i:02d}.npz")
            for lado in ("attn", "mlp"):
                hc = gr(f"{pref}layers.{i}.{lado}_hyper_connection.")
                lec = Lectura(hc)
                out = torch.from_numpy(np.array(sub[lado][w]))
                hs = h[0, sel]
                medir(f"c{i:02d}_{lado}", lec, hs, out[sel], panel, filas, rangos,
                      medias)
                # El paso entero (todos los tokens) para seguir: la cuenta de HF.
                _, _, inyw = hc(h[0])
                h = h + (out[:, None, :] * inyw[:, :, None]).reshape(1, -1, HC * HS)
            guardada = torch.from_numpy(np.array(np.load(
                BASE32 / f"c{i:02d}p0.npy", mmap_mode="r")[w]))
            e = rel(h[0], guardada)
            val.append({"capa": i, "err_rearmado_vs_base32": f"{e:.3e}"})
            panel.anotar(f"{'ok' if e < 1e-4 else 'MAL'} c{i:02d} rearmada contra "
                         f"base32 {e:.2e} ({time.time() - t0:.0f} s)")
            # Seguir desde el guardado: el error del rearmado no se acumula.
            h = guardada[None].float()
            escribir(SALIDA / "lecturas.tsv", filas)
            escribir(SALIDA / "rangos.tsv", rangos)
            escribir(SALIDA / "validacion.tsv", val)
        hc = gr(f"{pref}hyper_connection_mixer.", False)
        medir("final", Lectura(hc), h[0, sel], None, panel, filas, rangos, medias)
    escribir(SALIDA / "lecturas.tsv", filas)
    escribir(SALIDA / "rangos.tsv", rangos)
    np.savez(SALIDA / "sesgo_medias.npz", **medias)
    resumen(filas, panel)
    resumen_sesgo(filas, medias, panel)


def resumen(filas, panel):
    for v in VARIANTES:
        fs = [f for f in filas if f["variante"] == v]
        for c in ("err_entrada", "comp_max", "comp_>0.05", "g_max", "err_escritura",
                  "err_residuo", "err_z", "err_pesos_down", "err_pesos_up"):
            x = np.array([float(f[c]) for f in fs if f[c] != "-"])
            panel.anotar(f"resumen {v:8s} {c:14s} mediana {np.median(x):.2e} "
                         f"max {x.max():.2e} ({len(x)} lecturas)")


def resumen_sesgo(filas, medias, panel):
    """Por variante: medianas de las columnas sesgo_* sobre las 81 lecturas y la
    mediana de |coseno| entre las medias de e de dos lecturas distintas (un sesgo
    con la misma direccion en todas las lecturas da cerca de 1, el ruido ~0)."""
    for v in list(VARIANTES) + ["ruido"]:
        fs = [f for f in filas if f["variante"] == v]
        partes = []
        for c in ("sesgo_media", "sesgo_ganancia", "sesgo_cos", "comp_sesgo",
                  "g_sesgo"):
            x = np.array([float(f[c]) for f in fs if f[c] != "-"])
            partes.append(f"{c} {np.median(x):+.2e} [{x.min():+.1e}, {x.max():+.1e}]"
                          if x.size else f"{c} -")
        m = np.stack([medias[k] for k in medias if k.endswith(f"|{v}")])
        m = m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-30)
        c = np.abs(m @ m.T)[np.triu_indices(len(m), 1)]
        panel.anotar(f"sesgo {v:9s} " + "; ".join(partes)
                     + f"; |cos| entre lecturas mediana {np.median(c):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("que", choices=["todo"])
    ap.add_argument("--fondo", action="store_true", help="correr desprendido y volver")
    ap.parse_args()
    from panel_q4 import Panel, al_fondo

    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # solo CPU: las placas son de otros
    al_fondo(SALIDA / "avance.log")
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    panel = Panel("estudio_hc_int8", SALIDA / "avance.log")
    try:
        todo(panel)
    finally:
        panel.cerrar()


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
