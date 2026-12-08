"""Reentrena el borrador DFlash2 del Qwen4 sobre las muestras de captura_dflash2_q4.py
(DECISIONES filas 29 y 49), con la receta del borrador del 27B adaptada.

    lanzar_q4.py herramienta entrenar_dflash2 --tope 36000 --fondo -- \\
        --salida DATOS/t/q4-dflash2-v2-NOMBRE [--borrador DATOS/q4-dflash2] ...
    lanzar_q4.py herramienta entrenar_dflash2 --fondo -- --solo-evaluar \\
        --borrador DIR [--salida DIR]

Receta (genesis-vllm-patches, entrenamiento/dflash2/entrenar.py del 27B): LoRA de
rango 64 (alfa 128) en q/k/v/o/gate/up/down de las 5 capas, todo lo demas congelado
(fc, normas, conv, selector; embedding y lm_head del target); perdida por mascara
``tv * TV + (1 - tv) * CE`` contra el top-16 del target renormalizado; pesos por
posicion uniformes (``--gamma`` > 0: exp(-(j-1)/gamma), la de SpecForge) y, con
``--auf`` (por defecto), cortados despues del primer fallo del top-1; AdamW lr 1e-4
constante, recorte 1,0, lote de 32 anclas.

Lo que cambia con el Qwen4 (y la candidata):
* la referencia del borrador es ``borrador_ref.DFlash2`` (causal, 2048, selector);
* el lm_head es el SERVIDO: int8rg de ``<modelo>-cabeza`` (q * s, entrada rotada por
  H2048 con signos); al entrenar sin el int8 de la entrada (no tiene gradiente), al
  evaluar con el (``cuant.q8``), como SK-42bf + SK-56;
* el embedding es el del checkpoint servido (bf16);
* los taps son ``attn_in_next`` del modelo servido (captura sin DFlash2);
* anclas: las posiciones de la respuesta desde la primera generada (el ancla al
  servir es un token generado); contexto: la ventana del borrador dentro de lo
  guardado.

Filas: ``datos`` (muestras de entrenamiento y apartadas por grupo), ``eval`` antes de
entrenar y cada ``--eval-cada`` pasos (por grupo y en total: AL greedy de la caminata
densa con el selector y con el unario, AL esperado a T=1 con el top-16 del target y
la aceptacion por posicion), ``paso`` (perdida, TV, CE, anclas/s, memoria),
``punto`` (punto de control) y ``modelo`` (los pesos fusionados, cargados de vuelta con
``cargar_borrador`` y evaluados igual que la LoRA). La salida va a una carpeta NUEVA
bajo ``datos/t`` (``q4-dflash2-v2-*``): nunca sobre ``datos/q4-dflash2``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import borrador_ref as R  # noqa: E402
import candado_gpu  # noqa: E402
import cuant  # noqa: E402
import dflash2_datos as D  # noqa: E402

NOMBRES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj")
MIN_LIBRE = 60.0
SEMILLA = 0


def fila(texto: str) -> None:
    print(f"fila {texto}", flush=True)


# ----------------------------------------------------------------- LoRA


class LoRA(nn.Module):
    """W x + escala * B A x, A ~ N/sqrt(in), B = 0 (sale igual que la base)."""

    def __init__(self, base: nn.Linear, r: int, alfa: float) -> None:
        super().__init__()
        self.base = base
        self.escala = alfa / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=dev)
                              / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    @property
    def weight(self) -> torch.Tensor:   # borrador_ref.proyectar lee fc.weight.dtype
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        extra = F.linear(F.linear(x.float(), self.A), self.B) * self.escala
        return self.base(x) + extra.to(x.dtype)

    def fusionado(self) -> torch.Tensor:
        w = self.base.weight.float() + self.escala * (self.B @ self.A)
        return w.to(self.base.weight.dtype)


def poner_lora(m: R.DFlash2, r: int, alfa: float, fc: bool) -> dict[str, LoRA]:
    """Reemplaza las lineales por LoRA; devuelve {nombre del checkpoint: LoRA}."""
    out: dict[str, LoRA] = {}
    for i, capa in enumerate(m.layers):
        for nombre in NOMBRES:
            lo = LoRA(getattr(capa, nombre), r, alfa)
            setattr(capa, nombre, lo)
            grupo = "self_attn" if nombre[0] in "qkvo" else "mlp"
            out[f"layers.{i}.{grupo}.{nombre}.weight"] = lo
    if fc:
        m.fc = LoRA(m.fc, r, alfa)
        out["fc.weight"] = m.fc
    return out


# ----------------------------------------------------------------- lm_head servido


class Cabeza(nn.Module):
    """El lm_head int8rg servido: logits = rotar(x) @ (q * s)^T. Con ``a8``, la
    entrada rotada pasa por int8 por token (sin gradiente: solo al evaluar)."""

    def __init__(self, w: torch.Tensor, bloque: int, sg: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w", w, persistent=False)
        self.register_buffer("sg", sg, persistent=False)
        self.bloque = bloque

    def forward(self, x: torch.Tensor, a8: bool = False) -> torch.Tensor:
        xr = cuant.rotar(x.float(), self.bloque, self.sg)
        if a8:
            xr = cuant.q8(xr, 1, nucleo=True)
        return F.linear(xr.to(self.w.dtype), self.w).float()


def cargar_cabeza(carpeta: pathlib.Path, oculto: int, dev, dtype) -> Cabeza:
    from safetensors import safe_open

    meta = json.loads((carpeta / "lm_head_int8rg.json").read_text())
    if meta.get("variante") != "int8rg" or not meta.get("rotar"):
        raise SystemExit(f"{carpeta}: no es la cabeza int8rg servida ({meta})")
    with safe_open(str(carpeta / "lm_head_int8rg.safetensors"), "pt") as f:
        sl_q, s = f.get_slice("q"), f.get_tensor("s")
        V, H = sl_q.get_shape()
        if H != oculto:
            raise SystemExit(f"cabeza de {H} columnas para un oculto de {oculto}")
        w = torch.empty(V, H, dtype=dtype, device=dev)
        for lo in range(0, V, R.TROZO_VOCAB):
            q = sl_q[lo: lo + R.TROZO_VOCAB].float()
            w[lo: lo + R.TROZO_VOCAB] = (q * s[lo: lo + R.TROZO_VOCAB, None]).to(
                dev, dtype)
    bloque = min(2048, oculto)
    return Cabeza(w, bloque, cuant.signos(bloque).float().to(dev))


def cargar_embed(modelo: pathlib.Path, dev, dtype) -> torch.Tensor:
    archivos = sorted(str(p) for p in modelo.glob("*.safetensors"))
    try:
        ruta, clave = R._buscar_tensor(archivos, "embed_tokens.weight",
                                       "model.language_model.embed_tokens.weight")
    except KeyError:
        ruta, clave = R._buscar_tensor(archivos, "embed_tokens.weight", None)
    return R._leer_matriz(ruta, clave, dev, dtype)


# ----------------------------------------------------------------- lotes


class Muestra:
    """Una muestra en el dispositivo: taps, tokens, top-k y las anclas."""

    def __init__(self, ruta, dev) -> None:
        t, meta = D.leer_muestra(ruta)
        self.meta = meta
        self.grupo = meta["grupo"]
        self.ini = int(meta["inicio"])
        self.taps = t["taps"].to(dev)
        self.tokens = t["tokens"].to(dev)
        self.top_ids = t["top_ids"].to(dev).long()
        self.top_lp = t["top_lp"].to(dev).float()
        self.perdida = t["perdida"].to(dev).bool()
        n = self.tokens.numel()
        self.pos = torch.arange(self.ini, self.ini + n, device=dev)
        # ancla i (relativa): token generado (la fila anterior tambien predice uno de
        # la respuesta) y la fila i predice uno de la respuesta
        ok = self.perdida.clone()
        ok[0] = False
        ok[1:] &= self.perdida[:-1]
        self.anclas = torch.nonzero(ok).flatten()


def bloque_de(mu: Muestra, a: torch.Tensor, K: int, W: int, mask_id: int):
    """Entradas del borrador y etiquetas para las anclas ``a`` (relativas)."""
    dev = a.device
    n = mu.tokens.numel()
    desp = torch.arange(K + 1, device=dev)
    b_pos = mu.pos[a][:, None] + desp
    b_ids = torch.full_like(b_pos, mask_id)
    b_ids[:, 0] = mu.tokens[a]
    idx = a[:, None] - W + torch.arange(W, device=dev)
    idx = idx.masked_fill(idx < 0, -1)
    filas = a[:, None] + torch.arange(K, device=dev)        # fila que predice a+j
    valido = filas < n - 1
    filas = filas.clamp(max=n - 1)
    valido &= mu.perdida[filas]
    return b_ids, b_pos, idx, filas, valido


def objetivo(mu: Muestra, filas: torch.Tensor):
    """(ids [B, K, k], p [B, K, k]) del target, renormalizado al top-k."""
    ids = mu.top_ids[filas]
    p = torch.softmax(mu.top_lp[filas], -1)
    return ids, p


def perdida(logits, ids, p, valido, pesos, tv: float, auf: bool):
    """logits [B, K, V]; ids/p [B, K, k]; valido [B, K]; pesos [K]."""
    logq = torch.log_softmax(logits.float(), -1)
    q_top = logq.gather(-1, ids).exp()
    fuera = (1.0 - q_top.sum(-1)).clamp(min=0)
    TV = 0.5 * ((p - q_top).abs().sum(-1) + fuera)
    CE = -(p * logq.gather(-1, ids)).sum(-1)
    w = valido.float() * pesos[None]
    if auf:
        with torch.no_grad():
            falla = (logits.argmax(-1) != ids[..., 0]) & valido
            antes = torch.cumsum(falla.long(), 1) - falla.long()
            w = w * (antes == 0).float()
    den = w.sum().clamp(min=1.0)
    total = ((tv * TV + (1 - tv) * CE) * w).sum() / den
    return total, (TV * w).sum() / den, (CE * w).sum() / den


# ----------------------------------------------------------------- evaluacion


# Aceptacion esperada con muestreo (rejection sampling con un borrador de camino
# fijo: la del token i es la probabilidad del target PROCESADO en ese token):
# (temperatura, top_p, min_p). top_k 20 no corta: hay 16 guardados. coder y primary
# (DECISIONES 67): the real opencode profiles from perfiles_q4 (the table the
# battery and the capture use); their presence/repetition penalties are NOT applied
# here (they need the counts of the sequence so far: see the proposal in TODO.md).
def _muestreos() -> dict[str, tuple[float, float, float]]:
    import perfiles_q4

    out = {"crudo": (1.0, 1.0, 0.0), "ficha": (1.0, 0.95, 0.0),
           "agente": (0.35, 0.95, 0.0)}
    for n in perfiles_q4.PERFILES_CAPTURA:
        m = perfiles_q4.PERFILES_OPENCODE[n]["muestreo"]
        out[n] = (m["temperature"], m["top_p"], m["min_p"])
    return out


MUESTREOS = _muestreos()


def procesar(lp: torch.Tensor, temperatura: float, top_p: float,
             min_p: float = 0.0) -> torch.Tensor:
    """top-16 crudo [.., k] ordenado -> probabilidades con temperatura, min_p y top_p
    sobre esos k, en el orden de vLLM (aproximacion: la masa fuera del top-16 no
    entra)."""
    q = torch.softmax(lp / temperatura, -1)
    if min_p > 0.0:
        q = q * (q >= min_p * q.max(-1, keepdim=True).values)
        q = q / q.sum(-1, keepdim=True)
    if top_p < 1.0:
        antes = torch.cumsum(q, -1) - q
        q = q * (antes < top_p)
        q = q / q.sum(-1, keepdim=True)
    return q


class Cuenta:
    def __init__(self, K: int) -> None:
        self.K = K
        self.anclas = 0
        self.cad_sel = torch.zeros(K, dtype=torch.float64)
        self.cad_un = torch.zeros(K, dtype=torch.float64)
        self.esp = {n: torch.zeros(K, dtype=torch.float64) for n in MUESTREOS}

    def sumar(self, otra: "Cuenta") -> None:
        self.anclas += otra.anclas
        self.cad_sel += otra.cad_sel
        self.cad_un += otra.cad_un
        for n in self.esp:
            self.esp[n] += otra.esp[n]

    def al(self, x: torch.Tensor) -> float:
        return 1.0 + float(x.sum()) / max(self.anclas, 1)

    def como_dict(self) -> dict:
        return {"anclas": self.anclas, "al_greedy": self.al(self.cad_sel),
                "al_unario": self.al(self.cad_un),
                **{f"al_{n}": self.al(x) for n, x in self.esp.items()},
                "pos_greedy": (self.cad_sel / max(self.anclas, 1)).tolist(),
                **{f"pos_{n}": (x / max(self.anclas, 1)).tolist()
                   for n, x in self.esp.items()}}

    def texto(self) -> str:
        if not self.anclas:
            return "sin anclas"
        pos = ",".join(f"{v / self.anclas:.2f}" for v in self.cad_sel)
        esp = ", ".join(f"{n} {self.al(x):.3f}" for n, x in self.esp.items())
        return (f"AL greedy {self.al(self.cad_sel):.3f} (unario "
                f"{self.al(self.cad_un):.3f}), AL con muestreo {esp}; pos greedy "
                f"{pos}; {self.anclas:,} anclas")


@torch.no_grad()
def evaluar_muestra(m, cabeza, mu: Muestra, K: int, W: int, lote: int,
                    max_anclas: int | None) -> Cuenta:
    """Anclas con las K filas validas; por posicion: cadena de aciertos del camino
    del selector y del unario contra el top-1 del target (greedy), y la aceptacion
    esperada del camino del selector con cada muestreo de ``MUESTREOS`` (producto de
    la probabilidad del target procesado en cada token del camino)."""
    c = Cuenta(K)
    a_todas = mu.anclas
    if max_anclas is not None and a_todas.numel() > max_anclas:
        paso = a_todas.numel() / max_anclas
        a_todas = a_todas[(torch.arange(max_anclas) * paso).long()]
    feat = m.proyectar(mu.taps)
    kv = m.kv_contexto(feat, mu.pos)
    for i in range(0, a_todas.numel(), lote):
        a = a_todas[i: i + lote]
        b_ids, b_pos, idx, filas, valido = bloque_de(mu, a, K, W, m.mask_id)
        enteras = valido.all(1)
        if not enteras.any():
            continue
        a, b_ids, b_pos = a[enteras], b_ids[enteras], b_pos[enteras]
        idx, filas = idx[enteras], filas[enteras]
        h = m(b_ids, b_pos, feat, mu.pos, idx, kv=kv)
        prop = m.proponer(h[:, 1:], b_ids[:, 0])
        ids = mu.top_ids[filas]
        top1 = ids[..., 0]
        sel = (prop.camino == top1).long().cumprod(1)
        un = (prop.cand[..., 0] == top1).long().cumprod(1)
        en_camino = (ids == prop.camino[..., None]).float()
        c.anclas += int(a.numel())
        c.cad_sel += sel.sum(0).double().cpu()
        c.cad_un += un.sum(0).double().cpu()
        for n, (t, top_p, min_p) in MUESTREOS.items():
            p_cam = (en_camino * procesar(mu.top_lp[filas], t, top_p, min_p)).sum(-1)
            c.esp[n] += p_cam.cumprod(1).sum(0).double().cpu()
    return c


def evaluar(m, cabeza, rutas, K, W, lote, max_anclas, dev) -> dict[str, Cuenta]:
    por: dict[str, Cuenta] = {}
    total = Cuenta(K)
    for ruta in rutas:
        mu = Muestra(ruta, dev)
        c = evaluar_muestra(m, cabeza, mu, K, W, lote, max_anclas)
        por.setdefault(mu.grupo, Cuenta(K)).sumar(c)
        total.sumar(c)
    por["total"] = total
    return por


def filas_eval(etiqueta: str, por: dict[str, Cuenta]) -> None:
    for g in sorted(por, key=lambda x: (x == "total", x)):
        fila(f"eval {etiqueta} {g}: {por[g].texto()}")


# ----------------------------------------------------------------- guardar


def guardar_modelo(m, loras: dict[str, LoRA], origen: pathlib.Path,
                   salida: pathlib.Path, tap: str) -> pathlib.Path:
    """model.safetensors con los tensores del original y los fusionados; config con
    ``dflash_config.tap_hc``. Escribe en tmp y renombra."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    salida.mkdir(parents=True, exist_ok=True)
    tensores = {}
    with safe_open(str(origen / "model.safetensors"), "pt") as f:
        meta = f.metadata()
        for k in f.keys():  # noqa: SIM118
            tensores[k] = f.get_tensor(k)
    for k, lo in loras.items():
        if k not in tensores:
            raise KeyError(f"{k} no esta en el borrador de origen")
        w = lo.fusionado().to("cpu", tensores[k].dtype)
        if w.shape != tensores[k].shape:
            raise ValueError(f"{k}: {tuple(w.shape)} contra {tuple(tensores[k].shape)}")
        tensores[k] = w.contiguous()
    tmp = salida / "model.safetensors.tmp"
    save_file(tensores, str(tmp), metadata=meta)
    os.replace(tmp, salida / "model.safetensors")
    cfg = json.loads((origen / "config.json").read_text())
    cfg.setdefault("dflash_config", {})["tap_hc"] = tap
    (salida / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return salida / "model.safetensors"


def libre_gb(ruta: pathlib.Path) -> float:
    return shutil.disk_usage(ruta).free / 1e9


def revisar_salida(salida: pathlib.Path, borrador: pathlib.Path,
                   datos: pathlib.Path) -> None:
    s = salida.resolve()
    if s == (datos / "q4-dflash2").resolve() or s == borrador.resolve():
        raise SystemExit(f"--salida {salida}: no se escribe sobre el borrador")
    if not (s.is_relative_to((datos / "t").resolve())
            and s.name.startswith("q4-dflash2-v2-")):
        raise SystemExit(f"--salida {salida}: tiene que ser datos/t/q4-dflash2-v2-*")


# ----------------------------------------------------------------- principal


def pesos_de(texto: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for par in (texto or "").split(","):
        if par.strip():
            g, v = par.split("=")
            out[g.strip()] = float(v)
    return out


def peso_grupo(grupo: str, pesos: dict[str, float]) -> float:
    """El peso del grupo mas largo que sea prefijo de ``grupo`` (``pensar`` vale para
    ``pensar_funcion``)."""
    mejor, peso = -1, 1.0
    for g, v in pesos.items():
        if grupo.startswith(g) and len(g) > mejor:
            mejor, peso = len(g), v
    return peso


def factor(grupo: str, repetir: dict[str, float]) -> float:
    """``--repetir``: how many times a sample of ``grupo`` goes through each epoch
    (longest prefix wins, like ``--peso``; 1 when no prefix matches)."""
    return peso_grupo(grupo, repetir)


def plan_epoca(entreno: list, grupos: dict, repetir: dict[str, float],
               epoca: int) -> list[tuple[object, float]]:
    """The epoch order as (sample, fraction of its anchors). A factor 2.5 puts the
    sample in twice whole and once with half of its anchors, each pass with its own
    shuffle; factor 0 leaves it out. Fixed seed per epoch: without ``--repetir`` the
    order is the same as before (one whole pass per sample)."""
    orden: list[tuple[object, float]] = []
    for r in entreno:
        f = factor(grupos[r], repetir)
        entera = int(f)
        orden += [(r, 1.0)] * entera
        if f - entera > 1e-9:
            orden.append((r, f - entera))
    random.Random(SEMILLA + epoca).shuffle(orden)
    return orden


def reparto(metas: dict, entreno: list, repetir: dict[str, float]
            ) -> dict[str, tuple[int, float]]:
    """Per group: training tokens with loss (the response, ``fin - prompt``) and the
    same count with ``--repetir`` applied (anchors per epoch)."""
    out: dict[str, tuple[int, float]] = {}
    for r in entreno:
        g = metas[r]["grupo"]
        n = max(0, int(metas[r]["fin"]) - int(metas[r]["prompt"]))
        t, c = out.get(g, (0, 0.0))
        out[g] = (t + n, c + n * factor(g, repetir))
    return out


def filas_reparto(rep: dict[str, tuple[int, float]], repetir: dict[str, float]
                  ) -> None:
    tot = sum(t for t, _ in rep.values()) or 1
    tot_r = sum(c for _, c in rep.values()) or 1
    fila("reparto      training tokens with loss: " + "; ".join(
        f"{g} {t:,} ({100 * t / tot:.1f}%)" for g, (t, _) in sorted(rep.items()))
        + f"; total {tot:,}")
    no_ag = sum(t for g, (t, _) in rep.items() if g != "agente")
    no_ag_r = sum(c for g, (_, c) in rep.items() if g != "agente")
    fila(f"reparto      non-agent (everything but 'agente'): {no_ag:,} "
         f"({100 * no_ag / tot:.1f}%)")
    if repetir:
        fila(f"repetir      factors {repetir}; anchors per epoch: " + "; ".join(
            f"{g} {c:,.0f} ({100 * c / tot_r:.1f}%)"
            for g, (_, c) in sorted(rep.items())) + f"; total {tot_r:,.0f}; "
            f"non-agent {100 * no_ag_r / tot_r:.1f}%")


def principal(a) -> None:
    datos = candado_gpu.datos()
    borrador = pathlib.Path(a.borrador or datos / "q4-dflash2")
    captura = pathlib.Path(a.captura or datos / "t" / "dflash2_captura")
    modelo = pathlib.Path(a.modelo or datos / "q4-w4r368-ple4")
    cabeza_dir = pathlib.Path(a.cabeza or datos / "q4-w4r368-cabeza")
    if not (a.solo_evaluar or a.solo_datos) and not a.salida:
        raise SystemExit("falta --salida datos/t/q4-dflash2-v2-NOMBRE")
    if a.salida:
        d = pathlib.Path(a.datos or datos)
        revisar_salida(pathlib.Path(a.salida),
                       d / "q4-dflash2" if a.solo_evaluar else borrador, d)
    torch.manual_seed(SEMILLA)
    random.seed(SEMILLA)
    dev = torch.device(a.dispositivo or ("cuda" if torch.cuda.is_available()
                                         else "cpu"))
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    rutas = D.listar_muestras(captura)
    if not rutas:
        raise SystemExit(f"no hay muestras en {captura}")
    metas = {r: D.leer_meta(r) for r in rutas}
    entreno = [r for r in rutas if metas[r]["apartado"] != "1"]
    aparte = [r for r in rutas if metas[r]["apartado"] == "1"]
    cuenta: dict[str, list[int]] = {}
    for r in rutas:
        c = cuenta.setdefault(metas[r]["grupo"], [0, 0])
        c[metas[r]["apartado"] == "1"] += 1
    fila("datos        " + "; ".join(f"{g} {v[0]} + {v[1]} apartadas"
                                     for g, v in sorted(cuenta.items())))
    repetir = pesos_de(a.repetir)
    filas_reparto(reparto(metas, entreno, repetir), repetir)
    if a.solo_datos:
        return
    if not aparte:
        raise SystemExit("no hay muestras apartadas: no se puede comparar")

    t0 = time.time()
    m, c, _ = R.cargar_borrador(str(borrador), dtype=dtype, device=str(dev))
    m.embed = cargar_embed(modelo, dev, dtype)
    cabeza = cargar_cabeza(cabeza_dir, c["hidden_size"], dev, dtype)
    m.lm_head = cabeza.w
    m.logits = lambda h: cabeza(h, a8=True)
    K = int(c["dflash_config"]["block_size"]) - 1
    W = max((capa.ventana or a.ventana) for capa in m.layers)
    mem = (f"; GPU {torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB"
           if dev.type == "cuda" else "")
    fila(f"cargado      {borrador.name}, K {K}, ventana {W}, cabeza int8rg de "
         f"{cabeza_dir.name}, embedding de {modelo.name} en {time.time() - t0:.0f} s"
         f"{mem}")

    por = evaluar(m, cabeza, aparte, K, W, a.lote_eval, a.max_anclas_eval, dev)
    filas_eval(f"{borrador.name} paso 0", por)
    if a.solo_evaluar:
        if a.salida:
            pathlib.Path(a.salida).mkdir(parents=True, exist_ok=True)
            (pathlib.Path(a.salida) / f"eval_{borrador.name}.json").write_text(
                json.dumps({g: x.como_dict() for g, x in por.items()}, indent=1))
        return

    salida = pathlib.Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    loras = poner_lora(m, a.rango, a.alfa, a.lora_fc)
    params = [p for lo in loras.values() for p in (lo.A, lo.B)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    pesos_pos = (torch.exp(-torch.arange(K, device=dev) / a.gamma) if a.gamma > 0
                 else torch.ones(K, device=dev))
    pesos_g = pesos_de(a.peso)
    paso, inicio_ep = 0, 0
    punto = salida / "punto.pt"
    if a.retomar and punto.is_file():
        e = torch.load(punto, map_location=dev)
        for k, lo in loras.items():
            lo.A.data.copy_(e["lora"][k]["A"])
            lo.B.data.copy_(e["lora"][k]["B"])
        opt.load_state_dict(e["opt"])
        paso, inicio_ep = e["paso"], e["epoca"]
        fila(f"punto        retomado en el paso {paso} (epoca {inicio_ep})")
    fila(f"lora         rango {a.rango}, alfa {a.alfa}, "
         f"{sum(p.numel() for p in params):,} parametros en {len(loras)} lineales; "
         f"lr {a.lr}, lote {a.lote}, tv {a.tv}, gamma {a.gamma}, auf {a.auf}, "
         f"pesos {pesos_g or '-'}, repetir {repetir or '-'}")

    historia = []
    t_ult, anclas_ult = time.time(), 0
    for epoca in range(inicio_ep, a.epocas):
        grupos = {r: metas[r]["grupo"] for r in entreno}
        for ruta, parte in plan_epoca(entreno, grupos, repetir, epoca):
            mu = Muestra(ruta, dev)
            if not mu.anclas.numel():
                continue
            pg = peso_grupo(mu.grupo, pesos_g)
            feat_fijo = None
            if not a.lora_fc:   # fc congelado: una vez por muestra
                with torch.no_grad():
                    feat_fijo = m.proyectar(mu.taps)
            perm = mu.anclas[torch.randperm(mu.anclas.numel(), device=dev)]
            if parte < 1.0:
                perm = perm[: max(1, round(parte * perm.numel()))]
            for i in range(0, perm.numel(), a.lote):
                anc = perm[i: i + a.lote]
                b_ids, b_pos, idx, filas, valido = bloque_de(mu, anc, K, W, m.mask_id)
                feat = feat_fijo if feat_fijo is not None else m.proyectar(mu.taps)
                kv = m.kv_contexto(feat, mu.pos)
                h = m(b_ids, b_pos, feat, mu.pos, idx, kv=kv)
                logits = cabeza(h[:, 1:])
                ids, p = objetivo(mu, filas)
                tot, tv_, ce_ = perdida(logits, ids, p, valido, pesos_pos, a.tv,
                                        a.auf)
                opt.zero_grad(set_to_none=True)
                (tot * pg).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                paso += 1
                anclas_ult += int(anc.numel())
                if paso % a.fila_cada == 0:
                    dt = time.time() - t_ult
                    gib = (torch.cuda.max_memory_allocated(dev) / 2**30
                           if dev.type == "cuda" else 0)
                    mem = (f", GPU max {gib:.1f}"
                           " GiB" if dev.type == "cuda" else "")
                    fila(f"paso {paso} epoca {epoca}: perdida {float(tot):.4f} (TV "
                         f"{float(tv_):.4f}, CE {float(ce_):.4f}); "
                         f"{anclas_ult / max(dt, 1e-9):.0f} anclas/s{mem}")
                    historia.append({"paso": paso, "perdida": float(tot),
                                     "tv": float(tv_), "ce": float(ce_)})
                    t_ult, anclas_ult = time.time(), 0
                if a.pasos and paso >= a.pasos:
                    break
                if paso % a.eval_cada == 0:
                    filas_eval(f"paso {paso}", evaluar(
                        m, cabeza, aparte, K, W, a.lote_eval, a.max_anclas_eval, dev))
                if paso % a.punto_cada == 0:
                    if libre_gb(salida) < a.min_libre:
                        raise SystemExit(f"disco: {libre_gb(salida):.0f} GB libres, "
                                         f"minimo {a.min_libre:g}")
                    torch.save({"lora": {k: {"A": lo.A.data, "B": lo.B.data}
                                         for k, lo in loras.items()},
                                "opt": opt.state_dict(), "paso": paso,
                                "epoca": epoca}, punto)
                    fila(f"punto        paso {paso} en {punto}")
            if a.pasos and paso >= a.pasos:
                break
        if a.pasos and paso >= a.pasos:
            break

    final = evaluar(m, cabeza, aparte, K, W, a.lote_eval, a.max_anclas_eval, dev)
    filas_eval(f"paso {paso} (final, LoRA)", final)
    if libre_gb(salida) < a.min_libre:
        raise SystemExit(f"disco: {libre_gb(salida):.0f} GB libres, minimo "
                         f"{a.min_libre:g}")
    ruta = guardar_modelo(m, loras, borrador, salida, a.tap)
    m2, _, _ = R.cargar_borrador(str(salida), dtype=dtype, device=str(dev))
    m2.embed, m2.lm_head = m.embed, cabeza.w
    m2.logits = lambda h: cabeza(h, a8=True)
    vuelta = evaluar(m2, cabeza, aparte, K, W, a.lote_eval, a.max_anclas_eval, dev)
    d = abs(vuelta["total"].al(vuelta["total"].cad_sel)
            - final["total"].al(final["total"].cad_sel))
    bien = d <= a.tolerancia
    fila(f"modelo       {'ok ' if bien else 'MAL'} {ruta} cargado de vuelta: AL greedy "
         f"{vuelta['total'].al(vuelta['total'].cad_sel):.3f} contra la LoRA "
         f"{final['total'].al(final['total'].cad_sel):.3f} (dif {d:.3f}, tolerancia "
         f"{a.tolerancia})")
    (salida / "entrenamiento.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()},
        "borrador": str(borrador), "captura": str(captura),
        "muestras": len(entreno), "apartadas": len(aparte), "pasos": paso,
        "historia": historia,
        "eval_final": {g: x.como_dict() for g, x in final.items()},
    }, indent=1))
    if not bien:
        raise SystemExit("el modelo guardado no da lo mismo que la LoRA")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--borrador", help="por defecto datos/q4-dflash2")
    ap.add_argument("--captura", help="por defecto datos/t/dflash2_captura")
    ap.add_argument("--modelo", help="checkpoint servido (embedding)")
    ap.add_argument("--cabeza", help="carpeta int8rg (por defecto <modelo>-cabeza)")
    ap.add_argument("--salida", help="datos/t/q4-dflash2-v2-NOMBRE")
    ap.add_argument("--datos", help=argparse.SUPPRESS)
    ap.add_argument("--solo-evaluar", action="store_true")
    ap.add_argument("--rango", type=int, default=64)
    ap.add_argument("--alfa", type=float, default=128.0)
    ap.add_argument("--lora-fc", action="store_true",
                    help="tambien LoRA en fc (experimento: adaptar a los taps W4A8)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--epocas", type=int, default=1)
    ap.add_argument("--pasos", type=int, default=0, help="tope de pasos (0: sin tope)")
    ap.add_argument("--tv", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=0.0,
                    help="peso exp(-(j-1)/gamma) por posicion; 0: uniforme")
    ap.add_argument("--auf", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--peso", help="peso por grupo, p. ej. agente=2,pensar=1")
    ap.add_argument("--repetir",
                    help="oversample a group's anchors: GROUP=N[,...] (longest "
                    "prefix; 2.5 = two whole passes and half of the anchors once "
                    "more per epoch, reshuffled each epoch with the fixed seed)")
    ap.add_argument("--solo-datos", action="store_true",
                    help="only the data rows (groups, token split, --repetir) and "
                    "exit, without loading the draft")
    ap.add_argument("--ventana", type=int, default=2048)
    ap.add_argument("--eval-cada", type=int, default=2000)
    ap.add_argument("--punto-cada", type=int, default=2000)
    ap.add_argument("--fila-cada", type=int, default=200)
    ap.add_argument("--lote-eval", type=int, default=64)
    ap.add_argument("--max-anclas-eval", type=int, default=400,
                    help="anclas por muestra apartada (repartidas)")
    ap.add_argument("--tap", default="attn_in_next")
    ap.add_argument("--retomar", action="store_true")
    ap.add_argument("--min-libre", type=float, default=MIN_LIBRE)
    ap.add_argument("--tolerancia", type=float, default=0.05)
    ap.add_argument("--dispositivo")
    return ap


def main(argv: list[str] | None = None) -> None:
    principal(parser().parse_args(argv))


if __name__ == "__main__":
    main()
