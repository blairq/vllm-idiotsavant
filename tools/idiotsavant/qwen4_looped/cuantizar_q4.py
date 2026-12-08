"""Checkpoint W4 de Qwen4-35B-A3B para el fork (PLAN fase 2), hijo de idiotsavant.py.

    calibrar   pasada de referencia capa por capa sobre --calib (con loop si se da
               --adaptador); deja <trabajo>/capa_NN/hess.pt y la marca CALIBRADA.
    cuantizar  GPTQ de cada capa calibrada, en orden y a medida que aparecen (puede
               correr a la par de calibrar, en otra placa): deja
               <salida>/capa_NN.safetensors y <trabajo>/capa_NN/informe.json (error
               local de la capa y de cada experto) y borra las Hessianas. Con todas
               las capas hechas arma el resto: embedding, PLE (los trozos FP8 de --ple
               tal cual), HC final, lm_head y vision en BF16, indice, config.json
               (qwen4_exp, compressed-tensors y rotacion de entrada) y el tokenizer.
    estado     lo hecho, leyendo solo el disco (--json para scripts).
    ensayo     valida checkpoint, PLE, calibracion, adaptador, cuentas y una capa de
               cada tipo de punta a punta en memoria. No escribe nada; codigo 2 si
               falla.
    completar  trae a --salida los archivos que no son pesos de --servida-de (el
               tokenizer y su codigo remoto: enlaces como enlaces, el resto copiado)
               y valida que no falte ninguno; cuantizar lo hace al final. Sin GPU,
               no toca pesos, indice ni clave.

Con --panel (o --fondo) la primera fila es `codigo` (commit y arbol limpio o no; con
--exigir-limpio un arbol sucio es MAL y no corre).

Todo se retoma: lo hecho queda marcado en disco y se saltea. Cada capa cuantizada
lleva en su marca CUANTIZADA la clave de la corrida (`clave_corrida`: version de esta
herramienta, receta con la rotacion entera, calibracion, edicion y huella del
checkpoint de entrada); al retomar, la capa con otra clave se rehace (si su Hessiana
sigue en disco) y la de la misma se saltea.

    Q=tools/idiotsavant/qwen4_looped/cuantizar_q4.py
    D=../datos
    C="--modelo $D/q4-base --ple $D/q4-fp8 --calib $D/calib.npy --muestras 64"
    C="$C --dtype fp16 --n0 64 --trabajo $D/q4w-rot --salida $D/q4-w4r"
    .venv/bin/python $Q ensayo $C --dispositivo cuda:0 --fondo
    .venv/bin/python $Q calibrar $C --dispositivo cuda:0 --fondo
    .venv/bin/python $Q cuantizar $C --servida-de $D/q4-w4 --dispositivo cuda:1 --fondo
    .venv/bin/python $Q completar --trabajo $D/q4w-rot --salida $D/q4-w4r \
        --servida-de $D/q4-w4 --fondo
    .venv/bin/python $Q estado --trabajo $D/q4w-rot --salida $D/q4-w4r

Pesos W4 g128 en las lineales de GDN, atencion, indexer y expertos (de a uno, 9 tensores
por experto), con la rotacion de entrada plegada: GPTQ sobre W.R con la Hessiana
rotada (R^T H R, sin recalibrar), R por familia de `simular_w4a8.rotaciones_receta`
(ESTUDIO_A8 §3). La rotacion nunca se aplica al peso al servir: el kernel rota la
entrada. Router y shared_expert_gate quedan en su dtype pero como gate.R. PLE,
embedding, lm_head y vision quedan como en el BF16; la HC tambien, salvo --hc w4a8
(apagado: pendiente de G-HC), que la cuantiza rotada. El lm_head va ademas en int4
RTN g128 en `lm_head_int4.safetensors`, con la cuenta de lm_head_int4.py (PN139).
El bloque `residual_rotation` del config.json tiene cada R (bloque, signos en hex).
"""

import argparse
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuant  # noqa: E402
import loop  # noqa: E402
import panel_q4  # noqa: E402
import referencia  # noqa: E402
import simular_w4a8 as sim  # noqa: E402

GB = 1024**3
COPIAR = (
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "merges.txt",
    "vocab.json",
    "special_tokens_map.json",
    "LICENSE",
)
ARQUITECTURA = "Qwen4ExpForConditionalGeneration"
CLAVE_ROTACION = "residual_rotation"
# Entra en la clave de cada capa: subirla rehace lo cuantizado.
VERSION = 2
LM_HEAD = "lm_head_int4.safetensors"
_EXPERTO = re.compile(
    r"mlp\.experts\.(gate_up_proj|down_proj|\d+\.(gate|up|down)_proj\.weight)"
)
NGRAM = ".ngram_embedding."


def esperar(cond, que: str, cada: float) -> None:
    t0, aviso = time.time(), 0.0
    while not cond():
        if time.time() - aviso > 300:
            print(f"  esperando: {que} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            aviso = time.time()
        time.sleep(cada)


def receta(a, nucleo) -> sim.Receta:
    if a.hc == "int8" or a.router != "fp16":
        raise SystemExit(
            "--hc int8 y --router int8 no se guardan: el checkpoint lleva la HC en "
            "BF16 (o W4 con --hc w4a8) y el router en su dtype"
        )
    if a.nucleo:
        ini, fin = (int(v) for v in a.nucleo.split(":"))
        nucleo = (ini, fin)
    try:
        return sim.receta_de(
            a,
            [],
            pesos="w4",
            nucleo=None if nucleo is None else tuple(nucleo),
            n0=a.n0 if a.n0 is not None else 0.0,
        )
    except ValueError as e:
        raise SystemExit(f"receta: {e}") from e


def calib_de(a) -> np.ndarray:
    ids = np.load(a.calib).astype(np.int64)
    if a.muestras:
        ids = ids[: a.muestras]
    if a.largo:
        ids = ids[:, -a.largo :]
    return ids


def leer_plan(trabajo) -> dict | None:
    ruta = pathlib.Path(trabajo) / "plan.json"
    return json.loads(ruta.read_text()) if ruta.exists() else None


def listo(a, i: int) -> bool:
    d = sim.dir_capa(a.trabajo, i)
    salida = pathlib.Path(a.salida) / f"capa_{i:02d}.safetensors"
    return (d / "CUANTIZADA").exists() and salida.exists()


# ------------------------------------------------------------------- calibrar


class GuardarEntradas(referencia.Observador):
    """La entrada del MLP (la del router) y el ruteo de las capas pedidas, en las
    primeras `n` ventanas (incluidas las apartadas): <dir>/cXX_mlp.npy [n, L, H] fp16,
    cXX_indices.npy [n, L, k] int16 y cXX_pesos.npy [n, L, k] fp32. Para probar en
    CPU una capa con sus entradas reales (act-order, n0, escalas)."""

    def __init__(self, dir_, capas, n: int, L: int):
        self.dir, self.capas, self.n, self.L = pathlib.Path(dir_), set(capas), n, L
        self.dir.mkdir(parents=True, exist_ok=True)
        self.mm: dict = {}

    def _mm(self, nombre, dtype, ancho):
        if nombre not in self.mm:
            self.mm[nombre] = np.lib.format.open_memmap(
                self.dir / f"{nombre}.npy", "w+", dtype, (self.n, self.L, ancho))
        return self.mm[nombre]

    def _toca(self, paso):
        return paso.tipo == "capa" and paso.pasada == 0 and paso.capa in self.capas

    def lote(self, paso, s0, s1) -> None:
        self.s0, self.s1 = s0, min(s1, self.n)

    def entrada(self, paso, nombre, x, experto=None):
        toca = experto is None and nombre == "mlp.gate" and self._toca(paso)
        if toca and self.s0 < self.n:
            y = x.detach().reshape(-1, self.L, x.shape[-1])[: self.s1 - self.s0]
            mm = self._mm(f"c{paso.capa:02d}_mlp", np.float16, x.shape[-1])
            mm[self.s0 : self.s1] = y.to(torch.float16).cpu().numpy()

    def ruteo(self, paso, indices, pesos) -> None:
        if self._toca(paso) and self.s0 < self.n:
            k, m = indices.shape[-1], self.s1 - self.s0
            i = indices.reshape(-1, self.L, k)[:m].to(torch.int16).cpu().numpy()
            w = pesos.reshape(-1, self.L, k)[:m].float().cpu().numpy()
            self._mm(f"c{paso.capa:02d}_indices", np.int16, k)[self.s0 : self.s1] = i
            self._mm(f"c{paso.capa:02d}_pesos", np.float32, k)[self.s0 : self.s1] = w

    def fin_paso(self, paso) -> None:
        if self._toca(paso):
            for nombre in [k for k in self.mm if k.startswith(f"c{paso.capa:02d}_")]:
                self.mm.pop(nombre).flush()
                referencia.soltar_paginas(self.dir / f"{nombre}.npy")


class HuellaHessiana(referencia.Observador):
    """Deja capa_NN/hess.sha256 al terminar de calibrar cada capa (nivel 1 de
    determinismo: dos corridas en la misma maquina dan las mismas Hessianas)."""

    def __init__(self, trabajo):
        self.trabajo = trabajo

    def fin_paso(self, paso) -> None:
        if paso.tipo == "capa":
            d = sim.dir_capa(self.trabajo, paso.capa)
            ruta = d / "hess.pt"
            if (d / "CALIBRADA").exists() and ruta.exists():
                h = hashlib.sha256()
                with open(ruta, "rb") as f:
                    for b in iter(lambda: f.read(1 << 24), b""):
                        h.update(b)
                (d / "hess.sha256").write_text(h.hexdigest() + "\n")
                referencia.soltar_paginas(ruta)


class SinHessianas(referencia.Observador):
    """Con --capas-hasta (corrida de medida): borra el hess.pt de cada capa recien
    calibrada (2,4 GB por capa); las pruebas de una capa usan las entradas guardadas.
    Antes deja los tokens de cada experto en tokens_por_experto.json."""

    def __init__(self, trabajo):
        self.trabajo = trabajo

    def fin_paso(self, paso) -> None:
        if paso.tipo == "capa":
            d = sim.dir_capa(self.trabajo, paso.capa)
            ruta = d / "hess.pt"
            if (d / "CALIBRADA").exists() and ruta.exists():
                h = torch.load(ruta, weights_only=False, mmap=True)
                cuentas = {f: v["n"].tolist() for f, v in h.get("moe", {}).items()}
                del h
                sim.escribir_json(d / "tokens_por_experto.json", cuentas)
                ruta.unlink()


class Cronometro(referencia.Observador):
    """Tiempo de pared por paso: de cargar la capa a terminarla (la cuenta) y lo que
    se espero antes por --adelanto; en <trabajo>/tiempos.tsv."""

    def __init__(self, ruta, tipos):
        self.ruta, self.tipos, self.espera = pathlib.Path(ruta), tipos, {}
        if not self.ruta.exists():
            self.ruta.write_text("paso\ttipo\tcuenta_s\tespera_s\n")

    def al_cargar(self, paso, modulo) -> None:
        self.t0 = time.time()

    def fin_paso(self, paso) -> None:
        if paso.tipo != "capa":
            return
        dt, w = time.time() - self.t0, self.espera.pop(paso.capa, 0.0)
        with self.ruta.open("a") as f:
            f.write(f"{paso.nombre}\t{self.tipos[paso.capa]}\t{dt:.1f}\t{w:.1f}\n")
        print(f"[tiempo] {paso.nombre} cuenta {dt:.1f} s, espera {w:.1f} s", flush=True)


def calibrar(a, obs=()) -> None:
    trabajo = pathlib.Path(a.trabajo)
    trabajo.mkdir(parents=True, exist_ok=True)
    det = referencia.determinismo(a.dispositivo, a.hilos)
    modelo = referencia.modelo_de(a)
    ids = calib_de(a)
    pasos, extra, etiqueta = loop.preparar(a, modelo)
    hasta = getattr(a, "capas_hasta", 0)
    if hasta:
        pasos = [p for p in pasos if p.tipo != "capa" or p.capa < hasta]
    r = receta(a, sim.nucleo_de(pasos))
    plan = {
        "capas": modelo.cfg.num_hidden_layers,
        "tipos": list(modelo.cfg.layer_types),
        "modelo": str(a.modelo),
        "etiqueta": etiqueta,
        "nucleo": list(sim.nucleo_de(pasos) or []) or None,
        "calib": hashlib.sha256(ids.tobytes()).hexdigest(),
        "apartar": a.apartar,
        "hess_pasadas": r.hess_pasadas,
        "hc": r.hc == "w4a8",
        "determinismo": det,
    }
    if hasta:
        plan["capas_hasta"] = hasta
    if modelo.edicion is not None:
        plan["edicion"] = modelo.edicion.sha256
    previo = leer_plan(trabajo)
    if previo is not None and previo != plan:
        raise SystemExit(f"{trabajo}/plan.json es de otra calibracion: otro --trabajo")
    sim.escribir_json(trabajo / "plan.json", plan)
    (trabajo / "ERROR_CALIBRAR").unlink(missing_ok=True)

    def pendientes(i):
        return sum(1 for j in range(i) if not listo(a, j))

    crono = Cronometro(trabajo / "tiempos.tsv", list(modelo.cfg.layer_types))

    def antes(i):
        t0 = time.time()
        esperar(
            lambda: pendientes(i) <= a.adelanto,
            f"capa {i}: la cuantizacion va {a.adelanto}+ capas atras",
            a.cada,
        )
        crono.espera[i] = crono.espera.get(i, 0.0) + time.time() - t0

    extra_obs = [crono, HuellaHessiana(trabajo)]
    if hasta and not a.conservar_hessianas:
        extra_obs.append(SinHessianas(trabajo))
    if getattr(a, "guardar_entradas", ""):
        capas_e, n_e = a.guardar_entradas.split(":")
        capas_e = [int(c) for c in capas_e.split(",")]
        extra_obs.append(GuardarEntradas(trabajo / "entradas", capas_e,
                                         min(int(n_e), ids.shape[0]), ids.shape[1]))

    print(f"[calibrar] {ids.shape[0]} x {ids.shape[1]} tokens, {len(pasos)} pasos")
    try:
        sim.calibrar(
            modelo,
            ids,
            pasos,
            extra,
            etiqueta,
            trabajo,
            r,
            a.micro,
            a.apartar,
            None if hasta else antes,
            [*obs, *extra_obs, sim.Avance(getattr(a, "_panel", None), "calibrar")],
        )
    except BaseException as e:
        sim.marca(trabajo, "ERROR_CALIBRAR", f"{type(e).__name__}: {e}")
        raise
    sim.marca(trabajo, "CALIBRACION_TERMINADA")
    print("[calibrar] listo", flush=True)


# ------------------------------------------------------------------ cuantizar


def resto_capa(modelo, i: int, pl) -> dict:
    """Los tensores de la capa i que no se cuantizan, con su dtype del BF16.

    El router y shared_expert_gate leen la misma entrada rotada que gate_up: se
    guardan como gate.R (rotados en fp32 y vueltos a su dtype).
    """
    P = modelo.P
    base = f"{P.pref}layers.{i}."
    cuantizadas = pl.cuantizadas(modelo.cfg.layer_types[i])
    planas = {n + ".weight" for n in cuantizadas if n not in sim.EXPERTOS}
    out = {}
    for k in P.claves(base):
        rel = k[len(base) :]
        if rel in planas or _EXPERTO.fullmatch(rel) or NGRAM in rel:
            continue
        t = P.get(k)
        if modelo.edicion is not None:
            t = modelo.edicion.aplicar(i, rel, t)
        nombre = rel[: -len(".weight")] if rel.endswith(".weight") else None
        rot = pl.rotacion(nombre) if nombre in sim.ROUTER else None
        if rot is not None:
            t = cuant.rotar(t.float(), *rot).to(t.dtype)
        out[f"{sim.PREF}layers.{i}.{rel}"] = t.contiguous()
    return out


# ------------------------------------------------------------ claves y cache


def _sha(*partes) -> str:
    h = hashlib.sha256()
    for p in partes:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True).encode())
    return h.hexdigest()


def huella_pesos(P) -> str:
    """Huella de un directorio de safetensors sin leer los pesos: config, indice y,
    por archivo usado, nombre, tamano y cabecera (formas, dtypes y desplazamientos).
    Un cambio de contenido que no toque tamano ni cabecera no se ve: para eso esta
    la huella del contenido de cada capa (`fuente_sha256` del informe)."""
    partes = []
    for f in ("config.json", "model.safetensors.index.json"):
        ruta = pathlib.Path(P.d) / f
        partes.append(ruta.read_bytes() if ruta.exists() else b"-")
    for f in sorted(set(P.mapa.values())):
        ruta = pathlib.Path(P.d) / f
        if not ruta.exists():
            partes.append(f"{f}:falta".encode())
            continue
        with ruta.open("rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            partes.append(f"{f}:{ruta.stat().st_size}:".encode() + fh.read(n))
    return _sha(*partes)


def expertos_de(directorio: str, i: int) -> dict:
    """Los tensores de los expertos de la capa ``i`` de un checkpoint de esta
    herramienta (``capa_NN.safetensors``), tal cual están guardados."""
    ruta = pathlib.Path(directorio) / f"capa_{i:02d}.safetensors"
    pref = f"{sim.PREF}layers.{i}.mlp.experts"
    with safe_open(str(ruta), "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys() if k.startswith(pref)}


def sha_tensores(tens: dict) -> str:
    h = hashlib.sha256()
    for k, v in sorted(tens.items()):
        h.update(k.encode())
        t = v.detach().contiguous().cpu()
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def huella_expertos(directorio: str) -> str | None:
    """Huella (nombres, tamaños y cabeceras) de los ``capa_NN`` de los que se toman
    los expertos; None sin ``--reusar-expertos``."""
    if not directorio:
        return None
    partes = []
    for ruta in sorted(pathlib.Path(directorio).glob("capa_*.safetensors")):
        with ruta.open("rb") as fh:
            n = int.from_bytes(fh.read(8), "little")
            partes.append(f"{ruta.name}:{ruta.stat().st_size}:".encode() + fh.read(n))
    return _sha(*partes)


def clave_corrida(modelo, r: sim.Receta, plan: dict, pl,
                  reusar_expertos: str = "") -> dict:
    """Lo que tiene que coincidir para que una capa ya cuantizada sirva."""
    return {
        "expertos_de": huella_expertos(reusar_expertos),
        "version": VERSION,
        "receta": r.clave_pesos(),
        "rotacion": sim.bloque_rotacion(pl),
        "calib": plan["calib"],
        "edicion": plan.get("edicion"),
        "modelo": huella_pesos(modelo.P),
        "ple": huella_pesos(modelo.P_ple) if modelo.P_ple is not modelo.P else None,
    }


def estado_capa(trabajo, salida, i: int, clave: str) -> str:
    """Uno de: "hecha" (marca con esta clave y su archivo), "rehacer" (marca con otra
    clave, o sin archivo) o "pendiente" (sin marca)."""
    marca = sim.dir_capa(trabajo, i) / "CUANTIZADA"
    archivo = pathlib.Path(salida) / f"capa_{i:02d}.safetensors"
    if not marca.exists():
        return "pendiente"
    if marca.read_text().strip() == clave and archivo.exists():
        return "hecha"
    return "rehacer"


def sha_capa(capa) -> str:
    """sha256 de los pesos de la capa como entran a GPTQ (editados, en su dtype)."""
    h = hashlib.sha256()
    for k, v in sorted(capa.state_dict().items()):
        h.update(k.encode())
        t = v.detach().contiguous().cpu()
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def escalas_w4a8(tens: dict) -> dict:
    """Lo que pierden las escalas de cada lineal al pasar a int16 sobre 4096 como
    las deja Marlin W4A8 (`cuant.escalas_w4a8`, un maximo por tensor; los expertos
    de una capa van juntos, como en int_wna16.py:697-701): fraccion de grupos que
    quedan en 0 y error relativo del peso efectivo."""
    out, grupos = {}, {}
    for k in tens:
        if k.endswith(".weight_scale"):
            base = re.sub(r"\.experts\.\d+\.(gate|up)_proj", ".experts.w13", k)
            base = re.sub(r"\.experts\.\d+\.down_proj", ".experts.w2", base)
            grupos.setdefault(base, []).append(k)
    for base, ks in grupos.items():
        S = torch.cat([tens[k].float().reshape(-1) for k in ks])
        if bool((S < 0).any()):
            out[base] = {"negativas": int((S < 0).sum())}
            continue
        s16, f = cuant.escalas_w4a8(S)
        Se = s16.float() * f
        out[base] = {
            "ceros": float((s16 == 0).float().mean()),
            "error_rel": float((Se - S).norm() / S.norm()),
        }
    return out


def cuantizar(a) -> None:
    trabajo, salida = pathlib.Path(a.trabajo), pathlib.Path(a.salida)
    if not a.sin_esperar:
        esperar(lambda: leer_plan(trabajo) is not None, "plan.json de calibrar", a.cada)
    plan = leer_plan(trabajo)
    if plan is None:
        raise SystemExit(f"{trabajo}: falta calibrar")
    if a.n0 is None:
        raise SystemExit("--n0 es obligatorio (sin valor por defecto: barrerlo)")
    salida.mkdir(parents=True, exist_ok=True)
    referencia.determinismo(a.dispositivo, a.hilos)
    modelo = referencia.modelo_de(a)
    if plan.get("edicion") != (modelo.edicion and modelo.edicion.sha256):
        raise SystemExit(f"--edicion distinta de la de calibrar ({plan})")
    r = receta(a, plan["nucleo"])
    if r.hess_pasadas != plan["hess_pasadas"]:
        raise SystemExit(f"--hess-pasadas distinto del de calibrar ({plan})")
    if plan.get("hc", False) != (r.hc == "w4a8"):
        raise SystemExit(f"--hc distinto del de calibrar ({plan})")
    pl = sim.Plan(r, modelo.cfg)
    reusar = getattr(a, "reusar_expertos", "")
    clave_d = clave_corrida(modelo, r, plan, pl, reusar)
    if clave_d["expertos_de"] is None:
        del clave_d["expertos_de"]  # la clave de siempre sin la opción
    clave = _sha(clave_d)
    sim.escribir_json(trabajo / f"clave_{clave[:12]}.json", clave_d)
    panel = getattr(a, "_panel", None)
    for i in range(plan["capas"]):
        d = sim.dir_capa(trabajo, i)
        e = estado_capa(trabajo, salida, i, clave)
        if e == "hecha":
            continue
        if e == "rehacer":
            if not (d / "hess.pt").exists():
                raise SystemExit(
                    f"capa {i}: cuantizada con otra clave y sin Hessiana para rehacerla"
                    f" (borrar {d}/CALIBRADA y volver a calibrar esa capa)"
                )
            print(f"[cuantizar] capa {i:02d}: otra clave, se rehace", flush=True)
            (d / "CUANTIZADA").unlink()
            (salida / f"capa_{i:02d}.safetensors").unlink(missing_ok=True)

        def hay(i=i):
            return sim.calibrada(trabajo, i) or (trabajo / "ERROR_CALIBRAR").exists()

        if a.sin_esperar and not hay():
            print(f"[cuantizar] la capa {i} no esta calibrada: hasta aca", flush=True)
            return
        esperar(hay, f"que se calibre la capa {i}", a.cada)
        if not sim.calibrada(trabajo, i):
            raise SystemExit("[cuantizar] la calibracion fallo (ERROR_CALIBRAR)")
        t0 = time.time()
        sim.pico_placa()
        ac = sim.Acumulador.cargar(d / "hess.pt", modelo.cfg, a.hess_en)
        tipo = modelo.cfg.layer_types[i]
        capa = modelo.capa(i)
        fuente = sha_capa(capa)
        viejos = expertos_de(reusar, i) if reusar else None
        tens, info = sim.cuantizar_capa(capa, i, ac, pl, modelo.dev, a.lote_expertos,
                                        viejos)
        del capa
        if viejos is not None:
            info["expertos_reusados_sha256"] = sha_tensores(viejos)
        info["fuente_sha256"] = fuente
        info["clave"] = clave
        info["escalas_w4a8"] = escalas_w4a8(tens)
        info["escalas"] = ac.escalas()
        if ac.apartada is not None and ac.apartada["x"] is not None:
            info.update(
                sim.error_local(modelo, i, tens, info["escalas"], r, ac.apartada)
            )
        info["tipo"] = tipo
        tens.update(resto_capa(modelo, i, pl))
        cuant.guardar(tens, str(salida / f"capa_{i:02d}.safetensors"))
        if viejos is not None:
            releidos = expertos_de(str(salida), i)
            if sha_tensores(releidos) != info["expertos_reusados_sha256"]:
                raise SystemExit(f"capa {i}: los expertos reusados no quedaron iguales")
        sim.escribir_json(d / "informe.json", info)
        del ac, tens
        sim.soltar(None)
        if not a.conservar_hessianas:
            (d / "hess.pt").unlink(missing_ok=True)
        sim.marca(d, "CUANTIZADA", clave)
        pico = sim.pico_placa()
        e_capa = info.get("error_capa", float("nan"))
        print(
            f"[cuantizar] capa {i:02d} {tipo:17s} error local {e_capa:.4f}  pesos "
            f"{max(info['error_pesos'].values()):.3f}  {time.time() - t0:5.1f}s  "
            f"pico placa {pico:.2f} GiB",
            flush=True,
        )
        if panel is not None:
            peor = max(
                (v.get("error_rel", 0.0) for v in info["escalas_w4a8"].values()),
                default=0.0,
            )
            ok = "ok" if 0 < e_capa < 1 else "MAL"
            panel.anotar(
                f"{ok} capa {i:02d} {tipo}: err local {e_capa:.4f}, pesos max "
                f"{max(info['error_pesos'].values()):.3f}, escalas int16 peor "
                f"{peor:.2e}, {time.time() - t0:.0f} s, pico placa {pico:.2f} GiB"
            )
    armar(a, modelo, pl, plan, clave)
    if a.lm_head_int4:
        lm_head_int4(modelo, pathlib.Path(a.salida), a.dtype_servido, panel)
    completar_y_revisar(salida, a.servida_de, panel)
    sim.marca(trabajo, "CUANTIZACION_TERMINADA", clave)
    if panel is not None:
        # La ultima fila decide el estado en /testspane (que marca como falla una
        # ultima fila con "error", "fallo", "tope"...): una de cierre, sin esas.
        panel.anotar(f"ok cuantizacion terminada: {salida}, clave {clave[:12]}")


def _forma(P, k):
    cab, _ = referencia._cabecera(P.ruta(k))
    return cab[k]["shape"], cab[k]["dtype"]


_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "I64": 8, "I32": 4, "I8": 1}


def resto(modelo) -> list[tuple[str, object, str]]:
    """(nombre de salida, Pesos de donde sale, clave) de lo que no es de las capas."""
    P, Pp = modelo.P, modelo.P_ple
    out = []
    for k in P.mapa:
        if k.startswith("mtp.") or k.startswith(P.pref + "layers."):
            continue
        nombre = sim.PREF + k[len(P.pref) :] if k.startswith(P.pref) else k
        out.append((nombre, P, k))
    for i in range(modelo.cfg.num_hidden_layers):
        base = f"layers.{i}.ple.ple_embedding.ngram_embedding."
        for k in Pp.claves(Pp.pref + base):
            out.append((sim.PREF + k[len(Pp.pref) :], Pp, k))
    return out


def ignorar(modelo, pl) -> list[str]:
    """Las lineales que quedan sin cuantizar (nombres del checkpoint)."""
    cfg, ign = modelo.cfg, []
    for i in range(cfg.num_hidden_layers):
        c = f"{sim.PREF}layers.{i}."
        hc = () if pl.r.hc == "w4a8" else sim.HC
        ign += [c + n for n in hc + sim.ROUTER]
        if i + 1 in cfg.ple_layer_ids:
            ign += [c + "ple.key_proj", c + "ple.value_proj"]
    mezcla = f"{sim.PREF}hyper_connection_mixer."
    ign += [mezcla + "input_mix_weight_down", mezcla + "input_mix_weight_up"]
    for k in modelo.P.mapa:
        if k.startswith("model.visual.") and k.endswith(".weight"):
            forma, _ = _forma(modelo.P, k)
            if len(forma) == 2:
                ign.append(k[: -len(".weight")])
    return ign + ["lm_head"]


def config_salida(modelo, pl) -> dict:
    with open(os.path.join(modelo.dir, "config.json")) as f:
        cfg = json.load(f)
    if "text_config" not in cfg:
        cfg = {"text_config": cfg}
    texto = dict(cfg["text_config"])
    texto["model_type"] = "qwen4_exp_text"
    # transformers 5.26 guarda indexed_attention; el fork solo conoce full_attention.
    if "layer_types" in texto:
        texto["layer_types"] = [
            "full_attention" if t == "indexed_attention" else t
            for t in texto["layer_types"]
        ]
    # La tabla PLE se copia en FP8 con su escala: el fork la carga asi aunque el resto
    # del checkpoint sea compressed-tensors (ple_layer.py mira esta marca).
    capas_ple = [i - 1 for i in texto.get("ple_layer_ids") or []]
    if capas_ple and modelo.tabla_ple(capas_ple[0]).tipo == "F8_E4M3":
        texto["ple_fp8"] = True
    cfg["text_config"] = texto
    cfg["model_type"] = "qwen4_exp"
    cfg["architectures"] = [ARQUITECTURA]
    cfg["quantization_config"] = cuant.config_cuantizacion(ignorar(modelo, pl))
    # Sin familias rotadas no se declara rotacion: el servidor no tiene nada que hacer.
    rot = sim.bloque_rotacion(pl)
    if rot["familias"]:
        cfg[CLAVE_ROTACION] = rot
    return cfg


def armar(a, modelo, pl, plan, clave: str = "") -> None:
    """Resto, indice y config. El indice se escribe al final: es la marca de hecho,
    junto con `clave_q4.txt` (la clave de las capas); con otra clave se rearma."""
    salida = pathlib.Path(a.salida)
    indice = salida / "model.safetensors.index.json"
    marca = salida / "clave_q4.txt"
    if indice.exists():
        if marca.exists() and marca.read_text().strip() == clave:
            return
        indice.unlink()
    trozos, actual, bytes_ = [], [], 0
    for item in resto(modelo):
        forma, dt = _forma(item[1], item[2])
        n = int(np.prod(forma)) * _BYTES.get(dt, 4)
        if actual and bytes_ + n > a.trozo_gb * GB:
            trozos.append(actual)
            actual, bytes_ = [], 0
        actual.append(item)
        bytes_ += n
    if actual:
        trozos.append(actual)
    archivos = [f"capa_{i:02d}.safetensors" for i in range(plan["capas"])]
    for j, trozo in enumerate(trozos):
        nombre = f"resto-{j:05d}-de-{len(trozos):05d}.safetensors"
        archivos.append(nombre)
        if not (salida / nombre).exists():
            t = {n: P.get(k).contiguous() for n, P, k in trozo}
            cuant.guardar(t, str(salida / nombre))
            del t
    mapa, total = {}, 0
    for f in archivos:
        with safe_open(salida / f, "pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                mapa[k] = f
        total += (salida / f).stat().st_size
    cfg = config_salida(modelo, pl)
    sim.escribir_json(salida / "config.json", cfg)
    for f in COPIAR:
        origen = pathlib.Path(modelo.dir) / f
        if origen.exists():
            # Al rearmar, `completar` pudo dejar ahí un enlace a la carpeta servida:
            # copy2 escribiría a través de él (en el original). Se saca el enlace.
            if (salida / f).is_symlink():
                (salida / f).unlink()
            shutil.copy2(origen, salida / f)
    informes = {
        i: json.loads((sim.dir_capa(a.trabajo, i) / "informe.json").read_text())
        for i in range(plan["capas"])
    }
    sim.escribir_json(salida / "informe_q4.json", informes)
    marca.write_text(clave)
    sim.escribir_json(indice, {"metadata": {"total_size": total}, "weight_map": mapa})
    e = [v["error_capa"] for v in informes.values() if "error_capa" in v]
    mediana = float(np.median(e)) if e else float("nan")
    print(
        f"[armar] {salida}: {len(mapa)} tensores, {total / 1e9:.2f} GB, error local "
        f"mediano {mediana:.4f}",
        flush=True,
    )


# ------------------------------------------- archivos del checkpoint servido

# Propios de cada checkpoint: no se traen del servido.
PROPIOS = frozenset(
    {"config.json", "model.safetensors.index.json", "informe_q4.json", "clave_q4.txt"}
)


def no_pesos(d) -> list[str]:
    """Archivos de `d` que no son pesos ni `PROPIOS` (tokenizer, su codigo remoto,
    configs del procesador). Sin directorios ni ocultos; un enlace roto no cuenta."""
    return sorted(
        p.name
        for p in pathlib.Path(d).iterdir()
        if not p.name.startswith(".")
        and not p.name.endswith(".safetensors")
        and p.name not in PROPIOS
        and p.is_file()
    )


def completar(salida, servida) -> list[str]:
    """Trae a `salida` los `no_pesos` de `servida` que le falten: un enlace simbolico
    como enlace al mismo destino resuelto, un archivo copiado. Lo que ya esta no se
    toca. No cambia pesos, indice ni `clave_q4.txt` (la clave no mira estos archivos).
    Devuelve los nombres traidos."""
    salida, servida = pathlib.Path(salida), pathlib.Path(servida)
    traidos = []
    for n in no_pesos(servida):
        origen, destino = servida / n, salida / n
        if os.path.lexists(destino):
            continue
        if origen.is_symlink():
            os.symlink(origen.resolve(), destino)
        else:
            shutil.copy2(origen, destino)
        traidos.append(n)
    return traidos


def faltan(salida, servida) -> list[str]:
    """`no_pesos` de `servida` que `salida` no tiene (o tiene como enlace roto)."""
    return [n for n in no_pesos(servida) if not (pathlib.Path(salida) / n).is_file()]


def completar_y_revisar(salida, servida, panel=None) -> None:
    """`completar` y la fila de validacion; si falta algo, MAL y corta."""
    traidos = completar(salida, servida)
    falta = faltan(salida, servida)
    n = len(no_pesos(servida))
    if falta:
        texto = f"MAL archivos: a {salida} le faltan de {servida}: {' '.join(falta)}"
    else:
        texto = (
            f"ok archivos: los {n} no de pesos de {servida} estan en {salida}"
            f" (traidos ahora: {' '.join(traidos) or 'ninguno'})"
        )
    print(f"[completar] {texto}", flush=True)
    if panel is not None:
        panel.anotar(texto)
    if falta:
        raise SystemExit(f"faltan archivos del checkpoint servido: {' '.join(falta)}")


# -------------------------------------------------------------- lm_head int4


def cuantizar_int4_grupo(w: torch.Tensor, G: int = cuant.G):
    """Copia de `vllm/idiotsavant/lm_head_int4.py::cuantizar_int4_grupo` (PN139, camino
    del 27B: no se importa ni se toca). w [N, K] en el dtype servido ->
    (qweight int32 [K/8, N] GPTQ, escalas [K/G, N] en el dtype de w).

    amax / 7 por grupo con piso 1e-8, q en [-8, 7] + 8, empaquetado a lo largo de K.
    El q sale de la escala en fp32; la escala se guarda en el dtype de w.
    """
    n, k = w.shape
    if k % G:
        raise ValueError(f"K={k} no es multiplo de {G}")
    wf = w.float().reshape(n, k // G, G)
    esc = wf.abs().amax(dim=2).clamp_min(1e-8) / 7.0
    q = (wf / esc.unsqueeze(2)).round_().clamp_(-8, 7).to(torch.int8) + 8
    q = q.reshape(n, k).to(torch.int32)
    qt = q.t().contiguous()
    qp = torch.zeros((k // 8, n), dtype=torch.int32, device=w.device)
    for i in range(8):
        qp |= qt[i::8] << (4 * i)
    return qp, esc.t().contiguous().to(w.dtype)


def clave_lm_head(w: torch.Tensor, dtype: str) -> str:
    t = w.contiguous().cpu()
    return _sha(
        {"version": VERSION, "G": cuant.G, "dtype": dtype, "forma": list(t.shape)},
        t.view(torch.uint8).numpy().tobytes(),
    )


def lm_head_int4(modelo, salida: pathlib.Path, dtype: str, panel=None) -> None:
    """`lm_head_int4.safetensors`: el lm_head en int4 RTN g128 tal como lo arma el
    cargador hoy (PN139), para que el arranque no lo rehaga. Va aparte del indice:
    el checkpoint sigue sirviendose igual con el lm_head.weight BF16. Metadatos:
    `clave` (sha256 del peso fuente en `dtype`, G, version) y la forma; si el archivo
    ya esta con la misma clave, no se rehace. Con TP el cargador cuantiza su trozo de
    filas: la cuenta es por fila, asi que cada trozo es el trozo de esto."""
    from safetensors.torch import save_file

    P = modelo.P
    k = "lm_head.weight"
    if k not in P.mapa:
        k = P.pref + "embed_tokens.weight"
    w = P.get(k).to(referencia.DTYPES[dtype][0])
    clave = clave_lm_head(w, dtype)
    ruta = salida / LM_HEAD
    if ruta.exists():
        with safe_open(ruta, "pt") as f:
            if (f.metadata() or {}).get("clave") == clave:
                print(f"[lm_head] {ruta} ya esta con la misma clave", flush=True)
                return
    qp, esc = cuantizar_int4_grupo(w)
    meta = {"clave": clave, "fuente": k, "G": str(cuant.G), "dtype": dtype}
    meta["forma"] = json.dumps(list(w.shape))
    meta["formato"] = "qweight [K/8, N] int32 GPTQ (q+8, 8 por int32 en K), "
    meta["formato"] += "scales [K/G, N]: la salida de cuantizar_int4_grupo de PN139"
    tmp = str(ruta) + ".tmp"
    save_file({"qweight": qp.contiguous(), "scales": esc.contiguous()}, tmp, meta)
    os.replace(tmp, ruta)
    Wd = (
        cuant.desempaquetar(qp.t().contiguous(), (w.shape[0], w.shape[1])).float()
    ).reshape(w.shape[0], -1, cuant.G) * esc.t().float().unsqueeze(-1)
    err = float((Wd.reshape(w.shape) - w.float()).norm() / w.float().norm())
    print(f"[lm_head] {ruta}: int4 g{cuant.G}, error de peso {err:.4f}", flush=True)
    if panel is not None:
        ok = "ok" if 0 < err < 0.2 else "MAL"
        panel.anotar(f"{ok} lm_head int4: err de peso {err:.4f}")


# --------------------------------------------------------------------- estado


def leer_estado(trabajo, salida) -> dict:
    """Todo lo que se sabe de una corrida, sin escribir nada."""
    trabajo, salida = pathlib.Path(trabajo), pathlib.Path(salida)
    plan = leer_plan(trabajo)
    n = plan["capas"] if plan else len(list(trabajo.glob("capa_*")))
    capas = []
    for i in range(n):
        d = sim.dir_capa(trabajo, i)
        cua = (d / "CUANTIZADA").exists()
        cua = cua and (salida / f"capa_{i:02d}.safetensors").exists()
        info = None
        if (d / "informe.json").exists():
            with contextlib.suppress(ValueError):
                info = json.loads((d / "informe.json").read_text())
        capas.append(
            {
                "capa": i,
                "tipo": plan["tipos"][i] if plan else None,
                "calibrada": (d / "CALIBRADA").exists() or cua,
                "cuantizada": cua,
                "hessianas": (d / "hess.pt").exists(),
                "error_capa": info.get("error_capa") if info else None,
            }
        )
    e = [c["error_capa"] for c in capas if c["error_capa"] is not None]
    marcas = {
        m: (trabajo / m).exists()
        for m in ("CALIBRACION_TERMINADA", "CUANTIZACION_TERMINADA", "ERROR_CALIBRAR")
    }
    marcas["ARMADO"] = (salida / "model.safetensors.index.json").exists()
    return {
        "plan": plan,
        "capas_total": n,
        "calibradas": sum(c["calibrada"] for c in capas),
        "cuantizadas": sum(c["cuantizada"] for c in capas),
        "error_local_mediano": float(np.median(e)) if e else None,
        "marcas": marcas,
        "capas": capas,
    }


def estado(a) -> None:
    e = leer_estado(a.trabajo, a.salida)
    if a.json:
        print(json.dumps(e, indent=1))
        return
    if e["plan"] is None:
        print(f"{a.trabajo}: sin plan.json (no se calibro)")
    print(
        f"capas calibradas {e['calibradas']}/{e['capas_total']}, cuantizadas "
        f"{e['cuantizadas']}/{e['capas_total']}; error local mediano "
        f"{e['error_local_mediano']}"
    )
    print(f"marcas: {[k for k, v in e['marcas'].items() if v]}")
    for c in e["capas"]:
        if c["cuantizada"]:
            print(f"  capa {c['capa']:02d} {c['tipo']}  error {c['error_capa']:.4f}")


# --------------------------------------------------------------------- ensayo


def ensayo(a) -> None:
    """Chequea lo que la corrida va a necesitar sin escribir en disco."""
    torch.set_grad_enabled(False)
    fallas = []

    panel = getattr(a, "_panel", None)

    def chequeo(nombre, fn):
        t0 = time.time()
        try:
            texto = f"{nombre}: {fn()} ({time.time() - t0:.1f}s)"
            print(f"[ensayo] ok    {texto}")
            if panel is not None:
                panel.anotar(f"ok {texto}")
        except Exception as e:  # noqa: BLE001
            fallas.append(nombre)
            texto = f"{nombre}: {type(e).__name__}: {e}"
            print(f"[ensayo] FALLA {texto}", flush=True)
            if panel is not None:
                panel.anotar(f"MAL {texto}")

    modelo = referencia.modelo_de(a)
    cfg = modelo.cfg

    def c_checkpoint():
        P, faltan = modelo.P, []
        for i in range(cfg.num_hidden_layers):
            with torch.device("meta"):
                capa = referencia.q4.Qwen4MoeTextDecoderLayer(cfg, i)
            base = f"{P.pref}layers.{i}."
            disco = {k[len(base) :] for k in P.claves(base)}
            disco = {re.sub(r"experts\.\d+\.", "experts.N.", k) for k in disco}
            for k in capa.state_dict():
                if NGRAM in k:
                    continue
                if ".experts." in k:
                    hoja = k.split(".")[-1]
                    partes = ("gate", "up") if hoja == "gate_up_proj" else ("down",)
                    sueltas = {f"mlp.experts.N.{p}_proj.weight" for p in partes}
                    if k in disco or sueltas <= disco:
                        continue
                if k not in disco:
                    faltan.append(base + k)
        # Con --ple la tabla sale de ahi: sus trozos BF16 no hace falta bajarlos.
        usados = {f for k, f in P.mapa.items() if not (a.ple and NGRAM in k)}
        for f in usados:
            if not os.path.exists(os.path.join(P.d, f)):
                faltan.append(f)
        if faltan:
            raise KeyError(f"{len(faltan)} faltantes, p. ej. {faltan[:4]}")
        return f"{cfg.num_hidden_layers} capas, {len(P.mapa)} tensores"

    def c_ple():
        filas = []
        for i in range(cfg.num_hidden_layers):
            if i + 1 in cfg.ple_layer_ids:
                t = modelo.tabla_ple(i)
                filas.append(f"capa {i}: {t.tipo} {t.filas_total}x{t.dim}")
        return "; ".join(filas) or "sin PLE"

    def c_calib():
        ids = np.load(a.calib, mmap_mode="r")
        if ids.ndim != 2 or ids.dtype.kind not in "iu":
            raise ValueError(f"se espera int [N, L], hay {ids.dtype} {ids.shape}")
        mn, mx = int(ids.min()), int(ids.max())
        if mn < 0 or mx >= cfg.vocab_size:
            raise ValueError(f"tokens en [{mn}, {mx}], vocabulario {cfg.vocab_size}")
        n = a.muestras or ids.shape[0]
        if n <= a.apartar or a.apartar % a.micro:
            raise ValueError(f"{n} ventanas, --apartar {a.apartar}, --micro {a.micro}")
        return f"{ids.shape[0]} x {ids.shape[1]} tokens en [{mn}, {mx}]"

    def c_adaptador():
        pasos, _, etiqueta = loop.preparar(a, modelo)
        r = receta(a, sim.nucleo_de(pasos))
        return f"{len(pasos)} pasos, {etiqueta}, nucleo {r.nucleo}"

    def c_cuentas():
        g = torch.Generator().manual_seed(0)
        W = torch.randn(256, 512, generator=g)
        X = torch.randn(2048, 512, generator=g)
        Q, S = cuant.gptq(W, X.T @ X)
        t = cuant.tensores_lineal("x", Q, S)
        Q2, S2 = cuant.leer_lineal(t, "x")
        Qe = torch.randint(-8, 8, (3, 256, 128), generator=g, dtype=torch.int8)
        Se = torch.rand(3, 256, 1, generator=g).half()
        te = cuant.tensores_expertos("e", Qe, Se, Qe[:, :128], Se[:, :128])
        Qgu, _, Qd, _ = cuant.leer_expertos(te, "e")
        ok = torch.equal(Q, Q2) and torch.equal(S, S2)
        ok = ok and torch.equal(Qgu, Qe) and torch.equal(Qd, Qe[:, :128])
        rot = cuant.error_rotacion(W, X, 512, cuant.signos(512))
        e = float(cuant.error_pesos(W, cuant.decuant(Q, S)))
        if not ok or rot > 1e-12 or not 0.05 < e < 0.25:
            raise ValueError(f"empaquetado {ok}, rotacion {rot:.1e}, int4 {e:.3f}")
        return f"empaquetado exacto, rotacion {rot:.0e}, GPTQ int4 {e:.3f}"

    def c_rotacion():
        pl = sim.Plan(receta(a, None), cfg)
        bloque = sim.bloque_rotacion(pl)
        g = torch.Generator().manual_seed(0)
        peor = 0.0
        for f in bloque["familias"].values():
            b, sg = sim.rotacion_de_familia(f)
            n = f["ancho"] or b
            W = torch.randn(8, n, generator=g, dtype=torch.float64)
            x = torch.randn(16, n, generator=g, dtype=torch.float64)
            peor = max(peor, cuant.error_rotacion(W, x, b, sg))
        if peor > 1e-12:
            raise ValueError(f"rotacion no exacta: {peor:.1e}")
        aviso = sim.aviso_tp(pl.r, cfg)
        fams = {k: v["bloque"] for k, v in bloque["familias"].items()}
        return f"{fams}, exacta ({peor:.0e}); " + (f"AVISO {aviso}" if aviso else "")

    def c_capa(i):
        def f():
            ids = np.load(a.calib, mmap_mode="r")
            ids = np.array(ids[: min(2, len(ids)), -min(256, ids.shape[1]) :])
            pl = sim.Plan(receta(a, None), cfg)
            paso = referencia.Paso(f"c{i:02d}p0", "capa", i, 0, ())
            ac = sim.Acumulador(cfg, modelo.dev)
            cal = sim.Calibrador(cfg, [paso], a.trabajo, pl.r, 0, ids, modelo.dev)
            cal.ac, cal.sumar_ahora = ac, True
            capa = modelo.capa(i)
            asas = referencia.enganchar(capa, paso, [cal])
            x = modelo.embeber(ids)
            capa(x, **modelo.contexto(ids))
            for h in asas:
                h.remove()
            tens, info = sim.cuantizar_capa(capa, i, ac, pl, modelo.dev, 16)
            ap = {"x": x, "ids": ids}
            e = sim.error_local(modelo, i, tens, ac.escalas(), pl.r, ap)
            if not e["error_capa"] < 1:
                raise ValueError(f"error local {e['error_capa']:.3f}: algo esta mal")
            return (
                f"{cfg.layer_types[i]}, {len(tens)} tensores, err local "
                f"{e['error_capa']:.4f} (embedding crudo: solo verifica que cierre)"
            )

        return f

    def c_salida():
        for d in (a.trabajo, a.salida):
            p = pathlib.Path(d).resolve()
            while not p.exists():
                p = p.parent
            if not os.access(p, os.W_OK):
                raise PermissionError(f"{p} no se puede escribir")
        hechas = leer_estado(a.trabajo, a.salida)["cuantizadas"]
        libre = shutil.disk_usage(pathlib.Path(a.salida).resolve().anchor).free / GB
        return f"escribibles; {hechas} capas ya cuantizadas; {libre:.0f} GB libres"

    if a.n0 is None:
        a.n0 = 0.0
    chequeo("checkpoint BF16 completo", c_checkpoint)
    chequeo("tabla PLE", c_ple)
    chequeo("calibracion", c_calib)
    chequeo("adaptador y receta", c_adaptador)
    chequeo("cuentas (GPTQ, empaquetado, rotacion)", c_cuentas)
    chequeo("rotacion del config (R por familia)", c_rotacion)
    tipos = list(cfg.layer_types)
    for t in dict.fromkeys(tipos):
        chequeo(f"capa {tipos.index(t)} ({t}) en memoria", c_capa(tipos.index(t)))
    chequeo("trabajo y salida", c_salida)
    if fallas:
        print(f"[ensayo] {len(fallas)} FALLAS: {fallas}", flush=True)
        raise SystemExit(2)
    print("[ensayo] todo ok", flush=True)


# ------------------------------------------------------------------------ CLI


def argumentos() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "etapa", choices=["calibrar", "cuantizar", "estado", "ensayo", "completar"]
    )
    ap.add_argument(
        "--servida-de",
        default="",
        help="checkpoint que ya sirve (p. ej. q4-w4): la salida trae sus archivos que "
        "no son pesos (tokenizer y su codigo remoto) y se valida contra el",
    )
    ap.add_argument(
        "--exigir-limpio",
        action="store_true",
        help="arbol del fork con cambios sin commitear: MAL y no corre",
    )
    ap.add_argument("--modelo", help="Qwen/Qwen4-35B-A3B (BF16)")
    ap.add_argument("--ple", default="", help="dir con la tabla PLE FP8 oficial")
    ap.add_argument("--edicion", default="", help=referencia.AYUDA_EDICION)
    ap.add_argument("--calib", help=".npy int [N, L] de calibracion")
    ap.add_argument("--trabajo", required=True, help="Hessianas, marcas, informes")
    ap.add_argument("--salida", default="", help="dir del checkpoint")
    ap.add_argument("--adaptador", default="", help="sidecar del loop")
    ap.add_argument("--reusar-expertos", default="",
                    help="checkpoint de esta herramienta del que se copian los "
                         "expertos W4 de cada capa (sin su GPTQ); el resto se "
                         "cuantiza con la calibracion de --trabajo")
    ap.add_argument("--pasadas", type=int, default=0)
    ap.add_argument("--dtype", default="bf16", choices=list(referencia.DTYPES))
    ap.add_argument("--dispositivo", default="cuda")
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--muestras", type=int, default=0)
    ap.add_argument("--largo", type=int, default=0)
    ap.add_argument("--adelanto", type=int, default=3, help="capas sin cuantizar")
    ap.add_argument("--cada", type=float, default=30.0, help="segundos entre miradas")
    ap.add_argument("--sin-esperar", action="store_true", help="no esperar a calibrar")
    ap.add_argument("--conservar-hessianas", action="store_true")
    ap.add_argument("--capas-hasta", type=int, default=0,
                    help="calibrar solo las capas < N, sin esperar a cuantizar y sin "
                    "dejar hess.pt (salvo --conservar-hessianas)")
    ap.add_argument("--guardar-entradas", default="",
                    help="CAPAS:N, p. ej. 21,23:256: entrada del MLP y ruteo de esas "
                    "capas en las primeras N ventanas, en <trabajo>/entradas")
    ap.add_argument("--trozo-gb", type=float, default=4.0, help="tope de cada resto")
    ap.add_argument("--hilos", type=int, default=8,
                    help="hilos de torch en CPU (fijos: mismos bits)")
    ap.add_argument("--json", action="store_true", help="estado en JSON")
    ap.add_argument(
        "--hess-en", default="cpu", help="donde se leen las Hessianas al cuantizar"
    )
    ap.add_argument(
        "--lm-head-int4",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=f"escribir {LM_HEAD} (PN139 precalculado)",
    )
    ap.add_argument(
        "--dtype-servido",
        default="bf16",
        choices=["bf16", "fp16"],
        help="dtype del lm_head al servir (la escala int4 se guarda en ese dtype)",
    )
    ap.add_argument("--fondo", action="store_true", help="en segundo plano")
    ap.add_argument("--panel", action="store_true", help="filas en el registro")
    sim.agregar_receta(ap)
    return ap


def main(argv=None):
    # Con --fondo se relanza desprendido y con panel (COMO_PROBAR.md).
    if argv is None and "--fondo" in sys.argv and "--panel" not in sys.argv:
        sys.argv.append("--panel")
    ap = argumentos()
    a = ap.parse_args(argv)
    if a.etapa == "estado":
        return estado(a)
    import candado_gpu
    registro = candado_gpu.datos() / "t" / "cuantizar" / f"avance_{a.etapa}.log"
    if a.fondo and argv is None:
        if a.etapa == "calibrar" and (a.dispositivo or "").startswith("cuda"):
            import candado_gpu

            candado_gpu.antes_del_fondo()
        panel_q4.al_fondo(registro)
    a._panel = panel_q4.Panel(f"cuantizar-{a.etapa}", registro) if a.panel else None
    try:
        return _main(ap, a)
    except BaseException as e:
        if a._panel is not None:
            a._panel.anotar(f"MAL {type(e).__name__}: {e}")
        raise
    finally:
        if a._panel is not None:
            a._panel.cerrar()


def _main(ap, a):
    sim.revisar_codigo(a._panel, a.exigir_limpio)
    if a.etapa in ("cuantizar", "completar") and not (a.salida and a.servida_de):
        ap.error(f"{a.etapa} pide --salida y --servida-de")
    if a.etapa == "completar":
        return completar_y_revisar(a.salida, a.servida_de, a._panel)
    sim.fijar_placa(a.dispositivo)
    if not a.modelo:
        ap.error("--modelo es obligatorio salvo en estado")
    if a.etapa in ("calibrar", "ensayo") and not a.calib:
        ap.error("--calib es obligatorio")
    if a.etapa in ("cuantizar", "ensayo") and not a.salida:
        ap.error("--salida es obligatorio")
    if a.etapa == "ensayo":
        return ensayo(a)
    if a.etapa == "calibrar" and a.dispositivo.startswith("cuda"):
        import candado_gpu

        nombre = f"cuantizar_q4 calibrar {pathlib.Path(a.trabajo).name}"
        if a._panel is not None:
            candado_gpu.tomar_en_panel(a._panel, nombre)
        else:
            candado_gpu.tomar(nombre)
    if a._panel is not None:
        a._panel.etapa(a.etapa, 90 * 60)
    {"calibrar": calibrar, "cuantizar": cuantizar}[a.etapa](a)


if __name__ == "__main__":
    import panel_q4

    panel_q4.principal(main)
