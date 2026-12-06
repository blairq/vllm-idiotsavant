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

Todo se retoma: lo hecho queda marcado en disco y se saltea.

    Q=tools/idiotsavant/qwen4_looped/cuantizar_q4.py
    python3 $Q ensayo --modelo /datos/q4-bf16 --ple /datos/q4-fp8 \
        --calib calib.npy --trabajo /datos/q4w --salida /datos/q4-w4
    python3 $Q calibrar --modelo ... --ple ... --calib ... --trabajo ...
    python3 $Q cuantizar --modelo ... --ple ... --trabajo ... --salida ... --n0 64
    python3 $Q estado --trabajo /datos/q4w --salida /datos/q4-w4

Pesos W4 g128 en las lineales de GDN, atencion, indexer y expertos (de a uno, 9 tensores
por experto); router, shared_expert_gate, HC, PLE, embedding, lm_head y vision quedan
como en el BF16. Los interruptores de la receta son los de simular_w4a8.py; aca la HC
va en BF16 y el router con entrada fp16 (no hay como servirlos de otro modo).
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
    if a.hc != "bf16" or a.router != "fp16":
        raise SystemExit(
            "--hc y --router: el checkpoint solo lleva HC BF16 y router fp16"
        )
    if a.nucleo:
        ini, fin = (int(v) for v in a.nucleo.split(":"))
        nucleo = (ini, fin)
    sin = set(a.sin_rotar)
    rotar = () if "todas" in sin else tuple(f for f in sim.ROTABLES if f not in sin)
    return sim.Receta(
        pesos="w4",
        a8=not a.sin_a8,
        rotar=rotar,
        indexer=a.indexer,
        core_fp16=a.core_fp16,
        nucleo=None if nucleo is None else tuple(nucleo),
        escala_hc=a.escala_hc,
        kv=a.kv,
        n0=a.n0 if a.n0 is not None else 0.0,
        hess_pasadas=a.hess_pasadas,
    )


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


def calibrar(a, obs=()) -> None:
    trabajo = pathlib.Path(a.trabajo)
    trabajo.mkdir(parents=True, exist_ok=True)
    modelo = referencia.modelo_de(a)
    ids = calib_de(a)
    pasos, extra, etiqueta = loop.preparar(a, modelo)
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
    }
    if modelo.edicion is not None:
        plan["edicion"] = modelo.edicion.sha256
    previo = leer_plan(trabajo)
    if previo is not None and previo != plan:
        raise SystemExit(f"{trabajo}/plan.json es de otra calibracion: otro --trabajo")
    sim.escribir_json(trabajo / "plan.json", plan)
    (trabajo / "ERROR_CALIBRAR").unlink(missing_ok=True)

    def pendientes(i):
        return sum(1 for j in range(i) if not listo(a, j))

    def antes(i):
        esperar(
            lambda: pendientes(i) <= a.adelanto,
            f"capa {i}: la cuantizacion va {a.adelanto}+ capas atras",
            a.cada,
        )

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
            antes,
            obs,
        )
    except BaseException as e:
        sim.marca(trabajo, "ERROR_CALIBRAR", f"{type(e).__name__}: {e}")
        raise
    sim.marca(trabajo, "CALIBRACION_TERMINADA")
    print("[calibrar] listo", flush=True)


# ------------------------------------------------------------------ cuantizar


def resto_capa(modelo, i: int, cuantizadas) -> dict:
    """Los tensores de la capa i que no se cuantizan, con su dtype del BF16."""
    P = modelo.P
    base = f"{P.pref}layers.{i}."
    planas = {n + ".weight" for n in cuantizadas if n not in sim.EXPERTOS}
    out = {}
    for k in P.claves(base):
        rel = k[len(base) :]
        if rel in planas or _EXPERTO.fullmatch(rel) or NGRAM in rel:
            continue
        t = P.get(k)
        if modelo.edicion is not None:
            t = modelo.edicion.aplicar(i, rel, t)
        out[f"{sim.PREF}layers.{i}.{rel}"] = t.contiguous()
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
    modelo = referencia.modelo_de(a)
    if plan.get("edicion") != (modelo.edicion and modelo.edicion.sha256):
        raise SystemExit(f"--edicion distinta de la de calibrar ({plan})")
    r = receta(a, plan["nucleo"])
    if r.hess_pasadas != plan["hess_pasadas"]:
        raise SystemExit(f"--hess-pasadas distinto del de calibrar ({plan})")
    pl = sim.Plan(r, modelo.cfg)
    for i in range(plan["capas"]):
        if listo(a, i):
            continue
        d = sim.dir_capa(trabajo, i)

        def hay(i=i):
            return sim.calibrada(trabajo, i) or (trabajo / "ERROR_CALIBRAR").exists()

        if a.sin_esperar and not hay():
            print(f"[cuantizar] la capa {i} no esta calibrada: hasta aca", flush=True)
            return
        esperar(hay, f"que se calibre la capa {i}", a.cada)
        if not sim.calibrada(trabajo, i):
            raise SystemExit("[cuantizar] la calibracion fallo (ERROR_CALIBRAR)")
        t0 = time.time()
        ac = sim.Acumulador.cargar(d / "hess.pt", modelo.cfg, modelo.dev)
        tipo = modelo.cfg.layer_types[i]
        tens, info = sim.cuantizar_capa(
            modelo.capa(i), i, ac, pl, modelo.dev, a.lote_expertos
        )
        info["escalas"] = ac.escalas()
        if ac.apartada is not None and ac.apartada["x"] is not None:
            info.update(
                sim.error_local(modelo, i, tens, info["escalas"], r, ac.apartada)
            )
        info["tipo"] = tipo
        tens.update(resto_capa(modelo, i, pl.cuantizadas(tipo)))
        cuant.guardar(tens, str(salida / f"capa_{i:02d}.safetensors"))
        sim.escribir_json(d / "informe.json", info)
        del ac, tens
        if not a.conservar_hessianas:
            (d / "hess.pt").unlink(missing_ok=True)
        sim.marca(d, "CUANTIZADA")
        print(
            f"[cuantizar] capa {i:02d} {tipo:17s} error local "
            f"{info.get('error_capa', float('nan')):.4f}  pesos "
            f"{max(info['error_pesos'].values()):.3f}  {time.time() - t0:5.1f}s",
            flush=True,
        )
    armar(a, modelo, pl, plan)
    sim.marca(trabajo, "CUANTIZACION_TERMINADA")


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
        ign += [c + n for n in sim.HC + sim.ROUTER]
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


def bloque_rotacion(pl) -> dict:
    """Lo que el servidor tiene que saber de la rotacion de entrada (ANALISIS 7)."""
    r, rot = pl.r, pl.rot
    entrada = [f for f in sim.SALIDA_HC if f in r.rotar]
    had = {f: rot[f][0] for f in ("o_proj", "out_proj") if f in r.rotar}
    return {
        "modo": "entrada",
        "semilla": cuant.SEMILLA,
        "bloque_entrada": rot["moe"][0],
        "entrada": entrada,
        "had_entrada": had,
        "bloque_down": rot["down_proj"][0] if "down_proj" in r.rotar else 0,
    }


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
    if pl.r.rotar:
        cfg[CLAVE_ROTACION] = bloque_rotacion(pl)
    return cfg



def armar(a, modelo, pl, plan) -> None:
    """Resto, indice y config. El indice se escribe al final: es la marca de hecho."""
    salida = pathlib.Path(a.salida)
    indice = salida / "model.safetensors.index.json"
    if indice.exists():
        return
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
            shutil.copy2(origen, salida / f)
    informes = {
        i: json.loads((sim.dir_capa(a.trabajo, i) / "informe.json").read_text())
        for i in range(plan["capas"])
    }
    sim.escribir_json(salida / "informe_q4.json", informes)
    sim.escribir_json(indice, {"metadata": {"total_size": total}, "weight_map": mapa})
    e = [v["error_capa"] for v in informes.values() if "error_capa" in v]
    mediana = float(np.median(e)) if e else float("nan")
    print(
        f"[armar] {salida}: {len(mapa)} tensores, {total / 1e9:.2f} GB, error local "
        f"mediano {mediana:.4f}",
        flush=True,
    )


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

    def chequeo(nombre, fn):
        t0 = time.time()
        try:
            print(f"[ensayo] ok    {nombre}: {fn()} ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            fallas.append(nombre)
            print(f"[ensayo] FALLA {nombre}: {type(e).__name__}: {e}", flush=True)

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
                f"{cfg.layer_types[i]}, {len(tens)} tensores, error local "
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
    ap.add_argument("etapa", choices=["calibrar", "cuantizar", "estado", "ensayo"])
    ap.add_argument("--modelo", help="Qwen/Qwen4-35B-A3B (BF16)")
    ap.add_argument("--ple", default="", help="dir con la tabla PLE FP8 oficial")
    ap.add_argument("--edicion", default="", help=referencia.AYUDA_EDICION)
    ap.add_argument("--calib", help=".npy int [N, L] de calibracion")
    ap.add_argument("--trabajo", required=True, help="Hessianas, marcas, informes")
    ap.add_argument("--salida", default="", help="dir del checkpoint")
    ap.add_argument("--adaptador", default="", help="sidecar del loop")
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
    ap.add_argument("--trozo-gb", type=float, default=4.0, help="tope de cada resto")
    ap.add_argument("--json", action="store_true", help="estado en JSON")
    sim.agregar_receta(ap)
    return ap


def main(argv=None):
    ap = argumentos()
    a = ap.parse_args(argv)
    if a.etapa == "estado":
        return estado(a)
    if not a.modelo:
        ap.error("--modelo es obligatorio salvo en estado")
    if a.etapa in ("calibrar", "ensayo") and not a.calib:
        ap.error("--calib es obligatorio")
    if a.etapa in ("cuantizar", "ensayo") and not a.salida:
        ap.error("--salida es obligatorio")
    if a.etapa == "ensayo":
        return ensayo(a)
    {"calibrar": calibrar, "cuantizar": cuantizar}[a.etapa](a)


if __name__ == "__main__":
    main()
