"""Error int4 de los expertos de UNA capa con sus entradas reales, por variante de GPTQ.

Solo CPU. Lee la entrada del MLP y el ruteo que guardo `cuantizar_q4.py calibrar
--guardar-entradas` (<trabajo>/entradas/cXX_mlp.npy, cXX_indices.npy) y los expertos
de la capa en --modelo (BF16). Las primeras --eval ventanas son de evaluacion y nunca
entran a las Hessianas; las Hessianas salen de las siguientes --calib ventanas.

Por variante cuantiza un subconjunto fijo de expertos (los --flacos con menos tokens
de calibracion y --al-azar elegidos con semilla) y mide sobre las ventanas de
evaluacion, en los tokens que el router manda a cada experto:

  gate_up   ||X dW^T|| / ||X W^T||, sumado sobre expertos
  down      lo mismo con su entrada de referencia (silu(gate) * up sin cuantizar)
  bloque    la salida ruteada del experto con las dos cuantizadas, pesada por el
            router, contra la de referencia

y lo mismo solo en los flacos. Variantes (nombre: rotada, orden, n0, down propia):

  w4         sin rotar, orden de columnas, n0 64            (lo de q4-w4)
  w4_est     ... orden estatico (actorder static)
  w4_n512    ... n0 512;  w4_n2048 ... n0 2048
  w4_propia  ... down de los flacos con su propia entrada sobre --tokens-todos
             tokens (todos, no solo los ruteados) en vez de la comun de la capa
  r_*        lo mismo rotado (gate_up H2048 con signos, down H256 sin signos: la
             receta de q4-w4r)

    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \\
        .venv/bin/python tools/idiotsavant/qwen4_looped/capa_expertos_q4.py \\
        --modelo datos/q4-base --entradas datos/q4w-pre256/entradas --capa 21 \\
        --salida datos/t/capa_expertos/c21.tsv
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cuant  # noqa: E402
import referencia  # noqa: E402

VARIANTES = {
    "w4": (False, "ninguno", 64.0, False),
    "w4_est": (False, "estatico", 64.0, False),
    "w4_n512": (False, "ninguno", 512.0, False),
    "w4_n2048": (False, "ninguno", 2048.0, False),
    "w4_propia": (False, "ninguno", 64.0, True),
}
VARIANTES.update({"r_" + k[3:] if k != "w4" else "r": (True, *v[1:])
                  for k, v in VARIANTES.items()})
BLOQUE_GU, BLOQUE_DOWN = 2048, 256
TROZO = 8192
LOTE = 16


def expertos_de(modelo: str, capa: int):
    P = referencia.Pesos(modelo)
    pref = f"{P.pref}layers.{capa}.mlp.experts."
    gu = P.get(pref + "gate_up_proj", "cpu", torch.float32)  # [E, 2I, H]
    dn = P.get(pref + "down_proj", "cpu", torch.float32)  # [E, H, I]
    referencia.soltar_leidos()
    return gu, dn


def _filas_por_experto(ids: torch.Tensor, E: int):
    """Para cada experto, (filas de token, lugar en el top-k) que le tocan."""
    plano = ids.reshape(-1)
    orden = plano.argsort(stable=True)
    cuenta = torch.bincount(plano, minlength=E).tolist()
    k, out, ini = ids.shape[1], [], 0
    for m in cuenta:
        sel = orden[ini : ini + m]
        out.append((sel // k, sel % k))
        ini += m
    return out


def hessianas(X, ids, gu, dn, elegidos, todos: int):
    """Sumas X^T X por experto elegido (gate_up y down), las de toda la capa (todas
    las fichas para gate_up; la suma de los expertos para down, como la comun de
    hoy) y, para down, la de cada elegido con su propia entrada sobre los primeros
    `todos` tokens."""
    E, H = gu.shape[0], gu.shape[2]
    I_ = dn.shape[2]
    n = torch.zeros(E, dtype=torch.int64)
    Hgu = {e: torch.zeros(H, H, dtype=torch.float64) for e in elegidos}
    Hdn = {e: torch.zeros(I_, I_, dtype=torch.float64) for e in elegidos}
    Hall = torch.zeros(H, H, dtype=torch.float64)
    Hdn_comun = torch.zeros(I_, I_, dtype=torch.float64)
    Hpropia = {e: torch.zeros(I_, I_, dtype=torch.float64) for e in elegidos}
    vistos = 0
    for a in range(0, X.shape[0], TROZO):
        x = torch.from_numpy(np.array(X[a : a + TROZO], np.float32))
        i = torch.from_numpy(np.asarray(ids[a : a + TROZO], np.int64))
        Hall += (x.T @ x).double()
        for e, (filas, _) in enumerate(_filas_por_experto(i, E)):
            n[e] += len(filas)
            if not len(filas):
                continue
            xe = x[filas]
            g, u = (xe @ gu[e].T).chunk(2, -1)
            h = F.silu(g) * u
            Hdn_comun += (h.T @ h).double()
            if e in Hgu:
                Hgu[e] += (xe.T @ xe).double()
                Hdn[e] += (h.T @ h).double()
        if vistos < todos:
            xt = x[: todos - vistos]
            for e in elegidos:
                g, u = (xt @ gu[e].T).chunk(2, -1)
                h = F.silu(g) * u
                Hpropia[e] += (h.T @ h).double()
            vistos += len(xt)
    return n, Hgu, Hdn, Hall, Hdn_comun, Hpropia, vistos


def cuantizar(W, Hs, rotada, bloque, sg, orden):
    """W [e, out, in] fp32 con Hs [e, in, in] -> W cuantizada en la base original."""
    if rotada:
        W = cuant.rotar(W, bloque, sg)
        Hs = cuant.rotar_hessiana(Hs, bloque, sg)
    Q, S = cuant.gptq(W, Hs, orden=orden)
    Wq = cuant.decuant(Q, S)
    return cuant.desrotar(Wq, bloque, sg) if rotada else Wq


def medir(Xe, ide, pe, gu, dn, gq, dq, elegidos):
    """Sumas (num, den) de error de gate_up, down y bloque sobre los tokens de
    evaluacion ruteados a cada elegido."""
    E = gu.shape[0]
    acc = {e: np.zeros(6) for e in elegidos}
    for a in range(0, Xe.shape[0], TROZO):
        x = torch.from_numpy(np.array(Xe[a : a + TROZO], np.float32))
        i = torch.from_numpy(np.asarray(ide[a : a + TROZO], np.int64))
        w = torch.from_numpy(np.array(pe[a : a + TROZO], np.float32))
        for e, (filas, lugar) in enumerate(_filas_por_experto(i, E)):
            if e not in acc or not len(filas):
                continue
            xe = x[filas]
            y = xe @ gu[e].T
            yq = xe @ gq[e].T
            g, u = y.chunk(2, -1)
            h = F.silu(g) * u
            gq_, uq = yq.chunk(2, -1)
            hq = F.silu(gq_) * uq
            o = h @ dn[e].T
            od = h @ dq[e].T
            oq = hq @ dq[e].T
            pw = w[filas, lugar][:, None]
            acc[e] += [((yq - y) ** 2).sum(), (y**2).sum(),
                       ((od - o) ** 2).sum(), (o**2).sum(),
                       (((oq - o) * pw) ** 2).sum(), ((o * pw) ** 2).sum()]
    return acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--entradas", required=True)
    ap.add_argument("--capa", type=int, required=True)
    ap.add_argument("--eval", type=int, default=16, help="ventanas de evaluacion")
    ap.add_argument("--calib", type=int, default=240, help="ventanas de Hessianas")
    ap.add_argument("--flacos", type=int, default=32)
    ap.add_argument("--al-azar", type=int, default=32)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--tokens-todos", type=int, default=65536)
    ap.add_argument("--variantes", nargs="+", default=list(VARIANTES))
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    t0 = time.time()
    d = pathlib.Path(a.entradas)
    Xm = np.load(d / f"c{a.capa:02d}_mlp.npy", mmap_mode="r")
    Im = np.load(d / f"c{a.capa:02d}_indices.npy", mmap_mode="r")
    Pm = np.load(d / f"c{a.capa:02d}_pesos.npy", mmap_mode="r")
    N, L, H = Xm.shape
    k = Im.shape[-1]
    ev, ca = slice(0, a.eval), slice(a.eval, min(N, a.eval + a.calib))
    Xe, ide, pe = (m[ev].reshape(-1, m.shape[-1]) for m in (Xm, Im, Pm))
    Xc, idc = Xm[ca].reshape(-1, H), Im[ca].reshape(-1, k)
    gu, dn = expertos_de(a.modelo, a.capa)
    E = gu.shape[0]
    cuenta = torch.bincount(torch.from_numpy(np.asarray(idc, np.int64)).reshape(-1),
                            minlength=E)
    flacos = cuenta.argsort(stable=True)[: a.flacos].tolist()
    g = torch.Generator().manual_seed(a.semilla)
    resto = [e for e in torch.randperm(E, generator=g).tolist() if e not in flacos]
    elegidos = sorted(flacos + resto[: a.al_azar])
    n, Hgu, Hdn, Hall, Hdn_comun, Hpropia, vistos = hessianas(
        Xc, idc, gu, dn, elegidos, a.tokens_todos)
    T = Xc.shape[0]
    print(f"capa {a.capa}: {T} tokens de calibracion, {Xe.shape[0]} de evaluacion; "
          f"flacos con {[int(n[e]) for e in flacos[:8]]}... tokens; "
          f"{time.time() - t0:.0f} s", flush=True)
    sg = cuant.signos(H)
    filas = []
    for nombre in a.variantes:
        rotada, orden, n0, propia = VARIANTES[nombre]
        t1 = time.time()
        bg, bd = min(BLOQUE_GU, H), min(BLOQUE_DOWN, dn.shape[2])
        gq_d, dq_d = {}, {}
        for j in range(0, len(elegidos), LOTE):  # de a LOTE expertos: memoria acotada
            es = elegidos[j : j + LOTE]
            Hg = torch.stack([cuant.encoger(Hgu[e], n[e], Hall, T, n0) for e in es])
            Hd = torch.stack([
                cuant.encoger(Hdn[e], n[e], *((Hpropia[e], vistos)
                              if propia and e in flacos else (Hdn_comun, int(n.sum()))),
                              n0) for e in es])
            gq = cuantizar(gu[es], Hg.float(), rotada, bg, sg, orden)
            dq = cuantizar(dn[es], Hd.float(), rotada, bd, None, orden)
            del Hg, Hd
            gq_d |= {e: gq[k] for k, e in enumerate(es)}
            dq_d |= {e: dq[k] for k, e in enumerate(es)}
        acc = medir(Xe, ide, pe, gu, dn, gq_d, dq_d, elegidos)
        for grupo, es in (("todos", elegidos), ("flacos", flacos)):
            s = sum(acc[e] for e in es)
            filas.append({"variante": nombre, "grupo": grupo,
                          "gate_up": float(np.sqrt(s[0] / s[1])),
                          "down": float(np.sqrt(s[2] / s[3])),
                          "bloque": float(np.sqrt(s[4] / s[5])),
                          "segundos": round(time.time() - t1, 1)})
        print(*(f"{f['variante']}\t{f['grupo']}\t{f['gate_up']:.5f}\t{f['down']:.5f}"
                f"\t{f['bloque']:.5f}" for f in filas[-2:]), sep="\n", flush=True)
    pathlib.Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    referencia.escribir_tsv(a.salida, ["variante", "grupo", "gate_up", "down",
                                       "bloque", "segundos"], filas)
    print(f"-> {a.salida} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
