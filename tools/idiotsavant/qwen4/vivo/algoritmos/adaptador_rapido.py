"""``adaptador_rapido``: entrena por tramo la capa ``h + (h A) B`` (rango <= 32) sobre
el estado final del borrador, en CPU con torch, con los pasos nuevos.

Datos: filas del grupo vivo, con ``h5``, de pedidos NO apartados (``apartado_pct`` %
por el hash del indice del pedido; nunca se entrena con ellos ni con el grupo de
control ni con el pedido -1). La informacion privilegiada (lo que emitio el modelo)
solo va como respuesta: la entrada es ``h5`` y el token anterior que el modelo
acepto.

Por posicion j valida (j <= n_acept: la fila j del modelo esta condicionada en el
prefijo correcto; la 0 necesita el ancla):

* ``h' = h + (h A) B``; logits del lm_head sobre el vocabulario reducido del lote
  (candidatos registrados, 16 mayores del modelo y emitidos), en float (la rotacion
  y el int8 de la entrada no se emulan al entrenar); top-16 de esos logits; puntajes
  del selector con el token anterior = el emitido (el ancla en j = 0);
  ``q = softmax(s / (T * tau))``; ``p`` = la del modelo (``borrador.objetivo``).
* perdida = distancia de variacion total ``TV(p, q)`` (la aceptacion de un token es
  ``1 - TV``), con peso ``decae^j`` por posicion, ``peso_acierta`` donde el borrador
  vigente acerto y ``peso_erra`` donde erro (mas ``ce_erra`` por la entropia cruzada
  del token del modelo si quedo entre los candidatos), por ``peso_rechazo`` en la
  posicion del primer rechazo (Draft-OPD; VAT).

Contra el sobreajuste, dentro del algoritmo: de los pedidos de entrenamiento se
aparta otro ``validacion_pct`` % (por otro hash) como validacion interna; cada tanda
son hasta ``pasos_por_tanda`` pasos de AdamW (``decaimiento`` de pesos) sobre lotes
de ``lote`` filas del historial reciente, con promedio movil de los pesos (``ema``),
y cada ``evaluar_cada`` pasos la perdida de validacion de los pesos promediados: se
guarda la mejor y la tanda se corta tras ``paciencia`` evaluaciones sin mejorar
(parada temprana). El rango (``rango``, 8 por defecto) se sube a mano solo si la
validacion lo pide.

Cada ``publicar_s``: la mejor version; si su distancia a la vigente (cambio relativo
medio de ``h'`` sobre filas de prueba) pasa ``tope_distancia`` se acerca a la vigente
hasta el tope. Regla: se propone solo si el juez del texto emitido (``texto``) en
las filas de validacion, apareado contra la vigente (sin capa si no hay), da el
limite inferior del IC por encima de ``margen_juez``; si no, se avisa con el motivo
y nada mas. La perdida sustituta sigue para entrenar y para la parada temprana.
Con el conjunto de candidatos fijo (el registrado) la capa solo puede reordenar
esos 16; la ganancia real incluye ademas los candidatos nuevos que trae la capa (en
la sintetica, a alfa 1, +0,49 de los +2,45 del oraculo vienen del conjunto), asi que
el juez con el conjunto fijo se queda corto. La propuesta se escribe en
``<salida>/capas/<tramo>/vNNNNNN.safetensors`` (claves ``A``, ``B``) y se mide en
sombra con el reproductor sobre los apartados, apareada contra sin capa, en cada
alfa de ``gradas`` (los de la escalera del vigia): valor, intervalo y ESS por grada.
Lo publica por ``/vivo/externo`` (origen ``entrenador``): el vigia decide si la
carga y en que grada; el juez final es el grupo de control en vivo.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from vivo import borrador as B
from vivo import leer
from vivo import reproducir as Rp
from vivo.algoritmos import Algoritmo, Historia, apartado
from vivo.estado import (
    NT,
    TRAMOS,
    Estado,
    Orden,
    guardar_capa,
    leer_capa,
    proyectar_norma,
)

K = 16


def rango_max(A: np.ndarray, B_: np.ndarray, r: int):
    """La mejor aproximacion de rango ``r`` de ``A @ B`` (QR de los dos factores y
    SVD del nucleo chico); exacta si el rango ya es <= r."""
    if A.shape[1] <= r:
        return A, B_
    qa, ra = np.linalg.qr(A.astype(np.float64))
    qb, rb = np.linalg.qr(B_.T.astype(np.float64))
    u, s, vt = np.linalg.svd(ra @ rb.T)
    s = np.sqrt(s[:r])
    return ((qa @ u[:, :r]) * s).astype(np.float32), \
        (s[:, None] * (vt[:r] @ qb.T)).astype(np.float32)


def _hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n ** 0.5


def _validacion_por_filas(pedidos, entren, pct: float) -> np.ndarray:
    """Validacion por pedido con ~``pct`` % de las FILAS de ``entren``: los pedidos
    en el orden de su hash (sal "validacion:") se suman hasta llegar a ese numero
    de filas. Con pocos pedidos largos el reparto por hash de pedidos deja la
    validacion en un punado de filas; asi queda balanceada en filas y sigue siendo
    por pedido (todas las filas de un pedido del mismo lado)."""
    import hashlib

    ped = np.asarray(pedidos, np.int64)
    u, cnt = np.unique(ped[entren], return_counts=True)
    if not len(u):
        return np.zeros(len(ped), bool)
    h = np.array([int.from_bytes(hashlib.blake2b(f"validacion:{int(p)}".encode(),
                                                 digest_size=8).digest(), "little")
                  for p in u], np.uint64)
    orden = np.argsort(h, kind="stable")
    meta = pct / 100.0 * cnt.sum()
    cum = np.cumsum(cnt[orden])
    k = int(np.searchsorted(cum, meta)) + 1
    # nunca todos: al menos un pedido queda para entrenar
    k = min(k, max(len(u) - 1, 1))
    return np.isin(ped, u[orden[:k]])


class _Tramo:
    def __init__(self, H: int, r: int, gen: torch.Generator) -> None:
        self.A = torch.nn.Parameter(torch.randn(H, r, generator=gen) / H ** 0.5 * 0.1)
        self.B = torch.nn.Parameter(torch.zeros(r, H))
        self.opt = torch.optim.Adam([self.A, self.B], lr=1e-3)
        self.A_ema = self.A.detach().clone()
        self.B_ema = self.B.detach().clone()
        self.pasos = 0
        self.perdida = float("nan")
        self.version = 0
        self.ultimo_publicado = -np.inf
        self.vigente: tuple[np.ndarray, np.ndarray] | None = None
        self.val = float("nan")
        self.curva: list[tuple[int, float]] = []   # (pasos, validacion)
        self.mejor_A = self.A_ema.numpy().copy()
        self.mejor_B = self.B_ema.numpy().copy()
        # la ultima llevada a la regla de publicar (ya acercada), se publique o no
        self.candidata: tuple[np.ndarray, np.ndarray] | None = None


class AdaptadorRapido(Algoritmo):
    nombre = "adaptador_rapido"
    necesita_h5 = True

    def __init__(self, config, entorno) -> None:
        super().__init__(config, entorno)
        c = self.cfg
        self.rango = int(c.get("rango", 8))
        if not 1 <= self.rango <= 32:
            raise ValueError("adaptador_rapido.rango va de 1 a 32")
        self.lr = float(c.get("lr", 1e-3))
        self.pasos_por_tanda = int(c.get("pasos_por_tanda", 20))
        self.lote = int(c.get("lote", 64))
        self.ema = float(c.get("ema", 0.9))
        self.decae = float(c.get("decae", 0.8))
        self.peso_acierta = float(c.get("peso_acierta", 0.5))
        self.peso_erra = float(c.get("peso_erra", 1.0))
        self.ce_erra = float(c.get("ce_erra", 0.1))
        # "tv" (sustituta de antes) o "juez": E[L] del juez del texto (regla token a
        # token, cota baja suave de block) con gradiente exacto en log q'(x*)
        self.objetivo = str(c.get("objetivo", "tv"))
        if self.objetivo not in ("tv", "juez"):
            raise ValueError(f"adaptador_rapido: objetivo {self.objetivo!r}: tv o juez")
        self._xt: tuple | None = None
        self.peso_rechazo = float(c.get("peso_rechazo", 1.5))
        self.l2 = float(c.get("l2", 1e-4))
        self.apartado_pct = float(c.get("apartado_pct", 10.0))
        self.publicar_s = float(c.get("publicar_s", 60.0))
        self.tope_distancia = float(c.get("tope_distancia", 0.05))
        self.tope_norma = float(c.get("tope_norma", 0.95))
        # publicar si el juez en validacion da: "ic" el limite inferior del IC95
        # > margen_juez; "media" la diferencia media > margen_juez
        # termino para x* fuera de los 16 (objetivo juez): peso; N mayores por
        # fila con la cabeza completa (vocabulario del lote); filas nuevas por
        # paso a las que se les calcula; se recalcula tras tantas versiones
        self.ce_peso = float(c.get("ce_peso", 0.0))
        self.ce_top = int(c.get("ce_top", 0))
        self.ce_filas = int(c.get("ce_filas", 600))
        self.ce_recalcular = int(c.get("ce_recalcular", 5))
        self._topn: dict = {}
        self._ce_ultimo = float("nan")
        # juez de validacion: "fijo" (vocabulario del entorno) o "completo" (los
        # 16 recalculados con la cabeza entera) en juez_filas filas al azar;
        # sombra: false la saltea (el freno no la usa)
        self.juez_vocab = str(c.get("juez_vocab", "") or "")
        self.juez_filas = int(c.get("juez_filas", 300))
        self.sombra = bool(c.get("sombra", True))
        self.medir_filas = int(c.get("medir_filas", 0))
        self.publicar_si = str(c.get("publicar_si", "ic"))
        if self.publicar_si not in ("ic", "media"):
            raise ValueError(f"adaptador_rapido: publicar_si {self.publicar_si!r}: "
                             "ic o media")
        self.min_filas = int(c.get("min_filas", 200))
        self.min_sombra = int(c.get("min_sombra", 50))
        self.mc = int(c.get("mc", 4))
        self.validacion_pct = float(c.get("validacion_pct", 20.0))
        self.validacion_por_filas = bool(c.get("validacion_por_filas", True))
        self.min_validacion = int(c.get("min_validacion", 50))
        self.evaluar_cada = max(1, int(c.get("evaluar_cada", 10)))
        self.paciencia = int(c.get("paciencia", 3))
        self.mejora_min = float(c.get("mejora_min", 0.002))
        # limite inferior del IC del juez en validacion para proponer
        self.margen_juez = float(c.get("margen_juez", 0.0))
        self.decaimiento = float(c.get("decaimiento", 0.01))
        self.gradas = sorted(float(a) for a in c.get("gradas",
                                                     [0.1, 0.25, 0.5, 1.0]))
        self.hist = Historia(float(c.get("historia_s", 900)),
                             int(c.get("max_filas", 20_000)))
        self.semilla = int(c.get("semilla", entorno.semilla))
        self.gen = torch.Generator().manual_seed(self.semilla)
        self.rng = np.random.default_rng(self.semilla)
        self._t: dict[int, _Tramo] = {}
        self._cache: dict = {}
        self.publicadas: list[dict] = []

    # --- piezas de la cabeza en torch --------------------------------------------
    def _piezas(self):
        if not self._cache:
            cab = self.entorno.cabeza()
            self._cache = {
                "H": _hadamard(cab.H) * torch.from_numpy(cab.sg.astype(
                    np.float32))[:, None],
                "q": cab._qf, "s": cab.s, "wp": cab.wp,
                "pred": cab.pred, "succ": cab.succ,
            }
        return self._cache

    def _tramo(self, t: int) -> _Tramo:
        if t not in self._t:
            cab = self.entorno.cabeza()
            tr = _Tramo(cab.H, self.rango, self.gen)
            tr.opt = torch.optim.AdamW([tr.A, tr.B], lr=self.lr,
                                       weight_decay=self.decaimiento)
            self._t[t] = tr
        return self._t[t]

    def cargar_vigente(self, t: int, archivo) -> None:
        """Arranca el tramo desde una capa guardada (la vigente al reiniciar)."""
        A, B_ = leer_capa(archivo)
        tr = self._tramo(t)
        r = min(A.shape[1], self.rango)
        with torch.no_grad():
            tr.A.zero_()
            tr.B.zero_()
            tr.A[:, :r] = torch.from_numpy(A[:, :r])
            tr.B[:r] = torch.from_numpy(B_[:r])
            tr.A_ema, tr.B_ema = tr.A.detach().clone(), tr.B.detach().clone()
        tr.vigente = (A, B_)

    # --- perdida ----------------------------------------------------------------------
    def perdida(self, tr: _Tramo, v: leer.Lote, filas: np.ndarray, obj: B.Objetivo,
                anclas: np.ndarray, tau: np.ndarray, A=None, B_=None, transf=None):
        """La perdida del objetivo con la capa (A, B), o con ``transf`` (modulo de
        torch h -> h', para las cotas fuera de linea) si se da."""
        pz = self._piezas()
        A = tr.A if A is None else A
        B_ = tr.B if B_ is None else B_
        m = v.meta[filas]
        h = torch.from_numpy(leer.bf16_a_f32(v["h5"][filas]))  # [R, P, H]
        NP = h.shape[1]
        R = len(filas)
        emit = v["emit"][filas].astype(np.int64)
        n_acept = m["n_acept"].astype(np.int64)
        jj = np.arange(NP)[None, :]
        valida = (jj <= n_acept[:, None]) & (jj < m["n_prop"][:, None])
        valida[:, 0] &= anclas >= 0
        if self.objetivo == "juez":
            # el texto emitido desde el ancla (filas siguientes del pedido): x* y
            # log p(x*); vale en todas las posiciones propuestas (h5 por posicion no
            # depende de lo propuesto; el par usa el token anterior de x*)
            xs = self._xt[0][filas]
            lpx = self._xt[1][filas]
            valida = (jj < m["n_prop"][:, None]) & (xs >= 0) & np.isfinite(lpx)
            valida = np.cumprod(valida, 1).astype(bool)
            prev = np.concatenate([anclas[:, None], xs[:, :NP - 1]], 1)
        else:
            prev = np.concatenate([anclas[:, None], emit[:, :NP - 1]], 1)
        valida &= prev >= 0
        if not valida.any():
            return None
        h2 = transf(h) if transf is not None else h + (h @ A) @ B_
        delta = h2 - h
        x = h2 @ pz["H"]
        partes = [v["cand"][filas].reshape(R, -1), v["obj_ids"][filas].reshape(R, -1),
                  emit]
        if self.objetivo == "juez":
            partes.append(xs)
        topn = self._topn_de(v, filas)
        if topn is not None:
            # los N mayores de cada fila con la cabeza completa: lo que puede
            # entrar a los 16 en el servidor esta en el vocabulario del lote
            partes.append(topn.reshape(R, -1))
        extra = np.concatenate([p_.astype(np.int64) for p_ in partes], 1)
        vr = np.unique(extra[extra >= 0])
        vr_t = torch.from_numpy(vr)
        lg = (x @ pz["q"][vr_t].T) * pz["s"][vr_t]          # [R, P, Vr]
        with torch.no_grad():
            idx = torch.topk(lg, K, dim=-1).indices
        unario = torch.gather(lg, -1, idx)
        cand = vr_t[idx]                                    # [R, P, K]
        hid = h2 @ pz["wp"].T                               # [R, P, r]
        prev_t = torch.from_numpy(np.where(prev >= 0, prev, 0))
        pred = pz["pred"][prev_t].to(torch.float32)         # [R, P, r]
        succ = pz["succ"][cand].to(torch.float32)           # [R, P, K, r]
        s = unario + torch.einsum("rjk,rjck->rjc", pred * hid, succ)
        temp = np.where(m["temp"] > 0, m["temp"], 1.0).astype(np.float32)
        div = torch.from_numpy(temp[:, None] * tau[filas])[:, :, None]
        logq = torch.log_softmax(s / div, -1)
        if self.objetivo == "juez":
            fuera = None
            if self.ce_peso > 0:
                # x* en el vocabulario del lote (siempre: xs va en ``extra``)
                pos = np.searchsorted(vr, np.where(xs >= 0, xs, 0))
                pos = np.minimum(pos, len(vr) - 1)
                ok = (vr[pos] == xs) & valida
                lsm = torch.log_softmax(lg, -1)              # [R, P, Vr]
                lx = lsm.gather(-1, torch.from_numpy(pos)[..., None])[..., 0]
                fuera = (lx, torch.from_numpy(ok))
            return self._perdida_juez(logq, cand, xs, lpx, valida, h, A, B_,
                                      delta=delta, fuera=fuera)
        q = logq.exp()
        pid = torch.from_numpy(obj.ids[filas][:, :NP])      # [R, P, K]
        pp = torch.from_numpy(obj.p[filas][:, :NP]).to(torch.float32)
        eq = (cand[..., :, None] == pid[..., None, :]).to(torch.float32)
        p_c = (eq * pp[..., None, :]).sum(-1)               # p en los candidatos
        tv = 0.5 * ((p_c - q).abs().sum(-1) + (1 - p_c.sum(-1)).clamp(min=0))
        borr = v["borr"][filas].astype(np.int64)
        acierta = borr == emit[:, :NP]
        w = (self.decae ** jj) * np.where(acierta, self.peso_acierta, self.peso_erra)
        w = w * np.where(jj == n_acept[:, None], self.peso_rechazo, 1.0)
        w = torch.from_numpy((w * valida).astype(np.float32))
        perd = (w * tv).sum()
        if self.ce_erra:
            obj_tok = torch.from_numpy(emit[:, :NP])
            en = cand == obj_tok[..., None]
            hay = en.any(-1) & torch.from_numpy(~acierta & valida)
            if hay.any():
                ce = -(logq * en).sum(-1)
                perd = perd + self.ce_erra * (ce * hay).sum()
        perd = perd / w.sum().clamp(min=1e-6)
        perd = perd + self.l2 * delta.pow(2).mean()
        return perd

    def _perdida_juez(self, logq, cand, xs, lpx, valida, h, A, B_, delta=None,
                      fuera=None):
        """-E[L] por fila del juez con la regla token a token: G_j = prod_{m<=j}
        min(1, rho_m), rho_m = q'(x*_m) / p(x*_m). El valor es -sum_j G_j (medio por
        fila); el gradiente, el exacto: d sum_j G_j / d log q'_m(x*_m) =
        [rho_m < 1] sum_{j>=m} G_j (pesos sin gradiente). Un x* fuera de los
        candidatos corta la cadena (G = 0 desde ahi) y no da gradiente; con
        ``fuera = (log softmax del logit de la cabeza de x* sobre el vocabulario
        del lote, validez)`` se suma ``ce_peso * G_{j-1} * -log softmax(x*_j)`` en
        esas posiciones (G_{-1} = 1): sube a x* hacia los 16, pesado por la
        probabilidad de llegar a esa posicion."""
        xt = torch.from_numpy(np.where(xs >= 0, xs, -1))
        en = cand == xt[..., None]
        hay = en.any(-1) & torch.from_numpy(valida)
        lqx = torch.where(hay, (logq * en).sum(-1), torch.full_like(logq[..., 0],
                                                                     -1e30))
        lp = torch.from_numpy(np.where(valida, lpx, 0.0).astype(np.float32))
        with torch.no_grad():
            lr = torch.where(hay, lqx - lp, torch.full_like(lp, -1e30))
            a = torch.exp(torch.clamp(lr, max=0.0)) * torch.from_numpy(valida)
            G = torch.cumprod(a, 1)
            cola = torch.flip(torch.cumsum(torch.flip(G, [1]), 1), [1])
            W = cola * (lr < 0) * hay
        R = logq.shape[0]
        sur = (W * torch.where(hay, lqx, torch.zeros_like(lqx))).sum()
        perd = -(G.sum() + sur - sur.detach()) / R
        if fuera is not None:
            lx, ok = fuera
            llega = torch.cat([torch.ones_like(G[:, :1]), G[:, :-1]], 1)
            w = llega * (ok & ~hay)
            self._ce_ultimo = float(w.sum())
            perd = perd + self.ce_peso * -(w * lx).sum() / R
        if delta is None:
            delta = (h @ A) @ B_
        return perd + self.l2 * delta.pow(2).mean()

    # --- entrenamiento ----------------------------------------------------------------
    def perdida_media(self, t: int, lote: leer.Lote, filas: np.ndarray, obj,
                      anclas: np.ndarray, tau: np.ndarray, A, B_,
                      trozo: int = 256) -> float:
        """La perdida de entrenamiento (sin gradiente) con la capa (A, B) en
        ``filas`` (``anclas`` y ``tau`` de todo el lote): para comparar sin capa,
        entrenada y una de referencia."""
        tr = self._tramo(t)
        A = torch.as_tensor(np.asarray(A, np.float32))
        B_ = torch.as_tensor(np.asarray(B_, np.float32))
        tot = n = 0.0
        with torch.no_grad():
            for i in range(0, len(filas), trozo):
                f = filas[i:i + trozo]
                p = self.perdida(tr, lote, f, obj, anclas[f], tau, A, B_)
                if p is not None:
                    tot += float(p) * len(f)
                    n += len(f)
        return tot / n if n else float("nan")

    def _datos(self, v, ctx, t):
        m = v.lote.meta
        ap = apartado(m["pedido"], self.apartado_pct)
        base = (m["tramo"] == t) & ctx.valido & (m["pedido"] >= 0)
        entren = base & (m["grupo"] == 0) & ~ap
        val = entren & (_validacion_por_filas(m["pedido"], entren, self.validacion_pct)
                        if self.validacion_por_filas else
                        apartado(m["pedido"], self.validacion_pct, "validacion:"))
        entren &= ~val
        sombra = base & (m["grupo"] == 0) & ap
        return np.flatnonzero(entren), np.flatnonzero(val), np.flatnonzero(sombra)

    def paso(self, ventana, estado: Estado) -> list:
        self.hist.agregar(ventana)
        v = self.hist.junta()
        if v is None or "h5" not in v.lote.datos:
            return []
        ctx = Rp.Contexto(v.lote, self.entorno.tau_orden, anclas_=v.anclas)
        if self.objetivo == "juez":
            from vivo import texto as Tx

            self._xt = Tx.texto(ctx)[:2]
        if self._topn:
            vivas = set(self._claves(v.lote.meta))
            self._topn = {k: x for k, x in self._topn.items() if k in vivas}
        tau = np.ones((len(v.lote), estado.posiciones), np.float32)
        tau[:] = estado.tau_tramo[v.lote.meta["tramo"].astype(np.int64)]
        ordenes = []
        for t in range(NT):
            entren, valid, sombra = self._datos(v, ctx, t)
            if len(entren) < self.min_filas or len(valid) < self.min_validacion:
                continue
            tr = self._tramo(t)
            t0 = time.time()
            if self.ce_peso > 0 and self.ce_top > 0:
                entren, valid = self._preparar_topn(t, tr, v.lote, entren, valid)
                if len(entren) < self.min_filas or len(valid) < self.min_validacion:
                    ordenes.append(self._externo(t, tr, time.time() - t0, {
                        "publicada": False, "motivo":
                        f"adaptador_rapido {TRAMOS[t]}: juntando los {self.ce_top} "
                        f"mayores de la cabeza completa por fila ({len(entren)} de "
                        f"entrenamiento, {len(valid)} de validacion listas)"}))
                    continue
            self._entrenar(tr, t, v, ctx, entren, valid, tau)
            seg = time.time() - t0
            if ventana.t1 - tr.ultimo_publicado < self.publicar_s:
                ordenes.append(self._externo(t, tr, seg, None))
                continue
            tr.ultimo_publicado = ventana.t1
            ordenes += self._publicar(t, tr, v, ctx, entren, valid, sombra, estado,
                                      tau, seg)
        return ordenes

    @staticmethod
    def _claves(meta) -> list[tuple[int, int]]:
        return list(zip(meta["pedido"].tolist(), meta["paso"].tolist()))

    def _topn_de(self, lote, filas) -> np.ndarray | None:
        """[R, P, N] los N mayores de cada fila (-1 si no se calcularon)."""
        if not (self.ce_peso > 0 and self.ce_top > 0):
            return None
        P = lote["h5"].shape[1]
        out = np.full((len(filas), P, self.ce_top), -1, np.int64)
        for i, k in enumerate(self._claves(lote.meta[filas])):
            x = self._topn.get(k)
            if x is not None:
                out[i] = x[0]
        return out

    def _preparar_topn(self, t, tr: _Tramo, lote, entren, valid):
        """Calcula, con la cabeza servida (``cabeza.Cabeza.logits``: int8 y bf16)
        sobre ``h'`` de la capa vigente (``cabeza.aplicar_capa``, alfa 1), los
        ``ce_top`` mayores de hasta ``ce_filas`` filas que no los tienen (o los
        tienen de hace ``ce_recalcular`` versiones o mas); devuelve las filas de
        entrenamiento y de validacion que ya los tienen."""
        from vivo import cabeza as C

        todas = np.concatenate([entren, valid])
        claves = self._claves(lote.meta[todas])
        falta = [i for i, k in enumerate(claves)
                 if k not in self._topn
                 or tr.version - self._topn[k][1] >= self.ce_recalcular]
        if falta:
            falta = np.asarray(falta)
            if len(falta) > self.ce_filas:
                falta = self.rng.choice(falta, self.ce_filas, replace=False)
            filas = todas[falta]
            h = lote["h5"][filas]
            if tr.vigente is not None:
                h = C.aplicar_capa(h, tr.vigente[0], tr.vigente[1], 1.0)
            cab = self.entorno.cabeza()
            R, P, H = h.shape
            plano = h.reshape(R * P, H)
            ids = []
            for i in range(0, len(plano), 256):
                lg = cab.logits(plano[i:i + 256])
                ids.append(torch.topk(lg, self.ce_top, dim=-1).indices.numpy())
            ids = np.concatenate(ids).reshape(R, P, self.ce_top)
            for i, j in enumerate(falta):
                self._topn[claves[j]] = (ids[i], tr.version)
        tiene = np.array([k in self._topn for k in claves], bool)
        n = len(entren)
        return entren[tiene[:n]], valid[tiene[n:]]

    def _val(self, t, v, ctx, valid, tau, A, B_) -> float:
        return self.perdida_media(t, v.lote, valid, ctx.obj, ctx.anclas, tau, A, B_)

    def _entrenar(self, tr: _Tramo, t, v, ctx, entren, valid, tau) -> None:
        """Una tanda de AdamW (con decaimiento de pesos) con parada temprana: cada
        ``evaluar_cada`` pasos la perdida de validacion (pedidos de entrenamiento
        apartados por otro hash) de los pesos promediados; se queda con la mejor y
        corta tras ``paciencia`` evaluaciones sin mejorar."""
        mejor = (self._val(t, v, ctx, valid, tau, tr.A_ema.numpy(), tr.B_ema.numpy()),
                 tr.A_ema.clone(), tr.B_ema.clone())
        sin_mejora = 0
        for i in range(self.pasos_por_tanda):
            lote = self.rng.choice(entren, min(self.lote, len(entren)), replace=False)
            perd = self.perdida(tr, v.lote, lote, ctx.obj, ctx.anclas[lote], tau)
            if perd is None:
                continue
            tr.opt.zero_grad()
            perd.backward()
            tr.opt.step()
            tr.pasos += 1
            tr.perdida = float(perd.detach())
            with torch.no_grad():
                tr.A_ema.mul_(self.ema).add_(tr.A.detach(), alpha=1 - self.ema)
                tr.B_ema.mul_(self.ema).add_(tr.B.detach(), alpha=1 - self.ema)
            if (i + 1) % self.evaluar_cada and i + 1 < self.pasos_por_tanda:
                continue
            pv = self._val(t, v, ctx, valid, tau, tr.A_ema.numpy(), tr.B_ema.numpy())
            tr.curva.append((tr.pasos, pv))
            if pv < mejor[0]:
                mejor = (pv, tr.A_ema.clone(), tr.B_ema.clone())
                sin_mejora = 0
            else:
                sin_mejora += 1
                if sin_mejora >= self.paciencia:
                    break
        tr.val, tr.mejor_A, tr.mejor_B = mejor[0], mejor[1].numpy(), mejor[2].numpy()

    def _distancia(self, v, filas, A, B_, tr: _Tramo) -> float:
        h = leer.bf16_a_f32(v["h5"][filas]).reshape(-1, v["h5"].shape[-1])
        d = (h @ A) @ B_
        if tr is not None and tr.vigente is not None:
            d = d - (h @ tr.vigente[0]) @ tr.vigente[1]
        return float(np.linalg.norm(d, axis=-1).mean()
                     / max(np.linalg.norm(h, axis=-1).mean(), 1e-9))

    def _publicar(self, t, tr: _Tramo, v, ctx, entren, valid, sombra, estado, tau,
                  seg):
        A, B_ = tr.mejor_A.copy(), tr.mejor_B.copy()
        prueba = self.rng.choice(entren, min(64, len(entren)), replace=False)
        dist = self._distancia(v.lote, prueba, A, B_, tr)
        info = {"distancia_entrenada": dist}
        if dist > self.tope_distancia:
            # vigente + lam * (entrenada - vigente), exacto juntando los rangos
            lam = self.tope_distancia / dist
            if tr.vigente is None:
                B_ = B_ * lam
            else:
                A, B_ = rango_max(np.concatenate([tr.vigente[0], A], 1),
                                  np.concatenate([tr.vigente[1] * (1 - lam),
                                                  B_ * lam], 0), 32)
            info["acercada"] = lam
            dist = self._distancia(v.lote, prueba, A, B_, tr)
        # el servidor rechaza ||A B||_2 > VLLM_Q4_VIVO_TOPE_NORMA (1 por defecto)
        A, B_, n0, n1 = proyectar_norma(A, B_, self.tope_norma)
        info["norma"] = {"entrenada": n0, "publicada": n1, "tope": self.tope_norma}
        if n1 < n0:
            dist = self._distancia(v.lote, prueba, A, B_, tr)
        info["distancia"] = dist
        info["distancia_identidad"] = self._distancia(v.lote, prueba, A, B_, None)
        tr.candidata = (A, B_)
        # regla: se propone solo si el juez del texto emitido, en las filas de
        # validacion (apareado contra la vigente, o sin capa si no hay), da el
        # limite inferior del IC por encima de ``margen_juez``. La perdida queda
        # para la parada temprana (barata) y como dato.
        vig = tr.vigente or (np.zeros_like(A), np.zeros_like(B_))
        val_vig = self._val(t, v, ctx, valid, tau, *vig)
        val_nueva = self._val(t, v, ctx, valid, tau, A, B_)
        fj = valid
        if self.juez_vocab == "completo" and len(valid) > self.juez_filas:
            fj = np.sort(self.rng.choice(valid, self.juez_filas, replace=False))
        juez = self._juez(t, v, ctx, fj, estado, vig, (A, B_),
                          vocab=self.juez_vocab or None)
        juez["vocab"] = self.juez_vocab or self.entorno.vocab
        info["validacion"] = {"vigente": val_vig, "nueva": val_nueva,
                              "filas": int(len(valid)), "juez": juez,
                              "ce_peso_ultimo_lote": self._ce_ultimo}
        if self.medir_filas:
            info["entra_sale"] = self._entra_sale(v, valid, vig, (A, B_))
        cifra = (juez["ic95"][0] if self.publicar_si == "ic" else juez["dif"]) \
            if juez.get("n") else None
        if cifra is None or not cifra > self.margen_juez:
            info["publicada"] = False
            info["motivo"] = (
                f"adaptador_rapido {TRAMOS[t]}: no se propone, el juez en "
                f"validacion da " + (f"{juez['dif']:+.4f} [{juez['ic95'][0]:+.4f}, "
                                     f"{juez['ic95'][1]:+.4f}]" if juez.get("n")
                                     else "sin filas con texto completo")
                + " contra la vigente (hace falta "
                + ("limite inferior" if self.publicar_si == "ic" else "media")
                + " > "
                f"{self.margen_juez:g}); perdida {val_nueva:.4f} contra {val_vig:.4f}")
            self.publicadas.append({"t": v.t1, "tramo": TRAMOS[t], **info})
            return [self._externo(t, tr, seg, info)]
        tr.version += 1
        ruta = (self.entorno.salida / "capas" / TRAMOS[t]
                / f"v{tr.version:06d}.safetensors")
        guardar_capa(ruta, A, B_)
        info.update({"publicada": True, "version": tr.version, "archivo": str(ruta)})
        if not self.sombra:
            info["sombra"] = None
        elif len(sombra) >= self.min_sombra:
            info.update(self._sombra(t, v, ctx, sombra, estado, A, B_))
        else:
            info["sombra"] = None
            info["motivo"] = f"apartados {len(sombra)} < {self.min_sombra}: sin sombra"
        self.publicadas.append({"t": v.t1, "tramo": TRAMOS[t], **info})
        return [self._externo(t, tr, seg, info)]

    def _entra_sale(self, v, valid, vig, nueva) -> dict:
        """En hasta ``medir_filas`` filas de validacion, con la cabeza servida y
        la capa a alfa 1: fraccion de posiciones (con x* y propuestas) donde x*
        entra a los 16 con la nueva y no estaba con la vigente, y al reves."""
        from vivo import cabeza as C

        fs = valid
        if len(fs) > self.medir_filas:
            fs = np.sort(self.rng.choice(fs, self.medir_filas, replace=False))
        xs = self._xt[0][fs] if self._xt is not None else v.lote["emit"][fs]
        P = v.lote["h5"].shape[1]
        xs = xs[:, :P]
        ok = (xs >= 0) & (np.arange(P)[None] < v.lote.meta["n_prop"][fs][:, None])
        cab = self.entorno.cabeza()
        dentro = []
        for A_, B_ in (vig, nueva):
            h = C.aplicar_capa(v.lote["h5"][fs], A_, B_, 1.0)
            R, P_, H = h.shape
            ids, _ = cab.top16(h.reshape(R * P_, H))
            dentro.append((ids.reshape(R, P_, -1) == xs[..., None]).any(-1))
        n = max(int(ok.sum()), 1)
        return {"posiciones": int(ok.sum()),
                "entra": float((dentro[1] & ~dentro[0] & ok).sum() / n),
                "sale": float((~dentro[1] & dentro[0] & ok).sum() / n),
                "dentro_vigente": float((dentro[0] & ok).sum() / n),
                "dentro_nueva": float((dentro[1] & ok).sum() / n)}

    def _juez(self, t, v, ctx, filas, estado, vig, nueva, vocab=None) -> dict:
        """El juez del texto emitido en ``filas``: la capa ``nueva`` contra ``vig``,
        las dos a alfa 1 y con la tau vigente, apareado por fila."""
        ctx.cabeza = self.entorno.cabeza()
        ctx.vocab = vocab or self.entorno.vocab
        # con el vocabulario completo, los 16 se recalculan con la capa (conjunto
        # emulado); con "fijo" la capa solo reordenaria los 16 registrados
        conjunto = ctx.conjunto
        ctx.conjunto = "emulado" if ctx.vocab == "completo" else conjunto
        sel = np.zeros(len(v.lote), bool)
        sel[filas] = True
        sel &= ctx.anclas >= 0
        sumas = []
        try:
            for A_, B_ in (vig, nueva):
                e = Estado(estado.posiciones)
                e.tau_tramo = estado.tau_tramo.copy()
                e.minp_tramo = estado.minp_tramo.copy()
                e.pesos[1 + t] = (A_, B_)
                e.ranura_tramo[t] = 1 + t
                e.alfa_tramo[t] = 1.0
                sumas.append(ctx.suma_texto(e, sel))
        finally:
            ctx.conjunto = conjunto
        return Rp.dif_pareada(sumas[1][sel], sumas[0][sel],
                              v.lote.meta["pedido"][sel])

    def _sombra(self, t, v, ctx, sombra, estado, A, B_) -> dict:
        """La capa contra sin capa en los apartados, en cada grada de alfa: valor
        (con la cota del entorno), intervalo y tamano efectivo de muestra. Con alfa
        chico q' queda cerca de q y la importancia concluye antes."""
        ctx.cabeza = self.entorno.cabeza()
        ctx.vocab = self.entorno.vocab
        sel = np.zeros(len(v.lote), bool)
        sel[sombra] = True
        base = Rp.evaluar_real(ctx)
        e0 = Estado(estado.posiciones)
        e0.tau_tramo = estado.tau_tramo.copy()
        e0.minp_tramo = estado.minp_tramo.copy()
        r0, _ = Rp.evaluar(ctx, e0, self.mc, self.semilla, sel=sel, base=base)
        con = sel & (ctx.anclas >= 0)
        ped = v.lote.meta["pedido"][con]
        k = self.entorno.cota
        imp = k == "importancia"
        gradas, cotas, info1 = {}, {}, None
        for a in self.gradas:
            e1 = e0.copia()
            e1.pesos[1 + t] = (A, B_)
            e1.ranura_tramo[t] = 1 + t
            e1.alfa_tramo[t] = a
            r1, i1 = Rp.evaluar(ctx, e1, self.mc, self.semilla, sel=sel, base=base)
            d = Rp.dif_pareada(r1.cota(k)[con], r0.cota(k)[con], ped)
            ess = (r1.ess or {}).get(TRAMOS[t], {})
            d.update({"cota": k, "alfa": a, "ess": ess.get("ess"),
                      "concluyente": bool(ess.get("concluyente")) if imp else True})
            gradas[f"{a:g}"] = d
            if a == max(self.gradas):
                cotas = {c: Rp.dif_pareada(r1.cota(c)[con], r0.cota(c)[con],
                                           ped)["dif"] for c in Rp.COTAS}
                info1 = i1
        arriba = gradas[f"{max(self.gradas):g}"]
        return {"sombra": {**arriba, "gradas": gradas}, "sombra_cotas": cotas,
                "sombra_info": info1}

    def _externo(self, t, tr: _Tramo, seg, info) -> Orden:
        valores = {"perdida": tr.perdida, "pasos": tr.pasos, "segundos_tanda": seg,
                   "version": tr.version}
        cuerpo = {"origen": "entrenador", "tramo": t, "valores": valores,
                  "motivo": "adaptador_rapido"}
        if info is not None:
            cuerpo["evento"] = info
            if info.get("publicada"):
                valores.update({"archivo": info["archivo"],
                                "sombra": info.get("sombra")})
                sm = info.get("sombra")
                cuerpo["motivo"] = (
                    f"adaptador_rapido {TRAMOS[t]}: version {tr.version}, distancia "
                    f"{info['distancia']:.4f}, norma espectral "
                    f"{info['norma']['entrenada']:.4f} -> "
                    f"{info['norma']['publicada']:.4f} (tope "
                    f"{info['norma']['tope']:g})"
                    + ("" if not sm or not sm["n"] else
                       f", sombra {sm['dif']:+.4f} IC95 [{sm['ic95'][0]:+.4f}, "
                       f"{sm['ic95'][1]:+.4f}] en {sm['n']} pasos"))
            else:
                cuerpo["motivo"] = info.get("motivo", "adaptador_rapido")
        return Orden("/vivo/externo", cuerpo)

    def vigente(self, t: int, A, B_) -> None:
        """El vigia avisa que version quedo cargada (para el tope de distancia)."""
        self._tramo(t).vigente = (np.asarray(A), np.asarray(B_))
