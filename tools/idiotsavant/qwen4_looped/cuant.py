"""Cuantizacion W4A8 de Qwen4-35B-A3B: funciones puras sobre tensores.

Es la receta del idiotSavant del 27B (rotacion, GPTQ int4, activaciones int8 por token
y KV int8) llevada a Qwen4. Aca no hay modelo: entra un peso con su Hessiana y sale el
peso cuantizado. Lo usan el simulador W4A8 y el script final, modulo por modulo, en CPU
o en GPU (donde esten los tensores).

Convencion de filas, como torch (y = x @ W.T). La `R` de ANALISIS.md 7 (W' = W R,
x' = R^T x, H' = R^T H R) es la `Rt = diag(signos) @ Hb` del 27B: los signos van ANTES
de la Hadamard. En Qwen4 el residuo no se rota, asi que el bloque de la rotacion de
entrada es el ancho entero (2048) y el peso de la norma no se pliega.

De donde sale cada funcion (repo genesis-vllm-patches, entrenamiento/):

    Pesos
      gptq             cuant/gptq.py::gptq (igual en dflash2/gptq.py e idiotsavant.py),
                       con lotes: W [..., out, in], H [..., in, in]
      rtn              cuant/variante.py::rtn; S= reusa escalas, como --escalas de
                       dflash2/cuantizar_rtn.py
      decuant          cuant/variante.py::dequant
    Hessianas
      Hess             cuant/calibrar.py::Acumulador
      HessMoE, encoger nuevos (ANALISIS.md 9): X^T X por experto y encogimiento
      triu, de_triu    el triangulo de cuant/calibrar.py::triu_guardar
      h_guardar, h_cargar   idem con archivo; lee cuant/variante.py::cargar_H
    Rotaciones
      hadamard, signos, bloques   cuant/rotacion.py
      matriz_rotacion  cuant/rotacion.py::Rt_de
      rotar, desrotar  x @ Rt y x @ R sin armar la matriz
      rotar_hessiana   R H Rt de cuant/variante.py; sin signos es Hd H Hd
      rotacion_de      cuant/rotacion.py::clase con las lineales de Qwen4
      error_rotacion   nuevo: cuanto se aparta de exacta, en fp64
    Activaciones
      int8_por_token, q8   cuant/error_a8.py::q8; nucleo=True es la cuenta de
                       per_token_quant_int8 (int8_utils.py) y de SK-25
      int8_estatico, q8_estatico   nuevos (PLAN.md 1.3): escala fija
      kv_int8, kv_decuant  int8_per_token_head del fork
                       (vllm/v1/attention/ops/triton_reshape_and_cache_flash.py)
      escalas_w4a8     marlin_act_int8_process_scales y PN130 procesar_escalas
    Empaquetado (compressed-tensors pack-quantized, el del checkpoint del 27B)
      empaquetar       cuant/gptq.py::empaquetar
      desempaquetar    cuant/variante.py::externo_leer, dflash2/decuantizar.py
      tensores_lineal, leer_lineal       nombres de idiotsavant.py::cuantizar_capa
      tensores_expertos, leer_expertos   nombres que lee routed_experts.py del fork
      config_cuantizacion   el quantization_config del 27B
      guardar, cargar  safetensors
    Metricas
      error_pesos      ||Wd - W|| / ||W|| (err_w de idiotsavant.py)
      error_salida     el mismo cociente pesado por H: lo que GPTQ minimiza
      error_local      idiotsavant.py::error_local y cuant/sensibilidad.py
      error_por_experto    nuevo: el error local de cada experto
      error_a8, cresta cuant/error_a8.py
"""

import functools
import math
import os

import torch

G = 128
SEMILLA = 20260924
DAMP = 0.01
ANCHO = 2048
BLOQUE_DOWN = 512
HAD_ENTRADA = {"o_proj": 256, "out_proj": 128}
ENTRADA = (
    "q_proj",
    "k_proj",
    "v_proj",
    "index_qk_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "gate_up_proj",
    "gate_proj",
    "up_proj",
    "gate",
    "shared_expert_gate",
)
ESC_MIN = 2.0**-24
TROZO = 4096


def _f(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float64 else x.float()


# --------------------------------------------------------------------------- pesos


def _escala(amax: torch.Tensor) -> torch.Tensor:
    """Escala fp16 de un grupo: max|w| / 7,5, la grilla [-8, 7] cubre +-7,5 escalas.

    El piso 1e-10 del 27B se va a cero al pasar a fp16 y un grupo de ceros daba 0/0.
    Aca el piso es el menor fp16 positivo: solo cambia los grupos cuya escala fp16 era
    0 (max|w| <= 7,5 * 2^-25).
    """
    return (amax / 7.5).half().clamp_min(ESC_MIN)


@torch.no_grad()
def gptq(W: torch.Tensor, H: torch.Tensor, damp: float = DAMP, bloque: int = 128,
         orden: str = "ninguno"):
    """GPTQ (Frantar et al., 2022) W4 simetrico por grupo de 128, escalas fp16.

    orden "ninguno": columnas en su orden; la escala de cada grupo se fija al entrar
    al grupo, sobre los pesos ya corregidos. orden "estatico" (actorder static de
    llm-compressor): las escalas de cada grupo contiguo se fijan antes, sobre W, y las
    columnas se cuantizan en orden de diag(H) descendente. En los dos los grupos son
    los contiguos: sin g_idx, Marlin los lee igual. Una columna con diag(H) == 0 es
    una entrada muerta: su peso va a cero.

    Args:
        W: [..., out, in], cualquier dtype. Con dimensiones de lote cuantiza varias
            matrices a la vez (los expertos de una capa).
        H: [..., in, in], X^T X de las entradas de la lineal. Da igual su escala.
        damp: fraccion de la media de diag(H) que se suma a la diagonal.
        bloque: columnas que se corrigen antes de propagar el error al resto.
        orden: "ninguno" o "estatico".

    Returns:
        (Q int8 en [-8, 7] como W, S fp16 [..., out, in / 128]).
    """
    W = W.float().clone()
    inn = W.shape[-1]
    assert inn % G == 0, inn
    H = H.float().clone()
    d = H.diagonal(dim1=-2, dim2=-1)
    muertos = d == 0
    d[muertos] = 1
    W.masked_fill_(muertos.unsqueeze(-2), 0)
    d += damp * d.clone().mean(-1, keepdim=True)
    if orden == "estatico":
        return _gptq_estatico(W, H, bloque)
    if orden != "ninguno":
        raise ValueError(f"orden {orden!r}")
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )
    Q = torch.zeros(W.shape, dtype=torch.int8, device=W.device)
    S = torch.zeros(*W.shape[:-1], inn // G, dtype=torch.float16, device=W.device)
    for i1 in range(0, inn, bloque):
        i2 = min(i1 + bloque, inn)
        W1 = W[..., i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi1 = Hinv[..., i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % G == 0:
                grupo = torch.cat([W1[..., i:], W[..., i2 : col + G]], -1)[..., :G]
                S[..., col // G] = _escala(grupo.abs().amax(-1))
            sc = S[..., col // G].float()
            w = W1[..., i]
            q = (w / sc).round().clamp(-8, 7)
            Q[..., col] = q.to(torch.int8)
            err = (w - q * sc) / Hi1[..., i, i, None]
            W1[..., i:] -= err.unsqueeze(-1) * Hi1[..., i, None, i:]
            E1[..., i] = err
        W[..., i2:] -= E1 @ Hinv[..., i1:i2, i2:]
    return Q, S


def _gptq_estatico(W: torch.Tensor, H: torch.Tensor, bloque: int):
    """GPTQ con escalas fijas por grupo contiguo (de W ya sin las muertas) y columnas
    en orden de diag(H) descendente; H ya amortiguada. Q y S en el orden original."""
    inn = W.shape[-1]
    S = _escala(W.unflatten(-1, (-1, G)).abs().amax(-1))  # [..., out, in/G]
    perm = torch.argsort(H.diagonal(dim1=-2, dim2=-1), dim=-1, descending=True,
                         stable=True)
    Wp = W.gather(-1, perm.unsqueeze(-2).expand(W.shape))
    idx = perm.unsqueeze(-1).expand(*perm.shape, inn)
    Hp = H.gather(-2, idx).gather(-1, perm.unsqueeze(-2).expand(H.shape))
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(Hp)), upper=True
    )
    grupo = (perm // G).unsqueeze(-2).expand(W.shape)  # grupo original de cada col
    Sp = S.float().gather(-1, grupo)  # escala de cada columna permutada
    Qp = torch.zeros(W.shape, dtype=torch.int8, device=W.device)
    for i1 in range(0, inn, bloque):
        i2 = min(i1 + bloque, inn)
        W1 = Wp[..., i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi1 = Hinv[..., i1:i2, i1:i2]
        for i in range(i2 - i1):
            sc = Sp[..., i1 + i]
            w = W1[..., i]
            q = (w / sc).round().clamp(-8, 7)
            Qp[..., i1 + i] = q.to(torch.int8)
            err = (w - q * sc) / Hi1[..., i, i, None]
            W1[..., i:] -= err.unsqueeze(-1) * Hi1[..., i, None, i:]
            E1[..., i] = err
        Wp[..., i2:] -= E1 @ Hinv[..., i1:i2, i2:]
    Q = torch.empty_like(Qp).scatter_(-1, perm.unsqueeze(-2).expand(W.shape), Qp)
    return Q, S


def escala_fila(W: torch.Tensor, qmax: int = 127) -> torch.Tensor:
    """Escala fp32 por fila [..., out]: max|w| / qmax (piso 1e-12), la de un GEMM
    entero con escala por canal de salida."""
    return (W.float().abs().amax(-1) / qmax).clamp_min(1e-12)


@torch.no_grad()
def rtn_fila(W: torch.Tensor, qmax: int = 127):
    """int simetrico por fila: (Q int8 en [-qmax, qmax], S fp32 [..., out])."""
    S = escala_fila(W, qmax)
    Q = (W.float() / S.unsqueeze(-1)).round().clamp(-qmax, qmax).to(torch.int8)
    return Q, S


@torch.no_grad()
def gptq_fila(W: torch.Tensor, H: torch.Tensor, qmax: int = 127, damp: float = DAMP,
              bloque: int = 128, trozo: int = 16384):
    """GPTQ con una escala por fila (la de `rtn_fila`, fijada sobre W antes de
    corregir) y la grilla simetrica [-qmax, qmax]: la version por canal de `gptq`,
    para un GEMM entero con escala por fila (W8A8 o W8A16 por canal).

    Las filas son independientes (H es la misma para todas): se hacen de a `trozo`
    para no tener W entera en fp32 dos veces.

    Returns:
        (Q int8 como W, S fp32 [..., out]).
    """
    inn = W.shape[-1]
    H = H.float().clone()
    d = H.diagonal()
    muertos = d == 0
    d[muertos] = 1
    d += damp * d.clone().mean()
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )
    S = escala_fila(W, qmax)
    Q = torch.empty(W.shape, dtype=torch.int8, device=W.device)
    for r0 in range(0, W.shape[0], trozo):
        r1 = min(r0 + trozo, W.shape[0])
        Wt = W[r0:r1].float().clone()
        Wt[:, muertos] = 0
        sc = S[r0:r1]
        for i1 in range(0, inn, bloque):
            i2 = min(i1 + bloque, inn)
            W1 = Wt[:, i1:i2].clone()
            E1 = torch.zeros_like(W1)
            Hi1 = Hinv[i1:i2, i1:i2]
            for i in range(i2 - i1):
                w = W1[:, i]
                q = (w / sc).round().clamp(-qmax, qmax)
                Q[r0:r1, i1 + i] = q.to(torch.int8)
                err = (w - q * sc) / Hi1[i, i]
                W1[:, i:] -= err.unsqueeze(-1) * Hi1[i, None, i:]
                E1[:, i] = err
            Wt[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, S


@torch.no_grad()
def rtn(W: torch.Tensor, S: torch.Tensor | None = None):
    """Redondeo al mas cercano sobre la misma grilla que `gptq`: la linea de base.

    Args:
        W: [..., out, in].
        S: escalas fp16 [..., out, in / 128] a reusar; sin ellas, max|w| / 7,5.

    Returns:
        (Q int8 en [-8, 7] como W, S fp16).
    """
    wf = W.float().unflatten(-1, (-1, G))
    if S is None:
        S = _escala(wf.abs().amax(-1))
    Q = (wf / S.float().unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
    return Q.flatten(-2), S


def decuant(Q: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """El peso fp32 que representan (Q, S): q * escala de su grupo."""
    return (Q.float().unflatten(-1, (-1, G)) * S.float().unsqueeze(-1)).flatten(-2)


# ----------------------------------------------------------------------- hessianas


class Hess:
    """X^T X de la entrada de una lineal, con el maximo y la energia por canal."""

    def __init__(self, n: int, dev="cpu"):
        self.H = torch.zeros(n, n, dtype=torch.float32, device=dev)
        self.amax = torch.zeros(n, dtype=torch.float32, device=dev)
        self.sq = torch.zeros(n, dtype=torch.float64, device=dev)
        self.n = 0

    @torch.no_grad()
    def sumar(self, x: torch.Tensor) -> None:
        """Suma las filas de x [..., n]."""
        x = x.reshape(-1, x.shape[-1])
        for i in range(0, x.shape[0], TROZO):
            xf = x[i : i + TROZO].to(self.H.device, torch.float32)
            self.H.addmm_(xf.T, xf)
            self.amax = torch.maximum(self.amax, xf.abs().amax(0))
            self.sq += xf.double().square().sum(0)
        self.n += x.shape[0]


class HessMoE:
    """X^T X por experto, con los tokens que le tocaron a cada uno.

    Guarda solo el triangulo superior: 256 expertos de ancho 2048 son 2,1 GB en fp32
    en vez de 4,3. La Hessiana comun es la suma de todas: con top-k cada token entra k
    veces en la suma y k veces en la cuenta, asi que suma / cuenta es la global de la
    capa por token.
    """

    def __init__(self, expertos: int, n: int, dev="cpu"):
        self.ancho = n
        self.T = torch.zeros(expertos, n * (n + 1) // 2, device=dev)
        self.n = torch.zeros(expertos, dtype=torch.int64)
        fila, col = torch.triu_indices(n, n, device=dev)
        self._idx = fila * n + col

    @torch.no_grad()
    def sumar_experto(self, e: int, x: torch.Tensor) -> None:
        """Suma al experto e las filas de x [..., n] (las de sus tokens)."""
        x = x.reshape(-1, self.ancho)
        for i in range(0, x.shape[0], TROZO):
            xf = x[i : i + TROZO].to(self.T.device, torch.float32)
            self.T[e] += (xf.T @ xf).reshape(-1)[self._idx]
        self.n[e] += x.shape[0]

    @torch.no_grad()
    def sumar(self, x: torch.Tensor, ids: torch.Tensor) -> None:
        """Reparte las filas de x [tokens, n] segun ids [tokens, k] o [tokens]."""
        x = x.reshape(-1, self.ancho)
        ids = ids.reshape(x.shape[0], -1)
        plano = ids.reshape(-1)
        orden = plano.argsort(stable=True)
        cuenta = torch.bincount(plano, minlength=len(self.n)).tolist()
        ini = 0
        for e, m in enumerate(cuenta):
            if m:
                filas = orden[ini : ini + m] // ids.shape[1]
                self.sumar_experto(e, x[filas.to(x.device)])
            ini += m

    def de(self, e) -> torch.Tensor:
        """La Hessiana (suma, sin dividir) del experto e, o de varios si e es lista."""
        return de_triu(self.T[e], self.ancho)

    def comun(self) -> tuple[torch.Tensor, int]:
        """(suma de las Hessianas de todos los expertos, suma de sus cuentas)."""
        return de_triu(self.T.sum(0), self.ancho), int(self.n.sum())

    def encogida(self, e, n0: float, comun=None) -> torch.Tensor:
        """La Hessiana del experto e (o de una lista) encogida hacia la comun.

        Args:
            e: experto o lista de expertos.
            n0: tokens con los que la comun pesa lo mismo que la propia.
            comun: (H, n) de la capa; si falta se usa `comun()`.
        """
        Hg, ng = comun if comun is not None else self.comun()
        return encoger(self.de(e), self.n[e].to(self.T.device), Hg, ng, n0)


def encoger(He: torch.Tensor, ne, Hg: torch.Tensor, ng: float, n0: float):
    """H_e <- (1 - a) H_e / n_e + a H_g / n_g, con a = n0 / (n0 + n_e).

    Un experto con menos tokens que su ancho tiene la Hessiana singular; con pocos mas,
    ruidosa. La comun la completa y pesa menos a medida que el experto junta tokens. Sin
    tokens (n_e = 0) queda la comun. Ademas evita que `gptq` tome por muertas las
    entradas que ese experto no vio.

    Args:
        He: [..., n, n], suma de x^T x de los tokens del experto.
        ne: tokens del experto; escalar o tensor [...] si He trae lote.
        Hg: [n, n], suma de x^T x de la capa.
        ng: tokens de Hg.
        n0: tokens con los que las dos pesan igual.

    Returns:
        La Hessiana por token, con la forma y el dtype de He.
    """
    ne = torch.as_tensor(ne, device=He.device).double()[..., None, None]
    a = torch.where(ne + n0 > 0, n0 / (ne + n0), 1.0)
    propia = ((1 - a) / ne.clamp_min(1)).to(He.dtype)
    return propia * He + (a / ng).to(He.dtype) * Hg.to(He.dtype)


def triu(H: torch.Tensor) -> torch.Tensor:
    """Triangulo superior de H [..., n, n] por filas: [..., n (n + 1) / 2]."""
    fila, col = torch.triu_indices(H.shape[-1], H.shape[-1], device=H.device)
    return H[..., fila, col]


def de_triu(t: torch.Tensor, n: int | None = None) -> torch.Tensor:
    """La matriz simetrica [..., n, n] de su triangulo superior."""
    if n is None:
        n = (math.isqrt(8 * t.shape[-1] + 1) - 1) // 2
    assert t.shape[-1] == n * (n + 1) // 2, (t.shape, n)
    fila, col = torch.triu_indices(n, n, device=t.device)
    H = t.new_zeros(*t.shape[:-1], n, n)
    H[..., fila, col] = t
    H[..., col, fila] = t
    return H


def h_guardar(H: torch.Tensor, ruta: str) -> None:
    """Guarda el triangulo superior de H [n, n], con el formato del 27B."""
    torch.save({"n": H.shape[-1], "triu": triu(H).cpu()}, ruta + ".tmp")
    os.replace(ruta + ".tmp", ruta)


def h_cargar(ruta: str, dev="cpu") -> torch.Tensor:
    """Lee una Hessiana guardada por `h_guardar` o por el calibrar.py del 27B."""
    d = torch.load(ruta, map_location=dev, weights_only=True)
    return de_triu(d["triu"], d["n"])


# ---------------------------------------------------------------------- rotaciones


@functools.lru_cache(maxsize=32)
def _hadamard(n: int, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    h = torch.ones(1, 1, device=dev, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    assert h.shape[0] == n, n
    return (h / n**0.5).to(dt)


def hadamard(n: int, dev="cpu", dt: torch.dtype = torch.float32) -> torch.Tensor:
    """Hadamard de Sylvester de n x n sobre raiz de n: simetrica y ortogonal."""
    return _hadamard(n, torch.device(dev), dt).clone()


def signos(n: int, semilla: int = SEMILLA) -> torch.Tensor:
    """Los n signos +-1 (int8) de la rotacion de entrada, con generador de CPU."""
    g = torch.Generator().manual_seed(semilla)
    return (torch.randint(0, 2, (n,), generator=g) * 2 - 1).to(torch.int8)


def bloques(X: torch.Tensor, b: int) -> torch.Tensor:
    """X @ Hd, con Hd la Hadamard por bloques de b sobre la ultima dimension.

    Hd = Hd.T = Hd^-1. Conviene X en fp32 o fp64: en bf16 la raiz no es exacta.
    """
    Hd = _hadamard(b, X.device, X.dtype)
    return (X.reshape(*X.shape[:-1], -1, b) @ Hd).reshape(X.shape)


def matriz_rotacion(n: int, bloque: int, sg=None, dev="cpu", dt=torch.float32):
    """Rt = diag(sg) @ Hadamard por bloques, densa [n, n]: x' = x @ Rt, W' = W @ Rt."""
    assert n % bloque == 0, (n, bloque)
    Rt = torch.block_diag(*[_hadamard(bloque, torch.device(dev), dt)] * (n // bloque))
    return Rt if sg is None else sg.to(dev, dt)[:, None] * Rt


def rotar(x: torch.Tensor, bloque: int, sg: torch.Tensor | None = None):
    """x @ Rt sobre la ultima dimension: signos y despues Hadamard por bloques.

    Sirve igual para la activacion (x' = R^T x en columnas) y para el peso (W' = W R):
    las dos rotan su dimension de entrada.
    """
    if sg is not None:
        x = x * sg.to(x.device, x.dtype)
    return bloques(x, bloque)


def desrotar(x: torch.Tensor, bloque: int, sg: torch.Tensor | None = None):
    """La inversa de `rotar`: Hadamard por bloques y despues signos."""
    x = bloques(x, bloque)
    return x if sg is None else x * sg.to(x.device, x.dtype)


def rotar_hessiana(H: torch.Tensor, bloque: int, sg: torch.Tensor | None = None):
    """R H Rt: la Hessiana de las entradas rotadas, sin volver a calibrar."""
    return rotar(rotar(H.mT, bloque, sg).mT, bloque, sg)


def rotacion_de(nombre: str):
    """Rotacion de la ENTRADA de una lineal de Qwen4, por su nombre.

    Returns:
        (bloque, signos o None) para pasar a `rotar`, o None si esa lineal no se rota.
        o_proj y out_proj: Hadamard por cabeza (16 x 256 y 32 x 128), sin signos.
        down_proj (expertos y compartido): Hadamard de 512, sin signos.
        Las que leen la entrada de la subcapa: Hadamard de 2048 con signos.
    """
    hoja = nombre.split(".")[-1]
    if hoja in HAD_ENTRADA:
        return HAD_ENTRADA[hoja], None
    if hoja == "down_proj":
        return BLOQUE_DOWN, None
    if hoja in ENTRADA:
        return ANCHO, signos(ANCHO)
    return None


def error_rotacion(W: torch.Tensor, x: torch.Tensor, bloque: int, sg=None) -> float:
    """||x' W'^T - x W^T|| / ||x W^T|| en fp64: del orden de 1e-16 si es exacta."""
    W, x = W.double(), x.double()
    y = x @ W.mT
    return float((rotar(x, bloque, sg) @ rotar(W, bloque, sg).mT - y).norm() / y.norm())


# -------------------------------------------------------------------- activaciones


def _roundf(x: torch.Tensor) -> torch.Tensor:
    """El roundf de C: el medio se aleja del cero (torch.round lo lleva al par)."""
    t = torch.trunc(x)
    return t + torch.sign(x) * ((x - t).abs() >= 0.5)


def int8_por_token(x: torch.Tensor, partes: int = 1, nucleo: bool = False):
    """int8 simetrico por token: una escala max|x| / 127 por fila.

    Con nucleo=False es la cuenta de `q8` del 27B, la que mide el error A8. Con
    nucleo=True es la de los kernels (`per_token_quant_int8`, SK-25): piso 1e-10,
    x * (127 / max) y roundf. Solo difieren junto a los empates y en las filas de
    ceros.

    Args:
        x: [..., K]. Se cuenta en fp32, como los kernels (fp64 si x es fp64).
        partes: en cuantas partes iguales se corta K, cada una con su escala (las
            lineales de fila con TP=2 ven media K por placa).
        nucleo: usar la cuenta exacta de los kernels.

    Returns:
        (q int8 en [-127, 127] como x, e [..., partes]). Con partes=1, x ~ q * e.
    """
    xs = _f(x).reshape(*x.shape[:-1], partes, -1)
    amax = xs.abs().amax(-1, keepdim=True)
    if nucleo:
        amax = amax.clamp_min(1e-10)
        e = amax / 127
        q = _roundf(xs * (127 / amax))
    else:
        e = amax.clamp_min(1e-8) / 127
        q = (xs / e).round().clamp(-127, 127)
    return q.to(torch.int8).reshape(x.shape), e.squeeze(-1)


def q8(x: torch.Tensor, partes: int = 1, nucleo: bool = False) -> torch.Tensor:
    """x despues de pasar por int8 por token y volver (fp32, o fp64 si x lo es)."""
    q, e = int8_por_token(x, partes, nucleo)
    return (q.reshape(*x.shape[:-1], partes, -1) * e.unsqueeze(-1)).reshape(x.shape)


def int8_estatico(x: torch.Tensor, escala) -> torch.Tensor:
    """int8 con escala fija (numero o tensor que difunda): satura en +-127 escalas."""
    return (_f(x) / escala).round().clamp(-127, 127).to(torch.int8)


def q8_estatico(x: torch.Tensor, escala) -> torch.Tensor:
    """x despues de pasar por int8 de escala fija y volver."""
    xf = _f(x)
    escala = torch.as_tensor(escala, dtype=xf.dtype, device=x.device)
    return int8_estatico(xf, escala) * escala


def kv_int8(x: torch.Tensor):
    """KV int8 por (token, cabeza), como `int8_per_token_head` del fork.

    escala = max(max|x| / 127, 1e-6) en fp32; q = x * (1 / escala) con el medio lejos
    del cero, recortado a [-128, 127].

    Args:
        x: [..., cabezas, dim], K o V de cada token.

    Returns:
        (q int8 como x, escala fp32 [..., cabezas]).
    """
    xf = x.float()
    escala = (xf.abs().amax(-1) / 127.0).clamp_min(1e-6)
    t = xf * (1.0 / escala).unsqueeze(-1)
    t = torch.where(t >= 0, t + 0.5, t - 0.5).clamp(-128.0, 127.0)
    return t.to(torch.int8), escala


def kv_decuant(q: torch.Tensor, escala: torch.Tensor) -> torch.Tensor:
    """La K o la V fp32 que lee la atencion: q * escala de su (token, cabeza)."""
    return q.float() * escala.unsqueeze(-1)


def escalas_w4a8(S: torch.Tensor):
    """Las escalas de peso como las deja Marlin W4A8 (y PN130): int16 sobre 4096.

    El maximo es UNO para todo el tensor que se le pasa: una lineal entera, o los 256
    expertos de una capa juntos (w13 o w2). Una escala menor que max / 8192 queda en 0.

    Args:
        S: escalas [..., out, grupos] en el dtype en que se sirven (fp16 o bf16).

    Returns:
        (s16 int16 como S, factor fp32): la escala efectiva es s16 * factor.
    """
    m = S.abs().max()
    return (S / m * 4096).round().to(torch.int16), m.float() / 4096


# --------------------------------------------------------------------- empaquetado


def empaquetar(Q: torch.Tensor, S: torch.Tensor):
    """(Q [out, in], S) a pack-quantized: q + 8 en nibbles, 8 por int32.

    El valor i de cada int32 va en los bits 4i..4i+3.

    Returns:
        (weight_packed int32 [out, in / 8], weight_scale fp16 [out, in / 128],
        weight_shape int64 [2]), en CPU.
    """
    out, inn = Q.shape
    q = (Q.to(torch.int32) + 8).reshape(out, inn // 8, 8).cpu()
    sh = torch.arange(0, 32, 4, dtype=torch.int32)
    p = (q << sh).sum(-1, dtype=torch.int64)
    p = torch.where(p >= 2**31, p - 2**32, p).to(torch.int32)
    forma = torch.tensor([out, inn], dtype=torch.int64)
    return p.contiguous(), S.cpu().contiguous(), forma


def desempaquetar(p: torch.Tensor, forma) -> torch.Tensor:
    """La inversa de `empaquetar`: Q int8 [out, in] en [-8, 7]."""
    out, inn = (int(v) for v in forma)
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=p.device)
    q = ((p.unsqueeze(-1) >> sh) & 0xF).reshape(out, -1)[:, :inn]
    return q.to(torch.int8) - 8


def tensores_lineal(nombre: str, Q: torch.Tensor, S: torch.Tensor) -> dict:
    """Los tres tensores de una lineal: nombre.weight_packed, _scale y _shape."""
    p, s, forma = empaquetar(Q, S)
    return {
        nombre + ".weight_packed": p,
        nombre + ".weight_scale": s,
        nombre + ".weight_shape": forma,
    }


def leer_lineal(tensores: dict, nombre: str):
    """(Q, S) de una lineal escrita por `tensores_lineal`."""
    Q = desempaquetar(
        tensores[nombre + ".weight_packed"], tensores[nombre + ".weight_shape"]
    )
    return Q, tensores[nombre + ".weight_scale"]


def tensores_expertos(prefijo: str, Qgu, Sgu, Qd, Sd) -> dict:
    """Los expertos de una capa, con los nombres que lee el cargador MoE del fork.

    Por experto e: prefijo.e.gate_proj, prefijo.e.up_proj y prefijo.e.down_proj, cada
    una con sus tres tensores. El checkpoint BF16 trae gate y up fundidas en
    `gate_up_proj` [E, 2I, H] (primero gate, despues up); el cargador no acepta ese
    tensor de 3 dimensiones si esta cuantizado.

    Args:
        prefijo: por ejemplo "model.language_model.layers.3.mlp.experts".
        Qgu: [E, 2I, H] de gate_up_proj, con Sgu [E, 2I, H / 128].
        Qd: [E, H, I] de down_proj, con Sd [E, H, I / 128].
    """
    t = {}
    medio = Qgu.shape[1] // 2
    for e in range(Qgu.shape[0]):
        base = f"{prefijo}.{e}."
        t.update(tensores_lineal(base + "gate_proj", Qgu[e, :medio], Sgu[e, :medio]))
        t.update(tensores_lineal(base + "up_proj", Qgu[e, medio:], Sgu[e, medio:]))
        t.update(tensores_lineal(base + "down_proj", Qd[e], Sd[e]))
    return t


def leer_expertos(tensores: dict, prefijo: str):
    """(Qgu, Sgu, Qd, Sd) de los expertos escritos por `tensores_expertos`."""
    n = 0
    while f"{prefijo}.{n}.down_proj.weight_packed" in tensores:
        n += 1
    gu, d = [], []
    for e in range(n):
        base = f"{prefijo}.{e}."
        Qg, Sg = leer_lineal(tensores, base + "gate_proj")
        Qu, Su = leer_lineal(tensores, base + "up_proj")
        gu.append((torch.cat([Qg, Qu]), torch.cat([Sg, Su])))
        d.append(leer_lineal(tensores, base + "down_proj"))
    Qgu, Sgu = (torch.stack(v) for v in zip(*gu, strict=True))
    Qd, Sd = (torch.stack(v) for v in zip(*d, strict=True))
    return Qgu, Sgu, Qd, Sd


def config_cuantizacion(ignorar: list[str]) -> dict:
    """El `quantization_config` del checkpoint del 27B: W4 g128 simetrico, sin A8.

    Sin `input_activations` el fork elige la via WNA16 (Marlin), tambien en el MoE; el
    int8 de la activacion se enciende al servir, no en el checkpoint.
    """
    pesos = {
        "num_bits": 4,
        "type": "int",
        "symmetric": True,
        "group_size": G,
        "strategy": "group",
        "block_structure": None,
        "dynamic": False,
        "actorder": None,
        "scale_dtype": None,
        "zp_dtype": None,
        "observer": "memoryless_minmax",
        "observer_kwargs": {},
    }
    grupo = {
        "targets": ["Linear"],
        "weights": pesos,
        "input_activations": None,
        "output_activations": None,
        "format": "pack-quantized",
    }
    return {
        "config_groups": {"group_0": grupo},
        "quant_method": "compressed-tensors",
        "kv_cache_scheme": None,
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "global_compression_ratio": None,
        "ignore": list(ignorar),
    }


def guardar(tensores: dict, ruta: str) -> None:
    """Escribe los tensores en un safetensors (primero a .tmp, despues lo renombra)."""
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in tensores.items()}, ruta + ".tmp")
    os.replace(ruta + ".tmp", ruta)


def cargar(ruta: str, dev="cpu") -> dict:
    """Lee todos los tensores de un safetensors y saca el archivo de la cache de
    paginas (ya esta copiado: en un scope con MemoryMax la cache cuenta)."""
    from safetensors.torch import load

    # load_file deja los tensores sobre el mmap del archivo (paginas mapeadas, que no
    # salen de la cache): se leen los bytes y se copian.
    with open(ruta, "rb") as f:
        t = load(f.read())
    if str(dev) != "cpu":
        t = {k: v.to(dev) for k, v in t.items()}
    if hasattr(os, "posix_fadvise"):
        fd = os.open(ruta, os.O_RDONLY)
        try:
            os.fdatasync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return t


# ------------------------------------------------------------------------ metricas


def error_pesos(W: torch.Tensor, Wd: torch.Tensor) -> torch.Tensor:
    """||Wd - W|| / ||W|| de cada matriz [..., out, in]."""
    W, Wd = _f(W), _f(Wd)
    return (Wd - W).flatten(-2).norm(dim=-1) / W.flatten(-2).norm(dim=-1)


def error_salida(W: torch.Tensor, Wd: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """||X (Wd - W)^T|| / ||X W^T|| con H = X^T X, de cada matriz [..., out, in].

    Es el error de la salida de la lineal sobre los tokens de H: lo que GPTQ minimiza.
    """
    W, H = W.double(), H.double()
    D = Wd.double() - W
    num = ((D @ H) * D).sum((-2, -1))
    return (num / ((W @ H) * W).sum((-2, -1))).sqrt()


def error_local(salida, referencia, entrada=None, por_muestra: bool = False):
    """El error local del 27B: ||salida - referencia|| / ||referencia - entrada||.

    Mide lo que cambia el APORTE de una capa (o de un bloque), no su salida entera: la
    salida arrastra el residuo, que es mucho mas grande y taparia el error.

    Args:
        salida: lo que da la capa cuantizada.
        referencia: lo que da la capa sin cuantizar, con la misma entrada.
        entrada: lo que entro; sin ella el aporte es la referencia entera (un experto,
            una lineal).
        por_muestra: un error por elemento de la primera dimension.

    Returns:
        Tensor escalar, o [muestras] con por_muestra.
    """
    ref = _f(referencia)
    num = _f(salida) - ref
    den = ref if entrada is None else ref - _f(entrada)
    if por_muestra:
        return num.flatten(1).norm(dim=1) / den.flatten(1).norm(dim=1)
    return num.norm() / den.norm()


def error_por_experto(salida, referencia, ids: torch.Tensor, expertos: int):
    """El error local de cada experto: ||salida - referencia|| / ||referencia||.

    Args:
        salida: [filas, d], lo que da cada experto cuantizado para cada token suyo.
        referencia: [filas, d], lo mismo sin cuantizar.
        ids: [filas], el experto de cada fila.
        expertos: cuantos hay.

    Returns:
        fp64 [expertos]; nan en los que no tienen filas.
    """
    ref = referencia.double()
    num = torch.zeros(expertos, dtype=torch.float64, device=ref.device)
    den = torch.zeros_like(num)
    num.index_add_(0, ids, (salida.double() - ref).square().sum(-1))
    den.index_add_(0, ids, ref.square().sum(-1))
    return (num / den).sqrt()


def error_a8(W: torch.Tensor, x: torch.Tensor, partes: int = 1, nucleo: bool = False):
    """||q8(x) W^T - x W^T|| / ||x W^T||: lo que el int8 de la entrada le cuesta a W."""
    W, x = _f(W), _f(x)
    y = x @ W.mT
    return (q8(x, partes, nucleo).to(W.dtype) @ W.mT - y).norm() / y.norm()


def cresta(x: torch.Tensor) -> torch.Tensor:
    """Factor de cresta de cada token: max|x| / rms(x) sobre la ultima dimension."""
    x = _f(x)
    return x.abs().amax(-1) / x.square().mean(-1).sqrt().clamp_min(1e-12)
