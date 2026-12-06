"""Chequeo numerico (CPU, numpy) de la rotacion para Qwen4 con hyper-connection.

Modelo de juguete con la misma cuenta que GatedResidual.mix
(vllm/models/qwen4_exp/common/hyperconnection.py): norma por stream con peso por
canal, compuerta sigmoide de bajo rango por (stream, canal) y promedio de los streams.

  A. Rotar el RESIDUO (lo que hace idiotSavant en Qwen3.8) no es exacto aca: la
     compuerta y el peso de la norma son por canal y no conmutan con la rotacion.
  B. Rotar la ENTRADA de la subcapa (x' = R^T x, W' = W R) es exacto.
  C. Con canales masivos, la rotacion baja la cresta y el error del int8 por token.

Uso (el script esta en tools/idiotsavant/qwen4_looped/):

    uv run --no-project --with numpy python verificar_rotacion.py
"""

import numpy as np

HC, HS, RANGO, SEMILLA = 4, 256, 32, 20260924


def hadamard(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def norma(h, w, eps=1e-6):
    """GroupedGemmaRMSNorm: rms por stream, peso (1 + w) por canal. h [HC, HS]."""
    return h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * (1.0 + w)


def mezcla(h, w, bajar, subir):
    """GatedResidual.mix: devuelve la entrada del bloque [HS]."""
    xn = norma(h, w)
    z = bajar @ xn.reshape(-1) / HC
    comp = 1.0 / (1.0 + np.exp(-(subir @ (z / (1.0 + np.exp(-z))))))
    return (comp.reshape(HC, HS) * xn).mean(0)


def relativo(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cresta(x):
    return float(np.abs(x).max() / np.sqrt((x * x).mean()))


def int8_por_token(x):
    e = np.abs(x).max() / 127.0
    return np.clip(np.round(x / e), -127, 127) * e


def main():
    g = np.random.default_rng(SEMILLA)
    # Signos ANTES de la Hadamard (R^T x = H^T (s * x)), como rot_qk.py y sk_fwht.cu:
    # despues de la transformada no cambian la cresta.
    R = g.choice([-1.0, 1.0], HS)[:, None] * hadamard(HS)
    w = 0.3 * g.standard_normal((HC, HS))
    bajar = g.standard_normal((RANGO, HC * HS)) / np.sqrt(HC * HS)
    subir = g.standard_normal((HC * HS, RANGO))
    W = g.standard_normal((2 * HS, HS)) / np.sqrt(HS)

    h = g.standard_normal((HC, HS))
    masivos = g.choice(HS, 3, replace=False)
    h[:, masivos] *= 40.0

    x = mezcla(h, w, bajar, subir)

    # A. Residuo rotado: h' = h R. Lo unico que se puede hornear es la parte lineal
    #    (bajar' = bajar (I x R)); el peso de la norma y la compuerta siguen por canal.
    bajar_r = (bajar.reshape(RANGO, HC, HS) @ R).reshape(RANGO, HC * HS)
    for nombre, peso in (
        ("con el peso de la norma", w),
        ("sin peso de la norma", 0.0 * w),
    ):
        ref = mezcla(h, peso, bajar, subir) @ R
        rot = mezcla(h @ R, peso, bajar_r, subir)
        print(f"A. residuo rotado, {nombre}: error relativo {relativo(rot, ref):.3f}")

    # B. Entrada rotada: exacta.
    y = W @ x
    y_rot = (W @ R) @ (R.T @ x)
    print(f"B. entrada rotada: error relativo {relativo(y_rot, y):.2e}")

    # C. Cresta y error de la lineal con la entrada en int8 por token.
    xr = R.T @ x
    e0 = relativo(W @ int8_por_token(x), y)
    e1 = relativo((W @ R) @ int8_por_token(xr), y)
    c0, c1 = cresta(x), cresta(xr)
    print(f"C. cresta {c0:.1f} -> {c1:.1f}; error int8 {e0:.4f} -> {e1:.4f}")

    assert relativo(y_rot, y) < 1e-12
    assert c1 < c0 and e1 < e0


if __name__ == "__main__":
    main()
