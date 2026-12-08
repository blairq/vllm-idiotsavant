"""La plantilla del Qwen4 es la oficial, byte a byte (DECISIONES fila 44): los dos
archivos de la codificacion de chat (``encoding_qwen4.py``, ``tokenization_qwen4.py``)
del tokenizer servido y de los checkpoints tienen la huella de los de
huggingface.co/Qwen/Qwen4-35B-A3B (main e45bb9529f, git blob ids comprobados el
2026-12-07)."""

import hashlib

import pytest

import candado_gpu

OFICIAL = {
    "encoding_qwen4.py":
        "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py":
        "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}
# git hash-object de los mismos archivos = "oid" de la API de Hugging Face
BLOB_HF = {
    "encoding_qwen4.py": "ab094b2bfaa3c499007664ae8722eeaac3740ed6",
    "tokenization_qwen4.py": "b2dbd06411f0e0de33f78b4f2e3bd649dc60f638",
}
CARPETAS = ("q4-tok-oficial", "q4-w4", "q4-w4r368-ple4")


def blob(datos: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(datos) + datos).hexdigest()


@pytest.mark.parametrize("carpeta", CARPETAS)
def test_plantilla_igual_a_la_oficial(carpeta):
    d = candado_gpu.datos() / carpeta
    if not d.exists():
        pytest.skip(f"sin {d}")
    for nombre, huella in OFICIAL.items():
        datos = (d / nombre).read_bytes()
        assert hashlib.sha256(datos).hexdigest() == huella, (carpeta, nombre)
        assert blob(datos) == BLOB_HF[nombre], (carpeta, nombre)
