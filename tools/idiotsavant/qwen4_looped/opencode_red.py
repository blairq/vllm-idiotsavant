"""La red de una sesion de opencode_q4.py: el unico camino de la caja al servidor.

La caja (pensar_caja.armar) no tiene red: su loopback es propio. Se cruza por un
socket unix montado adentro:

    opencode (caja) -> 127.0.0.1:PUERTO (relevo, adentro) -> socket unix
        -> Grabador (afuera) -> servidor vLLM (http://127.0.0.1:8010)

El ``Grabador`` es un proxy HTTP sobre el socket que deja cada pedido y su respuesta
en un jsonl (el cuerpo del pedido tal cual, el SSE crudo y la respuesta rearmada:
contenido, razonamiento, llamadas de herramientas, finish_reason, uso). No guarda
cabeceras: ni la clave ficticia de la caja ni la real del servidor (``poner_clave``,
que reemplaza la ficticia solo en el pedido hacia el servidor) quedan escritas.

A cada ``/v1/chat/completions`` le agrega ``return_token_ids: true`` (extension de
vLLM: cada trozo trae ``token_ids``) si el cliente no lo pidio; guarda los ids en el
SSE crudo y en la respuesta rearmada (``token_ids`` y ``piezas``: texto e ids de
cada trozo) y se los devuelve al cliente en ``null``, como sin el pedido: opencode ve
lo mismo que sin grabador. Sirve para saber si un ``<tool_call>`` fue el token de
control o texto.

Adentro de la caja corre este mismo archivo, solo con la biblioteca estandar y con
``python -I``::

    python -I opencode_red.py dentro SOCKET PUERTO -- opencode run ...

que levanta el relevo, corre el comando y sale con su codigo.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

TOPE_PEDIDO = 3600.0
SIN_PASAR = {"host", "connection", "content-length", "transfer-encoding",
             "accept-encoding", "keep-alive"}
# Clave real del servidor (un servidor con --api-key, p. ej. el engine del RSI del
# repo del modelo):
# la pone el proceso de afuera al correr (``poner_clave``) y el Grabador la manda
# SOLO en la cabecera hacia el servidor. No entra a la caja (opencode sigue con la
# ficticia), no va al entorno de ningún proceso y no se graba (el jsonl no guarda
# cabeceras).
_CLAVE: list[str] = []


def poner_clave(clave: str | None) -> None:
    _CLAVE[:] = [clave] if clave else []


def cabecera_clave() -> dict[str, str]:
    return {"Authorization": f"Bearer {_CLAVE[0]}"} if _CLAVE else {}


# ------------------------------------------------------------ respuesta rearmada

def _sumar_llamadas(llamadas: dict[int, dict], deltas: list[dict]) -> None:
    for d in deltas or []:
        i = d.get("index", len(llamadas))
        ll = llamadas.setdefault(i, {"id": None, "name": "", "arguments": ""})
        if d.get("id"):
            ll["id"] = d["id"]
        f = d.get("function") or {}
        if f.get("name"):
            ll["name"] += f["name"]
        if f.get("arguments") is not None:
            a = f["arguments"]
            ll["arguments"] += a if isinstance(a, str) else json.dumps(a)


def rearmar(cuerpo: bytes) -> dict:
    """La respuesta de /v1/chat/completions rearmada desde el SSE (o el JSON entero):
    ``content``, ``reasoning``, ``tool_calls`` (nombre y argumentos como texto, tal
    como llegaron), ``finish_reason``, ``usage`` y ``error`` si el servidor lo
    mando."""
    texto = cuerpo.decode("utf-8", errors="replace")
    out = {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": None,
           "usage": None, "error": None}
    llamadas: dict[int, dict] = {}
    trozos: list[dict] = []
    if texto.lstrip().startswith("{"):
        try:
            trozos = [json.loads(texto)]
        except ValueError:
            out["error"] = "respuesta que no es JSON"
    else:
        for linea in texto.splitlines():
            if not linea.startswith("data:"):
                continue
            dato = linea[5:].strip()
            if not dato or dato == "[DONE]":
                continue
            try:
                trozos.append(json.loads(dato))
            except ValueError:
                out["error"] = f"trozo SSE que no es JSON: {dato[:80]}"
    ids: list[int] = []
    piezas: list[dict] = []
    for t in trozos:
        if t.get("error"):
            out["error"] = t["error"]
        if t.get("usage"):
            out["usage"] = t["usage"]
        for c in t.get("choices") or []:
            d = c.get("delta") or c.get("message") or {}
            out["content"] += d.get("content") or ""
            razon = d.get("reasoning_content") or d.get("reasoning") or ""
            out["reasoning"] += razon
            if isinstance(c.get("token_ids"), list):
                ids += c["token_ids"]
                campo = ("tool_calls" if d.get("tool_calls") else "content"
                         if d.get("content") else "reasoning" if razon else "-")
                piezas.append({"campo": campo, "texto": d.get("content") or razon,
                               "ids": c["token_ids"]})
            _sumar_llamadas(llamadas, [
                {**x, "index": x.get("index", i)}
                for i, x in enumerate(d.get("tool_calls") or [])])
            if c.get("finish_reason"):
                out["finish_reason"] = c["finish_reason"]
    out["tool_calls"] = [llamadas[i] for i in sorted(llamadas)]
    if piezas:
        out["token_ids"] = ids
        out["piezas"] = piezas
    return out


IDS = "return_token_ids"


def pedir_ids(cuerpo: bytes) -> tuple[bytes, bool]:
    """El pedido con ``return_token_ids: true`` (si no lo traia): (cuerpo, si se
    agrego)."""
    try:
        d = json.loads(cuerpo)
    except ValueError:
        return cuerpo, False
    if not isinstance(d, dict) or IDS in d:
        return cuerpo, False
    d[IDS] = True
    return json.dumps(d).encode(), True


def _sin_ids(d: dict) -> dict:
    """Los ids que agrego el pedido, vueltos a ``null`` (como manda vLLM sin
    ``return_token_ids``)."""
    if d.get("prompt_token_ids") is not None:
        d["prompt_token_ids"] = None
    for c in d.get("choices") or []:
        if isinstance(c, dict) and c.get("token_ids") is not None:
            c["token_ids"] = None
    return d


def limpiar_linea(linea: bytes) -> bytes:
    """Una linea del SSE sin los ids (las que no son ``data: {...}``, igual)."""
    if not linea.startswith(b"data:"):
        return linea
    dato = linea[5:].strip()
    if not dato.startswith(b"{"):
        return linea
    try:
        d = json.loads(dato)
    except ValueError:
        return linea
    fin = linea[len(linea.rstrip(b"\r\n")):]
    return b"data: " + json.dumps(_sin_ids(d)).encode() + fin


def limpiar_json(cuerpo: bytes) -> bytes:
    try:
        d = json.loads(cuerpo)
    except ValueError:
        return cuerpo
    return json.dumps(_sin_ids(d)).encode() if isinstance(d, dict) else cuerpo


# ------------------------------------------------------------ el proxy (afuera)

class _Manejador(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "_ServidorUnix"

    def log_message(self, *args) -> None:  # client_address es '' en un socket unix
        pass

    def do_GET(self) -> None:
        self._pasar()

    def do_POST(self) -> None:
        self._pasar()

    def _pasar(self) -> None:
        g = self.server.grabador
        largo = int(self.headers.get("Content-Length") or 0)
        cuerpo = self.rfile.read(largo) if largo else b""
        t0 = time.time()
        u = urlsplit(g.destino)
        con = http.client.HTTPConnection(u.hostname, u.port or 80,
                                         timeout=g.tope)
        cab = {k: v for k, v in self.headers.items() if k.lower() not in SIN_PASAR}
        if _CLAVE:
            cab = {k: v for k, v in cab.items() if k.lower() != "authorization"}
            cab.update(cabecera_clave())
        crudo = bytearray()
        estado = 0
        enviado, agregado = cuerpo, False
        if (g.con_ids and self.command == "POST"
                and self.path.rstrip("/").endswith("/chat/completions")):
            enviado, agregado = pedir_ids(cuerpo)
        try:
            con.request(self.command, self.path, body=enviado or None, headers=cab)
            r = con.getresponse()
            estado = r.status
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in SIN_PASAR:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            sse = "event-stream" in (r.getheader("Content-Type") or "")
            resto = b""

            def mandar(b: bytes) -> None:
                if b:
                    self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                    self.wfile.flush()

            while True:
                trozo = r.read1(65536)
                if not trozo:
                    break
                crudo += trozo
                if not agregado:
                    mandar(trozo)
                elif sse:
                    resto += trozo
                    *lineas, resto = resto.split(b"\n")
                    mandar(b"".join(limpiar_linea(x + b"\n") for x in lineas))
            if agregado:
                mandar(limpiar_linea(resto) if sse else limpiar_json(bytes(crudo)))
            self.wfile.write(b"0\r\n\r\n")
        except (OSError, http.client.HTTPException) as e:
            if not estado:
                self.send_error(502, f"proxy: {e}")
            crudo += f"\n[proxy: {type(e).__name__}: {e}]".encode()
        finally:
            con.close()
            g.anotar(self.command, self.path, cuerpo, estado, bytes(crudo),
                     time.time() - t0, agregado)


class _ServidorUnix(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    grabador: "Grabador"


class Grabador:
    """Proxy HTTP en ``socket_ruta`` hacia ``destino``; cada pedido va a ``jsonl``."""

    def __init__(self, socket_ruta: str, destino: str, jsonl: str,
                 tope: float = TOPE_PEDIDO, con_ids: bool = True) -> None:
        self.destino = destino.rstrip("/")
        self.con_ids = con_ids
        self.jsonl = jsonl
        self.tope = tope
        self.n = 0
        self._cerrojo = threading.Lock()
        if os.path.exists(socket_ruta):
            os.unlink(socket_ruta)
        self._srv = _ServidorUnix(socket_ruta, _Manejador)
        self._srv.grabador = self
        self._hilo = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "Grabador":
        self._hilo.start()
        return self

    def __exit__(self, *exc) -> None:
        self._srv.shutdown()
        self._srv.server_close()

    def anotar(self, metodo: str, ruta: str, cuerpo: bytes, estado: int,
               crudo: bytes, segundos: float, ids: bool = False) -> None:
        try:
            pedido = json.loads(cuerpo) if cuerpo else None
        except ValueError:
            pedido = {"_crudo": cuerpo.decode("utf-8", errors="replace")}
        fila = {"metodo": metodo, "ruta": ruta, "estado": estado,
                "segundos": round(segundos, 3), "pedido": pedido,
                "agregado": {IDS: True} if ids else {}}
        if ruta.endswith("/chat/completions"):
            fila["respuesta"] = rearmar(crudo)
            fila["sse"] = crudo.decode("utf-8", errors="replace")
        else:
            fila["cuerpo"] = crudo.decode("utf-8", errors="replace")[:20000]
        with self._cerrojo:
            self.n += 1
            fila = {"n": self.n, "t": time.time(), **fila}
            with open(self.jsonl, "a") as f:
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")


def leer_jsonl(ruta) -> list[dict]:
    out = []
    try:
        with open(ruta, errors="replace") as f:
            for linea in f:
                try:
                    out.append(json.loads(linea))
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return out


# ------------------------------------------------------------ el relevo (adentro)

async def _pasar(lector, escritor) -> None:
    try:
        while True:
            trozo = await lector.read(65536)
            if not trozo:
                break
            escritor.write(trozo)
            await escritor.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        escritor.close()


def relevo(puerto: int, socket_ruta: str, listo: threading.Event) -> None:
    """127.0.0.1:``puerto`` -> ``socket_ruta``, cada conexion en los dos sentidos."""

    async def una(lector, escritor):
        try:
            ul, ue = await asyncio.open_unix_connection(socket_ruta)
        except OSError:
            escritor.close()
            return
        await asyncio.gather(_pasar(lector, ue), _pasar(ul, escritor))

    async def principal():
        srv = await asyncio.start_server(una, "127.0.0.1", puerto)
        listo.set()
        async with srv:
            await srv.serve_forever()

    asyncio.run(principal())


def dentro(socket_ruta: str, puerto: int, argv: list[str]) -> int:
    listo = threading.Event()
    threading.Thread(target=relevo, args=(puerto, socket_ruta, listo),
                     daemon=True).start()
    if not listo.wait(10):
        print("opencode_red: el relevo no levanto", file=sys.stderr)
        return 3
    with socket.create_connection(("127.0.0.1", puerto), timeout=5):
        pass
    return subprocess.call(argv)


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] != "dentro" or sys.argv[4] != "--":
        raise SystemExit("uso: opencode_red.py dentro SOCKET PUERTO -- COMANDO...")
    sys.exit(dentro(sys.argv[2], int(sys.argv[3]), sys.argv[5:]))
