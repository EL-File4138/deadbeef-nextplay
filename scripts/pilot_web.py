#!/usr/bin/env python3
"""Loopback transport for the NextPlay continuation CLI."""

import argparse
import json
import secrets
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def make_server(store, port, binary="nextplay-mer"):
    token = secrets.token_urlsafe(32)

    def invoke(command, *args):
        return subprocess.run(
            [binary, command, store, *args], check=True, capture_output=True, timeout=60
        ).stdout

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body=b"{}", mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Switching tracks cancels the previous media request.

        def allowed(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.allowed():
                return self.send(403)
            if self.path == "/favicon.ico":
                return self.send(204, b"")
            assets = {
                "/": ("pilot.html", "text/html; charset=utf-8"),
                "/pilot.js": ("pilot.js", "text/javascript"),
                "/pilot.css": ("pilot.css", "text/css"),
            }
            if self.path in assets:
                name, mime = assets[self.path]
                data = Path(__file__).with_name(name).read_bytes()
                return self.send(200, data.replace(b"__TOKEN__", token.encode()), mime)
            if self.path.startswith("/audio/"):
                try:
                    q, slot, role = self.path[7:].split("/")
                    return self.send(
                        200, invoke("audio", str(int(q)), slot, role), "audio/wav"
                    )
                except (ValueError, OSError, subprocess.SubprocessError):
                    return self.send(404)
            self.send(404)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if (
                not self.allowed()
                or self.headers.get("Origin") != origin
                or self.headers.get("X-Pilot-Token") != token
            ):
                return self.send(403)
            if self.path not in ("/ask", "/radio", "/answer"):
                return self.send(404)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError()
                data = json.loads(self.rfile.read(size))
                if self.path == "/answer":
                    invoke("answer", str(int(data["query"])), str(data["answer"]))
                    return self.send(200)
                fields = invoke(self.path[1:]).decode().strip().split("\t")
                result = dict(zip(("phase", "query", "number", "reason"), fields))
                self.send(200, json.dumps(result).encode())
            except (
                KeyError,
                TypeError,
                ValueError,
                OSError,
                subprocess.SubprocessError,
            ):
                self.send(
                    400,
                    b'{"error":"Request failed. Reload to resume the current trial."}',
                )

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--binary", default="nextplay-mer")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(args.store, args.port, args.binary) as server:
        print(f"NextPlay: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
