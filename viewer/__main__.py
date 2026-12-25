"""Local website to replay clips with the tracking drawn on top.

    python -m viewer            then open http://localhost:8765

Only this computer can reach it: it listens on 127.0.0.1, because it shows camera footage.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import prepare
from .about import about
from .jobs import Job
from .prepare import ROOT

PAGE = Path(__file__).with_name("index.html")
JOB = Job()


def clips() -> dict[str, dict]:
    ready = (f for f in sorted(prepare.DATA.glob("*.json"))
             if f.with_suffix(".mp4").exists() and prepare.models(f.stem))
    out = {f.stem: json.loads(f.read_text()) | {"models": prepare.models(f.stem)} for f in ready}
    for about in out.values():
        about.pop("source", None)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        # refuse other host names, so no web page elsewhere can read the footage
        if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in ("localhost", "127.0.0.1"):
            return self._send(403, b"open this as http://localhost", "text/plain")
        path = urlsplit(self.path).path
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/clips":
            return self._send(200, json.dumps({"clips": list(clips().values()),
                                               "can_run": list(prepare.files())}).encode())
        if m := re.fullmatch(r"/api/model/([\w .-]+)", unquote(path)):
            if not (file := prepare.files().get(m[1])):
                return self._send(404, b"no such model file", "text/plain")
            try:
                return self._send(200, json.dumps(about(file)).encode())
            except Exception as e:         # broken or half-copied file: say so on the page
                return self._send(500, str(e)[:300].encode(), "text/plain; charset=utf-8")
        if path == "/api/job":
            return self._send(200, json.dumps(JOB.state).encode())
        m = re.fullmatch(r"/(api/tracks|video)/([\w-]+)", path)
        if not m or m[2] not in clips():
            return self._send(404, b"not found", "text/plain")
        if m[1] == "video":
            return self._video(prepare.DATA / f"{m[2]}.mp4")
        known = prepare.models(m[2])
        model = parse_qs(urlsplit(self.path).query).get("model", known)[0]
        if model not in known:
            return self._send(404, b"no recording of this clip by that model", "text/plain")
        run = subprocess.run([sys.executable, "-m", "viewer.tracks", m[2], model], cwd=ROOT,
                             capture_output=True)
        if run.returncode:                 # show the tracker's own error on the page
            return self._send(500, run.stderr[-3000:], "text/plain; charset=utf-8")
        self._send(200, run.stdout)

    def do_POST(self) -> None:
        # a page elsewhere can send a POST here without reading the answer, so check who asks
        host = self.headers.get("Host") or ""
        if (host.rsplit(":", 1)[0] not in ("localhost", "127.0.0.1")
                or self.headers.get("Origin") != f"http://{host}"):
            return self._send(403, b"only the site itself may do this", "text/plain")
        url = urlsplit(self.path)
        if url.path == "/api/stop":
            JOB.stop()
            return self._send(200, json.dumps(JOB.state).encode())
        m, known = re.fullmatch(r"/api/run/([\w-]+)", url.path), clips()
        query = parse_qs(url.query)
        model = query.get("model", [""])[0]
        if not m or m[1] not in known or model not in prepare.files():
            return self._send(404, b"not found", "text/plain")
        if model in known[m[1]]["models"] and "again" not in query:
            return self._send(409, b"already done", "text/plain")
        if why := JOB.start(m[1], model, known[m[1]]["camera"]):
            return self._send(409, why.encode(), "text/plain; charset=utf-8")
        self._send(202, json.dumps(JOB.state).encode())

    def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _video(self, file: Path) -> None:
        """Browsers ask for pieces of a video when you jump around in it."""
        size = file.stat().st_size
        start, end, code = 0, size - 1, 200
        if m := re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or ""):
            if m[1]:
                start, end = int(m[1]), min(int(m[2] or end), end)
            elif m[2]:
                start = max(0, size - int(m[2]))
            code = 206
        if start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            return self.end_headers()
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        left = end - start + 1
        try:
            with file.open("rb") as f:
                f.seek(start)
                while left and (part := f.read(min(1 << 18, left))):
                    self.wfile.write(part)
                    left -= len(part)
        except (BrokenPipeError, ConnectionResetError):
            pass                           # the browser jumped elsewhere

    def log_message(self, *a) -> None:
        pass


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    if not clips():
        raise SystemExit("No clips yet. First run: python -m viewer.prepare CLIP [CLIP ...]")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())     # so a run does not go on alone
    print(f"Open http://localhost:{a.port}    (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        JOB.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
