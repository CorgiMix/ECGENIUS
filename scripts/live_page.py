"""Live view of the skill loop, only on this computer. Also replays a finished run.

Usage: .venv/Scripts/python.exe scripts/live_page.py [--port 8765] [--no-browser]
"""
import argparse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--page", type=Path, default=ROOT / "web/skill_loop.html"); ap.add_argument("--no-browser", action="store_true"); ap.add_argument("--events", type=Path, default=ROOT / "results/skill_loop/events.jsonl")
a = ap.parse_args()


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path); extra = {}
        if u.path == "/":
            body, kind = a.page.read_bytes(), "text/html; charset=utf-8"
        elif u.path == "/events":
            start = int(parse_qs(u.query).get("from", ["0"])[0]); data = a.events.read_bytes() if a.events.exists() else b""
            start = start if start <= len(data) else 0                       # a new run started: send it from the beginning
            body = data[start:data.rfind(b"\n") + 1]; kind, extra = "application/x-ndjson", {"X-Start": str(start), "X-Next": str(start + len(body))}
        else:
            self.send_error(404); return
        self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(("127.0.0.1", a.port), Page); url = f"http://127.0.0.1:{a.port}/"; print("Live page:", url, flush=True)
if not a.no_browser:
    webbrowser.open(url)
server.serve_forever()
