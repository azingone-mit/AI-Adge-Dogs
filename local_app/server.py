"""Shelter Copilot, local app.   python local_app/server.py   then open http://127.0.0.1:8765

Everything except a live agent run is computed on this machine for free (predictions are precomputed;
the budget optimizer, fact check and replays run locally). A live run calls the Anthropic API and stops
at a hard cost cap."""
import json, os, sys, threading, time, uuid, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("COPILOT_WORKER_MODEL", "claude-haiku-5-5")   # bios and photo reviews: tested better and 20x cheaper
os.environ.setdefault("COPILOT_JUDGE_MODEL", "claude-haiku-5-5")
import engine                                                        # noqa: E402

PORT = int(os.environ.get("PORT", 8765))
STATIC = HERE / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".jpg": "image/jpeg",
         ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self._send(200, (STATIC / "index.html").read_bytes(), TYPES[".html"])
            if u.path.startswith("/static/") or u.path.startswith("/photos/"):
                base = STATIC if u.path.startswith("/static/") else engine.PHOTOS
                f = (base / Path(u.path).name).resolve()
                if f.parent != base.resolve() or not f.exists():
                    return self._send(404, {"error": "not found"})
                return self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))
            if u.path == "/api/home":
                return self._send(200, engine.home())
            if u.path == "/api/shelter":
                return self._send(200, engine.shelter_view(q["name"]))
            if u.path == "/api/run":
                return self._send(200, engine.replay(int(q["i"])))
            if u.path == "/api/live/stream":
                return self._stream(q["id"])
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            b = self._body()
            if u.path == "/api/plan":
                return self._send(200, engine.plan(b["shelter"], float(b["budget"]), b.get("welfare_mode", "separate")))
            if u.path == "/api/check":
                return self._send(200, engine.check(b["shelter"], b["pet_id"], b.get("text", "")))
            if u.path == "/api/key":
                return self._send(200, engine.set_key(b.get("key", "")))
            if u.path == "/api/live":
                return self._send(200, engine.start_live(b["shelter"], float(b["budget"]), b.get("note", ""),
                                                         bool(b.get("bilingual")), float(b.get("cap", engine.DEFAULT_CAP))))
            if u.path == "/api/live/stop":
                return self._send(200, engine.stop_live(b["id"]))
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def _stream(self, run_id):
        """Server-sent events: each tool call, the running cost, then the finished result."""
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store"); self.end_headers()
        sent = 0
        while True:
            job = engine.JOBS.get(run_id)
            if not job:
                break
            evs = job["events"]
            while sent < len(evs):
                self.wfile.write(f"data: {json.dumps(evs[sent], default=str)}\n\n".encode()); sent += 1
            self.wfile.flush()
            if job["done"] and sent >= len(evs):
                break
            time.sleep(0.4)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Shelter Copilot is running at {url}  (Ctrl+C to stop)")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
