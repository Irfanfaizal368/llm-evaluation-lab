"""Local dashboard. Fresh inferences are opt-in and restricted to packaged tickets."""

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from benchmark import (
    ROOT,
    RATES,
    RECORDS,
    evaluate,
    predict,
    read_report,
    unique_fields,
)

WEB = ROOT / "web"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}


def enrich(name, report):
    return {**report, **evaluate(report, name), "records": RECORDS}


class Dashboard(BaseHTTPRequestHandler):
    def send(self, content, status=200, mime="application/json"):
        data = content if isinstance(content, bytes) else json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; base-uri 'none'; object-src 'none'",
        )
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ASSETS:
            filename, mime = ASSETS[path]
            return self.send((WEB / filename).read_bytes(), mime=mime)
        for name in ("pilot", "challenge"):
            if path in (f"/api/{name}", f"/api/{name}.json"):
                return self.send(
                    {**self.server.runs[name], "live": bool(self.server.key)}
                )
            if path == f"/{name}.json":
                return self.send(self.server.archives[name])
        self.send({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path != "/api/recheck" or not self.server.key:
            return self.send({"error": "Live comparison disabled"}, 403)
        if self.headers.get("Content-Type") != "application/json":
            return self.send({"error": "Expected JSON"}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256:
                raise ValueError()
            body = json.loads(self.rfile.read(length), object_pairs_hook=unique_fields)
            if not isinstance(body, dict) or set(body) != {"id"}:
                raise ValueError()
            case = self.server.tickets[body["id"]]
        except (TypeError, KeyError, ValueError):
            return self.send({"error": "Select a valid ticket"}, 400)
        with self.server.lock:
            if time.monotonic() < self.server.next_request:
                return self.send(
                    {"error": "Please wait five seconds between comparisons."}, 429
                )
            self.server.next_request = time.monotonic() + 5
        try:
            pair = {m: predict(case, m, self.server.key) for m in RATES}
            if any("error" in r for r in pair.values()):
                raise RuntimeError()
            self.send(pair)
        except RuntimeError:
            self.send(
                {"error": "Comparison incomplete. Archived results are unchanged."}, 502
            )


def dashboard(port, key=None):
    archives = {
        name: read_report(WEB / f"{name}.json") for name in ("challenge", "pilot")
    }
    runs = {name: enrich(name, raw) for name, raw in archives.items()}
    tickets = [c for r in runs.values() for c in r["cases"]]
    if len({c["id"] for c in tickets}) != len(tickets):
        raise ValueError("Case IDs must be unique across runs")
    server = ThreadingHTTPServer(("127.0.0.1", port), Dashboard)
    server.archives = archives
    server.runs = runs
    server.tickets = {c["id"]: c for c in tickets}
    server.key = key
    server.lock = threading.Lock()
    server.next_request = 0
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8340)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    key = os.getenv("GROQ_API_KEY") if args.live else None
    if args.live and not key:
        parser.error("Live rechecks require GROQ_API_KEY")
    with dashboard(args.port, key) as app:
        print(f"Listening on http://127.0.0.1:{app.server_port}", flush=True)
        app.serve_forever()
