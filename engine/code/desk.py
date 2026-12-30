"""Hands sentences to the demo page open in the browser and keeps the sound it makes. This machine only.

python desk.py jobs.json out_folder
"""
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

jobs, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SITE = "https://supertone-supertonic-3.static.hf.space"


class Desk(BaseHTTPRequestHandler):
    def head(self, code=200):
        self.send_response(code)
        for k, v in (("Access-Control-Allow-Origin", SITE), ("Access-Control-Allow-Headers", "content-type"),
                     ("Access-Control-Allow-Private-Network", "true"), ("Content-Type", "application/json; charset=utf-8")):
            self.send_header(k, v)
        self.end_headers()

    def do_OPTIONS(self):
        self.head(204)

    def do_GET(self):
        self.head()
        self.wfile.write(jobs.read_bytes())

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        name = parse_qs(urlparse(self.path).query).get("id", [""])[0]
        if self.headers.get("Origin") != SITE or not re.fullmatch(r"[\w-]{1,60}", name) or n > 20_000_000:
            return self.head(400)
        d = self.rfile.read(n)
        if d[:4] != b"RIFF":
            return self.head(400)
        (out / f"{name}.wav").write_bytes(d)
        self.head()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", 8765), Desk).serve_forever()
