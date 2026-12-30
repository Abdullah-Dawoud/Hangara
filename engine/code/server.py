"""The engine as a small local web service that answers like ElevenLabs does, so that any program or AI that can talk to ElevenLabs can talk to it: only the address changes.

    python server.py [port]           http://127.0.0.1:8123   (this computer only)

    GET  /v1/voices
    POST /v1/text-to-speech/{voice}   {"text": "[sad] ...", "voice_settings": {"speed": 1, "style": 1}, "seed": 0}   -> mp3 (?output_format=wav for wav)
    POST /v1/sound-generation         {"text": "door slam"}                                                          -> mp3
    POST /studio                      a whole scene, as studio.py takes it, with "out": folder                      -> its timeline"""
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import soundfile as sf

ONE = threading.Lock()                                               # one mouth, one line at a time
VOICES = {"karim": "man, 38, deep and calm", "ziad": "young man, 22, quick", "nour": "young woman, 25", "hakim": "narrator, 55", "teta": "grandmother", "tota": "little girl"}


class Answer(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200, more=()):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), *more):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def sound(self, x, sr, q, notes=()):
        f, b = q.get("output_format", ["mp3"])[0], io.BytesIO()
        x = np.asarray(x, np.float32)
        wav = f.startswith(("wav", "pcm"))
        sf.write(b, x / max(1, np.abs(x).max() / .97), sr, format="WAV" if wav else "MP3")
        self.send(b.getvalue(), "audio/wav" if wav else "audio/mpeg", more=[("X-Notes", json.dumps(list(notes)))] if notes else ())

    def do_GET(self):
        if urlparse(self.path).path == "/v1/voices":
            self.send({"voices": [{"voice_id": k, "name": k, "description": v} for k, v in VOICES.items()]})
        else:
            self.send({"detail": __doc__}, code=404)

    def do_POST(self):
        u = urlparse(self.path)
        q, p = parse_qs(u.query), [unquote(s) for s in u.path.strip("/").split("/")]
        if "json" not in (self.headers.get("Content-Type") or ""):           # a web page must not be able to use it behind the user's back
            return self.send({"detail": "send Content-Type: application/json"}, code=415)
        try:
            a = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            with ONE:
                if p[:2] == ["v1", "text-to-speech"] and len(p) >= 3:
                    from nutq import called
                    from studio import throat
                    s = a.get("voice_settings") or {}
                    x, sr, _, r = throat().say(p[2], a["text"], a.get("mood", "normal"), called(a["text"]), pace=float(s.get("speed") or 1), force=float(s.get("style") or 1), take=int(a.get("seed") or 0))
                    return self.sound(x, sr, q, r.get("notes") or ())
                if p[:2] == ["v1", "sound-generation"]:
                    import nature
                    from studio import SR, check, spec
                    bad = check([{"fx": a["text"]}], {})
                    if bad:
                        raise ValueError(bad)
                    return self.sound(nature.sound(spec({"fx": a["text"]})) * .85, SR, q)
                if p == ["studio"]:
                    from studio import render
                    return self.send(render(a, a["out"])[1])
            self.send({"detail": __doc__}, code=404)
        except (ValueError, KeyError, TypeError) as e:
            self.send({"detail": f"{type(e).__name__}: {e}"}, code=400)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
    print(f"http://127.0.0.1:{port}  (close this window to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Answer).serve_forever()
