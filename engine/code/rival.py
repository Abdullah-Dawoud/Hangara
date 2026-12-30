"""The 30 sentences and the video clips through the public demo of the 23 MB Egyptian model."""
import json
import sys
import time
import urllib.request

import numpy as np

from geem import CLIPS
from judge import load
from masri import ROOT
from tune import LINES, Listener, score

sys.stdout.reconfigure(encoding="utf-8")
HOST = "https://oddadmix-tiny-voca-neural-egyptian-code-switching.hf.space"
B = HOST + "/gradio_api"
out = ROOT / "data" / "rival"
out.mkdir(exist_ok=True)


def ask(text, voice, speed=1.0):
    q = json.dumps({"data": [text, voice, speed]}).encode()
    e = json.load(urllib.request.urlopen(urllib.request.Request(B + "/call/speak", q, {"Content-Type": "application/json"}), timeout=60))["event_id"]
    s = urllib.request.urlopen(f"{B}/call/speak/{e}", timeout=120).read().decode()
    if "event: complete" not in s:
        raise RuntimeError(s[-300:])
    d = json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0])
    u = next(x["url"] for x in d if isinstance(x, dict) and x.get("url"))
    assert u.startswith(HOST), u
    return urllib.request.urlopen(u, timeout=60).read(), [x for x in d if not isinstance(x, dict)]


if __name__ == "__main__":
    jobs = {f"{v[0].lower()}-{i:02d}": (t, v) for i, t in enumerate(LINES) for v in (("Male", "Female")[i % 2],)}
    jobs |= {k: (t.replace("<laugh> ", "").replace("<sigh> ", ""), "Female" if v[0] == "F" else "Male") for k, (v, t) in CLIPS.items()}
    t0, extra = time.time(), None
    for k, (t, v) in jobs.items():
        p = out / f"{k}.wav"
        if p.exists():
            continue
        try:
            d, x = ask(t, v)
            assert d[:4] == b"RIFF", d[:12]
            p.write_bytes(d)
            extra = extra or x
        except Exception as x:
            print(k, "failed", str(x)[:300])
            break
    print("made in %.0fs" % (time.time() - t0), "extra:", str(extra)[:300])
    ear = Listener()
    fs = [p for p in sorted(out.glob("?-??.wav"))]
    h = ear([load(f) for f in fs])
    e = score([LINES[int(f.stem[-2:])] for f in fs], h)
    for f, a, b in zip(fs, h, e):
        if b:
            print("%-5s %5.1f  %s -> %s" % (f.stem, b, LINES[int(f.stem[-2:])], a))
    print("letters wrong %.1f%% (+-%.1f) n=%d, all right: %d" % (e.mean(), e.std() / len(e) ** 0.5, len(e), (e == 0).sum()))
    for k in CLIPS:
        if (out / f"{k}.wav").exists():
            y = load(out / f"{k}.wav")
            print(k, "%.1fs" % (len(y) / 16000), ear([y])[0])
