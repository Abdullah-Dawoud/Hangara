"""Sentences 0-11, plain and swapped spelling, one voice setting, same demo server; then check the harder clips."""
import json
import sys
import time
import urllib.request

from judge import load
from masri import ROOT
from small_more import CLIPS
from tune import LINES, Listener, score

B = "https://arjunbroepic-supertonic-3-cpu.hf.space/gradio_api"
out = ROOT / "data" / "spell12"
out.mkdir(exist_ok=True)
jobs = [j for j in json.load(open(ROOT / "data/jobs_spell.json", encoding="utf-8")) if not j["id"].startswith("marked")]
for j in jobs:
    p = out / (j["id"] + ".wav")
    if p.exists():
        continue
    try:
        q = json.dumps({"data": [j["text"], j["voice"], "Arabic"]}).encode()
        e = json.load(urllib.request.urlopen(urllib.request.Request(B + "/call/generate_speech", q, {"Content-Type": "application/json"}), timeout=60))["event_id"]
        s = urllib.request.urlopen(f"{B}/call/generate_speech/{e}", timeout=100).read().decode()
        u = next(x["url"] for x in json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0]) if isinstance(x, dict) and x.get("url"))
        assert u.startswith("https://arjunbroepic-supertonic-3-cpu.hf.space"), u
        p.write_bytes(urllib.request.urlopen(u, timeout=60).read())
        time.sleep(1)
    except Exception as x:
        print(j["id"], "failed", str(x)[:200])
        break
fs = sorted(out.glob("*.wav"))
ear = Listener()
h = ear([load(f) for f in fs])
e = score([LINES[int(f.stem[-2:])] for f in fs], h)
for f, t, x in zip(fs, h, e):
    print("%-9s %5.1f  %s -> %s" % (f.stem, x, LINES[int(f.stem[-2:])], t))
for k in ("plain", "swap"):
    v = [x for f, x in zip(fs, e) if f.stem.startswith(k)]
    print(k, "letters wrong %.1f%% (+-%.1f) n=%d" % (sum(v) / len(v), (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5 / len(v) ** 0.5, len(v)))
for k, (v, t) in CLIPS.items():
    y = load(ROOT / "data/small_more" / f"{k}.wav")
    print(k, "%.1fs" % (len(y) / 16000), ear([y])[0])
