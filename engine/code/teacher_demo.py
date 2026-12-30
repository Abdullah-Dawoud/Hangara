"""A few Egyptian sentences from the public VoxCPM2 demo, made on its servers from described (not copied) voices."""
import json
import sys
import time
import urllib.request
from pathlib import Path

from masri import ROOT
from tune import LINES

sys.stdout.reconfigure(encoding="utf-8")
B = "https://openbmb-voxcpm-demo.hf.space/gradio_api"
VOICES = {
    "man": "Egyptian man in his thirties from Cairo, warm clear voice, natural friendly Egyptian Arabic accent",
    "woman": "Young Egyptian woman from Cairo, clear lively voice, natural Egyptian Arabic accent",
}
out = ROOT / "data" / "teacher_demo"
out.mkdir(parents=True, exist_ok=True)


def ask(text, voice):
    q = json.dumps({"data": [text, voice, None, False, "", 2.0, False, False]}).encode()
    r = urllib.request.Request(B + "/call/generate", q, {"Content-Type": "application/json"})
    e = json.load(urllib.request.urlopen(r, timeout=60))["event_id"]
    s = urllib.request.urlopen(f"{B}/call/generate/{e}", timeout=240).read().decode()
    if "event: complete" not in s:
        raise RuntimeError(s[-300:])
    return json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0])[0]["url"]


for i in range(8):
    who = list(VOICES)[i % 2]
    p, t = out / f"{i:02d}_{who}.wav", time.time()
    if p.exists():
        continue
    try:
        u = ask(LINES[i], VOICES[who])
        assert u.startswith("https://openbmb-voxcpm-demo.hf.space/"), u
        p.write_bytes(urllib.request.urlopen(u, timeout=60).read())
        print(p.name, round(p.stat().st_size / 1e3), "KB", "%.1fs" % (time.time() - t), flush=True)
    except Exception as x:
        print(i, "stopped:", str(x)[:300])
        break
