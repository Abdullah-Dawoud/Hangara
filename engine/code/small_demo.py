"""Test sentences through the public Supertonic 3 demo (runs on its server's CPU, one at a time).

python small_demo.py jobs.json out_folder
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HOST = "https://mlx-community-supertonic-3.hf.space"
B = HOST + "/gradio_api"


def ask(j):
    q = json.dumps({"data": [j["text"], j.get("lang", "ar"), j["voice"], j.get("steps", 8), j.get("speed", 1.0), j.get("seed", 1)]}).encode()
    r = urllib.request.Request(B + "/call/synthesize", q, {"Content-Type": "application/json"})
    e = json.load(urllib.request.urlopen(r, timeout=60))["event_id"]
    s = urllib.request.urlopen(f"{B}/call/synthesize/{e}", timeout=180).read().decode()
    if "event: complete" not in s:
        raise RuntimeError(s[-300:])
    d = json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0])
    return next(x["url"] for x in d if isinstance(x, dict) and x.get("url"))


if __name__ == "__main__":
    jobs, out = json.load(open(sys.argv[1], encoding="utf-8")), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t0, bad, made = time.time(), 0, 0
    for j in jobs:
        p = out / (j["id"] + ".wav")
        if p.exists():
            continue
        try:
            u = ask(j)
            assert u.startswith(HOST), u
            d = urllib.request.urlopen(u, timeout=60).read()
            assert d[:4] == b"RIFF", d[:12]
            p.write_bytes(d)
            made += 1
        except Exception as x:
            bad += 1
            print(j["id"], "failed:", str(x)[:300], flush=True)
            if bad > 3:
                break
    print("made", made, "in %.0fs" % (time.time() - t0))
