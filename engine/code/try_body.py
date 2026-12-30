"""Act every flat line, check the words survive, and measure how far each mood moved from the flat reading."""
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from base_lines import LINES, SAME
from body import act, study
from masri import ROOT
from tune import Listener, score

sys.stdout.reconfigure(encoding="utf-8")
SRC, OUT = ROOT / "data" / "flat", ROOT / "data" / "body"
OUT.mkdir(exist_ok=True)
jobs, t0, sec = [], time.time(), 0
for w in "mf":
    for k, t in LINES.items():
        jobs.append((f"{w}-{k}", f"{w}-{k}", k, t))
        jobs.append((f"{w}-same-{k}", f"{w}-same", k, SAME))
pick = sys.argv[1:]
jobs = [j for j in jobs if not pick or any(p in j[0] for p in pick)]
wav = []
for name, src, k, t in jobs:
    y, sr = sf.read(SRC / f"{src}.wav")
    x = act(y, sr, k)
    sec += len(x) / sr
    sf.write(OUT / f"{name}.wav", x, sr)
    wav.append((x, sr, y))
print("acted %.0f s of sound in %.0f s" % (sec, time.time() - t0))
ear = Listener()
h = ear([resample_poly(x, 2, 3) if sr == 24000 else resample_poly(x, 160, sr // 100) for x, sr, _ in wav])
flat = ear([resample_poly(y, 2, 3) if sr == 24000 else resample_poly(y, 160, sr // 100) for _, sr, y in wav])
e, e0 = score([j[3] for j in jobs], h), score([j[3] for j in jobs], flat)
for (name, _, k, t), a, b, c, (x, sr, y) in zip(jobs, h, e, e0, wav):
    try:
        q, q0 = study(x, sr), study(y, sr)
        r = lambda s: np.percentile(s["l"][s["on"]], 95) - np.percentile(s["l"][s["on"]], 5)
        extra = "pitch %+.1f  range %.1f->%.1f  len %.1f->%.1f" % (q["mid"] - q0["mid"], r(q0), r(q), len(y) / sr, len(x) / sr)
    except Exception:
        extra = "(no folds) len %.1f->%.1f" % (len(y) / sr, len(x) / sr)
    print("%-20s wrong %5.1f (flat %4.1f) %s | %s" % (name, b, c, extra, a if b else "ok"))
print("letters wrong: acted %.1f%%, flat %.1f%%" % (e.mean(), e0.mean()))
