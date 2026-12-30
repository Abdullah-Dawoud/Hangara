"""The 30 test sentences spoken from the word memory: raw joins, then sung by the body."""
import sys
import time

import soundfile as sf
from scipy.signal import resample_poly

from masri import ROOT
from memory import Memory
from tune import LINES, Listener, score

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "mem"
OUT.mkdir(exist_ok=True)
m, raw, sung, miss, t0 = Memory(), [], [], [], time.time()
for i, t in enumerate(LINES):
    y, sr, _, q = m.flat(t)
    raw.append(y); miss.append(q)
    x, _ = m.say(t)
    sung.append(x)
    sf.write(OUT / f"m-{i:02d}.wav", x, sr)
    sf.write(OUT / f"raw-{i:02d}.wav", y, sr)
sec = sum(map(len, sung)) / sr
print("%.0f s of speech in %.1f s" % (sec, time.time() - t0))
ear = Listener()
a, b = (ear([resample_poly(x, 2, 3) for x in q]) for q in (raw, sung))
ea, eb = score(LINES, a), score(LINES, b)
for i, t in enumerate(LINES):
    print("%02d raw %5.1f sung %5.1f | %s -> %s | %s" % (i, ea[i], eb[i], t, b[i], "; ".join(w + "=" + "+".join(p) for w, p in miss[i])))
print("letters wrong: joined %.1f%%, sung %.1f%%; perfect %d / %d" % (ea.mean(), eb.mean(), (ea == 0).sum(), (eb == 0).sum()))
