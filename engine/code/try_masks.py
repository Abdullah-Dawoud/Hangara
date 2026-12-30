"""Make people and moods over the small Egyptian voice; check each is still understood and really different."""
import io
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from mask import MOODS, PACE, PEOPLE, wear
from masri import ROOT
from rival import ask
from tune import Listener, score

sys.stdout.reconfigure(encoding="utf-8")
out = ROOT / "data" / "masks"
out.mkdir(exist_ok=True)
SAY = {"who": "أنا مش عارف أقولك إيه، بس الحلقة دي هتعجبك جدا.", "mood": "إنت بتقول إيه؟ أنا مش مصدق إن ده حصل بجد!"}


def spoken(text, voice, speed):
    p = out / f"raw-{abs(hash(text)) % 999}-{voice}-{speed}.wav"
    y, sr = sf.read(io.BytesIO(ask(text, voice, speed)[0]))
    return y, sr


if __name__ == "__main__":
    rows = []
    base = {v: spoken(SAY["who"], v, 1.0) for v in ("Male", "Female")}
    for w in PEOPLE:
        y, sr = base["Female" if w in ("woman", "kid") else "Male"]
        rows.append((f"who-{w}", SAY["who"], y, sr, w, "normal"))
    for m in MOODS:
        y, sr = spoken(SAY["mood"], "Male", PACE.get(m, 1.0))
        rows.append((f"mood-{m}", SAY["mood"], y, sr, "man", m))
    ear, hs = Listener(), []
    for n, t, y, sr, w, m in rows:
        a = time.time()
        o = wear(y, sr, w, m)
        a = time.time() - a
        sf.write(out / f"{n}.wav", o, sr)
        x = resample_poly(o, 2, 3) if sr == 24000 else o
        h = ear([x])[0]
        print("%-14s %.1fs  mask took %.2fs  peak %.2f  letters wrong %5.1f  %s" % (n, len(o) / sr, a, np.abs(o).max(), score([t], [h])[0], h))
