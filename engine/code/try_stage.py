"""Every person and mood on the clean throat: is it still understood, and is it cleaner than before?"""
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from base_lines import LINES, SAME
from masri import ROOT
from purity import purity
from stage import MOODS, PEOPLE, perform
from throat import Take
from tune import Listener, score

sys.stdout.reconfigure(encoding="utf-8")
F, OUT = ROOT / "data" / "flat", ROOT / "data" / "stage"
OUT.mkdir(exist_ok=True)
takes, rows = {}, []


def take(n):
    if n not in takes:
        takes[n] = Take(*sf.read(F / f"{n}.wav"))
    return takes[n]


for who, p in PEOPLE.items():
    for mood in (MOODS if who in ("ziad", "karim") else ["normal"]):
        T = take(p["src"] + "-same")
        rows.append((f"{who}-same-{mood}", SAME, *perform(None, T.sr, who, mood, take=T)))
for i, (mood, t) in enumerate(LINES.items()):
    if mood in MOODS:
        for who in ("ziad", "karim", "nour"):
            T = take(f"{PEOPLE[who]['src']}-{mood}")
            rows.append((f"{who}-{mood}", t, *perform(None, T.sr, who, mood, take=T)))
for n, _, x, sr in rows:
    sf.write(OUT / f"{n}.wav", x, sr)
h = Listener()([resample_poly(x, 2, 3) for _, _, x, _ in rows])
e = score([r[1] for r in rows], h)
Q = []
for (n, _, x, sr), a, b in zip(rows, h, e):
    q = purity(x, sr); Q.append(q["buzz"])
    print("%-24s wrong %5.1f  buzz %6.1f  click %4.1f  %.1fs  %s" % (n, b, q["buzz"], q["click"], len(x) / sr, a if b else ""))
print("letters wrong %.1f%%, buzz %.1f dB" % (e.mean(), np.nanmean(Q)))
