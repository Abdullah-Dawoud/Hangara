"""Every clip of the fifth page, made once and kept, and judged. python clips5.py"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import clips4
import nature
import world
from clips4 import CROWD, ODD, SAME, SAY, SIX, TEST
from hangara import Hangara
from masri import ROOT

O = ROOT / "data" / "page5"
clips4.O = O
FEELINGS = "normal happy excited angry sad scared tender surprised sarcastic serious tired proud begging shouting whisper".split()
FELT = "خلاص، أنا هستناك هنا لحد ما ترجع."
WEAR = [("M1", "hakim", "sad"), ("M1", {"name": "الغول", "sex": "m", "age": 50, "hz": 62, "throat": .74, "mouth": .8, "growl": .5}, "angry"), ("F2", "tota", "happy")]


def other(q):
    """A line from a completely different speech engine: something our throat has never seen."""
    f = sorted((ROOT / "data/mouths").glob(q + "-*.wav"))[0]
    x, sr = sf.read(f)
    return x[: 5 * sr], sr


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    O.mkdir(exist_ok=True)
    h, L, B = Hangara(threads=6), [], []
    from big import Judge
    from tune import Listener, score
    J, ear = Judge(), Listener()

    def go(name, who, line, mood, extra=None, to="m", make=None):
        def do():
            x, sr, m, r = make() if make else h.say(who, line, mood, to)
            r = {k: v for k, v in r.items() if k != "phones"}
            r["mos"] = round(J(x, sr), 2)
            if line:
                r["heard"] = ear([resample_poly(x, 2, 3)])[0]
                r["unclear"] = round(float(score([line], [r["heard"]])[0]), 1)
            if extra:
                y = resample_poly(x, 147, 80)
                R = np.random.default_rng(3)
                if "through" in extra:
                    y = nature.through(R, y, extra["through"])
                if "place" in extra:
                    y = world.space(R, np.stack([y, y], 1), extra["place"], extra.get("wet"))
                x, sr = 0.8 * y / np.abs(y).max(), 44100
            return x, sr, m, r
        r = clips4.keep(name, do)
        if line and mood != "whisper":
            B.append((name, r["mos"], r["unclear"]))
        print("%-12s mos %.2f unclear %4.1f %s | %s | %s" % (name, r["mos"], r.get("unclear", 0), line, r["said"], r.get("heard", "") if r.get("unclear", 0) > 8 else ""), flush=True)

    for i, (t, _, w, m) in enumerate(SAY):
        go(f"say{i}", w, t, m)
    for i, t in enumerate(TEST):
        go(f"test{i}", ("karim", "nour", "ziad", "hakim")[i % 4], t, "normal")
    for w, S in SIX.items():
        go(f"{w}0", w, SAME, "normal")
        for i, (m, t) in enumerate(S):
            go(f"{w}{i + 1}", w, t, m)
    for m in FEELINGS:
        go(f"feel_{m}", "nour" if FEELINGS.index(m) % 2 else "ziad", FELT, m)
    for i, (w, _, t, m) in enumerate(CROWD):
        go(f"crowd{i}", w, t, m)
    for i, (w, _, t, m, k) in enumerate(ODD):
        go(f"odd{i}", w, t, m, k)
    for i, (q, w, m) in enumerate(WEAR):
        go(f"wear{i}", w, "", m, make=lambda: h.wear(other(q), w, m))
    a = np.array([b[1:] for b in B])
    print("all %d: mos %.2f, unclear %.1f%%; weakest:" % (len(B), *a.mean(0)), sorted(B, key=lambda b: b[1])[:8])
