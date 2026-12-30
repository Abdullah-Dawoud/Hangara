"""Which of my own steps makes the voice unnatural? Turn them on one at a time."""
import sys

import numpy as np
import soundfile as sf

import people
from natural import Natural
from people import WHO, Cast, play
from purity import purity
from throat import Take, level

sys.stdout.reconfigure(encoding="utf-8")
LINES = ["بص، أنا مستنيك من الصبح، ومش عارف أعمل ايه.", "ايه ده؟ أنا مش مصدق اللي أنا شايفه!", "كان نفسي أقول لها، بس الوقت عدى."]
FLAT = dict(span=1.0, hurry=0, beat=1.0, drawl=1.0, think=1.0, tune=(0, 0, 0), lilt=0, snap=0, eq=(0, 0, 0), waver=(0, 0))
c = Cast()
from mouth import Ear
c.ear = Ear()
N = Natural(c.ear)
acc = {}


def note(k, x, sr):
    r = N(x, sr)
    r["buzz"] = purity(x, sr)["buzz"]
    acc.setdefault(k, []).append([r["strange"], r["glide"], r["wobble"], r["buzz"]])


for w in ("ziad", "karim", "nour"):
    me = dict(WHO[w])
    for t in LINES:
        T = c.take(w, t)
        face, skin = T.face, T.skin
        g = np.arange(T.n, dtype=float)
        raw = T.y
        note(f"{w} 0 untouched reading", raw, T.sr)
        T.face = T.skin = None
        note(f"{w} 1 taken apart and rebuilt", T.play(g, T.l, clean=0.0), T.sr)
        note(f"{w} 2 + buzz removed", T.play(g, T.l, clean=0.9), T.sr)
        sh = np.log2(me["hz"]) - np.median(T.l[T.on])
        note(f"{w} 3 + pitch moved", T.play(g, T.l + sh, clean=0.9), T.sr)
        T.face, T.skin = face, skin
        note(f"{w} 4 mouth only", T.play(g, T.l, clean=0.9), T.sr)
        note(f"{w} 5 mouth + pitch moved", T.play(g, T.l + sh, clean=0.9), T.sr)
        for name, on in (("6 + timing habits", ("hurry", "beat", "drawl", "think")), ("7 + melody habits", ("span", "tune", "lilt")), ("8 + force and eq", ("snap", "eq")), ("9 everything", tuple(FLAT))):
            WHO[w] = {**me, **FLAT, **{k: me[k] for k in on if k in me}}
            note(f"{w} {name}", play(T, w)[0], T.sr)
        WHO[w] = {**me, **FLAT, **{k: me[k] for k in ("hurry", "beat", "drawl", "think", "span", "tune", "lilt", "snap", "eq")}}
        note(f"{w} 10 everything, sad", play(T, w, "sad")[0], T.sr)
        note(f"{w} 11 everything, excited", play(T, w, "excited")[0], T.sr)
        WHO[w] = dict(me)
print("%-36s strange  glide  wobble  buzz" % "")
for k, v in acc.items():
    print("%-36s %.2f    %5.1f  %5.1f   %.1f" % (k, *np.mean(v, 0)))
