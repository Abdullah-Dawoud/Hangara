"""People and feelings on the clean throat. Nothing is added to the voice: only its melody, timing, force and mouth change.

    x, sr = perform(sound, sr, "ziad", "angry", start=0.2, end=1.0)
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from body import study
from throat import H, Take, level

# Invented people. src: whose flat reading they start from; hz: usual pitch; size > 1 smaller mouth; live: melody;
# fast; eq (dB per octave, dB of presence around 3 kHz, dB of chest around 180 Hz)
PEOPLE = {
    "adam": dict(src="m", hz=138, size=1.0, live=1.0, fast=1.0, eq=(0, 0, 0)),            # the old calm man, only cleaned
    "ziad": dict(src="m", hz=158, size=1.055, live=1.5, fast=1.09, eq=(0.7, 2.5, 0)),     # young, quick, bright
    "karim": dict(src="f", hz=150, size=0.875, live=1.15, fast=1.05, eq=(0.2, 1.0, 1.5)),  # young man grown out of the woman's reading
    "omar": dict(src="f", hz=182, size=0.93, live=1.2, fast=1.08, eq=(0.4, 1.0, 0.5)),    # a teenager
    "hakim": dict(src="m", hz=112, size=0.94, live=1.35, fast=0.97, eq=(0.3, 1.5, 3)),    # deep film voice
    "nour": dict(src="f", hz=236, size=1.0, live=1.15, fast=1.03, eq=(0.2, 0.5, 0)),
}
# (x, y) grows along the line. p pitch; acc how far the reader's own melody opens; hit jump of the two strongest syllables
# of a phrase; rise/fall where the phrase ends; rate length; long strongest syllable; last final syllable; tilt; near presence;
# vol; trem gentle tremble; soft how much the top of the voice melts; gap pauses
MOODS = {
    "normal": {},
    "happy": dict(p=(2.5, 3.5), acc=1.55, hit=(2, 3), end=2.5, rate=0.95, long=1.18, last=1.15, tilt=(0.8, 1.2), near=2, vol=(1, 2), size=1.025),
    "excited": dict(p=(3.5, 5.5), acc=1.7, hit=(3, 4), end=2, rate=0.86, long=1.15, tilt=(1.2, 2), near=3, vol=(2, 4), size=1.02, gap=0.6),
    "angry": dict(p=(1.5, 4), acc=1.3, hit=(2.5, 4), end=-6, rate=0.88, long=1.12, tilt=(1.5, 2.8), near=4, vol=(2, 5), size=0.99, gap=0.6, punch=3),
    "sad": dict(p=(-0.5, -3), acc=0.5, hit=(0.5, 0), end=-3.5, rate=1.22, long=1.2, last=1.55, tilt=(-1.2, -2), vol=(-2, -5), soft=(0.4, 0.75),
                trem=(5, 0.22), gap=1.7),
    "scared": dict(p=(4, 6), acc=0.65, hit=(1, 2), end=2.5, rate=0.83, tilt=(-0.3, 0.2), vol=(-2, 0), soft=(0.45, 0.35), trem=(7.5, 0.32), gap=0.9),
    "tender": dict(p=(-1.5, -2), acc=0.85, hit=(0.8, 0.8), end=-1.5, rate=1.13, long=1.15, last=1.4, tilt=(-1.2, -1.5), vol=(-3, -4), soft=(0.4, 0.5), gap=1.3),
    "surprised": dict(p=(3, 5), acc=1.7, hit=(3.5, 5), end=7, rate=0.98, long=1.3, last=1.3, tilt=(0.6, 1), near=2, vol=(1, 3), gap=1.3),
    "sarcastic": dict(p=(-1, -0.5), acc=0.75, hit=(3, 3.5), end=-2.5, rate=1.05, long=1.55, last=1.5, tilt=(0, 0), vol=(0, 0), gap=1.4, dip=1),
    "serious": dict(p=(-1.5, -2.5), acc=0.8, hit=(1.2, 1.5), end=-4, rate=1.06, long=1.1, last=1.1, tilt=(0.4, 0.6), near=1.5, vol=(1, 2), gap=1.6),
}


def perform(y, sr, who="ziad", mood="normal", start=0.8, end=1.0, words=None, take=None):
    T = take or Take(y, sr)
    me, k = PEOPLE[who], {**dict(p=(0, 0), acc=1.0, hit=(0, 0), end=0, rate=1.0, long=1.0, last=1.0, tilt=(0, 0), near=0, vol=(0, 0), size=1.0,
                                 trem=(0, 0), soft=(0, 0), gap=1.0, punch=0, dip=0), **MOODS[mood]}
    s = study(T.y, sr)
    n = min(T.n, s["n"])
    U, tau = np.linspace(0, 1, n), np.arange(n)
    much = np.interp(U, [0, 1], [start, end]) if mood != "normal" else np.zeros(n)
    grow = lambda c: (c[0] + (c[1] - c[0]) * U) * much
    l = T.l[:n] * 12
    mid = np.median(l[T.on[:n]])
    base = smooth(l, 50)
    home = 12 * np.log2(me["hz"])
    pitch = home + (base - mid) * 0.9 + (l - base) * me["live"] * (1 + (k["acc"] - 1) * much) + grow(k["p"])
    rate = np.full(n, 1 / me["fast"]) * (1 + (k["rate"] - 1) * much)
    db, tilt, soft = grow(k["vol"]), grow(k["tilt"]), grow(k["soft"])
    near = k["near"] * much
    syl, force, ph = s["syl"], s["force"], [(a, min(b, n)) for a, b in s["ph"]]
    stretch = np.ones(n)
    for a0, b0 in ph:
        mine = [j for j, q in enumerate(syl) if a0 <= q[1] < b0]
        if not mine:
            continue
        top = sorted(mine, key=lambda j: -force[j])[: 1 + (len(mine) > 5)]
        for j in mine:
            a, i, b = syl[j]
            w = max(8, b - a)
            x = (tau - i) / w
            if j in top:
                h = grow(k["hit"])[i]
                if k["dip"]:
                    pitch += h * (0.8 * np.exp(-0.5 * ((x + 0.5) / 0.4) ** 2) - 0.7 * np.exp(-0.5 * (x / 0.35) ** 2) + np.exp(-0.5 * ((x - 0.7) / 0.4) ** 2))
                else:
                    pitch += h * np.exp(-0.5 * (x / np.where(x < 0, 0.8, 1.1)) ** 2)
                stretch *= 1 + (k["long"] - 1) * np.exp(-0.5 * (x / 0.6) ** 2) * much
                db += k["punch"] * much * np.exp(-0.5 * (x / 0.7) ** 2)
            if j == mine[-1]:
                stretch *= 1 + (k["last"] - 1) * np.exp(-0.5 * (x / 0.7) ** 2) * much
                z = np.clip((tau - (a - 0.3 * w)) / (1.6 * w), 0, 1)
                pitch += k["end"] * much * z * z * (3 - 2 * z) * (tau < b0 + 4)
    if k["trem"][1]:
        t = 2 * np.pi * tau * H * k["trem"][0]
        t = t + 1.3 * np.sin(2 * np.pi * tau * H * 0.8)
        pitch += k["trem"][1] * much * np.sin(t)
        db += 0.9 * much * np.sin(t + 0.6)
    pitch = smooth(pitch, 1.5)
    pitch = np.clip(pitch, 12 * np.log2(72), 12 * np.log2(430))
    v = T.v[:n]
    rate = rate * (1 + (stretch - 1) * v)                        # only the singing part is drawn out; consonants keep their length
    rate = 1 + (rate - 1) * (0.35 + 0.65 * v)
    quiet = np.ones(n, bool)
    for a, b in ph:
        quiet[a:b] = False
    if ph:
        inner = quiet & (tau > ph[0][1]) & (tau < ph[-1][0])
        rate[inner] = 1 + (k["gap"] - 1) * much[inner]
    out = np.cumsum(smooth(rate, 2))
    N = int(out[-1])
    src = np.interp(np.arange(N), out, tau)
    L = lambda c: np.interp(src, tau, c)
    ti, ne, so = L(tilt) + me["eq"][0], L(near) + me["eq"][1], L(soft)

    def eq(F, i):
        o = np.clip(np.log2(np.maximum(F, 80) / 900), -2.2, 2.6)
        return (ti[i] * o + ne[i] * np.exp(-0.5 * ((np.log2(np.maximum(F, 80) / 3000)) / 0.55) ** 2)
                + me["eq"][2] * np.exp(-0.5 * ((np.log2(np.maximum(F, 60) / 180)) / 0.7) ** 2)
                - so[i] * 7 * np.clip(np.log2(np.maximum(F, 80) / 1300), 0, 2))
    x = T.play(src, L(pitch) / 12, size=me["size"] * (1 + (k["size"] - 1) * L(much)), eq=eq, amp=10 ** (smooth(L(db), 2) / 20),
               clean=0.85, air=1.0)
    f = int(0.012 * sr)
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    return level(x, sr, 0.1 * 10 ** (0.45 * k["vol"][1] / 20)).astype(np.float32), sr
