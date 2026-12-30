"""Quick physics check of the equations, before any training.

1. Set known resonances and see whether they come out in the sound.
2. Set a known pitch and measure it back with WORLD.
3. Whisper must have no pitch.
4. Gradients must reach every curve.
"""
import math

import numpy as np
import pyworld as pw
import torch

from larynx import CONTROLS, HOP, NAMES, SR, Larynx

torch.manual_seed(0)
lar = Larynx()


def curves(T=100, **kw):
    c = torch.zeros(1, T, 16)
    d = dict(f0=120, voice=0, breath=-70, hiss=-70, burst=-70, tilt=0.8, f1=700, f2=1200, f3=2500,
             f4=3500, b1=80, b2=90, b3=120, nasal=270, hiss_f=5000, hiss_w=1000)
    d.update(kw)
    for i, (n, lo, hi, k) in enumerate(CONTROLS):
        v = d[n]
        c[..., i] = math.log(v / lo) / math.log(hi / lo) if k == "log" else (v - lo) / (hi - lo)
    return c


for name, f1, f2 in (("aa", 700, 1200), ("ii", 300, 2250), ("uu", 330, 800), ("ee", 450, 2000)):
    y = lar(curves(f1=f1, f2=f2))[0].detach().double().numpy().copy()
    f0, t = pw.harvest(y, SR)
    sp = pw.cheaptrick(y, pw.stonemask(y, f0, t, SR), t, SR)
    env = 10 * np.log10(sp[60:140].mean(0))
    fr = np.arange(len(env)) * SR / 1024
    def near(f):
        m = (fr > f * 0.75) & (fr < f * 1.25)
        return fr[m][np.argmax(env[m])]
    print(name, "asked F1 %d F2 %d | heard %d %d | pitch asked 120 heard %.1f" % (f1, f2, near(f1), near(f2), np.median(f0[f0 > 0])))

w = lar(curves(voice=-60, breath=0))[0].detach().double().numpy().copy()
f0, _ = pw.dio(w, SR)
print("whisper: voiced frames %.0f%%, rms %.4f" % (100 * (f0 > 0).mean(), np.sqrt((w ** 2).mean())))
q = lar(curves(voice=-60))[0].detach().numpy()
print("everything off: rms %.6f" % np.sqrt((q ** 2).mean()))

c = (curves(breath=-20, hiss=-20, burst=-20, nasal=600)).requires_grad_(True)
(lar(c) ** 2).mean().backward()
g = c.grad.abs().sum((0, 1))
print("curves without gradient (pitch is expected):", [n for n, v in zip(NAMES, g) if v == 0], "finite:", bool(torch.isfinite(g).all()))
