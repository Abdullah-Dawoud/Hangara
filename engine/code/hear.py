"""How much of our speech does an outside listener (Whisper) understand?

Reads sentences from the held-out test interviews, so nothing here was trained
on, and compares three things by letter error rate:
  real   the original recordings (the best score this listener can give)
  copy   the same recordings passed through our larynx and touch
  read   our player reading the same text by itself
"""
import argparse
import json
import random
import re
import sys

import numpy as np
import torch

from larynx import SR, Ear, Larynx, norm_f0
from masri import ROOT, Voice
from player import encode

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--dev", default="cuda")
ap.add_argument("--show", type=int, default=8)
ap.add_argument("--throat", action="store_true", help="find where letters get lost")
ap.add_argument("--player", default="player_best.pt")
ap.add_argument("--sweep", action="store_true", help="try player settings")
a = ap.parse_args()
from transformers import WhisperForConditionalGeneration, WhisperProcessor

W = str(ROOT / "tools/whisper-turbo")
proc = WhisperProcessor.from_pretrained(W)
asr = WhisperForConditionalGeneration.from_pretrained(W, dtype=torch.float16 if a.dev == "cuda" else torch.float32).to(a.dev).eval()


def clean(t):
    t = re.sub(r"\[[^\]]*\]|[+#]", "", t.lower())
    t = re.sub("[\u064b-\u0652\u0670\u0640]", "", t)
    for x, y in (("[أإآ]", "ا"), ("ى", "ي"), ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي")):
        t = re.sub(x, y, t)
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", t)).strip()


@torch.no_grad()
def hear(ys):
    out = []
    for i in range(0, len(ys), 8):
        f = proc([y.astype(np.float32) for y in ys[i : i + 8]], sampling_rate=SR, return_tensors="pt").input_features
        g = asr.generate(f.to(a.dev, asr.dtype), language="ar", task="transcribe", num_beams=1, max_new_tokens=120)
        out += proc.batch_decode(g, skip_special_tokens=True)
    return [clean(t) for t in out]


def edits(r, h):
    d = np.arange(len(h) + 1)
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def rate(refs, hyps, unit):
    e = [(edits(unit(r), unit(h)), len(unit(r))) for r, h in zip(refs, hyps)]
    return 100 * sum(x for x, _ in e) / sum(n for _, n in e)


A = ROOT / "data/arzen"
s = json.load(open(A / "split.json", encoding="utf-8"))
pool = []
for u in s["test"]:
    t = clean(s["text"][u])
    # Arabic-only lines: Whisper writes English words in unpredictable ways
    if u in s["ok"] and 3 <= len(t.split()) <= 16 and not re.search("[a-z]", t):
        pool.append(u)
random.Random(5).shuffle(pool)
pool = pool[: a.n]
refs = [clean(s["text"][u]) for u in pool]
v = Voice(a.dev, a.player)
ck = torch.load(ROOT / "ckpt/ear.pt", map_location=a.dev, weights_only=True)
ear = Ear().to(a.dev).eval()
ear.load_state_dict(ck["ear"])
sets = {"real": [], "copy": [], "read": []}
with torch.no_grad():
    for i, u in enumerate(pool):
        z = np.load(A / "npz" / f"{u}.npz")
        sets["real"].append(z["x"])
        c = ear(torch.from_numpy(z["x"])[None].to(a.dev), norm_f0(torch.from_numpy(z["f0"])[None].to(a.dev)))
        c[0, torch.from_numpy(~z["v"][: c.shape[1]]).to(a.dev), 1] = 0
        sets["copy"].append(v.touch(c)[0].cpu().numpy())
        sets["read"].append(v.render(re.sub(r"\[[^\]]*\]", "", s["text"][u]), seed=i)[0])
if a.throat:
    import pyworld as pw
    from larynx import NAMES

    def world(x, step=5.0, dims=0):
        d = x.astype(np.float64)
        f0, t = pw.harvest(d, SR, f0_floor=65, f0_ceil=500, frame_period=step)
        f0 = pw.stonemask(d, f0, t, SR)
        sp, ap_ = pw.cheaptrick(d, f0, t, SR), pw.d4c(d, f0, t, SR)
        if dims:
            sp = pw.decode_spectral_envelope(pw.code_spectral_envelope(sp, SR, dims), SR, 1024)
        return pw.synthesize(f0, sp, ap_, SR, step)

    sets = {"real": sets["real"], "copy": sets["copy"]}
    sets["world 5ms"] = [world(x) for x in sets["real"]]
    sets["world 10ms"] = [world(x, 10.0) for x in sets["real"]]
    sets["world 10ms, 16 shape numbers"] = [world(x, 10.0, 16) for x in sets["real"]]
    with torch.no_grad():
        eq, fixed = [], []
        for u in pool:
            z = np.load(A / "npz" / f"{u}.npz")
            c = ear(torch.from_numpy(z["x"])[None].to(a.dev), norm_f0(torch.from_numpy(z["f0"])[None].to(a.dev)))
            eq.append(v.lar(c)[0].cpu().numpy())
            off = torch.from_numpy(~z["v"][: c.shape[1]]).to(a.dev)
            c[0, off, NAMES.index("voice")] = 0
            fixed.append(v.touch(c)[0].cpu().numpy())
        sets["equations only"], sets["copy, voicing from WORLD"] = eq, fixed
if a.sweep:
    del sets["read"]
    for kn in (dict(guide=1.0), dict(guide=1.5), dict(guide=2.0), dict(guide=3.0), dict(guide=2.0, calm=0.4), dict(guide=2.0, calm=0.4, dcalm=0.2), dict(guide=2.0, calm=1.0)):
        v.knobs = {"calm": 0.7, **kn}
        sets["read " + " ".join(f"{k}{q}" for k, q in kn.items())] = [
            v.render(re.sub(r"\[[^\]]*\]", "", s["text"][u]), seed=100 * q + i)[0] for q in range(2) for i, u in enumerate(pool)]
heard = {k: hear(y) for k, y in sets.items()}
print("sentences", len(pool))
for k, h in heard.items():
    print("%-28s letters wrong %.1f%%  words wrong %.1f%%  mean length %.1fs" % (
        k, rate(refs * (len(h) // len(refs)), h, lambda t: t.replace(" ", "")), rate(refs * (len(h) // len(refs)), h, str.split), np.mean([len(y) for y in sets[k]]) / SR))
for i in range(0 if a.throat or a.sweep else min(a.show, len(pool))):
    print(f"\ntext: {refs[i]}\nreal: {heard['real'][i]}\nread: {heard['read'][i]}")
