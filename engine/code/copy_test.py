"""How well do the ear, larynx and touch copy each kind of voice? No player involved.

python copy_test.py [touch.pt] [ear.pt]
"""
import json
import random
import re
import sys

import numpy as np
import torch

from larynx import Ear, Larynx, norm_f0
from masri import ROOT
from touch import Touch
from tune import Listener, clean, score

A, D = ROOT / "data/arzen", "cuda"
touch, earf = (sys.argv[1:] + ["touch_20k.pt", "ear.pt"][len(sys.argv) - 1 :])[:2]
load = lambda n: torch.load(ROOT / "ckpt" / n, map_location=D, weights_only=True)
ear, lar = Ear().to(D).eval(), Larynx().to(D).eval()
ear.load_state_dict(load(earf)["ear"])
lar.load_state_dict(load(earf)["lar"])
net = Touch(lar).to(D).eval()
net.load_state_dict(load(touch))
s = json.load(open(A / "split.json", encoding="utf-8"))
sal = json.load(open(A / "salama.json", encoding="utf-8"))
oth = json.load(open(A / "others.json", encoding="utf-8"))
groups = {"I01 held out": [(u, s["text"][u]) for u in s["test"] if u in s["ok"]],
          "SALAMA held out": [(r["utt"], r["text"]) for r in sal if r["held"]],
          "other speakers": [(r["utt"], r["text"]) for r in oth]}
listen = Listener()
for name, g in groups.items():
    g = [(u, re.sub(r"\[[^\]]*\]", "", t)) for u, t in g]
    g = [(u, t) for u, t in g if 3 <= len(clean(t).split()) <= 18 and not re.search("[a-z]", clean(t)) and (A / "npz" / f"{u}.npz").exists()]
    random.Random(3).shuffle(g)
    g, sets, db = g[:60], {"real": [], "equations": [], "with touch": []}, {"equations": [], "with touch": []}
    with torch.no_grad():
        for u, _ in g:
            z = np.load(A / "npz" / f"{u}.npz")
            x = torch.from_numpy(z["x"])[None].to(D)
            c = ear(x, norm_f0(torch.from_numpy(z["f0"])[None].to(D)))
            c[0, torch.from_numpy(~z["v"][: c.shape[1]]).to(D), 1] = 0
            ys = {"equations": lar(c), "with touch": net(c)}
            sets["real"].append(z["x"])
            for k, y in ys.items():
                sets[k].append(y[0].cpu().numpy())
                n = min(y.shape[1], x.shape[1])
                db[k].append((ear.mel(y[:, :n]) - ear.mel(x[:, :n])).abs().mean().item() * 8.686)
    refs = [t for _, t in g]
    for k, y in sets.items():
        e = score(refs, listen(y))
        print("%-16s %-12s n=%d letters wrong %.1f%% (+-%.1f)  spectrum error %s dB" % (
            name, k, len(e), e.mean(), e.std() / len(e) ** 0.5, "%.2f" % np.mean(db[k]) if k in db else "-"), flush=True)
