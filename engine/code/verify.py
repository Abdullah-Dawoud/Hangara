"""Honesty and speed checks on the held-out test recordings.

1. Leak check: coarsen the 16 curves. If quality collapses, the curves were
   hiding detail in tiny wiggles instead of describing mouth movement.
2. Swap check: feed the wrong sentence's curves. The error must become large.
3. CPU speed on one thread, from curves to sound.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from larynx import NAMES, SR, Ear, Larynx, LogMel, norm_f0
from touch import Touch
from train_ear import ROOT

DEV = "cuda"
CKPT = ROOT / "ckpt" / (sys.argv[1] if len(sys.argv) > 1 else "touch.pt")
s = json.load(open(ROOT / "data/arzen/split.json", encoding="utf-8"))
assert not {u.split("_")[0] for u in s["train"]} & {u.split("_")[0] for u in s["test"]}, "train/test overlap"
print("no recording is shared between train and test")
ck = torch.load(ROOT / "ckpt/ear.pt", map_location=DEV, weights_only=True)
lar, ear, mel = Larynx().to(DEV).eval(), Ear().to(DEV).eval(), LogMel().to(DEV)
lar.load_state_dict(ck["lar"])
ear.load_state_dict(ck["ear"])
net = Touch(lar).to(DEV).eval()
net.load_state_dict(torch.load(CKPT, map_location=DEV, weights_only=True))

data = []
for u in s["test"]:
    if u in s["ok"]:
        z = np.load(ROOT / "data/arzen/npz" / f"{u}.npz")
        if 200 <= len(z["f0"]) <= 1000:
            data.append((torch.from_numpy(z["x"])[None].to(DEV), torch.from_numpy(z["f0"])[None].to(DEV)))
print("test clips", len(data))


def coarse(levels=None, every=None):
    def f(c):
        if every:
            T = c.shape[1]
            c = c.transpose(1, 2)
            c = F.interpolate(F.avg_pool1d(c, every, every, ceil_mode=True), size=T, mode="linear", align_corners=False).transpose(1, 2)
        if levels:
            c = torch.round(c * (levels - 1)) / (levels - 1)
        return c
    return f


@torch.no_grad()
def err(fn, eq=False):
    torch.manual_seed(0)
    e = []
    for i, (x, f0) in enumerate(data):
        c = fn(ear(x, norm_f0(f0)))
        y = lar(c) if eq else net(c)
        e.append((mel(y) - mel(x)).abs().mean().item() * 8.686)
    return np.mean(e)


print("equations only          %.2f dB" % err(lambda c: c, eq=True))
print("touch                   %.2f dB" % err(lambda c: c))
print("touch, 64 levels        %.2f dB" % err(coarse(64)))
print("touch, 32 levels        %.2f dB" % err(coarse(32)))
print("touch, 50 frames/s      %.2f dB" % err(coarse(None, 2)))
print("touch, 25 frames/s      %.2f dB" % err(coarse(None, 4)))
with torch.no_grad():
    e = []
    for i, (x, f0) in enumerate(data):
        x2, f2 = data[(i + 1) % len(data)]
        n = min(x.shape[1], x2.shape[1])
        e.append((mel(net(ear(x2, norm_f0(f2))))[..., : n // 160 - 6] - mel(x)[..., : n // 160 - 6]).abs().mean().item() * 8.686)
print("touch, wrong sentence   %.2f dB" % np.mean(e))

torch.set_num_threads(1)
lc = Larynx().eval()
lc.load_state_dict({k: v.cpu() for k, v in ck["lar"].items()})
nc = Touch(lc).eval()
nc.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
c = ear(*[(data[0][0]), norm_f0(data[0][1])]).detach().cpu()
sec = c.shape[1] / 100
with torch.no_grad():
    nc(c)
    for name, f in (("equations", lc), ("equations + touch", nc)):
        t = time.perf_counter()
        for _ in range(5):
            f(c)
        dt = (time.perf_counter() - t) / 5
        print("CPU 1 thread, %s: %.1fx real time" % (name, sec / dt))
