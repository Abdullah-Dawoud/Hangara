"""Teach the player to read: transcripts in, the 16 curves out.

Curves come from the trained ear, so the larynx and the touch stay as they are.
The held-out test recordings are never loaded here.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from larynx import CONTROLS, Ear, Larynx, norm_f0
from player import Player
from train_ear import DEV, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--batch", type=int, default=20)
ap.add_argument("--out", default="player.pt")
ap.add_argument("--hear", type=float, default=0.5, help="weight of the listening loss")
ap.add_argument("--ear", default="ear.pt")
ap.add_argument("--touch", default="touch_20k.pt")
a = ap.parse_args()
torch.manual_seed(0)
random.seed(0)
torch.cuda.set_per_process_memory_fraction(0.75)

A = ROOT / "data/arzen"
s = json.load(open(A / "split.json", encoding="utf-8"))
al = json.load(open(A / "align.json"))
ck = torch.load(ROOT / "ckpt" / a.ear, map_location=DEV, weights_only=True)
ear, lar = Ear().to(DEV).eval(), Larynx().to(DEV).eval()
ear.load_state_dict(ck["ear"])
lar.load_state_dict(ck["lar"])
names = ["I01"] + sorted({v["spk"] for v in al.values()} - {"I01"})      # order = voice number
json.dump({"names": names, "ear": a.ear, "touch": a.touch}, open(ROOT / "ckpt" / a.out.replace(".pt", "_names.json"), "w"))
TIMES = {"I01": 2, "SALAMA": 3}
hold = set([u for u in s["train"] if u in s["ok"]][:12])
floor = np.percentile([v["fit"] for v in al.values()], 4)
val, train, err = [], [], {True: [], False: []}
with torch.no_grad():
    for u, v in al.items():
        f = A / "npz" / f"{u}.npz"
        if not f.exists() or v["fit"] < floor:
            continue
        z = np.load(f)
        x = torch.from_numpy(z["x"])[None].to(DEV)
        c = ear(x, norm_f0(torch.from_numpy(z["f0"])[None].to(DEV)))
        off = torch.from_numpy(~z["v"][: c.shape[1]]).to(DEV)
        c[0, off, 1] = 0        # WORLD hears no pitch here: folds off
        # The ear trembles a little from frame to frame; a mouth does not
        q = c[:, :, 5:].transpose(1, 2)
        c[:, :, 5:] = (F.avg_pool1d(F.pad(q, (1, 1), mode="replicate"), 3, 1) * 0.75 + q * 0.25).transpose(1, 2)
        d = torch.tensor(v["dur"])
        if int(d.sum()) != c.shape[1]:
            continue
        me = v["spk"] == "I01"
        if len(err[me]) < 150:
            err[me].append((ear.mel(lar(c)) - ear.mel(x)).abs().mean().item() * 8.686)
        q = (torch.tensor(v["ids"]), d, c[0], names.index(v["spk"]))
        if u in hold:
            val.append(q)
        else:
            train += [q] * TIMES.get(v["spk"], 1)
print("speakers", len(names), "train", len(train), "val", len(val))
print("larynx copy error dB: I01 %.2f, other speakers %.2f" % (np.mean(err[True]), np.mean(err[False])), flush=True)


OFF = {i: math.log(hi / lo) for i, (_, lo, hi, k) in enumerate(CONTROLS) if k == "log"}


def imagine(q):
    """The same words from a person who does not exist: other pitch, mouth size and haste."""
    ids, d, c, who = q
    if random.random() < 0.35:
        return ids, d, c, who, (0.0, 0.0, 0.0)
    p, z, r = random.uniform(-6, 6), random.uniform(-1, 1), random.uniform(-1, 1)
    e = torch.round(d.cumsum(0) * 1.2 ** -r).long()
    d = (e - torch.cat([e[:1] * 0, e[:-1]])).clamp(min=1)
    T = int(d.sum())
    x = F.interpolate(c.T[None], size=T, mode="linear", align_corners=True)[0].T.clone()
    x[:, 1] = F.interpolate(c.T[None, 1:2], size=T, mode="nearest")[0, 0]
    x[:, 0] += p * math.log(2) / 12 / OFF[0]
    for i in (6, 7, 8, 9):                      # all resonances move together, like a shorter or longer mouth
        x[:, i] += z * math.log(1.17) / OFF[i]
    x[:, 14] += 0.5 * z * math.log(1.17) / OFF[14]
    return ids, d, x.clamp(0, 1), who, (p / 6, z, r)


def pack(b, change=False):
    b = [imagine(q) if change else (*q, (0.0, 0.0, 0.0)) for q in b]
    n, T = torch.tensor([len(d[0]) for d in b]), torch.tensor([len(d[2]) for d in b])
    ids, dur = torch.zeros(len(b), int(n.max()), dtype=torch.long), torch.zeros(len(b), int(n.max()), dtype=torch.long)
    c = torch.zeros(len(b), int(T.max()), 16, device=DEV)
    for i, (t, d, k, *_) in enumerate(b):
        ids[i, : len(t)], dur[i, : len(t)], c[i, : len(k)] = t, d, k
    return ids.to(DEV), n.to(DEV), dur.to(DEV), c, T.to(DEV), torch.tensor([d[3] for d in b], device=DEV), torch.tensor([d[4] for d in b], device=DEV)


def batch():
    pool = sorted(random.sample(train, min(len(train), a.batch * 4)), key=lambda d: len(d[2]))
    i = random.randint(0, max(0, len(pool) - a.batch))
    b = pool[i : i + a.batch]
    return pack(b[: max(4, 9000 // len(b[-1][2]))], True)      # long sentences go in smaller groups


SHAPE = len(names), 224, 320, 9, True, True
net = Player(*SHAPE).to(DEV)
avg = Player(*SHAPE).to(DEV).eval()
print("player %.1fM numbers" % (sum(p.numel() for p in net.parameters()) / 1e6))
for p in lar.parameters():
    p.requires_grad_(False)


def hear(c):
    with torch.autocast("cuda", enabled=False):
        return lar.heard(c.float(), ear.mel.fb)


avg.load_state_dict(net.state_dict())
opt = torch.optim.AdamW(net.parameters(), 6e-4, betas=(0.9, 0.98), weight_decay=0.02)
t0, best, run = time.time(), 1e9, []


def validate():
    r = []
    st = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    with torch.no_grad():
        for k in range(8):
            torch.manual_seed(k)
            r.append([v.item() for v in avg(*pack(val), hear)])
    torch.random.set_rng_state(st[0])
    torch.cuda.set_rng_state(st[1])
    return np.mean(r, 0)


for it in range(a.steps):
    net.train()
    opt.param_groups[0]["lr"] = 6e-4 * min(1, (it + 1) / 500) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * it / a.steps)))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lf, ld, la = net(*batch(), hear)
    loss = lf + 0.3 * ld + a.hear * la
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if torch.isfinite(gn):
        opt.step()
    k = min(0.999, (it + 1) / (it + 10))
    with torch.no_grad():
        for p, q in zip(avg.parameters(), net.parameters()):
            p.lerp_(q, 1 - k)
    run.append([lf.item(), ld.item(), la.item()])
    if (it + 1) % max(100, a.steps // 20) == 0:
        v = validate()
        r = np.mean(run, 0)
        run = []
        print("player %d | train curves %.3f time %.3f heard %.3f | unseen curves %.3f time %.3f heard %.3f | %.1f min"
              % (it + 1, *r, *v, (time.time() - t0) / 60), flush=True)
        torch.save(avg.state_dict(), ROOT / "ckpt" / a.out)
        if v[0] + a.hear * v[2] < best:
            best = v[0] + a.hear * v[2]
            torch.save(avg.state_dict(), ROOT / "ckpt" / a.out.replace(".pt", "_best.pt"))
