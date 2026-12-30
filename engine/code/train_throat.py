"""Second schooling for the ear, larynx and touch: every voice, and honest voicing.

Starts from the first version (which only ever heard one man). Vocal folds are
forced off wherever WORLD hears no pitch, as the player will do when it speaks.
"""
import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from larynx import HOP, Ear, Larynx, LogMel, babble, norm_f0, spec_loss
from touch import Judge, Touch
from train_ear import DEV, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--ear_steps", type=int, default=10000)
ap.add_argument("--touch_steps", type=int, default=20000)
ap.add_argument("--tag", default="v2")
ap.add_argument("--few", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
torch.cuda.set_per_process_memory_fraction(0.8)
import numpy as np

A = ROOT / "data/arzen"
s = json.load(open(A / "split.json", encoding="utf-8"))
sal = json.load(open(A / "salama.json", encoding="utf-8"))
mine = [u for u in s["train"] if u in s["ok"]]
groups = {"I01": mine[12:], "SALAMA": [r["utt"] for r in sal if not r["held"]],
          "others": [r["utt"] for r in json.load(open(A / "others.json", encoding="utf-8"))]}
SHARE = {"I01": 6, "SALAMA": 5, "others": 5}            # of every 16 pieces


class Pieces:
    def __init__(self, ids):
        self.d = []
        for u in ids[: a.few or None]:
            f = A / "npz" / f"{u}.npz"
            if f.exists():
                z = np.load(f)
                self.d.append(tuple(torch.from_numpy(z[k]) for k in ("x", "f0", "v")))
        self.w = torch.tensor([len(f) for _, f, _ in self.d], dtype=torch.float)

    def take(self, n, T):
        out = []
        for i in torch.multinomial(self.w, n, replacement=True).tolist():
            x, f, v = self.d[i]
            if len(f) <= T:
                k = T + 1 - len(f)
                x, f, v = F.pad(x, (0, k * HOP)), torch.cat([f, f[-1:].expand(k)]), F.pad(v, (0, k))
            j = random.randint(0, len(f) - T - 1)
            out.append((x[j * HOP : (j + T) * HOP], f[j : j + T], v[j : j + T]))
        return out


def pack(p):
    return tuple(torch.stack(q).to(DEV) for q in zip(*p))


data = {k: Pieces(v) for k, v in groups.items()}
print({k: round(d.w.sum().item() / 6000, 1) for k, d in data.items()}, "minutes", flush=True)
random.seed(0)
val = {"I01": pack(Pieces(mine[:12]).take(16, 150)), "SALAMA": pack(Pieces([r["utt"] for r in sal if r["held"]]).take(16, 150))}


def batch(n, T):
    return pack(sum((d.take(n * SHARE[k] // 16, T) for k, d in data.items()), []))


ck = torch.load(ROOT / "ckpt/ear.pt", map_location=DEV, weights_only=True)
lar, ear, mel = Larynx().to(DEV), Ear().to(DEV), LogMel().to(DEV)
lar.load_state_dict(ck["lar"])
ear.load_state_dict(ck["ear"])


def listen(x, f0, v):
    c = ear(x, norm_f0(f0))
    return torch.cat([c[..., :1], c[..., 1:2] * v[..., None], c[..., 2:]], -1)


def melL(y, x):
    return (mel(y) - mel(x)).abs().mean()


def validate(net=None):
    out = []
    st = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    with torch.no_grad():
        for k, (x, f, v) in val.items():
            torch.manual_seed(7)
            c = listen(x, f, v)
            out.append("%s %.2f dB" % (k, melL(net(c) if net else lar(c), x).item() * 8.686))
    torch.random.set_rng_state(st[0]), torch.cuda.set_rng_state(st[1])
    return ", ".join(out)


t0 = time.time()
print("equations before:", validate(), flush=True)
opt = torch.optim.AdamW([{"params": ear.parameters()}, {"params": lar.parameters()}], 3e-4, betas=(0.9, 0.99))
for it in range(a.ear_steps):
    k = min(1, (it + 1) / 200) * 0.5 ** (it / max(1, a.ear_steps / 4))
    opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = 3e-4 * k, 6e-4 * k
    x, f0, v = batch(16, 100)
    c = listen(x, f0, v)
    b = babble(8, 100, DEV)
    with torch.no_grad():
        yb = lar(b) * 10 ** (torch.rand(8, 1, device=DEV) * 0.6 - 0.3)
    w = (b[..., 1:5].amax(-1, keepdim=True) > 0.3).float().expand_as(b).clone()
    w[..., 1:5] = 1.0
    known = ((ear(yb, b[..., 0]) - b).abs() * w).sum() / w.sum()
    y = lar(c)
    # A trembling mouth is penalised, except in how strong the sources are
    rough = (c[:, 1:, 5:] - c[:, :-1, 5:]).abs().mean()
    loss = spec_loss(y, x) + 0.5 * melL(y, x) + 0.7 * rough + 0.2 * known
    opt.zero_grad()
    loss.backward()
    if torch.isfinite(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)):
        opt.step()
    if (it + 1) % max(50, a.ear_steps // 8) == 0:
        print("ear %d loss %.3f | equations: %s | %.1f min" % (it + 1, loss.item(), validate(), (time.time() - t0) / 60), flush=True)
        torch.save({"ear": ear.state_dict(), "lar": lar.state_dict()}, ROOT / "ckpt" / f"ear_{a.tag}.pt")

for p in list(lar.parameters()) + list(ear.parameters()):
    p.requires_grad_(False)
net, judge = Touch(lar).to(DEV), Judge().to(DEV)
net.load_state_dict(torch.load(ROOT / "ckpt/touch_20k.pt", map_location=DEV, weights_only=True))
print("touch before:", validate(net), flush=True)
og = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.8, 0.99))
od = torch.optim.AdamW(judge.parameters(), 2e-4, betas=(0.8, 0.99))
START = min(2000, a.touch_steps // 4)
for it in range(a.touch_steps):
    lr = min(1, (it + 1) / 300) * 0.5 ** (it / max(1, a.touch_steps / 4))
    og.param_groups[0]["lr"], od.param_groups[0]["lr"] = 3e-4 * lr, 2e-4 * lr
    x, f0, v = batch(16, 80)
    with torch.no_grad():
        c = listen(x, f0, v)
        if random.random() < 0.5:                       # the player moves more smoothly than the ear
            q = c[..., 5:].transpose(1, 2)
            c = torch.cat([c[..., :5], (F.avg_pool1d(F.pad(q, (1, 1), mode="replicate"), 3, 1)).transpose(1, 2)], -1)
    y = net(c)
    gan = it >= START
    if gan:
        dr, df = judge(x)[0], judge(y.detach())[0]
        ld = sum(((r - 1) ** 2).mean() + (f ** 2).mean() for r, f in zip(dr, df))
        od.zero_grad()
        ld.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 10.0)
        od.step()
    loss = 15 * melL(y, x) + 2 * spec_loss(y, x)
    if gan:
        with torch.no_grad():
            fr = judge(x)[1]
        df, ff = judge(y)
        loss = loss + sum(((f - 1) ** 2).mean() for f in df) + sum((p - q).abs().mean() for P, Q in zip(fr, ff) for p, q in zip(P, Q))
    og.zero_grad()
    loss.backward()
    if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)):
        og.step()
    if (it + 1) % max(50, a.touch_steps // 16) == 0:
        print("touch %d loss %.2f | %s | %.1f min" % (it + 1, loss.item(), validate(net), (time.time() - t0) / 60), flush=True)
        torch.save(net.state_dict(), ROOT / "ckpt" / f"touch_{a.tag}.pt")
