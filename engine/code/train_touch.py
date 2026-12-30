"""Train the human touch on training clips only. Ear and larynx stay frozen."""
import argparse
import json
import time

import torch

from larynx import Ear, Larynx, LogMel, norm_f0, spec_loss
from touch import Judge, Touch
from train_ear import DEV, ROOT, Clips

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--gan_from", type=int, default=4000)
ap.add_argument("--ear", default="ear.pt")
ap.add_argument("--out", default="touch.pt")
a = ap.parse_args()

torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
s = json.load(open(ROOT / "data/arzen/split.json", encoding="utf-8"))
ids = [u for u in s["train"] if u in s["ok"]]
val, data = Clips(ids[:12]), Clips(ids[12:])
torch.manual_seed(1)
vx, vf = val.batch(16, 150)

ck = torch.load(ROOT / "ckpt" / a.ear, map_location=DEV, weights_only=True)
lar, ear = Larynx().to(DEV).eval(), Ear().to(DEV).eval()
lar.load_state_dict(ck["lar"])
ear.load_state_dict(ck["ear"])
for p in list(lar.parameters()) + list(ear.parameters()):
    p.requires_grad_(False)
net, judge, mel = Touch(lar).to(DEV), Judge().to(DEV), LogMel().to(DEV)
print("touch params %.2fM" % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
og = torch.optim.AdamW(net.parameters(), 4e-4, betas=(0.8, 0.99))
od = torch.optim.AdamW(judge.parameters(), 2e-4, betas=(0.8, 0.99))
t0 = time.time()


def melL(y, x):
    return (mel(y) - mel(x)).abs().mean()


def validate():
    with torch.no_grad():
        torch.manual_seed(7)
        y, r = net(ear(vx, norm_f0(vf)), True)
        out = melL(r, vx).item(), melL(y, vx).item()
    torch.manual_seed(int(time.time()))
    return out


for it in range(a.steps):
    lr = min(1, (it + 1) / 300) * 0.5 ** (max(0, it - a.gan_from) / (a.steps / 3))
    og.param_groups[0]["lr"], od.param_groups[0]["lr"] = 4e-4 * lr, 2e-4 * lr
    x, f0 = data.batch(12, 100)
    with torch.no_grad():
        c = ear(x, norm_f0(f0))
    y = net(c)
    gan = it >= a.gan_from
    if gan:
        dr, _ = judge(x)
        df, _ = judge(y.detach())
        ld = sum(((r - 1) ** 2).mean() + (f ** 2).mean() for r, f in zip(dr, df))
        od.zero_grad()
        ld.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 10.0)
        od.step()
    loss = 15 * melL(y, x) + 2 * spec_loss(y, x)
    if gan:
        with torch.no_grad():
            _, fr = judge(x)
        df, ff = judge(y)
        loss = loss + sum(((f - 1) ** 2).mean() for f in df)
        loss = loss + sum((p - q).abs().mean() for A, B in zip(fr, ff) for p, q in zip(A, B))
    og.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    if torch.isfinite(gn):
        og.step()
    if (it + 1) % 1000 == 0 or it + 1 == a.steps or it == 99:
        r, v = validate()
        print("touch %d loss %.2f mel err: equations %.3f touch %.3f | %.1f min" % (it + 1, loss.item(), r, v, (time.time() - t0) / 60), flush=True)
        torch.save(net.state_dict(), ROOT / "ckpt" / a.out)
