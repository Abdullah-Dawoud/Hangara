"""Stage 1, babbling: learn curves from random synth sounds whose curves are known.
Stage 2, imitation: hear real Egyptian speech, copy it through the larynx, fix errors.

The touch network is not involved here, so the curves cannot hide anything for it.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from larynx import HOP, Ear, Larynx, babble, norm_f0, spec_loss

ROOT = Path(__file__).resolve().parent.parent
DEV = "cuda"


class Clips:
    def __init__(self, ids):
        self.d = []
        for u in ids:
            z = np.load(ROOT / "data/arzen/npz" / f"{u}.npz")
            self.d.append((torch.from_numpy(z["x"]), torch.from_numpy(z["f0"])))
        self.w = torch.tensor([len(f) for _, f in self.d], dtype=torch.float)

    def batch(self, B, T):
        xs, fs = [], []
        for i in torch.multinomial(self.w, B, replacement=True).tolist():
            x, f = self.d[i]
            if len(f) <= T:
                x = F.pad(x, (0, (T + 1 - len(f)) * HOP))
                f = F.pad(f[None], (0, T + 1 - len(f)), mode="replicate")[0]
            s = torch.randint(0, len(f) - T, (1,)).item()
            xs.append(x[s * HOP : (s + T) * HOP])
            fs.append(f[s : s + T])
        return torch.stack(xs).to(DEV), torch.stack(fs).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--babble", type=int, default=6000)
    ap.add_argument("--real", type=int, default=12000)
    ap.add_argument("--clips", type=int, default=0, help="use only this many clips (smoke test)")
    ap.add_argument("--out", default="ear.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    s = json.load(open(ROOT / "data/arzen/split.json", encoding="utf-8"))
    ids = [u for u in s["train"] if u in s["ok"]]
    val_ids, ids = ids[:12], ids[12:]
    if a.clips:
        ids = ids[: a.clips]
    data = Clips(ids)
    val = Clips(val_ids)
    torch.manual_seed(1)
    vx, vf = val.batch(16, 150)

    lar, ear = Larynx().to(DEV), Ear().to(DEV)
    print("ear params %.2fM, larynx constants %d" % (sum(p.numel() for p in ear.parameters()) / 1e6, sum(p.numel() for p in lar.parameters())), flush=True)
    opt = torch.optim.AdamW([{"params": ear.parameters()}, {"params": lar.parameters(), "lr": 1e-3}], lr=5e-4, betas=(0.9, 0.99))
    total = a.babble + a.real
    t0 = time.time()

    def babble_loss():
        c = babble(16, 100, DEV)
        with torch.no_grad():
            y = lar(c)
            y = y * 10 ** (torch.rand(16, 1, device=DEV) * 0.6 - 0.3)
        g = ear(y, c[..., 0])
        # Resonances only count where something is sounding
        loud = (c[..., 1:5].amax(-1, keepdim=True) > 0.3).float()
        w = torch.ones_like(c) * loud
        w[..., 1:5] = 1.0
        return ((g - c).abs() * w).sum() / w.sum()

    def validate():
        with torch.no_grad():
            torch.manual_seed(7)
            return spec_loss(lar(ear(vx, norm_f0(vf))), vx).item()

    print("start val loss %.3f" % validate(), flush=True)
    for it in range(total):
        for g, base in zip(opt.param_groups, (5e-4, 1e-3)):
            g["lr"] = base * min(1, (it + 1) / 200) * 0.5 ** (max(0, it - a.babble) / max(1, a.real / 3))
        if it < a.babble:
            loss = babble_loss()
        else:
            x, f0 = data.batch(16, 100)
            c = ear(x, norm_f0(f0))
            rough = (c[:, 1:] - c[:, :-1])[..., 1:].abs().mean()
            loss = spec_loss(lar(c), x) + 0.5 * rough + 0.3 * babble_loss()
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        if torch.isfinite(gn):
            opt.step()
        if (it + 1) % 500 == 0 or it + 1 == total or it + 1 == a.babble:
            print("%s %d loss %.3f val %.3f %.1f min" % ("babble" if it < a.babble else "real", it + 1, loss.item(), validate(), (time.time() - t0) / 60), flush=True)
            torch.save({"ear": ear.state_dict(), "lar": lar.state_dict()}, ROOT / "ckpt" / a.out)


if __name__ == "__main__":
    (ROOT / "ckpt").mkdir(exist_ok=True)
    main()
