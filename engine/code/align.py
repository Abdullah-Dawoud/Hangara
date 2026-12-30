"""Find when each letter is spoken, in every clip.

Kept small and short-sighted on purpose (it sees a few letters and ~70 ms of
sound), so it must learn what letters sound like instead of memorising clips.
A diagonal prior tells it that text and sound advance together.
"""
import json
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from larynx import LogMel
from player import VOCAB, encode, mask, viterbi
from train_ear import DEV, ROOT

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8000
A = ROOT / "data/arzen"


class Aligner(nn.Module):
    def __init__(self, d=80):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), 192, padding_idx=0)
        self.t = nn.Sequential(nn.Conv1d(192, 384, 3, padding=1), nn.ReLU(), nn.Dropout(0.1), nn.Conv1d(384, d, 1))
        self.m = nn.Sequential(nn.Conv1d(80, 256, 5, padding=2), nn.ReLU(), nn.Dropout(0.1), nn.Conv1d(256, 160, 3, padding=1), nn.ReLU(), nn.Conv1d(160, d, 1))

    def forward(self, ids, n, mel, T, w=1.0):
        a, b = self.t(self.emb(ids).transpose(1, 2)), self.m(mel)
        lp = -torch.cdist(b.transpose(1, 2), a.transpose(1, 2)) ** 2 / a.shape[1] ** 0.5
        lp = lp.masked_fill(~mask(n, ids.shape[1])[:, None], -1e4).log_softmax(-1)
        return (lp + w * prior(n, T, ids.shape[1], mel.shape[-1])).clamp(min=-1e4)


def prior(n, T, N, M):
    """Beta-binomial: letter k is most likely around k/n of the clip."""
    k = torch.arange(N, device=n.device, dtype=torch.float)[None, None]
    t = torch.arange(1, M + 1, device=n.device, dtype=torch.float)[None, :, None]
    nn_, TT = (n - 1).float()[:, None, None], T.float()[:, None, None]
    t = torch.minimum(t, TT)
    al, be = t, TT - t + 1
    g = torch.lgamma
    k = torch.minimum(k, nn_)
    return (g(nn_ + 1) - g(k + 1) - g(nn_ - k + 1) + g(k + al) + g(nn_ - k + be) - g(nn_ + al + be) - g(al) - g(be) + g(al + be))


def fsum(lp, n, T):
    full = torch.cat([torch.full_like(lp[..., :1], -1e4), lp], -1).transpose(0, 1)
    tgt = torch.arange(1, lp.shape[2] + 1, device=lp.device)[None].expand(len(n), -1)
    return F.ctc_loss(full, tgt, T, n, reduction="none", zero_infinity=True) / T


def main():
    torch.manual_seed(0)
    random.seed(0)
    s = json.load(open(A / "split.json", encoding="utf-8"))
    items = [(u, "I01", s["text"][u]) for u in s["train"] if u in s["ok"]]
    items += [(r["utt"], r["speaker"], r["text"]) for r in json.load(open(A / "others.json", encoding="utf-8"))]
    mel, data = LogMel().to(DEV), []
    with torch.no_grad():
        for u, sp, t in items:
            x, _ = sf.read(A / "clips" / f"{u}.flac", dtype="float32")
            x = x[: len(x) // 160 * 160]
            ids = encode(t)
            T = len(x) // 160
            if len(ids) < 4 or not 2 * len(ids) <= T <= 30 * len(ids):
                continue
            m = mel(torch.from_numpy(x * 0.06 / (np.sqrt((x ** 2).mean()) + 1e-6))[None].to(DEV))[0]
            m = (m - m.mean(1, keepdim=True)) / (m.std() + 1e-3)
            data.append((u, sp, torch.tensor(ids), m.half()))
    random.Random(1).shuffle(data)
    val, train = data[:80], data[80:]
    print("clips", len(data), "of", len(items), "hours %.1f" % (sum(d[3].shape[1] for d in data) / 3.6e5), flush=True)

    def pack(b):
        n, T = torch.tensor([len(d[2]) for d in b]), torch.tensor([d[3].shape[1] for d in b])
        ids, m = torch.zeros(len(b), int(n.max()), dtype=torch.long), torch.zeros(len(b), 80, int(T.max()), device=DEV)
        for i, d in enumerate(b):
            ids[i, : len(d[2])] = d[2]
            m[i, :, : d[3].shape[1]] = d[3].float()
        return ids.to(DEV), n.to(DEV), m, T.to(DEV)

    net = Aligner().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    t0 = time.time()
    for it in range(STEPS):
        net.train()
        opt.param_groups[0]["lr"] = 1e-3 * min(1, (it + 1) / 200) * (1 - 0.95 * it / STEPS)
        pool = sorted(random.sample(train, 96), key=lambda d: d[3].shape[1])
        i = random.randint(0, 72)
        ids, n, m, T = pack(pool[i : i + 24])
        loss = fsum(net(ids, n, m, T), n, T).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (it + 1) % (STEPS // 8) == 0:
            net.eval()
            with torch.no_grad():
                ids, n, m, T = pack(val)
                good = fsum(net(ids, n, m, T, 0.0), n, T).mean().item()
                # Same letters in shuffled order: must fit clearly worse
                sh = ids.clone()
                for j in range(len(n)):
                    sh[j, : n[j]] = ids[j, torch.randperm(int(n[j]), device=DEV)]
                bad = fsum(net(sh, n, m, T, 0.0), n, T).mean().item()
            print("align %d train %.3f | unseen right text %.3f shuffled %.3f | %.1f min" % (it + 1, loss.item(), good, bad, (time.time() - t0) / 60), flush=True)
    net.eval()
    out, by = {}, {}
    with torch.no_grad():
        for i in range(0, len(data), 24):
            b = data[i : i + 24]
            ids, n, m, T = pack(b)
            d = viterbi(net(ids, n, m, T).float().cpu().numpy(), n.tolist(), T.tolist())
            for r, q in zip(b, d):
                q = q[: len(r[2])].tolist()
                out[r[0]] = {"spk": r[1], "ids": r[2].tolist(), "dur": q}
                for c, v in zip(r[2].tolist(), q):
                    by.setdefault(VOCAB[c], []).append(v * 10)
    json.dump(out, open(A / "align.json", "w"))
    torch.save(net.state_dict(), ROOT / "ckpt/align.pt")
    name = {" ": "space", "\u0001": "laugh", "\u0002": "hes", "\u0003": "hum"}
    print("median ms:", ", ".join("%s %d" % (name.get(c, c), np.median(v)) for c, v in sorted(by.items(), key=lambda q: -np.median(q[1])) if len(v) > 50))
    al = np.concatenate([o["dur"] for o in out.values()])
    print("letters stuck at 10 ms: %.0f%%, longer than 0.5 s: %.1f%%" % ((al == 1).mean() * 100, (al > 50).mean() * 100))


if __name__ == "__main__":
    main()
