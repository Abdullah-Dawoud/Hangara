"""Find when each letter is spoken: every letter must explain its own sound.

Each letter (seen with its neighbours) predicts an average spectrum. A clip is
cut so that every piece looks like its letter, then the averages are refined on
those pieces, and so on. A space can not swallow vowels: they do not sound alike.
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

from align import A, prior
from larynx import LogMel
from player import VOCAB, encode, mask, path, viterbi
from train_ear import DEV, ROOT

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6000
K = 24                       # cepstral coefficients, plus their slopes


class Letters(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.c1, self.c2 = nn.Conv1d(d, d, 3, padding=1), nn.Conv1d(d, d, 3, padding=1)
        self.own = nn.Embedding(len(VOCAB), K * 2)
        self.ctx = nn.Conv1d(d, K * 2, 1)
        self.var = nn.Embedding(len(VOCAB), K * 2)
        nn.init.zeros_(self.own.weight), nn.init.zeros_(self.var.weight)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        x = F.dropout(F.relu(self.c1(x)), 0.1, self.training)
        x = F.dropout(F.relu(self.c2(x)), 0.1, self.training)
        return self.own(ids) + self.ctx(x).transpose(1, 2), self.var(ids).clamp(-3, 3)


def score(mu, lv, x):
    """Log likelihood of every frame under every letter: (B, T, N)."""
    p = torch.exp(-lv)
    q = torch.einsum("btk,bnk->btn", x ** 2, p) - 2 * torch.einsum("btk,bnk->btn", x, mu * p) + (mu ** 2 * p).sum(-1)[:, None]
    return -0.5 * (q + lv.sum(-1)[:, None]) / K


def feats(mel, x):
    """Numpy audio to (T, 48) level- and channel-free features."""
    j = torch.arange(80, device=mel.w.device)[None] + 0.5
    dct = torch.cos(torch.pi / 80 * j * torch.arange(K, device=mel.w.device)[:, None]) * (2 / 80) ** 0.5
    m = dct @ mel(torch.from_numpy(x * 0.06 / (np.sqrt((x ** 2).mean()) + 1e-6))[None].to(mel.w.device))[0]
    m = (m - m.mean(1, keepdim=True)) / (m.std(1, keepdim=True) + 1e-3)
    p = F.pad(m[None], (2, 2), mode="replicate")[0]
    d = (p[:, 4:] - p[:, :-4]) + 0.5 * (p[:, 3:-1] - p[:, 1:-3])
    return torch.cat([m, d / (d.std(1, keepdim=True) + 1e-3)]).T


def load():
    s = json.load(open(A / "split.json", encoding="utf-8"))
    items = [(u, "I01", s["text"][u]) for u in s["train"] if u in s["ok"]]
    items += [(r["utt"], r["speaker"], r["text"]) for r in json.load(open(A / "others.json", encoding="utf-8"))]
    if (A / "salama.json").exists():
        items += [(r["utt"], r["speaker"], r["text"]) for r in json.load(open(A / "salama.json", encoding="utf-8")) if not r["held"]]
    mel, data = LogMel().to(DEV), []
    with torch.no_grad():
        for u, sp, t in items:
            x, _ = sf.read(A / "clips" / f"{u}.flac", dtype="float32")
            x = x[: len(x) // 160 * 160]
            ids, T = encode(t), len(x) // 160
            if len(ids) < 4 or not 2 * len(ids) <= T <= 30 * len(ids):
                continue
            data.append((u, sp, torch.tensor(ids), feats(mel, x)))
    random.Random(1).shuffle(data)
    return data


def pack(b):
    n, T = torch.tensor([len(d[2]) for d in b]), torch.tensor([len(d[3]) for d in b])
    ids, x = torch.zeros(len(b), int(n.max()), dtype=torch.long), torch.zeros(len(b), int(T.max()), K * 2, device=DEV)
    for i, d in enumerate(b):
        ids[i, : len(d[2])] = d[2]
        x[i, : len(d[3])] = d[3]
    return ids.to(DEV), n.to(DEV), x, T.to(DEV)


def cut(net, ids, n, x, T, w):
    s = score(*net(ids), x)
    with torch.no_grad():
        q = s * K * 0.5
        if w:
            q = q + w * prior(n, T, ids.shape[1], x.shape[1])
        q = q.masked_fill(~mask(n, ids.shape[1])[:, None], -1e4)
        d = viterbi(q.float().cpu().numpy(), n.tolist(), T.tolist()).to(s.device)
    fit = s.gather(2, path(d, x.shape[1])[..., None])[..., 0]
    m = mask(T, x.shape[1])
    return (fit * m).sum(1) / T, d


def main():
    torch.manual_seed(0)
    random.seed(0)
    data = load()
    val, train = data[:80], data[80:]
    print("clips", len(data), flush=True)
    net = Letters().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    t0 = time.time()
    for it in range(STEPS):
        net.train()
        f = it / STEPS
        opt.param_groups[0]["lr"] = 2e-3 * (1 - 0.95 * f)
        w = max(0.0, 3 * (1 - f / 0.4))            # diagonal help fades out
        pool = sorted(random.sample(train, 96), key=lambda d: len(d[3]))
        i = random.randint(0, 72)
        fit, _ = cut(net, *pack(pool[i : i + 24]), w)
        opt.zero_grad()
        (-fit.mean()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (it + 1) % (STEPS // 8) == 0:
            net.eval()
            with torch.no_grad():
                ids, n, x, T = pack(val)
                good, d = cut(net, ids, n, x, T, 0)
                sh = ids.clone()
                for j in range(len(n)):
                    sh[j, 1 : n[j] - 1] = ids[j, 1 + torch.randperm(int(n[j]) - 2, device=DEV)]
                bad, _ = cut(net, sh, n, x, T, 0)
            print("hmm %d fit %.3f | unseen right %.3f shuffled %.3f, right wins %.0f%% | 1-frame letters %.0f%% | %.1f min" % (
                it + 1, fit.mean().item(), good.mean().item(), bad.mean().item(), (good > bad).float().mean().item() * 100,
                (d[mask(n, ids.shape[1])] == 1).float().mean().item() * 100, (time.time() - t0) / 60), flush=True)
    net.eval()
    out, by = {}, {}
    with torch.no_grad():
        for i in range(0, len(data), 24):
            b = data[i : i + 24]
            fit, d = cut(net, *pack(b), 0)
            for r, q, g in zip(b, d.tolist(), fit.tolist()):
                q = q[: len(r[2])]
                out[r[0]] = {"spk": r[1], "ids": r[2].tolist(), "dur": q, "fit": g}
                for c, v in zip(r[2].tolist(), q):
                    by.setdefault(VOCAB[c], []).append(v * 10)
    json.dump(out, open(A / "align.json", "w"))
    torch.save(net.state_dict(), ROOT / "ckpt/letters.pt")
    name = {" ": "space", "\u0001": "laugh", "\u0002": "hes", "\u0003": "hum"}
    print("median ms:", ", ".join("%s %d" % (name.get(c, c), np.median(v)) for c, v in sorted(by.items(), key=lambda q: -np.median(q[1])) if len(v) > 100))
    al = np.concatenate([o["dur"] for o in out.values()])
    print("letters at 10 ms: %.0f%%, longer than 0.5 s: %.1f%%" % ((al == 1).mean() * 100, (al > 50).mean() * 100))


if __name__ == "__main__":
    main()
