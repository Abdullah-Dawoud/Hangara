"""The player: reads Egyptian text and moves the 16 curves of the larynx.

letters -> how long each lasts -> curves (by flow matching, so the melody varies
like a person's instead of coming out as a flat average).
"""
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from larynx import NC, Block

AR = "ابتثجحخدذرزسشصضطظعغفقكلمنهويىةءآأؤإئ"
LA = "abcdefghijklmnopqrstuvwxyz'"
TAGS = {"[LAUGHTER]": "\u0001", "[HES]": "\u0002", "[HUM]": "\u0003"}
VOCAB = ["<pad>", " ", ".", ",", "?", "!"] + list(TAGS.values()) + list(AR) + list(LA)
IDX = {c: i for i, c in enumerate(VOCAB)}


def encode(t):
    """Transcript or user text to letter ids. Vowel marks are dropped for now:
    the training transcripts have none, so the model could not use them."""
    for k, v in TAGS.items():
        t = t.replace(k, f" {v} ")
    t = re.sub(r"\[[^\]]*\]|<[^>]*>", " ", t)
    t = re.sub("[\u064b-\u0652\u0670\u0640+#]", "", t.lower())
    t = t.translate(str.maketrans({"؟": "?", "،": ",", "؛": ",", ":": ",", "…": ".", "’": "'", "پ": "ب", "چ": "ج", "ڤ": "ف", "گ": "ج"}))
    t = "".join(c if c in IDX else " " for c in t)
    t = re.sub(r"\s*([.,?!])[\s.,?!]*", r"\1 ", t)
    t = " " + re.sub(" +", " ", t).strip() + " "
    return [IDX[c] for c in t]


def mask(n, size):
    return torch.arange(size, device=n.device)[None] < n[:, None]


class Reader(nn.Module):
    """Letters with their context: neighbours by convolution, sentence by attention."""

    def __init__(self, d, layers=4):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.conv = nn.ModuleList([Block(d, 2, 5) for _ in range(layers)])
        self.att = nn.ModuleList([nn.MultiheadAttention(d, 4, dropout=0.2, batch_first=True) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

    def forward(self, ids, m, spk):
        d = self.emb.embedding_dim
        pos = torch.arange(ids.shape[1], device=ids.device)[:, None] * torch.exp(torch.arange(0, d, 2, device=ids.device) * (-math.log(1e4) / d))
        x = self.emb(ids) + spk[:, None] + 0.1 * torch.cat([pos.sin(), pos.cos()], -1)
        for c, a, n in zip(self.conv, self.att, self.norm):
            x = c((x * m[..., None]).transpose(1, 2)).transpose(1, 2)
            q = n(x)
            x = x + a(q, q, q, key_padding_mask=~m, need_weights=False)[0]
        return x * m[..., None]


class Player(nn.Module):
    def __init__(self, speakers, d=192, dd=256, layers=7, look=False, knobs=False):
        super().__init__()
        self.spk = nn.Embedding(speakers, d)
        self.reader = Reader(d)
        self.dur_in, self.dur = nn.Conv1d(d + 1, d, 1), nn.Sequential(Block(d, 2, 5), Block(d, 2, 5))
        self.dur_t, self.dur_out = nn.Linear(64, d), nn.Conv1d(d, 1, 1)
        self.knobs = nn.Linear(3, d, bias=False) if knobs else None      # pitch, mouth size, haste
        self.look = look        # v3: place inside the letter, and a glance at the letters around
        self.inp = nn.Conv1d(NC + d + d + 3 * look, dd, 1)
        if look:
            self.q = nn.ModuleList([nn.Linear(dd, dd) for _ in range(layers // 3)])
            self.kv = nn.ModuleList([nn.Linear(d, 2 * dd) for _ in range(layers // 3)])
            self.o = nn.ModuleList([nn.Linear(dd, dd) for _ in range(layers // 3)])
            self.near = nn.Parameter(torch.zeros(layers // 3, 4) + torch.tensor([1.0, 0.0, -1.0, -2.0]))
        self.time = nn.Sequential(nn.Linear(64, dd), nn.GELU(), nn.Linear(dd, dd))
        self.body = nn.ModuleList([Block(dd, 3, 9) for _ in range(layers)])
        self.out = nn.Conv1d(dd, NC, 1)

    @staticmethod
    def wave(t):
        a = t[:, None] * 1000 * torch.exp(torch.arange(32, device=t.device) * (-math.log(1e4) / 32))
        return torch.cat([a.sin(), a.cos()], -1)

    @staticmethod
    def place(dur, T):
        """Per frame: how far into its letter, from both ends; and distance to every letter's middle."""
        e, k = dur.cumsum(1), path(dur, T)
        t = torch.arange(T, device=dur.device)[None] + 0.5
        end, len_ = e.gather(1, k).float(), dur.gather(1, k).float().clamp(min=1)
        far = (t[..., None] - (e.float() - dur / 2)[:, None]) / 10
        return torch.stack([(t - end + len_) / len_, (end - t) / len_, len_.log() / 2], -1).clamp(-1, 2), far

    def flow(self, x, t, h, spk, m, near=None):
        """x (B, T, 16) noisy curves, h (B, T, d) stretched letters."""
        z = [x, h, spk[:, None].expand(-1, x.shape[1], -1)]
        if self.look:
            letters, lm, (inside, far) = near
            z.append(inside)
        y = self.inp(torch.cat(z, -1).transpose(1, 2))
        e = self.time(self.wave(t))[..., None]
        for i, b in enumerate(self.body):
            y = b((y + e) * m[:, None])
            j = i // 3
            if self.look and i % 3 == 1 and j < len(self.q):
                B, T, N = far.shape
                cut = lambda w: w.view(B, -1, 4, w.shape[-1] // 4).transpose(1, 2)
                k, v = self.kv[j](letters).chunk(2, -1)
                bias = -F.softplus(self.near[j])[None, :, None, None] * far[:, None] ** 2
                bias = bias.masked_fill(~lm[:, None, None], -1e4)
                w = F.scaled_dot_product_attention(cut(self.q[j](y.transpose(1, 2))), cut(k), cut(v), attn_mask=bias.to(y.dtype))
                y = y + self.o[j](w.transpose(1, 2).reshape(B, T, -1)).transpose(1, 2)
        return self.out(y).transpose(1, 2)

    def dflow(self, x, t, h):
        y = self.dur_in(torch.cat([h, x[..., None]], -1).transpose(1, 2)) + self.dur_t(self.wave(t))[..., None]
        return self.dur_out(self.dur(y))[:, 0]

    def who(self, spk_id, turn=None):
        s = self.spk(spk_id)
        return s if turn is None or self.knobs is None else s + self.knobs(turn)

    def forward(self, ids, n, dur, c, T, spk_id, turn=None, hear=None):
        spk, m, mt = self.who(spk_id, turn), mask(n, ids.shape[1]), mask(T, c.shape[1])
        h = self.reader(ids, m, spk)
        # Sometimes hide the text, so that speak() can push away from textless mumbling
        keep = (torch.rand(len(n), 1, 1, device=h.device) > 0.15).float()
        h1 = F.dropout(h, 0.1, self.training) * keep
        hh = stretch(h1, dur, c.shape[1])
        near = (h1, m, self.place(dur, c.shape[1])) if self.look else None
        B = len(n)
        t = torch.rand(B, device=c.device)
        x1 = c * 4 - 2
        x0 = torch.randn_like(x1)
        x = x0 + (x1 - x0) * t[:, None, None]
        v = self.flow(x, t, hh, spk, mt, near).float()
        lf = (((v - (x1 - x0)) ** 2) * mt[..., None]).sum() / mt.sum() / NC
        la = lf.new_zeros(())
        if hear is not None:
            # Where this step would land, compared by ear with the real movement
            land = ((x + (1 - t[:, None, None]) * v + 2) / 4).clamp(0, 1)
            # Every moment is judged alone, so a random handful per step is enough
            some = mt.flatten().nonzero()[:, 0]
            some = some[torch.randperm(len(some), device=some.device)[:1500]]
            w = t[:, None].expand(mt.shape).flatten()[some]
            with torch.no_grad():
                want = hear(c.reshape(-1, 1, NC)[some])
            la = ((hear(land.reshape(-1, 1, NC)[some]) - want).abs().mean((1, 2)) * w).mean()
        d1 = torch.log(dur.clamp(min=1).float()) - 1.8
        d0 = torch.randn_like(d1)
        td = torch.rand(B, device=c.device)
        v = self.dflow(d0 + (d1 - d0) * td[:, None], td, h.detach())
        ld = (((v - (d1 - d0)) ** 2) * m).sum() / m.sum()
        return lf, ld, la

    @torch.no_grad()
    def speak(self, text, spk_id, steps=16, calm=0.7, speed=1.0, seed=0, guide=2.0, dcalm=0.5, dur=None, turn=(0.0, 0.0, 0.0)):
        dev = self.out.weight.device
        g = torch.Generator(dev).manual_seed(seed)
        ids = torch.tensor([encode(text)], device=dev)
        n = torch.tensor([ids.shape[1]], device=dev)
        spk = self.who(torch.tensor([spk_id], device=dev), torch.tensor([turn], device=dev, dtype=torch.float))
        h = self.reader(ids, mask(n, ids.shape[1]), spk)
        x = torch.randn(ids.shape, device=dev, generator=g) * dcalm
        for i in range(steps):
            x = x + self.dflow(x, torch.full((1,), i / steps, device=dev), h) / steps
        if dur is None:
            dur = (torch.exp(x + 1.8) / speed).round().clamp(1, 80).long()
        T = int(dur.sum())
        hh, mt = stretch(h, dur, T), torch.ones(1, T, dtype=torch.bool, device=dev)
        y = torch.randn(1, T, NC, device=dev, generator=g) * calm
        near = None
        if self.look:
            near = (torch.cat([h, h * 0]), mask(n, ids.shape[1]).expand(2, -1), tuple(q.expand(2, -1, -1) for q in self.place(dur, T)))
        for i in range(steps):
            t = torch.full((2,), i / steps, device=dev)
            v = self.flow(y.expand(2, -1, -1), t, torch.cat([hh, hh * 0]), spk.expand(2, -1), mt.expand(2, -1), near)
            y = y + (v[1:] + guide * (v[:1] - v[1:])) / steps
        c = ((y + 2) / 4).clamp(0, 1)
        # Vocal folds are either working or off: half-on is what buzzes
        c[..., 1] = torch.where(c[..., 1] < 0.3, 0.0, c[..., 1])
        return c, dur


def load_player(w):
    """Build the player that fits these weights."""
    p = Player(*w["spk.weight"].shape, w["inp.weight"].shape[0], 1 + max(int(k.split(".")[1]) for k in w if k.startswith("body.")), "near" in w, "knobs.weight" in w)
    p.load_state_dict(w)
    return p.to(w["spk.weight"].device).eval()


def path(dur, T):
    e = dur.cumsum(1)
    return torch.searchsorted(e.contiguous(), torch.arange(T, device=dur.device)[None].repeat(len(dur), 1), right=True).clamp(max=dur.shape[1] - 1)


def stretch(h, dur, T):
    return h.gather(1, path(dur, T)[..., None].expand(-1, -1, h.shape[-1]))


def viterbi(lp, ns, Ts):
    """Best left-to-right path, whole batch at once; every letter gets a frame."""
    B, T, N = lp.shape
    r, ns, Ts = np.arange(B), np.asarray(ns), np.asarray(Ts)
    q = np.full((B, N), -1e9, np.float32)
    q[:, 0] = lp[:, 0, 0]
    move = np.zeros((T, B, N), bool)
    edge = np.full((B, 1), -1e9, np.float32)
    for t in range(1, T):
        prev = np.concatenate((edge, q[:, :-1]), 1)
        move[t] = prev > q
        q = np.maximum(q, prev) + lp[:, t]
    out, j = np.zeros((B, N), np.int64), ns - 1
    for t in range(T - 1, -1, -1):
        on = t < Ts
        out[r[on], j[on]] += 1
        j = np.where(on & move[t, r, j], j - 1, j)
    return torch.from_numpy(out)

if __name__ == "__main__":
    print(encode("[LAUGHTER] إنت كنت فين؟ ال+major بتاعك إيه"))
    torch.manual_seed(0)
    p = Player(3, look=True)
    print("player %.2fM params" % (sum(q.numel() for q in p.parameters()) / 1e6))
    n, T = torch.tensor([12, 9]), torch.tensor([90, 60])
    ids = torch.randint(1, len(VOCAB), (2, 12)) * mask(n, 12)
    r = p(ids, n, torch.tensor([[7] * 11 + [13], [7] * 8 + [4, 0, 0, 0]]), torch.rand(2, 90, NC), T, torch.tensor([0, 2]))
    print("losses", [round(v.item(), 3) for v in r])
    sum(r).backward()
    print("no gradient:", [k for k, q in p.named_parameters() if q.grad is None])
    c, d = p.speak("إزيك عامل إيه؟", 1)
    print("speak", tuple(c.shape), "frames per letter", d.tolist())
    a = np.full((1, 6, 3), -5.0)
    for t, k in enumerate([0, 0, 1, 1, 1, 2]):
        a[0, t, k] = 0
    print("viterbi expects [2, 3, 1]:", viterbi(a, [3], [6]).tolist())
