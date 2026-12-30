"""Speech without a neural network: remembered Egyptian words, cut and joined, then sung again by body.py.

    python memory.py build          align the recorded lists, keep only words that were heard right, pack them
    Memory().flat("text")           joined words (sound, sr, words)
    Memory().say("text", "sad")     performed

A word that was never recorded is made of the longest pieces of words that were.
"""
import json
import re
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from masri import ROOT

BANK = ROOT / "data" / "bank"
SR = 24000


def norm(t):
    t = re.sub("[\u064b-\u0652\u0670\u0640]", "", t)
    return re.sub("[أإآ]", "ا", t)


def build():
    import torch
    from align_hmm import Letters, cut, feats
    from larynx import LogMel
    from player import VOCAB, encode
    from tune import Listener, clean, edits
    net = Letters().eval()
    net.load_state_dict(torch.load(ROOT / "ckpt/letters.pt", map_location="cpu", weights_only=True))
    mel, L = LogMel(), json.load(open(BANK / "lists.json", encoding="utf-8"))
    ids = [i for i in range(len(L)) if (BANK / f"{i:03d}.wav").exists()]
    ys = [sf.read(BANK / f"{i:03d}.wav")[0].astype(np.float32) for i in ids]
    xs = [resample_poly(y, 2, 3).astype(np.float32) for y in ys]
    heard, ear = [], Listener()
    for j in range(0, len(xs), 24):
        heard += ear(xs[j: j + 24])
    del ear
    units, sound, at, lost = [], [], 0, 0
    for i, y, x, h in zip(ids, ys, xs, heard):
        x = x[: len(x) // 160 * 160]
        e = encode(L[i] + ".")
        with torch.no_grad():
            _, d = cut(net, torch.tensor([e]), torch.tensor([len(e)]), feats(mel, x)[None], torch.tensor([len(x) // 160]), 0)
        t = np.r_[0, np.cumsum(d[0].tolist()[: len(e)])] * 240
        k = 48
        en = np.array([np.sqrt((y[max(0, s - 120): s + 120] ** 2).mean() + 1e-12) for s in range(0, len(y), k)])
        ear_words, pos = clean(h).split(), 0
        words = L[i].replace("،", "").split()
        # letters of one word: a run without spaces or stops
        runs, now = [], []
        for q, c in enumerate(e):
            if VOCAB[c] in " .,?!":
                if now: runs.append(now)
                now = []
            else:
                now.append(q)
        if now: runs.append(now)
        for w, r in zip(words, runs):
            good = any(edits(clean(w), v) == 0 for v in ear_words[max(0, pos - 1): pos + 4])
            if not good:
                lost += 1
            pos += 1
            a, b = int(t[r[0]]), int(t[r[-1] + 1])
            def calm(s, back, on):                               # move a cut to the quietest moment close by
                lo, hi = max(0, (s - back) // k), min(len(en), (s + on) // k + 1)
                return (lo + int(np.argmin(en[lo:hi]))) * k
            a2, b2 = calm(a, 960, 720), calm(b, 720, 1440)
            if b2 - a2 < 1200:
                a2, b2 = a, b
            cuts = [int(np.clip(t[q] - a2, 0, b2 - a2)) for q in r] + [b2 - a2]
            cuts[0] = 0
            if len(r) != len(w):
                continue
            units.append(dict(w=norm(w), at=at, n=b2 - a2, c=cuts, ok=int(good)))
            q = y[a2:b2]
            sound.append(q * min(4.0, 0.09 / (np.sqrt((q ** 2).mean()) + 1e-6))); at += b2 - a2
    s = np.concatenate(sound)
    sf.write(BANK / "words.wav", s, SR)
    with sf.SoundFile(BANK / "words.ogg", "w", SR, 1, format="OGG", subtype="OPUS") as f:
        for i in range(0, len(s), 4096):
            f.write(s[i: i + 4096])
    json.dump(units, open(BANK / "words.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("words %d, heard wrong %d, sound %.1f min, packed %.2f MB + %.2f MB of cut marks" % (
        len(units), lost, len(s) / SR / 60, (BANK / "words.ogg").stat().st_size / 1e6, (BANK / "words.json").stat().st_size / 1e6))


class Memory:
    def __init__(self, packed=True):
        self.s = sf.read(BANK / ("words.ogg" if packed else "words.wav"))[0]
        self.u = json.load(open(BANK / "words.json", encoding="utf-8"))
        self.by, self.bits = {}, {}
        for u in self.u:
            if u["w"] not in self.by or u["ok"] > self.by[u["w"]]["ok"]:
                self.by[u["w"]] = u
        for u in self.by.values():
            w = u["w"]
            for a in range(len(w)):
                for b in range(a + 1, len(w) + 1):
                    key = (w[a:b], a == 0, b == len(w))
                    if key not in self.bits or u["ok"] > self.bits[key][0]["ok"]:
                        self.bits[key] = u, a, b

    def pieces(self, w):
        """The cheapest way to say w: whole if remembered, else few long pieces from the right place in a word."""
        if w in self.by and (self.by[w]["ok"] or len(w) < 3):
            return [(self.by[w], 0, len(w))]
        best = [(0, None, None)] + [(1e9, None, None)] * len(w)
        for b in range(1, len(w) + 1):
            for a in range(b):
                for first in (a == 0, not a == 0):
                    for last in (b == len(w), not b == len(w)):
                        q = self.bits.get((w[a:b], first, last))
                        if q:
                            wrong = (first != (a == 0)) + (last != (b == len(w)))
                            c = best[a][0] + 1 + 0.8 * wrong + (1.5 if b - a == 1 else 0) + 0.7 * (1 - q[0]["ok"])
                            if a and w[a] not in "بتثجحخدذرزسشصضطظعغفقكلمن":      # do not cut in front of a vowel
                                c += 0.8
                            if c < best[b][0]:
                                best[b] = c, a, q
        out, b = [], len(w)
        while b > 0 and best[b][2]:
            out.append(best[b][2]); b = best[b][1]
        return out[::-1]

    def flat(self, text):
        x, info, miss = np.zeros(int(0.05 * SR)), [], []
        toks = re.findall(r"[\u0621-\u064a]+|[.!?؟،,…]+", norm(text))
        for j, w in enumerate(toks):
            if not ("\u0621" <= w[0] <= "\u064a"):
                x = np.r_[x, np.zeros(int((0.14 if w[0] in "،," else 0.24) * SR))]
                if info: info[-1]["stop"] = w[0]
                continue
            ps = self.pieces(w)
            if len(ps) != 1: miss.append((w, [p[0]["w"][p[1]:p[2]] for p in ps]))
            a = len(x)
            for i, (u, p, q) in enumerate(ps):
                y = self.s[u["at"] + u["c"][p]: u["at"] + u["c"][q]].copy()
                k = min(int((0.006 if i == 0 else 0.012) * SR), len(y) // 3, len(x))
                r = np.sin(np.linspace(0, np.pi / 2, k))
                if k:
                    y[:k] *= r
                    x[-k:] = x[-k:] * r[::-1] + y[:k]
                x = np.r_[x, y[k:]]
            info.append(dict(w=w, a=a / SR, b=len(x) / SR, stop=""))
        return np.r_[x, np.zeros(int(0.05 * SR))], SR, info, miss

    def say(self, text, feel="normal", **k):
        from body import act
        y, sr, info, _ = self.flat(text)
        return act(y, sr, feel, words=info, **k), sr


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["build"]:
        build()
