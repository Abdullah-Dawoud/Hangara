"""An actress's real performances (EMNS corpus, Apache-2.0: 1181 lines, 8 feelings) taken apart into what the WORDS did and what the FEELING did.

A calm reader is asked how it would have said the same line, on her very clock; what is left between the two is the feeling alone: how far the pitch
leapt, where it broke, which syllable was held, where the strength went. No sound of hers is kept, only these movements, so any throat can play them
in any language.   python acting.py  -> data/acting.pkl   (building only)"""
import csv
import os
import pickle
import re
import sys

import numpy as np

from masri import ROOT

D = ROOT / "open/emns"
OUT = ROOT / "data/acting.pkl"
STOP = ",.!?…;:"


def grid(path):
    t = open(path, encoding="utf-8").read()
    out = {}
    for name, body in re.findall(r'name = "(\w+)"(.*?)(?=item \[\d|\Z)', t, re.S):
        out[name] = [(float(a), float(b), c) for a, b, c in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*?)"', body)]
    return out


def match(p, M):
    """our letters p (no stress marks) against the aligner's sounds M -> for every letter its [from, to]"""
    isv = lambda s: s[0] in "aeiouæɑɒɔəɚɛɜɪʊʌɐʉɝAIOWYᵻᵊ"
    n, m = len(p), len(M)
    C, B = np.zeros((n + 1, m + 1)), np.zeros((n + 1, m + 1), int)
    C[:, 0], C[0], B[1:, 0], B[0, 1:] = np.arange(n + 1), np.arange(m + 1), 1, 2
    for i in range(n):
        for j in range(m):
            c = 0 if p[i] == M[j][2][0] else .3 if isv(p[i]) == isv(M[j][2]) else 1.5
            z = (C[i, j] + c, C[i, j + 1] + 1, C[i + 1, j] + 1)
            B[i + 1, j + 1] = int(np.argmin(z)); C[i + 1, j + 1] = min(z)
    own, i, j = [[] for _ in p], n, m
    while i or j:
        b = B[i, j]
        if b == 0:
            own[i - 1].append(j - 1); i -= 1; j -= 1
        elif b == 1:
            i -= 1
        else:
            own[max(i - 1, 0)].append(j - 1); j -= 1
    T, at = [], M[0][0]
    for o in own:
        if o:
            at = M[max(o)][1]
            T.append([M[min(o)][0], at])
        else:
            T.append([at, at])
    for k in range(n):                                               # a letter nobody claimed takes half of its neighbour
        if T[k][1] - T[k][0] < .012:
            for j in (k - 1, k + 1):
                if 0 <= j < n and T[j][1] - T[j][0] > .03:
                    a, b = T[j]
                    c = (a + b) / 2
                    T[j], T[k] = ([a, c], [c, b]) if j < k else ([c, b], [a, c])
                    break
    return T


def read(r):
    """-> letters, their edges in seconds"""
    from tongues import english
    n = os.path.basename(r["audio_recording"])[:-5]
    g = grid(D / "align/cleaned_alignment" / (n + ".TextGrid"))
    W = [w for w in g["words"] if w[2]]
    said, stops = [], []
    for w in re.findall(r"[A-Za-z0-9][\w'’\-]*|[.,!?;:…—]+", r["utterance"]):
        if w[0].isalnum():
            said.append(w); stops.append("")
        elif said:
            stops[-1] = w[0] if w[0] in STOP else ","
    if len(said) != len(W) or any(a.lower()[0] != b[2][0] for a, b in zip(said, W)):
        return None
    stops[-1] = stops[-1] or "."
    q, e = "", [W[0][0]]
    for i, (w, s, (a, b, _)) in enumerate(zip(said, stops, W)):
        M = [p for p in g["phones"] if p[2] and p[0] >= a - 1e-4 and p[1] <= b + 1e-4]
        p = english(w).replace(" ", "").strip(STOP)
        if not M or not p or any(m[2] == "spn" for m in M):
            return None
        T, k = match([c for c in p if c not in "ˈˌ"], M), 0
        for c in p:
            q += c
            if c in "ˈˌ":
                e.append(e[-1])
            else:
                e.append(max(T[k][1], e[-1])); k += 1
        end = i + 1 == len(W)
        nx = g["words"][-1][1] if end else W[i + 1][0]
        if s or nx - b > .12:
            q += s or ","
            e.append(max(e[-1], min(e[-1] + .12, nx) if end else nx))
        if not end:
            q += " "
            e.append(max(nx, e[-1]))
    return q, np.array(e)


def strength(N):
    """her loudness in the throat's own units (log of power), with the noise of her room taken as silence"""
    lo, hi = np.percentile(N, 3), np.percentile(N, 90)
    E = 2 * N + 6.9 - 2 * hi                                         # her strong moments are as strong as the throat's strong moments
    return np.where(N < lo + .18 * (hi - lo), np.minimum(E, -5.), E)


def main():
    import soundfile as sf
    import torch as t

    from big import load
    from throat import H, pitch_of
    t.set_num_threads(6)
    m = load(ROOT / "open/Kokoro-82M/kokoro-v1_0.pth")
    V = t.load(ROOT / "open/Kokoro-82M/voices/bf_emma.pt", weights_only=True)
    F_ = np.linspace(0, 12000, 1025)
    z = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 12000 / 700), 82) / 2595) - 1)
    MEL = np.stack([np.clip(np.minimum((F_ - a) / (c - a), (d - F_) / (d - c)), 0, None) for a, c, d in zip(z, z[1:], z[2:])])
    win = np.zeros(2048)
    win[424:1624] = np.hanning(1200)
    R, bad = [], 0
    for k, r in enumerate(csv.DictReader(open(D / "metadata.csv", encoding="utf-8"), delimiter="|")):
        n = os.path.basename(r["audio_recording"])[:-5]
        w = D / "wav" / (n + ".wav")
        if r["status"] != "Complete" or not w.exists():
            continue
        o = read(r)
        if o is None or any(c not in m.vocab for c in o[0]):
            bad += 1
            continue
        q, e = o
        x = sf.read(str(w))[0]
        ids = t.tensor([[0, *[m.vocab[c] for c in q], 0]])
        edge = np.r_[max(0, e[0] - .06), e, e[-1] + .09]
        x = x[int(edge[0] * 24000): int(edge[-1] * 24000)]
        edge = (np.minimum(edge, edge[0] + len(x) / 24000) - edge[0]) * 40                # 25 ms frames
        T = int(np.ceil(edge[-1]))
        g = np.arange(T)[None]
        A = np.clip(np.minimum(edge[1:, None], g + 1) - np.maximum(edge[:-1, None], g), 0, 1)
        A[-1] += 1 - A.sum(0)
        with t.no_grad():
            p, s = m.predictor, V[len(q) - 1]
            ln, mask = t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool)
            d = p.text_encoder(m.bert_encoder(m.bert(ids, attention_mask=(~mask).int())).transpose(-1, -2), s[:, 128:], ln, mask)
            du = t.sigmoid(p.duration_proj(p.lstm(d)[0])).sum(-1)[0].numpy() / 40
            f, en = p.F0Ntrain(d.transpose(-1, -2) @ t.tensor(A[None], dtype=t.float32), s[:, 128:])
        l, on = pitch_of(np.asarray(x, float), 24000)
        S = np.lib.stride_tricks.sliding_window_view(np.pad(x, 1024 + 600), 2048)[600::300][: 2 * T]
        N = np.log(np.sqrt(((np.abs(np.fft.rfft(S * win)) @ MEL.T + 1e-5) ** 2).sum(1)))
        R.append(dict(name=n, text=r["utterance"], mood=r["emotion"].lower(), level=int(r["level"]), q=q, edge=edge, du=du, f0=f[0].numpy(), en=en[0].numpy(), l=l, on=on, step=H, N=N, wav=x.astype(np.float32)))
        if k % 200 == 0:
            print(k, len(R), bad, q, flush=True)
    pickle.dump(R, open(OUT, "wb"))
    print(len(R), "performances,", bad, "left out")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
