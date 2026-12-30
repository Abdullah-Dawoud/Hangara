"""The scale (الميزان). Real Egyptians say a sentence; the engine reads the same sentence; every letter is weighed against theirs.
Any dialect with a few hours of written recordings can be put in the other pan. For building only.

    python mizan.py hear      -> data/mizan/heard.json : how real people (ArzEn, CC BY-SA 4.0) said every letter: when, how long, and what was really heard"""
import csv
import json
import sys
import time

import numpy as np

from ear import ID, PH, STEP, Ear, phones
from masri import ROOT

O, A = ROOT / "data/mizan", ROOT / "data/arzen"


def never():
    """the lines the engine is tested with may never be learned from"""
    import clips4
    import clips6
    import clips7
    import clips10
    import clips11
    import clips13
    return set(clips4.TEST) | {t for t, *_ in clips6.WORDS} | set(clips7.lines()) | set(clips10.lines()) | set(clips13.lines())


def soft(lp, ph, prior):
    """like Ear.place, but every sound gets its share of every moment (forward-backward): lengths finer than one step. -> for each sound (centre, length), fit"""
    seq, own = [0], [-1]
    for i, (p, _) in enumerate(ph):
        if p == "":
            if seq[-1] != 0:
                seq.append(0); own.append(-1)
            continue
        if own[-1] >= 0 and False:
            seq.append(0); own.append(-1)
        seq.append(ID[p]); own.append(i)
    if seq[-1] != 0:
        seq.append(0); own.append(-1)
    s = lp[:, seq] - .6 * prior[seq]
    T, N = s.shape
    opt = np.array([q == 0 for q in seq])
    lo = -1e9
    def step(a, rev=False):
        if rev:
            b, c = np.r_[a[1:], lo], np.r_[np.where(opt[1:-1], a[2:], lo), lo, lo]
        else:
            b, c = np.r_[lo, a[:-1]], np.r_[lo, lo, np.where(opt[1:-1], a[:-2], lo)]
        return np.logaddexp(np.logaddexp(a, b), c)
    F, B = np.full((T, N), lo), np.full((T, N), lo)
    F[0, :2] = s[0, :2]
    for t in range(1, T):
        F[t] = step(F[t - 1]) + s[t]
    B[-1, -2:] = 0
    for t in range(T - 2, -1, -1):
        B[t] = step(B[t + 1] + s[t + 1], True)
    G = F + B
    G = np.exp(G - np.logaddexp.reduce(G, 1, keepdims=True))
    n, t = G.sum(0), (np.arange(T) + .5) @ G
    return {i: (float(t[k] / max(n[k], 1e-6)) * STEP, float(n[k]) * STEP) for k, i in enumerate(own) if i >= 0}, float(np.logaddexp(F[-1, -1], F[-1, -2]) / T), G, own


class Fast(Ear):
    """the same ear on the graphics card"""
    def __init__(self):
        super().__init__()
        self.m = self.m.half().cuda()

    def feel(self, x, sr=24000):
        from math import gcd

        from scipy.signal import resample_poly
        from ear import LAYER
        g = gcd(sr, 16000)
        y = resample_poly(np.asarray(x, float), 16000 // g, sr // g)
        y = np.pad((y - y.mean()) / (y.std() + 1e-7), 200)
        with self.t.inference_mode():
            return self.m(self.t.tensor(y[None], dtype=self.t.float16).cuda(), output_hidden_states=True).hidden_states[LAYER][0].float().cpu().numpy()


def weigh(ear, x, sr, ipa):
    """one recording against its letters -> [[sound, times doubled, centre, length, what was heard, how much surer than what was meant]], fit"""
    lp, ph = ear.chances(ear.feel(x, sr)), phones(ipa)
    if len(lp) < len(ph) + 4:
        return None
    sp, fit, G, own = soft(lp, ph, ear.prior)
    out = []
    for k, i in enumerate(own):
        if i < 0:
            continue
        w = G[:, k] / max(G[:, k].sum(), 1e-6)
        z = w @ lp - .6 * ear.prior
        h = 1 + int(np.argmax(z[1:]))
        mine = max(z[j] for j in range(1, len(PH)) if PH[j].rstrip("ː") == ph[i][0].rstrip("ː"))
        out.append([ph[i][0], ph[i][1], round(sp[i][0], 3), round(sp[i][1], 4), PH[h], round(float(z[h] - mine), 2)])
    return out, round(fit, 3)


def hear():
    import re

    import soundfile as sf
    from hangara import Lips
    O.mkdir(parents=True, exist_ok=True)
    bad, lips, ear, t0 = never(), Lips(), Fast(), time.time()
    rows = [q for d in ("train", "dev") for q in csv.DictReader(open(A / d / "metadata.csv", encoding="utf-8"))]
    rows = [q for q in rows if q["n_latin"] == "0" and 1.2 < float(q["duration"]) < 9 and int(q["n_words"]) > 2 and (A / "clips" / (q["utt_id"] + ".flac")).exists() and q["text"] not in bad]
    out = []
    for n, q in enumerate(rows):
        try:
            ipa = re.sub("[‹›]", "", lips(q["text"]))
            x, sr = sf.read(A / "clips" / (q["utt_id"] + ".flac"))
            r = weigh(ear, x if x.ndim < 2 else x.mean(1), sr, ipa)
        except Exception as e:
            print(q["utt_id"], repr(e)[:90]); continue
        if r:
            out.append(dict(utt=q["utt_id"], who=q["speaker"], text=q["text"], ipa=ipa, ph=r[0], fit=r[1], sec=float(q["duration"])))
        if n % 300 == 0:
            print(n, "of", len(rows), round(time.time() - t0), "s", flush=True)
    (O / "heard.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    f = np.array([q["fit"] for q in out])
    print(len(out), "lines", len({q["who"] for q in out}), "people", round(sum(q["sec"] for q in out) / 60), "minutes; fit", np.percentile(f, [5, 25, 50, 75, 95]).round(2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    globals()[sys.argv[1]]()
