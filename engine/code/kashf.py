"""The finder (الكشّاف). Nobody tells it which words are wrong: it asks real people.

Every word our reader would say is laid on real recordings of the same sentence. Then it is said in all the other ways a dialect could say it (another vowel, a
vowel less, the helping vowel one letter later, a real q, a long vowel ...) and each way is weighed on the same piece of sound. Where many different people agree on
another way, the reader is wrong, or right only in some places: before a vowel, before a rest, for a she. Works for any dialect with written recordings. For building only.

    python kashf.py hear      -> data/kashf/lp.pkl    what the ear hears in every recording (once)
    python kashf.py ask NAME  -> data/kashf/NAME.pkl  every word, every way, how much better (+) or worse (-) real people fit it"""
import collections
import csv
import json
import pickle
import re
import sys
import time

import numpy as np

from ear import ID, PH, STEP, phones
from masri import ROOT

O, A = ROOT / "data/kashf", ROOT / "data/arzen"
V = "aeiouɑ"


def lines():
    from mizan import never
    bad = never()
    Q = [q for d in ("train", "dev") for q in csv.DictReader(open(A / d / "metadata.csv", encoding="utf-8"))]
    return [q for q in Q if 1.2 < float(q["duration"]) < 11 and int(q["n_words"]) > 2 and q["text"] not in bad and (A / "clips" / (q["utt_id"] + ".flac")).exists()]


def hear():
    import soundfile as sf
    from mizan import Fast
    O.mkdir(parents=True, exist_ok=True)
    ear, out, t0, Q = Fast(), {}, time.time(), lines()
    for n, q in enumerate(Q):
        x, sr = sf.read(A / "clips" / (q["utt_id"] + ".flac"))
        out[q["utt_id"]] = (ear.chances(ear.feel(x if x.ndim < 2 else x.mean(1), sr)) - .6 * ear.prior).astype(np.float16)
        time.sleep(.03)                                              # the machine stays cool
        if n % 500 == 0:
            print(n, "of", len(Q), round(time.time() - t0), "s", flush=True)
    pickle.dump(out, open(O / "lp.pkl", "wb"))


def path(s, opt):
    """best path through the sounds (Viterbi) -> where every sound begins and ends"""
    T, N = s.shape
    D, B = np.full(N, -1e9), np.zeros((T, N), np.int8)
    D[:2] = s[0, :2]
    skip = np.r_[False, False, opt[1:-1]]
    for t in range(1, T):
        b, c = np.r_[-1e9, D[:-1]], np.where(skip, np.r_[-1e9, -1e9, D[:-2]], -1e9)
        m = np.stack([D, b, c])
        B[t] = m.argmax(0)
        D = m.max(0) + s[t]
    j = N - 1 if D[-1] > D[-2] else N - 2
    p = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        p[t] = j
        j -= int(B[t, j])
    return p


def fits(W, ways):
    """a piece of sound (T, sounds) and several ways to say it (lists of sound numbers) -> how well each fits (all paths together)"""
    n = max(map(len, ways))
    S = np.stack([W[:, w + [0] * (n - len(w))] for w in ways])       # ways, T, n
    end = np.array([len(w) - 1 for w in ways])
    a = np.full((len(ways), n), -1e9)
    a[:, 0] = S[:, 0, 0]
    for t in range(1, S.shape[1]):
        a[:, 1:] = np.logaddexp(a[:, 1:], a[:, :-1])
        a += S[:, t]
    return a[np.arange(len(ways)), end]


HEAVY = re.compile("ˤ|q")


def ways(w):
    """one word of ours -> {how it was changed: the word said that way}; the mark of the beat stays where it was"""
    u, out = w.replace("ˈ", ""), {}
    t = re.findall("[^ː ˤ]ˤ?ː?", u)                                  # letters
    isv = [c[0] in V for c in t]
    dark = "ɑ" if "ɑ" in u else "a"
    n = len(t)

    def put(k, z):
        z = "".join(z)
        if z != u and not re.search(f"[^{V}ː]ˤ?[^{V}ː]ˤ?[^{V}ː]", re.sub("ˤ", "", z)) and not re.match(f"[^{V}][^{V}ː]", re.sub("ˤ", "", z)):
            out.setdefault(z, k)
    for i, c in enumerate(t):
        a, b = t[:i], t[i + 1:]
        if isv[i] and not c.endswith("ː"):
            for g, me in (("a", "aɑ"), ("i", "ie"), ("u", "uo")):
                if c not in me:
                    x = dark if g == "a" else "e" if g == "i" and "e" in u and "i" not in u else g
                    put(f"{c}>{g}", a + [x] + b)
            if 0 < i < n - 1:
                put(f"-{c}", a + b)
                if n > i + 2 and not isv[i + 1] and not isv[i + 2]:       # ʔitni -> ʔtini: the helping vowel stands one letter later
                    put("later", a + [t[i + 1], c] + t[i + 2:])
            put(f"{c}>long", a + [c + "ː"] + b)
        elif isv[i]:
            put(f"{c}>short", a + [c[0]] + b)
            for x in ("aː", "iː", "uː", "eː", "oː"):
                if c.replace("ɑ", "a") != x:
                    put(f"{c}>{x}", a + [x] + b)
        elif c == "ʔ" and i:
            put("ʔ>q", a + ["q"] + b)
        elif c == "q":
            put("q>ʔ", a + ["ʔ"] + b)
        elif c in "sz" and i:
            put(f"{c}>t/d", a + ["t" if c == "s" else "d"] + b)
        elif c == "ɡ":
            put("ɡ>ʒ", a + ["ʒ"] + b)
        if i + 1 < n and not isv[i] and not isv[i + 1] and t[i] != t[i + 1]:
            for x in "iua":
                put(f"+{x}", a + [c, x] + b)
        if i + 2 < n and not isv[i] and not isv[i + 1] and isv[i + 2] and t[i] != t[i + 1] and i and not c.endswith("ː"):
            pass
    return {z: k for z, k in out.items()}


def ask(name="now", most=None):
    """every word on every recording"""
    from hangara import Lips
    LP, lips, t0, out = pickle.load(open(O / "lp.pkl", "rb")), Lips(), time.time(), []
    Q = [q for q in lines() if q["utt_id"] in LP][:int(most) if most else None]
    num = lambda s: [ID[p] for p, _ in phones(s) if p]
    keep = {}
    for n, q in enumerate(Q):
        try:
            ipa = re.sub("[‹›]", "", lips(q["text"]))
        except Exception:
            continue
        lp = LP[q["utt_id"]].astype(np.float32)
        W = [(m[0].strip(",.?!…"), m[0][-1] if m[0][-1] in ",.?!…" else "") for m in re.finditer("[^ ]+", ipa)]
        W = [(w, s) for w, s in W if w]
        seq, own = [0], [-1]
        for i, (w, s) in enumerate(W):
            for p in num(w):
                seq.append(p); own.append(i)
            seq.append(0); own.append(-1)                            # a rest may stand between any two words
        if len(lp) < len(seq) * .8:
            continue
        s = lp[:, seq]
        p = path(s, np.array(seq) == 0)
        fit = s[np.arange(len(s)), p].mean()
        own = np.array(own)[p]
        text = re.findall("[ء-ي\u064b-\u0652A-Za-z0-9]+", q["text"])
        same = len(text) == len(W)
        for i, (w, stop) in enumerate(W):
            z = np.flatnonzero(own == i)
            if len(z) < 3 or not 3 <= len(w.replace("ˈ", "")) <= 14:
                continue
            if w not in keep:
                keep[w] = ways(w)
            alt = keep[w]
            if not alt:
                continue
            # the last sound before and the first sound after stay as they are
            a, b = max(0, z[0] - 4), min(len(lp), z[-1] + 5)
            L, R = (num(W[i - 1][0])[-1:] if i and own[max(0, z[0] - 1)] == i - 1 else [0]), (num(W[i + 1][0])[:1] if i + 1 < len(W) and own[min(len(own) - 1, z[-1] + 1)] == i + 1 else [0])
            f = fits(lp[a:b], [L + num(x) + R for x in [w, *alt]])
            nxt = W[i + 1][0].replace("ˈ", "") if i + 1 < len(W) else ""
            out.append(dict(utt=q["utt_id"], who=q["speaker"], w=w.replace("ˈ", ""), t=text[i] if same else "", before=text[i - 1] if same and i else "", after=text[i + 1] if same and i + 1 < len(text) else "", nxt=nxt[:1], rest=R == [0], own=float(f[0]) / (b - a), fit=float(fit),
                            d=(f[1:] - f[0]).astype(np.float32)))
        if n % 500 == 0:
            print(n, "of", len(Q), round(time.time() - t0), "s", len(out), "words", flush=True)
    pickle.dump(dict(rows=out, ways={w.replace("ˈ", ""): list(a.items()) for w, a in keep.items()}), open(O / f"{name}.pkl", "wb"))
    print(len(out), "words on", len({r["utt"] for r in out}), "lines", len({r["who"] for r in out}), "people", round(time.time() - t0), "s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    globals()[sys.argv[1]](*sys.argv[2:])
