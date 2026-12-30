"""The Egyptian ear: hears speech sound by sound and says which sound came out wrong and whether its time is human. For building only.

Features: the lower half of an open multilingual listener (wav2vec2-xlsr-53, Apache-2.0). What it does not know, Egyptian sounds, is taught here in a few
minutes: first from the old Egyptian reader (whose every sound we can place exactly), then from real Cairenes (ArzEn corpus, CC BY-SA 4.0).

    python ear.py learn            -> open/ear.npz and data/human_time.json
    Ear().check(wave, ipa)         -> every sound: what was meant, what was heard, how sure, from, to"""
import csv
import json
import sys

import numpy as np

from masri import ROOT

HOME, BOX, LAYER, STEP = ROOT / "open/ear-ipa", ROOT / "open/ear.npz", 14, .02
PH = ["", "a", "aː", "ɑ", "ɑː", "i", "iː", "e", "eː", "u", "uː", "o", "oː", *"btdkɡqʔfszʃʒxɣħʕhmnlrwj", "v", "p"]
ID = {p: i for i, p in enumerate(PH)}


def phones(ipa):
    """our letters -> [(sound, how many letters it lasts for)]: a doubled consonant is one long sound; stops are ''"""
    out, i = [], 0
    while i < len(ipa):
        c = ipa[i]
        i += 1
        if c in "ˈˌˤː ":
            continue
        if c in ",.?!…":
            c = ""
        elif c not in "aeiouɑ" and c not in ID:
            continue
        if i < len(ipa) and ipa[i] == "ː" and c and c in "aeiouɑ":
            c += "ː"
            i += 1
        if out and out[-1][0] == c and (not c or c[0] not in "aeiouɑ"):
            out[-1][1] += 1
        else:
            out.append([c, 1])
    return out


class Ear:
    def __init__(self, blank=False):
        import torch
        import transformers
        transformers.logging.set_verbosity_error()
        self.t = torch
        self.m = transformers.Wav2Vec2ForCTC.from_pretrained(str(HOME)).wav2vec2.eval()
        self.m.encoder.layers = self.m.encoder.layers[:LAYER]
        if not blank:
            q = np.load(BOX)
            self.W, self.b, self.mu, self.sd, self.prior = (q[k] for k in ("W", "b", "mu", "sd", "prior"))

    def feel(self, x, sr=24000):
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        y = resample_poly(np.asarray(x, float), 16000 // g, sr // g)
        y = np.pad((y - y.mean()) / (y.std() + 1e-7), 200)
        with self.t.inference_mode():
            return self.m(self.t.tensor(y[None], dtype=self.t.float32), output_hidden_states=True).hidden_states[LAYER][0].numpy()

    def chances(self, F):
        z = (F - self.mu) / self.sd @ self.W.T + self.b
        z -= z.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))

    def place(self, lp, ph, free=True):
        """Viterbi: when does each sound start. A silence is allowed at both ends and between any two sounds that are at a word edge (free)."""
        seq = [0]
        own = [-1]
        for i, (p, _) in enumerate(ph):
            if p == "":
                if seq[-1] != 0:
                    seq.append(0); own.append(-1)
                continue
            seq.append(ID[p]); own.append(i)
        if seq[-1] != 0:
            seq.append(0); own.append(-1)
        s = lp[:, seq] - .6 * self.prior[seq]
        T, N = s.shape
        D, B = np.full((T, N), -1e9), np.zeros((T, N), int)
        D[0, 0], D[0, 1] = s[0, 0], s[0, 1]
        opt = np.array([q == 0 for q in seq])
        for t in range(1, T):
            a = D[t - 1]
            b = np.r_[-1e9, a[:-1]]
            c = np.r_[-1e9, -1e9, np.where(opt[1:-1], a[:-2], -1e9)]
            m = np.stack([a, b, c])
            B[t] = m.argmax(0)
            D[t] = m.max(0) + s[t]
        j = N - 1 if D[-1, -1] > D[-1, -2] else N - 2
        fit, path = D[-1, j] / T, []
        for t in range(T - 1, -1, -1):
            path.append(j)
            j -= B[t, j]
        path = np.array(path[::-1])
        spans = {}
        for k, i in enumerate(own):
            if i >= 0:
                w = np.flatnonzero(path == k)
                spans[i] = (w[0] * STEP, (w[-1] + 1) * STEP) if len(w) else None
        return spans, fit

    def check(self, x, ipa, sr=24000, spans=None):
        """-> [(sound meant, sound heard, sureness, from s, to s)]"""
        lp, ph = self.chances(self.feel(x, sr)), phones(ipa)
        spans = spans or self.place(lp, ph)[0]
        out = []
        for i, (p, _) in enumerate(ph):
            if p and spans.get(i):
                a, b = spans[i]
                w = lp[int(a / STEP): max(int(a / STEP) + 1, int(round(b / STEP)))]
                e = len(w) // 4
                z = (w[e: len(w) - e] if len(w) > 3 else w).mean(0) - .6 * self.prior
                short = lambda k: PH[k].rstrip("ː")
                h = int(np.argmax(np.r_[-1e9, z[1:]]))
                mine = max(z[k] for k in range(1, len(PH)) if short(k) == p.rstrip("ː"))
                out.append((p, PH[h].rstrip("ː"), float(z[h] - mine), a, b))
        return out


def fit(t, X, Y, w=None, steps=260, decay=2e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-5
    A, y = t.tensor((X - mu) / sd, dtype=t.float32), t.tensor(Y)
    L = t.nn.Linear(A.shape[1], len(PH))
    o = t.optim.AdamW(L.parameters(), 4e-3, weight_decay=decay * 50)
    n = np.bincount(Y, minlength=len(PH)) + 1.
    for i in range(steps):
        k = t.randint(0, len(A), (4096,))
        l = t.nn.functional.cross_entropy(L(A[k]), y[k], label_smoothing=.03)
        o.zero_grad(); l.backward(); o.step()
    return dict(W=L.weight.detach().numpy(), b=L.bias.detach().numpy(), mu=mu, sd=sd, prior=np.log(n / n.sum()))


def learn(n_read=300, n_real=520):
    import time

    import soundfile as sf
    import torch as t

    from clips4 import TEST
    from hangara import Lips
    from maestro import HOP, Maestro
    t.set_num_threads(6)
    A = ROOT / "data/arzen"
    rows = [r for d in ("train", "dev") for r in csv.DictReader(open(A / d / "metadata.csv", encoding="utf-8"))]
    rows = [r for r in rows if r["n_latin"] == "0" and 1.6 < float(r["duration"]) < 6 and int(r["n_words"]) > 3 and (A / "clips" / (r["utt_id"] + ".flac")).exists() and r["text"] not in TEST]
    np.random.default_rng(3).shuffle(rows)
    who = sorted({r["speaker"] for r in rows})
    out = set(who[::6])                                              # people the ear never learns from: they test it
    print(len(rows), "real lines,", len(who), "people, kept for the test:", sorted(out), flush=True)
    lips, ma, e, t0 = Lips(), Maestro(), Ear(blank=True), time.time()
    ipa = lambda r: lips(r["text"])
    X, Y = [], []
    for i, r in enumerate(rows[-n_read:]):
        s, st, own, c, _, x = ma.read(ipa(r), "mf"[i % 2], seed=i, audio=True)
        if i % 3 == 2:                                               # other bodies too: a bigger and a smaller head
            from scipy.signal import resample
            k = (.9, 1.12)[i // 3 % 2]
            x, c = resample(x, int(len(x) * k)), c * k
        F = e.feel(x)
        lab = np.zeros(len(F), int)
        for p, a, b in zip(s, c[:-1], c[1:]):
            lab[int(a / STEP + .5): int(b / STEP + .5)] = ID.get(p, 0)
        X.append(F); Y.append(lab)
    print("read", round(time.time() - t0), "s", flush=True)
    q = fit(t, np.concatenate(X), np.concatenate(Y))
    for k, v in q.items():
        setattr(e, k, v)
    R = []
    for r in rows[:n_real]:
        x, sr = sf.read(A / "clips" / (r["utt_id"] + ".flac"))
        R.append((r["speaker"], ipa(r), e.feel(x if x.ndim == 1 else x.mean(1), sr)))
    print("heard", round(time.time() - t0), "s", flush=True)

    def test(tag):
        for name, G in (("real strangers", [g for g in R if g[0] in out]),):
            ok = n = vo = vn = 0
            for _, p, F in G:
                lp, ph = e.chances(F), phones(p)
                sp, ft = e.place(lp, ph)
                for i, (a, _) in enumerate(ph):
                    if a and sp.get(i):
                        u = lp[int(sp[i][0] / STEP + .1): int(sp[i][1] / STEP + .1)].mean(0) - .6 * e.prior
                        g = PH[int(np.argmax(np.r_[-1e9, u[1:]]))].rstrip("ː") == a.rstrip("ː")
                        ok += g; n += 1
                        if a[0] in "aeiouɑ":
                            vo += g; vn += 1
            print(f"{tag} {name}: sounds right {100 * ok / n:.0f}%  vowels {100 * vo / vn:.0f}%  ({n})", flush=True)
    test("taught by the reader only:")
    for turn in range(3):
        X2, Y2, fits = [], [], []
        for w, p, F in R:
            if w in out:
                continue
            ph = phones(p)
            sp, ft = e.place(e.chances(F), ph)
            fits.append(ft)
            lab = np.zeros(len(F), int)
            for i, v in sp.items():
                if v:
                    lab[int(v[0] / STEP + .1): int(v[1] / STEP + .1)] = ID[ph[i][0]]
            X2.append(F); Y2.append(lab)
        good = np.array(fits) > np.percentile(fits, 20)
        q = fit(t, np.concatenate(X + [a for a, g in zip(X2, good) if g]), np.concatenate(Y + [a for a, g in zip(Y2, good) if g]))
        for k, v in q.items():
            setattr(e, k, v)
        test(f"round {turn + 1}:")
    np.savez_compressed(BOX, **{k: np.float32(v) for k, v in q.items()})
    H = []                                                           # human time: how long real people give every sound
    for w, p, F in R:
        ph = phones(p)
        sp, ft = e.place(e.chances(F), ph)
        H.append([[ph[i][0], ph[i][1], round(v[0], 2), round(v[1], 2)] for i, v in sp.items() if v])
    (ROOT / "data/human_time.json").write_text(json.dumps(H, ensure_ascii=False), encoding="utf-8")
    print("all", round(time.time() - t0), "s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    learn()
