"""Characters, second generation. Nothing about the melody is drawn by hand any more.

  words      a Cairene reader says the line (its pronunciation is checked and written out by nutq.py)
  manner     another person reads the same line; we take WHEN they say things and how their melody travels, not their sound
  mouth      one fixed colour and size per character: the average difference between two mouths (a few hundred numbers)
  feeling    opens or closes that real melody, moves it, and leaves the rest alone
  director   makes several takes, listens to each (are the words clear? is it still a real voice?) and keeps the best

    from cast import Cast
    x, sr, marks, report = Cast().say("nour", "أنا مستنياك من الصبح!", "happy", to="m")
"""
import hashlib
import json

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import resample_poly

from body import study
from masri import ROOT
from mouth import BINS, Ear, Mask, shapes, stretch, unit
from nutq import nutq
from people import hers
from throat import H, Take, level

# reader whose words; like: whose mouth; way: whose manner of speaking; hz: middle of the voice; span: melody width kept (semitones, 10th..90th);
# pace: length against the reader's; pause: length of silences; eq: dB per octave, presence, chest
WHO = {
    "ziad": dict(reader="m", speed=1.12, like="M3", way="M1", much=1.0, size=1.05, hz=152, span=10.0, pace=0.97, pause=0.55, eq=(0.4, 1.0, 0)),
    "karim": dict(reader="m", speed=0.95, like="M5", way="M3", much=1.35, size=0.93, hz=98, span=6.0, pace=1.1, pause=1.15, eq=(-0.3, 0.3, 1.0)),
    "nour": dict(reader="f", speed=1.02, like="F2", way="F2", much=0.9, size=1.03, hz=226, span=9.5, pace=1.0, pause=0.75, eq=(0, 0.3, 0)),
    "hakim": dict(reader="m", speed=0.92, like="M2", way="M4", much=1.1, size=0.95, hz=104, span=8.5, pace=1.05, pause=1.35, eq=(0, 0.8, 1.5)),
    "teta": dict(reader="f", speed=0.88, like="F5", way="F5", much=1.1, size=0.95, hz=178, span=8.0, pace=1.08, pause=1.2, eq=(-0.5, 0, 0), waver=0.22),
    "tota": dict(reader="f", speed=1.02, like="F1", way="F1", much=0.6, size=1.14, hz=290, span=10.0, pace=1.0, pause=0.7, eq=(0, 0, 0)),
}
WOMEN = {"nour", "teta", "tota"}
# move: semitones (start, end of the line); open: the real melody, wider or flatter; last: where the final syllable leans; rate, pause;
# tilt dB/octave, near dB at 3 kHz, vol dB (start, end); soft: the top of the voice melts; trem: gentle shake
FEEL = {
    "normal": {},
    "happy": dict(move=(1.5, 2.0), open=1.25, last=1.0, rate=0.97, tilt=(0.5, 0.8), near=1.5, vol=(1, 1.5)),
    "excited": dict(move=(2.2, 3.4), open=1.35, last=1.0, rate=0.9, pause=0.7, tilt=(0.8, 1.4), near=2, vol=(2, 3.5)),
    "angry": dict(move=(1.0, 2.8), open=1.2, last=-3.0, rate=0.93, pause=0.7, tilt=(1.0, 2.0), near=3, vol=(2, 4.5)),
    "sad": dict(move=(-0.5, -2.0), open=0.62, last=-1.5, rate=1.14, pause=1.4, tilt=(-1.0, -1.6), vol=(-2, -4), soft=(0.3, 0.55), trem=0.12),
    "scared": dict(move=(2.5, 3.6), open=0.85, last=1.0, rate=0.9, tilt=(-0.2, 0.2), vol=(-1.5, 0), soft=(0.3, 0.25), trem=0.18),
    "tender": dict(move=(-0.8, -1.2), open=0.85, last=-0.6, rate=1.08, pause=1.2, tilt=(-0.9, -1.2), vol=(-2, -3), soft=(0.3, 0.4)),
    "surprised": dict(move=(2.0, 3.0), open=1.4, last=2.5, rate=0.98, pause=1.2, tilt=(0.4, 0.8), near=1.5, vol=(1, 2)),
    "sarcastic": dict(move=(-0.6, -0.4), open=1.3, last=-1.5, rate=1.08, pause=1.3),
    "serious": dict(move=(-0.3, -0.7), open=0.9, last=-1.4, rate=1.04, pause=1.35, tilt=(0.3, 0.5), near=1.2, vol=(1, 1.5)),
}
NONE = dict(move=(0, 0), open=1.0, last=0, rate=1.0, pause=1.0, tilt=(0, 0), near=0, vol=(0, 0), soft=(0, 0), trem=0)
FACES = ROOT / "data" / "faces.npz"


def faces():
    """The mouth of every character as numbers: colour of the vowels, colour of the air."""
    keys = sorted({(m["like"], m["reader"]) for m in WHO.values()})
    have = dict(np.load(FACES)) if FACES.exists() else {}
    for like, rd in keys:
        k = f"{like}_{rd}"
        if k + "_E" in have:
            continue
        M = Mask(like, "S" + rd.upper())
        S = M.s
        v, u = S.f[S.v > 0.8][::3], S.f[S.v < 0.3][::3]
        E = [(M.t.usual(v, M.t.E, True)).mean(0), S.usual(v, S.E, True)]
        have[k + "_t"], have[k + "_s"] = E[0], E[1].mean(0)
        have[k + "_A"] = smooth((M.t.usual(u, M.t.A, False) - S.usual(u, S.A, False)).mean(0), 4)
        have[k + "_z"], have[k + "_E"] = np.float32(M.size), np.float32(0)
        have[k + "_hz"] = np.float32(M.t.hz)
    np.savez_compressed(FACES, **have)
    return have


def dtw(A, B):
    """Which moment of B says what moment i of A says."""
    C = 1 - unit(A) @ unit(B).T
    n, m = C.shape
    D = np.full((n + 1, m + 1), 1e9)
    D[0, 0] = 0
    b = np.zeros((n, m), np.int8)
    for i in range(n):
        lo, hi = max(0, int(i * m / n - 0.22 * m - 12)), min(m, int(i * m / n + 0.22 * m + 12))
        for j in range(lo, hi):
            q = (D[i, j], D[i, j + 1] + 0.06, D[i + 1, j] + 0.06)
            k = int(np.argmin(q))
            b[i, j], D[i + 1, j + 1] = k, q[k] + C[i, j]
    i, j, P = n - 1, m - 1, []
    while i >= 0 and j >= 0:
        P.append((i, j))
        k = b[i, j]
        i, j = i - (k != 2), j - (k != 1)
    P = np.array(P[::-1])
    return np.array([P[P[:, 0] == i, 1].mean() if (P[:, 0] == i).any() else np.nan for i in range(n)]), float(D[n, m] / len(P))


def play(T, who, mood="normal", force=1.0, guide=None):
    """T: a reading in its new mouth. guide: (pitch of the other person at every frame of T in semitones, how long they took there)."""
    sr, me, k = T.sr, WHO[who], {**NONE, **FEEL[mood]}
    s = study(T.y, sr)
    n = min(T.n, s["n"])
    tau, U = np.arange(n), np.linspace(0, 1, n)
    line = lambda c: (c[0] + (c[1] - c[0]) * U) * force
    on, v = T.on[:n], T.v[:n]
    l = T.l[:n] * 12
    own = smooth(l, 16)
    big = smooth(guide[0][:n], 16) if guide else own
    big = big - np.median(big[on])
    wide = np.percentile(big[on], 90) - np.percentile(big[on], 10)
    small = np.clip(l - own, -2.5, 2.5) * 0.9                    # the tiny movements that belong to these very letters
    shape = big * min(1.3, me["span"] / max(wide, 2.0)) * (1 + (k["open"] - 1) * force) + small
    syl, ph = s["syl"], [(a, min(b, n)) for a, b in s["ph"]]
    if k["last"] and syl:
        a, i, b = syl[-1]
        z = np.clip((tau - (a - 6)) / max(20, 1.3 * (b - a)), 0, 1)
        shape = shape + k["last"] * force * z * z * (3 - 2 * z)
    shape = shape + line(k["move"])
    up, down = (8.0, 7.0)                                        # nobody's voice is endless: near its edges it bends instead of breaking
    shape = np.where(shape > up * 0.6, up * 0.6 + 0.55 * up * np.tanh((shape - up * 0.6) / (0.55 * up)), shape)
    shape = np.where(shape < -down * 0.6, -down * 0.6 + 0.4 * down * np.tanh((shape + down * 0.6) / (0.4 * down)), shape)
    db = line(k["vol"])
    shake = k["trem"] * force + me.get("waver", 0)
    if shake:
        t = 2 * np.pi * tau * H * 5.3
        t = t + 1.5 * np.sin(2 * np.pi * tau * H * 0.7)
        shape = shape + shake * np.sin(t)
        db = db + 1.5 * shake * np.sin(t + 0.6)
    pitch = smooth(12 * np.log2(me["hz"]) + shape, 2.2)
    rate = np.ones(n)
    if guide:
        r = np.log(np.clip(smooth(guide[1][:n], 14), 0.4, 2.5))
        r -= np.average(r, weights=v + 1e-3)
        rate = np.exp(np.clip(0.55 * r, -0.4, 0.45))
    rate *= me["pace"] * (1 + (k["rate"] - 1) * force)
    rate = 1 + (rate - 1) * (0.5 + 0.5 * v)
    quiet = np.ones(n, bool)
    for a, b in ph:
        quiet[a:b] = False
    if ph:
        inner = quiet & (tau > ph[0][1]) & (tau < ph[-1][0])
        rate[inner] = me["pause"] * (1 + (k["pause"] - 1) * force)
        db = db - 45 * smooth(np.where(np.convolve(inner, np.ones(17), "same") > 16.5, 1.0, 0.0), 2)
    rate[v > 0.5] = np.maximum(rate[v > 0.5], 0.8)
    out = np.cumsum(smooth(rate, 3))
    N = int(out[-1])
    src = np.interp(np.arange(N), out, tau)
    at = lambda c: np.interp(src, tau, c)
    ti, ne, so = at(line(k["tilt"])) + me["eq"][0], k["near"] * force + me["eq"][1], at(line(k["soft"]))

    def eq(F, i):
        o = np.clip(np.log2(np.maximum(F, 80) / 900), -2.2, 2.6)
        return (ti[i] * o + ne * np.exp(-0.5 * ((np.log2(np.maximum(F, 80) / 3000)) / 0.55) ** 2)
                + me["eq"][2] * np.exp(-0.5 * ((np.log2(np.maximum(F, 60) / 180)) / 0.7) ** 2) - so[i] * 7 * np.clip(np.log2(np.maximum(F, 80) / 1300), 0, 2))
    x = T.play(src, at(pitch) / 12, eq=eq, amp=10 ** (smooth(at(db), 3) / 20), clean=0.85)
    f = int(0.012 * sr)
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    x = level(x, sr, 0.1 * 10 ** (0.45 * k["vol"][1] * force / 20)).astype(np.float32)
    F = s["force"]
    marks = [(round(float(out[min(i, n - 1)]) * H, 3), round(float(F[j] / (max(F) + 1e-9)), 2)) for j, (a, i, b) in enumerate(syl)]
    return x, sr, marks


class Cast:
    def __init__(self, listen=True):
        self.ear, self.nat, self.listen = None, None, listen
        self.keep = ROOT / "data" / "said"
        self.keep.mkdir(exist_ok=True)
        self.F = faces()

    def _ear(self):
        self.ear = self.ear or Ear()
        return self.ear

    def _file(self, key, make):
        p = self.keep / (hashlib.md5(key.encode()).hexdigest()[:16] + ".wav")
        if not p.exists():
            d = make()
            assert d[:4] == b"RIFF", d[:20]
            p.write_bytes(d)
        q = p.with_suffix(".take.npz")
        return p, q

    def _open(self, p, layer=True):
        y, sr = sf.read(p)
        if sr != 24000:
            y = resample_poly(y, 24000 // np.gcd(24000, sr), sr // np.gcd(24000, sr))
        T = Take(y, 24000)
        f = p.with_suffix(".npy")
        if not f.exists():
            np.save(f, self._ear()(T.y, 24000).astype(np.float16))
        X = np.load(f).astype(np.float32)
        return T, X

    def reading(self, who, text, hurry=1.0):
        me = WHO[who]
        from rival import ask
        sp = round(me["speed"] * hurry, 2)
        p, _ = self._file(f"{me['reader']}|{sp}|{text}", lambda: ask(text, "Male" if me["reader"] == "m" else "Female", sp)[0])
        return self._open(p)

    def manner(self, who, text):
        from mouths import ask
        t = "".join(c for c in text if not "\u064b" <= c <= "\u0652")
        p, _ = self._file(f"{WHO[who]['way']}|{t}", lambda: ask(t, WHO[who]["way"]))
        return self._open(p)

    def dress(self, T, who):
        me = WHO[who]
        k = f"{me['like']}_{me['reader']}"
        F, E, ge, A, ga = shapes(T)
        c = np.interp(np.arange(len(F)) / me["size"], np.arange(len(F)), self.F[k + "_s"])
        dE = smooth(self.F[k + "_t"] - c, 2.5) * me["much"]
        T.face = stretch(E, me["size"]) + np.clip(dE, -3, 3) + ge[:, None]
        T.skin = np.clip(self.F[k + "_A"] * min(me["much"], 1), -0.7, 1.1)[None] * (1 - T.v)[:, None]

    def guide(self, T, X, who, text):
        G, Y = self.manner(who, text)
        n, m = min(len(X), T.n // 4), min(len(Y), G.n // 4)
        c = lambda Q: unit(Q - Q.mean(0))
        P, cost = dtw(c(X[:n]), c(Y[:m]))
        P = np.interp(np.arange(n), np.flatnonzero(np.isfinite(P)), P[np.isfinite(P)])
        P = smooth(P, 1.5)
        at = np.interp(np.arange(T.n) / 4, np.arange(n), P)
        # the melody between the voiced parts of the other person is a straight line, so nothing jumps
        lg = np.interp(np.arange(G.n), np.flatnonzero(G.v > 0.7), G.l[: G.n][G.v > 0.7] * 12)
        return np.interp(at * 4, np.arange(G.n), lg), np.gradient(at * 4), cost

    def write(self, who, text, to=None):
        return nutq(hers(text) if who in WOMEN else text, to)

    def take(self, who, text, hurry=1.0):
        T, X = self.reading(who, text, hurry)
        g = self.guide(T, X, who, text)
        self.dress(T, who)
        return T, g

    def say(self, who, text, mood="normal", to=None, good=4.0):
        """Several takes, judged twice: are the words clear, and is it still a voice a throat could make. The best one is kept."""
        from tune import score
        t = self.write(who, text, to)
        if self.listen and self.nat is None:
            from natural import Natural
            self.nat = Natural(self._ear())
        best = None
        for hurry in (1.0, 0.93, 1.06):
            T, g = self.take(who, t, hurry)
            for force in (1.0, 0.75) if mood != "normal" else (1.0,):
                r = play(T, who, mood, force, g)
                if not self.listen:
                    return (*r, {})
                wrong = float(score([t], self.ear.l([resample_poly(r[0], 2, 3)]))[0])
                odd = self.nat(r[0], r[1])["strange"]
                bad = wrong + 60 * max(0, odd - 1.03) + 4 * (1 - force)
                if best is None or bad < best[0]:
                    best = bad, r, dict(unclear=round(wrong, 1), strange=round(odd, 2), force=force, hurry=hurry, wrote=t, match=round(g[2], 2))
                if wrong <= good and odd <= 1.05:
                    return (*best[1], best[2])
        return (*best[1], best[2])


if __name__ == "__main__":
    f = faces()
    print({k: v.size for k, v in f.items() if k.endswith(("_t", "_A"))})
