"""Characters, third generation: any person (born.py) says any line through a throat rebuilt from real measurements (human.py).

  words      a Cairene reader says the line; how each word is really said is written out first by nutq.py
  manner     another person reads the same line; we take WHEN things are said and how the melody travels, not the sound
  body       about twenty numbers: two cavities, folds, breath, nose, ring, teeth, face
  feeling    any mix of feelings, may change inside the line; it moves the real melody and the folds
  director   several takes, judged by a listener: are the words clear, is it still a real voice; the best one is kept

    x, sr, marks, report = Cast().say({"name": "عم حسين", "sex": "m", "age": 66}, "قلت لك مية مرة!", {"angry": 0.6, "sad": 0.4}, to="m")
"""
import hashlib

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import resample_poly

from body import study
from born import KNOWN, born, is_woman
from human import BORN, sound
from masri import ROOT
from mouth import Ear, Mask, shapes, unit
from nutq import nutq
from people import hers
from throat import H, Take, level

WHO = KNOWN
# move: semitones (start, end of the line); open: the real melody, wider or flatter; last: where the final syllable leans; rate, pause;
# tilt dB/octave, near dB at 3 kHz, vol dB, soft: breath let through, press: how hard the folds close (start, end); trem: gentle shake
NONE = dict(move=(0, 0), open=1.0, last=0, rate=1.0, pause=1.0, tilt=(0, 0), near=0, vol=(0, 0), soft=(0, 0), press=(0, 0), trem=0, smile=0)
FEEL = {
    "normal": {},
    "happy": dict(move=(1.5, 2.0), open=1.25, last=1.0, rate=0.97, tilt=(0.4, 0.6), near=1.2, vol=(1, 1.5), press=(0.1, 0.1), smile=0.05),
    "excited": dict(move=(2.0, 3.2), open=1.32, last=1.0, rate=0.9, pause=0.7, tilt=(0.6, 1.1), near=1.8, vol=(2, 3.5), press=(0.25, 0.4), smile=0.03),
    "angry": dict(move=(1.0, 2.8), open=1.2, last=-3.0, rate=0.93, pause=0.7, tilt=(0.7, 1.5), near=2.5, vol=(2, 4.5), press=(0.45, 0.8)),
    "sad": dict(move=(-0.5, -2.0), open=0.62, last=-1.5, rate=1.14, pause=1.4, tilt=(-0.8, -1.3), vol=(-2, -4), soft=(0.25, 0.45), press=(-0.4, -0.7), trem=0.12),
    "scared": dict(move=(2.5, 3.6), open=0.85, last=1.0, rate=0.9, tilt=(-0.2, 0.2), vol=(-1.5, 0), soft=(0.35, 0.3), press=(-0.1, 0.1), trem=0.18),
    "tender": dict(move=(-0.8, -1.2), open=0.85, last=-0.6, rate=1.08, pause=1.2, tilt=(-0.5, -0.6), vol=(-2, -3), soft=(0.12, 0.2), press=(-0.35, -0.45), smile=0.02),
    "surprised": dict(move=(2.0, 3.0), open=1.4, last=2.5, rate=0.98, pause=1.2, tilt=(0.3, 0.6), near=1.2, vol=(1, 2), press=(0.1, 0.2)),
    "sarcastic": dict(move=(-0.6, -0.4), open=1.3, last=-1.5, rate=1.08, pause=1.3, press=(0.1, 0.1)),
    "serious": dict(move=(-0.3, -0.7), open=0.9, last=-1.4, rate=1.04, pause=1.35, tilt=(0.2, 0.4), near=1.0, vol=(1, 1.5), press=(0.2, 0.25)),
    "tired": dict(move=(-1.0, -2.2), open=0.7, last=-1.8, rate=1.2, pause=1.5, tilt=(-0.6, -1.0), vol=(-2, -4), soft=(0.2, 0.35), press=(-0.4, -0.6)),
    "proud": dict(move=(0.3, 0.6), open=1.1, last=-1.0, rate=1.06, pause=1.3, tilt=(0.3, 0.5), near=1.5, vol=(1.5, 2), press=(0.3, 0.35)),
    "begging": dict(move=(1.8, 2.8), open=1.15, last=1.5, rate=1.08, pause=1.0, tilt=(-0.3, -0.3), vol=(-0.5, 0.5), soft=(0.3, 0.35), press=(-0.3, -0.2), trem=0.12),
    "shouting": dict(move=(3.0, 4.5), open=1.1, last=-1.0, rate=0.97, pause=0.7, tilt=(1.2, 1.8), near=4, vol=(5, 6), press=(0.8, 1.0)),
    "whisper": dict(move=(0, 0), open=0.8, rate=1.05, tilt=(0.3, 0.3), vol=(-5, -5), soft=(1.5, 1.5), press=(-1, -1)),
}
FACES = ROOT / "data" / "faces5.npz"


def feel(mood):
    """'angry' | {"angry": .6, "sad": .4} | ["tender", "angry"] (turns inside the line) | your own numbers {"move": [0, 4], ...}"""
    if isinstance(mood, (list, tuple)):
        a, b = feel(mood[0]), feel(mood[-1])
        return {k: ((a[k][0], b[k][1]) if isinstance(NONE[k], tuple) else (a[k] + b[k]) / 2) for k in NONE}
    if isinstance(mood, str):
        if mood not in FEEL:
            raise ValueError(f"mood must be one of {', '.join(FEEL)}, a mix like {{'angry':0.6,'sad':0.4}}, a turn like ['tender','angry'], or numbers for {', '.join(NONE)}")
        return {**NONE, **FEEL[mood]}
    out = {k: (list(v) if isinstance(v, tuple) else v) for k, v in NONE.items()}
    for m, w in mood.items():
        if m in FEEL:
            f = {**NONE, **FEEL[m]}
            for k in NONE:
                if isinstance(NONE[k], tuple):
                    out[k] = [out[k][j] + w * f[k][j] for j in (0, 1)]
                else:
                    out[k] = out[k] + w * (f[k] - NONE[k])
        elif m in NONE:
            out[m] = w if not isinstance(NONE[m], tuple) else (list(w) if isinstance(w, (list, tuple)) else [w, w])
        else:
            raise ValueError(f"unknown feeling {m}; feelings: {', '.join(FEEL)}; numbers: {', '.join(NONE)}")
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in out.items()}


def faces():
    """Ten resting mouths as numbers: what each does to the vowels and to the air of our two readers."""
    have = dict(np.load(FACES)) if FACES.exists() else {}
    for rd, names in (("m", "M1 M2 M3 M4 M5"), ("f", "F1 F2 F3 F4 F5")):
        if rd + "_E" in have:
            continue
        dE, dA = [], []
        for q in names.split():
            M = Mask(q, "S" + rd.upper())
            v, u = M.s.f[M.s.v > 0.8][::3], M.s.f[M.s.v < 0.3][::3]
            dE.append((M.t.usual(v, M.t.E, True) - M.s.usual(v, M.s.E, True)).mean(0))
            dA.append(smooth((M.t.usual(u, M.t.A, False) - M.s.usual(u, M.s.A, False)).mean(0), 4))
        have[rd + "_E"], have[rd + "_A"] = np.float32(dE), np.float32(dA)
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


def play(T, me, mood="normal", force=1.0, guide=None, bend=None, pace=1.0, seed=0):
    """T: a reading with its new face. guide: (pitch of the other person at every frame of T in semitones, how long they took there).
    bend: [[0..1 place in the line, semitones], ...] a melody drawn by hand on top."""
    sr, k = T.sr, feel(mood)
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
    shape = big * min(1.3, 9.0 * me["swing"] / max(wide, 2.0)) * (1 + (k["open"] - 1) * force) + small
    syl, ph = s["syl"], [(a, min(b, n)) for a, b in s["ph"]]
    if k["last"] and syl:
        a, i, b = syl[-1]
        z = np.clip((tau - (a - 6)) / max(20, 1.3 * (b - a)), 0, 1)
        shape = shape + k["last"] * force * z * z * (3 - 2 * z)
    shape = shape + line(k["move"])
    if bend:
        q = np.array(bend, float)
        shape = shape + smooth(np.interp(U, q[:, 0], q[:, 1]), 8)
    up, down = 8.0, 7.0                                          # nobody's voice is endless: near its edges it bends instead of breaking
    shape = np.where(shape > up * 0.6, up * 0.6 + 0.55 * up * np.tanh((shape - up * 0.6) / (0.55 * up)), shape)
    shape = np.where(shape < -down * 0.6, -down * 0.6 + 0.4 * down * np.tanh((shape + down * 0.6) / (0.4 * down)), shape)
    db = line(k["vol"])
    shake = k["trem"] * force + me["waver"]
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
    rate *= (1 + (k["rate"] - 1) * force) / (me["pace"] * pace)
    rate = 1 + (rate - 1) * (0.5 + 0.5 * v)
    quiet = np.ones(n, bool)
    for a, b in ph:
        quiet[a:b] = False
    if ph:
        inner = quiet & (tau > ph[0][1]) & (tau < ph[-1][0])
        rate[inner] = me["pause"] * (1 + (k["pause"] - 1) * force) / pace
        db = db - 45 * smooth(np.where(np.convolve(inner, np.ones(17), "same") > 16.5, 1.0, 0.0), 2)
    rate[v > 0.5] = np.maximum(rate[v > 0.5], 0.72)
    out = np.cumsum(smooth(rate, 3))
    N = int(out[-1])
    src = np.interp(np.arange(N), out, tau)
    at = lambda c: np.interp(src, tau, c)
    ti, ne, pr = at(line(k["tilt"])), k["near"] * force, at(line(k["press"]))

    def eq(F, i):
        q = np.log2(np.maximum(F, 80) / 900)
        return (ti[i] + 1.6 * pr[i]) * np.clip(q, -1.5, 2.4) + ne * np.exp(-0.5 * ((np.log2(np.maximum(F, 80) / 3000)) / 0.55) ** 2)
    b = {g: me[g] for g in BORN if g in me}
    b["mouth"] = b.get("mouth", 1) * (1 + k["smile"] * force)    # a smile shortens the front of the mouth
    x = sound(T, src, at(pitch) / 12, b, eq=eq, amp=10 ** (smooth(at(db), 3) / 20), air=at(line(k["soft"])), seed=seed)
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
        return p

    def _open(self, p):
        y, sr = sf.read(p)
        if sr != 24000:
            y = resample_poly(y, 24000 // np.gcd(24000, sr), sr // np.gcd(24000, sr))
        T = Take(y, 24000)
        f = p.with_suffix(".npy")
        if not f.exists():
            np.save(f, self._ear()(T.y, 24000).astype(np.float16))
        return T, np.load(f).astype(np.float32)

    def reading(self, me, text, hurry=1.0):
        from rival import ask
        sp = round(float(np.clip((0.55 + 0.45 * me["pace"]) * hurry, 0.75, 1.3)), 2)
        return self._open(self._file(f"{me['reader']}|{sp}|{text}", lambda: ask(text, "Male" if me["reader"] == "m" else "Female", sp)[0]))

    def manner(self, me, text):
        from mouths import ask
        t = "".join(c for c in text if not "\u064b" <= c <= "\u0652")
        d = f"{me['reader'].upper()}{int(me['way'])}"
        return self._open(self._file(f"{d}|{t}", lambda: ask(t, d)))

    def dress(self, T, me):
        F, E, ge, A, ga = shapes(T)
        w, D, S = np.array(me["face"], float), self.F[me["reader"] + "_E"], self.F[me["reader"] + "_A"]
        k = w.sum()
        if k > 0:                                                # beyond 1: that person's features drawn stronger, like a caricature
            d = D.mean(0) * min(k, 1) + (w @ D - k * D.mean(0))
            a = w @ S / k * min(k, 1)
        else:
            d, a = 0 * D[0], 0 * S[0]
        T.face = E + np.clip(smooth(d, 2.5), -3.2, 3.2) + ge[:, None]
        T.skin = np.clip(a, -0.7, 1.1)[None] * (1 - T.v)[:, None]

    def guide(self, T, X, me, text):
        if not me["way"]:
            return None
        G, Y = self.manner(me, text)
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
        return nutq(hers(text) if is_woman(who) else text, to)

    def take(self, who, text, hurry=1.0):
        me = born(who)
        T, X = self.reading(me, text, hurry)
        try:
            g = self.guide(T, X, me, text)
        except Exception:                                        # the second reader is away: the first one's own melody is good enough
            g = None
        self.dress(T, me)
        return T, g

    def say(self, who, text, mood="normal", to=None, good=4.0, bend=None, pace=1.0, force=1.0):
        """Several takes, judged twice: are the words clear, and is it still a voice a throat could make. The best one is kept."""
        me = born(who)
        feel(mood)                                               # a wrong word is refused before any work is done
        t = self.write(who, text, to)
        if not self.listen:
            T, g = self.take(who, t)
            return (*play(T, me, mood, force, g, bend, pace), {})
        from tune import score
        if self.nat is None:
            from natural import Natural
            self.nat = Natural(self._ear())
        quiet = mood == "whisper" or me.get("whisper", 0) > 0.5
        best = None
        for hurry in (1.0, 0.93, 1.06):
            T, g = self.take(who, t, hurry)
            for f in (force, 0.75 * force) if mood != "normal" else (force,):
                r = play(T, me, mood, f, g, bend, pace)
                h = self.ear.l([resample_poly(r[0], 2, 3)])
                wrong = float(min(score([t], h)[0], score([text], h)[0]))
                odd = 1.0 if quiet else self.nat(r[0], r[1])["strange"]
                bad = wrong + 60 * max(0, odd - 1.05) + 4 * (1 - f / force)
                if best is None or bad < best[0]:
                    best = bad, r, dict(unclear=round(wrong, 1), strange=round(odd, 2), force=f, hurry=hurry, wrote=t, heard=h[0])
                if wrong <= good and odd <= 1.08:
                    return (*best[1], best[2])
        return (*best[1], best[2])


if __name__ == "__main__":
    print({k: v.shape for k, v in faces().items()})
