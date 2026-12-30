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
from scipy.signal import butter, resample_poly, sosfiltfilt

from body import study
from born import KNOWN, born, is_woman
from feel import FEEL, NONE, feel
from keep import Wave, body, hush, paint, seal, sing
from masri import ROOT
from mouth import Ear, Mask, shapes, unit
from nutq import nutq
from people import hers
from throat import H, level

WHO = KNOWN
FACES = ROOT / "data" / "faces5.npz"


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


# The reader is duller than living people. This is the difference, measured against 84 clips of real Egyptians (three quarters of it): in the voice, and in the air
OCT = np.log2([125, 180, 250, 355, 500, 710, 1000, 1400, 2000, 2800, 4000, 5600, 7500, 10000])
ALIVE = {"m": ([-3.5, -2.5, 0, 0.5, 3, 7, 6.5, 9, 9, 7, 6.5, 3, 1, 0], [0, 0, 0, 0, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0]),
         "f": ([0, -1, -1, 1, 1, 2, 2.5, 3.5, 6, 4.5, 4, 3, 2, 1], [0, 0, 0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 4, 3])}
WASH = {"m": 0.6, "f": 0.12}                                     # hiss inside the voice, brought down to what real people have


def play(W, me, mood="normal", force=1.0, bend=None, pace=1.0, face=None, colour=None):
    """W: the reading as a kept wave (keep.py). Its rhythm is a Cairene's own rhythm and is never bent word by word: only the whole line
    goes faster or slower. bend: [[0..1 place in the line, semitones], ...] a melody drawn by hand on top."""
    sr, k, n = W.sr, feel(mood), W.n
    tau, U = np.arange(n), np.linspace(0, 1, n)
    line = lambda c: (c[0] + (c[1] - c[0]) * U) * force
    on = W.on
    l = W.l * 12
    mid = np.median(l[on])
    size = float(np.sqrt(me["throat"] * me["mouth"]))
    want = 12 * np.log2(me["hz"]) - mid
    head = 12 * np.log2(size)
    want = head + float(np.clip(want - head, -4.5, 5.5))         # the wave stays whole only while folds and head move more or less together
    own = smooth(l, 14) - mid
    wide = max(np.percentile(own[on], 90) - np.percentile(own[on], 10), 1.5)
    more = float(np.clip(me["swing"], 0.75, 1.3)) * (1 + (k["open"] - 1) * force)
    shape = own * float(np.clip(more, 0.45, max(1.0, (9.5 + 6 * max(0, k["open"] - 1) * force) / wide))) + (l - mid - own)
    syl = study(W.y, sr)
    ph = [(a, min(b, n)) for a, b in syl["ph"]]
    S = [q for q in syl["syl"] if q[2] <= n]
    if k["last"] and S:
        a, i, b = S[-1]
        z = np.clip((tau - (a - 6)) / max(20, 1.3 * (b - a)), 0, 1)
        shape = shape + 0.8 * k["last"] * force * z * z * (3 - 2 * z)
    lean = np.zeros(n)                                           # the strong syllables: higher and louder, or, when the heart is heavy, levelled
    if S and k["hit"]:
        F = np.array(syl["force"])[: len(S)]
        F = np.clip((F - np.median(F)) / (np.abs(F - np.median(F)).max() + 1e-6), 0, 1)
        for q, (a, i, b) in zip(F, S):
            lean = np.maximum(lean, q * np.exp(-0.5 * ((tau - i) / np.clip(0.6 * (b - a), 7, 16)) ** 2))
        lean = smooth(lean, 2) * k["hit"] * force
    shape = shape + 1.5 * lean + line(k["move"])
    if bend:
        q = np.array(bend, float)
        shape = shape + smooth(np.interp(U, q[:, 0], q[:, 1]), 8)
    shape = np.where(shape > 6, 6 + 4 * np.tanh((shape - 6) / 4), np.where(shape < -4.5, -4.5 + 2.5 * np.tanh((shape + 4.5) / 2.5), shape))
    db = line(k["vol"]) + 1.8 * lean
    shake = 0.8 * (k["trem"] * force + me["waver"])
    if shake:
        t = 2 * np.pi * tau * H * 5.2 + 1.5 * np.sin(2 * np.pi * tau * H * 0.7)
        shape = shape + shake * np.sin(t)
        db = db + shake * np.sin(t + 0.6)
    pitch = mid + want + shape
    speed = float(np.clip(me["pace"], 0.85, 1.15)) * pace / (1 + (k["rate"] - 1) * force)
    speed = float(np.clip(speed, 0.78, 1.3))
    rate = 1 + (1 / speed - 1) * (0.6 + 0.4 * W.v)
    if ph:
        quiet = np.ones(n, bool)
        for a, b in ph:
            quiet[a:b] = False
        inner = quiet & (tau > ph[0][1]) & (tau < ph[-1][0])
        rate[inner] = np.clip(me["pause"] * (1 + (k["pause"] - 1) * force), 0.6, 1.7) / pace
    out = np.cumsum(smooth(rate, 2))
    N = int(out[-1])
    src = np.interp(np.arange(N), out, tau)
    at = lambda c: np.interp(src, tau, c)
    x = sing(W, src, at(pitch) / 12, size, 10 ** (smooth(at(db), 4) / 20), rough=float(np.clip(max(me.get("rough", 0), me.get("creak", 0)) - 0.2, 0, 1)), growl=float(np.clip(me.get("growl", 0), 0, 1)))
    paint_ = colour
    m = seal(me)[2]
    a, z = me["throat"] / size, me["mouth"] * (1 + k["smile"] * force) / size
    warp = lambda F: F / np.interp(F, [0, 450, 1100, 1900, 2900, 4200, 9000, 12000], [a * m[0], a * m[0], (0.7 * a + 0.3 * z) * m[1], z * m[2], z * m[3], z * m[4], 1, 1])
    ti, pr, ne = k["tilt"], k["press"], k["near"] * force

    def colour(F, u):
        o = np.log2(np.maximum(F, 80))
        q = ((ti[0] + (ti[1] - ti[0]) * u) + 1.2 * (pr[0] + (pr[1] - pr[0]) * u)) * force
        d = q * np.clip(o - np.log2(900), -1.5, 2.4) + 0.8 * ne * np.exp(-0.5 * ((o - np.log2(3000)) / 0.6) ** 2)
        return d + base(F) + live[0] + (live[1] - live[0]) * vo[min(int(u * (len(vo) - 1)), len(vo) - 1)]
    fixed = {}
    vo = at(W.v)
    fo = np.log2(np.maximum(np.fft.rfftfreq(1024, 1 / sr), 60))
    live = [np.interp(fo, OCT, ALIVE[me["reader"]][q]) for q in (1, 0)]

    def base(F):
        if "b" not in fixed:
            fixed["b"] = body(me, F) + (np.interp(F, np.arange(len(face)) * 50.0, face) if face is not None else 0)
        return fixed["b"]
    x = paint_(x) if paint_ else paint(x, sr, warp, colour, 1 + 0.6 * (me["clear"] - 1))
    low = max(min(k["soft"][0], 1.0) * force if k["soft"][0] > 1 else 0, me.get("whisper", 0))
    if low > 0.3:                                                # a whisper has no folds in it at all: the same mouth, moved by air only
        x = hush(x, sr)
    elif me.get("air", 0) > 0.25:                                       # only for somebody described as breathy
        b = hush(x, sr)
        x = x + (me.get("air", 0) - 0.1) * 0.5 * sosfiltfilt(butter(2, 1500, "high", fs=sr, output="sos"), b) * np.sqrt((x ** 2).mean() / ((b ** 2).mean() + 1e-12))
    f = int(0.012 * sr)
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    x = level(x, sr, 0.1 * 10 ** (0.45 * k["vol"][1] * force / 20)).astype(np.float32)
    F = syl["force"]
    marks = [(round(float(out[min(i, n - 1)]) * H, 3), round(float(F[j] / (max(F) + 1e-9)), 2)) for j, (a, i, b) in enumerate(S)]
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

    def reading(self, me, text, hurry=1.0):
        """The reader's own rhythm, always asked at its natural speed: hurrying it is what made some words race and others drag."""
        from rival import ask
        said = {}

        def go():
            d, x = ask(text, "Male" if me["reader"] == "m" else "Female", hurry)
            said["p"] = x[-1].replace(" ", "").replace("<sp>", " ").replace("\n", " ").strip()
            return d
        p = self._file(f"v4|{me['reader']}|{hurry}|{text}", go)
        self.last = p
        if said:
            p.with_suffix(".txt").write_text(said["p"], encoding="utf-8")
        self.said = p.with_suffix(".txt").read_text(encoding="utf-8") if p.with_suffix(".txt").exists() else ""
        y, sr = sf.read(p)
        if sr != 24000:
            y = resample_poly(y, 24000 // np.gcd(24000, sr), sr // np.gcd(24000, sr))
        return Wave(y, 24000).wash(WASH[me["reader"]], 1)

    def face(self, me):
        w, D = np.array(me["face"], float), self.F[me["reader"] + "_E"]
        k = w.sum()
        if k <= 0:
            return None
        d = smooth((w @ D - k * D.mean(0)) * 8.686, 8)            # only what sets this mouth apart from the usual one, in broad strokes
        return np.clip(0.6 * (d - d[4:160].mean()), -5, 5)

    def write(self, who, text, to=None):
        return nutq(hers(text) if is_woman(who) else text, to or "m")

    def say(self, who, text, mood="normal", to=None, good=4.0, bend=None, pace=1.0, force=1.0):
        """Several takes, judged twice: are the words clear, and is it still a voice a throat could make. The best one is kept."""
        me = born(who)
        feel(mood)                                               # a wrong word is refused before any work is done
        t = self.write(who, text, to)
        if not self.listen:
            return (*play(self.reading(me, t), me, mood, force, bend, pace, self.face(me)), dict(said=self.said, wrote=t))
        from tune import score
        if self.nat is None:
            from natural import Natural
            self.nat = Natural(self._ear())
        quiet = mood == "whisper" or me.get("whisper", 0) > 0.5
        best = None
        for hurry in (1.0, 0.95):
            W = self.reading(me, t, hurry)
            for f in (force, 0.75 * force) if mood != "normal" else (force,):
                r = play(W, me, mood, f, bend, pace, self.face(me))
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
