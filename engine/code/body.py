"""An actor's body, written as equations. No model, no training, no recordings of anybody's feelings.

A flat reading goes in. The body takes hold of every single opening of the vocal folds and decides again
when it happens, how strong it is and how tense the throat is around it. Lungs empty while speaking, so
breaths come where the body needs them; tears, laughter, fear and rage are states that GROW inside the line.

    act(sound, sr, "sad")              act(sound, sr, "angry", start=0.2, end=1.0)   # calm that blows up
"""
import numpy as np
import pyworld as pw
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter, find_peaks, sosfiltfilt

H = 0.005                                                        # the body thinks 200 times a second

# a pair (x, y) grows from x to y along the line.  p pitch, acc source melody, hit melody jump on strong syllables,
# rate length of everything, long extra length of strong syllables, last length of the final one, end final pitch move,
# tilt bright(+)/dark(-) dB per octave, air breath in the voice, mouth size (smile > 1), grit torn folds,
# trem (speed, depth) tremble, snap chance the voice breaks, gap pauses, giggle laughing while talking
FEEL = {
    "normal": {},
    "angry": dict(p=(2, 5), acc=1.25, hit=(2.5, 4.5), shape="fall", rate=0.93, long=1.18, end=-5, tilt=(1.5, 3.2), vol=(0, 5),
                  grit=(0.25, 0.7), mouth=1.03, gap=0.6, first="snort", between="sharp"),
    "sad": dict(p=(1.5, -2), acc=0.5, hit=(0.8, 0.8), shape="fall", rate=1.2, long=1.15, last=1.8, end=-3, tilt=(-1, -2), vol=(-2, -5),
                air=(0.35, 0.75), trem=(5.5, 0.55), snap=0.4, mouth=0.98, gap=1.6, first="sob", between="sob", after="shaky"),
    "happy": dict(p=(2.5, 4.5), acc=1.4, hit=(3, 4.5), shape="rise", rate=0.97, long=1.25, last=1.3, end=2, tilt=(0.8, 1.5), vol=(1, 3),
                  mouth=1.06, giggle=0.5, gap=0.9, first="in", between="in", after="laugh"),
    "scared": dict(p=(3.5, 6), acc=0.6, hit=(1, 2), shape="rise", rate=0.88, long=1.0, end=2, tilt=(-0.5, 0), vol=(-3, -1), air=(0.55, 0.7),
                   trem=(8.5, 0.6), snap=0.15, gap=1.0, stutter=1, first="gasp", between="pant", after="pant"),
    "tender": dict(p=(-2, -2.5), acc=0.8, hit=(1, 1), shape="rise", rate=1.14, long=1.2, last=1.5, end=-2, tilt=(-1.6, -2), vol=(-4, -5),
                   air=(0.4, 0.5), mouth=1.015, gap=1.3, first="in"),
    "whisper": dict(rate=1.08, long=1.1, last=1.2, vol=(-9, -9), folds=0, gap=1.2, first="in"),
    "surprised": dict(p=(4, 5), acc=1.5, hit=(4, 5.5), shape="rise", rate=0.96, long=1.4, last=1.35, end=6, tilt=(0.5, 1), vol=(1, 3), air=(0.2, 0.1),
                      mouth=1.02, gap=1.2, first="gasp"),
    "sarcastic": dict(p=(-1.5, -1), acc=0.6, hit=(4, 4.5), shape="dip", rate=1.08, long=1.7, last=1.7, end=-2, tilt=(0.3, 0), grit=(0.05, 0.12),
                      gap=1.5, first="snort", after="huff"),
}


# ------------------------------------------------------------------ listening to the flat reading
def _marks(y, sr, f):
    """The moment of every opening of the folds: (sample, period, voiced)."""
    lo = sosfiltfilt(butter(2, 900, fs=sr, output="sos"), y)
    lo = lo * (1 if abs(lo.max()) > abs(lo.min()) else -1)
    out, on = [], f > 0
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        s0, s1 = int(a * H * sr), min(int(b * H * sr), len(y) - 1)
        per = lambda s: sr / f[min(max(int(s / sr / H), a), b - 1)]
        c = s0 + int(np.argmax(lo[s0:s1])) if s1 > s0 else s0
        run = [c]
        for d in (-1, 1):
            m = c
            while True:
                T = per(m)
                g, w = int(m + d * T), int(T * 0.22)
                if g - w < s0 or g + w >= s1:
                    break
                k = np.arange(g - w, g + w + 1)
                m = int(k[np.argmax(lo[k] - 0.3 * np.abs(lo[c]) * ((k - g) / T) ** 2)])
                run.append(m)
        out += [(m, per(m)) for m in sorted(set(run))]
    return np.array(out).reshape(-1, 2)


def study(y, sr):
    y = y.astype(np.float64) / (np.abs(y).max() + 1e-9)
    f, t = pw.harvest(y, sr, f0_floor=65, f0_ceil=450, frame_period=H * 1000)
    f = pw.stonemask(y, f, t, sr)
    n = len(f)
    band = sosfiltfilt(butter(3, [250, 3000], "band", fs=sr, output="sos"), y)
    k = int(H * sr)
    pad = lambda x: np.pad(x, (0, max(0, (n + 1) * k - len(x))))[: n * k].reshape(n, k)
    e = 10 * np.log10(smooth((pad(band) ** 2).mean(1), 4) + 1e-7)
    full = 10 * np.log10(smooth((pad(y) ** 2).mean(1), 2) + 1e-8)
    on, m = f > 0, _marks(y, sr, f)
    l = np.log2(np.where(on, f, 1)) * 12
    mid = np.median(l[on])
    l = np.interp(np.arange(n), np.flatnonzero(on), l[on])
    l = smooth(l, 3)
    # syllables: hills of loudness while the folds are moving
    pk, _ = find_peaks(np.where(on, e, -60), prominence=1.6, distance=int(0.1 / H), height=e.max() - 28)
    syl = []
    for i in pk:
        a = b = i
        while a > 0 and on[a - 1] and e[a - 1] > e[i] - 3.5 and i - a < 30: a -= 1
        while b < n - 1 and on[b + 1] and e[b + 1] > e[i] - 3.5 and b - i < 30: b += 1
        syl.append([a, i, b])
    z = lambda q: (q - q.mean()) / (q.std() + 1e-6)
    base = smooth(l, 60)
    force = z(np.array([e[i] for _, i, _ in syl])) + z(np.array([l[i] - base[i] for _, i, _ in syl])) + 0.7 * z(np.array([b - a for a, _, b in syl], float))
    # phrases: between real silences
    loud = full > full.max() - 42
    edge = np.flatnonzero(np.diff(np.r_[0, loud.astype(int), 0]))
    ph = [[a, b] for a, b in zip(edge[::2], edge[1::2])]
    j = 1
    while j < len(ph):
        if ph[j][0] - ph[j - 1][1] < 0.11 / H:
            ph[j - 1][1] = ph.pop(j)[1]
        else:
            j += 1
    ph = [(max(0, a - 4), min(n, b + 6)) for a, b in ph if b - a > 0.08 / H]
    return dict(y=y, sr=sr, f=f, on=on, l=l, mid=mid, base=base, e=e, marks=m, syl=syl, force=force, ph=ph, n=n)


# ------------------------------------------------------------------ the throat: one grain per opening
def _grain(y, c, half, size):
    k = np.arange(-half, half + 1)
    w = 0.5 + 0.5 * np.cos(np.pi * k / (half + 1))
    if abs(size - 1) < 1e-3:
        i = np.clip(int(c) + k, 0, len(y) - 1)
        return y[i] * w
    return np.interp(c + k * size, np.arange(max(0, int(c - 2 * half)), min(len(y), int(c + 2 * half))),
                     y[max(0, int(c - 2 * half)): min(len(y), int(c + 2 * half))], 0, 0) * w


def _voice(s, src, pitch, on, amp, mouth, grit, g):
    """Speak again. src: which source moment is heard at every 5 ms of the new time; the rest are curves on that time."""
    y, sr, m = s["y"], s["sr"], s["marks"]
    N = int(len(src) * H * sr)
    out, o, flip = np.zeros(N + 4000), 0.0, 0
    at = lambda c, i: c[min(int(i / sr / H), len(c) - 1)]
    wob = 0.0
    while o < N:
        t = np.interp(o / sr / H, np.arange(len(src)), src) * H * sr
        a, q = at(amp, o), at(mouth, o)
        if at(on, o) and len(m):
            j = int(np.argmin(np.abs(m[:, 0] - t)))
            c, T = m[j]
            wob = 0.8 * wob + g.normal(0, 0.006)
            P = sr / 2 ** ((at(pitch, o) / 12)) * (1 + 0.35 * wob)
            r = at(grit, o)
            if r > 0:                                            # torn folds: every second opening comes weak and late
                flip = 1 - flip
                P *= 1 + r * (0.07 * (1 if flip else -1) + g.normal(0, 0.035))
                a *= 1 - r * (0.45 * flip + 0.2 * g.random())
            half = int(max(T, min(P, 1.35 * T)))
            a *= (P / T) ** 0.5
        else:
            P = half = int(0.005 * sr)
            c = t + g.uniform(-0.3, 0.3) * P
        w = _grain(y, c, half, q) * a
        i = int(o) - half
        b = max(0, -i)
        w = w[b:]
        out[i + b: i + b + len(w)] += w[: len(out) - i - b]
        o += P
    return out[:N]


def _skin(x, sr, tilt, air, folds, g, n=1024, hop=128):
    """What the tract does to it: tension brightens, tears darken, open folds leak air shaped by the same mouth."""
    pad = np.pad(x, (n, n))
    w = np.hanning(n + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(pad, n)[::hop] * w
    X = np.fft.rfft(fr)
    F = np.fft.rfftfreq(n, 1 / sr)
    T = np.clip((np.arange(len(X)) * hop - n / 2) / sr / H, 0, len(tilt) - 1)
    ti, ai, fo = (np.interp(T, np.arange(len(c)), c) for c in (tilt, air, folds))
    o = np.clip(np.log2(np.maximum(F, 60) / 1000), -2.5, 2.3)
    env = np.sqrt(smooth(np.abs(X) ** 2, 5, axis=1) + 1e-12)
    N = (g.normal(size=X.shape) + 1j * g.normal(size=X.shape)) * 0.7 * env
    leak = 1 / (1 + (900 / np.maximum(F, 1)) ** 2)               # leaking air has no low body
    soft = 1 / (1 + (F / 1800) ** 2) ** 0.5
    lose = (1 - 0.55 * ai[:, None]) + 0.55 * ai[:, None] * soft
    Y = X * fo[:, None] * lose + N * leak * (0.9 * ai[:, None] * fo[:, None] + 1.5 * (1 - fo[:, None]))
    Y *= 10 ** (ti[:, None] * o / 20)
    y, k = np.zeros(len(pad) + n), np.fft.irfft(Y, n) * w
    for i, q in enumerate(k):
        y[i * hop: i * hop + n] += q
    return y[n: n + len(x)] / ((w ** 2).sum() / hop)


# ------------------------------------------------------------------ noises of a living body, in the same mouth
class Noises:
    def __init__(self, s, g):
        self.s, self.g, self.sr = s, g, s["sr"]
        y, sr = s["y"], s["sr"]
        best = None
        for (a, i, b), _ in zip(s["syl"], s["force"]):           # the most open vowel this voice said
            q = y[int((i - 5) * H * sr): int((i + 5) * H * sr)]
            if len(q) < 200:
                continue
            S = np.abs(np.fft.rfft(q * np.hanning(len(q)), 1024)) ** 2
            F = np.fft.rfftfreq(1024, 1 / sr)
            v = S[(F > 600) & (F < 1100)].sum() / (S[(F > 150) & (F < 500)].sum() + 1e-9) * min(b - a, 24) ** 0.5
            if best is None or v > best[0]:
                best = v, a, i, b, np.sqrt(smooth(S, 5))
        _, self.a, self.i, self.b, self.env = best
        self.env = self.env / self.env.max()
        self.rms = np.sqrt((y[np.repeat(s["on"], int(H * sr))[: len(y)].nonzero()[0]] ** 2).mean())

    def wind(self, amp, up=1.0, low=500):
        """Air through the open mouth, no folds. amp: curve every 5 ms."""
        n = int(len(amp) * H * self.sr)
        x, F = self.g.normal(size=n + 2048), np.fft.rfftfreq(1024, 1 / self.sr)
        e = np.interp(F / up, F, self.env) ** 0.8 / (1 + (low / np.maximum(F, 1)) ** 3) + 0.02 * (F > 1500)
        h = np.fft.fftshift(np.fft.irfft(e)) * np.hanning(1024)
        x = np.convolve(x, h, "same")[1024: 1024 + n]
        return x / (x.std() + 1e-9) * self.rms * 0.42 * np.interp(np.arange(n) / self.sr / H, np.arange(len(amp)), amp)

    def cry(self, st, amp, air):
        """The voice alone on its open vowel. st: pitch curve in semitones around the speaker's middle."""
        n = len(st)
        lo, hi = max(self.a + 1, self.i - 6), min(self.b - 1, self.i + 6)
        src = (lo + hi) / 2 + (hi - lo) / 2 * np.sin(np.cumsum(self.g.normal(0.25, 0.1, n)))
        one = np.ones(n)
        x = _voice(self.s, src, self.s["mid"] + st, one > 0, np.asarray(amp), one, one * 0, self.g)
        return _skin(x, self.sr, one * -0.5, one * air, one, self.g)

    def make(self, k):
        u = lambda d: np.linspace(0, 1, max(4, int(d / H)))
        g = self.g
        if k == "in":
            q = u(0.34); return self.wind(0.13 * np.sin(np.pi * q ** 1.5) ** 1.2, 1.12)
        if k == "sharp":
            q = u(0.2); return self.wind(0.3 * np.sin(np.pi * q ** 1.7), 1.15)
        if k == "gasp":
            q = u(0.3)
            a = 0.42 * q ** 0.35 * (1 - q ** 5)
            x = self.wind(a, 1.22)
            v = self.cry(9 + 4 * q, 0.16 * np.sin(np.pi * q) ** 2, 0.9)
            return np.r_[x[: len(v)] + v[: len(x)], np.zeros(int(0.07 * self.sr))]
        if k in ("snort", "huff"):
            q = u(0.26 if k == "snort" else 0.34)
            return self.wind((0.24 if k == "snort" else 0.16) * np.minimum(q * 14, 1) * (1 - q) ** 1.3, 0.9, 700)
        if k == "sob":                                           # the chest jumps: broken pulls of air
            out = []
            for i in range(3):
                q = u(0.07 + 0.09 * g.random())
                x = self.wind((0.22 + 0.16 * g.random()) * np.sin(np.pi * q ** 0.8), 1.18)
                v = self.cry(6 + i + 3 * q, 0.13 * np.sin(np.pi * q), 0.85)
                m = min(len(x), len(v))
                out += [x[:m] + v[:m], np.zeros(int((0.03 + 0.09 * g.random()) * self.sr))]
            return np.concatenate(out + [np.zeros(int(0.08 * self.sr))])
        if k == "shaky":                                         # letting go: a trembling sigh
            q = u(0.85)
            a = 0.3 * np.minimum(q * 8, 1) * (1 - q) ** 1.1 * (1 + 0.45 * np.sin(2 * np.pi * 6 * q * 0.85))
            v = self.cry(1 - 7 * q + 0.8 * np.sin(2 * np.pi * 6 * q * 0.85), a * 0.9, 0.95)
            x = self.wind(a * 0.8)
            m = min(len(x), len(v))
            return x[:m] + v[:m]
        if k == "pant":
            out = []
            for i in range(2):
                for up, v in ((1.2, 0.26), (0.98, 0.16)):
                    q = u(0.12 + 0.09 * g.random())
                    out.append(self.wind(v * (0.7 + 0.5 * g.random()) * np.sin(np.pi * q ** (0.8 if up > 1 else 0.6)), up))
            return np.concatenate(out)
        if k == "laugh":                                         # ha-ha-ha: the belly kicks air through the folds
            n, out, top = 4 + int(g.integers(0, 3)), [], 6 + 2 * g.random()
            for i in range(n):
                f = 1 - i / n
                q = u(0.045 + 0.014 * i + 0.02 * g.random())
                out.append(self.wind(0.3 * (0.4 + 0.6 * f) * np.sin(np.pi * q), 1.05))
                q = u(0.08 + 0.05 * g.random())
                out.append(self.cry(top * (0.35 + 0.65 * f) + 2.5 * np.sin(np.pi * q ** 0.7) + g.normal(0, 0.5),
                                    (0.3 + 0.7 * f) * (0.75 + 0.5 * g.random()) * np.sin(np.pi * q ** 0.7) ** 0.7, 0.3))
            q = u(0.3)
            return np.concatenate(out + [np.zeros(int(0.05 * self.sr)), self.wind(0.16 * np.sin(np.pi * q ** 1.4), 1.15)])
        raise KeyError(k)


# ------------------------------------------------------------------ the performance
def compose(s, words):
    """Words remembered one by one have no melody together: write one. Small words hurry, the voice sinks as the lungs
    empty, strong syllables step up, a question climbs at its end."""
    n, t = s["n"], np.arange(s["n"]) * H
    tempo, line, own = np.ones(n), np.zeros(n), s["l"] - smooth(s["l"], 25)
    first = 0
    for j, w in enumerate(words):
        me = (t >= w["a"]) & (t < w["b"])
        pace = np.clip((0.09 + 0.072 * len(w["w"])) / (w["b"] - w["a"]), 0.6, 1.1)
        tempo[me] = pace
        if w["stop"] or j == len(words) - 1:
            a, b = words[first]["a"], w["b"]
            u = np.clip((t - a) / (b - a), 0, 1)
            here = (t >= a - 0.05) & (t < b + 0.05)
            line[here] = (2.2 - 4.2 * u)[here]
            v = np.clip((t - w["a"]) / (w["b"] - w["a"]), 0, 1)
            tempo[me] = np.where(v[me] > 0.5, 1.25, 1.08) * pace
            if w["stop"] in ("?", "؟"):
                line[me] += (6 * v ** 2)[me]
            first = j + 1
    f = s["force"]
    for j, (a, i, b) in enumerate(s["syl"]):
        k = next((w for w in words if w["a"] <= i * H < w["b"]), None)
        if k and len(k["w"]) > 3 and f[j] > np.quantile(f, 0.5):
            line += 2.4 * np.exp(-0.5 * ((np.arange(n) - i) / max(7, b - a)) ** 2)
    s["l"] = s["mid"] + smooth(line, 5) + 0.6 * own
    s["base"] = s["mid"] + smooth(line, 60)
    s["tempo"] = smooth(tempo, 4)


def act(y, sr, feel="normal", start=None, end=None, seed=3, noises=True, words=None):
    """start/end: how strong the feeling is at the first and last word (0 none .. 1 full .. 1.4 too much)."""
    k = {**dict(p=(0, 0), acc=1.0, hit=(0, 0), shape="fall", rate=1.0, long=1.0, last=1.0, end=0, tilt=(0, 0), vol=(0, 0), air=(0, 0),
                mouth=1.0, grit=(0, 0), trem=(0, 0), snap=0, gap=1.0, giggle=0, stutter=0, folds=1, first=None, between=None, after=None), **FEEL[feel]}
    s, g = study(y, sr), np.random.default_rng(seed)
    if words:
        compose(s, words)
    n, l, on, syl, force = s["n"], s["l"], s["on"], s["syl"], s["force"]
    body = Noises(s, g)
    U = np.linspace(0, 1, n)
    much = np.interp(U, [0, 1], [0.75 if start is None else start, 1.0 if end is None else end])
    grow = lambda c: (c[0] + (c[1] - c[0]) * U) * much
    strong = force >= np.quantile(force, 0.6)
    pitch = l + (l - s["base"]) * (k["acc"] - 1) * much + grow(k["p"])
    rate = (1 + (k["rate"] - 1) * much) * s.get("tempo", 1)
    amp, tilt, air, grit = 10 ** (grow(k["vol"]) / 20), grow(k["tilt"]), grow(k["air"]), grow(k["grit"])
    folds = np.full(n, float(k["folds"]))
    tau, hit = np.arange(n), grow(k["hit"])
    ends = {b for _, b in s["ph"]}
    for j, (a, i, b) in enumerate(syl):
        w = max(6, b - a)
        x = (tau - i) / w
        size = hit[i] * (np.clip(0.75 + 0.3 * force[j], 0.4, 1.5) if strong[j] else 0.12)
        if k["shape"] == "fall":                                 # strikes at once, then drops
            pitch += size * np.exp(-0.5 * ((x + 0.25) / np.where(x < -0.25, 0.35, 0.75)) ** 2)
        elif k["shape"] == "rise":                               # climbs through the vowel
            pitch += size * np.exp(-0.5 * ((x - 0.3) / np.where(x < 0.3, 0.75, 0.4)) ** 2)
        else:                                                    # down, then up again: "suuure"
            pitch += size * (np.exp(-0.5 * ((x + 0.45) / 0.35) ** 2) * 0.7 - np.exp(-0.5 * (x / 0.3) ** 2) * 0.6 + np.exp(-0.5 * ((x - 0.55) / 0.3) ** 2))
        bell = np.exp(-0.5 * (x / 0.5) ** 2)
        if strong[j]:
            rate *= 1 + (k["long"] - 1) * bell * much
            amp *= 10 ** (1.5 * bell * np.sign(hit[i] - 0.9) * (abs(hit[i]) > 0.5) / 20)
        final = min((q for q in ends if q >= i), default=n) - b < 0.16 / H
        if final:
            rate *= 1 + (k["last"] - 1) * np.exp(-0.5 * (x / 0.6) ** 2) * much
            pitch += k["end"] * much * np.clip((tau - a) / (w * 1.4), 0, 1) * (tau < i + 3 * w)
        if k["snap"] and g.random() < k["snap"] * much[i]:       # the voice breaks: a jump up and a hole
            c = i + int(g.integers(-2, 4))
            q = np.exp(-0.5 * ((tau - c) / 5) ** 2)
            pitch += 5 * q * g.choice([1, -0.7])
            amp *= 1 - 0.75 * np.exp(-0.5 * ((tau - c - 4) / 3) ** 2)
            air += 0.4 * q
        if k["giggle"] and strong[j]:                            # laughter pushes through the vowel
            r = np.arange(n) - a
            q = np.exp(-0.5 * (x / 0.8) ** 2) * k["giggle"] * much
            pul = 0.5 - 0.5 * np.cos(2 * np.pi * r * H * 6.5)
            amp *= 1 - 0.65 * q * pul
            air += 0.5 * q * pul
    rough_t = np.arange(n) * H
    if k["trem"][1]:
        sp, d = k["trem"]
        ph = 2 * np.pi * np.cumsum(sp * (1 + 0.25 * smooth(g.normal(size=n), 20) * 6)) * H
        pitch += d * much * np.sin(ph)
        amp *= 1 + 0.22 * d * much * np.sin(ph + 0.7)
    parts, plan = [], s["ph"]
    for j, (a, b) in enumerate(plan):
        # lungs: what is left of this breath pulls pitch and force down, and lets the folds rattle when calm
        used = np.cumsum(on[a:b]) * H
        left = np.clip(1 - used / 3.2, 0.25, 1)
        pp, aa = pitch[a:b] - 1.5 * (1 - left), amp[a:b] * (0.75 + 0.25 * left)
        r = rate[a:b]
        out_t = np.cumsum(r) - r[0]
        N = max(8, int(out_t[-1]))
        src = np.interp(np.arange(N), out_t, np.arange(a, b))
        L = lambda c: np.interp(src, np.arange(a, b), c)
        one = np.ones(N)
        x = _voice(s, src, L(pp), on[np.clip(src.round().astype(int), 0, n - 1)], L(aa), one * (1 + (k["mouth"] - 1) * much[a:b].mean()), L(grit[a:b]), g)
        x = _skin(x, sr, L(tilt[a:b]), np.clip(L(air[a:b]), 0, 1.1), L(folds[a:b]), g)
        if j == 0 and k["stutter"] and noises:                   # fear: the first syllable gets stuck
            c = next((i for q, i, w in syl if q >= a), a + 20)
            m = int(np.searchsorted(src, c) * H * sr)
            z = x[:m] * np.r_[np.ones(max(0, m - 240)), np.linspace(1, 0, min(m, 240))]
            x = np.r_[z * 0.7, np.zeros(int(0.06 * sr)), z * 0.85, np.zeros(int(0.045 * sr)), x]
        f = min(120, len(x) // 4)
        x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
        ev = k["first"] if j == 0 else k["between"]
        if ev and noises and (j == 0 or ev not in ("laugh",) or j == len(plan) // 2):
            z = body.make(ev) * (0.6 + 0.4 * much[a])
            parts += [z, np.zeros(int(0.04 * sr))]
        if j + 1 < len(plan):
            hole = (plan[j + 1][0] - b) * H * k["gap"]
            x = np.r_[x, np.zeros(int(np.clip(hole, 0.05, 0.9) * sr))]
        parts.append(x)
    if k["after"] and noises:
        parts += [np.zeros(int(0.05 * sr)), body.make(k["after"])]
    x = np.concatenate(parts)
    drive = max(0.0, k["vol"][1]) / 5 * (much[-1])
    top = np.abs(x).max() + 1e-9
    if drive > 0.3:                                              # the throat itself overloads when shouting
        x = np.tanh(x / top * (1 + 1.6 * drive))
    loud = np.sqrt((x[np.abs(x) > 0.02 * np.abs(x).max()] ** 2).mean())
    x = x * 0.11 * 10 ** (k["vol"][1] * 0.7 * much[-1] / 20) / loud
    m = np.abs(x).max()
    return (x if m < 0.92 else np.tanh(x / m * 1.25) / np.tanh(1.25) * 0.94).astype(np.float32)
