"""A throat that keeps the wave.

Nothing is taken apart and played again: every turn of the folds in the result IS a turn the reader really made, cut out whole
(two turns wide, soft edges) and laid down where the new melody wants it. So there is no invented phase to ring and no invented
noise to buzz. What can be changed safely: melody, speed, the size of the head (each turn is read faster or slower), and colour
(one gentle smooth filter for the whole line). Every change is kept inside the limits where the wave stays whole.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter, fftconvolve, sosfiltfilt

from throat import H, pitch_of


class Wave:
    """A reading with every turn of the folds marked."""

    def __init__(self, y, sr):
        y = np.r_[np.zeros(int(0.03 * sr)), np.asarray(y, float), np.zeros(int(0.03 * sr))]
        y = np.ascontiguousarray(sosfiltfilt(butter(2, 55, "high", fs=sr, output="sos"), y / (np.abs(y).max() + 1e-9)))
        self.y, self.sr = y, sr
        self.l, on = pitch_of(y, sr)
        self.n = min(len(self.l), int(len(y) / sr / H))
        self.l, self.on = self.l[: self.n], on[: self.n]
        self.v = smooth(self.on.astype(float), 1.0) * smooth(self.on.astype(float), 0.7)
        self.marks()

    def marks(self):
        """One mark in every turn, always on the same part of the wave: found once at the loudest place, then followed both ways by likeness."""
        y, sr = self.y, self.sr
        lo = sosfiltfilt(butter(2, 900, fs=sr, output="sos"), y)
        lo = lo * (1 if abs(lo.max()) > abs(lo.min()) else -1)
        E, P, V = [], [], []
        e = np.flatnonzero(np.diff(np.r_[0, self.on.astype(int), 0]))
        hop = H * sr
        per = lambda s: sr / 2 ** self.l[min(max(int(s / hop), 0), self.n - 1)]
        last = 0
        for a, b in zip(e[::2], e[1::2]):
            A, B = int(a * hop), min(int(b * hop), len(y) - 1)
            if B - A < 60:
                continue
            c = A + int(np.argmax(np.abs(lo[A:B])))
            T = int(per(c))
            i0 = max(A, c - T // 2)
            c = i0 + int(np.argmax(lo[i0: c + T // 2 + 1]))
            M = [c]
            for d in (1, -1):
                p = c
                while True:
                    T = per(p)
                    q = p + d * T
                    if not A - 0.3 * T <= q <= B + 0.3 * T:
                        break
                    w, r = int(T * 0.5), max(2, int(T * 0.14))
                    if p - w < 0 or int(q) - w - r < 0 or max(p, int(q) + r) + w + 1 >= len(y):
                        break
                    ref = lo[p - w: p + w + 1]
                    z = lo[int(q) - w - r: int(q) + w + r + 1]
                    s = np.correlate(z, ref, "valid") / (np.sqrt(np.convolve(z ** 2, np.ones(len(ref)), "valid") * (ref ** 2).sum()) + 1e-9)
                    s = s - 0.12 * (np.arange(-r, r + 1) / r) ** 2
                    p = int(q) - r + int(np.argmax(s))
                    M.append(p)
            M = sorted(set(M))
            M = [m for j, m in enumerate(M) if j == 0 or m - M[j - 1] > 0.5 * per(m)]
            for s in np.arange(last, M[0] - 0.5 * per(M[0]), 0.005 * sr)[1:]:                                     # between voices: even steps of 5 ms
                E.append(int(s)); P.append(0.005 * sr); V.append(False)
            for m in M:
                E.append(m); P.append(per(m)); V.append(True)
            last = M[-1] + per(M[-1]) * 0.5
        for s in np.arange(last, len(y), 0.005 * sr)[1:]:
            E.append(int(s)); P.append(0.005 * sr); V.append(False)
        o = np.argsort(E)
        self.e, self.p, self.u = np.array(E)[o], np.array(P)[o], np.array(V)[o]
        d = np.diff(self.e).astype(float)                         # the true length of each turn
        real = np.r_[d, d[-1]]
        self.p = np.where(self.u & (np.abs(real / self.p - 1) < 0.3), real, self.p)

    def wash(self, much=1.0, reach=2):
        """Take the hiss out of the voice itself. One turn of the folds is nearly the turn beside it; the hiss is not. So every turn is
        averaged with its true neighbours, each slid (to a tenth of a sample) onto it. A neighbour that does not look alike is left out."""
        y, sr = self.y, self.sr
        z = sosfiltfilt(butter(2, [150, 3500], "band", fs=sr, output="sos"), y)
        out, sums = np.zeros(len(y)), np.zeros(len(y))
        n = len(self.e)
        pad = 2048
        Y, Z = np.pad(y, pad), np.pad(z, pad)
        for i in range(n):
            T = int(self.p[i])
            c = self.e[i] + pad
            k = np.arange(-T, T + 1)
            w = 0.5 + 0.5 * np.cos(np.pi * k / (T + 1))
            g = Y[c + k].copy()
            if self.u[i]:
                ref, tot = Z[c + k] * w, 1.0
                for d in (1, -1):
                    for s in range(1, reach + 1):
                        j = i + d * s
                        if not 0 <= j < n or not self.u[j] or abs(self.e[j] - self.e[i]) > 1.35 * s * T:
                            break
                        q, r = self.e[j] + pad, 5
                        seg = Z[q - T - r: q + T + r + 1]
                        cc = np.array([np.dot(ref, seg[a: a + 2 * T + 1]) for a in range(2 * r + 1)])
                        a = int(np.argmax(cc))
                        if not 0 < a < 2 * r:
                            break
                        near = seg[a: a + 2 * T + 1]
                        like = cc[a] / (np.sqrt((ref * ref).sum() * ((near * w) ** 2).sum()) + 1e-12)
                        if like < 0.8:
                            break
                        f = 0.5 * (cc[a - 1] - cc[a + 1]) / (cc[a - 1] - 2 * cc[a] + cc[a + 1])
                        at = q + k + a - r + f
                        m = at.astype(int); v = at - m
                        A, B, C, D = Y[m - 1], Y[m], Y[m + 1], Y[m + 2]
                        x = B + 0.5 * v * (C - A + v * (2 * A - 5 * B + 4 * C - D + v * (3 * (B - C) + D - A)))
                        h = much * (0.85 if s == 1 else 0.5) * min(1, (like - 0.8) / 0.12)
                        g += h * x * min(1.5, np.sqrt((ref * ref).sum() / (((near * w) ** 2).sum() + 1e-12)))
                        tot += h
                g /= tot
            a, b = max(0, c + k[0] - pad), min(len(y), c + k[-1] + 1 - pad)
            u = slice(a - (c + k[0] - pad), b - (c + k[0] - pad))
            out[a:b] += (g * w)[u]; sums[a:b] += w[u]
        self.y = np.where(sums > 0.3, out / np.maximum(sums, 0.3), y)
        return self


def curve(sr, eq, n=1025):
    """A smooth filter that does not smear in time. eq: Hz -> dB."""
    F = np.linspace(0, sr / 2, n)
    c = np.fft.irfft(eq(F) * 0.11513)
    m = len(c)
    c[1: m // 2] *= 2
    c[m // 2 + 1:] = 0
    h = np.fft.irfft(np.exp(np.fft.rfft(c)))[: m // 2]
    return h * np.r_[np.ones(m // 4), np.cos(np.linspace(0, np.pi / 2, m // 2 - m // 4)) ** 2]


def sing(W, src, l, size=1.0, amp=None, seed=0, rough=0.0, growl=0.0):
    """src: old frame heard at each new 5 ms; l: new pitch (log2 Hz) there; size: >1 a smaller head."""
    y, sr, N = W.y, W.sr, len(src)
    n = int(N * H * sr)
    out = np.zeros(n + sr)
    r = np.random.default_rng(seed)
    hop = H * sr
    f = 2 ** np.asarray(l)
    G = np.arange(N)
    t, prev, turn = 0.0, -1, 0
    pad = 4096
    Y = np.pad(y, pad)
    mean = np.median(W.p[W.u]) if W.u.any() else 100
    while t < n - 1:
        g = min(t / hop, N - 1)
        u = np.interp(g, G, src) * hop                            # the moment of the reading we are at
        i = int(np.clip(np.searchsorted(W.e, u), 1, len(W.e) - 1))
        i = i - 1 if u - W.e[i - 1] < W.e[i] - u else i
        if i == prev and W.u[i]:                                  # never the same turn twice in a row: that is what a buzz is
            j = i + (1 if u >= W.e[i] else -1)
            if 0 <= j < len(W.e) and W.u[j] and abs(W.e[j] - u) < 1.6 * W.p[i]:
                i = j
        prev = i
        if W.u[i]:
            step = sr / np.interp(g, G, f)
            turn += 1                                             # a hoarse throat: its turns are uneven, every second one shorter and weaker. Nothing is added
            odd = 1 if turn % 2 else -1
            hoarse = 0.05 * rough * odd + 0.02 * rough * r.normal() + 0.09 * growl * (1 if turn % 3 else -1.6)
            push = 1 + 0.3 * rough * odd + 0.4 * growl * (0.5 if turn % 3 else -1)
            half = W.p[i] / size                                  # one true turn each side, in the new head
            half = min(half, 1.0 * step) if step < half else half
            step *= 1 + hoarse
            k = np.arange(-int(half), int(half) + 1)
            at = W.e[i] + k * size + pad
            c = push
        else:
            step = 0.005 * sr
            half = step
            k = np.arange(-int(half), int(half) + 1)
            at = u + k * size + pad                                # hiss is simply read on
            c = 1.0
        q = at.astype(int)
        w = at - q
        a, b, d, e = Y[q - 1], Y[q], Y[q + 1], Y[q + 2]
        x = b + 0.5 * w * (d - a + w * (2 * a - 5 * b + 4 * d - e + w * (3 * (b - d) + e - a)))
        x = x * (0.5 + 0.5 * np.cos(np.pi * k / (half + 1)))
        p = int(round(t))
        s = max(0, -(p + k[0]))
        m = min(len(k), len(out) - (p + k[0]))
        out[p + k[0] + s: p + k[0] + m] += c * x[s:m]
        t += step
    out = out[:n]
    if amp is not None:
        out *= np.interp(np.arange(n) / hop, G, amp)
    return out

# ---------------------------------------------------------------- colour: broad and gentle, laid over the finished wave
def seal(b):
    """What no word describes about a person: broad hills and hollows, and resonances sitting a little to one side. From the name only."""
    r = np.random.default_rng(int(b.get("seal", 0)))
    own = b.get("own", 0.6)
    z = np.linspace(np.log2(220), np.log2(9000), 8)
    return z, 3.0 * own * np.clip(r.normal(0, 1, 8), -1.5, 1.5), 1 + 0.045 * own * np.clip(r.normal(0, 1, 5), -1.6, 1.6)


def body(b, F):
    """dB of this body at F, never a narrow peak: narrow peaks are heard as ringing."""
    o = np.log2(np.maximum(F, 80))
    t = np.clip(o - np.log2(900), -2.2, 2.8)
    hill = lambda f, w: np.exp(-0.5 * ((o - np.log2(f)) / w) ** 2)
    z, h, _ = seal(b)
    d = -2.2 * b.get("dark", 0) * t + 1.6 * b.get("press", 0) * np.clip(t, -0.5, 2.2) + 0.55 * b.get("ring", 0) * hill(2900, 0.5) + b.get("chest", 0) * hill(170, 0.7)
    n = b.get("nose", 0)
    d = d + n * (3 * hill(260, 0.4) - 5 * hill(800, 0.35) + 2.5 * hill(1200, 0.35) - 3 * hill(2200, 0.35))
    s = np.interp(o, z, h)
    return d + np.where(F > 9000, h[-1], s)


def paint(x, sr, warp=None, db=None, clear=1.0):
    """One smooth filter that follows the speech. warp(F): where the resonance now wanted at F is found today; db(F, u): colour, u = 0..1 along the line."""
    n, hop = 1024, 256
    w = np.hanning(n + 1)[:-1]
    X = np.pad(x, n)
    m = (len(X) - n) // hop + 1
    F = np.fft.rfftfreq(n, 1 / sr)
    S = np.stack([np.fft.rfft(X[i * hop: i * hop + n] * w) for i in range(m)])
    g = np.zeros(S.shape)
    if warp is not None or clear != 1:
        L = np.log(np.abs(S) + 1e-5)
        c = np.fft.irfft(L, axis=1)
        k = np.minimum(np.arange(n), n - np.arange(n)) / sr       # the mouth without the folds
        c *= np.where(k < 0.0013, 1, np.where(k < 0.0021, 0.5 + 0.5 * np.cos(np.pi * (k - 0.0013) / 0.0008), 0))
        E = smooth(np.fft.rfft(c, axis=1).real, 1.5, axis=0)
        if warp is not None:
            at = np.clip(warp(F), 0, sr / 2)
            g += np.stack([np.interp(at, F, e) for e in E]) - E
        if clear != 1:
            loud = np.abs(S).max(1) > np.abs(S).max() * 0.05
            g += (clear - 1) * (E - E[loud].mean(0) - (E - E[loud].mean(0)).mean(1, keepdims=True)) * loud[:, None]
        g = np.clip(smooth(smooth(g, 2.0, axis=1), 1.5, axis=0), -1.0, 1.0)
    if db is not None:
        u = np.linspace(0, 1, m)
        g += np.stack([db(F, q) for q in u]) * 0.11513
    o = np.zeros(len(X) + n)
    for i in range(m):
        o[i * hop: i * hop + n] += np.fft.irfft(S[i] * np.exp(g[i]), n) * w
    return o[n: n + len(x)] / ((w ** 2).sum() / hop)


def hush(x, sr, seed=0):
    """The same words whispered: the mouth is read from the line and moved by air instead of the folds."""
    n, hop = 512, 128
    w = np.hanning(n + 1)[:-1]
    X = np.pad(x, n)
    air = np.random.default_rng(seed).normal(0, 1, len(X))
    F = np.fft.rfftfreq(n, 1 / sr)
    k = np.minimum(np.arange(n), n - np.arange(n)) / sr
    lift = np.where(k < 0.0014, 1, np.where(k < 0.0022, 0.5 + 0.5 * np.cos(np.pi * (k - 0.0014) / 0.0008), 0))
    m = (len(X) - n) // hop + 1
    L = np.stack([np.log(np.abs(np.fft.rfft(X[i * hop: i * hop + n] * w)) + 1e-6) for i in range(m)])
    E = smooth(np.fft.rfft(np.fft.irfft(L, axis=1) * lift, axis=1).real, 0.8, axis=0)
    o = np.log2(np.maximum(F, 100))
    tilt = np.interp(o, np.log2([100, 300, 600, 1000, 2000, 4000, 8000]), [-34, -26, -16, -9, -3, 0, -2]) * 0.11513
    out = np.zeros(len(X) + n)
    for i in range(m):
        N = np.fft.rfft(air[i * hop: i * hop + n] * w)
        out[i * hop: i * hop + n] += np.fft.irfft(N * np.exp(E[i] + tilt) / 13, n) * w
    return out[n: n + len(x)] / ((w ** 2).sum() / hop)
