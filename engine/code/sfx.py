"""Sound effects from equations: no samples, no training, only numpy.

    from sfx import make, scene
    make("whoosh", dur=0.8, size=1.5)        -> stereo array, 44.1 kHz
    scene([(0.0, "rain", dict(dur=8)), (2.0, "thunder", dict(gain=0.8))])

Shared knobs: size (bigger = lower and longer), far (0 near .. 1 far), pan (-1..1), gain, seed.
"""
import numpy as np

SR = 44100
FX = {}


def fx(f):
    FX[f.__name__] = f
    return f


# ---- the few laws everything is made of -------------------------------------------------
def T(d):
    return np.arange(int(d * SR)) / SR


def paint(r, n, gain, bands=40, lo=30, hi=16000):
    """Noise with a hand-drawn spectrum: gain(t from 0 to 1, frequency) says how loud each band is."""
    N = 1 << int(np.ceil(np.log2(n)))                  # a length the transform likes: many times faster
    X, f = np.fft.rfft(r.standard_normal(N)), np.fft.rfftfreq(N, 1 / SR)
    lf = np.log(np.maximum(f, 1))
    c = np.linspace(np.log(lo), np.log(hi), bands)
    w, y = c[1] - c[0], np.zeros(n)
    t = np.linspace(0, 1, max(8, n // 256))
    for k in c:
        m = np.clip(1 - np.abs(lf - k) / w, 0, 1)
        i = np.flatnonzero(m)
        if len(i) < 2:
            continue
        Y = np.zeros(len(f), complex)
        Y[i] = X[i] * np.sqrt(m[i]) / np.sqrt(m[i].sum() + 1e-9)        # every band equally strong first
        y += np.fft.irfft(Y, N)[:n] * np.interp(np.linspace(0, 1, n), t, np.broadcast_to(gain(t, np.exp(k)), t.shape)) * np.sqrt(N / 2) * 0.05
    return y


def bump(f, mid, wide):
    """A hill around a frequency, width in octaves."""
    return np.exp(-0.5 * (np.log2(f / mid) / wide) ** 2)


def ring(r, d, freqs, decay, amps=None, hard=1.0):
    """A struck body: each natural frequency rings and dies, the high ones first."""
    t, y = T(d), 0
    for i, f in enumerate(freqs):
        if f < SR * 0.45:
            a = (amps[i] if amps is not None else (1 + i) ** (-1.2 / hard)) * r.uniform(0.6, 1)
            y = y + a * np.exp(-t / (decay / (1 + f / 2500))) * np.sin(2 * np.pi * f * t + r.uniform(0, 0.4))
    return y


def put(y, x, at, g=1.0):
    i = int(at * SR)
    k = min(len(x), len(y) - i)
    if k > 0:
        y[i : i + k] += x[:k] * g


def drops(r, n, rate, kernel, power=2.5):
    """Many small random events (rain, fire, dust) made with one convolution per kernel."""
    y = np.zeros(n)
    for k in kernel:
        s = np.zeros(n)
        m = r.poisson(rate * n / SR / len(kernel))
        s[r.integers(0, n, m)] = r.pareto(power, m).clip(0, 12) * r.choice([-1, 1], m)
        L = 1 << int(np.ceil(np.log2(n + len(k))))
        y += np.fft.irfft(np.fft.rfft(s, L) * np.fft.rfft(k, L), L)[:n]
    return y


def drift(r, n, slow):
    """A slow random wander between -1 and 1."""
    k = max(4, int(n / SR / slow) + 3)
    p, x = r.uniform(-1, 1, k), np.linspace(0, k - 1.001, n)
    i, u = x.astype(int), x % 1
    u = u * u * (3 - 2 * u)
    return p[i] * (1 - u) + p[np.minimum(i + 1, k - 1)] * u


def room(r, x, size=0.5, wet=0.25):
    """Two ears in a space: echoes that thicken and lose their highs."""
    d = 0.25 + 1.6 * size
    n = int(d * SR)
    t, out = np.linspace(0, 1, n), []
    for _ in range(2):
        e = paint(r, n, lambda u, f: np.exp(-6.9 * u * (0.6 + (f / 3500) ** 0.7)) * (f < 9000), 20) * np.minimum(1, t * n / SR / (0.004 + 0.012 * size))
        L = 1 << int(np.ceil(np.log2(len(x) + n)))
        w = np.fft.irfft(np.fft.rfft(x, L) * np.fft.rfft(e / (np.sqrt((e ** 2).sum()) + 1e-9), L), L)[: len(x) + n]
        w[: len(x)] += x * (1 - wet) / max(wet, 1e-3)
        out.append(w * wet)
    return np.stack(out, 1)


def dull(x, far):
    """Distance: the air eats the highs."""
    if far <= 0:
        return x
    N = 1 << int(np.ceil(np.log2(len(x) + 2000)))
    f = np.fft.rfftfreq(N, 1 / SR)
    return np.fft.irfft(np.fft.rfft(x, N) / np.sqrt(1 + (f / (12000 * (1 - far) ** 2 + 500)) ** 4), N)[: len(x)]


# ---- the sounds -------------------------------------------------------------------------
@fx
def whoosh(r, s, dur=0.7):
    def g(u, f):
        mid = (500 + 3200 * np.exp(-((u - 0.55) / 0.2) ** 2)) / s
        return bump(f, mid, 0.9) * np.exp(-((u - 0.55) / np.where(u < 0.55, 0.22, 0.15)) ** 2)
    return paint(r, int(dur * SR), g), 0.4, 0.15


@fx
def boom(r, s, dur=2.2):
    t = T(dur)
    f = (32 + 90 * np.exp(-t / 0.05)) / s ** 0.5
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.45 * s))
    y += 0.8 * paint(r, len(t), lambda u, f: np.exp(-u * dur / (0.25 * s) * (0.5 + f / 400)) * bump(f, 120 / s, 1.6))
    y += 0.5 * paint(r, len(t), lambda u, f: np.exp(-u * dur / 0.012) * bump(f, 2200, 1.5))
    return np.tanh(2.2 * y), 0.9, 0.3


@fx
def riser(r, s, dur=3.0):
    t, u = T(dur), np.linspace(0, 1, int(dur * SR))
    y = paint(r, len(t), lambda u, f: bump(f, 250 * 40 ** u, 0.8) * u ** 2)
    for d in (-0.13, -0.05, 0.04, 0.11, 12.03, 7.02):
        p = np.cumsum(110 / s * 2 ** ((d + 24 * u ** 1.5) / 12)) / SR
        y += 0.09 * u ** 2 * sum(np.sin(2 * np.pi * k * p) / k for k in range(1, 9))
    return y * np.minimum(1, (dur - t) / 0.012), 0.8, 0.25


@fx
def glass(r, s, dur=1.8):
    y = np.zeros(int(dur * SR))
    y += 1.2 * paint(r, len(y), lambda u, f: np.exp(-u * dur / 0.02) * (f > 1500))
    for _ in range(int(70 * s)):
        at = r.exponential(0.22)
        if at < dur - 0.05:
            b = r.uniform(1800, 7500) / s
            put(y, ring(r, 0.35, b * np.array([1, 1.52, 2.27, 2.9]), r.uniform(0.04, 0.16), hard=2), at, r.uniform(0.05, 0.45) * np.exp(-at / 0.5))
    return y, 0.35, 0.2


@fx
def metal(r, s, dur=2.5):
    b = 210 / s
    k = b * np.array([1, 1.48, 2.76, 3.31, 5.4, 6.82, 8.93, 11.1, 13.3, 16.7]) * r.uniform(0.98, 1.02, 10)
    y = ring(r, dur, np.r_[k, k * 1.004], 1.1 * s, hard=2.2)
    return y + 0.8 * paint(r, len(y), lambda u, f: np.exp(-u * dur / 0.006) * (f > 800)), 0.6, 0.25


@fx
def knock(r, s, dur=1.3, times=3):
    y = np.zeros(int(dur * SR))
    for i in range(times):
        x = ring(r, 0.25, np.array([165, 310, 480, 790, 1240]) / s * r.uniform(0.97, 1.03, 5), 0.05 * s, hard=1.5)
        x += 0.5 * paint(r, len(x), lambda u, f: np.exp(-u * 0.25 / 0.004) * bump(f, 1500, 1.4))
        put(y, x, 0.02 + i * 0.24 * r.uniform(0.95, 1.05), r.uniform(0.8, 1))
    return y, 0.45, 0.25


@fx
def creak(r, s, dur=1.8):
    """A door hinge sticks and slips: tiny knocks whose rate wanders, ringing the wood."""
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    rate = (28 + 120 * np.sin(np.pi * u ** 0.7) ** 2 * (1 + 0.35 * drift(r, n, 0.12))) / s
    p = np.cumsum(rate) / SR
    hit = np.flatnonzero(np.diff(np.floor(p)) > 0)
    k = np.zeros(n)
    k[hit] = r.uniform(0.5, 1, len(hit)) * np.sin(np.pi * u[hit]) ** 0.5
    body = ring(r, 0.09, np.array([420, 780, 1130, 1710, 2450, 3300]) / s, 0.02, [0.7, 1, 0.9, 0.8, 0.5, 0.3])
    L = 1 << int(np.ceil(np.log2(2 * n)))
    return np.fft.irfft(np.fft.rfft(k, L) * np.fft.rfft(body, L), L)[:n], 0.6, 0.35


@fx
def steps(r, s, dur=2.6, pace=0.56):
    y, i = np.zeros(int(dur * SR)), 0
    while 0.05 + i * pace < dur - 0.3:
        for lag, g, mid in ((0, 1.0, 190), (0.085, 0.55, 420)):              # heel, then sole
            x = paint(r, int(0.22 * SR), lambda u, f: np.exp(-u * 0.22 / 0.018) * bump(f, mid / s, 1.1) + 0.22 * np.exp(-u * 0.22 / 0.03) * bump(f, 2600, 1.0))
            put(y, x, 0.05 + i * pace * r.uniform(0.985, 1.015) + lag, g * r.uniform(0.8, 1) * (1 if i % 2 else 0.88))
        i += 1
    return y, 0.5, 0.3


@fx
def rain(r, s, dur=5.0):
    n = int(dur * SR)
    ks = [np.exp(-T(0.006) / 0.0011) * np.sin(2 * np.pi * f * T(0.006)) for f in (1400, 2300, 3600, 5200, 7400)]
    y = np.tanh(0.5 * drops(r, n, 1400 * s, ks, 3.5)) + 0.55 * paint(r, n, lambda u, f: bump(f, 3800, 1.7) * 0.8)
    return y * (1 + 0.15 * drift(r, n, 1.3)), 0.3, 0.2


@fx
def wind(r, s, dur=5.0):
    n = int(dur * SR)
    a, b = drift(r, n, 1.4), drift(r, n, 0.9)
    q = lambda x, u: np.interp(u, np.linspace(0, 1, n), x)
    y = paint(r, n, lambda u, f: (0.45 + 0.4 * q(a, u)) * bump(f, 260 / s * 2 ** q(a, u), 1.0) + 0.16 * np.clip(q(b, u), 0, 1) * bump(f, 950 / s * 2 ** (0.5 * q(b, u)), 0.13), 60)
    return y, 0.6, 0.2


@fx
def sea(r, s, dur=8.0):
    n = int(dur * SR)
    def g(u, f):
        w = (u * dur / (4.2 * s) + 0.1) % 1
        e = np.where(w < 0.35, (w / 0.35) ** 2, np.exp(-(w - 0.35) / 0.2))
        return (0.12 + e) * bump(f, 350 * 2 ** (2.6 * e), 1.7)
    return paint(r, n, g), 0.3, 0.15


@fx
def fire(r, s, dur=5.0):
    n = int(dur * SR)
    ks = [np.exp(-T(0.02) / d) * r.standard_normal(int(0.02 * SR)) for d in (0.0006, 0.0015, 0.004)]
    y = np.tanh(0.35 * drops(r, n, 22, ks, 2.2)) + 0.6 * paint(r, n, lambda u, f: bump(f, 140 / s, 1.3)) * (1 + 0.5 * drift(r, n, 0.25))
    return y, 0.2, 0.12


@fx
def thunder(r, s, dur=5.0):
    n = int(dur * SR)
    y = np.zeros(n)
    y += 0.9 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.06) * bump(f, 1500, 1.6))
    for k in range(9):
        at, d = (0 if k == 0 else r.exponential(0.7)), r.uniform(0.4, 1.3) * s
        m = n - int(at * SR)
        if m > SR // 4:
            put(y, paint(r, m, lambda u, f: np.minimum(1, u * m / SR / 0.05) * np.exp(-u * m / SR / d * (0.6 + f / 300)) * bump(f, 80 / s, 1.7)), at, r.uniform(0.4, 1.1))
    return np.tanh(1.5 * y), 1.2, 0.35


@fx
def heart(r, s, dur=3.0, bpm=72):
    y, b = np.zeros(int(dur * SR)), 60 / bpm
    for i in range(int(dur / b)):
        for lag, g, f in ((0.02, 1, 52), (0.31, 0.7, 64)):
            t = T(0.28)
            put(y, np.sin(2 * np.pi * f / s * t * (1 + 0.5 * np.exp(-t / 0.02))) * np.exp(-t / 0.06) * np.minimum(1, t / 0.006), i * b + lag, g)
    return np.tanh(1.8 * y), 0.2, 0.08


@fx
def pop(r, s, dur=0.25):
    t = T(dur)
    return np.sin(2 * np.pi * np.cumsum((380 + 900 * (1 - np.exp(-t / 0.025))) / s) / SR) * np.exp(-t / 0.035) * np.minimum(1, t / 0.002), 0.15, 0.08


@fx
def coin(r, s, dur=0.9):
    y = np.zeros(int(dur * SR))
    for at, f in ((0, 988), (0.08, 1319)):
        put(y, ring(r, dur - at, f / s * np.array([1, 2, 3, 4.02, 5.4]), 0.45 if at else 0.1, [1, 0.35, 0.25, 0.12, 0.06]), at)
    return y, 0.3, 0.12


@fx
def sparkle(r, s, dur=1.6):
    y, k = np.zeros(int(dur * SR)), 26
    scale = np.array([0, 2, 4, 7, 9])
    for i in range(k):
        m = scale[r.integers(0, 5)] + 12 * (i * 2 // k)
        put(y, ring(r, 0.8, 1568 / s * 2 ** (m / 12) * np.array([1, 2.01, 3.9]), 0.4, [1, 0.3, 0.12]), i / k * (dur - 0.7), r.uniform(0.15, 0.5))
    return y, 0.9, 0.35


@fx
def laser(r, s, dur=0.45):
    t = T(dur)
    p = np.cumsum((180 + 2900 * np.exp(-t / 0.07)) / s) / SR
    return np.tanh(2 * np.sin(2 * np.pi * p + 1.8 * np.sin(2 * np.pi * 1.5 * p))) * np.exp(-t / 0.13), 0.5, 0.2


@fx
def typing(r, s, dur=2.0):
    y, at = np.zeros(int(dur * SR)), 0.03
    while at < dur - 0.12:
        x = ring(r, 0.07, np.array([330, 1250, 2300, 3900]) * r.uniform(0.9, 1.1), 0.007, [0.8, 1, 0.8, 0.5])
        x += 0.5 * paint(r, len(x), lambda u, f: np.exp(-u * 0.07 / 0.004) * bump(f, 3500, 1.2))
        put(y, x, at, r.uniform(0.6, 1))
        put(y, x[::1], at + r.uniform(0.05, 0.08), 0.25)                          # the key coming back up
        at += r.choice([0.09, 0.12, 0.15, 0.3], p=[0.35, 0.35, 0.2, 0.1]) * r.uniform(0.85, 1.15)
    return y, 0.2, 0.1


@fx
def engine(r, s, dur=3.5):
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    f = (26 + 62 * np.interp(u, [0, 0.15, 0.55, 0.6, 1], [0, 0.05, 0.9, 0.55, 1])) / s * (1 + 0.012 * drift(r, n, 0.03))
    p = np.cumsum(f) / SR
    y = sum(a * np.sin(2 * np.pi * k * p + 0.7 * k * k) for k, a in ((0.5, 0.35), (1, 1), (1.5, 0.45), (2, 0.9), (3, 0.6), (4, 0.55), (5, 0.3), (6, 0.35), (8, 0.25), (11, 0.15)))
    return np.tanh(0.9 * y + 0.35 * paint(r, n, lambda u, f: bump(f, 700, 1.3)) * (1 + np.sin(2 * np.pi * p))) * np.minimum(1, u * 12) * np.minimum(1, (1 - u) * 12), 0.3, 0.12


@fx
def bird(r, s, dur=2.4):
    y, at = np.zeros(int(dur * SR)), 0.05
    while at < dur - 0.4:
        base, up = r.uniform(2600, 4200) / s, r.uniform(-0.35, 0.5)
        for i in range(r.integers(2, 6)):
            t = T(r.uniform(0.05, 0.11))
            u = t / t[-1]
            put(y, np.sin(2 * np.pi * np.cumsum(base * 2 ** (up * u + 0.12 * np.sin(2 * np.pi * 26 * t))) / SR) * np.sin(np.pi * u) ** 1.5, at, 0.7)
            at += 0.13
        at += r.uniform(0.2, 0.5)
    return y, 0.8, 0.3


# ---- the two calls anyone needs ---------------------------------------------------------
def make(name, dur=None, size=1.0, far=0.0, pan=0.0, gain=1.0, seed=0, **more):
    r = np.random.default_rng([seed, *name.encode()])
    y, space, wet = FX[name](r, size, **({"dur": dur} if dur else {}), **more)
    k = int((0.01 if name == "riser" else 0.2) * len(y))              # die away, never cut (a riser is meant to stop dead)
    y = y - y.mean()
    y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    y = room(r, dull(y, far), space, min(0.85, wet + 0.5 * far))
    y /= np.abs(y).max() + 1e-9
    k = int(0.01 * SR)
    y[-k:] *= np.linspace(1, 0, k)[:, None]
    a = (pan + 1) * np.pi / 4
    return y * np.array([np.cos(a), np.sin(a)]) * 2 ** 0.5 * 0.8 * gain * (1 - 0.6 * far)


def scene(events, voice=(), duck=0.45):
    """events: (second, name, knobs). voice: (second, mono 44.1 kHz array). Beds sink while someone talks."""
    parts = [(int(a * SR), make(n, **k)) for a, n, k in events]
    talk = [(int(a * SR), v) for a, v in voice]
    y = np.zeros((max(i + len(x) for i, x in parts + talk), 2))
    for i, x in parts:
        y[i : i + len(x)] += x
    v = np.zeros(len(y))
    for i, x in talk:
        v[i : i + len(x)] += x
    if talk:
        w = int(0.15 * SR)
        e = np.convolve((np.abs(v) > 0.02).astype(float)[::50], np.ones(w // 50) / (w // 50), "same").clip(0, 0.25) * 4
        y *= (1 - (1 - duck) * np.interp(np.arange(len(y)), np.arange(len(e)) * 50, e))[:, None]
    y += v[:, None]
    return np.tanh(y * 1.4 / np.abs(y).max()) / np.tanh(1.4) * 0.95
