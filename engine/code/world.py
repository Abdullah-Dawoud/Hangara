"""A world that sounds: things with a material, a size and a place, and laws that make their noise. numpy only, no samples.

    sound("glass", size=1.2)                                       stereo, 44.1 kHz
    sound("car", dur=5, path=[[0,-40,4],[2.5,0,4],[5,45,4]])       the thing moves (seconds, metres right, metres ahead):
                                                                   doppler, both ears, distance and air follow by themselves
    sound("hit", mat="wood", size=0.5, force=0.9)                  any material struck
    sound("walk", ground="gravel", times=[0.1,0.7,1.25])           one step per foot in the picture
    sound([dict(kind="noise", f=[[0,300],[1,4000]], amp=[[0,0],[.8,1],[1,0]], dur=1)])      a sound nobody named yet
    mix([dict(at=0, fx="rain", dur=8), dict(at=2, voice=array)])
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

import sfx
from sfx import SR, T, bump, drift, paint, put

C = 343.0
W = {}


def thing(f):
    W[f.__name__] = f
    return f


def curve(p, n, d):
    """[[time, value], ...] or a number -> one value per sample."""
    if np.isscalar(p):
        return np.full(n, float(p))
    p = np.asarray(p, float)
    return np.interp(np.arange(n) / SR, p[:, 0], p[:, 1])


# ------------------------------------------------------------ materials: how a body rings when struck
# modes relative to the lowest, base Hz for a 1 m thing, how long it rings, how fast highs die, how much crack
MAT = {
    "wood": ([1, 1.57, 2.31, 2.92, 3.88, 4.95, 6.3], 150, 0.075, 1.6, 0.6), "metal": ([1, 1.48, 2.76, 3.31, 4.2, 5.4, 6.82, 8.93, 11.1, 13.3, 16.7, 19.9], 190, 1.6, 0.35, 0.5),
    "glass": ([1, 1.73, 2.41, 3.2, 4.4, 5.6, 7.3], 850, 0.32, 0.5, 0.8), "stone": ([1, 1.42, 2.2, 2.9, 3.7, 5.1], 310, 0.03, 1.2, 1.4),
    "plastic": ([1, 1.9, 2.7, 3.9, 5.2], 260, 0.035, 1.8, 0.5), "body": ([1, 1.5, 2.1], 62, 0.07, 3.0, 0.45),
    "box": ([1, 1.6, 2.4, 3.3], 95, 0.05, 2.5, 0.7), "drum": ([1, 1.59, 2.14, 2.3, 2.65, 2.92], 70, 0.35, 2.0, 0.3), "bell": ([0.5, 1, 1.2, 1.5, 2, 2.67, 3.0, 4.1, 5.3], 440, 3.2, 0.5, 0.2),
}


def struck(r, mat, size=1.0, force=0.8, d=None):
    m, f0, ring, damp, crack = MAT[mat]
    f = np.array(m) * f0 / size
    if mat in ("wood", "stone", "box", "plastic", "body"):       # a real plank has far more modes than the few we name, none of them in tune
        f = np.r_[f, np.outer(f, r.uniform(0.86, 1.17, 3)).ravel()]
    else:
        f = np.r_[f, f * r.uniform(1.002, 1.012, len(f)), f[2:] * r.uniform(1.07, 1.25, len(f) - 2)]
    f = f * r.uniform(0.98, 1.02, len(f))
    ring = ring * size ** 0.5
    d = d or min(6 * ring + 0.06, 5)
    t, y = T(d), 0
    for i, q in enumerate(f):
        if q < SR * 0.45:
            k = i % len(m)
            pos = abs(np.sin(np.pi * (k + 1) * r.uniform(0.12, 0.48)))   # struck here, not in the middle: some modes stay silent
            a = pos * (1 + k) ** (-1.5 + 0.9 * force) * (1 if i < len(m) else 0.55)
            y = y + a * np.exp(-t / (ring * r.uniform(0.55, 1.25) / (1 + damp * q / 1500))) * np.sin(2 * np.pi * q * t + r.uniform(0, 0.6))
    y *= np.minimum(1, t / (0.0002 + 0.0012 * (1 - force)))
    k = min(len(t), int(0.12 * SR))
    c = 1200 + 3500 * force
    n = r.normal(0, 0.3, k)
    y[:k] += crack * 2.2 * sosfilt(butter(1, [c / 3, min(c * 3, 18000)], "band", fs=SR, output="sos"), n) * np.exp(-t[:k] / (0.0025 + 0.006 * size))
    if mat in ("wood", "stone", "box"):                          # the scrape and grit of the contact itself
        y[:k] += 0.25 * crack * sosfilt(butter(1, [300, 2400], "band", fs=SR, output="sos"), n[::-1]) * np.exp(-t[:k] / (0.018 + 0.01 * size))
    q = max(1, len(t) // 3)
    y[-q:] *= np.cos(np.linspace(0, np.pi / 2, q)) ** 2           # it dies, it is never cut
    return y * force


def fall(r, make, drop=1.0, bounce=0.55, n=9):
    """Something falls and bounces: the gaps shrink as gravity says."""
    t, v, out = 0.0, np.sqrt(2 * 9.8 * drop), []
    for _ in range(n):
        out.append((t, v / np.sqrt(2 * 9.8 * drop)))
        v *= bounce * r.uniform(0.85, 1.1)
        t += 2 * v / 9.8
        if v < 0.12:
            break
    return [(a, make(g), g) for a, g in out]


# ------------------------------------------------------------ ears: one place in the world, two ears
def reverb(r, d, bright=0.5, n0=0.012):
    """Two different tails that thicken and darken."""
    n = int(d * SR)
    u = np.arange(n) / SR
    out = []
    for _ in range(2):
        e = paint(r, n, lambda x, f: np.exp(-6.9 * x * (0.7 + (f / (2500 + 6000 * bright)) ** 0.8)) * (f > 90), 22) * np.minimum(1, u / n0)
        for _ in range(7):                                       # first echoes from the nearest walls
            e[int(r.uniform(0.004, 0.05) * min(1, d) * SR)] += r.choice([-1, 1]) * r.uniform(0.6, 1.6) * np.abs(e).max()
        out.append(e / np.sqrt((e ** 2).sum()))
    return np.stack(out, 1)


SPACE = {"dry": (0, 0), "room": (0.35, 0.16), "hall": (1.8, 0.28), "street": (0.9, 0.14), "open": (2.4, 0.1), "cave": (3.5, 0.42)}


def space(r, y, where="room", wet=None):
    d, w = SPACE[where]
    w = w if wet is None else wet
    if not d or not w:
        return y
    h = reverb(r, d)
    m = y.mean(1)
    z = np.stack([fftconvolve(0.6 * m + 0.4 * y[:, k], h[:, k]) for k in (0, 1)], 1)
    z *= np.sqrt((y ** 2).sum() / ((z ** 2).sum() + 1e-12)) * w * 1.6
    z[: len(y)] += y * (1 - 0.3 * w)
    return z


def place(y, path, tail=True):
    """A mono sound at a moving place (x right, y ahead, metres): travel time (so doppler), distance, air, head shadow."""
    p = np.asarray(path, float)
    if p.ndim == 1:
        p = np.array([[0, *p]])
    n = len(y) + int(0.3 * SR)
    t = np.arange(n) / SR
    x, z = (gaussian_filter1d(np.interp(t, p[:, 0], p[:, k]), SR * 0.02) if len(p) > 1 else np.full(n, p[0, k]) for k in (1, 2))
    far = np.hypot(x, z)
    dark = [y] + [sosfilt(butter(1, c, fs=SR, output="sos"), y) for c in (6000, 1800, 500)]
    marks = np.array([0, 25, 90, 400.0])
    out = np.zeros((n, 2))
    t0 = far.min() / C if len(p) > 1 else far[0] / C             # keep the picture and the sound in step at the closest point
    g = 1 / np.maximum(far / 3, 0.8) ** 0.9
    side = x / np.maximum(far, 0.3)
    for e, s in ((0, -1), (1, 1)):
        d = np.hypot(x - s * 0.09, z)
        left = t - (d / C - t0)
        for _ in range(3):                                       # what is heard now left when the thing was elsewhere
            left = t - (np.interp(left, t, d) / C - t0)
        at = np.clip(left * SR, 0, len(y) - 1.001)
        i, u = at.astype(int), at % 1
        w = np.interp(d, marks, np.arange(4))
        v = np.zeros(n)
        for k in range(4):
            a = np.clip(1 - np.abs(w - k), 0, 1)
            if a.max() > 0:
                q = dark[k]
                v += a * (q[i] * (1 - u) + q[i + 1] * u)
        shade = np.clip(-side * s, 0, 1)                         # the far ear hears around the head: less highs
        lo = lfilter([0.13], [1, -0.87], v)
        out[:, e] = (lo * (1 - 0.25 * shade) + (v - lo) * (1 - 0.8 * shade)) * g * (1 + 0.15 * side * s)
        out[at >= len(y) - 2, e] = 0
    return out


def wide(r, y, amount=0.35):
    """Open a mono sound around the listener."""
    k = int(0.011 * SR)
    a, b = np.zeros(k), np.zeros(k)
    a[0] = b[0] = 1
    for h in (a, b):
        i = r.integers(20, k, 5)
        h[i] += amount * r.choice([-1, 1], 5)
    return np.stack([fftconvolve(y, a)[: len(y)], fftconvolve(y, b)[: len(y)]], 1)


# ------------------------------------------------------------ things. each gives (mono or stereo, space name)
@thing
def hit(r, size=1.0, force=0.8, mat="wood", dur=None):
    return struck(r, mat, size, force, dur), "room"


@thing
def drop(r, size=0.4, force=0.8, mat="wood", high=1.0, dur=None):
    y = np.zeros(int(3.5 * SR))
    for a, x, g in fall(r, lambda g: struck(r, mat, size, force * (0.35 + 0.65 * g)), high, 0.6 if mat in ("plastic", "metal", "glass") else 0.42):
        put(y, x, a, g)
    return y, "room"


@thing
def thunder(r, size=1.0, force=0.8, dur=8.0, km=0.9):
    """A crooked channel kilometres long. Every piece of it cracks at once; its sound arrives from its own distance."""
    N = int(dur * SR)
    out = np.zeros((N, 2))
    t = np.arange(N) / SR
    first = None
    for stroke in range(1 + r.integers(1, 4)):                   # the flash flickers: the same path fires again
        n = 2400
        step = 4600 * size / n
        way = np.repeat(r.normal(0, 1.25, (n // 60 + 1, 3)), 60, 0)[:n] * [1, 1, 0.35]
        d = np.cumsum(r.normal(0, 1, (n, 3)) * [1, 1, 0.35] + way + [0, 0, 0.9], 0) * step * 0.75
        for _ in range(5):
            k, m = r.integers(n // 5, n - 200), r.integers(90, 260)
            d = np.r_[d, d[k] + np.cumsum(r.normal(0, 1.2, (m, 3)) + r.normal(0, 0.9, 3), 0) * step]
        q = d + [km * 1000, 0, 0]
        R = np.linalg.norm(q, axis=1)
        first = R.min() if first is None else first
        late = 0 if stroke == 0 else 0.06 + r.exponential(0.35) * stroke
        g = 1.0 if stroke == 0 else r.uniform(0.35, 0.8)
        side = q[:, 1] / R
        i0 = ((np.maximum(R - first, 0) / C + late) * SR).astype(int) + 120
        for e, s in ((0, -1), (1, 1)):
            x = np.zeros((3, N))
            i = i0 + r.integers(-90, 91, len(i0))
            ok = i < N - 400
            a = (first / R[ok]) ** 1.2 * (1 + 0.5 * side[ok] * s) * r.pareto(2.2, ok.sum()).clip(0, 6) * r.choice([1, 1, -1], ok.sum()) * g
            band = r.integers(0, 3, ok.sum())
            np.add.at(x, (band, i[ok]), a)
            for b, w in enumerate((37, 90, 210)):                # shocks of different lengths, so no note stands out
                k = np.linspace(1, -1, w) * np.hanning(w) ** 0.3
                y = fftconvolve(x[b], k)[:N]
                hi = sosfilt(butter(1, 3200 / km ** 0.5, fs=SR, output="sos"), y)
                lo = sosfilt(butter(2, 240, fs=SR, output="sos"), y) * 2.2
                sub = sosfilt(butter(2, 80, fs=SR, output="sos"), y) * 4
                fade = np.exp(-t / (0.35 + 0.25 * b))
                out[:, e] += hi * fade + lo * np.exp(-t / 2.4) * (1 - 0.5 * fade) + sub * np.exp(-t / 4.0)
    roll = 0.55 + 0.9 * np.clip(drift(r, N, 0.55) + 0.35 * drift(r, N, 0.17), 0, 1.4)       # hills and clouds answer one after another
    out *= np.where(t < 0.5, 1 + (roll - 1) * t / 0.5, roll)[:, None]
    out /= np.percentile(np.abs(out[: 3 * SR]), 99.2)             # the crack may saturate; the roll must fill the sky
    out = np.tanh(out * (0.9 + 0.8 * force))
    out *= (np.cos(np.clip((t - 0.45 * dur) / (0.55 * dur), 0, 1) * np.pi / 2) ** 2)[:, None]
    return out, "open"


@thing
def explosion(r, size=1.0, force=0.9, dur=6.0):
    n = int(dur * SR)
    t = T(dur)
    y = 2.0 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.010) * (f > 250))                         # the shock
    y += 2.6 * paint(r, n, lambda u, f: np.exp(-u * dur / (0.30 * size) * (0.35 + (f / 700) ** 0.7)) * (bump(f, 160 / size, 1.6) + 0.9 * bump(f, 620 / size, 1.6)))
    f = (26 + 95 * np.exp(-t / 0.08)) / size ** 0.4
    y += 0.8 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.5 * size)) * np.minimum(1, t / 0.004)
    for at, g in ((0.07, 0.7), (0.19, 0.5), (0.42, 0.35)):       # fuel keeps catching: the blast is never one blow
        k = n - int(at * SR)
        put(y, paint(r, k, lambda u, f: np.exp(-u * k / SR / (0.16 * size) * (0.5 + f / 900)) * bump(f, 260 / size, 1.7)), at * r.uniform(0.8, 1.2), 2.2 * g)
    y = np.tanh(y * (1.5 + 1.6 * force))
    z = wide(r, y, 0.4)
    for e in (0, 1):                                             # fire and dust rolling outwards, each side its own
        z[:, e] += 0.55 * paint(r, n, lambda u, f: np.minimum(1, u * dur / 0.25) * np.exp(-u * dur / (1.5 * size) * (0.45 + f / 1100)) * bump(f, 230, 1.6)) * (1 + 0.7 * drift(r, n, 0.11))
        z[:, e] += 0.05 * paint(r, n, lambda u, f: np.minimum(1, u * dur / 0.5) * np.exp(-u * dur / 1.3) * bump(f, 5200, 1.0)) * (1 + 0.8 * drift(r, n, 0.04))
    for _ in range(int(120 * size)):                             # what it threw up comes back down: dull thuds and gravel, not bells
        at = 0.45 + r.gamma(2.4, 0.42)
        big = r.random() ** 5
        if at < dur - 0.6:
            m = int((0.05 + 0.13 * big) * SR)
            x = sosfilt(butter(1, [180 + 1500 * (1 - big) * r.random(), 900 + 5200 * (1 - big)], "band", fs=SR, output="sos"), r.normal(0, 1, m)) * np.exp(-np.arange(m) / SR / (0.006 + 0.022 * big))
            a = r.uniform(0.05, 0.95)
            for e, g in ((0, 1 - a), (1, a)):
                put(z[:, e], x, at, (0.08 + 0.38 * big) * g)
    z *= (np.cos(np.clip((t - 0.5 * dur) / (0.5 * dur), 0, 1) * np.pi / 2) ** 2)[:, None]
    return z, "open"


@thing
def glass(r, size=1.0, force=0.85, dur=3.2):
    n = int(dur * SR)
    z = np.zeros((n, 2))
    t = T(dur)
    for e in (0, 1):
        z[:, e] += 2.6 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.006) * (f > 700)) + 1.3 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.055) * (f > 2400) * (1 + (f > 6000)))
        z[:, e] += 0.9 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.02) * bump(f, 330 / size, 1.0))   # the frame takes the blow
    def bit(s, g):                                               # one shard: many tiny modes, gone in a moment
        d = 0.05 + 0.2 * s ** 0.5
        q = T(d)
        f = r.uniform(1900, 5200) / (0.4 + s) * np.array([1, 1.47, 1.93, 2.61, 3.38, 4.2]) * r.uniform(0.94, 1.06, 6)
        x = sum(r.uniform(0.2, 1) * np.exp(-q / (0.055 * (0.3 + s) / (1 + h / 7000))) * np.sin(2 * np.pi * h * q + r.uniform(0, 6)) for h in f if h < 20000)
        x[:60] += r.normal(0, 1.2, 60) * np.linspace(1, 0, 60)
        return x * g
    for i in range(int(150 * size)):
        s = r.uniform(0.02, 0.5) ** 1.4
        t0 = abs(r.normal(0, 0.05)) if i % 3 == 0 else r.gamma(2.6, 0.17)
        a = r.uniform(0.03, 0.97)
        for at, x, g in fall(r, lambda g: bit(s, 0.4 + 0.6 * g), r.uniform(0.15, 1.2), r.uniform(0.25, 0.42), 5):
            if t0 + at < dur - 0.3:
                for e, q in ((0, np.cos(a * np.pi / 2)), (1, np.sin(a * np.pi / 2))):
                    put(z[:, e], x, t0 + at, 0.27 * g * q * r.uniform(0.3, 1.2) * (0.5 + s))
    return z, "room"


def _motor(r, n, rev, cyl=4, rough=0.25):
    """Every burst in every cylinder, each a little different, blown through a pipe."""
    p = np.cumsum(rev / 60 * cyl / 2) / SR
    k = np.flatnonzero(np.diff(np.floor(p)) > 0)
    x = np.zeros(n)
    own = 1 + rough * r.normal(0, 1, cyl)
    x[k] = own[np.arange(len(k)) % cyl] * (1 + 0.12 * r.normal(0, 1, len(k)))
    t = T(0.05)
    burst = np.exp(-t / 0.0035) - 0.75 * np.exp(-t / 0.009) + 0.25 * np.exp(-t / 0.002) * r.normal(0, 1, len(t))
    y = fftconvolve(x, burst)[:n]
    for d, g in ((0.0091, 0.55), (0.0053, 0.35)):                # pipe and box
        m = int(d * SR)
        y = lfilter([1], np.r_[1, np.zeros(m - 1), g], y)
    lo = sosfilt(butter(2, [38, 420], "band", fs=SR, output="sos"), y)
    hi = sosfilt(butter(2, [420, 2600], "band", fs=SR, output="sos"), y)
    y = lo / (lo.std() + 1e-9) + 0.4 * hi / (hi.std() + 1e-9)
    return y


@thing
def car(r, size=1.0, force=0.6, dur=5.0, rev=None, horn=None):
    n = int(dur * SR)
    e = curve(rev if rev is not None else [[0, 2100], [dur * 0.5, 2700], [dur, 2300]], n, dur) / size ** 0.5 * (1 + 0.004 * drift(r, n, 0.08))
    road = paint(r, n, lambda u, f: bump(f, 850, 1.3) + 0.6 * bump(f, 190, 0.9)) * (1 + 0.12 * drift(r, n, 0.1))
    y = _motor(r, n, e) * (0.35 + 0.65 * force) + 1.15 * road / road.std()
    if horn:
        for a, d in horn:
            m = int(d * SR)
            t = np.arange(m) / SR
            h = np.tanh(2.5 * sum(np.sin(2 * np.pi * q * k * t) / k for q in (415, 523) for k in range(1, 8))) * np.minimum(1, np.minimum(t, d - t) / 0.012)
            put(y, h, a, 3.2)
    return np.tanh(y * 0.35), "street"


@thing
def motorbike(r, size=1.0, force=0.8, dur=4.0, rev=None):
    n = int(dur * SR)
    e = curve(rev if rev is not None else [[0, 2500], [dur * 0.4, 6200], [dur * 0.45, 4300], [dur, 7600]], n, dur) / size
    return np.tanh(0.8 * _motor(r, n, e, 2, 0.35)), "street"


@thing
def jet(r, size=1.0, force=0.9, dur=6.0):
    n = int(dur * SR)
    y = paint(r, n, lambda u, f: bump(f, 420 / size, 1.9)) * (1 + 0.35 * drift(r, n, 0.03))
    t = T(dur)
    w = sum(np.sin(2 * np.pi * f * t * (1 + 0.001 * np.sin(2 * np.pi * 0.7 * t))) for f in (2900 / size, 3420 / size))
    return np.tanh(2.2 * y / y.std() * 0.5 + 0.12 * w), "open"


@thing
def helicopter(r, size=1.0, force=0.8, dur=5.0):
    n = int(dur * SR)
    rate = 11.5 / size ** 0.5
    p = (np.arange(n) / SR * rate) % 1
    slap = np.exp(-p / 0.09) * np.minimum(1, p / 0.01)
    y = paint(r, n, lambda u, f: bump(f, 95, 1.0)) * 4 * slap + paint(r, n, lambda u, f: bump(f, 900, 1.2)) * (0.3 + slap)
    t = T(dur)
    return np.tanh(1.8 * y / y.std() * 0.5 + 0.08 * np.sin(2 * np.pi * 640 * t) + 0.05 * np.sin(2 * np.pi * 1930 * t)), "open"


@thing
def whoosh(r, size=1.0, force=0.8, dur=0.7, speed=None):
    """Air cut by something. speed: the thing's own speed curve from the picture; the pitch and force of the air follow it."""
    n = int(dur * SR)
    v = curve(speed, n, dur) if speed is not None else np.exp(-((np.linspace(0, 1, n) - 0.55) / np.where(np.linspace(0, 1, n) < 0.55, 0.2, 0.13)) ** 2)
    v = gaussian_filter1d(np.abs(v) / (np.abs(v).max() + 1e-9), 0.008 * SR)
    q = lambda u: np.interp(u, np.linspace(0, 1, n), v)
    y = paint(r, n, lambda u, f: q(u) ** 2.4 * (bump(f, (180 + 2600 * force * q(u)) / size, 0.75) + 0.3 * bump(f, 90 + 260 * q(u), 0.8)), 56)
    y += 0.5 * paint(r, n, lambda u, f: q(u) ** 4 * bump(f, 7000, 0.8))
    return wide(r, y, 0.25), "dry"


@thing
def sword(r, size=1.0, force=0.8, dur=1.8, clash=True):
    n = int(dur * SR)
    m = np.array([1, 2.76, 5.4, 8.93, 13.34, 18.6]) * 560 / size
    t = T(dur)
    y = np.zeros(n)
    if clash:
        for d in (0, 0.003, 0.0105):
            x = sum(np.sin(2 * np.pi * f * k * t * (1 - 0.0006 * np.exp(-t / 0.05)) + r.uniform(0, 6)) * np.exp(-t / (r.uniform(0.25, 0.6) / (1 + i * 0.4))) * r.uniform(0.3, 1) / (1 + 0.3 * i)
                    for i, f in enumerate(np.r_[m, m * 1.31, m * 0.77]) for k in (1, r.uniform(1.004, 1.02)) if f < 19000)
            put(y, x, d, r.uniform(0.5, 1))
        y += 7 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.010) * (f > 1500))
        y += 2.2 * paint(r, n, lambda u, f: np.interp(u * dur, [0, 0.03, 0.05, 0.2, 0.3], [0, 0, 1, 0.5, 0]) * bump(f, 4200 + 3000 * u * dur / 0.3, 0.7)) * (1 + 0.8 * drift(r, n, 0.004))   # edge slides along edge
    else:                                                        # drawn from its sheath: the edge scrapes, then sings
        a = np.interp(t, [0, 0.08, 0.42, 0.5], [0, 1, 1, 0])
        y += 4 * paint(r, n, lambda u, f: np.interp(u * dur, t[::200], a[::200]) * bump(f, 2500 + 5000 * np.minimum(1, u * dur / 0.45), 0.6)) * (1 + 0.5 * drift(r, n, 0.006))
        y += sum(np.sin(2 * np.pi * f * t) * np.exp(-np.maximum(t - 0.42, 0) / 0.5) * np.minimum(1, t / 0.45) ** 3 / (1 + i) for i, f in enumerate(m[1:5]))
    return wide(r, y, 0.3), "hall"


@thing
def punch(r, size=1.0, force=0.9, dur=0.6):
    n = int(dur * SR)
    t = T(dur)
    y = 1.7 * np.sin(2 * np.pi * np.cumsum(48 + 130 * np.exp(-t / 0.018)) / SR) * np.exp(-t / 0.075)
    y += 3.6 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.02) * bump(f, 1100, 1.4)) + 2.0 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.05) * bump(f, 260, 1.0))
    for _ in range(9):
        put(y, struck(r, "stone", 0.35, 0.5, 0.05), abs(r.normal(0.012, 0.01)), 0.25)
    return np.tanh(2.4 * y), "room"


GROUND = {"wood": ("wood", 0.7, 0), "tile": ("stone", 0.45, 0), "stone": ("stone", 0.8, 60), "gravel": (None, 0, 320), "snow": (None, 0, 900), "grass": (None, 0, 420), "metal": ("metal", 0.9, 0), "water": (None, 0, 0)}


@thing
def walk(r, size=1.0, force=0.6, ground="tile", times=None, dur=3.0, pace=0.55):
    times = times if times is not None else list(np.arange(0.05, dur - 0.3, pace) * 1.0)
    dur = max(dur, max(times) + 0.6)
    z = np.zeros((int(dur * SR), 2))
    mat, ms, grains = GROUND[ground]
    for i, at in enumerate(times):
        f, lr = force * r.uniform(0.85, 1.05), 0.5 + (0.09 if i % 2 else -0.09)
        x = np.zeros(int(0.5 * SR))
        for lag, g, mid in ((0, 1.0, 120), (0.09 / (0.6 + force), 0.6, 300)):                        # heel, then sole
            put(x, paint(r, int(0.16 * SR), lambda u, q: np.exp(-u * 0.16 / 0.014) * bump(q, mid / size, 1.0)), lag, 1.6 * g)
            if mat:
                put(x, struck(r, mat, ms * size, 0.35 + 0.4 * f, 0.3), lag, 0.45 * g)
        if ground == "water":
            put(x, _bubbles(r, 0.45, 140), 0.01, 0.8); put(x, paint(r, int(0.3 * SR), lambda u, q: np.exp(-u * 5) * bump(q, 2600, 1.2)), 0.0, 0.8)
        elif grains:                                              # pressed grains give way one after another
            m = r.poisson(grains * 0.28)
            tt = np.abs(np.r_[r.normal(0.03, 0.025, m // 2), r.normal(0.14, 0.04, m - m // 2)])
            c, w, lo = {"gravel": (2100, 0.0016, 0.5), "snow": (900, 0.0022, 0.25), "grass": (4200, 0.0009, 0.2), "stone": (3000, 0.001, 0.1)}[ground]
            for q in tt:
                tq = T(0.012)
                fq = c * 2 ** r.normal(0, 0.55)
                put(x, np.exp(-tq / w) * np.sin(2 * np.pi * fq * tq + r.uniform(0, 6)), q, lo * r.pareto(2.6) ** 0.7)
        for e, g in ((0, 1 - lr), (1, lr)):
            put(z[:, e], x * f, at, 2 * g)
    return z, {"tile": "hall", "wood": "room", "metal": "hall"}.get(ground, "street")


def _bubbles(r, d, rate, lo=350, hi=3800):
    """Water is made of bubbles: each sings the note of its size, rising as it nears the surface."""
    n = int(d * SR)
    y = np.zeros(n)
    for _ in range(r.poisson(rate * d)):
        f = np.exp(r.uniform(np.log(lo), np.log(hi)))
        tau = 0.13 * (300 / f) ** 0.75 + 0.003
        t = T(min(6 * tau, 0.25))
        put(y, np.sin(2 * np.pi * f * t * (1 + r.uniform(0, 0.4) * t / tau * 0.12)) * np.exp(-t / tau) * np.minimum(1, t / 0.0006), r.uniform(0, max(d - 0.05, 0.01)), (400 / f) ** 0.4 * r.uniform(0.1, 1) ** 2)
    return y


@thing
def water(r, size=1.0, force=0.6, dur=3.0, how="stream"):
    n = int(dur * SR)
    if how == "drip":
        z = np.zeros((n, 2))
        at = 0.05
        while at < dur - 0.4:
            f, t, a = r.uniform(500, 1100) / size, T(0.3), r.uniform(0.2, 0.8)
            x = np.sin(2 * np.pi * np.cumsum(f * (1 + 0.7 * t / 0.1 * (t < 0.1))) / SR) * np.exp(-t / 0.035) * np.minimum(1, t / 0.001)
            for e, g in ((0, 1 - a), (1, a)):
                put(z[:, e], x, at, 2 * g)
            at += r.uniform(0.35, 0.8)
        return z, "cave"
    if how == "splash":
        y = paint(r, n, lambda u, f: np.exp(-u * dur / 0.22) * bump(f, 1500 / size, 1.7)) * 2.4 + 1.8 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.06) * bump(f, 190 / size, 1))
        b = np.stack([_bubbles(r, dur, 260, 250 / size, 3000) * np.exp(-T(dur) / 0.5) for _ in (0, 1)], 1)
        return wide(r, y) + 1.6 * b, "open"
    b = np.stack([_bubbles(r, dur, 330 * (0.4 + force), 300 / size, 4200) for _ in (0, 1)], 1)
    return b + 0.35 * wide(r, paint(r, n, lambda u, f: bump(f, 2300, 1.5))) * (1 + 0.2 * drift(r, n, 0.3))[:, None], "open"


@thing
def rain(r, size=1.0, force=0.6, dur=6.0, on="street"):
    n = int(dur * SR)
    z = np.zeros((n, 2))
    f0, ring, body = {"street": (3000, 0.0012, 0.3), "window": (1900, 0.004, 0.55), "umbrella": (420, 0.006, 1.2), "roof": (900, 0.011, 0.9), "leaves": (3600, 0.0018, 0.35)}[on]
    for e in (0, 1):                                             # near drops one by one, different in each ear
        for k in range(5):
            f = f0 * 2 ** r.normal(0, 0.5)
            t = T(max(0.012, 7 * ring))
            z[:, e] += body * sfx.drops(r, n, 60 * (0.3 + force), [np.exp(-t / ring) * np.sin(2 * np.pi * f * t) * np.minimum(1, t / 0.0003)], 2.4)
        z[:, e] += 0.5 * paint(r, n, lambda u, f: bump(f, 4200, 1.5) + 0.45 * bump(f, 700, 1.4)) * (0.5 + force)
    if on == "street":
        z += 0.5 * np.stack([_bubbles(r, dur, 55 * force, 700, 3800) for _ in (0, 1)], 1)
    return z * (1 + 0.14 * drift(r, n, 1.2))[:, None], "dry"


@thing
def door(r, size=1.0, force=0.6, how="open", dur=2.4):
    n = int(dur * SR)
    y = np.zeros(n)
    if how == "slam":
        put(y, whoosh(r, 1.6, 0.4, 0.22)[0].mean(1), 0, 0.6)
        put(y, struck(r, "box", 1.5 * size, 1.0, 0.7), 0.2, 2.2); put(y, struck(r, "wood", 1.1 * size, 0.9, 0.5), 0.2, 1.1)
        put(y, paint(r, int(0.5 * SR), lambda u, f: np.exp(-u * 9) * bump(f, 110, 1.1)), 0.2, 2.5)
        for k in range(7):
            put(y, struck(r, "metal", 0.12, 0.5, 0.08), 0.21 + 0.022 * k * r.uniform(0.8, 1.3), 0.22 * 0.7 ** k)
        return np.tanh(y), "hall"
    if how == "knock":
        for i, a in enumerate((0.02, 0.24, 0.45)):
            put(y, struck(r, "box", 0.75 * size, 0.55 + 0.3 * force, 0.3), a * r.uniform(0.97, 1.03), 1.2); put(y, struck(r, "wood", 0.55 * size, 0.5 + 0.4 * force, 0.25), a, 0.8)
        return y, "hall"
    for at, g, z in ((0.0, 0.5, 0.16), (0.055, 0.35, 0.1), (0.12, 0.8, 0.2)):                        # the latch
        put(y, struck(r, "metal", z, 0.5, 0.05), at, g); put(y, struck(r, "wood", 0.4, 0.5, 0.1), at, 0.6 * g)
    # the hinge: rust sticks and slips. Its rate IS the note we hear, so the note slides, cracks and jumps as the door moves
    u = np.linspace(0, 1, n)
    move = np.interp(u, [0, 0.13, 0.2, 0.42, 0.5, 0.56, 0.8, 0.93, 1], [0, 0, 0.5, 1, 0.35, 0.75, 1, 0.25, 0])
    rate = 330 / size * 2 ** (1.35 * (move - 0.6) + 0.35 * drift(r, n, 0.16) + 0.1 * drift(r, n, 0.03)) * np.where(drift(r, n, 0.13) > 0.35, 0.5, 1)
    k = np.flatnonzero(np.diff(np.floor(np.cumsum(rate) / SR)) > 0)
    x = np.zeros(n)
    x[k] = r.uniform(0.3, 1, len(k)) * np.interp(u[k], [0, 0.14, 0.2, 0.88, 0.96], [0, 0, 1, 0.8, 0]) * (0.35 + 0.65 * np.clip(0.5 + drift(r, n, 0.07)[k], 0, 1))
    x[np.minimum(k + r.integers(0, 40, len(k)), n - 1)] += 0.3 * x[k]
    t = T(0.03)
    h = sum(a * np.sin(2 * np.pi * f / size ** 0.5 * t + p) * np.exp(-t / d) for a, f, d, p in ((0.6, 480, 0.004, 0), (1, 1150, 0.0022, 1), (0.9, 2100, 0.0014, 2), (0.5, 3300, 0.0009, 3)))
    y += 1.1 * fftconvolve(x, h)[:n] + 0.05 * paint(r, n, lambda v, f: np.interp(v, u[::400], move[::400]) * bump(f, 1500, 1.2))
    return y, "hall"


@thing
def night(r, size=1.0, force=0.5, dur=8.0):
    """A still night: air, and crickets each with its own beat and place."""
    n = int(dur * SR)
    z = np.stack([0.5 * paint(r, n, lambda u, f: bump(f, 240, 1.2)) for _ in (0, 1)], 1)
    t = T(dur)
    for _ in range(7):
        f, rate, a, g = r.uniform(3900, 5300), r.uniform(1.3, 2.4), r.uniform(0.05, 0.95), r.uniform(0.02, 0.16)
        chirp = (np.sin(np.pi * np.clip(((t * rate + r.uniform()) % 1) / 0.28, 0, 1)) ** 0.7) * (0.5 + 0.5 * np.sin(2 * np.pi * 42 * t)) ** 2
        x = np.sin(2 * np.pi * f * t) * chirp * g
        z += np.stack([x * (1 - a), x * a], 1) * 2
    return z, "open"


@thing
def city(r, size=1.0, force=0.5, dur=8.0):
    n = int(dur * SR)
    z = np.stack([paint(r, n, lambda u, f: bump(f, 130, 1.4) + 0.25 * bump(f, 900, 1.2)) * (1 + 0.3 * drift(r, n, 1.5)) for _ in (0, 1)], 1)
    for _ in range(max(1, int(dur / 3.2))):
        a, s = r.uniform(0, dur - 1.5), r.choice([-1, 1])
        d = min(5.0, dur - a)
        x = car(r, r.uniform(0.8, 1.4), 0.4, d, horn=[(r.uniform(0.5, max(0.6, d - 1)), r.uniform(0.12, 0.4))] if r.random() < 0.55 else None)[0]
        q = place(x, [[0, -60 * s, 26], [d, 60 * s, 26]])
        i = int(a * SR)
        m = min(len(q), n - i)
        z[i: i + m] += q[:m] * 2.2
    return z, "street"


@thing
def braam(r, size=1.0, force=0.9, dur=3.5):
    """The great cinema horn: a pile of brass, bent and overdriven."""
    t = T(dur)
    n = len(t)
    e = np.minimum(1, t / 0.03) * np.exp(-np.maximum(t - 0.5, 0) / (dur * 0.28))
    z = np.zeros((n, 2))
    for m in (0, 7, 12, 0.08, -0.07, 12.1, -12):
        f = 55 / size * 2 ** (m / 12) * (1 - 0.03 * np.exp(-t / 0.05))
        p = 2 * np.pi * np.cumsum(f) / SR
        b = 3 + 16 * e
        x = sum(np.sin(k * p + r.uniform(0, 6)) / k * 1 / (1 + (k / b) ** 4) for k in range(1, 28))
        a = r.uniform(0.2, 0.8)
        z += np.stack([x * (1 - a), x * a], 1)
    z = np.tanh(z * e[:, None] * (0.7 + force))
    s = np.sin(2 * np.pi * 27.5 * t) * e
    return z + 0.5 * s[:, None] + 0.35 * wide(r, paint(r, n, lambda u, f: np.exp(-u * dur / 0.15) * bump(f, 1200, 1.5))), "hall"


@thing
def swell(r, size=1.0, force=0.8, dur=2.5):
    """Backwards swell that sucks you into the cut, and stops dead."""
    n = int(dur * SR)
    z = reverb(r, dur, 0.9)[::-1][:n] * 9
    t, u = T(dur), np.linspace(0, 1, n)
    for m in (0, 7, 12, 19):
        x = np.sin(2 * np.pi * np.cumsum(110 / size * 2 ** ((m + 5 * u ** 3) / 12)) / SR) * u ** 3 * 0.12
        z += np.stack([x, np.roll(x, 300)], 1)
    z *= np.minimum(1, (dur - t) / 0.006)[:, None]
    return z, "cut"


@thing
def tension(r, size=1.0, force=0.6, dur=8.0):
    """Unease: strings that rub against each other and never settle."""
    n = int(dur * SR)
    t, z = T(dur), np.zeros((n, 2))
    for f in (55, 58.3, 110, 116.5, 233, 247, 466):
        q = f / size * (1 + 0.004 * drift(r, n, 0.5)) * 2 ** (1.0 * force * t / dur / 12)
        p = 2 * np.pi * np.cumsum(q) / SR
        x = sum(np.sin(k * p) / k ** 1.3 for k in range(1, 9)) * (0.6 + 0.4 * drift(r, n, 0.8)) * (1 + 0.25 * drift(r, n, 0.025)) / (1 + f / 160)
        a = r.uniform(0.1, 0.9)
        z += np.stack([x * (1 - a), x * a], 1)
    return z * np.minimum(1, t / (dur * 0.3))[:, None], "hall"


@thing
def magic(r, size=1.0, force=0.7, dur=2.4):
    n = int(dur * SR)
    z = np.zeros((n, 2))
    sc = np.array([0, 2, 4, 7, 9, 11, 12, 14, 16, 19, 21, 24])
    for i in range(80):
        u = r.beta(1.4, 2.2)
        f = 1046 / size * 2 ** (sc[min(11, int(u * 9 + r.integers(0, 3)))] / 12)
        t = T(0.7)
        x = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t / 0.05)) * np.exp(-t / 0.16) * np.minimum(1, t / 0.003)
        a = r.uniform()
        for e, g in ((0, 1 - a), (1, a)):
            put(z[:, e], x, u * (dur - 0.75), 0.25 * g * r.uniform(0.2, 1))
    z += 0.3 * wide(r, paint(r, n, lambda u, f: np.sin(np.pi * np.clip(u, 0, 1)) ** 2 * bump(f, 3000 * 2 ** (1.6 * u), 0.5)))
    return z, "hall"


@thing
def power(r, size=1.0, force=0.8, dur=1.8, down=False):
    """A machine waking up (or dying)."""
    t = T(dur)
    u = np.linspace(0, 1, len(t))
    u = 1 - u if down else u
    f = 45 / size * 2 ** (4.2 * u ** 1.6)
    p = 2 * np.pi * np.cumsum(f) / SR
    y = np.tanh(1.5 * sum(np.sin(k * p + 0.6 * np.sin(p * 0.5)) / k for k in range(1, 10))) * (0.25 + 0.75 * u) + 0.3 * paint(r, len(t), lambda v, q: bump(q, 400 + 3500 * (1 - v if down else v), 0.7))
    return wide(r, y * np.minimum(1, np.minimum(T(dur), dur - T(dur)) / 0.02), 0.3), "hall"


@thing
def glitch(r, size=1.0, force=0.8, dur=0.7):
    n = int(dur * SR)
    z, i = np.zeros((n, 2)), 0
    while i < n - 200:
        m = int(r.choice([0.012, 0.025, 0.04, 0.07]) * SR)
        t = np.arange(m) / SR
        k = r.integers(0, 4)
        x = [np.sign(np.sin(2 * np.pi * r.uniform(80, 2400) * t)), r.normal(0, 0.6, m).round(), np.sin(2 * np.pi * r.uniform(200, 5000) * t * (1 + 9 * t)), np.zeros(m)][k]
        x = np.repeat(x[:: 6], 6)[:m]
        m = min(len(x), n - i)
        z[i: i + m, r.integers(0, 2)] += x[:m] * 0.7
        z[i: i + m] += x[:m, None] * 0.35
        i += m
    return z, "dry"


@thing
def tick(r, size=1.0, force=0.6, dur=5.0, rate=1.0):
    y = np.zeros(int(dur * SR))
    for i in range(int(dur * rate * 2)):
        put(y, struck(r, "plastic" if i % 2 else "metal", 0.13 * size if i % 2 else 0.17 * size, 0.6, 0.06), 0.02 + i / rate / 2, 1 if i % 2 else 0.7)
    return y, "room"


def _layers(r, L):
    """A sound described from scratch: layers of noise, tone or hits with drawn curves."""
    n = int(max(q.get("at", 0) + q["dur"] for q in L) * SR)
    z = np.zeros((n, 2))
    for q in L:
        m = int(q["dur"] * SR)
        a, f = curve(q.get("amp", 1), m, 0), curve(q.get("f", 800), m, 0)
        if q["kind"] == "noise":
            w = q.get("width", 0.7)
            g = lambda u, h: np.interp(u, np.linspace(0, 1, m), a) * bump(h, np.interp(u, np.linspace(0, 1, m), f), w)
            x = paint(r, m, g, 56) * 3
        elif q["kind"] == "tone":
            p = 2 * np.pi * np.cumsum(f) / SR
            b = q.get("bright", 0.3)
            x = sum(np.sin(k * p) * b ** (k - 1) for k in range(1, 12)) * a
        else:
            x = np.zeros(m)
            for at in q.get("times", [0]):
                put(x, struck(r, q.get("mat", "wood"), q.get("size", 1.0), q.get("force", 0.8)), at)
            x *= a
        e = np.minimum(1, np.minimum(np.arange(m), np.arange(m)[::-1]) / 90)
        for c in (0, 1):
            put(z[:, c], x * e, q.get("at", 0))
    return z, L[0].get("space", "room")


# ------------------------------------------------------------ living things, crowds and whole places
def _throat(r, f, amp, res, rough=0.0, breath=0.05):
    """An animal's call: folds at pitch f(t), a mouth whose resonances move. res: [(hz curve, width, gain), ...]"""
    n = len(f)
    p = np.cumsum(f * (1 + 0.012 * drift(r, n, 0.01) + rough * drift(r, n, 0.004))) / SR
    x = np.zeros(n)
    for k in range(1, 60):
        if f.min() * k < 14000:
            x += np.sin(2 * np.pi * k * p + 0.4 * k) / k ** 0.9 * (f * k < 15000)
    x = x * (1 + rough * 2 * drift(r, n, 0.006)) + breath * r.normal(0, 6, n)
    y, b = np.zeros(n), 256
    for hz, wd, g in res:
        c = np.broadcast_to(hz, n)
        z, o = np.zeros(2), np.zeros(n)
        for i in range(0, n, b):
            q = min(c[i] / (SR / 2), 0.9)
            w = max(0.004, wd * q)
            s = butter(1, [max(q - w / 2, 0.002), min(q + w / 2, 0.98)], "band", output="sos")
            o[i: i + b], z = sosfilt(s, x[i: i + b], zi=np.zeros((1, 2)) if i == 0 else z)
        y += g * o
    return y * amp


@thing
def dog(r, size=1.0, force=0.8, dur=2.2, times=None):
    y = np.zeros(int(dur * SR))
    for at in times or np.cumsum(r.uniform(0.28, 0.6, int(dur / 0.55))) - 0.25:
        d = r.uniform(0.13, 0.2)
        t = T(d)
        u = t / d
        f = r.uniform(380, 460) / size * np.interp(u, [0, 0.25, 1], [0.75, 1.25, 0.6])
        put(y, _throat(r, f, np.interp(u, [0, 0.08, 0.5, 1], [0, 1, 0.7, 0]), [(620 / size * np.interp(u, [0, .4, 1], [.8, 1.3, .8]), 0.5, 1), (1350 / size, 0.4, 0.9), (2700 / size, 0.4, 0.5)], 0.35, 0.12), max(0, at), r.uniform(0.7, 1))
    return np.tanh(1.5 * y / (np.abs(y).max() + 1e-9)), "street"


@thing
def cat(r, size=1.0, force=0.6, dur=1.1):
    t = T(dur)
    u = t / dur
    f = 540 / size * np.interp(u, [0, 0.2, 0.55, 1], [0.8, 1.15, 1.05, 0.68]) * (1 + 0.01 * np.sin(2 * np.pi * 6 * t))
    o = np.interp(u, [0, 0.12, 0.45, 0.8, 1], [0, 0.4, 1, 0.6, 0.1])
    return _throat(r, f, np.interp(u, [0, 0.1, 0.4, 0.8, 1], [0, 0.45, 1, 0.55, 0]), [(500 + 900 * o, 0.45, 1), (2500 - 900 * u, 0.3, 0.8), (3900, 0.3, 0.35)], 0.05, 0.04), "street"


@thing
def rooster(r, size=1.0, force=0.8, dur=2.3):
    y = np.zeros(int(dur * SR))
    for at, d, a, b, c in ((0.0, 0.2, 480, 640, 560), (0.27, 0.16, 640, 760, 700), (0.48, 0.3, 720, 980, 860), (0.8, 1.2, 900, 1000, 430)):
        t = T(d)
        u = t / d
        put(y, _throat(r, np.interp(u, [0, 0.3, 1], [a, b, c]) / size, np.interp(u, [0, 0.1, 0.7, 1], [0, 1, 0.8, 0]), [(1250, 0.6, 1), (2500, 0.4, 1), (4100, 0.4, 0.5)], 0.18, 0.05), at)
    return y, "open"


@thing
def clap(r, size=1.0, force=0.8, dur=4.0, people=40):
    n = int(dur * SR)
    z = np.zeros((n, 2))
    for _ in range(people):
        pace, f, a, g = r.uniform(0.2, 0.32), r.uniform(700, 2100), r.uniform(0.02, 0.98), r.uniform(0.15, 1) ** 1.5
        d = T(0.04)
        at = r.uniform(0, 0.5)
        while at < dur - 0.1:
            x = sosfilt(butter(1, [f * 0.6, f * 1.7], "band", fs=SR, output="sos"), r.normal(0, 1, len(d))) * np.exp(-d / 0.006)
            for e, q in ((0, 1 - a), (1, a)):
                put(z[:, e], x, at, g * q * r.uniform(0.7, 1))
            at += pace * r.uniform(0.92, 1.08)
    return z, "hall"


_FOLK = {}


def _folk():
    """Voices for a crowd: the Egyptian words our own word memory already holds, never anybody's private talk."""
    if not _FOLK:
        import soundfile as sf
        from pathlib import Path
        from scipy.signal import resample_poly
        P = sorted((Path(__file__).resolve().parent.parent / "data" / "bank").glob("[0-9]*.wav"))[::9]
        Q = sorted((Path(__file__).resolve().parent.parent / "data" / "mouths").glob("SF-*.wav"))
        out = []
        for p in P + Q:
            y, sr = sf.read(p)
            out.append(resample_poly(y, SR // 300, sr // 300) / (np.abs(y).max() + 1e-9))
        _FOLK["v"] = out
    return _FOLK["v"]


@thing
def crowd(r, size=1.0, force=0.5, dur=8.0, people=14):
    """People talking around you, in Egyptian. Each has a place, a pitch and pauses; nobody can be followed for long."""
    V = _folk()
    n = int(dur * SR)
    z = np.zeros((n, 2))
    for i in range(people):
        far = r.uniform(2, 9) / (0.6 + force)
        x, d = r.uniform(-1, 1) * far, r.uniform(0.4, 1) * far
        speed = r.uniform(0.86, 1.2)
        line, at = np.zeros(n), -r.uniform(0, 3)
        while at < dur:
            v = V[r.integers(len(V))]
            a = r.integers(0, max(1, len(v) - 3 * SR))
            v = v[a: a + int(r.uniform(1.2, 3.0) * SR)]
            v = np.interp(np.arange(0, len(v) - 1, speed), np.arange(len(v)), v)
            v = v * np.minimum(1, np.minimum(np.arange(len(v)), np.arange(len(v))[::-1]) / 2500)
            k = max(0, int(-at * SR))
            if k < len(v):
                put(line, v[k:], max(at, 0), r.uniform(0.6, 1))
            at += len(v) / SR + r.exponential(1.1)
        z += place(line, [x, d])[:n]
    return z, "hall"


PLACES = {
    "cafe": [("crowd", 0.55, dict(people=13)), ("crowd", 0.2, dict(people=16, force=0.1)), ("~clink", 0.35, {}), ("~dice", 0.4, {}), ("~shisha", 0.3, {}), ("city", 0.18, {})],
    "street": [("city", 0.8, {}), ("crowd", 0.16, dict(people=9, force=0.2)), ("~bike", 0.5, {}), ("~horn", 0.35, {})],
    "nile": [("water", 0.3, dict(force=0.25, size=1.6)), ("wind", 0.3, {}), ("city", 0.1, {}), ("~ship", 0.3, {})],
    "village": [("wind", 0.18, {}), ("bird", 0.25, {}), ("~rooster", 0.4, {}), ("~dog", 0.25, {}), ("night", 0.05, {})],
    "alley": [("night", 0.12, {}), ("~cat", 0.3, {}), ("~dog", 0.2, {}), ("city", 0.12, {}), ("wind", 0.12, {})],
    "party": [("crowd", 0.75, dict(people=20, force=0.8)), ("clap", 0.35, dict(people=26)), ("~clink", 0.2, {})],
}


@thing
def place_(r, size=1.0, force=0.5, dur=10.0, where="cafe"):
    """A whole Egyptian place from one word."""
    n = int(dur * SR)
    z = np.zeros((n, 2))
    side = lambda: r.uniform(-7, 7)
    for name, g, k in PLACES[where]:
        if name[0] != "~":
            b = sound(name, dur=dur, seed=int(r.integers(1e6)), **k) if name in W else sfx.make(name, dur=dur, seed=int(r.integers(1e6)))
            z[: min(n, len(b))] += b[:n] * g
            continue
        gap = {"~clink": 1.3, "~dice": 2.4, "~shisha": 3.2, "~bike": 6, "~horn": 3.5, "~ship": 9, "~rooster": 6, "~dog": 5, "~cat": 6}[name]
        at = r.uniform(0.2, gap)
        while at < dur - 0.4:
            if name == "~clink":                                 # spoon in a tea glass, glass on a tray
                x = np.zeros(int(1.2 * SR))
                for j in range(r.integers(1, 6)):
                    put(x, struck(r, "glass", r.uniform(0.32, 0.5), 0.35, 0.16), j * r.uniform(0.11, 0.17), r.uniform(0.3, 1))
            elif name == "~dice":                                # backgammon: dice roll, then the piece is slammed
                x = np.zeros(int(1.6 * SR))
                for a, b, q in fall(r, lambda q: struck(r, "plastic", 0.16, 0.5 * q + 0.2, 0.06), 0.12, 0.7, 9) + fall(r, lambda q: struck(r, "plastic", 0.17, 0.5 * q + 0.2, 0.06), 0.1, 0.72, 9):
                    put(x, b, a, 0.5)
                put(x, struck(r, "wood", 0.4, 0.95, 0.25), 1.05, 1.0)
            elif name == "~shisha":
                d = r.uniform(0.9, 1.6)
                x = _bubbles(r, d, 60, 160, 620) * np.sin(np.linspace(0, np.pi, int(d * SR))) ** 0.6 * 0.8
            elif name == "~horn":
                d = r.choice([0.12, 0.2, 0.5])
                t = T(d)
                x = np.tanh(2 * sum(np.sin(2 * np.pi * q * k * t) / k for q in r.choice([370, 415, 466, 523], 2, replace=False) for k in range(1, 7))) * np.minimum(1, np.minimum(t, d - t) / 0.012)
                x = np.concatenate([x, np.zeros(int(0.07 * SR)), x]) if r.random() < 0.5 else x
            elif name == "~ship":
                t = T(2.2)
                x = np.tanh(1.5 * sum(np.sin(2 * np.pi * q * k * t) / k for q in (110, 139) for k in range(1, 9))) * np.sin(np.pi * t / 2.2) ** 0.4
            elif name == "~bike":
                m = place(motorbike(r, r.uniform(0.6, 1.0), 0.6, 4.5)[0], [[0, -60, 7], [2, 0, 6], [4.5, 75, 7]][:: 1])
                e = np.sin(np.linspace(0, np.pi, len(m))) ** 0.5
                i = int(at * SR); q = min(len(m), n - i)
                z[i: i + q] += (m * e[:, None])[:q] * g * 1.6
                at += gap * r.uniform(0.7, 1.6)
                continue
            else:
                x = W[name[1:]](r)[0]
            i = int(at * SR)
            m = place(x / (np.abs(x).max() + 1e-9), [side(), r.uniform(2.5, 9 if name != "~dog" else 25)])
            q = min(len(m), n - i)
            z[i: i + q] += m[:q] * g
            at += gap * r.uniform(0.5, 1.6)
    return z, {"cafe": "room", "party": "hall", "nile": "dry", "village": "dry"}.get(where, "street")


W["place"] = W.pop("place_")
LASTS = {"car", "motorbike", "helicopter", "water", "rain", "night", "city", "crowd", "clap", "place", "tension"}


# ------------------------------------------------------------ the two calls
def names():
    return sorted({*W, *sfx.FX})


def sound(name, path=None, pan=0.0, far=0.0, gain=1.0, seed=0, space_=None, **k):
    """Any sound as stereo. path makes it move; otherwise pan (-1..1) and far (0..1) put it somewhere."""
    where = k.pop("space", space_)
    label = name if isinstance(name, str) else "layers"
    r = np.random.default_rng([seed, *label.encode()])
    if label != "layers" and name not in W:
        return sfx.make(name, pan=pan, far=far, gain=gain, seed=seed, **k)
    y, home = _layers(r, name) if label == "layers" else W[name](r, **k)
    a = np.arange(len(y)) / max(1, len(y) - 1)
    if label in LASTS:                                            # goes on in the world after we stop listening: comes and leaves softly
        e = np.clip(np.minimum(a * len(y) / SR / 0.5, (1 - a) * len(y) / SR / 0.9), 0, 1)
        e = np.sin(e * np.pi / 2) ** 2
    else:
        e = 1 - np.clip((a - 0.72) / 0.28, 0, 1) ** 2 * (0 if home == "cut" or label in ("walk", "typing", "tick", "jet", "place") else 1)
    y = y * (e if y.ndim == 1 else e[:, None])
    where = where or home
    if path is not None:
        m = y if y.ndim == 1 else y.mean(1)
        y = place(m / (np.abs(m).max() + 1e-9), path)
        top = 1.0
    else:
        y = wide(r, y, 0.16) if y.ndim == 1 else y
        if far:
            y = np.stack([sfx.dull(y[:, e], far) for e in (0, 1)], 1)
        a = np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)]) * 2 ** 0.5
        y = y * a
        top = None
    if where not in ("cut",):
        y = space(r, y, where, None if not far else min(0.7, SPACE[where][1] + 0.4 * far))
    y = y - y.mean(0)
    q = int(0.03 * SR)
    y[:32] *= np.linspace(0, 1, 32)[:, None]
    y[-q:] *= np.linspace(1, 0, q)[:, None]
    y /= (np.abs(y).max() + 1e-9) if top is None else max(np.abs(y).max(), 1e-9)
    if top is None:                                              # equal loudness, not equal peaks: a sharp sound is not a weak sound
        k = int(0.3 * SR)
        e = np.sqrt(np.convolve((y[::8] ** 2).mean(1), np.ones(k // 8) / (k // 8), "same").clip(0).max())
        y = y * np.clip(0.2 / (e + 1e-9), 0.7, 2.6)
        y = np.where(np.abs(y) > 0.7, np.sign(y) * (0.7 + 0.3 * np.tanh((np.abs(y) - 0.7) / 0.3)), y)
    return y * 0.8 * gain * (1 - 0.6 * far)


def mix(items, duck=0.4, loud=0.9):
    """items: dict(at=, fx=name, ...) or dict(at=, voice=mono or stereo 44.1 kHz array, gain=, path=). Beds step back while someone talks."""
    bed, talk = [], []
    for q in items:
        q = dict(q)
        i = int(q.pop("at", 0) * SR)
        if "voice" in q:
            v, g = q["voice"], q.get("gain", 1.0)
            v = place(v, q["path"]) if q.get("path") is not None else (np.stack([v, v], 1) if v.ndim == 1 else v)
            talk.append((i, v * g))
        else:
            bed.append((i, sound(q.pop("fx"), **q)))
    n = max(i + len(x) for i, x in bed + talk)
    y, v = np.zeros((n, 2)), np.zeros((n, 2))
    for i, x in bed:
        y[i: i + len(x)] += x
    for i, x in talk:
        v[i: i + len(x)] += x
    if talk:
        e = np.sqrt(np.convolve((v[::64] ** 2).sum(1), np.ones(180) / 180, "same").clip(0))
        e = gaussian_filter1d(np.clip(e / (np.percentile(e[e > 0], 80) * 0.5 + 1e-9), 0, 1), 60)
        y *= (1 - (1 - duck) * np.interp(np.arange(n), np.arange(len(e)) * 64, e))[:, None]
    y = y + v
    p = np.abs(y).max(1)                                         # a ceiling that moves out of the way slowly, not distortion
    k = 256
    q = np.array([p[i: i + k].max() for i in range(0, n, k)])
    g = np.minimum(1, loud / np.maximum(q, 1e-6))
    g = np.minimum.reduce([np.roll(g, s) for s in range(-4, 5)])
    g = gaussian_filter1d(g, 3)
    y = y * np.interp(np.arange(n), np.arange(len(g)) * k + k / 2, g)[:, None]
    return np.clip(y, -0.98, 0.98)
