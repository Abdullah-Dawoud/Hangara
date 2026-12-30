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
    f = np.array(m) * f0 / size * r.uniform(0.985, 1.015, len(m))
    ring = ring * size ** 0.5
    d = d or min(6 * ring + 0.06, 5)
    t, y = T(d), 0
    for i, q in enumerate(f):
        if q < SR * 0.45:
            pos = abs(np.sin(np.pi * (i + 1) * r.uniform(0.15, 0.45)))   # struck here, not in the middle: some modes stay silent
            a = pos * (1 + i) ** (-1.5 + 0.9 * force)                     # a hard blow wakes the high ones
            beat = 1 + 0.0012 * r.uniform(-1, 1)
            y = y + a * np.exp(-t / (ring / (1 + damp * q / 1500))) * (np.sin(2 * np.pi * q * t) + 0.35 * np.sin(2 * np.pi * q * beat * t + 1))
    y *= np.minimum(1, t / (0.0002 + 0.0012 * (1 - force)))
    k = min(len(t), int(0.09 * SR))
    c = 1200 + 3500 * force
    y[:k] += crack * 2.2 * sosfilt(butter(1, [c / 3, min(c * 3, 18000)], "band", fs=SR, output="sos"), r.normal(0, 0.3, k)) * np.exp(-t[:k] / (0.0025 + 0.006 * size))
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
def thunder(r, size=1.0, force=0.8, dur=7.0, km=0.9):
    """A crooked channel kilometres long. Every piece of it cracks at once; its sound arrives from its own distance."""
    n = 2600
    step = 5000 * size / n
    d = np.cumsum(r.normal(0, 1, (n, 3)) * [1, 1, 0.35] + np.repeat(r.normal(0, 1.1, (n // 65 + 1, 3)), 65, 0)[:n] * [1, 1, 0.3] + [0, 0, 1.0], 0) * step * 0.75
    for _ in range(6):                                           # branches
        k = r.integers(n // 4, n - 200)
        m = r.integers(80, 200)
        d = np.r_[d, d[k] + np.cumsum(r.normal(0, 1.2, (m, 3)) + r.normal(0, 0.8, 3), 0) * step]
    q = d + [km * 1000, 0, 0]
    R = np.linalg.norm(q, axis=1)
    side = q[:, 1] / R
    N = int(dur * SR)
    at = ((R - R.min()) / C * SR).astype(int) + 200
    out = np.zeros((N, 2))
    w = np.linspace(1, -1, 90)                                   # the shock of one piece: up, down, gone
    for e, s in ((0, -1), (1, 1)):
        x = np.zeros(N)
        ok = at < N - 200
        jit = (at + r.integers(-14, 15, len(at)))[ok]
        np.add.at(x, np.maximum(jit, 0), (R.min() / R[ok]) ** 1.3 * (1 + 0.5 * side[ok] * s) * r.uniform(0.3, 1.5, ok.sum()) * r.choice([1, 1, 1, -0.6], ok.sum()))
        near = fftconvolve(x, w)[:N]
        t = np.arange(N) / SR                                    # farther pieces come later and duller
        a = sosfilt(butter(1, 2600 / km ** 0.5, fs=SR, output="sos"), near)
        b = sosfilt(butter(2, 330, fs=SR, output="sos"), near) * 2.4
        c = sosfilt(butter(2, 95, fs=SR, output="sos"), near) * 4.5
        k1, k2 = np.exp(-t / 0.35), np.exp(-t / 1.6)
        out[:, e] = a * k1 + b * k2 * (1 - 0.6 * k1) + c * (1 - 0.5 * k2)
    out /= np.abs(out).max()
    out = np.tanh(out * (1.5 + 2 * force))
    out *= np.minimum(1, (dur - np.arange(N) / SR) / (0.35 * dur))[:, None].clip(0, 1) ** 1.5
    return out, "open"


@thing
def explosion(r, size=1.0, force=0.9, dur=5.0):
    n = int(dur * SR)
    t = T(dur)
    y = np.zeros(n)
    y += 1.6 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.012) * (f > 300))                       # the shock
    y += 2.4 * paint(r, n, lambda u, f: np.exp(-u * dur / (0.32 * size) * (0.35 + (f / 700) ** 0.7)) * (bump(f, 160 / size, 1.6) + 0.8 * bump(f, 620 / size, 1.5)))
    f = (24 + 85 * np.exp(-t / 0.09)) / size ** 0.4
    y += 0.75 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.6 * size)) * np.minimum(1, t / 0.004)
    y = np.tanh(y * (1.6 + 1.5 * force))
    y += 0.35 * paint(r, n, lambda u, f: np.exp(-u * dur / (1.5 * size) * (0.5 + f / 900)) * bump(f, 210, 1.5) * np.minimum(1, u * dur / 0.2)) * (1 + 0.6 * drift(r, n, 0.12))
    z = wide(r, y, 0.4)
    for _ in range(int(46 * size)):                              # what it threw up comes back down, all around
        at = 0.35 + r.gamma(2.2, 0.42)
        if at < dur - 0.7:
            x = struck(r, r.choice(["stone", "stone", "metal", "wood"]), r.uniform(0.12, 0.5), r.uniform(0.3, 0.8), 0.45)
            a = r.uniform(0.1, 0.9)
            for e, g in ((0, 1 - a), (1, a)):
                put(z[:, e], x, at, 0.16 * g)
    return z, "open"


@thing
def glass(r, size=1.0, force=0.85, dur=2.8):
    n = int(dur * SR)
    z = np.zeros((n, 2))
    b = struck(r, "glass", 1.6 * size, force, 0.5) * 0.7 + np.pad(struck(r, "wood", 0.8, 0.6, 0.2), (0, int(0.5 * SR) - int(0.2 * SR)))[: int(0.5 * SR)] * 0.5
    c = paint(r, int(0.09 * SR), lambda u, f: np.exp(-u * 4) * (f > 1800) * (1 + (f > 5000)))
    for e in (0, 1):
        put(z[:, e], b, 0); put(z[:, e], c, 0, 1.5)
    for i in range(int(60 * size)):                              # every shard falls, rings and bounces by itself
        s = r.uniform(0.09, 0.5) * size ** 0.3
        t0 = 0.02 + abs(r.normal(0, 0.12)) + r.uniform(0.12, 0.5) * (i % 3 > 0)
        a = r.uniform(0.05, 0.95)
        for at, x, g in fall(r, lambda g: struck(r, "glass", s, 0.35 + 0.5 * g * force, 0.4), r.uniform(0.25, 1.3), 0.38, 5):
            if t0 + at < dur - 0.45:
                for e, q in ((0, np.cos(a * np.pi / 2)), (1, np.sin(a * np.pi / 2))):
                    put(z[:, e], x, t0 + at, 0.22 * g * q * r.uniform(0.4, 1))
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
            x = sum(np.sin(2 * np.pi * f * k * t + r.uniform(0, 6)) * np.exp(-t / (0.75 / (1 + i * 0.5))) / (1 + 0.35 * i) for i, f in enumerate(m) for k in (1, 1.013) if f < 19000)
            put(y, x, d, r.uniform(0.5, 1))
        y += 5 * paint(r, n, lambda u, f: np.exp(-u * dur / 0.012) * (f > 1500))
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
def door(r, size=1.0, force=0.6, how="open", dur=2.2):
    n = int(dur * SR)
    y = np.zeros(n)
    if how == "slam":
        put(y, whoosh(r, 1.6, 0.4, 0.22)[0].mean(1), 0, 0.6)
        put(y, struck(r, "box", 1.5 * size, 1.0, 0.7), 0.2, 2.2); put(y, struck(r, "wood", 1.1 * size, 0.9, 0.5), 0.2, 1.1)
        for k in range(6):
            put(y, struck(r, "metal", 0.16, 0.6, 0.15), 0.21 + 0.022 * k * r.uniform(0.8, 1.3), 0.3 * 0.7 ** k)
        return np.tanh(y), "hall"
    if how == "knock":
        for i, a in enumerate((0.02, 0.24, 0.45)):
            put(y, struck(r, "box", 0.75 * size, 0.55 + 0.3 * force, 0.3), a * r.uniform(0.97, 1.03), 1.2); put(y, struck(r, "wood", 0.55 * size, 0.5 + 0.4 * force, 0.25), a, 0.8)
        return y, "hall"
    put(y, struck(r, "metal", 0.22, 0.5, 0.2), 0.0, 0.5); put(y, struck(r, "metal", 0.3, 0.7, 0.2), 0.07, 0.6)       # the latch
    u = np.linspace(0, 1, n)
    rate = (22 + 95 * np.exp(-((u - 0.35) / 0.17) ** 2) + 60 * np.exp(-((u - 0.72) / 0.09) ** 2)) * (1 + 0.3 * drift(r, n, 0.09)) / size
    k = np.flatnonzero(np.diff(np.floor(np.cumsum(rate) / SR)) > 0)
    x = np.zeros(n)
    x[k] = r.uniform(0.6, 1, len(k)) * np.interp(u[k], [0, 0.12, 0.2, 0.85, 1], [0, 0, 1, 0.8, 0])
    t = T(0.08)
    h = sum(a * np.sin(2 * np.pi * f / size * t + p) * np.exp(-t / d) for a, f, d, p in ((0.6, 390, 0.018, 0), (1, 815, 0.013, 1), (0.9, 1240, 0.01, 2), (0.7, 1930, 0.007, 3), (0.4, 2870, 0.005, 4)))
    return y + 0.6 * fftconvolve(x, h)[:n], "hall"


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
    q = int(0.012 * SR)
    y[:32] *= np.linspace(0, 1, 32)[:, None]
    y[-q:] *= np.linspace(1, 0, q)[:, None]
    y /= (np.abs(y).max() + 1e-9) if top is None else max(np.abs(y).max(), 1e-9)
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
