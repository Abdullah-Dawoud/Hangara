"""A throat anybody can be born with.

It does not copy one voice and shift it. It rebuilds the whole instrument, part by part, and every part can be set:

  folds    how hard they close (press), how evenly they beat (rough, creak), how much breath slips through (air)
  throat   length of the back cavity          mouth    length of the front cavity       (they move separately: that is what
  nose     how open it is                     ring     the narrow collar that carries     makes two people of the same pitch
  teeth    colour of s, sh, t                 face     the resting shape of the lips      sound like two people)
  clear    how far the vowels travel from the middle

How much breath belongs in each band was measured on real Egyptians talking (real.py): a voice that is too clean is a buzz,
because no human pulse repeats itself exactly up to 8 kHz. So the tones are made perfectly clean first, and then exactly the
amount of breath a person has is put back, beating with the folds instead of lying on top as hiss.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from throat import H, TOP

GRID = np.arange(0, TOP + 1, 50.0)
FQ = np.linspace(0, 12000, 513)                                  # 0 .. 12 kHz for the phase of the mouth
# tone over breath, dB, on the ruler of real.py: a healthy real voice in a quiet room
REAL_F = np.array([0, 400, 1200, 2200, 3500, 5000, 6700, 9000, 12000.])
REAL_D = np.array([33, 31, 19, 14, 9, 4.2, 2.2, 1.0, 0.6])

BORN = dict(throat=1.0, mouth=1.0, press=0.0, air=0.0, rough=0.0, creak=0.0, nose=0.0, ring=0.0, teeth=1.0, clear=1.0, dark=0.0, chest=0.0, whisper=0.0, growl=0.0, own=0.0, seal=0)


def log2(x, lo=80):
    return np.log2(np.maximum(x, lo))


def body_curve(b, F):
    """dB the instrument adds at every frequency, whatever is being said."""
    o = np.clip(log2(F) - np.log2(900), -2.2, 3.0)
    d = -3.0 * b["dark"] * o + 2.2 * b["press"] * np.clip(o, -0.5, 2.2)
    d = d + b["ring"] * np.exp(-0.5 * ((log2(F) - np.log2(2900)) / 0.22) ** 2)
    d = d + b["chest"] * np.exp(-0.5 * ((log2(F, 60) - np.log2(170)) / 0.6) ** 2)
    n = b["nose"]
    return d + n * (5 * np.exp(-0.5 * ((F - 260) / 90) ** 2) - 9 * np.exp(-0.5 * ((F - 800) / 170) ** 2) + 3.5 * np.exp(-0.5 * ((F - 1150) / 160) ** 2) - 5 * np.exp(-0.5 * ((F - 2150) / 260) ** 2))


def seal(b):
    """The part of a person no word describes: small side cavities, teeth, palate. Drawn once from the name, never changes."""
    r = np.random.default_rng(int(b["seal"]))
    o = log2(GRID, 150)
    c = np.zeros(len(GRID))
    for z in np.linspace(np.log2(250), np.log2(9000), 11):       # a hill or a hollow every half octave, each its own width
        c += r.normal(0, 1) * np.exp(-0.5 * ((o - z - r.normal(0, 0.12)) / r.uniform(0.2, 0.36)) ** 2)
    c -= np.average(c, weights=np.exp(-GRID / 3000))
    return np.clip(3.4 * b["own"] * c, -8, 7), 1 + 0.045 * b["own"] * np.clip(r.normal(0, 1, 5), -1.6, 1.6)


def cavity(b, F):
    """Where the resonance now heard at F was before: back of the throat below 700 Hz, front of the mouth above 1800."""
    m = seal(b)[1]                                               # every resonance sits a little to one side, differently in each of us
    a, z = b["throat"], b["mouth"]
    return F / np.interp(F, [0, 450, 1100, 1900, 2900, 4200, 12000], [a * m[0], a * m[0], (0.7 * a + 0.3 * z) * m[1], z * m[2], z * m[3], z * m[4], z * m[4]])


def quiet_phase(E):
    """The phase a tube of this shape gives (rows of log strength on FQ)."""
    c = np.fft.irfft(E, axis=1)
    n = c.shape[1]
    w = np.zeros(n)
    w[0], w[1: n // 2], w[n // 2] = 1, 2, 1
    return np.imag(np.fft.rfft(c * w, axis=1))


def raw(T):
    if not hasattr(T, "raw_env"):
        keep, T.face = getattr(T, "face", None), None
        T.raw_env = T.envelope()[1]
        T.face = keep
    return T.raw_env


def own_phase(T):
    """What this speaker's folds do beyond the tube, freed from tremble: a slowly moving curve over frequency."""
    if hasattr(T, "own"):
        return T.own
    E = raw(T)
    G = np.arange(100, TOP, 100.0)
    P = quiet_phase(np.stack([np.interp(FQ, GRID, e) for e in smooth(E, 1.2, axis=0)]))
    U = np.ones((T.n, len(G)), complex)
    k = np.arange(1, T.K + 1)
    back = np.exp(-2j * np.pi * np.outer(np.linspace(-0.5, 0.5, 97)[:-1], k))
    for i in np.flatnonzero(T.v > 0.5):
        f = 2 ** T.l[i]
        a = np.abs(T.Z[i])
        ok = a > 1e-8
        d = np.where(ok, T.Z[i] / (a + 1e-12), 0) * np.exp(-1j * np.interp(k * f, FQ, P[i]))
        lo = k * f < 2500
        d = d * back[int(np.argmax((back[:, lo] @ (d * a ** 0.5)[lo]).real))]   # where in the turn the pulse really sits
        m = ok.sum()
        if m > 3:
            U[i] = np.interp(G, k[:m] * f, d[:m].real) + 1j * np.interp(G, k[:m] * f, d[:m].imag)
    v = (T.v > 0.5).astype(float)[:, None]
    U = smooth(U.real * v, 9, axis=0) + 1j * smooth(U.imag * v, 9, axis=0)
    U = smooth(U.real, 1.5, axis=1) + 1j * smooth(U.imag, 1.5, axis=1)
    c = np.abs(U) / (smooth(v, 9, axis=0) + 1e-6)
    s = np.clip((c - 0.25) / 0.4, 0, 1)                          # where the voice never agreed with itself, the tube decides
    T.own = G, U / (np.abs(U) + 1e-9) * s + (1 - s)
    return T.own


def sound(T, src, l, b=None, eq=None, amp=None, air=None, seed=0):
    """Speak the reading T again through body b. src: old frame heard at each new 5 ms; l: log2 Hz; air: extra breath over time."""
    b = {**BORN, **(b or {})}
    r = np.random.default_rng(seed)
    sr, N = T.sr, len(src)
    raw(T)
    E = T.face if getattr(T, "face", None) is not None else T.raw_env
    v0 = T.v[:, None]
    calm = lambda q: smooth(E * v0, q, axis=0) / (smooth(v0, q, axis=0) + 1e-3)
    h = np.clip((GRID - 700) / 900, 0, 0.8)[None]                # above 1 kHz the reader's strengths tremble: that was part of the buzz
    E = np.where(v0 > 0.02, calm(1.0) * (1 - h) + calm(3.2) * h, E)
    if b["clear"] != 1:
        m = E[T.v > 0.8].mean(0)
        shape = (E - E[:, 4:160].mean(1, keepdims=True)) - (m - m[4:160].mean())
        E = E + (b["clear"] - 1) * smooth(shape, 1.5, axis=1) * v0
    lo = np.clip(np.floor(src).astype(int), 0, T.n - 2)
    w = np.clip(src - lo, 0, 1)
    En = E[lo] * (1 - w)[:, None] + E[lo + 1] * w[:, None]
    v = np.interp(src, np.arange(T.n), T.v)
    # the new instrument
    j = np.clip(cavity(b, GRID) / 50, 0, len(GRID) - 1.001)
    ji = j.astype(int)
    En = En[:, ji] * (1 - (j - ji)) + En[:, ji + 1] * (j - ji)
    En = En + (body_curve(b, GRID) + seal(b)[0]) * 0.11513
    if eq is not None:
        En = En + np.stack([eq(GRID, i) for i in range(N)]) * 0.11513
    # pitch, with the unevenness a living fold has
    l = l + (0.0024 + 0.012 * b["rough"] + 0.02 * b["creak"]) * smooth(r.normal(0, 1, N), 0.8) * 2.2
    f = 2 ** l
    gain = 10 ** ((0.12 + 2.2 * b["rough"] + 2.0 * b["creak"]) * smooth(r.normal(0, 1, N), 0.7) * 1.2 / 20)
    n = int(N * H * sr)
    t, g = np.arange(n) / sr / H, np.arange(N)
    ph = np.cumsum(np.interp(t, g, f)) / sr
    # how much of every band is tone, how much breath
    extra = np.zeros(N) if air is None else np.asarray(air, float)
    D = (np.interp(GRID, REAL_F, REAL_D)[None] - (13 * (b["air"] + extra))[:, None] * np.clip(0.35 + GRID / 2500, 0, 1)[None]
         - 5 * b["rough"] * np.clip(1.5 - GRID / 3000, 0, 1)[None])
    s = np.maximum(10 ** (np.maximum(D, 0.05) / 10) - 1, 1e-3) * 0.375 * (1 - b["whisper"]) ** 4
    tone, wind = np.sqrt(s / (1 + s)), np.sqrt(1 / (1 + s))
    # the tones
    K = int(TOP / f.min())
    k = np.arange(1, K + 1)
    comp = 0.5 * np.log(f / 2 ** np.interp(src, np.arange(T.n), T.l))
    P = smooth(quiet_phase(np.stack([np.interp(FQ, GRID, e) for e in smooth(En, 1.2, axis=0)])), 5, axis=0)   # a phase that trembles 200 times a second IS a buzz
    q = np.random.default_rng(int(b["seal"]) + 7)       # no two throats spread a pulse the same way
    P = P + 1.1 * smooth(q.normal(0, 1, len(FQ)), 17) * 7.7 * np.clip(FQ / 900, 0, 1)
    G, U = own_phase(T)
    U = U[lo] * (1 - w)[:, None] + U[lo + 1] * w[:, None]
    Z = np.zeros((N, K), complex)
    h1 = np.exp(-np.arange(K) / 0.8) * -4.5 * b["press"] * 0.11513
    for i in np.flatnonzero(v > 0.01):
        q = k * f[i]
        m = int(np.searchsorted(q, TOP))
        q = q[:m]
        a = np.exp(np.interp(q, GRID, En[i]) + comp[i] + h1[:m]) * np.interp(q, GRID, tone[i]) * v[i] * gain[i] * np.clip((TOP - q) / 700, 0, 1)
        o = np.interp(q, G, U[i].real) + 1j * np.interp(q, G, U[i].imag)
        Z[i, :m] = a * np.exp(1j * np.interp(q, FQ, P[i])) * o / (np.abs(o) + 1e-9)
    x = T._play(Z, ph)
    d = 0.5 * b["creak"] + 0.28 * b["rough"]
    if d > 0:                                                    # every second closing is weaker
        x *= 1 - d * (0.5 + 0.5 * np.cos(np.pi * ph)) * np.interp(t, g, np.clip(0.5 + smooth(r.normal(0, 1, N), 12) * 3, 0, 1))
    if b["growl"] > 0:                                           # the false folds join in: a second, slower throat on top of the first
        x *= 1 - 0.75 * b["growl"] * (0.5 + 0.5 * np.cos(2 * np.pi * ph / 3 + 0.9 * np.sin(2 * np.pi * ph / 6))) ** 0.8
    # the breath in the vowels: born with every pulse
    W, hop = 512, 128
    win = np.hanning(W + 1)[:-1]
    beat = 0.65
    nz = r.normal(0, 1, n + 2 * W) * np.pad(1 + beat * np.cos(2 * np.pi * ph - 0.6), W, constant_values=1) / np.sqrt(1 + beat ** 2 / 2)
    B = np.fft.rfftfreq(W, 1 / sr)
    A = np.exp(En + comp[:, None]) * wind                        # the strength a tone would have had there
    dens = np.sqrt(0.5 / f) * v * gain                           # one tone every f Hz -> power per Hz
    y = np.zeros(n + 2 * W)
    for c in range(0, n, hop):
        i = min(int(c / sr / H), N - 1)
        if v[i] < 0.02:
            continue
        a = c + W // 2
        y[a: a + W] += np.fft.irfft(np.fft.rfft(nz[a: a + W] * win) * np.interp(B, GRID, A[i], right=0) * dens[i] * np.sqrt(sr / 2), W) * win
    x = x + y[W: W + n] / ((win ** 2).sum() / hop)
    x = x + consonants(T, src, b, n, v, A, f)
    return x * np.interp(t, g, np.ones(N) if amp is None else amp)


def consonants(T, src, b, n, v, A, f):
    """s, sh, kh, bursts: moved in time, coloured by the teeth. Inside vowels only real friction (z, gh) is let through."""
    sr, W, hop, r = T.sr, 512, 128, T.r
    win = np.hanning(W + 1)[:-1]
    F = np.fft.rfftfreq(W, 1 / sr)
    g = np.arange(len(src))
    o = np.zeros(n + 2 * W)
    norm = np.sqrt((win ** 2).sum() * sr / 2)
    for c in range(0, n + hop, hop):
        i = min(c / sr / H, len(src) - 1)
        a = int(np.interp(i, g, src) * H * sr) - W // 2
        if a < 0 or a + W > len(r):
            continue
        X = np.fft.rfft(r[a: a + W] * win)
        m = smooth(np.log(np.abs(X) + 1e-7), 6)
        ii = min(int(i), len(v) - 1)
        want = np.interp(F, GRID, A[ii], right=1e-9) * np.sqrt(0.5 / f[ii]) * norm        # the breath already there
        real = np.clip((np.exp(m) / (want + 1e-9) - 1.6) / 2.5, 0, 1) * np.clip((F - 2600) / 1400, 0.06, 1)
        keep = (1 - v[ii]) + v[ii] * real
        if abs(b["teeth"] - 1) > 0.01:
            keep = keep * np.exp(np.clip(np.interp(F / b["teeth"], F, m) - m, -2.5, 2.5))
        if getattr(T, "skin", None) is not None:
            keep = keep * np.exp(T.skin[min(int(round(np.interp(i, g, src))), len(T.skin) - 1)])
        o[c: c + W] += np.fft.irfft(X * keep, W) * win
    return o[W // 2: W // 2 + n] / ((win ** 2).sum() / hop)
