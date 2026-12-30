"""The engine hears itself before anybody else does: thin steady tones, a pitch that flies, a syllable that jumps out, a murmur inside a pause.
Numbers only (no model): about 10 ms for a line. oddly(x) -> [(what, second)]"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

SR = 24000


def _frames(x, n, h):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2), n)[::h]


def _pitch(x):
    y = resample_poly(x, 1, 3)
    S = np.abs(np.fft.rfft(_frames(y, 400, 40) * np.hanning(400), 1024)) ** 2
    r = np.fft.irfft(S)[:, :160]
    w = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(400), 1024)) ** 2)[:160]
    r = (r / (r[:, :1] + 1e-9) / (w / w[0]))[:, 12:150]
    k = r.argmax(1)
    return 12 * np.log2(8000 / (k + 12)), r.max(1)


def oddly(x, where=False):
    """-> [(what, second)]; where=True: [(what, from s, to s, Hz)]"""
    x = np.asarray(x, float) / (np.abs(x).max() + 1e-9)
    L = 20 * np.log10(np.abs(np.fft.rfft(_frames(x, 768, 120) * np.hanning(768), axis=1)) + 1e-6)
    e = 10 * np.log10((_frames(x, 480, 120) ** 2).mean(1) + 1e-9)
    top = np.percentile(e, 95)
    p, v = _pitch(x)
    n = min(len(L), len(p), len(e))
    L, e, p, v = L[:n], e[:n], p[:n], v[:n]
    weak = np.flatnonzero((e < top - 14) & (e > top - 48))           # only there can a thin tone be heard by itself
    pk, at = np.zeros(n), np.zeros(n, int)
    if len(weak):
        H = L[weak, 57: 320]
        D = H - median_filter(H, (1, 25))
        pk[weak], at[weak] = D.max(1), D.argmax(1)
    T, run = [], 0
    for i in np.flatnonzero((pk > 15) & (e < top - 14) & (e > top - 48)):                                   # a thin tone where the voice itself is weak
        run = run + 1 if T is not None and run and i == was + 1 and abs(int(at[i]) - int(at[was])) <= 2 else 1
        was = i
        if run == 7:
            T.append(("tone", i * .005, (i - 7) * .005, 0, (57 + int(at[i])) * 31.25))
    on = (v > .55) & (e > top - 40)
    loud = on & (e > top - 15)
    if loud.sum() > 20:
        m, run = np.median(p[loud]), 0
        for i in range(n):
            run = run + 1 if on[i] and 10.5 < p[i] - m < 24 and e[i] < top - 6 else 0
            if run == 6:
                T.append(("fly", i * .005, (i - 6) * .005, 0, 0))
    s = np.convolve(e, np.ones(9) / 9, "same")
    P = [i for i in range(10, n - 10) if s[i] == s[i - 10:i + 11].max() and s[i] > top - 20]
    for j, i in enumerate(P):
        z = [s[k] for k in P[max(0, j - 3): j + 4] if k != i]
        if len(z) > 2 and s[i] - np.median(z) > 7:
            T.append(("loud", i * .005, 0, 0, 0))
    w, run = (e < top - 17) & (e > top - 42) & ((v > .6) | (pk > 14)), 0
    for i in range(n):
        run = run + 1 if w[i] else 0
        if run == 14:
            T.append(("murmur", i * .005, 0, 0, 0))
    return [(k, a, b, f) for k, a, b, _, f in T] if where else [z[:2] for z in T]


HEAVY = {"tone": 1.0, "fly": 1.0, "loud": .3, "murmur": .08}


def bad(x):
    return sum(HEAVY[k] for k, _ in oddly(x))


def mend(x, rounds=3):
    """what is left of them is taken out by hand: a thin tone is cut at its own height only, for the moment it lasts; a cracked pitch sinks into the catch it happened in. Both are weak moments: the words lose nothing."""
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(x, float)
    for _ in range(rounds):
        T = [z for z in oddly(x, True) if z[0] in ("tone", "fly")]
        if not T:
            break
        s = np.arange(len(x)) / SR
        for what, a, b, f in T:
            w = np.interp(s, [b - .03, b - .005, a + .035, a + .06], [0, 1, 1, 0])
            i, j = max(0, int((b - .06) * SR)), min(len(x), int((a + .09) * SR))
            if j - i < 1200:
                continue
            y = x[i:j]
            if what == "tone":
                y = sosfiltfilt(butter(2, [f - 110, min(f + 110, 11800)], "bandstop", fs=SR, output="sos"), y)
            else:
                y = y * .3
            x = x.copy()
            x[i:j] += w[i:j] * (y - x[i:j])
    return x
