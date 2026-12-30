"""A clean throat repeats itself: one cycle is almost the next. A buzz, a hoarse word, a smear is a cycle that is unlike both its neighbours.
Inside the sounding part of a word every cycle is brought a little towards the one before it and the one after it; the more it differs, the more. What moves together
(the vowel, the melody, the colour) stays; what stands alone (noise between the harmonics, a broken pulse) sinks. Consonants, breath and pauses are not touched.
The long-term postfilter of telephone codecs, turned towards the voice's own past AND future. No model, about 15 ms for a second of speech."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter, sosfiltfilt

SR = 24000


def purify(x, much=.5, top=5000, least=.15):
    """much: share of the neighbours in the worst moment; least: in the best one"""
    from throat import pitch_of
    x = np.asarray(x, float)
    if len(x) < 2400 or not much:
        return x
    l, on = pitch_of(x, SR)
    on = np.asarray(on, bool)
    n, hop = len(on), int(.005 * SR)
    T, g = np.zeros(n), np.zeros(n)
    low = sosfiltfilt(butter(4, 1200, "low", fs=SR, output="sos"), x)
    e = np.sqrt(np.convolve(x ** 2, np.ones(480) / 480, "same"))
    loud = np.percentile(e, 95)
    for i in np.flatnonzero(on):
        c, t = i * hop, SR / 2 ** l[i]
        a, b = int(c - t), int(c + t)
        lags = np.arange(int(t * .94), int(t * 1.06) + 2)
        if a - lags[-1] < 0 or b + lags[-1] >= len(x) or b - a < 40:
            continue
        w = low[a:b]
        r = np.array([(np.dot(w, low[a - k:b - k]) + np.dot(w, low[a + k:b + k])) for k in lags])
        k = int(r.argmax())
        d = 0 if k in (0, len(lags) - 1) else .5 * (r[k - 1] - r[k + 1]) / (r[k - 1] - 2 * r[k] + r[k + 1] + 1e-12)
        T[i] = lags[k] + d
        z, k = x[a:b], int(round(T[i]))
        like = np.mean([np.dot(z, q) / (np.linalg.norm(z) * np.linalg.norm(q) + 1e-9) for q in (x[a - k:b - k], x[a + k:b + k])])
        g[i] = np.interp(like, [.15, .4, .8, .97], [0, much, .75 * much, least]) * np.interp(e[min(c, len(e) - 1)] / loud, [.03, .12], [0, 1])          # nothing alike at all: that is no voice, leave it
    ok = T > 0
    if ok.sum() < 6:
        return x
    # the first and the last two moments of a voiced stretch belong to the letters beside it
    edge = ok & np.r_[False, ok[:-1]] & np.r_[ok[1:], False] & np.r_[False, False, ok[:-2]] & np.r_[ok[2:], False, False]
    jump = np.r_[0, np.abs(np.diff(T))] > .08 * np.maximum(T, 1)
    g[~edge | jump] = 0
    g = np.minimum(smooth(g, 1.2), np.where(ok, 1, 0))
    at = np.arange(len(x), dtype=float)
    t_ = np.interp(at, np.flatnonzero(ok) * hop, smooth(T[ok], .7))
    g_ = np.interp(at, np.arange(n) * hop, g)
    band = sosfiltfilt(butter(3, top, "low", fs=SR, output="sos"), x)
    near = .5 * (np.interp(at - t_, at, band) + np.interp(at + t_, at, band))
    y = x + g_ * (near - band)
    k = np.ones(961) / 961                                           # as strong as it was
    was, now = np.convolve(x ** 2, k, "same"), np.convolve(y ** 2, k, "same")
    return y * np.clip(np.sqrt((was + 1e-9) / (now + 1e-9)), 1, 1.35)
