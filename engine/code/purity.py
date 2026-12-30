"""How clean is a voice? Numbers for what an ear calls buzzing, extra sounds and clicks (all compared with a clean one).

buzz   energy BETWEEN the harmonics of the voice, dB under the harmonics (lower = cleaner)
rattle steady 60-400 Hz flutter inside consonants, where a clean voice has none (0..1, lower = cleaner)
extra  seconds of sound outside the words (breaths, moans) that the plain reading does not have
click  sudden jumps, against the neighbourhood (lower = cleaner)
"""
import sys

import numpy as np
import pyworld as pw
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt


def purity(y, sr):
    y = y.astype(np.float64)
    f, t = pw.harvest(y, sr, f0_floor=60, f0_ceil=520, frame_period=5)
    f = pw.stonemask(y, f, t, sr)
    buzz, rat = [], []
    k = int(0.005 * sr)
    e = np.sqrt(uniform_filter1d(y ** 2, 5 * k).clip(0))[::k][: len(f)]
    f, e = f[: len(e)], e[: len(f)]
    loud = e > np.percentile(e, 95) * 0.12
    ph = np.cumsum(np.interp(np.arange(len(y)) / k, np.arange(len(f)), np.where(f > 0, f, 100))) / sr      # turns of the folds so far
    for i in range(6, len(f) - 6, 2):
        if (f[i - 5: i + 6] > 0).all() and loud[i] and i * k < len(y):   # look between the harmonics, riding on the pitch
            c = ph[i * k] + (np.arange(256) - 128) / 64                    # four turns, 64 looks at each
            if c[0] < 0 or c[-1] > ph[-1]:
                continue
            S = np.abs(np.fft.rfft(np.interp(np.interp(c, ph, np.arange(len(y))), np.arange(len(y)), y) * np.hanning(257)[:-1])) ** 2
            h = np.arange(1, int(min(2500 // f[i], 14)) + 1) * 4
            buzz.append(10 * np.log10(S[h - 2].sum() / S[h].sum() + 1e-9))
    hp = np.abs(hilbert(sosfiltfilt(butter(3, 2500, "high", fs=sr, output="sos"), y)))
    n = int(0.03 * sr)
    uv = (f <= 0) & loud
    for i in range(3, len(f) - 3, 2):
        if uv[i - 2: i + 3].all():
            s = hp[i * k - n // 2: i * k + n // 2]
            if len(s) < n:
                continue
            s = s - s.mean()
            r = np.correlate(s, s, "full")[n - 1:]
            r = r / (r[0] + 1e-12) / (1 - np.arange(n) / n * 0.999)
            rat.append(r[int(sr / 400): int(sr / 60)].max())
    d = np.abs(np.diff(y, 2))
    near = uniform_filter1d(d, int(0.02 * sr)) + 1e-4 * np.abs(y).max()
    c = np.percentile(d / near, 99.99)
    return dict(buzz=np.median(buzz) if buzz else np.nan, worst=np.percentile(buzz, 90) if buzz else np.nan,
                rattle=np.mean(rat) if rat else np.nan, click=c, talk=loud.sum() * 0.005)


def table(rows):
    print("%-26s %6s %6s %7s %6s %6s" % ("", "buzz", "worst", "rattle", "click", "sound"))
    for n, y, sr in rows:
        q = purity(y, sr)
        print("%-26s %6.1f %6.1f %7.2f %6.1f %5.1fs" % (n, q["buzz"], q["worst"], q["rattle"], q["click"], q["talk"]))


if __name__ == "__main__":
    table([(p.split("data\\")[-1], *sf.read(p)) for p in sys.argv[1:]])
