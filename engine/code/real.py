"""What do real people's voices do that ours does not? The same ruler on both.

For every voiced moment, riding on the pitch: how much of each band is tone and how much is air (dB, tone over air),
how sharp the pulse is (peak/rms inside one turn of the folds; a buzz is a voice whose pulses are too sharp and too equal),
how much one turn differs from the next in length (jitter %) and strength (shimmer dB), and the tilt of the voice.
"""
import sys

import numpy as np
import pyworld as pw
from scipy.signal import butter, resample_poly, sosfiltfilt

BANDS = ((80, 800), (800, 1600), (1600, 2800), (2800, 4200), (4200, 5800), (5800, 7600))
NAMES = ["air<.8k", "air1.2k", "air2.2k", "air3.5k", "air5k", "air6.7k", "sharp", "sharpHi", "jitter", "shimmer", "same", "tilt"]


def look(y, sr, step=4):
    y = y.mean(1) if y.ndim > 1 else y
    if sr != 16000:                                              # everybody through the same window
        g = np.gcd(16000, sr)
        y = resample_poly(y, 16000 // g, sr // g)
        sr = 16000
    y = np.ascontiguousarray(y.astype(np.float64)) / (np.abs(y).max() + 1e-9)
    f, t = pw.harvest(y, sr, f0_floor=65, f0_ceil=500, frame_period=5)
    f = pw.stonemask(y, f, t, sr)
    k = sr // 200
    n = min(len(f), len(y) // k)
    e = np.sqrt((y[: n * k].reshape(n, k) ** 2).mean(1))
    loud = e > np.percentile(e, 95) * 0.2
    ph = np.cumsum(np.interp(np.arange(len(y)) / k, np.arange(len(f)), np.where(f > 0, f, 100))) / sr
    hi = sosfiltfilt(butter(4, 2500, "high", fs=sr, output="sos"), y)
    x = np.arange(len(y))
    R = []
    M = 256                                                      # looks at each turn
    for i in range(8, n - 8, step):
        if not ((f[i - 6: i + 7] > 0).all() and loud[i]):
            continue
        if np.ptp(np.log2(f[i - 4: i + 5])) > 0.12:
            continue
        c = ph[i * k] + (np.arange(4 * M) - 2 * M) / M
        if c[0] < 0 or c[-1] > ph[-1]:
            continue
        at = np.interp(c, ph, x)
        z = np.interp(at, x, y)
        S = np.abs(np.fft.rfft(z * np.hanning(4 * M + 1)[:-1])) ** 2
        q = np.arange(len(S)) / 4 * f[i]
        r = []
        for a, b in BANDS:
            m = (q >= a) & (q < b) & (np.arange(len(S)) < 2 * M)
            j = np.arange(len(S))
            on, off = S[m & (j % 4 == 0)].mean(), S[m & (j % 4 == 2)].mean()
            r.append(10 * np.log10((on + 1e-12) / (off + 1e-12)))
        T = z.reshape(4, M)
        h = np.interp(at, x, hi).reshape(4, M)
        r.append(20 * np.log10(np.abs(z).max() / (z.std() + 1e-9)))
        eh = np.sqrt((h ** 2).reshape(4, 16, -1).mean(2)) + 1e-9
        r.append(float((eh.max(1) / eh.mean(1)).mean()))
        # the length of each turn, found by sliding it over the next
        lag = []
        for a in range(3):
            v = T[a] - T[a].mean()
            w = z[a * M + M // 2: a * M + 2 * M + M // 2] if a < 2 else z[2 * M + M // 2:]
            cc = [np.corrcoef(T[a], z[(a + 1) * M + s: (a + 2) * M + s])[0, 1] if 0 <= (a + 1) * M + s and (a + 2) * M + s <= 4 * M else -1 for s in range(-10, 11, 1)]
            lag.append(np.argmax(cc) - 10)
        r.append(100 * np.abs(np.diff(lag)).mean() / M)
        g = 20 * np.log10(T.std(1) + 1e-9)
        r.append(np.abs(np.diff(g)).mean())
        r.append(np.mean([np.corrcoef(T[a], T[a + 1])[0, 1] for a in range(3)]))
        lo, up = S[(q > 80) & (q < 1000)].sum(), S[(q > 1000) & (q < 5000)].sum()
        r.append(10 * np.log10(up / lo))
        R.append(r)
    return np.array(R) if R else np.zeros((0, len(NAMES)))


def row(name, R):
    print("%-22s %5d " % (name[:22], len(R)) + " ".join("%7.2f" % v for v in np.median(R, 0)))


if __name__ == "__main__":
    import json
    import soundfile as sf
    from masri import ROOT
    D = ROOT / "data"
    print(" " * 29 + " ".join("%7s" % n for n in NAMES))
    rng = np.random.default_rng(1)
    for d in ("arzen", "alaan", "salamacast"):
        P = [p for p in (D / d).rglob("*") if p.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus")]
        G = []
        for p in ([P[i] for i in rng.permutation(len(P))[:60]] if P else []):
            try:
                info = sf.info(p)
                a = int(rng.uniform(0, max(0, info.duration - 9)) * info.samplerate)
                y, sr = sf.read(p, start=a, frames=int(8 * info.samplerate))
            except Exception as x:
                continue
            R = look(y, sr, 6)
            if len(R) > 15:
                G.append((p.name, sr, R))
        if G:
            m = np.array([np.median(R, 0) for _, _, R in G])
            print("REAL %-12s %4d clips, rate %s" % (d, len(G), sorted({s for _, s, _ in G})))
            for q in (25, 50, 75):
                print("%27d%% " % q + " ".join("%7.2f" % v for v in np.percentile(m, q, axis=0)))
    for lab, pat in (("reader man", "SM-*"), ("reader woman", "SF-*"), ("M1", "M1-*"), ("M3", "M3-*"), ("F2", "F2-*")):
        row("SYN " + lab, np.concatenate([look(*sf.read(p)) for p in sorted((D / "mouths").glob(pat + ".wav"))[:6]]))
    for w in ("ziad", "karim", "nour", "hakim", "teta", "tota"):
        row("OURS " + w, np.concatenate([look(*sf.read(p)) for p in sorted((D / "cast").glob(w + "*.wav"))]))
