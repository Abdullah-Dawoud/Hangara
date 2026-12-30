"""Open any free recording as 44.1 kHz numbers (ffmpeg does the unpacking) and describe it. python unpack.py sheet.png [name part ...]"""
import subprocess
import sys

import numpy as np
import soundfile as sf

from masri import ROOT

D = ROOT / "data" / "real_fx"
W = ROOT / "data" / "real_fx_wav"
SR = 44100


def names():
    return sorted(q.stem for q in D.iterdir() if q.suffix != ".json")


def load(name):
    p = next(q for q in D.iterdir() if q.stem == name)
    W.mkdir(exist_ok=True)
    o = W / (p.stem + ".wav")
    if not o.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-map", "0:a:0", "-ar", str(SR), "-c:a", "pcm_s16le", str(o)], check=True)
    y, _ = sf.read(o, always_2d=True)
    return y.astype(np.float32)


if __name__ == "__main__":
    from picture import sheet
    Y = []
    db = lambda v: 20 * np.log10(v + 1e-6)
    for i, n in enumerate(q for q in names() if len(sys.argv) < 3 or any(s in q for s in sys.argv[2:])):
        y = load(n)
        m = y.mean(1)
        k = 441
        e = np.sqrt((m[: len(m) // k * k].reshape(-1, k) ** 2).mean(1))
        S = np.abs(np.fft.rfft(m[: 2 ** 19])) ** 2
        c = np.cumsum(S) / S.sum()
        f = np.fft.rfftfreq(len(m[: 2 ** 19]), 1 / SR)
        d = db(e)
        on = [j for j in range(8, len(d) - 3) if d[j] - d[j - 8: j - 2].max() > 9 and d[j] > d.max() - 26]      # moments where something starts
        on = [j for q, j in enumerate(on) if q == 0 or j - on[q - 1] > 9]
        print("%2d %-38s %5.1fs %dch peak %.2f loud %3.0f floor %3.0f 98%%<%5.0f Hz starts %s" % (i, n[:38], len(m) / SR, 1 if np.allclose(y[:, 0], y[:, -1]) else 2, np.abs(m).max(), db(np.percentile(e, 99)), db(np.percentile(e, 5)),
              f[np.searchsorted(c, .98)], " ".join("%.2f" % (j / 100) for j in on[:14])))
        Y.append(m[: SR * 60])
    sheet(Y, SR, sys.argv[1], cols=6)
