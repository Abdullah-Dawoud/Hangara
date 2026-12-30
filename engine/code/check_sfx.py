"""Every effect: right length, clean numbers, sensible spectrum, how fast. And a picture of them all."""
import sys
import time
from pathlib import Path

import numpy as np

from sfx import FX, SR, make

pics, slow = [], 0
for k in FX:
    t = time.time()
    y = make(k)
    t = time.time() - t
    slow += t
    assert np.isfinite(y).all() and np.abs(y).max() <= 1.2 and np.abs(y.mean()) < 0.01, k
    assert np.array_equal(y, make(k)), "same seed must give the same sound"
    m = y.mean(1)
    P, f = np.abs(np.fft.rfft(m)) ** 2, np.fft.rfftfreq(len(m), 1 / SR)
    e = np.cumsum(m ** 2) / (m ** 2).sum()
    print("%-8s %.1fs  centre %5d Hz  half the energy by %.2fs  peak/avg %4.1f  jumps %.2f  made in %.2fs" % (
        k, len(m) / SR, (P * f).sum() / P.sum(), np.searchsorted(e, 0.5) / SR, np.abs(m).max() / np.sqrt((m ** 2).mean()), np.abs(np.diff(m)).max(), t))
    w = np.lib.stride_tricks.sliding_window_view(np.pad(m, 1024), 2048)[::512] * np.hanning(2048)
    S = 20 * np.log10(np.abs(np.fft.rfft(w)).T + 1e-3)
    rows = np.unique(np.geomspace(2, 900, 110).astype(int))
    pics.append((k, S[rows][::-1]))
print("all: %.1fs for %d effects, code %.1f KB" % (slow, len(FX), Path(__file__).with_name("sfx.py").stat().st_size / 1e3))
if len(sys.argv) > 1:
    import struct
    import zlib
    W, H, C = 330, 130, 4
    im = np.full(((H + 16) * -(-len(pics) // C), W * C), 255, np.uint8)
    for i, (k, S) in enumerate(pics):
        g = np.clip((S - S.max() + 65) / 65, 0, 1) * 255
        x, y = i % C * W, i // C * (H + 16)
        im[y + 14 : y + 14 + H, x : x + W - 8] = g[np.ix_(np.linspace(0, len(g) - 1, H).astype(int), np.linspace(0, g.shape[1] - 1, W - 8).astype(int))]
    z = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    rows = np.hstack([np.zeros((len(im), 1), np.uint8), im]).tobytes()
    Path(sys.argv[1]).write_bytes(b"\x89PNG\r\n\x1a\n" + z(b"IHDR", struct.pack(">IIBBBBB", W * C, len(im), 8, 0, 0, 0, 0)) + z(b"IDAT", zlib.compress(rows)) + z(b"IEND", b""))
