"""Draw sounds so they can be judged by eye: time left to right, low notes at the bottom, louder is brighter. numpy + zlib only."""
import struct
import sys
import zlib

import numpy as np


def png(a, p):
    a = np.asarray(a, np.uint8)
    raw = b"".join(b"\0" + r.tobytes() for r in a)
    k = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    open(p, "wb").write(b"\x89PNG\r\n\x1a\n" + k(b"IHDR", struct.pack(">IIBBBBB", a.shape[1], a.shape[0], 8, 2, 0, 0, 0)) + k(b"IDAT", zlib.compress(raw, 6)) + k(b"IEND", b""))


def spec(y, sr, w=420, h=230, span=75):
    y = y.mean(1) if y.ndim > 1 else y
    n = 2048
    c = np.linspace(0, max(1, len(y) - 1), w).astype(int)
    z = np.pad(y, n)
    X = np.abs(np.fft.rfft(np.stack([z[i + n // 2: i + n // 2 + n] for i in c]) * np.hanning(n), axis=1))
    f = np.fft.rfftfreq(n, 1 / sr)
    e = np.geomspace(40, 20000, h + 1)
    M = np.stack([X[:, max(1, np.searchsorted(f, a)): max(2, np.searchsorted(f, b), np.searchsorted(f, a) + 1)].max(1) for a, b in zip(e[:-1], e[1:])], 1)
    d = 20 * np.log10(M + 1e-9)
    u = np.clip((d - d.max() + span) / span, 0, 1).T[::-1]
    im = np.stack([np.interp(u, [0, .35, .65, 1], q) for q in ([5, 90, 230, 255], [5, 20, 90, 250], [25, 110, 60, 190])], -1)
    env = np.array([np.abs(y[a: a + len(y) // w + 1]).max() for a in c])
    strip = np.zeros((40, w, 3)) + 12
    for i, v in enumerate(env / (env.max() + 1e-9)):
        strip[int(20 - 19 * v): int(21 + 19 * v), i] = [120, 220, 200]
    return np.concatenate([im, strip])


def sheet(sounds, sr, p, cols=4):
    A = [np.pad(spec(y, sr), ((4, 4), (4, 4), (0, 0)), constant_values=60) for y in sounds]
    while len(A) % cols:
        A.append(np.zeros_like(A[0]))
    png(np.concatenate([np.concatenate(A[i: i + cols], 1) for i in range(0, len(A), cols)]), p)


if __name__ == "__main__":
    import world
    N = [("thunder", {}), ("explosion", {}), ("glass", {}), ("car", dict(dur=5, path=[[0, -45, 5], [2.2, 0, 4], [5, 60, 5]])), ("rain", dict(dur=4)), ("door", {}), ("sword", {}), ("walk", dict(ground="gravel")),
         ("fire", dict(dur=4)), ("wind", dict(dur=4)), ("water", {}), ("punch", {}), ("whoosh", {}), ("braam", {}), ("walk", {}), ("hit", dict(mat="wood")), ("place", dict(where="cafe", dur=6)), ("place", dict(where="street", dur=8)), ("dog", {}), ("cat", {})]
    sheet([world.sound(n, **k) for n, k in N], world.SR, sys.argv[1])
