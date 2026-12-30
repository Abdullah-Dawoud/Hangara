"""Give a character a mouth of its own.

A mouth is a gallery: for every sound a synthetic person made, the shape of the mouth at that moment. To dress a reading
in it, each moment of the reading looks up the shapes that person used for the same sound and moves smoothly from one to
the next. Pronunciation stays Egyptian (it comes from the reading); the person changes completely. Nothing is trained.

    python mouth.py            build the galleries (needs the local ear, once)
    Mask("M1", "SM").dress(take, feats)
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import resample_poly

from throat import H, TOP, Take

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "galleries"
LAYER = 22
BINS = np.fft.rfftfreq(512, 1 / 24000)


class Ear:
    """Which sound is being said, whoever says it: a middle layer of the local listener, 50 looks a second."""

    def __init__(self, layer=LAYER):
        from tune import Listener
        self.l, self.layer = Listener(), layer

    def __call__(self, y, sr, layers=None):
        import torch
        g = np.gcd(sr, 16000)
        x = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
        f = self.l.p(x, sampling_rate=16000, return_tensors="pt").input_features.to(self.l.dev, torch.float16)
        with torch.no_grad():
            h = self.l.m.model.encoder(f, output_hidden_states=True).hidden_states
        n = int(len(x) / 320)
        one = lambda k: h[k][0, :n].float().cpu().numpy()
        return {k: one(k) for k in layers} if layers else one(self.layer)


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def air_shape(T):
    """log strength of the air at every 5 ms (rows) on 257 frequencies, smoothed."""
    r, sr, W = np.pad(T.r, 512), T.sr, int(round(512 * T.sr / 24000))
    F = np.fft.rfftfreq(W, 1 / sr)
    w = np.hanning(W)
    o = np.empty((T.n, len(BINS)))
    for i in range(T.n):
        c = int(i * H * sr) + 512
        s = r[c - W // 2: c - W // 2 + W]
        s = np.pad(s, (0, W - len(s)))
        o[i] = np.interp(BINS, F, smooth(np.log(np.abs(np.fft.rfft(s * w)) / W + 1e-8), 5))
    return o


def shapes(T):
    """Mouth shapes of a take at 50 looks a second: tone shape and loudness, air shape and loudness, voicing."""
    F, E = T.envelope()
    A = air_shape(T)
    band = (F > 150) & (F < 4500)
    ge = E[:, band].mean(1)
    ga = A[:, (BINS > 1000) & (BINS < 9000)].mean(1)
    return F, E - ge[:, None], ge, A - ga[:, None], ga


class Gallery:
    """All the mouth shapes one person made, each with the sound it was making."""

    def __init__(self, name):
        z = np.load(OUT / f"{name}.npz")
        self.f, self.E, self.A, self.v = (z[k].astype(np.float32) for k in ("f", "E", "A", "v"))
        self.hz, self.range = float(z["hz"]), float(z["range"])

    def usual(self, X, S, voiced, keep=28, sharp=0.035):
        """How this person usually shapes the sounds X: a soft vote of the most similar moments."""
        pool = np.flatnonzero(self.v > 0.8 if voiced else self.v < 0.3)
        sim = X @ self.f[pool].T
        c = np.argpartition(-sim, keep, 1)[:, :keep]
        q = np.take_along_axis(sim, c, 1)
        w = np.exp((q - q.max(1, keepdims=True)) / sharp)
        return np.einsum("ij,ijk->ik", w / w.sum(1, keepdims=True), S[pool][c])


def stretch(E, z):
    """The same mouth, z times smaller: every resonance moves up together."""
    i = np.arange(E.shape[1]) / z
    lo = np.minimum(i.astype(int), E.shape[1] - 2)
    u = np.minimum(i - lo, 1)
    return E[:, lo] * (1 - u) + E[:, lo + 1] * u


class Mask:
    """Turns the reader into somebody else. We never copy the other person's sound: we learn how the two differ on the
    same sounds (size of the mouth, then what is left, sound by sound) and apply only the difference to the reading."""

    def __init__(self, who, reader):
        self.t, self.s = Gallery(who), Gallery(reader)
        S = self.s
        X = S.f[S.v > 0.8][::4]
        a, b = S.usual(X, S.E, True), self.t.usual(X, self.t.E, True)
        B = slice(4, 90)                                         # 200 .. 4500 Hz: where the resonances live
        cut = lambda M: smooth(M, 2, axis=1)[:, B]
        c = lambda M: M - M.mean(0) - (M - M.mean(0)).mean(1, keepdims=True)
        sizes = np.arange(0.82, 1.24, 0.01)
        fit = [np.corrcoef(c(cut(stretch(a, z))).ravel(), c(cut(b)).ravel())[0, 1] for z in sizes]
        self.size, self.fit = float(sizes[int(np.argmax(fit))]), max(fit)

    def dress(self, T, feats, much=1.0, size=None):
        F, E, ge, A, ga = shapes(T)
        n = min(len(feats), T.n // 4)
        X = unit(feats[:n] - feats[:n].mean(0))
        z = size or self.size
        dE = smooth(self.t.usual(X, self.t.E, True) - stretch(self.s.usual(X, self.s.E, True), z), 2.5, axis=1)
        dA = smooth(self.t.usual(X, self.t.A, False) - self.s.usual(X, self.s.A, False), 3, axis=1)
        t, g = np.arange(T.n) / 4, np.arange(n)
        up = lambda M, w: smooth(np.stack([np.interp(t, g, M[:, k]) for k in range(M.shape[1])], 1), w, axis=0)
        T.face = stretch(E, z) + np.clip(up(dE, 5) * much, -3, 3) + ge[:, None]
        T.skin = np.clip(up(dA, 5) * min(much, 1), -0.7, 1.1)            # consonants may change colour, never fade


def build(names, layer=LAYER):
    ear = Ear(layer)
    OUT.mkdir(exist_ok=True)
    for v in names:
        f, E, A, V, cut, hz = [], [], [], [], [], []
        for p in sorted((ROOT / "data" / "mouths").glob(f"{v}-*.wav")):
            k = OUT / f"{p.stem}-{layer}.npy"
            c = OUT / f"{p.stem}.npz"
            if not c.exists():
                y, sr = sf.read(p)
                T = Take(resample_poly(y, 24000 // np.gcd(24000, sr), sr // np.gcd(24000, sr)), 24000)
                _, e, ge, a, ga = shapes(T)
                np.savez_compressed(c, y=T.y.astype(np.float32), e=e[::4], ge=ge[::4], a=a[::4], ga=ga[::4], v=T.v[::4], l=T.l[: T.n][T.on])
            z = np.load(c)
            if not k.exists():
                np.save(k, ear(z["y"], 24000).astype(np.float16))
            X, e, ge, a, ga = np.load(k).astype(np.float32), z["e"], z["ge"], z["a"], z["ga"]
            n = min(len(X), len(ge))
            q = np.arange(n)
            loud = np.maximum(ge, ga)[q] > np.percentile(np.maximum(ge, ga), 95) - 4.5
            X = unit(X[:n] - X[:n].mean(0))
            f.append(X[loud]); E.append(e[q][loud]); A.append(a[q][loud]); V.append(z["v"][q][loud])
            hz.append(z["l"])
        hz = np.concatenate(hz) * 12
        np.savez_compressed(OUT / f"{v}.npz", f=np.concatenate(f).astype(np.float16), E=np.concatenate(E).astype(np.float16),
                            A=np.concatenate(A).astype(np.float16), v=np.concatenate(V).astype(np.float16), cut=np.array([len(x) for x in f]),
                            hz=2 ** (np.median(hz) / 12), range=np.percentile(hz, 90) - np.percentile(hz, 10))
        print("%s: %d looks, middle pitch %.0f Hz, range %.1f semitones" % (v, sum(map(len, f)), 2 ** (np.median(hz) / 12), np.percentile(hz, 90) - np.percentile(hz, 10)), flush=True)


if __name__ == "__main__":
    build(sys.argv[1:] or ["SM", "SF", "M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"])
