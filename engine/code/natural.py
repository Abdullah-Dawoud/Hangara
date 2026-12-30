"""How far a sound is from anything a mouth really does. No opinion about beauty: it finds what was never seen in real speech.

strange: every moment of the sound looks for its nearest relative among untouched recordings of 12 speakers (early layers of the
local ear, where the sound itself still matters, not the words). 1.0 = as familiar as an untouched recording that is not in the set.
glide: how fast the pitch moves (95th percentile, semitones per second). wobble: pitch reversals per second.
"""
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import resample_poly

from masri import ROOT
from mouth import Ear, unit
from throat import H, pitch_of

LAY = (3, 8)
S = ROOT / "data" / "natural.npz"


class Natural:
    def __init__(self, ear=None):
        self.ear = ear or Ear()
        if not S.exists():
            P = sorted((ROOT / "data" / "mouths").glob("*.wav"))
            F = {k: [] for k in LAY}
            who = []
            for p in P:
                y, sr = sf.read(p)
                X = self.feats(y, sr)
                for k in LAY:
                    F[k].append(X[k])
                who += [p.stem] * len(X[LAY[0]])
            np.savez_compressed(S, who=np.array(who), **{f"f{k}": np.concatenate(F[k]).astype(np.float16) for k in LAY})
        z = np.load(S)
        self.who, self.F = z["who"], {k: unit(z[f"f{k}"].astype(np.float32)) for k in LAY}
        rng = np.random.default_rng(0)
        self.base = {}
        for k in LAY:                                            # an untouched line against everything but itself
            d = []
            for w in rng.choice(np.unique(self.who), 24, replace=False):
                m = self.who == w
                d.append(np.percentile(1 - (self.F[k][m] @ self.F[k][~m].T).max(1), 75))
            self.base[k] = float(np.mean(d))

    def feats(self, y, sr):
        if sr != 24000:
            g = np.gcd(24000, sr)
            y = resample_poly(y, 24000 // g, sr // g)
        y = y / (np.sqrt((y ** 2).mean()) + 1e-9) * 0.08
        X = self.ear(y, 24000, LAY)
        n = min(len(y) // 480, len(X[LAY[0]]))
        e = np.sqrt((y[: n * 480].reshape(n, 480) ** 2).mean(1))
        ok = e > 0.012
        return {k: X[k][:n][ok] for k in LAY}

    def __call__(self, y, sr):
        X = self.feats(y, sr)
        out = [np.percentile(1 - (unit(X[k]) @ self.F[k].T).max(1), 75) / self.base[k] for k in LAY]
        l, on = pitch_of(np.ascontiguousarray(y.astype(np.float64)), sr)
        l = smooth(l * 12, 1.5)
        on = np.convolve(on, np.ones(5), "same") > 4.5
        v = np.gradient(l) / H
        turn = (np.diff(np.sign(np.where(np.abs(v) > 12, v, 0))) != 0)[on[1:]].sum() / (on.sum() * H + 1e-9)
        return dict(strange=float(np.mean(out)), glide=float(np.percentile(np.abs(v[on]), 95)), wobble=float(turn))
