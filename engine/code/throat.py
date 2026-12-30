"""A clean throat: the voice is taken apart into pure tones and air, and the tones are played again.

Every voiced moment is a stack of tones on one moving pitch. The microscope rides on that pitch, so each tone stands
still and its strength and phase can be read exactly. To act, only the pitch line and the strengths are redrawn; the
tones stay pure. Air (s, sh, kh, bursts) is kept as it was, and what lies between the tones - the buzz - is turned down.
Nothing is ever added: no synthetic breath, no noise, no cut and paste.
"""
import numpy as np
import pyworld as pw
from scipy.ndimage import gaussian_filter1d as smooth, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

H = 0.005
TOP = 11000


def pitch_of(y, sr):
    z = np.ascontiguousarray(resample_poly(y, 1, 2)) if sr >= 22000 else y               # pitch lives low: half the samples, a third of the work
    f, t = pw.harvest(z, sr // 2 if sr >= 22000 else sr, f0_floor=65, f0_ceil=520, frame_period=H * 1000)
    f = pw.stonemask(y, f, t, sr)
    on = f > 0
    # islands shorter than 25 ms are mistakes; holes shorter than 15 ms are not real silences
    for want, size in ((False, 3), (True, 5)):
        e = np.flatnonzero(np.diff(np.r_[2, on.astype(int), 2]))
        for a, b in zip(e[:-1], e[1:]):
            if on[a] == want and b - a < size and a > 0 and b < len(on):
                on[a:b] = not want
    good = f > 0
    l = np.interp(np.arange(len(f)), np.flatnonzero(good), np.log2(f[good]))
    # one wrong octave inside a word is heard as a croak: pull lonely jumps back to their neighbourhood
    from scipy.ndimage import median_filter
    m = median_filter(l, 21)
    l = np.where(np.abs(l - m) > 0.45, l - np.round(l - m), l)
    l = np.where(np.abs(l - m) > 0.35, m, l)
    return smooth(l, 1.2), on


class Take:
    """One recording, taken apart. l pitch (log2 Hz), v how voiced, A/P strength and phase of every tone, r the air."""

    def __init__(self, y, sr):
        y = np.r_[np.zeros(int(0.03 * sr)), y.astype(np.float64), np.zeros(int(0.03 * sr))]
        y = np.ascontiguousarray(sosfiltfilt(butter(2, 60, "high", fs=sr, output="sos"), y / (np.abs(y).max() + 1e-9)))
        self.y, self.sr = y, sr
        self.l, on = pitch_of(y, sr)
        n = self.n = min(len(self.l), int(len(y) / sr / H))
        self.l, on = self.l[:n], on[:n]
        self.K = int(TOP / 2 ** self.l.min())
        s = np.arange(len(y))
        for _ in range(2):                                       # read, correct the pitch by what tone 1 drifts, read again
            f = np.interp(s / sr / H, np.arange(n), 2 ** self.l)
            ph = np.cumsum(f) / sr
            Z = self._read(ph, f, on)
            d = np.unwrap(np.angle(Z[:, 0])) / (2 * np.pi)
            d = np.where(on, d, np.nan)
            step = np.gradient(d) / H                            # Hz the guess was off
            step = np.where(np.isfinite(step), step, 0)
            fix = np.clip(smooth(step, 2), -6, 6)
            new = np.log2(np.maximum(2 ** self.l + fix * on, 50))
            if _ == 0:
                self.l = new
        self.Z, self.ph = Z, ph
        self.v = smooth(on.astype(float), 1.0) * smooth(on.astype(float), 0.7)
        self.on = on
        v = np.interp(s / sr / H, np.arange(n), self.v)
        self.r = y - self._play(Z * self.v[:, None], ph)         # what the tones do not explain

    def _read(self, ph, f, on):
        y, sr, n = self.y, self.sr, self.n
        Z = np.zeros((n, self.K), complex)
        k = np.arange(1, self.K + 1)
        for i in range(n):
            c = int(i * H * sr)
            if not on[max(0, i - 2): i + 3].any() or c >= len(y):
                continue
            q = int(1.5 * sr / f[c]) + 2
            a, b = max(0, c - q), min(len(y), c + q)
            u = ph[a:b] - ph[c]
            w = np.where(np.abs(u) < 1.5, 0.5 + 0.5 * np.cos(2 * np.pi * u / 3), 0) * f[a:b]
            K = min(self.K, int(min(TOP, sr / 2 - 300) / f[c]))
            e = np.exp(-2j * np.pi * ph[a:b])                    # each tone is the one before it turned once more: no new cosines
            Z[i, :K] = 2 * np.cumprod(np.broadcast_to(e, (K, len(e))), 0) @ (w * y[a:b]) / (w.sum() + 1e-12)
        return Z

    def _play(self, Z, ph):
        """Stack the tones. Z: frames x tones (complex), ph: turns of the folds at every sample."""
        t = np.arange(len(ph)) / self.sr / H
        x, g = np.zeros(len(ph)), np.arange(len(Z))
        for k in range(Z.shape[1]):
            if np.abs(Z[:, k]).max() < 1e-6:
                continue
            a = 2 * np.pi * (k + 1) * ph
            x += np.interp(t, g, Z[:, k].real) * np.cos(a) - np.interp(t, g, Z[:, k].imag) * np.sin(a)
        return x

    def envelope(self):
        """log strength of the mouth at 0..TOP Hz, for every frame (so it can be read at any new pitch)."""
        F = np.arange(0, TOP + 1, 50.0)
        if getattr(self, "face", None) is not None:              # a character lent this reading its own mouth
            return F, self.face
        E = np.full((self.n, len(F)), -12.0)
        for i in np.flatnonzero(self.v > 0.01):
            f = 2 ** self.l[i]
            m = np.abs(self.Z[i]) > 0
            if m.sum() < 3:
                continue
            fk = f * np.arange(1, self.K + 1)[m]
            E[i] = np.interp(F, np.r_[0, fk], np.log(np.abs(self.Z[i][m]) + 1e-7)[np.r_[0, np.arange(m.sum())]])
        return F, E

    def play(self, src, l, size=1.0, eq=None, amp=None, clean=0.75, air=1.0):
        """src: which old frame is heard at each new 5 ms step; l: new pitch there (log2 Hz); size: >1 smaller mouth;
        eq(F, i) -> dB; amp: gain; clean: how much of the in-between buzz is removed; air: gain of consonants."""
        sr, N = self.sr, len(src)
        F, E = self.envelope()
        lo = np.clip(np.floor(src).astype(int), 0, self.n - 2)
        w = np.clip(src - lo, 0, 1)
        mix = lambda M: M[lo] * (1 - w)[:, None] + M[lo + 1] * w[:, None]
        En = mix(E)
        f = 2 ** l
        size = np.broadcast_to(size, N)
        amp = np.ones(N) if amp is None else amp
        K = int(TOP / f.min())
        old = np.abs(self.Z) + 1e-9
        turn = self.Z / old                                      # phase of tone k, freed from the shift of the whole pulse
        base = np.exp(-1j * np.angle(self.Z[:, :1]) * np.arange(1, self.K + 1))
        P = turn * base
        P = np.where(old > 2e-9, P, 1)
        # a deeper voice needs more tones than were heard: mirror the spread of phases, never line them up (that clicks)
        most = np.where(self.v > 0.01, np.maximum((old > 2e-9).sum(1), 2), 2)
        q, m = np.arange(max(K, self.K))[None], most[:, None] - 1
        q = np.where(q <= m, q, np.abs((q - m) % (2 * m) - m))
        P = np.take_along_axis(P, np.clip(q, 0, self.K - 1), 1)
        Pn = mix(P)
        Pn = Pn / (np.abs(Pn) + 1e-6)
        v = np.interp(src, np.arange(self.n), self.v)
        Zn = np.zeros((N, K), complex)
        k = np.arange(1, K + 1)
        comp = 0.5 * np.log(f / 2 ** np.interp(src, np.arange(self.n), self.l))        # fewer tones, same loudness
        for i in np.flatnonzero(v > 0.01):
            q = k * f[i]
            a = np.interp(q / size[i], F, En[i]) + comp[i]
            if eq is not None:
                a = a + eq(q, i) * 0.11513
            Zn[i] = np.exp(a) * v[i] * Pn[i, :K] * np.clip((TOP - q) / 500, 0, 1)
        n = int(N * H * sr)
        t = np.arange(n) / sr / H
        ph = np.cumsum(np.interp(t, np.arange(N), f)) / sr
        x = self._play(Zn, ph)
        x += self._air(src, l, size, clean, air, n, v)
        return x * np.interp(t, np.arange(N), amp)

    def _air(self, src, l, size, clean, air, n, v):
        """The rest, moved in time. Inside vowels its low part is buzz and is turned down; consonants pass untouched."""
        sr, r = self.sr, self.r
        W, hop = 512, 128
        o = np.zeros(n + 2 * W)
        w = np.hanning(W + 1)[:-1]
        F = np.fft.rfftfreq(W, 1 / sr)
        g = np.arange(len(src))
        for c in range(0, n + hop, hop):
            i = min(c / sr / H, len(src) - 1)
            a = int(np.interp(i, g, src) * H * sr) - W // 2
            if a < 0 or a + W > len(r):
                continue
            X = np.fft.rfft(r[a: a + W] * w)
            vo = np.interp(i, g, v)
            keep = 1 - clean * vo * (1 - 0.55 * np.clip((F - 3000) / 3000, 0, 1))
            z = np.interp(i, g, size)
            if abs(z - 1) > 0.01:                                # the same mouth for the air
                m = smooth(np.log(np.abs(X) + 1e-7), 6)
                keep = keep * np.exp(np.clip(np.interp(F / z, F, m) - m, -2.5, 2.5) * (1 - 0.0 * vo))
            if getattr(self, "skin", None) is not None:
                keep = keep * np.exp(self.skin[min(int(round(np.interp(i, g, src))), len(self.skin) - 1)])
            o[c: c + W] += np.fft.irfft(X * keep * air, W) * w
        return o[W // 2: W // 2 + n] / ((w ** 2).sum() / hop)


def level(x, sr, target=0.1):
    """Even loudness and a soft ceiling, without squashing the tone."""
    a = np.sqrt(uniform_filter1d(x ** 2, int(0.4 * sr)).clip(0))
    x = x * target / (np.sqrt((x[a > a.max() * 0.2] ** 2).mean()) + 1e-9)
    p = uniform_filter1d(np.maximum.reduce([np.abs(np.roll(x, s)) for s in range(-96, 97, 24)]), 192)
    return x * np.minimum(1, 0.89 / np.maximum(p, 1e-6))
