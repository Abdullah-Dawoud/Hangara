"""The larynx: a differentiable formant synthesizer driven by 16 curves.

No speech is learned in here. Sound = (pulses + breath) through a mouth made of
resonances, plus hiss for consonants. The only trainable numbers are a handful
of constants that never change over time (upper resonances and microphone EQ).

Curves are stored normalised to 0..1, at 100 frames per second.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
HOP = 160            # 10 ms per control frame
WIN = 400            # 25 ms filter window
STEP = 80            # 5 ms filter update
NFFT = 1024

# name, low, high, scale
CONTROLS = [
    ("f0", 60.0, 500.0, "log"),        # pitch, Hz
    ("voice", -60.0, 12.0, "db"),      # vocal fold strength
    ("breath", -70.0, 6.0, "db"),      # air through the whole mouth (h, whisper)
    ("hiss", -70.0, 12.0, "db"),       # friction at the tongue or lips (s, sh, f)
    ("burst", -70.0, 6.0, "db"),       # flat noise (p, b, t releases)
    ("tilt", 0.0, 0.97, "lin"),        # soft voice to bright voice
    ("f1", 180.0, 1100.0, "log"),      # mostly jaw opening
    ("f2", 550.0, 2700.0, "log"),      # mostly tongue front/back
    ("f3", 1400.0, 3500.0, "log"),     # mostly lips and tongue tip
    ("f4", 2700.0, 4600.0, "log"),
    ("b1", 35.0, 500.0, "log"),
    ("b2", 45.0, 600.0, "log"),
    ("b3", 60.0, 800.0, "log"),
    ("nasal", 270.0, 2200.0, "log"),   # nose: zero cancels the pole when = 270
    ("hiss_f", 900.0, 7600.0, "log"),  # where the friction noise sits
    ("hiss_w", 250.0, 3500.0, "log"),  # how wide it is
]
NAMES = [c[0] for c in CONTROLS]
NC = len(CONTROLS)
assert NC == 16


def denorm(c):
    """0..1 curves (B, T, 16) to physical units."""
    out = {}
    for i, (name, lo, hi, kind) in enumerate(CONTROLS):
        x = c[..., i]
        if kind == "log":
            out[name] = lo * torch.exp(x * math.log(hi / lo))
        else:
            out[name] = lo + (hi - lo) * x
    return out


def norm_f0(f0):
    lo, hi = CONTROLS[0][1:3]
    return (torch.log(f0.clamp(lo, hi) / lo) / math.log(hi / lo))


def amp(db):
    # -60 dB and below fades to true silence
    return 10 ** (db / 20) * torch.sigmoid((db + 56) / 2)


def resp(x, step_t):
    """Linear interpolation of (B, T, C) curves to step_t frames."""
    return F.interpolate(x.transpose(1, 2), size=step_t, mode="linear", align_corners=True).transpose(1, 2)


class Larynx(nn.Module):
    def __init__(self):
        super().__init__()
        f = torch.arange(NFFT // 2 + 1) * SR / NFFT
        self.register_buffer("freq", f)
        w = 2 * math.pi * f / SR
        self.register_buffer("z1", torch.polar(torch.ones_like(w), -w))
        self.register_buffer("z2", torch.polar(torch.ones_like(w), -2 * w))
        self.register_buffer("win", torch.hann_window(WIN, periodic=True))
        # Constants of the speaker and microphone: fixed for every sentence
        self.hi_f = nn.Parameter(torch.tensor([4700.0, 5700.0, 6700.0, 7600.0]) / 1000)
        self.hi_b = nn.Parameter(torch.log(torch.tensor([300.0, 400.0, 500.0, 600.0])))
        self.eq_voice = nn.Parameter(torch.zeros(24))
        self.eq_noise = nn.Parameter(torch.zeros(24))
        mel_pos = torch.log(1 + f / 700)
        self.register_buffer("eq_pos", mel_pos / mel_pos[-1] * 23)

    def eq(self, p):
        i = self.eq_pos.floor().long().clamp(max=22)
        t = self.eq_pos - i
        return torch.exp(p[i] * (1 - t) + p[i + 1] * t)

    def reson(self, fc, bw):
        """Second-order resonator with gain 1 at 0 Hz. fc, bw: (...,) in Hz."""
        r = torch.exp(-math.pi * bw / SR)
        b = 2 * r * torch.cos(2 * math.pi * fc / SR)
        c = -r * r
        a = 1 - b - c
        den = 1 - b[..., None] * self.z1 - c[..., None] * self.z2
        return a[..., None] / den

    def pulses(self, f0, n):
        """Band-limited pulse train following f0 (B, T)."""
        f = F.interpolate(f0[:, None], size=n, mode="linear", align_corners=True)[:, 0]
        ph = torch.cumsum(2 * math.pi * f.double() / SR, dim=1)
        ph = (ph + 2 * math.pi * torch.rand(f.shape[0], 1, device=f.device, dtype=torch.double)) % (2 * math.pi)
        k = torch.floor((SR / 2 - 100) / f.double())
        half = ph / 2
        s = torch.sin(half)
        s = torch.where(s.abs() < 1e-5, torch.full_like(s, 1e-5), s)
        train = torch.sin((k + 0.5) * ph) / (2 * s) - 0.5
        return (train / torch.sqrt(k / 2)).float()       # unit power

    def filt(self, x, h):
        """Time-varying filter by overlap-add. x (B, N), h (B, S, F) complex."""
        n = x.shape[1]
        pad = F.pad(x, (WIN // 2, WIN // 2 + STEP))
        fr = pad.unfold(1, WIN, STEP)[:, : h.shape[1]] * self.win
        y = torch.fft.irfft(torch.fft.rfft(fr, NFFT) * h, NFFT)
        total = STEP * (h.shape[1] - 1) + NFFT
        out = F.fold(y.transpose(1, 2), (1, total), (1, NFFT), stride=(1, STEP))[:, 0, 0]
        out = out / (WIN / STEP / 2)
        out = out[:, WIN // 2 : WIN // 2 + n]
        return F.pad(out, (0, n - out.shape[1]))

    def filters(self, p):
        """Physical curves to the voice filter and the noise filter."""
        mouth = 1.0
        for k, b in (("f1", p["b1"]), ("f2", p["b2"]), ("f3", p["b3"])):
            mouth = mouth * self.reson(p[k], b)
        mouth = mouth * self.reson(p["f4"], torch.full_like(p["f4"], 250.0))
        for i in range(4):
            mouth = mouth * self.reson(self.hi_f[i] * 1000, self.hi_b[i].exp())
        # Nose: fixed pole at 270 Hz, moving zero
        pole = self.reson(torch.full_like(p["nasal"], 270.0), torch.full_like(p["nasal"], 100.0))
        zero = self.reson(p["nasal"], torch.full_like(p["nasal"], 100.0))
        mouth = mouth * pole / zero

        a = p["tilt"][..., None]
        glottis = (1 - a) / (1 - a * self.z1)
        radiation = 1 - 0.6 * self.z1
        h_voice = amp(p["voice"])[..., None] * glottis * radiation * mouth * self.eq(self.eq_voice)
        h_breath = amp(p["breath"])[..., None] * radiation * mouth
        bump = torch.exp(-0.5 * ((self.freq - p["hiss_f"][..., None]) / p["hiss_w"][..., None]) ** 2)
        h_noise = (h_breath + amp(p["hiss"])[..., None] * bump + amp(p["burst"])[..., None]) * self.eq(self.eq_noise)
        return h_voice, h_noise

    def forward(self, c):
        """c: (B, T, 16) in 0..1. Returns (B, T*HOP) audio."""
        B, T, _ = c.shape
        n = T * HOP
        src = self.pulses(denorm(c)["f0"].detach(), n)
        noise = torch.randn(B, n, device=c.device)
        h_voice, h_noise = self.filters(denorm(resp(c, n // STEP + 1)))
        return 0.1 * (self.filt(src, h_voice) + self.filt(noise, h_noise))

    def heard(self, c, fb):
        """What a listener gets from the curves, by formula: log mel power, no audio made."""
        v, n = self.filters(denorm(c))
        p = v.real ** 2 + v.imag ** 2 + n.real ** 2 + n.imag ** 2
        return 0.5 * torch.log(torch.einsum("mf,btf->btm", fb, p) + 1e-5)


class LogMel(nn.Module):
    def __init__(self, n_mels=80, n_fft=1024, hop=HOP):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("w", torch.hann_window(n_fft))
        f = torch.linspace(0, SR / 2, n_fft // 2 + 1)
        m = lambda x: 2595 * torch.log10(1 + x / 700)
        pts = 700 * (10 ** (torch.linspace(m(torch.tensor(30.0)), m(torch.tensor(SR / 2)), n_mels + 2) / 2595) - 1)
        up = (f[None] - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
        dn = (pts[2:, None] - f[None]) / (pts[2:] - pts[1:-1])[:, None]
        self.register_buffer("fb", torch.minimum(up, dn).clamp(min=0))

    def forward(self, x):
        """(B, N) to (B, n_mels, N // hop)."""
        x = F.pad(x[:, None], (self.n_fft // 2, self.n_fft // 2), mode="reflect")[:, 0]
        s = torch.stft(x, self.n_fft, self.hop, window=self.w, center=False, return_complex=True).abs()
        return torch.log(torch.einsum("mf,bft->bmt", self.fb, s).clamp(min=1e-4))[..., : x.shape[-1] // self.hop - self.n_fft // self.hop]


def spec_loss(x, y, ffts=(2048, 1024, 512, 256, 128)):
    tot = 0.0
    for n in ffts:
        w = torch.hann_window(n, device=x.device)
        X = torch.stft(x, n, n // 4, window=w, return_complex=True).abs()
        Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
        g = (2 / n) ** 0.5
        X, Y = X * g, Y * g
        tot = tot + (X - Y).abs().mean() / Y.mean().clamp(min=1e-3) + (torch.log(X + 3e-3) - torch.log(Y + 3e-3)).abs().mean()
    return tot / len(ffts)


class Block(nn.Module):
    def __init__(self, d, mult=3, k=7):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.LayerNorm(d)
        self.a = nn.Linear(d, d * mult)
        self.b = nn.Linear(d * mult, d)
        self.g = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, x):
        y = self.norm(self.dw(x).transpose(1, 2))
        return x + (self.g * self.b(F.gelu(self.a(y)))).transpose(1, 2)


class Ear(nn.Module):
    """Listens to audio and guesses the 16 curves. Pitch comes from WORLD."""

    def __init__(self, d=256, n=6):
        super().__init__()
        self.mel = LogMel()
        self.inp = nn.Conv1d(81, d, 5, padding=2)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(n)])
        self.out = nn.Conv1d(d, NC - 1, 1)

    def forward(self, audio, f0n):
        """audio (B, T*HOP), f0n (B, T) normalised pitch. Returns (B, T, 16)."""
        m = self.mel(audio)
        T = min(m.shape[-1], f0n.shape[1])
        x = torch.cat([(m[..., :T] + 5) / 4, f0n[:, None, :T] * 2 - 1], 1)
        o = torch.sigmoid(self.out(self.blocks(self.inp(x)))).transpose(1, 2)
        return torch.cat([f0n[:, :T, None], o], -1)


def babble(B, T, device):
    """Random but smooth mouth movements: free training data."""
    def traj(rate_lo, rate_hi, lo=0.0, hi=1.0):
        n = max(2, int(T / 100 * (rate_lo + (rate_hi - rate_lo) * torch.rand(1).item())) + 2)
        k = lo + (hi - lo) * torch.rand(B, 1, n, device=device)
        return F.interpolate(k, size=T, mode="linear", align_corners=True)[:, 0]

    def gate(rate, p_on):
        n = max(2, int(T / 100 * rate) + 2)
        k = (torch.rand(B, 1, n, device=device) < p_on).float()
        g = F.interpolate(k, size=T, mode="nearest")
        return F.avg_pool1d(F.pad(g, (2, 2), mode="replicate"), 5, 1)[:, 0]

    c = torch.zeros(B, T, NC, device=device)
    base = torch.rand(B, 1, device=device) * 0.5 + 0.1
    c[..., 0] = (base + 0.25 * (traj(1, 5) - 0.5)).clamp(0, 1)
    ranges = {"tilt": (0.2, 1), "b1": (0, 0.7), "b2": (0, 0.7), "b3": (0, 0.7)}
    for i, name in enumerate(NAMES[1:], 1):
        lo, hi = ranges.get(name, (0.0, 1.0))
        c[..., i] = traj(3, 12, lo, hi)
    on = {"voice": (4, 0.7, 0.55), "breath": (4, 0.5, 0.35), "hiss": (6, 0.35, 0.45), "burst": (8, 0.2, 0.3)}
    for name, (rate, p, floor) in on.items():
        i = NAMES.index(name)
        c[..., i] = gate(rate, p) * (floor + (1 - floor) * c[..., i])
    c[..., NAMES.index("nasal")] *= gate(4, 0.3)
    return c
