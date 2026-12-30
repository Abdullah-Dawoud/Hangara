"""The human touch: a small network that polishes the larynx output.

Its ONLY input is the 16 curves. The rough audio it also reads is recomputed
from those same curves, so nothing of the original recording can leak in.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from larynx import NC, Block

N, H = 1024, 160
BINS = N // 2 + 1


class Touch(nn.Module):
    def __init__(self, larynx, d=256, n=6):
        super().__init__()
        self.lar = [larynx]              # frozen, not counted as our parameter
        self.inp = nn.Conv1d(BINS + NC, d, 1)
        self.pre = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.blocks = nn.Sequential(*[Block(d) for _ in range(n)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, BINS * 4)
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("w", torch.hann_window(N))

    def forward(self, c, return_rough=False):
        with torch.no_grad():
            rough = self.lar[0](c)
            S = torch.stft(rough, N, H, window=self.w, return_complex=True)
        T = S.shape[-1]
        cc = F.interpolate(c.transpose(1, 2), size=T, mode="linear", align_corners=True)
        x = torch.cat([(torch.log(S.abs() + 1e-3) + 2) / 3, cc * 2 - 1], 1)
        o = self.out(self.norm(self.blocks(self.pre(self.inp(x))).transpose(1, 2))).transpose(1, 2)
        gain, turn, re, im = o.chunk(4, 1)
        Y = S * torch.exp(4 * torch.tanh(gain / 4)) * torch.polar(torch.ones_like(turn), turn) + torch.complex(re, im)
        y = torch.istft(Y, N, H, window=self.w, length=rough.shape[-1])
        return (y, rough) if return_rough else y


def wn(m):
    return nn.utils.parametrizations.weight_norm(m)


class PeriodD(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        ch = [1, 16, 64, 128, 256]
        self.c = nn.ModuleList([wn(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1), (2, 0))) for i in range(4)])
        self.o = wn(nn.Conv2d(256, 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        x = F.pad(x, (0, (-x.shape[-1]) % self.p), mode="reflect")
        x = x.view(x.shape[0], 1, -1, self.p)
        fm = []
        for c in self.c:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        return self.o(x), fm


class SpecD(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.register_buffer("w", torch.hann_window(n))
        ch = [2, 32, 32, 64, 64]
        self.c = nn.ModuleList([wn(nn.Conv2d(ch[i], ch[i + 1], (7, 5) if i == 0 else (5, 3), (2, 1), (3, 2) if i == 0 else (2, 1))) for i in range(4)])
        self.o = wn(nn.Conv2d(64, 1, 3, 1, 1))

    def forward(self, x):
        S = torch.stft(x, self.n, self.n // 4, window=self.w, return_complex=True) * (2 / self.n) ** 0.5
        m = S.abs().clamp(min=1e-5)
        S = S / m * m ** 0.4
        x = torch.stack([S.real, S.imag], 1)
        fm = []
        for c in self.c:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        return self.o(x), fm


class Judge(nn.Module):
    """Tells real recordings from ours. Used in training only, never shipped."""

    def __init__(self):
        super().__init__()
        self.d = nn.ModuleList([PeriodD(p) for p in (2, 3, 5, 7, 11)] + [SpecD(n) for n in (1024, 512, 256)])

    def forward(self, x):
        r = [d(x) for d in self.d]
        return [a for a, _ in r], [f for _, f in r]
