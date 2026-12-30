"""Two strangers who hear only feelings, never words (open models, MIT and Apache-2.0). They judge while building; the engine never needs them."""
import json

import numpy as np

from masri import ROOT


class Heart:
    def __init__(self, names="ab", dev="cuda"):
        import torch
        import transformers
        transformers.logging.set_verbosity_error()
        self.t, self.dev, self.M = torch, dev, {}
        for n in names:
            p = ROOT / "open/feel-ear" / n
            m = transformers.AutoModelForAudioClassification.from_pretrained(str(p)).eval().to(dev)
            if n == "c":
                m = m.half()
            f = transformers.AutoFeatureExtractor.from_pretrained(str(p))
            self.M[n] = (m, f, [m.config.id2label[i].lower()[:3] for i in range(m.config.num_labels)])

    def __call__(self, x, sr=24000):
        """-> {judge: {first three letters of a feeling: chance}}"""
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        y = resample_poly(np.asarray(x, float), 16000 // g, sr // g)
        y = (y / (np.abs(y).max() + 1e-9) * .7).astype(np.float32)
        out = {}
        for n, (m, f, L) in self.M.items():
            i = f([y], sampling_rate=16000, return_tensors="pt", **({"max_length": 480000, "truncation": True, "padding": "max_length"} if n == "c" else {}))
            with self.t.no_grad():
                p = m(**{k: (v.half() if n == "c" else v).to(self.dev) for k, v in i.items()}).logits.float().softmax(-1)[0].cpu().numpy()
            out[n] = dict(zip(L, p.astype(float)))
        return out


def body(x, sr=24000):
    """What a feeling does to a voice, in numbers: pitch (Hz), its spread (semitones), the ups per second, loudness spread (dB), brightness (dB/oct), harshness"""
    import warnings
    warnings.filterwarnings("ignore")
    from keep import Wave
    w = Wave(np.asarray(x, float), sr)
    l = 12 * w.l[w.on]
    n, h = 1024, 240
    F = np.lib.stride_tricks.sliding_window_view(np.pad(np.asarray(x, float), n // 2), n)[::h] * np.hanning(n)
    P = np.abs(np.fft.rfft(F)) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    e = 10 * np.log10(P.sum(1) + 1e-12)
    on = e > e.max() - 30
    m = 10 * np.log10(P[on].mean(0) + 1e-14)
    b = [m[(f > a) & (f < 2 * a)].mean() for a in (250, 500, 1000, 2000, 4000)]
    return dict(hz=2 ** (np.median(l) / 12), wide=np.percentile(l, 95) - np.percentile(l, 5), move=np.abs(np.diff(l)).mean() * 10, loud=e[on].std(), tilt=np.polyfit(range(5), b, 1)[0], air=b[4] - b[0])
