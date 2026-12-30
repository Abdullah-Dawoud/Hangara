"""The 82M reader (KemeTone / Nabra / Kokoro family, Apache-2.0) loaded with nothing but torch, and the judge (DistillMOS, MIT) that
stands in for a human ear while building. The judge is never needed to speak."""
import json
import sys
import types

import numpy as np

from masri import ROOT


def _quiet():
    class L:
        def __getattr__(self, k): return lambda *a, **b: None
    for n, a in (("loguru", {"logger": L()}), ("attr", {"attr": None})):
        if n not in sys.modules:
            m = types.ModuleType(n); m.__dict__.update(a); sys.modules[n] = m
    if "kokoro" not in sys.modules:
        k = types.ModuleType("kokoro"); k.__path__ = [p + "/kokoro" for p in sys.path if __import__("os").path.isdir(p + "/kokoro")]; sys.modules["kokoro"] = k


def load(weights, config=None):
    import torch
    import warnings
    warnings.filterwarnings("ignore")
    _quiet()
    from kokoro.model import KModel
    S = torch.load(weights, weights_only=True, map_location="cpu")
    fix = lambda k: k.removeprefix("module.").replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v")
    real, torch.load = torch.load, lambda *a, **k: {}
    try:
        m = KModel("x", str(config or ROOT / "open/kemetone/config.json"), "x")
    finally:
        torch.load = real
    for k, d in S.items():
        r = getattr(m, k).load_state_dict({fix(a): b for a, b in d.items()}, strict=False)
        assert not r.unexpected_keys and all(".norm." in a for a in r.missing_keys), (k, r)       # a wrong name must be heard about, not sung
    for q in m.modules():
        if hasattr(q, "weight_g"):
            torch.nn.utils.remove_weight_norm(q)
    return m.eval()


class Judge:
    """1..5: how clean and human people would call it."""
    def __init__(self):
        import torch
        _quiet()
        b = types.ModuleType("torchaudio"); sys.modules["torchaudio"] = b
        import distillmos
        del sys.modules["torchaudio"]
        self.t, self.m = torch, distillmos.ConvTransformerSQAModel().eval()

    def __call__(self, x, sr):
        from scipy.signal import resample_poly
        x = np.asarray(x, float)
        x = x.mean(1) if x.ndim > 1 else x
        g = np.gcd(sr, 16000)
        y = resample_poly(x, 16000 // g, sr // g)
        with self.t.no_grad():
            return float(self.m(self.t.tensor(y[None] / (np.abs(y).max() + 1e-9), dtype=self.t.float32)))
