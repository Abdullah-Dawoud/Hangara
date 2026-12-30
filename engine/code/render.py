"""Make the 4 versions of the 10 held-out sentences, measure them, build a blind page."""
import argparse
import base64
import io
import json
import random
import re
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch

from larynx import HOP, SR, Ear, Larynx, LogMel, norm_f0
from touch import Touch

ROOT = Path(r"C:\Users\Domain\egy-larynx")
DEV = "cuda"
ap = argparse.ArgumentParser()
ap.add_argument("--page", required=True, help="where to write the listening page")
ap.add_argument("--only_equations", action="store_true")
ap.add_argument("--count", type=int, default=10)
ap.add_argument("--set", default="test", choices=["test", "train"])
ap.add_argument("--touch", default="touch.pt")
a = ap.parse_args()
s = json.load(open(ROOT / "data/arzen/split.json", encoding="utf-8"))


def pick():
    """10 sentences, chosen by transcript and length only, before hearing any result."""
    rng = random.Random(2026)
    pool = []
    for u in s[a.set]:
        if u not in s["ok"]:
            continue
        T = len(np.load(ROOT / "data/arzen/npz" / f"{u}.npz")["f0"]) / 100
        if 2.0 <= T <= 8.0:
            pool.append(u)
    laugh = [u for u in pool if "LAUGH" in s["text"][u]]
    rng.shuffle(laugh)
    rest = [u for u in pool if u not in laugh]
    rest.sort(key=lambda u: len(re.findall("[A-Za-z]", s["text"][u])) / len(s["text"][u]))
    rest = rest[: max(30, len(rest) // 2)]
    rng.shuffle(rest)
    out = laugh[: min(3, a.count)]
    ask = [u for u in rest if "؟" in s["text"][u] or "?" in s["text"][u]]
    out += ask[: max(0, min(3, a.count - len(out)))]
    out += [u for u in rest if u not in out][: a.count - len(out)]
    return out


ck = torch.load(ROOT / "ckpt/ear.pt", map_location=DEV, weights_only=True)
lar, ear, mel = Larynx().to(DEV).eval(), Ear().to(DEV).eval(), LogMel().to(DEV)
lar.load_state_dict(ck["lar"])
ear.load_state_dict(ck["ear"])
touch = None
if not a.only_equations:
    touch = Touch(lar).to(DEV).eval()
    touch.load_state_dict(torch.load(ROOT / "ckpt" / a.touch, map_location=DEV, weights_only=True))


def world(x):
    d = x.astype(np.float64)
    f0, t = pw.harvest(d, SR, f0_floor=65, f0_ceil=500)
    f0 = pw.stonemask(d, f0, t, SR)
    y = pw.synthesize(f0, pw.cheaptrick(d, f0, t, SR), pw.d4c(d, f0, t, SR), SR)[: len(d)]
    return np.pad(y, (0, len(d) - len(y))).astype(np.float32)


def level(y):
    y = y * 0.06 / (np.sqrt((y ** 2).mean()) + 1e-9)
    return np.clip(y, -0.99, 0.99)


def pitch(y):
    f0, _ = pw.harvest(y.astype(np.float64), SR, f0_floor=65, f0_ceil=500, frame_period=10.0)
    return f0


out = ROOT / "out"
out.mkdir(exist_ok=True)
ids = pick()
names = {"a": "التسجيل الأصلي", "b": "WORLD", "c": "الحنجرة بالمعادلات بس", "d": "الحنجرة مع اللمسة البشرية"}
stats = {k: [] for k in "bcd"}
items = []
torch.manual_seed(3)
for n, u in enumerate(ids, 1):
    z = np.load(ROOT / "data/arzen/npz" / f"{u}.npz")
    x, f0 = z["x"], torch.from_numpy(z["f0"])[None].to(DEV)
    with torch.no_grad():
        c = ear(torch.from_numpy(x)[None].to(DEV), norm_f0(f0))
        v = {"a": x, "b": world(x), "c": lar(c)[0].cpu().numpy()}
        if touch:
            v["d"] = touch(c)[0].cpu().numpy()
    v = {k: level(y).astype(np.float32) for k, y in v.items()}
    M = lambda y: mel(torch.from_numpy(y)[None].to(DEV))
    ref, p0 = M(v["a"]), pitch(v["a"])
    clips = {}
    for k, y in v.items():
        sf.write(out / f"{n:02d}_{k}.wav", y, SR)
        b = io.BytesIO()
        sf.write(b, y, SR, format="WAV", subtype="PCM_16")
        clips[k] = base64.b64encode(b.getvalue()).decode()
        if k != "a":
            p = pitch(y)
            m = min(len(p), len(p0))
            both = (p[:m] > 0) & (p0[:m] > 0)
            cents = 1200 * np.log2(p[:m][both] / p0[:m][both])
            stats[k].append((
                (M(y) - ref).abs().mean().item() * 8.686,
                float(np.median(np.abs(cents))) if both.any() else np.nan,
                float(((p[:m] > 0) != (p0[:m] > 0)).mean() * 100),
            ))
    order = list(v)
    random.Random(n * 77).shuffle(order)
    txt = re.sub(r"[+#]", "", s["text"][u]).replace("[LAUGHTER]", "(ضحك)")
    txt = re.sub(r"\[[A-Z]+\]", "", txt).strip()
    items.append({"n": n, "text": txt, "clips": [{"k": k, "src": clips[k]} for k in order]})

print("sentences:")
for i in items:
    print(i["n"], i["text"], "| order", "".join(c["k"] for c in i["clips"]))
print("version | spectrum error dB | pitch error cents | wrong voicing %")
for k in stats:
    if stats[k]:
        print(k, " | ".join("%.2f" % q for q in np.nanmean(np.array(stats[k]), 0)))
if touch:
    n_par = sum(p.numel() for p in touch.parameters()) + sum(p.numel() for p in lar.parameters())
    print("shipped params %.2fM = %.1f MB as fp32" % (n_par / 1e6, n_par * 4 / 1e6))

html = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
html = html.replace("/*DATA*/null", json.dumps(items, ensure_ascii=False)).replace("/*NAMES*/null", json.dumps(names, ensure_ascii=False))
Path(a.page).write_text(html, encoding="utf-8")
print("page", a.page, round(len(html) / 1e6, 1), "MB")
