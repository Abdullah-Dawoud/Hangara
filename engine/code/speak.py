"""Text to speech, end to end: letters -> 16 curves -> larynx -> human touch."""
import argparse
import base64
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from larynx import SR, Larynx, LogMel
from align_hmm import Letters, cut, feats
from player import Player, encode
from touch import Touch

ROOT = Path(r"C:\Users\Domain\egy-larynx")
TEXTS = [
    "أهلا", "شكرا", "ماشي", "إزيك؟",
    "إزيك عامل إيه؟",
    "أنا كويس، إنت أخبارك إيه؟",
    "طيب إنت بتحب تسمع أغاني إيه؟",
    "النهارده الجو حلو أوي.",
    "عايز أشرب قهوة وأقعد مع صحابي.",
    "إيه ده! إنت جيت إمتى؟",
]


def plain(t):
    return re.sub(r"[^\w ]", "", re.sub("[أإآ]", "ا", t)).strip()


ap = argparse.ArgumentParser()
ap.add_argument("--player", default="player_v2_best.pt")
ap.add_argument("--page")
ap.add_argument("--takes", type=int, default=2)
ap.add_argument("--calm", type=float, default=0.7)
ap.add_argument("--dev", default="cuda")
ap.add_argument("--guide", type=float, default=2.0)
a = ap.parse_args()
lar = Larynx().to(a.dev).eval()
lar.load_state_dict(torch.load(ROOT / "ckpt/ear.pt", map_location=a.dev, weights_only=True)["lar"])
touch = Touch(lar).to(a.dev).eval()
touch.load_state_dict(torch.load(ROOT / "ckpt/touch_20k.pt", map_location=a.dev, weights_only=True))
w = torch.load(ROOT / "ckpt" / a.player, map_location=a.dev, weights_only=True)
play = Player(w["spk.weight"].shape[0]).to(a.dev).eval()
play.load_state_dict(w)
mel = LogMel().to(a.dev)
s = json.load(open(ROOT / "data/arzen/split.json", encoding="utf-8"))
seen = [plain(s["text"][u]) for u in s["train"]]
others = [s["text"][u] for u in s["test"] if 8 < len(encode(s["text"][u])) < 45][:30]


judge = Letters().to(a.dev).eval()
judge.load_state_dict(torch.load(ROOT / "ckpt/letters.pt", map_location=a.dev, weights_only=True))


@torch.no_grad()
def fit(y, text):
    """How well the sound matches the letters, by the separate aligner."""
    x = feats(mel, y)[None]
    ids = torch.tensor([encode(text)], device=a.dev)
    if ids.shape[1] >= x.shape[1]:
        return -1e9
    return cut(judge, ids, torch.tensor([ids.shape[1]], device=a.dev), x, torch.tensor([x.shape[1]], device=a.dev), 0)[0].item()


out = ROOT / "spoken"
out.mkdir(exist_ok=True)
items, sound, spent = [], 0.0, 0.0
for i, t in enumerate(TEXTS, 1):
    clips, info = [], []
    for k in range(a.takes):
        torch.manual_seed(k)
        t0 = time.perf_counter()
        with torch.no_grad():
            c, dur = play.speak(t, 0, calm=a.calm, guide=a.guide, seed=100 * i + k)
            y = touch(c)[0].cpu().numpy()
        spent += time.perf_counter() - t0
        sound += len(y) / SR
        own = fit(y, t)
        rank = 1 + sum(fit(y, o) > own for o in others)
        y = np.clip(y * 0.07 / (np.sqrt((y ** 2).mean()) + 1e-9), -0.99, 0.99).astype(np.float32)
        sf.write(out / f"{i:02d}_{k + 1}.wav", y, SR)
        b = io.BytesIO()
        sf.write(b, y, SR, format="WAV", subtype="PCM_16")
        clips.append(base64.b64encode(b.getvalue()).decode())
        info.append("%.1fs rank %d/%d" % (len(y) / SR, rank, len(others) + 1))
    inside = sum(plain(t) in q for q in seen)
    print(i, t, "|", "; ".join(info), "| exact phrase in training clips:", inside)
    items.append({"n": i, "text": t, "clips": clips})
print("speed on %s: %.1fx real time" % (a.dev, sound / spent))
if a.page:
    html = Path(__file__).with_name("speak.html").read_text(encoding="utf-8")
    Path(a.page).write_text(html.replace("/*DATA*/null", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
