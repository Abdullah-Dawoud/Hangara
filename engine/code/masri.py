"""Egyptian voice engine: one call, feelings written inside the text.

    python masri.py "[همس] تعالى هنا [فرح] كسبنا!" out.wav

Feelings are moves on the 16 curves (pitch, breath, brightness, speed), not
learned acting. They change how a sentence is played, on any text.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from align_hmm import Letters, cut, feats
from larynx import CONTROLS, NAMES, SR, Larynx, LogMel
from player import encode, load_player
from touch import Touch

ROOT = Path(__file__).resolve().parent.parent
I = {n: i for i, n in enumerate(NAMES)}
SPAN = {n: (hi - lo) for n, lo, hi, k in CONTROLS if k != "log"}
SEMI = math.log(2) / 12 / math.log(CONTROLS[0][2] / CONTROLS[0][1])

# p pitch (semitones), r melody range, s speed, v volume dB, b breath dB, t darkness
BASE = dict(p=0.0, r=1.0, s=1.0, v=0.0, b=0.0, t=0.0, w=0.0, role=None)
MOODS = {
    ("عادي", "normal"): {},
    ("فرح", "happy"): dict(p=2.5, r=1.4, s=1.07, v=1, t=-0.06),
    ("حماس", "excited"): dict(p=4, r=1.6, s=1.15, v=3, t=-0.1),
    ("غضب", "angry"): dict(p=2, r=1.3, s=1.1, v=5, t=-0.15),
    ("حزن", "sad"): dict(p=-2, r=0.6, s=0.85, v=-3, b=5, t=0.05),
    ("تعب", "tired"): dict(p=-3, r=0.5, s=0.8, v=-3, b=8, t=0.06),
    ("خوف", "scared"): dict(p=3, r=0.8, s=1.12, v=-2, b=8),
    ("دهشة", "surprised"): dict(p=4, r=1.8, s=0.97, v=2),
    ("سخرية", "sarcastic"): dict(p=-1, r=1.6, s=0.85),
    ("حنية", "tender"): dict(p=-1, r=0.8, s=0.9, v=-3, b=6, t=0.05),
    ("همس", "whisper"): dict(s=0.92, v=-8, w=1),
}
MOOD = {n: m for ns, m in MOODS.items() for n in ns}
# Imaginary people: whose schooling to lean on, then (pitch, mouth size, haste). Nobody real is copied.
CAST = {
    ("راجل", "man"): (0, (0.0, 0.0, 0.0)),
    ("تخين", "deep"): (0, (-0.7, -0.7, -0.2)),
    ("شاب", "youth"): (0, (0.6, 0.4, 0.2)),
    ("ست", "woman"): (0, (1.0, 1.0, 0.0)),
    ("عجوز", "old"): (0, (-0.4, -0.4, -1.0)),
}
ROLE = {n: ns[1] for ns in CAST for n in ns}
PLAY = {ns[1]: q for ns, q in CAST.items()}
SOUNDS = {"ضحك": "[LAUGHTER]", "laugh": "[LAUGHTER]", "ممم": "[HUM]", "hum": "[HUM]", "اا": "[HES]", "uh": "[HES]"}


def parse(text):
    """'[فرح p+2] كلام [0.5] [ضحك] كلام' to a list of (settings, words) and pauses."""
    out, now, buf, bad = [], dict(BASE), "", []

    def flush():
        nonlocal buf
        if len(encode(buf)) > 2:
            for part in re.findall(r"[^.!?؟\n]+[.!?؟\n]*", buf):
                if len(encode(part)) > 2:
                    out.append((dict(now), part))
        buf = ""

    for tok in re.split(r"(\[[^\]]*\])", text):
        if not tok.startswith("["):
            buf += tok
            continue
        body = tok[1:-1].strip().lower()
        if body in SOUNDS:
            buf += f" {SOUNDS[body]} "
        elif re.fullmatch(r"\d+(\.\d+)?", body):
            flush()
            out.append((None, min(float(body), 10.0)))
        else:
            flush()
            words = body.split()
            if words and words[0] in ROLE:       # a new speaker starts with a normal mood
                now = {**BASE, "role": ROLE[words.pop(0)]}
            if words and words[0] in MOOD:       # a new mood keeps the speaker
                now = {**BASE, **MOOD[words.pop(0)], "role": now["role"]}
            for w in words:
                m = re.fullmatch(r"([prsvbt])([+-]?\d+(?:\.\d+)?)", w)
                if m:
                    now[m[1]] = float(m[2]) if m[1] in "rs" else now[m[1]] + float(m[2])
                else:
                    bad.append(w)
    flush()
    return out, bad


def play_mood(c, m):
    c = c.clone()
    f = c[..., 0]
    mid = f.median()
    c[..., 0] = mid + (f - mid) * min(max(m["r"], 0.0), 2.5) + m["p"] * SEMI
    c[..., I["tilt"]] += m["t"] / SPAN["tilt"]
    if m["w"]:
        # Whisper: vocal folds off, their strength handed to the breath
        lo_v, lo_b = CONTROLS[I["voice"]][1], CONTROLS[I["breath"]][1]
        voice = c[..., I["voice"]] * SPAN["voice"] + lo_v
        breath = (voice - 14 - lo_b) / SPAN["breath"]
        c[..., I["breath"]] = torch.maximum(c[..., I["breath"]], breath)
        c[..., I["voice"]] = 0
    else:
        c[..., I["breath"]] += m["b"] / SPAN["breath"]
    return c.clamp(0, 1)


class Voice:
    def __init__(self, dev="cpu", player="player_v5_best.pt", who=None, takes=1, pace=0.7, turn=(0.0, 0.0, 0.0), **knobs):
        self.turn = turn
        self.knobs = {"calm": 0.25, "guide": 3.0, **knobs}
        self.takes, self.pace, self.mel = takes, pace, LogMel().to(dev)
        load = lambda n: torch.load(ROOT / "ckpt" / n, map_location=dev, weights_only=True)
        self.dev, lar, w = dev, Larynx().to(dev).eval(), load(player)
        # Each player remembers which ear and touch it was schooled with
        note = ROOT / "ckpt" / player.replace("_best", "").replace(".pt", "_names.json")
        note = json.load(open(note)) if note.exists() else {}
        note = note if isinstance(note, dict) else {"names": note}
        lar.load_state_dict(load(note.get("ear", "ear.pt"))["lar"])
        self.lar, self.touch = lar, Touch(lar).to(dev).eval()
        self.touch.load_state_dict(load(note.get("touch", "touch_20k.pt")))
        self.play = load_player(w)
        self.who = note["names"].index(who) if who else 0
        self.judge = Letters().to(dev).eval()
        self.judge.load_state_dict(load("letters.pt"))

    @torch.no_grad()
    def best(self, t, speed, seed, role=None):
        """Say it several times silently, keep the take whose letters are clearest."""
        top = None
        who, turn = PLAY[role] if role else (self.who, self.turn)
        for k in range(self.takes):
            torch.manual_seed(seed + k)
            c, _ = self.play.speak(t, who, turn=turn, **self.knobs, speed=speed * self.pace, seed=seed + 7919 * k)
            if self.takes == 1:
                return c
            x = feats(self.mel, self.lar(c)[0].cpu().numpy())[None]
            ids = torch.tensor([encode(t)], device=self.dev)
            s = cut(self.judge, ids, torch.tensor([ids.shape[1]], device=self.dev), x,
                    torch.tensor([x.shape[1]], device=self.dev), 0)[0].item()
            if top is None or s > top[0]:
                top = s, c
        return top[1]

    @torch.no_grad()
    def render(self, text, seed=0):
        """Text with [tags] to (audio, unknown tags)."""
        parts, bad = parse(text)
        gap = np.zeros(int(0.09 * SR), np.float32)
        out = []
        for i, (m, t) in enumerate(parts):
            if m is None:
                out.append(np.zeros(int(t * SR), np.float32))
                continue
            torch.manual_seed(seed + i)
            c = self.best(t, min(max(m["s"], 0.4), 2.5), seed + 31 * i, m["role"])
            c = play_mood(c, m)
            y = (self.lar(c) if m["w"] else self.touch(c))[0].cpu().numpy()
            y = y * 0.07 / (np.sqrt((y ** 2).mean()) + 1e-6) * 10 ** (min(max(m["v"], -30), 9) / 20)
            k = min(160, len(y) // 4)
            y[:k] *= np.linspace(0, 1, k)
            y[-k:] *= np.linspace(1, 0, k)
            out += [y, gap]
        if not out:
            raise ValueError("no words to say")
        y = np.concatenate(out).astype(np.float32)
        return y / max(1.0, np.abs(y).max() / 0.97), bad

    def say(self, text, file=None, seed=0):
        """Write a WAV without overwriting. Returns one short line."""
        y, bad = self.render(text, seed)
        p = Path(file).expanduser().with_suffix(".wav") if file else ROOT / "voices" / "masri.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        q, i = p, 2
        while q.exists():
            q, i = p.with_stem(f"{p.stem}_{i}"), i + 1
        sf.write(q, y, SR)
        return f"{q} {len(y) / SR:.1f}s" + (f" unknown:{','.join(bad)}" if bad else "")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(Voice().say(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
