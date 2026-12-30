"""Masks: turn one clean voice into other people and other feelings, by moving its curves. No training.

    wear(sound, sr, "old")      wear(sound, sr, "man", "angry")
"""
import numpy as np
import pyworld as pw

# p pitch in semitones, z mouth size (smaller = brighter), shake = tremble, rough = creak
PEOPLE = {
    "man": {}, "woman": {},
    "deep": dict(p=-3.5, z=0.91), "giant": dict(p=-7, z=0.8, rough=0.25), "youth": dict(p=2, z=1.05),
    "old": dict(p=-1, z=0.96, shake=0.5, rough=0.3, b=4), "kid": dict(p=5, z=1.2),
}
# r melody range, v loudness dB, b breath dB, t brightness, up/down = where the line goes at its end (semitones)
MOODS = {
    "normal": {}, "happy": dict(p=2, r=1.45, t=2, v=1, up=1), "excited": dict(p=3.5, r=1.7, t=3, v=3, up=1.5),
    "angry": dict(p=1.5, r=1.35, t=5, v=5, rough=0.2, down=2), "sad": dict(p=-2, r=0.55, t=-3, v=-3, b=5, down=2),
    "scared": dict(p=3, r=0.9, b=7, v=-2, shake=0.6), "tender": dict(p=-1, r=0.8, t=-3, v=-3, b=6), "whisper": dict(v=-7, whisper=1),
}
# How much slower or faster each mood is said (given to the speaking model, which does it far better than stretching)
PACE = {"happy": 1.06, "excited": 1.15, "angry": 1.08, "sad": 0.84, "scared": 1.1, "tender": 0.9, "whisper": 0.92}


def wear(y, sr, who="man", mood="normal", seed=0):
    k = dict(p=0, z=1, r=1, v=0, b=0, t=0, up=0, down=0, shake=0, rough=0, whisper=0)
    for q in (PEOPLE[who], MOODS[mood]):
        for n, x in q.items():
            k[n] = k[n] * x if n in "zr" else k[n] + x
    if k == dict(p=0, z=1, r=1, v=0, b=0, t=0, up=0, down=0, shake=0, rough=0, whisper=0):
        return y
    y, g = y.astype(np.float64), np.random.default_rng(seed)
    f, t = pw.harvest(y, sr, f0_floor=65, f0_ceil=500, frame_period=5)
    f = pw.stonemask(y, f, t, sr)
    S, A = pw.cheaptrick(y, f, t, sr), pw.d4c(y, f, t, sr)
    on, F = f > 0, np.linspace(0, sr / 2, S.shape[1])
    if on.any():
        l = np.log2(np.where(on, f, 1)) * 12
        mid, u = np.median(l[on]), np.linspace(0, 1, len(l))
        l = mid + (l - mid) * k["r"] + k["p"] + (k["up"] - k["down"]) * np.clip((u - 0.6) / 0.4, 0, 1)
        l += k["shake"] * 0.7 * np.sin(2 * np.pi * 5.5 * t + 0.8 * np.sin(2 * np.pi * 0.9 * t))
        l += k["rough"] * g.normal(0, 0.6, len(l))
        f = np.where(on, 2 ** (l / 12), 0)
    if k["z"] != 1:                                              # another mouth: slide every resonance together
        w = np.clip(F / k["z"], 0, F[-1])
        S = np.exp(np.stack([np.interp(w, F, r) for r in np.log(S + 1e-16)]))
        A = np.stack([np.interp(w, F, r) for r in A])
    S = S * 10 ** (k["t"] * np.clip(np.log2(np.maximum(F, 100) / 1000), -1.5, 3) / 10)
    A = np.clip(A * 10 ** (k["b"] / 20), 0, 1)
    if k["whisper"]:
        f, A = f * 0, np.ones_like(A)
        S = S * 10 ** (np.clip(np.log2(np.maximum(F, 100) / 700), -2, 0) * 8 / 10)      # a whisper has no low body
    o = pw.synthesize(np.ascontiguousarray(f), np.ascontiguousarray(S), np.ascontiguousarray(A), sr, 5)[: len(y)]
    a = np.sqrt((y ** 2).mean()) * 10 ** (k["v"] / 20)
    o *= a / (np.sqrt((o ** 2).mean()) + 1e-9)
    m = np.abs(o).max()
    return o if m < 0.9 else np.tanh(o / m * 1.3) / np.tanh(1.3) * 0.95
