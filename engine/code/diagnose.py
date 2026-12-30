"""Where does the player lose the words? Swap in the truth one piece at a time.

python diagnose.py player_v2_best.pt
"""
import json
import random
import re
import sys

import numpy as np
import torch

from align_hmm import cut, feats
from larynx import Ear, norm_f0
from masri import ROOT, Voice
from player import encode
from tune import Listener, clean, score

sys.stdout.reconfigure(encoding="utf-8")
name = sys.argv[1] if len(sys.argv) > 1 else "player_v2_best.pt"
D, A = "cuda", ROOT / "data/arzen"
v = Voice(D, name)
ear = Ear().to(D).eval()
ear.load_state_dict(torch.load(ROOT / "ckpt/ear.pt", map_location=D, weights_only=True)["ear"])
s = json.load(open(A / "split.json", encoding="utf-8"))
listen = Listener()


def curves(text, dur, seed, guide, calm):
    return v.play.speak(text, 0, dur=dur, seed=seed, guide=guide, calm=calm)[0]


for part in ("train", "test"):
    pool = []
    for u in s[part]:
        t = clean(re.sub(r"\[[^\]]*\]", "", s["text"][u]))
        if u in s["ok"] and 3 <= len(t.split()) <= 16 and not re.search("[a-z]", t) and (A / "npz" / f"{u}.npz").exists():
            pool.append(u)
    random.Random(5).shuffle(pool)
    pool, refs = pool[:60], []
    sets = {k: [] for k in ("real recording", "real curves", "player, real timing g2", "player, real timing g1", "player, real timing g1 calm1",
                            "player formants + real rest", "real formants + player rest", "player, own timing")}
    with torch.no_grad():
        for i, u in enumerate(pool):
            z = np.load(A / "npz" / f"{u}.npz")
            text = s["text"][u]
            c = ear(torch.from_numpy(z["x"])[None].to(D), norm_f0(torch.from_numpy(z["f0"])[None].to(D)))
            c[0, torch.from_numpy(~z["v"][: c.shape[1]]).to(D), 1] = 0
            ids, T = torch.tensor([encode(text)], device=D), c.shape[1]
            if ids.shape[1] > T:
                continue
            x = feats(v.mel, z["x"][: T * 160])[None]
            d = cut(v.judge, ids, torch.tensor([ids.shape[1]], device=D), x, torch.tensor([T], device=D), 0)[1]
            say = lambda q: v.touch(q)[0].cpu().numpy()
            refs.append(re.sub(r"\[[^\]]*\]", "", text))
            g = curves(text, d, i, 2.0, 0.4)
            f1, f2 = g.clone(), c.clone()
            f1[..., :6], f1[..., 13:] = c[..., :6], c[..., 13:]      # only the mouth shape from the player
            f2[..., :6], f2[..., 13:] = g[..., :6], g[..., 13:]      # only the source from the player
            own = v.play.speak(text, 0, calm=0.4, guide=2.0, speed=0.85, seed=i)[0]
            for k, y in zip(sets, (z["x"], say(c), say(g), say(curves(text, d, i, 1.0, 0.4)), say(curves(text, d, i, 1.0, 1.0)), say(f1), say(f2), say(own))):
                sets[k].append(y)
    print(f"== {part}: {len(refs)} sentences, {name}")
    for k, y in sets.items():
        e = score(refs, listen(y))
        print("%-32s letters wrong %.1f%% (+-%.1f)" % (k, e.mean(), e.std() / len(e) ** 0.5), flush=True)
