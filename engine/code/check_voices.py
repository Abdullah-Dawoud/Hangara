"""Do the voice tags change the voice, and does a mood keep the speaker?"""
import sys
import time

import numpy as np
import torch

from larynx import SR
from masri import CAST, Voice, parse

sys.stdout.reconfigure(encoding="utf-8")
p, bad = parse("[woman whisper] تعالى [happy] كسبنا [deep] ماشي [kid] لا")
assert [m["role"] for m, _ in p] == ["woman", "woman", "deep", "deep"] and p[0][0]["w"] == 1 and p[2][0]["p"] == 0 and bad == ["kid"], (p, bad)
v = Voice()
keep = {}
v_lar = v.lar.forward


def spy(c):
    keep["c"] = c
    return v_lar(c)


v.lar.forward = spy
for ns in CAST:
    t = time.time()
    y, _ = v.render(f"[{ns[1]}] الحلقة دي هتعجبكم جدا، ركزوا معايا.", 5)
    f = v.lar.curves(keep["c"])[0] if hasattr(v.lar, "curves") else keep["c"][0]
    print("%-6s pitch curve %.3f  mouth curves %s  %.1fs of sound in %.2fs" % (ns[1], keep["c"][0, :, 0].median(), np.round(keep["c"][0, :, 6:9].median(0)[0].numpy(), 2), len(y) / SR, time.time() - t))
