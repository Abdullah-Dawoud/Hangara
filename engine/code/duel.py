"""Same sentences, same seeds: is one player really clearer than another? Then the imaginary voices."""
import sys

import numpy as np

from larynx import NAMES
from masri import Voice
from tune import LINES, Listener, score

sys.stdout.reconfigure(encoding="utf-8")
TAKES = 6
ear = Listener()


def run(v, takes=TAKES):
    ys = [v.render(t, seed=1000 + 50 * r + i)[0] for r in range(takes) for i, t in enumerate(LINES)]
    e = score(LINES * takes, ear(ys)).reshape(takes, -1).mean(0)     # one number per sentence
    return e


a, b = run(Voice("cuda", "player_v3_best.pt")), run(Voice("cuda", "player_v5_best.pt"))
d = b - a
print("v3 %.1f  v5 %.1f  difference %+.1f (+-%.1f) over %d sentences" % (a.mean(), b.mean(), d.mean(), d.std() / len(d) ** 0.5, len(d)), flush=True)
for who in (None, "SALAMA"):
    for name, turn in dict(plain=(0, 0, 0), deep=(-0.7, -0.7, -0.2), light=(0.6, 0.4, 0.2), woman=(1.0, 1.0, 0), old=(-0.4, -0.4, -1.0), child=(1.5, 1.6, 0)).items():
        e = run(Voice("cuda", "player_v5_best.pt", who, turn=turn), 3)
        print("%-7s %-6s letters wrong %.1f (+-%.1f)" % (who or "I01", name, e.mean(), e.std() / len(e) ** 0.5), flush=True)
