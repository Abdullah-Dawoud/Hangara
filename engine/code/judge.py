"""Letters wrong for a folder of WAVs named <kind>-<sentence number>.wav, read against the 30 test sentences."""
import re
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

from tune import LINES, Listener, score

sys.stdout.reconfigure(encoding="utf-8")


def load(p):
    y, sr = sf.read(p)
    y = y.mean(1) if y.ndim > 1 else y
    return y if sr == 16000 else resample_poly(y, 160, sr // 100)


if __name__ == "__main__":
    fs = sorted(Path(sys.argv[1]).glob("*.wav"))
    n = [int(re.search(r"(\d\d)", f.stem)[1]) for f in fs]
    h = Listener()([load(f) for f in fs])
    e, by = score([LINES[i] for i in n], h), defaultdict(list)
    for f, i, t, x in zip(fs, n, h, e):
        by[re.sub(r"[-_]?\d\d[-_]?", "", f.stem)].append(x)
        print("%-14s %5.1f  %s -> %s" % (f.stem, x, LINES[i], t))
    for k, v in by.items():
        print("%-10s letters wrong %.1f%%  n=%d" % (k, sum(v) / len(v), len(v)))
