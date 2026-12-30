"""Read one minute from several places of each open podcast: which dialect is it?"""
import re
import subprocess
import sys

import numpy as np

from masri import ROOT
from tune import SR, Listener

EGY = set("ده دي دول ايه ليه ازاي عايز عايزه عاوز مش بتاع بتاعت كده دلوقتي فين امتي النهارده اللي احنا هو برضه بقي اوي".split()) - {"اللي", "هو", "احنا"}
LEV = set("شو ليش كيف هيك هلا هلق بدي بدنا بدك منيح كتير هاد هاي هيدا هيدي مو عم لسا شي هون".split()) - {"كيف", "شي"}
ear = Listener()
for d in ("salamacast", "alaan"):
    for f in sorted((ROOT / "data" / d).rglob("*")):
        if f.suffix.lower() not in (".mp3", ".flac", ".wav", ".ogg", ".m4a"):
            continue
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
        x = np.frombuffer(r.stdout, np.float32)
        cuts = [x[int(len(x) * q) :][: 28 * SR] for q in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9)]
        t = ear(cuts)
        w = " ".join(t).split()
        print(f"\n{f.relative_to(ROOT)} {len(x) / SR / 60:.0f} min | words {len(w)} egyptian {sum(q in EGY for q in w)} levantine {sum(q in LEV for q in w)}")
        for q in t[1:3]:
            print("  ", re.sub(r"\s+", " ", q)[:260])
