"""Record the word memory: the commonest Egyptian words, said once in short flat lists by the synthetic voice.

Which words are common is counted from Egyptian talk; the 30 test sentences are never read here.
"""
import json
import re
import sys
import time
from collections import Counter

from align import A
from masri import ROOT
from rival import ask

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "bank"
OUT.mkdir(exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1100

if not (OUT / "lists.json").exists():
    s = json.load(open(A / "split.json", encoding="utf-8"))
    c = Counter()
    for t in s["text"].values():
        t = re.sub(r"\[[^\]]*\]|<[^>]*>|[\u064b-\u0652\u0640]", " ", t)
        c.update(w for w in re.findall(r"[\u0621-\u064a]+", t) if len(w) > 1)
    ws = [w for w, k in c.most_common(N) if k > 1]
    print("covers %.0f%% of everyday words" % (100 * sum(c[w] for w in ws) / sum(c.values())))
    # neighbours in a list are far apart in the ranking, so each breath mixes short and long words
    k = 6
    rows = -(-len(ws) // k)
    json.dump([" ".join(ws[i::rows]) for i in range(rows)], open(OUT / "lists.json", "w", encoding="utf-8"), ensure_ascii=False)
L = json.load(open(OUT / "lists.json", encoding="utf-8"))
t0, bad = time.time(), 0
for i, t in enumerate(L):
    p = OUT / f"{i:03d}.wav"
    if p.exists():
        continue
    try:
        p.write_bytes(ask(t + ".", "Male", 0.92)[0])
        bad = 0
    except Exception as x:
        print(i, "failed", str(x)[:150], flush=True)
        bad += 1
        if bad == 3:
            break
        time.sleep(3)
    if i % 40 == 0:
        print(i, "of", len(L), "%.0fs" % (time.time() - t0), t, flush=True)
print("done", len(list(OUT.glob("*.wav"))), "of", len(L), "%.0fs" % (time.time() - t0))
