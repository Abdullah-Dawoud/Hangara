"""Second helping for the word memory: more common words, and the ones heard wrong the first time, each said apart."""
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
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
L = json.load(open(OUT / "lists.json", encoding="utf-8"))
if len(L) < 130:
    texts = list(json.load(open(A / "split.json", encoding="utf-8"))["text"].values())
    for f in ("others.json", "salama.json"):
        texts += [r["text"] for r in json.load(open(A / f, encoding="utf-8"))]
    c = Counter()
    for t in texts:
        t = re.sub(r"\[[^\]]*\]|<[^>]*>|[\u064b-\u0652\u0640]", " ", t)
        c.update(w for w in re.findall(r"[\u0621-\u064a]+", t) if len(w) > 1)
    good = {u["w"] for u in json.load(open(OUT / "words.json", encoding="utf-8")) if u["ok"]}
    n = lambda w: re.sub("[أإآ]", "ا", w)
    seen, ws = set(good), []
    for w, k in c.most_common():
        if n(w) not in seen and len(ws) < N:
            seen.add(n(w)); ws.append(w)
    tot = sum(c.values())
    print("words counted %d; first memory covers %.0f%%, with these %.0f%%" % (
        tot, 100 * sum(k for w, k in c.items() if n(w) in good) / tot, 100 * sum(k for w, k in c.items() if n(w) in seen) / tot), flush=True)
    rows = -(-len(ws) // 7)
    L += ["، ".join(ws[i::rows]) for i in range(rows)]
    json.dump(L, open(OUT / "lists.json", "w", encoding="utf-8"), ensure_ascii=False)
t0, bad = time.time(), 0
for i in range(126, len(L)):
    p = OUT / f"{i:03d}.wav"
    if p.exists():
        continue
    try:
        p.write_bytes(ask(L[i] + ".", "Male", 1.0)[0]); bad = 0
    except Exception as x:
        print(i, "failed", str(x)[:150], flush=True)
        bad += 1
        if bad == 3:
            break
        time.sleep(3)
    if i % 40 == 6:
        print(i, "of", len(L), "%.0fs" % (time.time() - t0), L[i], flush=True)
print("done %.0fs" % (time.time() - t0))
