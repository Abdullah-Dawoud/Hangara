"""The exact pronunciation the reader gives to the most used Egyptian words, so that every one can be checked by eye."""
import json
import re
import sys
from collections import Counter

from masri import ROOT
from rival import ask

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "said_words.json"
have = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
c = Counter()
for f in ("align.json", "others.json"):
    s = (ROOT / "data/arzen" / f).read_text(encoding="utf-8")
    for w in re.findall(r"[\u0621-\u064a]{2,}", s):
        c[w] += 1
W = [w for w, n in c.most_common(int(sys.argv[1])) if w not in have]
print(len(c), "different words,", sum(c.values()), "in all; asking for", len(W))
for i in range(0, len(W), 60):
    part = W[i: i + 60]
    x = ask("! ".join(part) + "!", "Male")[1][-1].splitlines()
    if len(x) == len(part):
        have |= {w: p.replace(" ", "").replace("<sp>", " ").strip("!") for w, p in zip(part, x)}
    else:
        print("uneven", i, len(x), len(part))
OUT.write_text(json.dumps(have, ensure_ascii=False), encoding="utf-8")
print(len(have), "words, covering %.0f%% of speech" % (100 * sum(c[w] for w in have) / sum(c.values())))
