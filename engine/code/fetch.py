"""Fetch candidates for wish.py: only clips whose own licence is CC0 (public domain). python fetch.py [candidates per name]"""
import csv
import json
import subprocess
import sys

from masri import ROOT
from wish import WISH

O = ROOT / "open/fsd"
URL = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips"


def catalogue():
    Q = {}
    for s in ("dev", "eval"):
        lab = {r["fname"]: r["labels"].split(",") for r in csv.DictReader(open(O / f"{s}.csv", encoding="utf-8"))}
        for i, q in json.loads((O / f"{s}_clips_info_FSD50K.json").read_text(encoding="utf-8")).items():
            if "publicdomain/zero" in q["license"]:
                Q[i] = dict(set=s, labels=lab[i], title=q["title"], tags=q["tags"], text=(q["title"] + " " + " ".join(q["tags"])).lower(), long=q["description"].lower()[:300], by=q["uploader"])
    return Q


def pick(Q, w, k):
    name, kind, labels, words, *_ = w
    L, W = labels.split(","), words.split()
    must = [x[1:] for x in W if x[0] == "+"]
    W = [x.lstrip("+") for x in W]
    S = []
    for i, q in Q.items():
        if not set(L) & set(q["labels"]) or not all(m in q["text"] or m in q["long"] for m in must):
            continue
        n = sum(x in q["text"] for x in W) + .7 * sum(x in q["title"].lower() for x in W) + .3 * sum(x in q["long"] for x in W)
        n += .8 * (L[0] in q["labels"]) - .22 * max(0, len(q["labels"]) - 4) - (1.2 if any(b in q["text"] for b in ("synth", "glitch", "remix", "loop", "electronic", "distort")) else 0)
        S.append((n, i))
    return [i for _, i in sorted(S, reverse=True)[:k]]


if __name__ == "__main__":
    Q, k = catalogue(), int(sys.argv[1]) if len(sys.argv) > 1 else 8
    P = {w[0]: pick(Q, w, k) for w in WISH}
    print("poor:", {n: len(p) for n, p in P.items() if len(p) < 3})
    need = sorted({i for p in P.values() for i in p})
    (O / "wav").mkdir(exist_ok=True)
    (O / "picked.json").write_text(json.dumps(dict(pick=P, info={i: {a: Q[i][a] for a in ("title", "by", "labels")} for i in need}), ensure_ascii=False, indent=0), encoding="utf-8")
    todo = [i for i in need if not (O / f"wav/{i}.wav").exists()]
    print(len(need), "clips,", len(todo), "to get", flush=True)
    if "dry" not in sys.argv:
        (O / "list.txt").write_text("\n".join(f'url = "{URL}/{Q[i]["set"]}/{i}.wav"\noutput = "{(O / "wav" / (i + ".wav")).as_posix()}"' for i in todo), encoding="utf-8")
        r = subprocess.run(["curl.exe", "-sSfL", "--retry", "4", "--retry-delay", "5", "-Z", "--parallel-max", "4", "-K", str(O / "list.txt")])
        f = list((O / "wav").glob("*.wav"))
        print("done", r.returncode, len(f), "files", round(sum(q.stat().st_size for q in f) / 1e6), "MB")
