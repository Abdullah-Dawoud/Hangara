"""The twelfth listening test: the words he marked, feelings lived whole, a face that leads the voice, laughs, the film.   python page13.py out.html"""
import json
import re
import sys

import soundfile as sf

import nature
from clips13 import O
from masri import ROOT
from page6 import F, HER, MOOD, PEOPLE, lean
from page_ogg import ogg

MOOD, HER = {**MOOD, "crying": "بيعيط", "disgusted": "قرفان"}, {**HER, "crying": "بتعيط", "disgusted": "قرفانة"}
NAME = {a: b for a, b, _ in PEOPLE}
SHE = ("nour", "teta", "tota")
COL = dict(ziad="#ffd23f", karim="#6db3ff", nour="#ff7d9c")
TAGS = lambda t: "".join(" · " + m for m in re.findall(r"\[(.+?)\]", t))
MOOD, HER = {**MOOD, "normal": "عادي"}, {**HER, "normal": "عادي"}
clip = lambda n: ogg(*sf.read(O / f"{n}.wav"))
old = lambda n: ogg(*sf.read(ROOT / "data" / (n + ".wav"))) if n else None
word = lambda w, m: (HER if w in SHE else MOOD)[m]

FX = [q.split("=") for q in open(F / "newfx.txt", encoding="utf-8").read().strip().splitlines()]


def effect(k):
    import numpy as np
    from world import SR
    y = nature.sound({"of": k, **({"dur": 5} if nature.seeds()[k]["kind"] == "bed" else {})}, seed=1)
    return y / (np.abs(y).max() + 1e-9) * .8, SR


if __name__ == "__main__":
    y, sr = sf.read(F / "out/mix.wav")
    script = json.loads((F / "script.json").read_text(encoding="utf-8"))
    src = {c["title"]: "freesound" if "freesound" in c.get("page", "") else "commons" for q in nature.seeds().values() for c in q["by"] if c}
    import nafas
    src.update({r["title"]: "freesound" for r in nafas.box()[0] if r["title"]})
    data = dict(film=ogg(y, sr), line=lean(json.loads((F / "out/timeline.json").read_text(encoding="utf-8"))), carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"),
                lines=[dict(p=b["part"], w=NAME[b["who"]], c=COL.get(b["who"]), n=NAME[b["who"]] + ("" if b["mood"] == "normal" else " " + word(b["who"], b["mood"])), t=b.get("raw") or b["say"], m=b["marked"].replace("100", "مِيت"), k=b.get("raw"),
                            a=clip(f"{b['part']}{b['i']}"), o=old(b.get("was")), o2=old(b.get("was2")), h=old(b.get("real"))) for b in json.loads((O / "lines.json").read_text(encoding="utf-8"))],
                src=[sorted(k for k, v in src.items() if v == s) for s in ("commons", "freesound")])
    html = (F / "page13.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(sys.argv[1], "w", encoding="utf-8").write(html)
    print("%.1f MB" % (len(html) / 1e6))
