"""The ninth listening test: every line written with its marks, the refused version beside it, the film.   python page9.py out.html"""
import json
import sys

import soundfile as sf

import nature
from clips9 import O
from masri import ROOT
from page6 import F, HER, MOOD, PEOPLE, lean
from page_ogg import ogg

MOOD, HER = {**MOOD, "crying": "بيعيط", "disgusted": "قرفان"}, {**HER, "crying": "بتعيط", "disgusted": "قرفانة"}
NAME = {a: b for a, b, _ in PEOPLE}
SHE = ("nour", "teta", "tota")
clip = lambda n: ogg(*sf.read(O / f"{n}.wav"))
old = lambda n: ogg(*sf.read(ROOT / "data" / (n + ".wav"))) if n else None
word = lambda w, m: (HER if w in SHE else MOOD)[m]

if __name__ == "__main__":
    y, sr = sf.read(F / "out/mix.wav")
    script = json.loads((F / "script.json").read_text(encoding="utf-8"))
    src = {c["title"]: "freesound" if "freesound" in c.get("page", "") else "commons" for q in nature.seeds().values() for c in q["by"] if c}
    data = dict(film=ogg(y, sr), line=lean(json.loads((F / "out/timeline.json").read_text(encoding="utf-8"))), carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"),
                lines=[dict(p=b["part"], n=f"{NAME[b['who']]}" + ("" if b["mood"] == "normal" else " " + word(b["who"], b["mood"])), t=b["say"], m=b["marked"], a=clip(f"{b['part']}{b['i']}"), o=old(b["was"]), h=old(b["real"])) for b in json.loads((O / "lines.json").read_text(encoding="utf-8"))],
                src=[sorted(k for k, v in src.items() if v == s) for s in ("commons", "freesound")])
    html = (F / "page9.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(sys.argv[1], "w", encoding="utf-8").write(html)
    print("%.1f MB" % (len(html) / 1e6))
