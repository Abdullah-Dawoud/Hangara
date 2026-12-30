"""The seventh listening test: the old feelings beside the new, the words, one throat in many languages, the film.   python page7.py out.html"""
import json
import sys

import soundfile as sf

import nature
from clips7 import ACTS, O, TURN, WORDS, WORLD
from page6 import F, HER, MOOD, PEOPLE, lean
from page_ogg import ogg

MOOD, HER = {**MOOD, "crying": "بيعيط", "disgusted": "قرفان"}, {**HER, "crying": "بتعيط", "disgusted": "قرفانة"}
NAME = {a: b for a, b, _ in PEOPLE}
SHE = ("nour", "teta", "tota")
clip = lambda n: ogg(*sf.read(O / f"{n}.wav"))
word = lambda w, m: (HER if w in SHE else MOOD)[m]

if __name__ == "__main__":
    y, sr = sf.read(F / "out/mix.wav")
    script = json.loads((F / "script.json").read_text(encoding="utf-8"))
    src = {c["title"]: "freesound" if "freesound" in c.get("page", "") else "commons" for q in nature.seeds().values() for c in q["by"] if c}
    data = dict(film=ogg(y, sr), line=lean(json.loads((F / "out/timeline.json").read_text(encoding="utf-8"))), carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"),
                acts=[dict(n=f"{NAME[w]} {word(w, m)}", t=t, o=clip(f"act{i}_old"), a=[clip(f"act{i}_{k}") for k in range(3)]) for i, (w, m, _, t) in enumerate(ACTS)],
                turn=[dict(n=f"{NAME[w]}: " + " وبعدين ".join(word(w, x) for x in m), t=t, a=clip(f"turn{i}")) for i, (w, m, t) in enumerate(TURN)],
                say=[dict(w=t, n=NAME[w], a=clip(f"word{i}")) for i, (t, w) in enumerate(WORDS)],
                people=[dict(id=w, name=n, about=d, clips=[dict(label=l, a=clip(f"lang_{w}{i}")) for i, (l, *_ ) in enumerate(WORLD[w])]) for w, n, d in PEOPLE],
                src=[sorted(k for k, v in src.items() if v == s) for s in ("commons", "freesound")])
    html = (F / "page7.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(sys.argv[1], "w", encoding="utf-8").write(html)
    print("%.1f MB" % (len(html) / 1e6))
