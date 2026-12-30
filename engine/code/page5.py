"""The fifth listening test: old throat / new throat, pronunciation, people, one line in every feeling, a foreign voice dressed, film. python page5.py out.html"""
import json
import sys

import numpy as np
import soundfile as sf

import nature
import world
from born import born
from clips5 import FEELINGS, WEAR, other
from clips4 import CROWD, ODD, SAME, SAY, SIX, TEST
from masri import ROOT
from page_ogg import ogg

F, O, OLD = ROOT / "film", ROOT / "data/page5", ROOT / "data/page4"
MOOD = {"normal": "عادي", "excited": "متحمس", "angry": "متعصب", "scared": "خايف", "happy": "مبسوط", "sad": "زعلان", "serious": "جد", "sarcastic": "بيتريق", "tender": "حنين", "surprised": "متفاجئ", "proud": "فخور", "whisper": "بيوشوش", "tired": "تعبان", "shouting": "بيزعق"}
HER = {**MOOD, "excited": "متحمسة", "happy": "مبسوطة", "tender": "حنينة", "surprised": "متفاجئة", "angry": "متعصبة", "sad": "زعلانة", "scared": "خايفة", "proud": "فخورة", "sarcastic": "بتتريق"}
PEOPLE = [("ziad", "زياد", "شاب سريع"), ("karim", "كريم", "راجل رايق"), ("nour", "نور", "بنت"), ("hakim", "الراوي", "حكّاء"), ("teta", "تيتة", "ست كبيرة"), ("tota", "توتة", "طفلة")]
clip = lambda n: ogg(*sf.read(O / f"{n}.wav"))
rep = lambda n: json.loads((O / f"{n}.json").read_text(encoding="utf-8"))
fx = lambda s, seed=0: ogg(nature.sound(s, seed=seed), 44100)
name = lambda m, her: " وبعدين ".join((HER if her else MOOD)[q] for q in m) if isinstance(m, list) else (HER if her else MOOD)[m]
DRESS = ["الراوي وهو زعلان", "غول متعصب", "توتة وهي مبسوطة"]
MOOD |= {"begging": "بيترجى"}
HER |= {"begging": "بتترجى", "proud": "فخورة", "tired": "تعبانة", "whisper": "بتوشوش", "shouting": "بتزعق"}


def lean(t):
    for q in t["items"]:
        for k in ("phones", "said", "wrote"):
            q.pop(k, None)
    return t


y, sr = sf.read(F / "out/mix.wav")
script = json.loads((F / "script.json").read_text(encoding="utf-8"))
people = []
for w, n, about in PEOPLE:
    her = w in ("nour", "teta", "tota")
    people.append(dict(id=w, name=n, about=about, clips=[dict(label="نفس الجملة", a=clip(w + "0"))] + [dict(label=name(m, her), t=t, a=clip(f"{w}{i + 1}")) for i, (m, t) in enumerate(SIX[w])]))
src = json.loads((ROOT / "data/nature/index.json").read_text(encoding="utf-8"))
titles = sorted({c["title"] for q in src.values() for c in q["by"] if c})
data = dict(film=ogg(y, sr), line=lean(json.loads((F / "out/timeline.json").read_text(encoding="utf-8"))), carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"),
            say=[dict(w=t, a=clip(f"test{i}")) for i, t in enumerate(TEST)] + [dict(w=t, a=clip(f"say{i}")) for i, (t, s, _, _) in enumerate(SAY)],
            ab=[dict(id=w, name=n, old=ogg(*sf.read(OLD / f"{w}0.wav")), new=clip(w + "0")) for w, n, _ in PEOPLE], people=people, feel=[dict(n=("نور " if i % 2 else "زياد ") + (HER if i % 2 else MOOD)[m], a=clip(f"feel_{m}")) for i, m in enumerate(FEELINGS)],
            wear=[dict(n=DRESS[i], src=ogg(*other(q)), a=clip(f"wear{i}")) for i, (q, _, _) in enumerate(WEAR)],
            crowd=[dict(n=w["name"], age=w["age"], d=d, t=t, a=clip(f"crowd{i}")) for i, (w, d, t, m) in enumerate(CROWD)], odd=[dict(n=d, t=t, a=clip(f"odd{i}")) for i, (w, d, t, m, k) in enumerate(ODD)], src=titles)
html = (F / "page5.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("%.1f MB, %d real recordings credited" % (len(html) / 1e6, len(titles)))
