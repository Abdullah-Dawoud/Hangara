"""The third page: film, pronunciation, purity old/new, six people, a wall of strangers, impossible beings, real and invented effects. python page3.py out.html"""
import json
import sys

import numpy as np
import soundfile as sf

import nature
import world
from clips3 import CROWD, ODD, SAME, SAY, SIX
from masri import ROOT
from page_ogg import ogg

F, O, OLD = ROOT / "film", ROOT / "data/page3", ROOT / "data/cast"
MOOD = {"normal": "عادي", "excited": "متحمس", "angry": "متعصب", "scared": "خايف", "happy": "مبسوط", "sad": "زعلان", "serious": "جد", "sarcastic": "بيتريق", "tender": "حنين", "surprised": "متفاجئ", "proud": "فخور", "whisper": "بيوشوش", "tired": "تعبان", "shouting": "بيزعق"}
HER = {**MOOD, "excited": "متحمسة", "happy": "مبسوطة", "tender": "حنينة", "surprised": "متفاجئة", "angry": "متعصبة", "sad": "زعلانة", "scared": "خايفة", "proud": "فخورة", "sarcastic": "بتتريق"}
PEOPLE = [("ziad", "زياد", "شاب سريع"), ("karim", "كريم", "راجل رايق"), ("nour", "نور", "بنت"), ("hakim", "الراوي", "حكّاء"), ("teta", "تيتة", "ست كبيرة"), ("tota", "توتة", "طفلة")]
FX = [("باب بيزيّق", "door creak"), ("باب اترزع", "door slam"), ("خبط على الباب", "door knock"), ("بوابة حديد", "metal gate"), ("إزاز اتكسر", "glass break"), ("خشب اتكسر", "wood crash"), ("بوكس", "punch"), ("قلم", "slap"), ("سيف بسيف", "sword"),
      ("انفجار", "explosion"), ("ضرب نار", "gunshot"), ("صواريخ العيد", "fireworks"), ("نار مولعة", "campfire"), ("رعد", "thunderclap"), ("عاصفة", "storm"), ("بحر", {"of": "beach", "dur": 7}), ("نط في المية", "big splash"), ("صبّ مية", {"of": "pour", "dur": 4}),
      ("مشي على زلط", "walk gravel"), ("مشي على ورق شجر", "walk leaves"), ("عربية بتدور", "car start"), ("عربية معدية", "car pass"), ("موتوسيكل", "motorbike pass"), ("حادثة عربية", "car crash"), ("إسعاف معدية", "ambulance"), ("هليكوبتر", "helicopter pass"), ("خيل بتجري", "horses"),
      ("قطة", {"of": "cat"}), ("ديك", {"of": "rooster"}), ("أسد", {"of": "lion"}), ("تصفيق", "applause big"), ("فلوس فضة", "money"), ("كيبورد", "typing"), ("ساعة", "clock"), ("تقليب ورق", {"of": "paper", "every": 0.8, "dur": 3}), ("قلي بطاطس", {"of": "fry", "dur": 5})]
PL = [("قهوة", "cafe"), ("شارع في القاهرة", "cairo street"), ("على النيل", "nile"), ("القرية الصبح", "village")]
NEW = [("عملاق بيخبط على باب قلعة", [{"of": "knock", "size": 5, "force": 1.2, "times": [0, 0.9, 1.8]}, {"of": "thud", "size": 3, "times": [0, 0.9, 1.8]}]),
       ("كنز دهب بيتدلق", {"of": "coin", "many": 90, "over": 2.4, "fall": 1, "spread": 0.8, "vary": 0.8}),
       ("قطة قد الفيل", {"of": "cat", "size": 5}), ("أسد قد الفار", {"of": "lion", "size": 0.22}),
       ("خناقة ورا الحيطة", {"layers": [{"of": "punch", "times": [0.2, 1.1, 1.5]}, {"of": "wood crash", "at": 2}, {"of": "plate break", "at": 2.9}, {"of": "talk", "dur": 4.5, "force": 1.2}], "through": "wall"}),
       ("تنين بينفخ نار", "dragon"), ("إنسان آلي ماشي", [{"of": "gate", "cut": 0.28, "size": 0.7, "every": 0.62, "dur": 3, "ring": 120}, {"of": "slam", "skin": "metal", "size": 1.5, "every": 0.62, "dur": 3}]),
       ("بوابة لعالم تاني", "portal"), ("مطر عملات على سقف صاج", {"of": "coin", "many": 160, "over": 4, "size": 1.4, "skin": "metal", "spread": 0.9, "vary": 1})]
COMPARE = [("باب", "door", {}, "door creak"), ("انفجار", "explosion", {}, "explosion"), ("رعد", "thunder", dict(dur=8, km=0.7), "thunderclap"), ("إزاز", "glass", {}, "glass break"), ("ديك", "rooster", {}, {"of": "rooster"}), ("مطر", "rain", dict(dur=5), {"of": "rain", "dur": 5}), ("مشي على زلط", "walk", dict(ground="gravel"), "walk gravel")]

clip = lambda n: ogg(*sf.read(O / f"{n}.wav"))
rep = lambda n: json.loads((O / f"{n}.json").read_text(encoding="utf-8"))
fx = lambda s, seed=0: ogg(nature.sound(s, seed=seed), 44100)
name = lambda m, her: " وبعدين ".join((HER if her else MOOD)[q] for q in m) if isinstance(m, list) else (HER if her else MOOD)[m]
y, sr = sf.read(F / "out/mix.wav")
script = json.loads((F / "script.json").read_text(encoding="utf-8"))
people = []
for w, n, about in PEOPLE:
    her = w in ("nour", "teta", "tota")
    people.append(dict(id=w, name=n, about=about, clips=[dict(label="نفس الجملة", a=clip(w + "0"))] + [dict(label=name(m, her), t=t, a=clip(f"{w}{i + 1}")) for i, (m, t) in enumerate(SIX[w])]))
src = json.loads((ROOT / "data/nature/index.json").read_text(encoding="utf-8"))
titles = sorted({c["title"] for q in src.values() for c in q["by"] if c})
data = dict(film=ogg(y, sr), line=json.loads((F / "out/timeline.json").read_text(encoding="utf-8")), carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"),
            say=[dict(w=t, s=s, a=clip(f"say{i}")) for i, (t, s, _, _) in enumerate(SAY)],
            ab=[dict(id=w, text=f"{n}: {SAME}", old=ogg(*sf.read(OLD / f"{w}-0-normal.wav")), new=clip(w + "0")) for w, n, _ in PEOPLE], people=people,
            crowd=[dict(n=w["name"], age=w["age"], d=d, t=t, a=clip(f"crowd{i}")) for i, (w, d, t, m) in enumerate(CROWD)], odd=[dict(n=d, t=t, a=clip(f"odd{i}")) for i, (w, d, t, m, k) in enumerate(ODD)],
            fx=[dict(label=t, a=fx(s)) for t, s in FX], places=[dict(label=t, a=fx({"of": s, "dur": 9}, 7)) for t, s in PL], made=[dict(label=t, s=json.dumps(s, ensure_ascii=False), a=fx(s)) for t, s in NEW],
            cmp=[dict(text=t, old=ogg(world.sound(o, **k), 44100), new=fx(n)) for t, o, k, n in COMPARE], src=titles)
html = (F / "page3.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("%.1f MB, %d real recordings credited" % (len(html) / 1e6, len(titles)))
