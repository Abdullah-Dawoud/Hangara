"""Film + old against new + characters + places + effects in one page. python page_film.py out.html"""
import json
import sys

import soundfile as sf

import world
from masri import ROOT
from page_ogg import ogg
from people import hers
from try_cast import MORE
from try_people import OWN, SAME

F, NEW, OLD = ROOT / "film", ROOT / "data/cast", ROOT / "data/people"
MOOD = {"excited": "متحمس", "angry": "متعصب", "scared": "خايف", "happy": "مبسوط", "sad": "زعلان", "serious": "جد", "sarcastic": "بيتريق", "tender": "حنين", "surprised": "متفاجئ"}
HER = {"happy": "مبسوطة", "tender": "حنينة", "surprised": "متفاجئة", "angry": "متعصبة", "sad": "زعلانة", "scared": "خايفة"}
P = [("ziad", "زياد", "شاب سريع، نغمته بتطلع وتنزل"), ("karim", "كريم", "راجل رايق، صوته تخين وعلى مهله"), ("nour", "نور", "بنت، صوتها ناعم وبتتكلم بالمؤنث"),
     ("hakim", "الراوي", "حكّاء، سكتاته طويلة"), ("teta", "تيتة", "ست كبيرة وبطيئة"), ("tota", "توتة", "طفلة")]
PL = [("قهوة", "cafe"), ("شارع زحمة", "street"), ("على النيل", "nile"), ("القرية الصبح", "village"), ("حارة بالليل", "alley"), ("فرح", "party")]
FX = [("باب بيزيّق · جديد", "door", {}), ("انفجار · جديد", "explosion", {}), ("إزاز بيتكسر · جديد", "glass", {}), ("رعد · جديد", "thunder", dict(dur=8, km=0.7)), ("سيف بسيف · جديد", "sword", {}), ("باب اترزع · جديد", "door", dict(how="slam")),
      ("خبط على الباب · جديد", "door", dict(how="knock")), ("كلب · جديد", "dog", {}), ("قطة · جديد", "cat", {}), ("ديك · جديد", "rooster", {}), ("تصفيق · جديد", "clap", {}), ("خشبة وقعت · جديد", "drop", dict(mat="wood", size=0.6)),
      ("تاكسي بيعدي", "car", dict(dur=5, path=[[0, -45, 5], [2.2, 0, 4], [5, 60, 5]], horn=[[1.2, .15], [1.45, .5]])), ("موتوسيكل بيعدي", "motorbike", dict(dur=4.5, path=[[0, -50, 5], [2.2, 0, 3], [4.5, 85, 5]])),
      ("هليكوبتر", "helicopter", dict(dur=6, path=[[0, 60, 50], [3, 2, 12], [6, -70, 50]])), ("بوكس", "punch", {}), ("خطوات على زلط", "walk", dict(ground="gravel")), ("خطوات في مية", "walk", dict(ground="water")),
      ("مطر على شمسية", "rain", dict(on="umbrella", dur=5)), ("نط في المية", "water", dict(how="splash")), ("ضربة سينما", "braam", {}), ("سحر", "magic", {})]
AB = [("ziad", 1), ("ziad", 2), ("karim", 1), ("nour", 1), ("nour", 3), ("teta", 1)]

y, sr = sf.read(F / "out/mix.wav")
line = json.loads((F / "out/timeline.json").read_text(encoding="utf-8"))
script = json.loads((F / "script.json").read_text(encoding="utf-8"))
clip = lambda d, w, i, m: ogg(*sf.read(d / f"{w}-{i}-{m}.wav"))
people, ab = [], []
for w, name, about in P:
    L = [("normal", SAME)] + OWN[w] + MORE[w]
    names = HER if w in ("nour", "teta", "tota") else MOOD
    people.append(dict(id=w, name=name, about=about, clips=[dict(label="نفس الجملة" if i == 0 else names.get(m, MOOD.get(m, m)), a=clip(NEW, w, i, m)) for i, (m, t) in enumerate(L)]))
for w, i in AB:
    m, t = OWN[w][i - 1]
    ab.append(dict(id=w, text=t, old=clip(OLD, w, i, m), new=clip(NEW, w, i, m)))
places = [dict(label=t, a=ogg(world.sound("place", where=n, dur=9, seed=7), world.SR)) for t, n in PL]
fx = [dict(label=t, a=ogg(world.sound(n, **k), world.SR)) for t, n, k in FX]
data = dict(film=ogg(y, sr), line=line, carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"), people=people, fx=fx, ab=ab, places=places)
html = (F / "page.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("%.1f MB" % (len(html) / 1e6))
