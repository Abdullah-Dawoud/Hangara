"""The sixth listening test: pronunciation word by word (he taps the wrong word), attitudes, the board of real effects, places, film. python page6.py out.html"""
import json
import re
import sys

import numpy as np
import soundfile as sf

import nature
from clips4 import CROWD, ODD, SIX, TEST
from clips6 import FEELINGS, HOW, WORDS
from masri import ROOT
from page_ogg import ogg

F, O, P4, P5 = ROOT / "film", ROOT / "data/page6", ROOT / "data/page4", ROOT / "data/page5"
MOOD = {"normal": "عادي", "excited": "متحمس", "angry": "متعصب", "scared": "خايف", "happy": "مبسوط", "sad": "زعلان", "serious": "جد", "sarcastic": "بيتريق", "tender": "حنين", "surprised": "متفاجئ", "proud": "فخور", "whisper": "بيوشوش", "tired": "تعبان", "shouting": "بيزعق", "begging": "بيترجى"}
HER = {**MOOD, "excited": "متحمسة", "happy": "مبسوطة", "tender": "حنينة", "surprised": "متفاجئة", "angry": "متعصبة", "sad": "زعلانة", "scared": "خايفة", "proud": "فخورة", "sarcastic": "بتتريق", "begging": "بتترجى", "tired": "تعبانة", "whisper": "بتوشوش", "shouting": "بتزعق"}
PEOPLE = [("ziad", "زياد", "واثق وشقي"), ("karim", "كريم", "رايق"), ("nour", "نور", "حيوية"), ("hakim", "الراوي", "حكيم"), ("teta", "تيتة", "جدة طيبة"), ("tota", "توتة", "طفلة")]
NAME = {a: b for a, b, _ in PEOPLE}
BOARD = [("بيت وباب", ["door knock", "door open", "door close", "door slam", "door squeak", "lock", "keys", "doorbell", "light switch", "phone ring", "phone vibrate", "alarm clock", "clock ticking", "toilet flush", "sewing machine", "vacuum"]),
         ("مطبخ وأكل", ["frying", "boiling", "kettle whistle", "pour drink", "stir cup", "dishes", "glass clink", "eating crunch", "gulp", "soda can", "match", "tap water"]),
         ("ناس", ["man laugh", "woman laugh", "child laugh", "evil laugh", "crowd laugh", "baby cry", "woman cry", "cough", "sneeze", "snore", "yawn", "gasp", "man scream", "woman scream", "whistle person", "applause crowd", "crowd cheer", "finger snap"]),
         ("مشي وحركة", ["footsteps wood", "footsteps street", "footsteps gravel", "footsteps heels", "footsteps stairs", "running", "whoosh fast", "punch", "slap", "body fall", "paper tear", "paper crumple", "zipper", "typing"]),
         ("شارع وعربيات", ["car start engine", "car passing", "car revving", "car skid tires", "car crash", "car door", "car horn", "motorcycle", "truck", "bus", "train pass", "train horn", "metro", "ambulance", "airplane", "helicopter"]),
         ("حيوانات", ["dog bark", "cat meow", "cat angry", "rooster crow", "chickens", "cow", "sheep baa", "horse neigh", "horse walk", "duck", "birds", "wolf", "lion roar", "frog", "crickets", "fly"]),
         ("طبيعة", ["rain heavy", "thunder crack", "storm", "wind blowing", "sea waves", "stream", "water splash", "water drop", "fire crackle"]),
         ("أكشن وخيال", ["explosion", "gunshot", "machine gun", "fireworks", "glass break", "plate break", "sword", "monster", "dragon", "ghost", "magic", "spaceship", "impact", "tension", "gong", "drum roll", "victory", "fail"]),
         ("أماكن كاملة", ["cafe", "cairo street", "market", "village", "nile", "forest night", "morning", "kitchen", "school", "beach day", "station"])]
AR = {"door knock": "خبط", "lock": "كالون", "doorbell": "جرس الباب", "paper tear": "ورقة بتتقطع", "typing": "كيبورد", "slap": "قلم", "body fall": "وقعة", "car crash": "حادثة", "ambulance": "إسعاف", "explosion": "انفجار", "sword": "سيف", "glass break": "كسر إزاز", "plate break": "طبق اتكسر", "impact": "خبطة سينما", "ghost": "عفريت",
      "victory": "فوز", "fail": "خسارة", "storm": "عاصفة", "stream": "ترعة", "cat angry": "قطة بتخانق", "phone ring": "تليفون", "crowd cheer": "هتاف", "dragon": "تنين", "fireworks": "صواريخ", "machine gun": "رشاش", "gong": "جونج", "running": "جري", "horse walk": "حوافر حصان", "motorcycle": "موتوسيكل", "whoosh fast": "هووش", "frying": "طشة", "eating crunch": "قرمشة", "pour drink": "صب شاي", "stir cup": "تقليب الشاي"}
clip = lambda n, d=O: ogg(*sf.read(d / f"{n}.wav"))
label = lambda m, her: " وبعدين ".join((HER if her else MOOD)[q] for q in m) if isinstance(m, list) else (HER if her else MOOD)[m]


def fx(name, seed=2):
    y = nature.sound(name, seed=seed)
    n = int(44100 * (7 if name in BOARD[-1][1] else 4))
    if len(y) > n:
        y = y[:n].copy()
        k = int(.6 * 44100)
        y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None] ** 2
    return ogg(y * .85, 44100, .5)


def arabic(k):
    q = nature.seeds().get(k, {})
    return AR.get(k) or (q.get("ar") or nature.AR.get(k) or [k])[0]


def lean(t):
    for q in t["items"]:
        for k in ("phones", "said", "wrote"):
            q.pop(k, None)
    return t


if __name__ == "__main__":
    y, sr = sf.read(F / "out/mix.wav")
    script = json.loads((F / "script.json").read_text(encoding="utf-8"))
    src = {}
    for k, q in nature.seeds().items():
        for c in q["by"]:
            if c:
                src[c["title"]] = "freesound" if "freesound" in c.get("page", "") else "commons"
    pick = [9, 6, 3, 14, 4, 12]
    data = dict(film=ogg(y, sr), line=lean(json.loads((F / "out/timeline.json").read_text(encoding="utf-8"))), carPath=next(q["path"] for q in script["items"] if q.get("id") == "car"),
                ab=[dict(w=TEST[i], a=clip(f"test{i}", P4), b=clip(f"test{i}", P5), c=clip(f"test{i}")) for i in pick],
                say=[dict(w=t, n=NAME[w], a=clip(f"word{i}")) for i, (t, w) in enumerate(WORDS)] + [dict(w=t, n=NAME[("karim", "nour", "ziad", "hakim")[i % 4]], a=clip(f"test{i}")) for i, t in enumerate(TEST) if i not in pick],
                people=[dict(id=w, name=n, about=d, clips=[dict(label="نفس الجملة", a=clip(w + "0"))] + [dict(label=label(m, w in ("nour", "teta", "tota")), a=clip(f"{w}{i + 1}")) for i, (m, t) in enumerate(SIX[w])]) for w, n, d in PEOPLE],
                how=[dict(n=d, a=clip("how_" + m)) for m, d in HOW], feel=[dict(n=("نور " if i % 2 else "زياد ") + (HER if i % 2 else MOOD)[m], a=clip(f"feel_{m}")) for i, m in enumerate(FEELINGS)],
                crowd=[dict(n=w["name"], age=w["age"], d=d, t=t, a=clip(f"crowd{i}")) for i, (w, d, t, m) in enumerate(CROWD)], odd=[dict(n=d, t=t, a=clip(f"odd{i}")) for i, (w, d, t, m, k) in enumerate(ODD)],
                board=[dict(n=g, L=[dict(n=arabic(k), a=fx(k)) for k in L]) for g, L in BOARD], src=[sorted(k for k, v in src.items() if v == s) for s in ("commons", "freesound")], count=[len(nature.seeds()), len(nature.known())])
    html = (F / "page6.html").read_text(encoding="utf-8").replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(sys.argv[1], "w", encoding="utf-8").write(html)
    print("%.1f MB, %d recordings credited, %d effects on the board" % (len(html) / 1e6, len(src), sum(len(g["L"]) for g in data["board"])))
