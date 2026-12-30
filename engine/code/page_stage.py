"""Listening page for the clean throat: choose a voice, then hear the moods, before against after, and a short dialogue."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import sfx
from base_lines import LINES, OUT as FLAT, SAME
from masri import ROOT
from page_ogg import ogg
from purity import purity
from stage import PEOPLE, perform
from throat import Take

sys.stdout.reconfigure(encoding="utf-8")
MOOD = {"happy": "فرحان", "excited": "متحمس", "angry": "غضبان", "sad": "حزين", "scared": "خايف", "tender": "حنين",
        "surprised": "متفاجئ", "sarcastic": "بيتريق", "serious": "جد"}
WHO = {"ziad": "زياد: شاب سريع ونشيط", "karim": "كريم: شاب صوته ناعم", "omar": "عمر: مراهق", "hakim": "حكيم: صوت أفلام تقيل",
       "nour": "نور: بنت", "adam": "الراجل الهادي القديم، بعد التنضيف"}
takes = {}


def take(n):
    if n not in takes:
        takes[n] = Take(*sf.read(FLAT / f"{n}.wav"))
    return takes[n]


def say(who, line, mood="normal", **k):
    T = take(f"{PEOPLE[who]['src']}-{line}")
    return perform(None, T.sr, who, mood, take=T, **k)


voices = [[f"voice-{w}", t, [["", ogg(*say(w, "same"))], ["", ogg(*say(w, "surprised"))]]] for w, t in WHO.items()]
clean, meter = [], []
for m in ("angry", "sad", "scared"):
    a, r = sf.read(ROOT / f"data/body/m-same-{m}.wav")
    b, r2 = say("adam", "same", m)
    meter += [(purity(a, r)["buzz"], purity(b, r2)["buzz"])]
    clean.append([f"clean-{m}", MOOD[m], [["اللي فات", ogg(a, r)], ["دلوقتي", ogg(b, r2)]]])
mood = [[f"mood-{m}", f"{t}: «{SAME}»", [["زياد", ogg(*say("ziad", "same", m))], ["كريم", ogg(*say("karim", "same", m))]]] for m, t in MOOD.items()]
own = [[f"own-{m}", f"{MOOD[m]}: {LINES[m]}", [["زياد" if i % 2 else "نور", ogg(*say("ziad" if i % 2 else "nour", m, m))]]]
       for i, m in enumerate(k for k in LINES if k in MOOD)]
up = lambda q: resample_poly(q[0], 147, 80) * 1.5
A, B, C = up(say("nour", "scared", "scared")), up(say("ziad", "whisper", "serious")), up(say("nour", "surprised", "surprised"))
s = lambda x: len(x) / 44100
t1 = 2.6
t2 = t1 + s(A) + 0.5
t3 = t2 + s(B) + 2.2
ev = [(0.0, "wind", dict(dur=t3 + s(C) + 1.5, gain=0.22)), (0.8, "creak", dict(gain=0.4, far=0.5, pan=0.5)), (1.6, "knock", dict(gain=0.7, pan=0.5)),
      (t2 + s(B) + 0.3, "creak", dict(gain=0.5, pan=0.5, seed=3)), (t2 + s(B) + 1.4, "thunder", dict(gain=0.6, far=0.4))]
play = [["scene", "نور خايفة، وزياد بيهدّيها، وبعدها الباب بيتفتح", [["", ogg(sfx.scene(ev, [(t1, A), (t2, B), (t3, C)]), 44100)]]]]
data = [
    ["اختار الصوت", "كل صوت بيقول جملتين. قول لي مين يبقى الصوت الأساسي.", voices],
    ["الزنة والأصوات الزيادة", "نفس الراجل القديم، قبل وبعد. ركّز على نقاء الصوت بس.", clean],
    ["المشاعر بأصوات جديدة", "من غير أي شهقة أو نَفَس مضاف. الإحساس كله من الصوت نفسه.", mood],
    ["كل إحساس بجملته", "الكلام هنا لايق على الإحساس.", own],
    ["حوار مع مؤثرات", "صوتين ومؤثرات في ملف واحد.", play],
]
src = (Path(__file__).parent / "page_actor.py").read_text(encoding="utf-8")
PAGE = re.search(r'PAGE = """(.*?)"""', src, re.S)[1]
PAGE = PAGE.replace("actor-1", "stage-1").replace("جسم الممثّل: أول نتيجة", "الحنجرة النقية").replace("<title>جسم الممثّل", "<title>الحنجرة النقية")
PAGE = PAGE.replace("قيّم الجديد: 1 يعني وحش و5 يعني ممتاز. اسمع بسماعة لو تقدر.", "1 يعني وحش و5 يعني ممتاز. اسمع بسماعة عشان تحكم على النقاء.")
PAGE = PAGE.replace("التمثيل والنفس والضحك والمؤثرات معادلات من شغلنا.", "تغيير الأصوات والمشاعر والمؤثرات معادلات من شغلنا.")
html = PAGE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("written %.1f MB, %d rows, %d clips" % (len(html) / 1e6, sum(len(q[2]) for q in data), html.count("T2dnUw")))
print("buzz before/after (dB):", [(round(a, 1), round(b, 1)) for a, b in meter])
