"""The eleventh listening test: no mutes between words, a ص that follows its word, words with two readings, feelings that sit on one word. -> data/page11"""
import json
import sys

import numpy as np
import soundfile as sf

import clips8
import clips10
from clips10 import MOODS, SAME
from masri import ROOT

O = ROOT / "data/page11"
SAD = [("nour", "ماما عملت صواني بطاطس وصينية مكرونة."), ("karim", "صاحبي صحي الصبح على صوت العصافير."), ("ziad", "بصراحة، الصورة دي أصلا مش صورتي."), ("nour", "صدقني، الصندوق الصغير كان في الصالة."),
       ("karim", "المصنع وصل الطلب قبل الصيف بأسبوع."), ("ziad", "بص، الشخص ده خلص العصير كله لوحده.")]
THIS = [("nour", "sad", "كان نفسي تكون معانا الليلة دي."), ("karim", "normal", "السنة دي أحسن من السنة اللي فاتت.")]
WORDS = [("karim", "هخلص الشغل بدري، أول ما المكنة تخلص الدورة."), ("nour", "كبر الخط شوية، أصل نظري ضعف لما كبرت."), ("ziad", "بطارية الموبايل فضيت، وأنا فضيت الشنطة على الشاحن."), ("nour", "أكل العيال جاهز، بس مين أكل الجبنة؟"),
         ("karim", "سخن المية، ولما تسخن ناديني."), ("ziad", "وقع على رجله، وركبته ورمت.")]
KEY = [("nour", "normal", "*أنا* ما قلتش إنه سرق الفلوس."), ("nour", "normal", "أنا ما قلتش إنه *سرق* الفلوس."), ("nour", "normal", "أنا ما قلتش إنه سرق *الفلوس*."),
       ("karim", "sarcastic", "طبعا يا سيدي، إنت بتفهم في *كل* حاجة."), ("ziad", "angry", "أنا قلت لك *ميت* مرة، ما تلمسش حاجتي."), ("nour", "begging", "خليك معايا *شوية* بس، ما تمشيش.")]


def lines():
    """Nothing of this page may ever be learned from."""
    return {t for _, t in SAD + WORDS} | {t for *_, t in THIS} | {t.replace("*", "") for *_, t in KEY} | clips10.lines()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from hangara import Hangara
    O.mkdir(parents=True, exist_ok=True)
    h, B = Hangara(threads=6), []
    T = [("mood", i, w, m, SAME, None) for i, (w, m) in enumerate(MOODS)] + [("key", i, *z, None) for i, z in enumerate(KEY)] + [("feel", i, *z, f"page10/feel{i}") for i, z in enumerate(clips8.FEEL)]
    T += [("sad", i, w, "normal", t, None) for i, (w, t) in enumerate(SAD)] + [("words", i, w, "normal", t, None) for i, (w, t) in enumerate(WORDS)] + [("words", 6 + i, *z, None) for i, z in enumerate(THIS)] + [("talk", i, *z, f"page10/talk{i}") for i, z in enumerate(clips8.TALK)]
    for part, i, w, m, t, was in T:
        to = "f" if w == "tota" else "m"
        x, _, _, r = h.say(w, t, m, to)
        x = np.asarray(x, float)
        sf.write(O / f"{part}{i}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), 24000)
        B.append(dict(part=part, i=i, who=w, mood=m, say=t.replace("*", ""), marked=h.marked(w, t.replace("*", ""), to), said=r["said"], key=r.get("key"), was=was, real=None))
        print(part, i, w, m, B[-1]["marked"], "|", r["said"], "|", r.get("key"), "%.1f" % (len(x) / 24000))
    (O / "lines.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
