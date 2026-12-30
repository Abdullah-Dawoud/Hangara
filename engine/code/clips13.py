"""The thirteenth listening test, a short one: heavy and light letters, the buzz, feelings of 11 made clean, directions in brackets, us beside a real person. -> data/page13"""
import json
import sys

import numpy as np
import soundfile as sf

import clips8
import clips12
from masri import ROOT

O = ROOT / "data/page13"
WORDS = [("nour", "أنا مش قادرة أمشي أكتر من كده."), ("karim", "امبارح بالليل كنت نايم بدري."), ("nour", "إنت عارفة هي فاكرة الكلام ده ولا لأ؟"), ("ziad", "المدرسة بتاعتنا جنب الباب الكبير."), ("karim", "النهارده الجو برة حر أوي."), ("ziad", "الناس كلها كانت واقفة قدام الباب!")]
TAGS = [("nour", "[حزينة] كان نفسي أشوفه قبل ما يسافر. [pause 0.5] [بتعيط جدا] بس مالحقتش."), ("ziad", "[متحمس] كسبنا يا جدعان! [ضحكة] [عادي] طب وهنرجع إزاي دلوقتي؟"), ("karim", "[whispers] ما تعملش صوت. [pause 0.4] [shouting] مين هناك؟"),
        ("nour", "[slightly angry] قلت لك ما تلمسش التليفون. [very angry] قلت لك كام مرة؟"), ("karim", "[sigh] [tired, slow] اليوم كان طويل أوي. [tender] المهم إنك بخير."), ("ziad", "[scared] في صوت بره. [gasp] إنت سامع؟"), ("karim", "[sarcastic] آه طبعا، إنت دايما صح. [chuckle] يا راجل يا طيب.")]


def lines():
    """Nothing of this page may ever be learned from."""
    import tags
    return {t for _, t in WORDS} | {z["say"] for _, t in TAGS for z in tags.parse(t)[0] if "say" in z} | clips12.lines()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import tags
    from hangara import Hangara
    from nutq import called
    O.mkdir(parents=True, exist_ok=True)
    h, B = Hangara(threads=6), []
    real = [b for b in json.loads((ROOT / "data/page9/lines.json").read_text(encoding="utf-8")) if b.get("real")][:4]
    T = [("words", i, w, "normal", t, {}) for i, (w, t) in enumerate(WORDS)] + [("feel", i, *z, dict(was=f"page12/feel{i}", was2=f"page11/feel{i}")) for i, z in enumerate(clips8.FEEL)] + [("tags", i, w, "normal", t, dict(raw=t)) for i, (w, t) in enumerate(TAGS)]
    T += [("real", i, b["who"], b["mood"], b["say"], dict(real=b["real"])) for i, b in enumerate(real)]
    for part, i, w, m, t, more in T:
        x, _, _, r = h.say(w, t, m, called(t) or "m")
        x = np.asarray(x, float)
        sf.write(O / f"{part}{i}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), 24000)
        B.append(dict(part=part, i=i, who=w, mood=m, say=tags.TAG.sub(" ", t).strip(), marked=h.marked(w, t, called(t) or "m"), said=r["said"], notes=r.get("notes"), **more))
        print(part, i, w, m, r["said"], "%.1f" % (len(x) / 24000), r.get("notes") or "", flush=True)
    (O / "lines.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
