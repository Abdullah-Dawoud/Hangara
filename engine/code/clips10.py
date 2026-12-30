"""The tenth listening test: one sentence in every feeling; laughs and sighs; words that change with their neighbours; last time's feelings beside today's. -> data/page10"""
import json
import sys

import numpy as np
import soundfile as sf

import clips8
import clips9
from masri import ROOT

O = ROOT / "data/page10"
SAME = "أنا كلمته امبارح، وقال لي إنه جاي النهارده."
MOODS = [("nour", m) for m in ("normal", "happy", "sad", "angry", "scared", "surprised", "crying")] + [("ziad", m) for m in ("normal", "excited", "angry", "sad", "scared")] + [("karim", m) for m in ("normal", "happy", "angry", "sad", "tender", "sarcastic")]
HUMAN = [("karim", "happy", "[ضحكة] إنت فاكر يوم ما وقعنا في المية بهدومنا؟"), ("nour", "sad", "[تنهيدة] كان نفسي تكون معانا الليلة دي."), ("ziad", "surprised", "[شهقة] مين اللي طفى النور؟"), ("nour", "crying", "ما كنتش متخيلة إنك تمشي. [عياط] ليه كده؟"),
         ("nour", "happy", "بطل بقى، بطني وجعتني! [ضحكة]"), ("karim", "tired", "[تنهيدة] اليوم كان طويل أوي، عايز أنام."), ("tota", "happy", "[ضحكة] القطة لابسة نضارة جدو!"), ("hakim", "serious", "[نحنحة] نبدأ الحكاية من الأول خالص.")]
WORDS = [("nour", "صدقتني لما قلت لك إنه هيرجع؟"), ("karim", "هي صدقتني، بس أخوها ما صدقش."), ("ziad", "الجواب وصلكم ولا لسه؟ أنا بعته عشان يوصلكم بدري."), ("karim", "استنوا، السواق هيوصلكم لحد باب البيت."), ("nour", "سامحتني وضحكت، وقالت لي خلاص."), ("ziad", "إنت سبتني لوحدي ونسيتني."),
         ("karim", "خلي بالك، الخزنة دي فيها أخبار خطيرة."), ("nour", "خالتي خبزت خمس صواني، وخبتهم من خالي.")]


def lines():
    """Nothing of this page may ever be learned from."""
    from nafas import TAG
    return {SAME} | {TAG.sub(" ", t).strip() for *_, t in HUMAN} | {t for _, t in WORDS} | clips9.lines()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from hangara import Hangara
    O.mkdir(parents=True, exist_ok=True)
    h, B = Hangara(threads=6), []
    T = [("mood", i, w, m, SAME, None) for i, (w, m) in enumerate(MOODS)] + [("human", i, *z, None) for i, z in enumerate(HUMAN)]
    T += [("feel", i, *z, f"page9/feel{i}") for i, z in enumerate(clips8.FEEL)] + [("words", i, w, "normal", t, None) for i, (w, t) in enumerate(WORDS)] + [("talk", i, *z, f"page9/talk{i}") for i, z in enumerate(clips8.TALK)]
    for part, i, w, m, t, was in T:
        to = "f" if w == "tota" else "m"
        x, _, _, r = h.say(w, t, m, to)
        x = np.asarray(x, float)
        sf.write(O / f"{part}{i}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), 24000)
        B.append(dict(part=part, i=i, who=w, mood=m, say=t, marked=h.marked(w, t, to), said=r["said"], was=was, real=None))
        print(part, i, w, m, B[-1]["marked"], "|", r["said"])
    (O / "lines.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
