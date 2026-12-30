"""The seventh listening test: feelings (the old way beside the new), the words he found wrong, one throat in many languages. -> data/page7/*.wav   python clips7.py"""
import json
import sys

import numpy as np
import soundfile as sf

from clips6 import TEST
from masri import ROOT

O = ROOT / "data/page7"
# (who, feeling, what the old way called it, words)
ACTS = [("nour", "excited", "excited", "مش هتصدق! قبلوني في الشغل! قبلوني خلاص!"), ("ziad", "excited", "excited", "يلا بسرعة يا جماعة، الماتش هيبدأ دلوقتي!"),
        ("ziad", "angry", "angry", "قلت لك مية مرة ما تلمسش حاجتي! إنت ما بتفهمش؟"), ("nour", "angry", "angry", "كفاية بقى! أنا زهقت منك ومن كلامك ده كله."),
        ("karim", "sad", "sad", "كان نفسي أقول له إني بحبه، بس ما لحقتش."), ("nour", "crying", "sad", "سيبني لوحدي، أنا مش قادرة أتكلم دلوقتي."),
        ("karim", "happy", "happy", "أخيرا رجعت! البيت كان ناقصك والله."), ("nour", "surprised", "surprised", "إيه ده؟ إنت بتتكلم بجد؟ ده حصل إمتى؟"),
        ("nour", "sarcastic", "sarcastic", "لا والله؟ برافو عليك، شاطر أوي يا أخويا."), ("ziad", "scared", "scared", "في حد بره. سامع؟ في حد بيفتح الباب."),
        ("karim", "begging", "begging", "أبوس إيدك، اديني فرصة واحدة بس."), ("teta", "tender", "tender", "ما تخافش يا حبيبي، أنا جنبك هنا."),
        ("karim", "disgusted", "sarcastic", "إيه الريحة دي؟ مين ساب الأكل كده؟"), ("ziad", "shouting", "shouting", "الحقوني! حد يلحقني! افتحوا الباب!"), ("hakim", "proud", "proud", "أنا اللي بنيت البيت ده بإيدي، طوبة طوبة.")]
TURN = [("nour", ["tender", "angry"], "كنت مستنياك يا حبيبي. بس إنت كدبت عليا!"), ("karim", ["happy", "sad"], "كنا بنضحك كل يوم. ودلوقتي البيت فاضي."), ("ziad", ["scared", "excited"], "في حاجة بتتحرك هناك. ده الكلب بتاعي! لقيته!")]
WORDS = [("أنا مش مصدقة اللي أنا شايفاه!", "nour"), ("هي مصدقة كل كلمة بيقولها.", "karim"), ("النضارة مكسرة، والشنطة متقطعة.", "ziad"), ("نفسي في طبق كشري وبعده رز بلبن.", "karim"), ("يوم التلات عندي امتحان صعب.", "nour"),
         ("الكمبيوتر بيهنج من الصبح.", "ziad"), ("وبعدين خرج وقفل الباب وراه.", "hakim"), ("القصة دي حصلت من زمان أوي.", "hakim"), ("وحشتني أوي، فينك كل ده؟", "teta"), ("هي مستعجلة ومتضايقة من الزحمة.", "nour"),
         ("الظابط ضرب طلقة في الهوا.", "karim"), ("صاحبتي مسافرة إسكندرية بكرة.", "nour"), ("المطر نضف الشارع كله.", "ziad"), ("عايزة مكرونة بالصلصة، ومن غير بصل.", "tota"), ("وطلب مني المعلقة، وبقى ياكل بسرعة.", "karim"), ("الأوضة ضلمة، افتحي الشباك.", "teta"),
         ("ده كداب، وكل تجربة معاه كارثة.", "ziad"), ("خد بالك من الطريق، الأرض مبلولة.", "hakim")]
WORLD = {"ziad": [("مصري وإنجليزي", "عندي meeting مهم بكرة، ابعتلي الـ link على WhatsApp.", None), ("English", "I can't believe it, this is the best day of my life!", "en"), ("Español", "Hola amigo, ¿cómo estás? Vamos a la playa.", "es")],
         "nour": [("مصري وإنجليزي", "الـ laptop بتاعي محتاج update، والـ password مش راضي يفتح.", None), ("English", "Listen, I really need to talk to you about something important.", "en"), ("Français", "Bonjour, je suis très contente de vous voir ce soir.", "fr")],
         "karim": [("مصري وإنجليزي", "الـ presentation كانت تحفة، بس الـ deadline بكرة الصبح.", None), ("English", "Take it easy, my friend. Everything is going to be fine.", "en"), ("Français", "La vie est belle, mais le café est froid.", "fr")],
         "hakim": [("مصري وإنجليزي", "الـ technology غيرت حياتنا كلها، بس الإنسان زي ما هو.", None), ("English", "Once upon a time, in a city that never sleeps, there was a boy who dreamed.", "en")],
         "teta": [("مصري وإنجليزي", "ابعتلي الصور على Facebook يا حبيبي.", None), ("English", "Come here, my dear, dinner is ready.", "en")],
         "tota": [("مصري وإنجليزي", "ماما، ممكن أتفرج على YouTube شوية؟", None), ("English", "Mommy, can I have some ice cream please?", "en")]}


def lines():
    """Nothing of this page may ever be learned from."""
    return {t for *_, t in ACTS} | {t for *_, t in TURN} | {t for t, _ in WORDS} | {x[1] for v in WORLD.values() for x in v}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from hangara import HEART, Hangara
    import hangara
    O.mkdir(parents=True, exist_ok=True)
    h = Hangara()
    hangara.HEART = ROOT / "none"
    old = Hangara()
    old.soul = None

    def keep(name, x, sr=24000):
        x = np.asarray(x, float)
        sf.write(O / f"{name}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), sr)
    for i, (w, m, was, t) in enumerate(ACTS):
        keep(f"act{i}_old", old.say(w, t, was, "m")[0])
        for k in range(3):
            keep(f"act{i}_{k}", h.say(w, t, m, "m", take=k)[0])
    for i, (w, m, t) in enumerate(TURN):
        keep(f"turn{i}", h.say(w, t, m, "m")[0])
    for i, (t, w) in enumerate(WORDS):
        keep(f"word{i}", h.say(w, t, "normal", "m")[0])
    for w, L in WORLD.items():
        for i, (_, t, g) in enumerate(L):
            keep(f"lang_{w}{i}", h.say(w, t, "normal", "m", lang=g)[0])
    print(len(list(O.glob("*.wav"))), "clips")
