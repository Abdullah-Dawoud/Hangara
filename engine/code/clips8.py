"""The eighth listening test: the Egyptian voice after the squeak, the stretching and the foreign tune were taken out. -> data/page8/*.wav + lines.json"""
import json
import sys

import numpy as np
import soundfile as sf

from masri import ROOT

O = ROOT / "data/page8"
STORY = [("البنت خرجت من البيت وقفلت الباب وراها.", "normal"), ("مشيت لوحدها في الشارع، والدنيا كانت ضلمة.", "serious"), ("وفجأة سمعت صوت غريب جاي من ورا الشجرة.", "scared"), ("بصت وراها، لقت قطة صغيرة بردانة وجعانة.", "normal"), ("ضحكت وشالتها، ومن يومها بقوا أصحاب.", "happy")]
TALK = [("nour", "normal", "أنا مش مصدقة اللي أنا شايفاه!"), ("ziad", "normal", "والله العظيم أنا ما عملتش حاجة، صدقني."), ("karim", "normal", "طيب، نشرب الشاي الأول وبعدين نقعد نتكلم."), ("nour", "normal", "هي قالت لي إنها مستعجلة ومش هتقدر تستنى."),
        ("ziad", "normal", "الكمبيوتر بيهنج من الصبح، ومش عارف أشتغل."), ("teta", "normal", "وحشتني أوي يا حبيبي، فينك كل ده؟"), ("hakim", "normal", "القصة دي حصلت من زمان، في بيت قديم في القاهرة."), ("tota", "normal", "ماما، أنا عايزة مكرونة بالصلصة."),
        ("karim", "normal", "النهارده هنتكلم عن قصة حقيقية حصلت في مصر."), ("ziad", "normal", "اشتركوا في القناة وفعلوا الجرس، عشان يوصلكم كل جديد.")]
FEEL = [("ziad", "angry", "قلت لك مية مرة ما تلمسش حاجتي! إنت ما بتفهمش؟"), ("nour", "angry", "كفاية بقى! أنا زهقت منك ومن كلامك ده كله."), ("nour", "surprised", "إيه ده؟ إنت بتتكلم بجد؟ ده حصل إمتى؟"), ("ziad", "excited", "يلا بسرعة يا جماعة، الماتش هيبدأ دلوقتي!"),
        ("karim", "sad", "كان نفسي أقول له إني بحبه، بس ما لحقتش."), ("nour", "crying", "سيبني لوحدي، أنا مش قادرة أتكلم دلوقتي."), ("karim", "happy", "أخيرا رجعت! البيت كان ناقصك والله."), ("ziad", "scared", "في حد بره. سامع؟ في حد بيفتح الباب.")]
WAS = {"أنا مش مصدقة اللي أنا شايفاه!": "word0", **{t: f"act{i}_0" for i, t in enumerate(["", "يلا بسرعة يا جماعة، الماتش هيبدأ دلوقتي!", "قلت لك مية مرة ما تلمسش حاجتي! إنت ما بتفهمش؟", "كفاية بقى! أنا زهقت منك ومن كلامك ده كله.", "كان نفسي أقول له إني بحبه، بس ما لحقتش.", "سيبني لوحدي، أنا مش قادرة أتكلم دلوقتي.",
                                                                                      "أخيرا رجعت! البيت كان ناقصك والله.", "إيه ده؟ إنت بتتكلم بجد؟ ده حصل إمتى؟", "", "في حد بره. سامع؟ في حد بيفتح الباب."]) if t}}


def lines():
    """Nothing of this page may ever be learned from."""
    return {t for t, _ in STORY} | {t for *_, t in TALK + FEEL}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from hangara import Hangara
    O.mkdir(parents=True, exist_ok=True)
    h, B = Hangara(threads=6), []
    for part, L in (("story", [("hakim", m, t) for t, m in STORY]), ("talk", TALK), ("feel", FEEL)):
        for i, (w, m, t) in enumerate(L):
            to = "f" if w == "tota" else "m"
            x = np.asarray(h.say(w, t, m, to)[0], float)
            sf.write(O / f"{part}{i}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), 24000)
            B.append(dict(part=part, i=i, who=w, mood=m, say=t, marked=h.marked(w, t, to), said=h.said, was=WAS.get(t)))
            print(part, i, w, m, B[-1]["marked"], "|", h.said)
    (O / "lines.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
