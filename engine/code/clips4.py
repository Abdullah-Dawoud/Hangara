"""Every voice clip of page 3, made once and kept. python clips3.py"""
import json
import sys

import numpy as np
import soundfile as sf

import nature
from cast import Cast
from masri import ROOT
from real import NAMES, look

sys.stdout.reconfigure(encoding="utf-8")
O = ROOT / "data" / "page4"
O.mkdir(exist_ok=True)

# how a word is said, not how it is written: (what is written, what an Egyptian says, who)
SAY = [("قلت لك مية مرة!", "ميت مرة", "karim", "angry"), ("معايا تلتمية جنيه بس.", "تلتميت جنيه", "ziad", "normal"), ("اشرب مية ساقعة يا حبيبي.", "مَيّة", "teta", "tender"), ("المية مقطوعة من الصبح.", "المَيّة", "nour", "angry"),
       ("مرات أخويا جاية بكرة.", "مِرات أخويا", "nour", "normal"), ("دي حكاية حب قديمة.", "حكايت حب", "hakim", "serious"), ("شفت الضابط اللي كسر الباب؟", "الظابط / كَسَّر", "ziad", "surprised"), ("قريت خمسة كتب في أسبوع.", "خمس كُتُب", "karim", "proud")]
SIX = {"ziad": [("excited", "يا كريم! تعالى بسرعة، مش هتصدق اللي حصل!"), ("angry", "قلت لك مية مرة ما تلمسش حاجتي!")],
       "karim": [("normal", "طيب، نشرب الشاي الأول، وبعدين نشوف."), ("sarcastic", "آه طبعا، وأنا بقى المفروض أصدق الكلام ده.")],
       "nour": [("happy", "أنا مبسوطة أوي النهارده! تعالوا بقى أحكي لكم اللي حصل."), (["tender", "angry"], "أنا كنت فاكراك صاحبي، بس انت طلعت كداب!")],
       "hakim": [("serious", "كان يا ما كان، في مدينة عمرها ما بتنام، راجل بيدور على صوته."), ("whisper", "وفي اللحظة دي، سمع حد بينده عليه من ورا الباب.")],
       "teta": [("tender", "تعالى يا حبيبي، أنا عاملالك الأكل اللي بتحبه."), ("angry", "يا واد انزل من على السلم، هتقع وتتكسر!")],
       "tota": [("happy", "ماما، ماما! في قطة صغيرة على الباب، ممكن ناخدها عندنا؟"), ("sad", "أنا مش عايزة أنام، أنا خايفة من الضلمة.")]}
SAME = "بص، أنا مستنيك من الصبح، ومش عارف أعمل ايه."
P = lambda n, s, a, about, line, mood="normal", **k: (dict(name=n, sex=s, age=a, **k), about, line, mood)
CROWD = [
    P("الأسطى عبده", "m", 45, "ميكانيكي، صوته مبحوح وعالي", "العربية دي عايزة شغل كتير يا باشا.", rough=0.5, press=0.6), P("دكتور مجدي", "m", 50, "دكتور، بيتكلم من مناخيره وبالراحة", "خد الدوا ده بعد الأكل، وتعالى لي الأسبوع الجاي.", nose=0.65, pace=0.92),
    P("أم سعيد", "f", 52, "جارة، صوتها قوي", "يا بنتي أنا شفته بعيني، نازل من عند الجيران!", "surprised", press=0.6), P("سيد التوكتوك", "m", 19, "شاب خفيف وسريع", "على فين يا نجم؟ اركب، ده أنا هوصلك في دقيقة.", "happy", pace=1.2),
    P("الحاج فتحي", "m", 78, "راجل عجوز، صوته بيرتعش", "الله يرحم أيام زمان، كانت الناس غير الناس."), P("ليلى", "f", 28, "مذيعة، صوتها هادي ومليان هوا", "مساء الخير، معاكم ليلى، وحلقة النهارده عن النيل.", air=0.4, press=-0.4),
    P("سوسن", "f", 35, "موظفة، بتتكلم من مناخيرها", "الورق ناقص ختم، فوت علينا بكرة.", "sarcastic", nose=0.75), P("المعلم حنفي", "m", 58, "صاحب قهوة، صدره واسع", "واحد شاي سكر زيادة يا ابني، بسرعة!", "proud", throat=0.85, chest=5, hz=88),
    P("كابتن وائل", "m", 33, "معلق كورة", "الكورة في الشبكة! جول! جول يا جماعة!", "shouting", hz=150, press=0.5), P("حمادة", "m", 9, "ولد شقي", "والله ما أنا اللي كسرت الإزاز!", "scared"),
    P("مريم", "f", 11, "بنت شاطرة", "أنا خلصت الواجب كله لوحدي.", "proud"), P("مدام نادية", "f", 63, "مدرسة متقاعدة", "اقعد ساكت يا ولد، واسمع الكلام للآخر.", "serious", clear=1.2),
    P("شيخ منصور", "m", 70, "شيخ، صوته رخيم", "يا ابني، الصبر مفتاح الفرج.", "tender", chest=4, ring=4), P("ميدو", "m", 24, "كسلان ولسه صاحي", "سيبني أنام، أنا تعبان جدا.", "tired", creak=0.5, clear=0.8),
    P("سارة", "f", 21, "طالبة سريعة الكلام", "استنى بس، ده أنا لسه ما حكيتش لك أهم حتة!", "excited", pace=1.18), P("عم حسين", "m", 68, "بواب طيب", "اتفضل يا أستاذ، الأسانسير بايظ من امبارح."),
]
ODD = [
    (dict(name="الغول", sex="m", hz=60, throat=0.72, mouth=0.78, growl=0.55, rough=0.35), "غول ضخم", "مين اللي صحاني من النوم؟", "angry", {}), (dict(name="الجنية", sex="f", hz=330, throat=1.24, mouth=1.26, air=0.15), "جنية قد الكف", "اطلب أي حاجة في الدنيا، وأنا أعملها لك!", "happy", {}),
    (dict(like="hakim", name="الشبح", air=0.8, press=-0.8), "شبح في كهف", "أنا مستنيك من مية سنة.", "sad", dict(place="cave", wet=0.55)), (dict(like="karim", name="كريم في التليفون"), "كريم في التليفون", "ألو، أيوه، أنا في الطريق.", "normal", dict(through="phone")),
    (dict(name="أمين الشرطة", sex="m", age=40, press=0.6), "ظابط بميكروفون", "اقف على جنب يا صاحب العربية البيضا!", "shouting", dict(through="megaphone", place="street", wet=0.25)), (dict(like="nour", name="نور ورا الحيطة"), "نور من ورا الحيطة", "افتح الباب، أنا عارفة إنك جوه!", "angry", dict(through="wall")),
]


def keep(name, make):
    f = O / (name + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    x, sr, m, r = make()
    sf.write(O / (name + ".wav"), x, sr)
    f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    return r


TEST = ["يا عم سيبك من الكلام ده وتعالى نقعد على القهوة.", "هو فين المفتاح اللي كنت حاطه على الترابيزة؟", "الراجل ده بيكدب عليك، ما تصدقوش.", "ركبت القطر من محطة مصر الساعة سبعة الصبح.", "الدنيا حر أوي النهارده، افتح الشباك شوية.", "كان عندي حلم غريب امبارح.",
        "أمي عملت لنا محشي وبط النهارده.", "عندي امتحان بكرة، ولسه ما ذاكرتش.", "الولد وقع من على السلم ورجله اتكسرت.", "حرام عليك، ده لسه طفل صغير.", "التليفون فصل شحن وأنا في الشارع.", "حط الأكل في التلاجة قبل ما يبوظ.",
        "وحشتني أوي يا صاحبي، فينك من زمان؟", "لو سمحت عايز اتنين كيلو طماطم.", "احكي لي حكاية قبل ما أنام.", "البحر كان عالي والموج بيضرب في الصخر."]


if __name__ == "__main__":
    c = Cast()
    bad = []

    def go(name, who, line, mood, extra=None, to="m"):
        def make():
            x, sr, m, r = c.say(who, line, mood, to)
            if extra:
                from scipy.signal import resample_poly
                import world
                y = resample_poly(x, 147, 80)
                R = np.random.default_rng(3)
                if "through" in extra:
                    y = nature.through(R, y, extra["through"])
                if "place" in extra:
                    y = world.space(R, np.stack([y, y], 1), extra["place"], extra.get("wet"))
                x, sr = 0.8 * y / np.abs(y).max(), 44100
            return x, sr, m, r
        r = keep(name, make)
        bad.append((r["unclear"], r["strange"]))
        print("%-10s unclear %4.1f strange %.2f  %s | %s" % (name, r["unclear"], r["strange"], line, r["heard"] if r["unclear"] > 4 else ""), flush=True)

    for i, (t, _, w, m) in enumerate(SAY):
        go(f"say{i}", w, t, m)
    for i, t in enumerate(TEST):
        go(f"test{i}", ("karim", "nour", "ziad", "hakim")[i % 4], t, "normal")
    for w, L in SIX.items():
        go(f"{w}0", w, SAME, "normal")
        for i, (m, t) in enumerate(L):
            go(f"{w}{i + 1}", w, t, m)
    for i, (w, _, t, m) in enumerate(CROWD):
        go(f"crowd{i}", w, t, m)
    for i, (w, _, t, m, k) in enumerate(ODD):
        go(f"odd{i}", w, t, m, k)
    b = np.array(bad)
    print("all: unclear %.1f%%, strange %.2f" % (b[:, 0].mean(), b[:, 1].mean()))
