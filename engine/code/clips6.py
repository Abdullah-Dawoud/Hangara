"""Every clip of the sixth page. python clips6.py [names starting with ...]"""
import json
import sys

import numpy as np
from scipy.signal import resample_poly

import clips4
import nature
import world
from clips4 import CROWD, ODD, SAME, SIX, TEST
from hangara import Hangara
from masri import ROOT

O = ROOT / "data" / "page6"
clips4.O = O
FEELINGS = "normal happy excited angry sad scared tender surprised sarcastic serious tired proud begging shouting whisper".split()
FELT = "خلاص، أنا هستناك هنا لحد ما ترجع."
# never used in teaching the voice, never tuned on: the honest exam
WORDS = [("إيه يا عم، إنت رايح فين كده؟", "ziad"), ("أيوه، البيت ده بيتنا من زمان.", "karim"), ("يوم الجمعة بنفطر فول وطعمية.", "nour"), ("الدنيا زحمة ليه كده النهارده؟", "hakim"), ("طب وأنا مالي؟ قول لصاحبك.", "ziad"), ("ضهري واجعني من الشغل طول اليوم.", "karim"),
         ("عايزة أشتري جزمة جديدة ومش لاقية مقاسي.", "nour"), ("بصراحة كده، الفيلم ما عجبنيش.", "karim"), ("استنى دقيقة، نسيت الموبايل فوق.", "ziad"), ("صلي على النبي يا حاج، حصل خير.", "teta"), ("ده أنا قلبي وقع في رجليا من الخضة.", "nour"), ("إحنا اتفقنا على إيه امبارح؟", "hakim"),
         ("اللبن فار على النار وأنا بكلمك.", "teta"), ("هو إنت لسه صغير على الكلام ده؟", "karim"), ("أبويا بيحب أم كلثوم أوي.", "tota"), ("خد بالك وإنت بتعدي الشارع.", "nour"), ("مين اللي سايب الباب مفتوح؟", "hakim"), ("الواد ده دماغه ناشفة زي أبوه.", "teta")]
HOW = [("plain", "من غير أسلوب"), ("calm", "رايق"), ("cocky", "واثق وشقي"), ("boss", "مدير"), ("shy", "مكسوف"), ("gossip", "بتاع نميمة"), ("seller", "بياع"), ("lazy", "كسلان"), ("nervous", "متوتر"), ("villain", "شرير"), ("clown", "مهرج"), ("storyteller", "حكّاء")]
HOWLINE = "اسمع بقى، أنا عندي خبر ليك، بس ما تقولش لحد."

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    O.mkdir(exist_ok=True)
    only = tuple(sys.argv[1:])
    h, B = Hangara(threads=6), []
    from big import Judge
    from tune import Listener, score
    J, ear = Judge(), Listener()

    def go(name, who, line, mood="normal", extra=None, to="m"):
        if only and not name.startswith(only):
            return
        def do():
            x, sr, m, r = h.say(who, line, mood, to)
            r = {k: v for k, v in r.items() if k != "phones"}
            r["mos"] = round(J(x, sr), 2)
            r["heard"] = ear([resample_poly(x, 2, 3)])[0]
            r["unclear"] = round(float(score([line], [r["heard"]])[0]), 1)
            if extra:
                y = resample_poly(x, 147, 80)
                R = np.random.default_rng(3)
                if "through" in extra:
                    y = nature.through(R, y, extra["through"])
                if "place" in extra:
                    y = world.space(R, np.stack([y, y], 1), extra["place"], extra.get("wet"))
                x, sr = 0.8 * y / np.abs(y).max(), 44100
            return x, sr, m, r
        r = clips4.keep(name, do)
        if mood != "whisper":
            B.append((name, r["mos"], r["unclear"]))
        print("%-12s mos %.2f unclear %4.1f %s | %s | %s" % (name, r["mos"], r["unclear"], line, r["said"], r["heard"] if r["unclear"] > 8 else ""), flush=True)

    for i, t in enumerate(TEST):
        go(f"test{i}", ("karim", "nour", "ziad", "hakim")[i % 4], t)
    for i, (t, w) in enumerate(WORDS):
        go(f"word{i}", w, t)
    for w, S in SIX.items():
        go(f"{w}0", w, SAME)
        for i, (m, t) in enumerate(S):
            go(f"{w}{i + 1}", w, t, m)
    for m, _ in HOW:
        go(f"how_{m}", {"like": "ziad", "name": "ziad", "manner": m}, HOWLINE)
    for m in FEELINGS:
        go(f"feel_{m}", "nour" if FEELINGS.index(m) % 2 else "ziad", FELT, m)
    for i, (w, _, t, m) in enumerate(CROWD):
        go(f"crowd{i}", w, t, m)
    for i, (w, _, t, m, k) in enumerate(ODD):
        go(f"odd{i}", w, t, m, k)
    a = np.array([b[1:] for b in B])
    print("all %d: mos %.2f, unclear %.1f%%; weakest:" % (len(B), *a.mean(0)), sorted(B, key=lambda b: b[1])[:8])
    print("least clear:", sorted(B, key=lambda b: -b[2])[:14])
