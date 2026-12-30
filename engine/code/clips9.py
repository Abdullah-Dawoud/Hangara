"""The ninth listening test: after the scale (mizan.py). Real Cairenes beside the engine on their own sentences; the catch of ق; last time's lines again. -> data/page9"""
import json
import re
import sys

import numpy as np
import soundfile as sf

import clips8
from masri import ROOT

O = ROOT / "data/page9"
QAF = [("nour", "صدقني يا كريم، أنا مش بكدب عليك."), ("karim", "قلت لك الحقيقة، صدقتني ولا لأ؟"), ("ziad", "دلوقتي بقى عندي وقت أقعد معاك."), ("nour", "الدقيقة بتفرق، وأنا مستعجلة."), ("karim", "بقالي ساعة واقف قدام الباب."), ("ziad", "عايز اعمل حاجة حلوة النهارده."), ("hakim", "كان موقف صعب، بس القصة خلصت على خير.")]
# recordings of the ArzEn corpus (Hamed, Vu, Abdennadher 2020; CC BY-SA 4.0); none of them taught the engine its timing
REAL = [("S17-C03-R17_080166-080517", "مش بحب اتعامل مع شخص شايف نفسه أذكى واحد في الدنيا."), ("S10-C03-R10_071373-071739", "يعني عندهم إنك تشتغل دي مش حاجة صعبة."), ("I02-C03-R05_020413-020713", "إيه أكتر هواية بتحب تعملها في وقتك الفاضي؟"),
        ("S02-C03-R02_079433-079722", "لا، ما عنديش مشكلة خالص في الحكاية دي."), ("S21-C03-R21_049868-050049", "مش عارفة، كان عاجبني جدا.")]


def lines():
    """Nothing of this page may ever be learned from."""
    return {t for _, t in QAF} | {t for _, t in REAL} | clips8.lines()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from hangara import Hangara
    from throat import level
    from scipy.signal import resample_poly
    O.mkdir(parents=True, exist_ok=True)
    h, B = Hangara(threads=6), []
    T = [("real", i, None, "normal", t, u) for i, (u, t) in enumerate(REAL)] + [("qaf", i, w, "normal", t, None) for i, (w, t) in enumerate(QAF)]
    T += [("story", i, "hakim", m, t, None) for i, (t, m) in enumerate(clips8.STORY)] + [("talk", i, w, m, t, None) for i, (w, m, t) in enumerate(clips8.TALK)] + [("feel", i, w, m, t, None) for i, (w, m, t) in enumerate(clips8.FEEL)]
    for part, i, w, m, t, u in T:
        to = "f" if w == "tota" else "m"
        if u:                                                        # the engine answers with a voice of the same kind
            y, sr = sf.read(ROOT / "data/arzen/clips" / (u + ".flac"))
            y = resample_poly(y if y.ndim < 2 else y.mean(1), 3, 2)
            from keep import Wave
            W = Wave(y, 24000)
            w = "nour" if 2 ** np.median(W.l[W.on]) > 165 else "karim"
            y = level(y - y.mean(), 24000)
            sf.write(O / f"{part}{i}_real.wav", y * min(1, .97 / np.abs(y).max()), 24000)
        t_ = t.replace("وفجأة سمعت", "وفجأة سمعت\u0652")                # the girl heard, not I: one mark says it
        x = np.asarray(h.say(w, t_, m, to)[0], float)
        sf.write(O / f"{part}{i}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), 24000)
        B.append(dict(part=part, i=i, who=w, mood=m, say=t, marked=h.marked(w, t_, to), said=h.said, was=f"page8/{part}{i}" if part in ("story", "talk", "feel") else None, real=f"page9/{part}{i}_real" if u else None))
        print(part, i, w, m, B[-1]["marked"], "|", h.said)
    (O / "lines.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
