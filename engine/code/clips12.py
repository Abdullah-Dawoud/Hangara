"""The twelfth listening test: the words he marked, feelings lived whole (ruh.py), a face that leads the voice (wagh.py), laughs in everybody's own voice. -> data/page12"""
import json
import sys

import numpy as np
import soundfile as sf

import clips8
import clips11
from clips10 import MOODS, SAME
from masri import ROOT

O = ROOT / "data/page12"
WORDS = [("nour", "ماما، تعالي شوفي أنا لقيت إيه."), ("karim", "امبارح كان الجو أحلى من النهارده."), ("ziad", "صدقني، أنا كنت في البيت طول اليوم."), ("nour", "عايزة إزازة مية ساقعة."), ("karim", "العربية غرقت في المطر امبارح.")]
# who, the face in the picture (as a video engine would hand it over), how to say it to him, how to draw it: brows (down -1 .. up 1), their slant (angry -1 .. sad 1), eyes, mouth curve, mouth open
FACE = [("nour", {"browOuterUpLeft": .9, "eyeWideLeft": .9, "jawOpen": .7}, "حواجب مرفوعة، وبق مفتوح", "معقول! إنت رجعت من السفر إمتى؟", (1, 0, 1.4, 0, 1)),
        ("ziad", {"browDownLeft": .9, "mouthPressLeft": .8, "eyeSquintLeft": .5}, "مكشّر وجازز على سنانه", "مين اللي فتح الدرج بتاعي؟ انطق!", (-.6, -1, .75, -.5, 0)),
        ("nour", "wide eyes, worried brows, trembling lips", "عينيها مبرّقة وشفايفها بترعش", "اقفل الباب بسرعة، في حد جاي.", (.7, .9, 1.4, -.5, .35)),
        ("karim", "AU1+AU4+AU15", "حواجب مكسورة وبق مقلوب", "المكان هنا بقى فاضي من بعدك.", (.2, 1, .7, -1, 0)),
        ("ziad", {"mouthSmileLeft": 1, "eyeWideLeft": .7, "jawOpen": .6, "browOuterUpLeft": .5}, "ضحكة كبيرة وعينين بتلمع", "كسبنا الماتش! كسبنا يا جدعان!", (.7, 0, 1.2, 1, .8)),
        ("karim", "half smile, one brow up, narrow eyes", "نص ابتسامة وحاجب مرفوع", "آه طبعا، إنت أذكى واحد فينا.", (.1, -.3, .5, .35, 0)),
        ("nour", "soft eyes, gentle smile", "نظرة حنينة وابتسامة خفيفة", "ما تقلقش، كله هيبقى تمام.", (.2, .3, .8, .6, 0)),
        ("nour", ["AU1+AU15", "big smile"], "زعلانة، وبعدين بتضحك", "كنت فاكرة إنك نسيتني. طلعت فاكر كل حاجة!", (.3, .8, .9, .7, .2))]
FILM = [("n1", "nour", "sarcastic", "يا سلام! أنا مستنياكم من ساعة، وهدومي كلها غرقت."), ("z1", "ziad", "excited", "يا نور! يا نور! في حاجة كبيرة نازلة من السما!"), ("h1", "hakim", "serious", "في ليلة من الليالي، والشارع كله نايم، حصل اللي محدش كان مستنيه."), ("z2", "ziad", "angry", "شفت يا كريم؟ أنا قلت لك! أنا قلت لك!")]


def lines():
    """Nothing of this page may ever be learned from."""
    return {t for _, t in WORDS} | {q[3] for q in FACE} | clips11.lines()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import nafas
    from nutq import called
    from born import born
    from hangara import Hangara
    from wagh import face
    O.mkdir(parents=True, exist_ok=True)
    h, B = Hangara(threads=6), []
    T = [("fix", i, w, "normal", t, None, 1.0, {}) for i, (w, t) in enumerate(WORDS)] + [("fix", 10 + i, w, m, t, f"page11/{n}", 1.0, {}) for i, (n, w, m, t) in enumerate(FILM)]
    T += [("feel", i, *z, f"page11/feel{i}", 1.0, {}) for i, z in enumerate(clips8.FEEL)] + [("mood", i, w, m, SAME, None, 1.0, {}) for i, (w, m) in enumerate(MOODS)]
    for i, (w, f, say, t, draw) in enumerate(FACE):
        m, k = face(f)
        T.append(("face", i, w, m, t, None, k, dict(face=f if isinstance(f, str) else json.dumps(f, ensure_ascii=False), look=say, draw=draw)))
    for part, i, w, m, t, was, k, more in T:
        to = "f" if w == "tota" else called(t) or "m"
        x, _, _, r = h.say(w, t, m, to, force=k)
        x = np.asarray(x, float)
        sf.write(O / f"{part}{i}.wav", x * min(1, .97 / (np.abs(x).max() + 1e-9)), 24000)
        B.append(dict(part=part, i=i, who=w, mood=m, say=t, marked=h.marked(w, t, to), said=r["said"], was=was, **more))
        print(part, i, w, m, k, B[-1]["marked"], "|", r["said"], "%.1f" % (len(x) / 24000), flush=True)
    for w in ("karim", "ziad", "nour"):
        for n in range(3):
            x = nafas.nafas("laugh", born(w), h.timbre(born(w))[1], n, "")
            sf.write(O / f"laugh_{w}_{n}.wav", x / np.abs(x).max() * .8, 24000)
            B.append(dict(part="laugh", i=n, who=w, mood="normal", say="", marked="", said="", was=None))
    (O / "lines.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
