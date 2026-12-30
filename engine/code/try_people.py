"""The same sentence by everybody, then everybody's own words. Measured: understood, clean, and how unlike each other."""
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from masri import ROOT
from mouth import shapes
from people import WHO, WOMEN, Cast, hers
from purity import purity
from throat import Take

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "people"
OUT.mkdir(exist_ok=True)
SAME = "بص، أنا مستنيك من الصبح، ومش عارف أعمل ايه."
OWN = {
    "ziad": [("excited", "يا جدعان اسمعوا اسمعوا! أنا لقيت حتة فكرة، هتكسر الدنيا!"), ("angry", "يا عم انت بتهزر؟ أنا قلت لك مية مرة، ما تلمسش حاجتي!"),
             ("scared", "يا نهار أبيض، ايه الصوت ده؟ يلا بينا من هنا بسرعة!")],
    "karim": [("serious", "بص يا صاحبي، الدنيا مش مستاهلة. اقعد، واشرب الشاي."), ("sarcastic", "طبعا يا باشا، انت بتفهم في كل حاجة."),
              ("sad", "كان نفسي أقول لها، بس الوقت عدى.")],
    "nour": [("happy", "أنا مبسوطة أوي النهارده! تعالوا بقى أحكي لكم اللي حصل."), ("tender", "ما تزعلش مني، أنا كنت خايفة عليك بس."),
             ("surprised", "ايه ده بجد؟ أنا مش مصدقة اللي أنا شايفاه!")],
    "hakim": [("serious", "في ليلة من الليالي، والمدينة كلها نايمة، حصل اللي محدش كان مستنيه.")],
    "teta": [("tender", "تعال يا حبيبي في حضني، أنا عاملة لك الأكل اللي بتحبه.")],
    "tota": [("happy", "ماما ماما! أنا شفت قطة صغيرة، ممكن آخدها معايا؟")],
}

if __name__ == "__main__":
    c, rows = Cast(), []
    for w in WHO:
        for i, (m, t) in enumerate([("normal", SAME)] + OWN[w]):
            x, sr, marks, _ = c.best(w, t, m)
            sf.write(OUT / f"{w}-{i}-{m}.wav", x, sr)
            rows.append((w, i, m, hers(t) if w in WOMEN else t, x))
        print(w, end=" ", flush=True)
    from tune import Listener, score
    c.ear = None
    h = Listener()([resample_poly(r[4], 2, 3) for r in rows])
    e = score([r[3] for r in rows], h)
    look = {}
    print()
    for (w, i, m, t, x), a, b in zip(rows, h, e):
        T = Take(x, 24000)
        q = purity(x, 24000)
        l = T.l[T.on] * 12
        if i == 0:
            look[w] = shapes(T)[1][T.v > 0.9].mean(0)[4:160], len(x) / 24000, 2 ** (np.median(l) / 12), np.percentile(l, 90) - np.percentile(l, 10), T.on.mean()
        print("%-6s %-9s %.1fs  wrong %5.1f  buzz %.1f click %.1f  %s" % (w, m, len(x) / 24000, b, q["buzz"], q["click"], a if b else ""))
    print("letters wrong %.1f%%" % e.mean())
    for w, v in look.items():
        print("%-6s same sentence: %.2fs  %3.0f Hz  melody %.1f semitones  | unlike others (dB): %s" % (
            w, *v[1:4], " ".join("%s %.1f" % (o, 8.7 * np.sqrt(((v[0] - u[0]) ** 2).mean())) for o, u in look.items() if o != w)))
