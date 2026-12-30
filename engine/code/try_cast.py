"""Second generation against the first, same lines, same meters."""
import sys

import numpy as np
import soundfile as sf

from cast import WHO, Cast
from masri import ROOT
from mouth import shapes
from purity import purity
from throat import Take

sys.stdout.reconfigure(encoding="utf-8")
OUT, OLD = ROOT / "data" / "cast", ROOT / "data" / "people"
OUT.mkdir(exist_ok=True)
from try_people import OWN, SAME
MORE = {
    "ziad": [("happy", "كسبنا يا كريم! والله العظيم كسبنا!"), ("sad", "أنا آسف، ما كنتش أقصد أزعلك.")],
    "karim": [("angry", "أنا سكت كتير، بس خلاص، كفاية لحد كده!"), ("tender", "ما تخافيش يا نور، أنا جنبك.")],
    "nour": [("angry", "انت بتكدب عليا ليه؟ أنا عارفة كل حاجة!"), ("sad", "كنت مستنية منك كلمة واحدة، كلمة واحدة بس."), ("scared", "كريم، في حد واقف بره عند الباب.")],
    "hakim": [], "teta": [("happy", "يا ألف نهار أبيض! نورتوا البيت يا ولاد.")], "tota": [("surprised", "ايه ده! دي بتتكلم بجد؟")],
}
TO = {"ziad": "m", "karim": "m", "nour": "m", "hakim": None, "teta": "m", "tota": "m"}

if __name__ == "__main__":
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(WHO)
    c, look, tot = Cast(), {}, []
    for w in only:
        for i, (m, t) in enumerate([("normal", SAME)] + OWN[w] + MORE[w]):
            to = "f" if "نور" in t and w != "nour" else TO[w]
            x, sr, marks, r = c.say(w, t, m, to)
            sf.write(OUT / f"{w}-{i}-{m}.wav", x, sr)
            old = OLD / f"{w}-{i}-{m}.wav"
            o = c.nat(*sf.read(old)) if old.exists() else dict(strange=0, glide=0)
            q = c.nat(x, sr)
            T = Take(x, sr)
            l = T.l[T.on] * 12
            if i == 0:
                look[w] = shapes(T)[1][T.v > .9].mean(0)[4:160], len(x) / sr, 2 ** (np.median(l) / 12), np.percentile(l, 90) - np.percentile(l, 10)
            tot.append([r["unclear"], q["strange"], o["strange"] or np.nan, q["glide"], o["glide"] or np.nan, purity(x, sr)["buzz"]])
            print("%-6s %-9s %.1fs unclear %4.1f strange %.2f (was %.2f) glide %3.0f (was %3.0f) buzz %.1f force %.2f match %.2f | %s" % (
                w, m, len(x) / sr, r["unclear"], q["strange"], o["strange"], q["glide"], o["glide"], tot[-1][-1], r["force"], r["match"], r["wrote"]), flush=True)
    print("mean unclear %.1f strange %.2f (was %.2f) glide %.0f (was %.0f) buzz %.1f" % tuple(np.nanmean(tot, 0)))
    for w, v in look.items():
        print("%-6s %.2fs %3.0f Hz melody %.1f | unlike: %s" % (w, *v[1:4], " ".join("%s %.1f" % (o, 8.7 * np.sqrt(((v[0] - u[0]) ** 2).mean())) for o, u in look.items() if o != w)))
