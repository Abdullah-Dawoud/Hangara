"""Characters. Each is three independent things: a mouth (mouth.py), a manner of speaking (here) and the words they use.

    from people import Cast
    c = Cast(); x, sr, marks = c.say("nour", "أنا مستنياك من الصبح!", "happy")

The manner is a set of habits a person keeps in every mood: how fast, where they hurry, what they stretch, how they end a
phrase, how the melody moves, how long they think. The mood then plays on top of the habits.
"""
import hashlib
import io
import re

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth

from body import study
from masri import ROOT
from mouth import Ear, Mask
from stage import MOODS
from throat import H, Take, level

# reader: whose Egyptian pronunciation; speed: how fast it is asked to read; mouth, much, size: the mask
# span: melody against the reader's own; hurry: + speeds up inside a phrase, - slows down; beat: strong against weak syllables;
# drawl: last syllable of a phrase; think: pauses; tune: melody habit over a phrase (start, middle, end) in semitones;
# lilt: up-down on every other strong syllable; snap: force of each strong syllable, dB; eq as in stage.py
WHO = {
    "ziad": dict(reader="m", speed=1.14, mouth="M1", much=1.25, size=1.05, hz=160, span=1.7, hurry=0.16, beat=0.95, drawl=0.85, think=0.45,
                 tune=(1.5, 0, 2.0), lilt=0.6, snap=2.5, eq=(0.8, 2.0, -1)),
    "karim": dict(reader="f", speed=1.0, mouth="M3", much=1.25, size=0.96, hz=97, span=0.75, hurry=-0.12, beat=1.18, drawl=1.42, think=1.4,
                  tune=(0.5, 0.3, -3.5), lilt=0, snap=0.5, eq=(-0.4, 0.5, 2.0)),
    "nour": dict(reader="f", speed=1.05, mouth="F1", much=1.0, size=1.0, hz=238, span=1.25, hurry=0, beat=1.08, drawl=1.28, think=0.8,
                 tune=(-0.5, 1.2, 1.0), lilt=1.7, snap=1.0, eq=(0.2, 0.5, 0)),
    "hakim": dict(reader="m", speed=0.9, mouth="M4", much=1.3, size=0.94, hz=92, span=1.5, hurry=-0.08, beat=1.25, drawl=1.2, think=1.7,
                  tune=(3.0, 1.0, -4.0), lilt=0.8, snap=1.5, eq=(0.2, 1.5, 2.5)),
    "teta": dict(reader="f", speed=0.86, mouth="F4", much=1.2, size=0.95, hz=182, span=1.1, hurry=-0.05, beat=1.12, drawl=1.45, think=1.5,
                 tune=(1.0, 1.5, -2.0), lilt=1.2, snap=0.5, eq=(-0.6, 0.5, 0.5), waver=(4.6, 0.45)),
    "tota": dict(reader="f", speed=1.08, mouth="F2", much=0.7, size=1.17, hz=318, span=1.45, hurry=0.05, beat=1.1, drawl=1.2, think=0.7,
                 tune=(0, 1.0, 2.5), lilt=1.6, snap=1.5, eq=(0, 0, 0)),
}
WOMEN = {"nour", "teta", "tota"}
ZERO = dict(p=(0, 0), acc=1.0, hit=(0, 0), end=0, rate=1.0, long=1.0, last=1.0, tilt=(0, 0), near=0, vol=(0, 0), size=1.0, trem=(0, 0), soft=(0, 0),
            gap=1.0, punch=0, dip=0)

# "I" said by a woman: words that change after أنا / مش / لسه / كنت. Verbs and fixed adjectives do not.
HER = {a: b for a, b in (q.split("=") for q in """عاوز=عاوزة عايز=عايزة عارف=عارفة فاهم=فاهمة قاعد=قاعدة رايح=رايحة جاي=جاية ماشي=ماشية نايم=نايمة صاحي=صاحية
 تعبان=تعبانة زعلان=زعلانة فرحان=فرحانة جعان=جعانة عطشان=عطشانة خايف=خايفة مبسوط=مبسوطة متضايق=متضايقة متأكد=متأكدة مستني=مستنية مستنيك=مستنياك مستنيكم=مستنياكم مستنيكي=مستنياكي
 مصدق=مصدقة قادر=قادرة شايف=شايفة شايفك=شايفاك سامع=سامعة سامعك=سامعاك فاكر=فاكرة فاكرك=فاكراك ناسي=ناسية واقف=واقفة طالع=طالعة نازل=نازلة راجع=راجعة شغال=شغالة مشغول=مشغولة
 لوحدي=لوحدي آسف=آسفة اسف=اسفة موافق=موافقة محتاج=محتاجة محتاجك=محتاجاك زهقان=زهقانة سعيد=سعيدة حزين=حزينة وحيد=وحيدة مجنون=مجنونة عيان=عيانة بردان=بردانة حران=حرانة متأخر=متأخرة
 مستعد=مستعدة لابس=لابسة حاسس=حاسة حابب=حابة ناوي=ناوية كاتب=كاتبة واخد=واخدة سايب=سايبة ساكن=ساكنة مخنوق=مخنوقة متعود=متعودة""".split())}


def hers(text):
    """A woman speaks about herself as a woman. Only words tied to 'I' change; what she says to a man stays."""
    out, me = [], False
    for w in re.findall(r"[^\s]+|\s+", text):
        k = re.sub(r"[^\u0621-\u064a]", "", w)
        if k in ("انت", "إنت", "أنت", "هو", "انتي", "إنتي", "أنتي", "هي", "احنا", "إحنا", "ده", "اللي") or re.fullmatch("[وف]?(?:إن|ان|أن|لأن|لان|كأن|علشان|عشان)(?:ك|كم|ه|ها|هم|نا)", k):
            me = False
        elif k in ("أنا", "انا", "وأنا", "وانا", "كنت", "لسه", "بس", "مش", "ومش", "أوي", "جدا", "خالص", "و") or not k:
            me = me or k in ("أنا", "انا", "وأنا", "وانا", "مش", "ومش", "كنت")
        else:
            j = k[1:] if k[0] == "و" and k[1:] in HER else k
            if me and j in HER:
                w = w.replace(j, HER[j], 1)
            elif re.search(r"[.!؟،]", w):
                me = False
        if re.search(r"[.!؟]", w):
            me = False
        out.append(w)
    return "".join(out)


def play(T, who, mood="normal", start=0.7, end=1.0):
    """T: a dressed take. Returns sound, and when each strong syllable falls (seconds, 0..1) for lips and hands."""
    sr, me = T.sr, {"waver": (0, 0), **WHO[who]}
    k = {**ZERO, **MOODS[mood]}
    s = study(T.y, sr)
    n = min(T.n, s["n"])
    U, tau = np.linspace(0, 1, n), np.arange(n)
    much = np.interp(U, [0, 1], [start, end]) if mood != "normal" else np.zeros(n)
    grow = lambda c: (c[0] + (c[1] - c[0]) * U) * much
    l = T.l[:n] * 12
    base = smooth(l, 50)
    on = T.on[:n]
    pitch = 12 * np.log2(me["hz"]) + (base - np.median(l[on])) * 0.6 + (l - base) * me["span"] * (1 + (k["acc"] - 1) * much) + grow(k["p"])
    rate = 1 + (k["rate"] - 1) * much
    db, tilt, soft, near = grow(k["vol"]), grow(k["tilt"]), grow(k["soft"]), k["near"] * much
    syl, force, ph = s["syl"], s["force"], [(a, min(b, n)) for a, b in s["ph"]]
    long, turn = np.ones(n), 1
    for a0, b0 in ph:
        mine = [j for j, q in enumerate(syl) if a0 <= q[1] < b0]
        if not mine:
            continue
        x = np.clip((tau - a0) / max(1, b0 - a0), 0, 1)
        inside = (tau >= a0 - 6) & (tau < b0 + 6)
        q = me["tune"]
        pitch += inside * np.interp(x, [0, 0.12, 0.55, 0.8, 1], [q[0], q[0], q[1], q[1] * 0.6, q[2]])        # the habit of a whole phrase
        rate = rate * np.where(inside, 1 - me["hurry"] * (x - 0.25), 1)
        top = sorted(mine, key=lambda j: -force[j])[: 1 + (len(mine) > 5)]
        strong = sorted(sorted(mine, key=lambda j: -force[j])[: max(1, round(len(mine) * 0.42))])
        for j in mine:
            a, i, b = syl[j]
            w = max(8, b - a)
            x = (tau - i) / w
            if j in strong:
                turn = -turn
                pitch += turn * me["lilt"] * np.exp(-0.5 * (x / 0.8) ** 2)
                db += me["snap"] * np.exp(-0.5 * (x / 0.5) ** 2)
                long *= 1 + (me["beat"] - 1) * np.exp(-0.5 * (x / 0.6) ** 2)
            else:
                long *= 1 - 0.5 * (me["beat"] - 1) * np.exp(-0.5 * (x / 0.5) ** 2)
            if j in top:
                h = grow(k["hit"])[i]
                if k["dip"]:
                    pitch += h * (0.8 * np.exp(-0.5 * ((x + 0.5) / 0.4) ** 2) - 0.7 * np.exp(-0.5 * (x / 0.35) ** 2) + np.exp(-0.5 * ((x - 0.7) / 0.4) ** 2))
                else:
                    pitch += h * np.exp(-0.5 * (x / np.where(x < 0, 0.8, 1.1)) ** 2)
                long *= 1 + (k["long"] - 1) * np.exp(-0.5 * (x / 0.6) ** 2) * much
                db += k["punch"] * much * np.exp(-0.5 * (x / 0.7) ** 2)
            if j == mine[-1]:
                long *= 1 + (me["drawl"] * (1 + (k["last"] - 1) * much) - 1) * np.exp(-0.5 * (x / 0.7) ** 2)
                z = np.clip((tau - (a - 0.3 * w)) / (1.6 * w), 0, 1)
                pitch += k["end"] * much * z * z * (3 - 2 * z) * (tau < b0 + 4)
    for (hz, deep), m in ((k["trem"], much), (me["waver"], 1.0)):
        if deep:
            t = 2 * np.pi * tau * H * hz
            t = t + 1.3 * np.sin(2 * np.pi * tau * H * 0.8)
            pitch += deep * m * np.sin(t)
            db += 0.9 * m * np.sin(t + 0.6)
    pitch = np.clip(smooth(pitch, 1.8), 12 * np.log2(70), 12 * np.log2(480))
    v = T.v[:n]
    rate = rate * (1 + (np.clip(long, 0.7, 2.2) - 1) * v)        # only what sings is stretched; consonants keep their length
    rate = 1 + (rate - 1) * (0.45 + 0.55 * v)
    quiet = np.ones(n, bool)
    for a, b in ph:
        quiet[a:b] = False
    if ph:
        inner = quiet & (tau > ph[0][1]) & (tau < ph[-1][0])
        rate[inner] = me["think"] * (1 + (k["gap"] - 1) * much[inner])
        hush = smooth(np.where(np.convolve(inner, np.ones(17), "same") > 16.5, 1.0, 0.0), 2)      # a stretched pause is silence, not stretched hiss
        db -= 45 * hush
    voiced = T.v[:n] > 0.5
    rate[voiced] = np.maximum(rate[voiced], 0.88)                 # in a hurry, but every letter still arrives
    out = np.cumsum(smooth(rate, 2))
    N = int(out[-1])
    src = np.interp(np.arange(N), out, tau)
    L = lambda c: np.interp(src, tau, c)
    ti, ne, so = L(tilt) + me["eq"][0], L(near) + me["eq"][1], L(soft)

    def eq(F, i):
        o = np.clip(np.log2(np.maximum(F, 80) / 900), -2.2, 2.6)
        return (ti[i] * o + ne[i] * np.exp(-0.5 * ((np.log2(np.maximum(F, 80) / 3000)) / 0.55) ** 2)
                + me["eq"][2] * np.exp(-0.5 * ((np.log2(np.maximum(F, 60) / 180)) / 0.7) ** 2) - so[i] * 7 * np.clip(np.log2(np.maximum(F, 80) / 1300), 0, 2))
    x = T.play(src, L(pitch) / 12, size=me["size"] * (1 + (k["size"] - 1) * L(much)), eq=eq, amp=10 ** (smooth(L(db), 2) / 20), clean=0.9)
    f = int(0.012 * sr)
    x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    x = level(x, sr, 0.1 * 10 ** (0.45 * k["vol"][1] / 20)).astype(np.float32)
    marks = [(round(float(out[min(i, n - 1)]) * H, 3), round(float(force[j] / (max(force) + 1e-9)), 2)) for j, (a, i, b) in enumerate(syl)]
    return x, sr, marks


class Cast:
    def __init__(self):
        self.ear, self.masks, self.keep = None, {}, ROOT / "data" / "said"
        self.keep.mkdir(exist_ok=True)

    def _read(self, text, reader, speed):
        p = self.keep / (hashlib.md5(f"{reader}|{speed}|{text}".encode()).hexdigest()[:16] + ".wav")
        if not p.exists():
            from rival import ask
            p.write_bytes(ask(text, "Male" if reader == "m" else "Female", speed)[0])
        y, sr = sf.read(p)
        return p, y, sr

    def take(self, who, text, hurry=1.0):
        me = WHO[who]
        p, y, sr = self._read(hers(text) if who in WOMEN else text, me["reader"], round(me["speed"] * hurry, 2))
        T = Take(y, sr)
        q = p.with_suffix(".npy")
        if not q.exists():
            self.ear = self.ear or Ear()
            np.save(q, self.ear(T.y, sr).astype(np.float16))
        key = me["mouth"], me["reader"]
        if key not in self.masks:
            self.masks[key] = Mask(me["mouth"], "S" + me["reader"].upper())
        self.masks[key].dress(T, np.load(q).astype(np.float32), me["much"])
        return T

    def say(self, who, text, mood="normal", start=0.7, end=1.0, hurry=1.0):
        return play(self.take(who, text, hurry), who, mood, start, end)

    def best(self, who, text, mood="normal", start=0.7, end=1.0, good=4.0):
        """Say it, listen to itself, and say it again a little slower or faster if a word was not clear."""
        from scipy.signal import resample_poly
        from tune import score
        self.ear = self.ear or Ear()
        found = None
        want = hers(text) if who in WOMEN else text
        for h in (1.0, 0.92, 0.85, 1.07):
            for much in ((start, end), (start * 0.6, end * 0.7)):
                r = self.say(who, text, mood, *much, h)
                e = float(score([want], self.ear.l([resample_poly(r[0], 2, 3)]))[0]) + (0.01 if much[0] < start else 0)
                if found is None or e < found[0] - 0.5:
                    found = e, r
                if found[0] <= good or mood == "normal":
                    break
            if found[0] <= good:
                break
        return (*found[1], found[0])


if __name__ == "__main__":
    assert hers("أنا مستنيك ومش عارف أعمل ايه، انت عارف؟") == "أنا مستنياك ومش عارفة أعمل ايه، انت عارف؟"
    assert hers("أنا تعبان أوي. هو تعبان.") == "أنا تعبانة أوي. هو تعبان."
    print("ok")
