"""Attitude: how a person walks through a sentence. It moves WHEN and HOW HIGH, never WHICH sound: everybody pronounces alike, nobody speaks alike.

  rush   the unimportant words hurry, the important one keeps its time (0..1)      drag  he stretches the last strong syllable (-.3..1)
  lean   weight on strong syllables (-1..2)      bounce  strong syllables jump, one up one down (0..2 semitones)
  start  the line opens high (+) or low (-)      ends    he closes it firm and down (-3) .. hanging, lilting up (+3)
  hold   a breath of silence before the last word (0..1)      open  his melody, flat .6 .. wide 1.5      gap  silence at commas and stops, x"""
import numpy as np

ZERO = dict(rush=0, drag=0, lean=0, bounce=0, start=0, ends=0, hold=0, open=1, gap=1)
MANNER = {
    "plain": {}, "calm": dict(drag=.12, lean=-.1, ends=-1.2, open=.85, gap=1.15), "cocky": dict(rush=.35, drag=.3, lean=.8, bounce=.7, start=.6, ends=.9, open=1.15, gap=.8),
    "lively": dict(rush=.2, drag=.12, lean=.5, bounce=.9, start=.8, ends=.6, open=1.2, gap=.85), "wise": dict(drag=.2, lean=.6, bounce=.3, start=1.2, ends=-2.0, hold=.55, open=1.05, gap=1.3),
    "grandma": dict(drag=.45, lean=.3, bounce=1.0, start=.5, ends=-.6, open=1.15, gap=1.2), "child": dict(rush=.15, drag=.25, lean=.7, bounce=1.4, start=.5, ends=1.4, open=1.2, gap=1.0),
    "boss": dict(rush=.1, drag=-.1, lean=1.0, start=.4, ends=-2.4, hold=.25, open=.85, gap=1.1), "shy": dict(rush=.3, drag=.1, lean=-.5, start=-.8, ends=.8, hold=.35, open=.75, gap=1.25),
    "gossip": dict(rush=.55, drag=.6, lean=.9, bounce=1.0, start=.3, ends=1.2, open=1.3, gap=.8), "soldier": dict(rush=.1, drag=-.2, lean=1.2, ends=-1.8, open=.65, gap=.8),
    "seller": dict(rush=.4, drag=.9, lean=1.0, bounce=1.2, start=1.0, ends=1.0, open=1.25, gap=.7), "lazy": dict(rush=-.1, drag=.5, lean=-.4, start=-.4, ends=-1.4, open=.7, gap=1.4),
    "nervous": dict(rush=.6, drag=-.15, lean=.4, bounce=.6, start=.8, ends=.7, open=1.05, gap=.7), "posh": dict(rush=.1, drag=.35, lean=.3, bounce=.4, start=1.0, ends=-.9, hold=.2, open=1.1, gap=1.15),
    "villain": dict(rush=-.05, drag=.5, lean=.8, start=-.6, ends=-2.2, hold=.8, open=.9, gap=1.4), "clown": dict(rush=.3, drag=.5, lean=1.1, bounce=2.0, start=.4, ends=1.8, open=1.45, gap=.8),
    "storyteller": dict(rush=.15, drag=.3, lean=.8, bounce=.6, start=.9, ends=-1.0, hold=.6, open=1.25, gap=1.35), "tough": dict(rush=.25, drag=.25, lean=1.0, start=-.4, ends=-1.8, open=.8, gap=.95),
}
WHO = {"ziad": "cocky", "karim": "calm", "nour": "lively", "hakim": "wise", "teta": "grandma", "tota": "child"}


def manner(me):
    m = me.get("manner")
    if m is None:
        if me["name"] in WHO:
            m = WHO[me["name"]]
        else:                                                        # a stranger has his own habits, always the same ones
            r = np.random.default_rng(me["seal"] + 77)
            a = me["age"]
            pool = ["child", "child", "lively", "shy"] if a < 13 else ["grandma", "wise", "calm", "storyteller", "lazy"] if a > 60 else ["calm", "cocky", "lively", "wise", "boss", "shy", "gossip", "tough", "posh", "nervous", "lazy"]
            i, j = r.choice(len(pool), 2, replace=False)
            u = r.uniform(.55, .9)
            x, y = {**ZERO, **MANNER[pool[i]]}, {**ZERO, **MANNER[pool[j]]}
            return {k: u * x[k] + (1 - u) * y[k] for k in ZERO}
    if isinstance(m, str):
        if m not in MANNER:
            raise ValueError(f"manner must be one of {', '.join(MANNER)} or numbers for {', '.join(ZERO)}")
        return {**ZERO, **MANNER[m]}
    bad = set(m) - set(ZERO) - set(MANNER)
    if bad:
        raise ValueError(f"unknown manner word {', '.join(bad)}; use {', '.join(ZERO)} or a mix of {', '.join(MANNER)}")
    out = dict(ZERO)
    for k, w in m.items():
        if k in MANNER:
            for a, b in {**ZERO, **MANNER[k]}.items():
                out[a] += w * (b - ZERO[a])
    return {**out, **{k: v for k, v in m.items() if k in ZERO}}


def phrases(q):
    """[(first letter, one past the last)] between stops; q: letters without the edges, answer counts the leading edge"""
    out, a = [], None
    for i, c in enumerate(q):
        if c in ",.!?…;:":
            if a is not None:
                out.append((a + 1, i + 1))
            a = None
        elif a is None and c != " ":
            a = i
    if a is not None:
        out.append((a + 1, len(q) + 1))
    return out


def time(q, du, strong, w):
    """how long every letter lasts, his way. Nothing gets shorter than a mouth can say it."""
    du = du.copy()
    n = len(q)
    vowel = np.array([0, *[c in "aeiouɑː" for c in q], 0], bool)
    for a, b in phrases(q):
        s = np.flatnonzero(strong[a:b]) + a
        if not len(s):
            continue
        last = s[-1]
        lastword = max([i + 1 for i in range(a - 1, last) if q[i] == " "], default=a - 1) + 1
        k = np.ones(b - a)
        if lastword > a:
            k[: lastword - a] *= 1 - .22 * w["rush"]
        k[last - a] *= 1 + .7 * w["drag"]
        if last + 1 < b and q[last] == "ː":
            k[last + 1 - a] *= 1 + .7 * w["drag"]
        k[last + 1 - a:] *= 1 + .12 * w["drag"]
        for i in s[:-1]:
            k[i - a] *= 1 + .10 * w["lean"]
        new = du[a:b] * k
        floor = np.minimum(du[a:b], np.where(vowel[a:b], .042, .03))
        du[a:b] = np.maximum(new, floor)
        if w["hold"] > .05 and lastword > a + 3 and q[lastword - 2] == " ":
            du[lastword - 1] += .13 * w["hold"]
    for i, c in enumerate(q):
        if c in ",.!?…;:":
            du[i + 1] *= w["gap"]
    return du


def tune(q, start, strong, w, M):
    """semitones to add, one per step of the melody"""
    x, at = np.zeros(M), np.arange(M)
    for a, b in phrases(q):
        i, j = start[a], start[b]
        if j - i < 6:
            continue
        u = np.clip((at - i) / (j - i), 0, 1)
        here = (at >= i) & (at < j)
        z = np.clip((u - .62) / .38, 0, 1)
        x += np.where(here, w["start"] * (1 - u) ** 1.6 + .75 * w["ends"] * z * z * (3 - 2 * z), 0)
        s = np.flatnonzero(strong[a:b]) + a
        for n, k in enumerate(s):
            c, d = (start[k] + start[k + 1]) / 2, max(5, .9 * (start[k + 1] - start[k]))
            up = .8 if n % 2 == 0 else -.45
            x += here * np.exp(-.5 * ((at - c) / d) ** 2) * (w["bounce"] * up + .55 * w["lean"])
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, 2.5)
