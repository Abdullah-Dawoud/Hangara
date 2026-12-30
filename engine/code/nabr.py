"""The word the feeling sits on (النبر). Nobody is angry with a whole sentence: he is angry with one word of it.
A line may mark it, *كده*, and an AI needs no more than that; otherwise the word people lean on is found here: how much, how, who, why, never, alone ... or the last word that carries meaning."""
import re
from difflib import SequenceMatcher

MARK = re.compile(r"\*\s*([^*\s][^*]*?)\s*\*")
_w = lambda s: set(s.split())
FIRST = _w("أوي اوي قوي خالص جدا كتير أبدا ابدا بجد مستحيل معقول معقولة لأ نهائي حالا فورا لوحدي لوحدك لوحده لوحدها لوحدنا غيرك غيرها غيره غيري أعلى أحلى أحسن أسوأ أجمل أكبر أصعب أول")
NEXT = _w("ليه إزاي ازاي مين فين إمتى امتى إيه ايه تاني كله كلها كلهم مليت زهقت تعبت خلاص بسرعة فجأة ولا طول دايما كلمة حرام نفسي وحشتني وحشني بحبك بكرهك مبروك نجحت كسبت كسبنا خسرت مات ماتت راح راحت سابني سابتني")
LIGHT = _w("في من على عن مع إلى الى و يا ده دي دول دا اللي إن ان أن كان كانت كنت كانوا هو هي هم أنا انا إنت انت إنتي انتي إحنا احنا إنتو انتو لو لما بس عشان علشان لحد قبل بعد زي كده بقى بقت أي اي حد ما مش هنا هناك ليا لي لك ليك له ليه؟ فيه فيها فيا بيه بيها عليه عليها عليا عليك النهارده امبارح بكرة شوية لسه كمان برضه طيب آه")
WORD = "[ء-ي\u064b-\u0652]+"


def bare(w):
    return re.sub("[\u064b-\u0652ـ]", "", w)


def pick(s):
    """one sentence -> (words to lean on, [their places among its words])"""
    W = [bare(w) for w in re.findall(WORD, s)]
    m = MARK.search(s)
    if m:
        n = len(re.findall(WORD, s[:m.start()]))
        return [(n + i) for i in range(len(re.findall(WORD, m[1])))][:2], W
    if len(W) < 2:
        return ([0] if W else []), W
    for pool in (FIRST, NEXT):
        c = [i for i, w in enumerate(W) if w in pool or (w[:1] in "وفب" and w[1:] in pool and len(w) > 4)]
        if c:
            return [c[-1] if pool is FIRST else c[0]], W
    c = [i for i, w in enumerate(W) if w not in LIGHT and len(w) > 2]
    return ([c[-1]] if c else [len(W) - 1]), W


def bones(p):
    return re.sub("[ˈˌː,.?!… ]", "", p).replace("ˤ", "").replace("ɑ", "a")


def lean(text, ipa, say):
    """puts ° before the word of the sounds that the feeling sits on. say: a word -> its sounds"""
    T = [s for s in re.split(r"[.!?…؟\n]+", text) if re.search(WORD, s)]
    S = re.findall(r"[^.!?…]+[.!?…]*", ipa)
    S = [s for s in S if s.strip()]
    if len(T) != len(S):
        T, S = [" ".join(T)], ["".join(S)]
    out = []
    for t, s in zip(T, S):
        I, W = pick(t)
        P = [(m.start(), m[0]) for m in re.finditer("[^ ]+", s)]
        at = []
        for i in I:
            b = bones(say(W[i]))
            if not b or not P:
                continue
            best = max(P, key=lambda p: SequenceMatcher(None, b, bones(p[1])).ratio() - .5 * abs(P.index(p) / len(P) - i / len(W)))
            if SequenceMatcher(None, b, bones(best[1])).ratio() > .5:
                at.append(best[0])
        for a in sorted(set(at), reverse=True):
            s = s[:a] + "°" + s[a:]
        out.append(s)
    return "".join(out)
