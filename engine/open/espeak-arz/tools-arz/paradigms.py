#!/usr/bin/env python3
"""Cairene paradigm generator: one lemma row -> every surface form, with its
reading in espeak ar/arz mnemonics.

Sources (all in tools-arz/lexicon/):
    verbs.tsv       one verb lemma per row (3ms perfect spelling, class, vowels)
    adjectives.tsv  one adjective / participle per row (masc spelling + reading)
    nouns.tsv       one noun per row, inflected for the pronoun suffixes
Output:
    rows()          {spelling: phonemes}, merged by gen_lists.load_words() under
                    words.tsv (a hand row always wins)
    ambiguous.tsv   every spelling the generator could read more than one way,
                    with all readings and their features (written by --ambiguous)

    python3 tools-arz/paradigms.py --show كتب     # one lemma's paradigm
    python3 tools-arz/paradigms.py --stats        # counts by class and form
    python3 tools-arz/paradigms.py --ambiguous    # rewrite lexicon/ambiguous.tsv
    python3 tools-arz/paradigms.py --dump F       # every generated row -> F

How a form is built
-------------------
A form is a list of morphemes (prefix, stem, subject suffix, object or dative
suffix, the negation ش), each with its spelling and its phonemes. The suffix
allomorph is chosen from the shape of what it attaches to:

    host ends in   object -ni -ak -ik -u -ha -na -kum -hum   dative -li ... -luhum
    a vowel V      V: + ni k ki h ha na kum hum               V: + li lak lik lu lha lna lkum lhum
    one C          ni ak ik u ha na kum hum                   li lak lik lu laha lina lukum luhum
    CC             ini ak ik u aha ina ukum uhum              ili ilak ilik ilu ilha ilna ilkum ilhum

(katab-ha, katabt-aha, katabu:-ha; katab-laha, ?ult-ilha, ?alu:-lha). The
negation ش is -S after C, -iS after CC and after the subject -t (makatabtiS),
-ikiS after -ik, and lengthens a final vowel (makatabu:S).

Then the Cairene phonology, on the whole word:
  1. syncope: a short i/u of a stem or prefix in VC_CV is deleted
     (fihim+it fihmit, ka:tib+a ka:tba, bi+ti?u:l bit?u:l, ma+fihim+S mafhimS).
     The 3fs -it-, suffix vowels and epenthetic vowels are protected
     (katabit+u katabitu, not katabtu).
  2. a CCC left over gets an epenthetic i (none should: it is logged).
  3. Cairene stress (the stressRule 16 algorithm: superheavy final, else heavy
     penult, else penult/antepenult by parity from the last heavy syllable),
     then every unstressed long vowel and every long vowel in a closed
     non-final syllable is shortened (Sa:f+ha Safha, ka:tba katba,
     yi?u:l+lu yi?ullu, SagHgHa:li:n SagHgHali:n; e: o: -> i u unstressed,
     e o in a closed stressed syllable). Repeated until stable.
  4. emphatic backing: a vowel next to s[ dH t[ z[ is written a. i. u.
     (as gen_lists._back_dict_vowels does for ar_listx; e: o: are not backed).
Stress marks are not written: the voice's stress rule places them.

The b-imperfect of the 3rd person: bi+yi+CV... loses the y when its i is
syncopated before a hollow stem (bi?u:l, biSu:f, as gold/corpus_top.tsv has
them); elsewhere it is kept (bijgaddid, bijiktib), the convention of the
README and of the `prefixed imperfect` block of words.tsv. BI_CONTRACT below
switches the whole generator to bi-C (biktib, bigaddid) if the voice adopts
that contraction.
"""
import collections
import functools
import re
import sys
from pathlib import Path

import os

HERE = Path(__file__).resolve().parent
# ARZ_PARADIGM_LEX: read verbs/adjectives/nouns.tsv from another directory
# (for trying out lemma rows without touching the tree)
LEX = Path(os.environ.get("ARZ_PARADIGM_LEX") or HERE / "lexicon")

# The speaker switches of gen_rules.py, honoured here so that a generated row
# never re-imposes the other convention over the rules (the v3 rows wrote
# wi- and biji-CC; the v4 voice says wu- and bi-CC):
#   CONJ_WAW  the conjunction و: "wu" (wubaʕdiːn) or "wi"
#   BI_YI     the 3rd-person ji- after bi- before a CC stem: "bi" (bilʕab,
#             bitkallimu) or "biji" (bijilʕab)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_rules import CONJ_WAW, BI_YI  # noqa: E402

# bi + ji + CC... -> bi + CC... (the bi-C contraction of BI_YI). Before a CV
# stem the ji- loses its i and stays a glide (bijxalli, bijrudd, bijaxdu --
# gold/corpus_top.tsv), and a hollow stem drops it (bi?u:l).
BI_CONTRACT = BI_YI == "bi"

# ---------------------------------------------------------------- phonemes
MULTI = ("s[", "dH", "t[", "z[", "gH", "ZH", "a:", "i:", "u:", "e:", "o:")
CONS = {"b", "t", "s", "g", "H", "X", "d", "z", "R", "S", "s[", "dH", "t[",
        "z[", "A", "gH", "f", "?", "q", "k", "l", "m", "n", "h", "w", "j",
        "p", "v", "ZH", "x"}
SHORT = {"a", "i", "u", "e", "o"}
LONG = {"a:", "i:", "u:", "e:", "o:"}
EMPH = {"s[", "dH", "t[", "z["}
SHORTEN_UNSTRESSED = {"a:": "a", "i:": "i", "u:": "u", "e:": "i", "o:": "u"}
SHORTEN_CLOSED = {"a:": "a", "i:": "i", "u:": "u", "e:": "e", "o:": "o"}

LETTER = {
    "ب": "b", "ت": "t", "ث": "s", "ج": "g", "ح": "H", "خ": "X", "د": "d",
    "ذ": "z", "ر": "R", "ز": "z", "س": "s", "ش": "S", "ص": "s[", "ض": "dH",
    "ط": "t[", "ظ": "z[", "ع": "A", "غ": "gH", "ف": "f", "ق": "?", "ك": "k",
    "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "j", "ء": "?",
    "أ": "?", "إ": "?", "ئ": "?", "ؤ": "?", "آ": "?", "پ": "p", "ڤ": "v",
    "چ": "ZH", "گ": "g",
}


def toks(s):
    out, i = [], 0
    while i < len(s):
        for m in MULTI:
            if s.startswith(m, i):
                out.append(m)
                i += len(m)
                break
        else:
            out.append(s[i])
            i += 1
    for t in out:
        if t not in CONS and t not in SHORT and t not in LONG:
            raise ValueError("bad phoneme %r in %r" % (t, s))
    return out


def toks_loose(s):
    """toks() without the inventory check, ':' kept as its own token"""
    out, i = [], 0
    while i < len(s):
        for m in ("s[", "dH", "t[", "z[", "gH", "ZH"):
            if s.startswith(m, i):
                out.append(m)
                i += len(m)
                break
        else:
            out.append(s[i])
            i += 1
    return out


def isv(t):
    return t in SHORT or t in LONG


class Ph:
    """A phoneme string with a protect flag per token."""
    __slots__ = ("t", "p")

    def __init__(self, s="", prot=False):
        self.t = toks(s) if isinstance(s, str) else list(s)
        self.p = [prot] * len(self.t)

    def __add__(self, o):
        r = Ph()
        r.t, r.p = self.t + o.t, self.p + o.p
        return r

    def copy(self):
        r = Ph()
        r.t, r.p = list(self.t), list(self.p)
        return r

    def end(self):
        """'V', 'C' or 'CC' -- the shape a suffix attaches to."""
        if not self.t:
            return "C"
        if isv(self.t[-1]):
            return "V"
        if len(self.t) > 1 and not isv(self.t[-2]):
            return "CC"
        return "C"

    def lengthen_final(self):
        r = self.copy()
        if r.t and r.t[-1] in SHORT:
            r.t[-1] = r.t[-1] + ":"
        return r

    def __str__(self):
        return "".join(self.t)


def P(s):
    return Ph(s)


def Pp(s):
    """protected (suffix / epenthetic / 3fs -it-) material"""
    return Ph(s, True)


# ---------------------------------------------------------------- syllables, stress
def syllables(t):
    """[(start, nucleus, end)] token index ranges; codas go left."""
    nuc = [i for i, x in enumerate(t) if isv(x)]
    if not nuc:
        return []
    out = []
    for k, n in enumerate(nuc):
        start = 0 if k == 0 else out[-1][2]
        if k + 1 < len(nuc):
            nxt = nuc[k + 1]
            end = nxt - 1 if nxt - 1 > n else nxt   # one onset consonant
        else:
            end = len(t)
        out.append((start, n, end))
    return out


def weight(t, syl):
    s, n, e = syl
    coda = e - n - 1
    long_ = t[n] in LONG
    return (2 if long_ else 1) + coda          # 1 light, 2 heavy, 3+ superheavy


def stress_index(t):
    sy = syllables(t)
    n = len(sy)
    if n <= 1:
        return 0
    w = [weight(t, s) for s in sy]
    if w[-1] >= 3:
        return n - 1
    if w[-2] >= 2:
        return n - 2
    if n == 2:
        return 0
    heavy = [i for i in range(n - 2) if w[i] >= 2]
    k = heavy[-1] if heavy else -1
    between = (n - 2) - (k + 1)
    return n - 2 if between % 2 == 0 else n - 3


def syncope(ph):
    """step 1 of phonology() alone"""
    r = phonology(ph, None, only_syncope=True)
    return r


def phonology(ph, log=None, only_syncope=False, keep_eo=False):
    t, p = list(ph.t), list(ph.p)
    # 1. syncope
    changed = True
    while changed:
        changed = False
        for i in range(2, len(t) - 2):
            if (t[i] in ("i", "u") and not p[i] and not isv(t[i - 1])
                    and isv(t[i - 2]) and not isv(t[i + 1]) and isv(t[i + 2])):
                del t[i]
                del p[i]
                changed = True
                break
    if only_syncope:
        r = Ph()
        r.t, r.p = t, p
        return r
    # 2. CCC repair (should not be needed; logged)
    i = 0
    while i < len(t) - 2:
        if not isv(t[i]) and not isv(t[i + 1]) and not isv(t[i + 2]):
            t.insert(i + 2, "i")
            p.insert(i + 2, True)
            if log is not None:
                log.append("".join(ph.t))
        i += 1
    # 3. shortening
    for _ in range(4):
        sy = syllables(t)
        si = stress_index(t)
        changed = False
        for k, (s, n, e) in enumerate(sy):
            v = t[n]
            if v not in LONG or p[n] == "L":
                continue
            closed = e - n - 1 >= 1
            final = k == len(sy) - 1
            if k != si:
                t[n] = SHORTEN_UNSTRESSED[v]
                changed = True
            elif ((closed and not final) or (final and e - n - 1 >= 2)) and not (keep_eo and v in ("e:", "o:")):
                # in a noun a stressed eː / oː (from ay / aw) keeps its length
                # in a closed syllable: beːtha, loːnha, ʕeːʃha, zoːʔha
                # (adjudicated OVERSHORTEN); aː iː uː shorten (ʃafha), and so
                # does a verb's -eːt- (ʔaretha)
                t[n] = SHORTEN_CLOSED[v]
                changed = True
        if not changed:
            break
    r = Ph()
    r.t, r.p = t, p
    return r


# token pairs that would be read back as one multi-letter mnemonic: t+S is
# the affricate tS (makanitS stressed m'akanitS), t+s ts, k+h kh, d+H the
# d[ of ض. espeak's | separates them.
GLUE = {("t", "S"), ("t", "s"), ("d", "z"), ("d", "Z"), ("k", "h"), ("p", "h"),
        ("d", "H"), ("g", "H"), ("Z", "H")}


def render(ph, stress=None):
    """mnemonic string with emphatic backing; with stress=k, a primary stress
    mark before the vowel of syllable k"""
    t = ph.t
    out = []
    mark = None
    if stress is not None:
        sy = syllables(t)
        if 0 <= stress < len(sy):
            mark = sy[stress][1]
    # the v4 emphasis spread (translate.c ArzEmphasisSpread): a word with an
    # emphatic backs every a/a:, and an i/u (short or long) next to one
    spread = any(x in EMPH for x in t)
    for i, x in enumerate(t):
        if x in ("a", "i", "u", "a:", "i:", "u:"):
            if ((spread and x[0] == "a") or (i > 0 and t[i - 1] in EMPH)
                    or (i + 1 < len(t) and t[i + 1] in EMPH)):
                x = x[0] + "." + x[1:]
        if i > 0 and (t[i - 1], t[i]) in GLUE:
            out.append("|")
        if i == mark:
            out.append("'")
        out.append(x)
    return "".join(out)


def problems(ph):
    t = ph.t
    bad = []
    if t and t[-1] in LONG:
        bad.append("final long vowel")
    for i in range(len(t) - 1):
        if isv(t[i]) and isv(t[i + 1]):
            bad.append("hiatus")
    for i in range(len(t) - 2):
        if not any(isv(x) for x in t[i:i + 3]):
            bad.append("CCC")
    if not any(isv(x) for x in t):
        bad.append("no vowel")
    return bad


# ---------------------------------------------------------------- suffixes
# person codes: 1s 2ms 2fs 3ms 3fs 1p 2p 3p
OBJ = ("1s", "2ms", "2fs", "3ms", "3fs", "1p", "2p", "3p")
OBJ_SP = {"1s": "ني", "2ms": "ك", "2fs": "ك", "3ms": "ه", "3fs": "ها",
          "1p": "نا", "2p": "كم", "3p": "هم"}
OBJ_SP_ALT = {"2fs": "كي"}          # the spelling that marks 2fs
OBJ_PH = {
    "V": {"1s": "ni", "2ms": "k", "2fs": "ki", "3ms": "h", "3fs": "ha",
          "1p": "na", "2p": "kum", "3p": "hum"},
    "C": {"1s": "ni", "2ms": "ak", "2fs": "ik", "3ms": "u", "3fs": "ha",
          "1p": "na", "2p": "kum", "3p": "hum"},
    "CC": {"1s": "ini", "2ms": "ak", "2fs": "ik", "3ms": "u", "3fs": "aha",
           "1p": "ina", "2p": "ukum", "3p": "uhum"},
}
DAT_SP = {"1s": "لي", "2ms": "لك", "2fs": "لك", "3ms": "له", "3fs": "لها",
          "1p": "لنا", "2p": "لكم", "3p": "لهم"}
DAT_SP_ALT = {"2fs": "لكي"}
DAT_PH = {
    "V": {"1s": "li", "2ms": "lak", "2fs": "lik", "3ms": "lu", "3fs": "lha",
          "1p": "lna", "2p": "lkum", "3p": "lhum"},
    "C": {"1s": "li", "2ms": "lak", "2fs": "lik", "3ms": "lu", "3fs": "laha",
          "1p": "lina", "2p": "lukum", "3p": "luhum"},
    # tests/arz-dialect.test: قلتلهم ?ultiluhum, and the gold's قلتلكم ?ultilukum
    "CC": {"1s": "ili", "2ms": "ilak", "2fs": "ilik", "3ms": "ilu", "3fs": "ilha",
           "1p": "ilna", "2p": "ilukum", "3p": "iluhum"},
}
# subject person -> object persons that make sense (no 1st-on-1st, 2nd-on-2nd)
def obj_ok(subj, obj):
    if subj is None or "/" in subj:     # 1s/2ms, 2ms/3fs: some reading fits
        return True
    if subj[0] == obj[0] and subj[0] in "12":
        return False
    return True


def join_sp(host, suf, ph=None):
    """spelling of host + suffix: final وا loses its alef, ى becomes ا,
    ة becomes ت (and a final ي read -a, the ى typed as ي, becomes ا)."""
    if ph is not None and host.endswith("ي") and ph.t and ph.t[-1] == "a":
        host = host[:-1] + "ى"
    if host.endswith("وا"):
        host = host[:-1]
    elif host.endswith("ى"):
        host = host[:-1] + "ا"
    elif host.endswith("ة"):
        host = host[:-1] + "ت"
    return host + suf


class Form:
    __slots__ = ("sp", "ph", "feat", "subj", "neg_t", "shadow", "alt_sp", "only", "host", "raw", "amb_only")

    def __init__(self, sp, ph, feat, subj=None, neg_t=False, shadow=False):
        self.shadow = shadow     # a spelling that defaults to another reading
        self.alt_sp = []         # extra spellings, read this way only by context
        self.only = False        # $only: not reachable through a clitic strip
        self.host = None         # wa-forms: the host, whose stress is kept
        self.raw = False         # phonemes given by the lemma row: no phonology
        self.amb_only = False    # listed in ambiguous.tsv only, never a row
        self.sp = sp if isinstance(sp, (list, tuple)) else [sp]
        self.ph = ph
        self.feat = feat
        self.subj = subj
        self.neg_t = neg_t       # host ends in the subject -t (ma katabtiS)


def add_obj(f, person, dative=False):
    if not dative and INTR[0]:
        return None
    shape = f.ph.end()
    if dative:
        suf = DAT_PH[shape][person]
        sps = [DAT_SP_ALT.get(person, DAT_SP[person])]
    else:
        suf = OBJ_PH[shape][person]
        sps = [OBJ_SP_ALT.get(person, OBJ_SP[person])]
    host = f.ph.lengthen_final() if shape == "V" else f.ph
    hosts = [h for h in f.sp if not (f.feat == "impf.1s" and h[:1] == "ا")]
    sp = list(dict.fromkeys(join_sp(h, x, f.ph) for h in hosts for x in sps))
    tag = ("dat." if dative else "obj.") + person
    out = Form(sp, host + Pp(suf), f.feat + "+" + tag, f.subj)
    out.shadow = f.shadow
    if person == "2fs":
        # the 2fs written like the 2ms (كتبك katabik): a reading the front
        # end may choose from context, never the default
        out.alt_sp = list(dict.fromkeys(join_sp(h, DAT_SP[person] if dative else OBJ_SP[person], f.ph) for h in hosts))
    return out


CHAIN_OBJ = {"3ms": ("هو", {"V": "hu:", "C": "hu:", "CC": "uhu:"}),
             "3fs": ("ها", {"V": "ha:", "C": "ha:", "CC": "aha:"}),
             "3p": ("هم", {"V": "hum", "C": "hum", "CC": "uhum"})}


def add_chain(f, obj, dat):
    """verb + object + dative: جيبيهولي gibi:hu:li, ابعتهالي ?ibAatha:li,
    كتبتهولك katabtuhu:lak. The object takes its long vowel before the
    dative; the dative is the post-vowel allomorph (or post-C after -hum)."""
    if f is None or INTR[0]:
        return None
    shape = f.ph.end()
    osp, oph = CHAIN_OBJ[obj]
    host = f.ph.lengthen_final() if shape == "V" else f.ph
    if shape == "V":
        host.p[-1] = "L"     # kept long before the chain: gibi:hu:li
    mid = Pp(oph[shape])
    dsp = DAT_SP_ALT.get(dat, DAT_SP[dat])
    dph = (DAT_PH["C"] if obj == "3p" else DAT_PH["V"])[dat]
    hosts = [h for h in f.sp if not (f.feat == "impf.1s" and h[:1] == "ا")]
    sp = list(dict.fromkeys(join_sp(h, osp + dsp, f.ph) for h in hosts))
    out = Form(sp, host + mid + Pp(dph), f.feat + "+obj." + obj + "+dat." + dat, f.subj)
    if dat == "2fs":
        out.alt_sp = list(dict.fromkeys(join_sp(h, osp + DAT_SP[dat], f.ph) for h in hosts))
    return out


def add_neg(f, spell_ma=("م", "ما")):
    """ma + form + S. The prefix spelling م/ما; a prothetic ا of the host is
    dropped in writing and its vowel elided (ma + itkallim -> matkallim)."""
    if f is None:
        return None
    # the host's own syncope first: ma + rikbu + S is marikbuːʃ, not
    # markibuːʃ (the circumfix does not re-syllabify the stem); ma + rikib +
    # S still syncopates across the prefix (markibʃ, mafhimʃ)
    t = syncope(f.ph)
    shape = t.end()
    if f.neg_t and len(t.t) > 2 and t.t[-1] == "t" and t.t[-2] in ("e:", "i:"):
        # -eːt / -iːt + ش: the long vowel shortens and takes no -i-
        # (مخليتش maxallitʃ, مبكيتش mabkitʃ)
        body = Ph(t.t[:-2] + ["i", "t"])
        body.p = t.p[:-2] + [True, True]
        body = body + Pp("S")
        shape = None
    elif shape == "V":
        body = t.lengthen_final() + Pp("S")
    elif shape is None:
        pass
    elif f.feat.endswith("obj.2fs") or f.feat.endswith("dat.2fs"):
        body = t + Pp("iS")
    elif shape == "CC" or f.neg_t:
        body = t + Pp("iS")
    else:
        body = t + Pp("S")
    # prothetic vowel / glottal of the host
    if (body.t[:2] in (["?", "i"], ["?", "u"]) and f.feat.split(".")[0] in ("perf", "imp")
            and all(h[:1] in "اإ" for h in f.sp)):
        body = Ph(body.t[2:])
        body.p = [False] * len(body.t)
        pre = P("ma")
    elif body.t[:1] in (["i"], ["u"]):
        body = Ph(body.t[1:])
        pre = P("ma")
    elif body.t[:1] == ["a"] or (body.t[:2] == ["?", "a"] and any(h[:1] in "اأإآء" for h in f.sp)):
        # an alef-initial host (أكل ?akal, ابتدا): its own negation is a
        # lexical form; a ق-initial one is an ordinary consonant (ماقدمتش
        # ma?addimtiS, ماقابلتش ma?abiltiS)
        return None
    else:
        pre = P("ma")
    ph = pre + body
    sps = []
    for h in f.sp:
        h2 = h[1:] if h[:1] in "اأإ" and f.feat.startswith(("perf", "imp")) else h
        for m in spell_ma:
            sps.append(m + h2 + "ش")
    # ى + ش: the ى is written ا before ش (مترضاش matirdˤaːʃ, مبقاش); ي + ش
    # is the 2fs (مترضيش matirdˤiːʃ) and must not be spelled for the 2ms
    sps = [s if "ىش" not in s else s.replace("ىش", "اش") for s in sps]
    sps = [s.replace("واش", "وش") for s in sps]
    out = Form(sps, ph, f.feat + "+neg", f.subj, shadow=f.shadow)
    if f.alt_sp:
        out.alt_sp = [m + (h[1:] if h[:1] in "اأإ" and f.feat.startswith(("perf", "imp")) else h) + "ش"
                      for h in f.alt_sp for m in spell_ma]
    return out


# ---------------------------------------------------------------- verbs
class Verb:
    """Stems of one lemma.

    pv  perfect stem before 3fs -it / 3p -u, and the 3ms itself (or p3ms)
    pc  perfect stem before -t -ti -na -tu
    iv  imperfect stem (no prefix); iv_v before -i -u (defective drops its vowel)
    sp_* the same in spelling
    """

    def __init__(self, row):
        self.lemma = row["lemma"]
        self.cls = row["cls"]
        self.vow = row["vow"]
        self.tier = row["tier"]
        self.flags = row["flags"]
        self.gloss = row["gloss"]
        self.subst = row["subst"]
        self.passive_3fs = self.cls in ("It", "Ith", "Itd") or "p3fs" in self.flags
        build = getattr(self, "_" + self.cls.lower(), None)
        if build is None:
            raise ValueError("unknown class %s (%s)" % (self.cls, self.lemma))
        self.p3fs_extra = None
        self.ap = self.pp = None
        self.imp_pre = None
        build()

    # radicals
    def rad(self, letters):
        out = []
        for c in letters:
            if c in self.subst:
                out.append(self.subst[c])
            elif c in LETTER:
                out.append(LETTER[c])
            else:
                raise ValueError("letter %r in %s" % (c, self.lemma))
        return out

    def _vv(self, default):
        v = (self.vow or default).split("/")
        return v[0], (v[1] if len(v) > 1 else v[0])

    # -- Form I sound: katab/yiktib, fihim/yifham
    def _i(self):
        L = self.lemma
        if len(L) != 3:
            raise ValueError("I needs 3 letters: " + L)
        c1, c2, c3 = self.rad(L)
        pv, iv = self._vv("a/i")
        self.p3 = c1 + pv + c2 + pv + c3
        self.pv = self.p3
        self.pc = self.p3
        self.iv = c1 + c2 + iv + c3
        self.iv_v = self.iv
        self.sp3 = self.spv = self.spc = L
        self.spi = L
        self.spi_v = L
        self.ap = (c1 + "a:" + c2 + "i" + c3, L[0] + "ا" + L[1:])
        self.pp = ("ma" + c1 + c2 + "u:" + c3, "م" + L[:2] + "و" + L[2])
        if c1 == "w":        # assimilated: yu?af etc. are given as imperfect override
            pass

    # -- Form I with initial w and a yu-CaC imperfect: wi?if/yu?af, wi?iA/yu?aA
    def _iw(self):
        L = self.lemma
        if len(L) != 3 or L[0] != "و":
            raise ValueError("Iw needs وCC: " + L)
        c2, c3 = self.rad(L[1:])
        self.p3 = "wi" + c2 + "i" + c3
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = c2 + "a" + c3
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.imp_pre = ("?u" + c2 + "af"[0:0] + "a" + c3, "ا" + L[1:]) if False else None
        self.no_imp = True
        self.ap = ("wa:" + c2 + "i" + c3, "وا" + L[1:])
        self.pp = None

    # -- Form I hollow: Sa:f/Suf-t/yiSu:f
    def _ih(self):
        L = self.lemma
        if len(L) != 3 or L[1] != "ا":
            raise ValueError("Ih needs CاC: " + L)
        c1, c3 = self.rad(L[0] + L[2])
        pv, iv = self._vv("u")
        self.p3 = c1 + "a:" + c3
        self.pv = self.p3
        self.pc = c1 + pv + c3
        self.iv = c1 + iv + ":" + c3
        self.iv_v = self.iv
        self.sp3 = self.spv = L
        self.spc = L[0] + L[2]
        mid = {"u": "و", "i": "ي", "a": "ا"}[iv]
        self.spi = self.spi_v = L[0] + mid + L[2]
        self.ap = (c1 + "a:ji" + c3, L[0] + "اي" + L[2])
        self.pp = None
        self.hollow = True

    # -- Form I defective: rama/rame:t/yirmi, miSi/miSi:t/yimSi, nisi/yinsa
    def _id(self):
        L = self.lemma
        base = L[:-1] if L[-1] in "ىيا" else L
        if len(base) != 2:
            raise ValueError("Id needs CCى: " + L)
        c1, c2 = self.rad(base)
        pv, iv = self._vv("a/i")
        if pv == "a":
            self.p3 = c1 + "a" + c2 + "a"
            self.pv = c1 + "a" + c2
            self.pc = c1 + "a" + c2 + "e:"
            self.spv = base
            self.sp3 = [base + "ى", base + "ي"] + ([L] if L.endswith("ا") else [])
        else:
            self.p3 = c1 + "i" + c2 + "i"
            self.pv = c1 + "i" + c2 + "j"
            self.pc = c1 + "i" + c2 + "i:"
            self.spv = base + "ي"
            self.sp3 = [base + "ي", base + "ى"]
        self.spc = base + "ي"
        self.iv = c1 + c2 + iv
        self.iv_v = c1 + c2
        self.spi = base + ("ي" if iv == "i" else "ى")
        if iv == "a" and L.endswith("ا"):
            # قرا (قرأ): the imperfect is written يقرا / يقرأ as often as يقرى
            self.spi = [self.spi, base + "ا", base + "أ"]
        self.spi_v = base
        self.defective = iv
        self.ap = (c1 + "a:" + c2 + "i", base[0] + "ا" + base[1] + "ي")
        self.pp = ("ma" + c1 + c2 + "i", "م" + base + "ي")

    # -- Form I geminate: Habb/Habbe:t/yiHibb
    def _ig(self):
        L = self.lemma
        if len(L) != 2:
            raise ValueError("Ig needs CC (shadda unwritten): " + L)
        c1, c2 = self.rad(L)
        pv, iv = self._vv("a/i")
        if pv not in "ai":
            pv, iv = "a", pv
        self.p3 = c1 + pv + c2 + c2
        self.pv = self.p3
        self.pc = self.p3 + "e:"
        self.iv = c1 + iv + c2 + c2
        self.iv_v = self.iv
        self.sp3 = self.spv = L
        self.spc = L + "ي"
        self.spi = self.spi_v = L
        self.ap = (c1 + "a:" + c2 + "i" + c2, L[0] + "ا" + L[1] + L[1])
        self.pp = ("ma" + c1 + c2 + "u:" + c2, "م" + L[0] + L[1] + "و" + L[1])

    # -- Form I with an initial hamza that Cairene drops in the imperfect:
    #    ?akal/ya:kul, ?axad/ya:xud (vowels field: imperfect vowel)
    def _ia(self):
        L = self.lemma
        c2, c3 = self.rad(L[1:])
        _, iv = self._vv("u")
        self.p3 = "?a" + c2 + "a" + c3
        self.pv = self.pc = self.p3
        self.iv = "a:" + c2 + iv + c3
        self.iv_v = self.iv
        self.sp3 = self.spv = self.spc = ["أ" + L[1:], "ا" + L[1:]]
        self.spi = self.spi_v = "ا" + L[1:]
        self.imp_pre = (c2 + iv + c3, L[1:])          # kul, xud
        self.pbare = (c2 + "a" + c3, L[1:])           # xad-t, kal-t
        self.ap = ("wa:" + c2 + "i" + c3, "وا" + L[1:])
        self.pp = ("ma:" + c2 + "u:" + c3, "ما" + L[1] + "و" + L[2])

    # -- Form II: kallim/yikallim (vowel i or a)
    def _ii(self):
        L = self.lemma
        if len(L) != 3:
            raise ValueError("II needs 3 letters: " + L)
        c1, c2, c3 = self.rad(L)
        v = self.vow or "i"
        self.p3 = c1 + "a" + c2 + c2 + v + c3
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = self.p3
        self.sp3 = self.spv = self.spc = self.spi = self.spi_v = L
        self.ap = ("mi" + self.p3, "م" + L) if "noap" not in self.flags else None
        self.ap_default = "ap" not in self.flags

    # -- Form II defective: xalla/yixalli
    def _iid(self):
        L = self.lemma
        base = L[:-1] if L[-1] in "ىيا" else L
        c1, c2 = self.rad(base)
        iv = self.vow or "i"
        self.p3 = c1 + "a" + c2 + c2 + "a"
        self.pv = c1 + "a" + c2 + c2
        self.pc = self.pv + "e:"
        self.iv = self.pv + iv
        self.iv_v = self.pv
        self.sp3 = [base + "ى", base + "ي"]
        self.spv = base
        self.spc = base + "ي"
        self.spi = base + ("ي" if iv == "i" else "ى")
        self.spi_v = base
        self.defective = iv
        self.ap = ("mi" + self.pv + "i", "م" + base + "ي") if "noap" not in self.flags else None
        self.ap_default = "ap" not in self.flags

    # -- Form III: sa:Aid/yisa:Aid
    def _iii(self):
        L = self.lemma
        if len(L) != 4 or L[1] != "ا":
            raise ValueError("III needs CاCC: " + L)
        c1, c2, c3 = self.rad(L[0] + L[2:])
        v = self.vow or "i"
        self.p3 = c1 + "a:" + c2 + v + c3
        self.pv = self.pc = self.iv = self.iv_v = self.p3
        self.sp3 = self.spv = self.spc = self.spi = self.spi_v = L
        self.ap = ("mi" + self.p3, "م" + L) if "noap" not in self.flags else None
        self.ap_default = "ap" not in self.flags

    def _iiid(self):
        L = self.lemma
        base = L[:-1] if L[-1] in "ىيا" else L
        c1, c2 = self.rad(base[0] + base[2])
        self.p3 = c1 + "a:" + c2 + "a"
        self.pv = c1 + "a:" + c2
        self.pc = self.pv + "e:"
        self.iv = self.pv + "i"
        self.iv_v = self.pv
        self.sp3 = [base + "ى", base + "ي"]
        self.spv = base
        self.spc = base + "ي"
        self.spi = base + "ي"
        self.spi_v = base
        self.defective = "i"

    # -- Form IV (learned): ?aAlan/yiAlin
    def _iv(self):
        L = self.lemma
        body = L[1:]
        c1, c2, c3 = self.rad(body)
        pv, iv = self._vv("a/i")
        self.p3 = "?a" + c1 + c2 + pv + c3
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = c1 + c2 + iv + c3
        self.sp3 = self.spv = self.spc = ["أ" + body, "ا" + body]
        self.spi = self.spi_v = body
        self.no_imp = True
        self.ap = ("mu" + c1 + c2 + iv + c3, "م" + body) if "ap" in self.flags else None

    # -- Form V: itkallim/yitkallim; Vd itmanna/yitmanna
    def _v(self):
        L = self.lemma
        if not L.startswith("ات") or len(L) != 5:
            raise ValueError("V needs اتCCC: " + L)
        c1, c2, c3 = self.rad(L[2:])
        v = self.vow or "i"
        stem = c1 + "a" + c2 + c2 + v + c3
        self.p3 = "?it" + stem
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = "t" + stem
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.ap = ("mit" + stem, "م" + L[1:]) if "noap" not in self.flags else None

    def _vd(self):
        L = self.lemma
        base = L[:-1] if L[-1] in "ىيا" else L
        c1, c2 = self.rad(base[2:])
        iv = self.vow or "a"
        stem = c1 + "a" + c2 + c2
        self.p3 = "?it" + stem + "a"
        self.pv = "?it" + stem
        self.pc = self.pv + "e:"
        self.iv = "t" + stem + iv
        self.iv_v = "t" + stem
        self.sp3 = [base + "ى", base + "ي"]
        self.spv = base
        self.spc = base + "ي"
        self.spi = base[1:] + ("ي" if iv == "i" else "ى")
        self.spi_v = base[1:]
        self.defective = iv
        self.ap = ("mit" + stem + "i", "م" + base[1:] + "ي") if "noap" not in self.flags else None

    # -- Form VI: itAa:mil/yitAa:mil
    def _vi(self):
        L = self.lemma
        if not L.startswith("ات") or len(L) != 6 or L[3] != "ا":
            raise ValueError("VI needs اتCاCC: " + L)
        c1, c2, c3 = self.rad(L[2] + L[4:])
        v = self.vow or "i"
        stem = c1 + "a:" + c2 + v + c3
        self.p3 = "?it" + stem
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = "t" + stem
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.ap = ("mit" + stem, "م" + L[1:]) if "ap" in self.flags else None

    # -- Form VII: inkasar/yinkisir
    def _vii(self):
        L = self.lemma
        if not L.startswith("ان") or len(L) != 5:
            raise ValueError("VII needs انCCC: " + L)
        c1, c2, c3 = self.rad(L[2:])
        pv, iv = self._vv("a/i")
        self.p3 = "?in" + c1 + pv + c2 + pv + c3
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = "n" + c1 + iv + c2 + iv + c3
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.no_imp = True
        self.ap = ("min" + c1 + iv + c2 + iv + c3, "م" + L[1:]) if "ap" in self.flags else None

    # -- the it- passive of Form I: itkatab/yitkitib; hollow itSa:f/yitSa:f;
    #    defective itrama/yitrimi
    def _it(self):
        L = self.lemma
        if not L.startswith("ات") or len(L) != 5:
            raise ValueError("It needs اتCCC: " + L)
        c1, c2, c3 = self.rad(L[2:])
        pv, iv = self._vv("a/i")
        self.p3 = "?it" + c1 + pv + c2 + pv + c3
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = "t" + c1 + iv + c2 + iv + c3
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.no_imp = True

    def _ith(self):
        L = self.lemma
        if not L.startswith("ات") or len(L) != 5 or L[3] != "ا":
            raise ValueError("Ith needs اتCاC: " + L)
        c1, c3 = self.rad(L[2] + L[4])
        self.p3 = "?it" + c1 + "a:" + c3
        self.pv = self.p3
        self.pc = "?it" + c1 + "a" + c3
        self.iv = self.iv_v = "t" + c1 + "a:" + c3
        self.sp3 = self.spv = L
        self.spc = L[:3] + L[4]
        self.spi = self.spi_v = L[1:]
        self.no_imp = True

    def _itd(self):
        L = self.lemma
        base = L[:-1] if L[-1] in "ىيا" else L
        c1, c2 = self.rad(base[2:])
        self.p3 = "?it" + c1 + "a" + c2 + "a"
        self.pv = "?it" + c1 + "a" + c2
        self.pc = self.pv + "e:"
        self.iv = "t" + c1 + "i" + c2 + "i"
        self.iv_v = "t" + c1 + "i" + c2
        self.sp3 = [base + "ى", base + "ي"]
        self.spv = base
        self.spc = base + "ي"
        self.spi = base[1:] + "ي"
        self.spi_v = base[1:]
        self.defective = "i"
        self.no_imp = True

    # -- Form VIII: iStagHal/yiStagHal (a), iftakaR/yiftikiR (i)
    def _viii_parts(self):
        L = self.lemma
        if not L.startswith("ا"):
            raise ValueError("VIII needs ا-initial: " + L)
        b = L[1:]
        if b[0] == "ت":                       # assimilated: ittafa?
            c1, inf = "t", ""
            rest = b[1:]
            sp_pre = "ت"
        elif b[1] in "تطد":                   # C1 + infix
            c1 = self.rad(b[0])[0]
            inf = self.rad(b[1])[0]
            rest = b[2:]
            sp_pre = b[:2]
        else:
            raise ValueError("VIII infix not found: " + L)
        return c1, inf, rest, sp_pre

    def _viii(self):
        c1, inf, rest, sp_pre = self._viii_parts()
        c2, c3 = self.rad(rest)
        pv, iv = self._vv("a/a")
        head = c1 + (inf or "t")
        self.p3 = "?i" + head + "a" + c2 + "a" + c3
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = head + iv + c2 + iv + c3
        L = self.lemma
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.ap = ("mi" + head + iv + c2 + iv + c3, "م" + L[1:]) if "ap" in self.flags else None

    def _viiih(self):
        c1, inf, rest, sp_pre = self._viii_parts()
        c3 = self.rad(rest[-1])[0]
        _, iv = self._vv("a")
        head = c1 + (inf or "t")
        self.p3 = "?i" + head + "a:" + c3
        self.pv = self.p3
        self.pc = "?i" + head + "a" + c3
        self.iv = self.iv_v = head + iv + ":" + c3
        L = self.lemma
        self.sp3 = self.spv = L
        self.spc = L[:-2] + L[-1]
        self.spi = self.spi_v = L[1:-2] + {"a": "ا", "i": "ي", "u": "و"}[iv] + L[-1]
        self.hollow = True
        self.ap = ("mi" + head + iv + ":" + c3, "م" + self.spi) if "ap" in self.flags else None

    def _viiid(self):
        c1, inf, rest, sp_pre = self._viii_parts()
        c2 = self.rad(rest[0])[0]
        _, iv = self._vv("i")
        head = c1 + (inf or "t")
        self.p3 = "?i" + head + "a" + c2 + "a"
        self.pv = "?i" + head + "a" + c2
        self.pc = self.pv + "e:"
        ivow = "i" if iv == "i" else "a"
        self.iv = head + ivow + c2 + iv
        self.iv_v = head + ivow + c2
        L = self.lemma
        base = L[:-1]
        self.sp3 = [base + "ى", base + "ي"]
        self.spv = base
        self.spc = base + "ي"
        self.spi = base[1:] + ("ي" if iv == "i" else "ى")
        self.spi_v = base[1:]
        self.defective = iv

    def _viiig(self):
        c1, inf, rest, sp_pre = self._viii_parts()
        c2 = self.rad(rest[0])[0]
        head = c1 + (inf or "t")
        self.p3 = "?i" + head + "a" + c2 + c2
        self.pv = self.p3
        self.pc = self.p3 + "e:"
        self.iv = self.iv_v = head + "a" + c2 + c2
        L = self.lemma
        self.sp3 = self.spv = L
        self.spc = L + "ي"
        self.spi = self.spi_v = L[1:]
        self.ap = ("mi" + head + "a" + c2 + c2, "م" + L[1:]) if "noap" not in self.flags else None

    # -- Form IX: iHmaRR/yiHmaRR
    def _ix(self):
        L = self.lemma
        c1, c2, c3 = self.rad(L[1:])
        self.p3 = "?i" + c1 + c2 + "a" + c3 + c3
        self.pv = self.p3
        self.pc = self.p3 + "e:"
        self.iv = self.iv_v = c1 + c2 + "a" + c3 + c3
        self.sp3 = self.spv = L
        self.spc = L + "ي"
        self.spi = self.spi_v = L[1:]

    # -- Form X: istaXdim/yistaXdim; Xh istafa:d/istafad-t/yistafi:d;
    #    Xd istanna/yistanna; Xg istamaRR/yistamiRR
    def _x(self):
        L = self.lemma
        if not L.startswith("است") or len(L) != 6:
            raise ValueError("X needs استCCC: " + L)
        c1, c2, c3 = self.rad(L[3:])
        v = self.vow or "i"
        stem = "sta" + c1 + c2 + v + c3
        self.p3 = "?i" + stem
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = stem
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.ap = ("mi" + stem, "م" + L[1:]) if "noap" not in self.flags else None

    def _xh(self):
        L = self.lemma
        if not L.startswith("است") or len(L) != 6 or L[4] != "ا":
            raise ValueError("Xh needs استCاC: " + L)
        c1, c3 = self.rad(L[3] + L[5])
        _, iv = self._vv("i")
        self.p3 = "?ista" + c1 + "a:" + c3
        self.pv = self.p3
        self.pc = "?ista" + c1 + "a" + c3
        self.iv = self.iv_v = "sta" + c1 + iv + ":" + c3
        self.sp3 = self.spv = L
        self.spc = L[:4] + L[5]
        self.spi = self.spi_v = L[1:4] + {"i": "ي", "a": "ا", "u": "و"}[iv] + L[5]
        self.hollow = True
        self.ap = ("mista" + c1 + iv + ":" + c3, "م" + self.spi) if "ap" in self.flags else None

    def _xd(self):
        L = self.lemma
        base = L[:-1] if L[-1] in "ىيا" else L
        rr = self.rad(base[3:])
        c1, c2 = (rr[0], rr[0]) if len(rr) == 1 else rr
        iv = self.vow or "a"
        stem = "sta" + c1 + c2
        self.p3 = "?i" + stem + "a"
        self.pv = "?i" + stem
        self.pc = self.pv + "e:"
        self.iv = stem + iv
        self.iv_v = stem
        self.sp3 = [base + "ى", base + "ي"]
        self.spv = base
        self.spc = base + "ي"
        self.spi = base[1:] + ("ي" if iv == "i" else "ى")
        self.spi_v = base[1:]
        self.defective = iv
        self.ap = ("mi" + stem + "i", "م" + base[1:] + "ي") if "noap" not in self.flags else None

    def _xg(self):
        L = self.lemma
        c1, c2 = self.rad(L[3:])
        _, iv = self._vv("i")
        self.p3 = "?ista" + c1 + "a" + c2 + c2
        self.pv = self.p3
        self.pc = self.p3 + "e:"
        self.iv = self.iv_v = "sta" + c1 + iv + c2 + c2
        self.sp3 = self.spv = L
        self.spc = L + "ي"
        self.spi = self.spi_v = L[1:]
        self.ap = ("mista" + c1 + iv + c2 + c2, "م" + L[1:]) if "ap" in self.flags else None

    # -- quadriliteral: taRgim/yitaRgim; Qt itlaXbat[/yitlaXbat[
    def _q(self):
        L = self.lemma
        if len(L) != 4:
            raise ValueError("Q needs 4 letters: " + L)
        c1, c2, c3, c4 = self.rad(L)
        v = self.vow or "i"
        self.p3 = c1 + "a" + c2 + c3 + v + c4
        self.pv = self.pc = self.iv = self.iv_v = self.p3
        self.sp3 = self.spv = self.spc = self.spi = self.spi_v = L
        self.ap = ("mi" + self.p3, "م" + L) if "noap" not in self.flags else None
        self.ap_default = "ap" not in self.flags

    def _qt(self):
        L = self.lemma
        if not L.startswith("ات") or len(L) != 6:
            raise ValueError("Qt needs اتCCCC: " + L)
        c1, c2, c3, c4 = self.rad(L[2:])
        v = self.vow or "a"
        stem = c1 + "a" + c2 + c3 + v + c4
        self.p3 = "?it" + stem
        self.pv = self.pc = self.p3
        self.iv = self.iv_v = "t" + stem
        self.sp3 = self.spv = self.spc = L
        self.spi = self.spi_v = L[1:]
        self.ap = ("mit" + stem, "م" + L[1:]) if "noap" not in self.flags else None


PART_FREQ = 20      # corpus tokens that make an MSA-dictionary participle "known"
# gold rows moved to the Cairene participle (gold_changes_v4.tsv)
PART_GOLD_CAIRENE = {"نازلة", "متوتر"}


def freq_with_article(x):
    cc = corpus_counts()
    return cc.get(x, 0) + cc.get("ال" + x, 0)


def participle_known(sp):
    """the participle is one the gold or the corpus already reads (محقق
    muħaʔʔiʔ 631 tokens, محكمة maħkama): keep that reading for all its forms.
    A rare MSA-dictionary participle (مكسل) is generated (mikassil-)."""
    wk, gk = words_keys(), gold_keys()
    for x in (sp, sp + "ة", sp + "ين", sp + "ه", sp + "ات"):
        for y in (x, "ال" + x):
            if y in wk or y in gk:
                return True
        if x in msa_keys() and freq_with_article(x) >= PART_FREQ:
            return True
    return False


def lst(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


INTR = [False]


def verb_forms(vb):
    """All forms of one verb (list of Form)."""
    # Form VII and the it- passives take no object (a dative is fine)
    INTR[0] = "intr" in vb.flags or vb.cls in ("VII", "It", "Ith", "Itd")
    try:
        return _verb_forms(vb)
    finally:
        INTR[0] = False


def _verb_forms(vb):
    F = []
    defective = getattr(vb, "defective", None)
    hollow = getattr(vb, "hollow", False) or vb.cls in ("Ih", "Ith")
    tier = vb.tier
    rich = tier <= 1
    mid = tier <= 2

    # ---- perfect
    pv, pc, p3 = P(vb.pv), P(vb.pc), P(vb.p3)
    spv, spc, sp3 = lst(vb.spv), lst(vb.spc), lst(vb.sp3)
    perf = {}
    perf["3ms"] = Form(sp3, p3, "perf.3ms", "3ms")
    # the bare 3ms is noun-shaped (حب, فكر, كتب): $only keeps it from being
    # found under the article or a preposition (الحب is ilHubb), and the
    # conjunction form is emitted instead

    perf["3fs"] = Form([s + "ت" for s in spv], pv + Pp("it"), "perf.3fs", "3fs")
    perf["3p"] = Form([s + e for s in spv for e in ("وا", "و")], pv + Pp("u"), "perf.3p", "3p")
    # a stem ending in ت writes the subject -t once: بعت baAatt, بعتي baAatti
    tt = lambda x: x[:-1] if x.endswith("ت") else x
    perf["1s"] = Form([tt(s) + "ت" for s in spc], pc + Pp("t"), "perf.1s", "1s/2ms", neg_t=True)
    perf["2fs"] = Form([tt(s) + "تي" for s in spc], pc + Pp("ti"), "perf.2fs", "2fs")
    perf["1p"] = Form([s + "نا" for s in spc], pc + Pp("na"), "perf.1p", "1p")
    perf["2p"] = Form([tt(s) + e for s in spc for e in ("توا", "تو")], pc + Pp("tu"), "perf.2p", "2p")
    perf["2fs~"] = Form([tt(s) + "ت" for s in spc], pc + Pp("ti"), "perf.2fs", "2fs", shadow=True)
    if getattr(vb, "pbare", None):
        # ?axad / ?akal written without the hamza: خدت xadt, كلت kalt, خدنا,
        # خدتها xadtaha (the corpus writes خدتها 130 times)
        bp, bs = P(vb.pbare[0]), vb.pbare[1]
        perf["1s_"] = Form([bs + "ت"], bp + Pp("t"), "perf.1s", "1s/2ms", neg_t=True)
        perf["2fs_"] = Form([bs + "تي"], bp + Pp("ti"), "perf.2fs", "2fs")
        perf["1p_"] = Form([bs + "نا"], bp + Pp("na"), "perf.1p", "1p")
        perf["2p_"] = Form([bs + "توا", bs + "تو"], bp + Pp("tu"), "perf.2p", "2p")
        perf["3fs_"] = Form([bs + "ت"], bp + Pp("it"), "perf.3fs", "3fs")
    for k, f in perf.items():
        F.append(f)
        F.append(add_neg(f))
        k = k.rstrip("~_")
        if k == "3ms" and "noobj3ms" in vb.flags:
            continue
        if rich and not f.shadow and k in ("1s", "3ms", "3p", "2fs", "1p"):
            # object + dative chains on the perfect of the frequent verbs
            # (جبتهالك gibtahaːlak, قالهولي, عملتهولك)
            for o in ("3ms", "3fs", "3p"):
                for d in OBJ:
                    if d[0] != "3" and obj_ok(f.subj, d):
                        F.append(add_chain(f, o, d))
        if mid or k in ("3ms", "1s", "3p", "3fs"):
            for o in OBJ:
                if not obj_ok(f.subj, o):
                    continue
                if not mid and o not in ("3ms", "3fs", "3p"):
                    continue
                fo = add_obj(f, o)
                F.append(fo)
                if rich:
                    F.append(add_neg(fo))
            if mid:
                for o in OBJ:
                    if not obj_ok(f.subj, o):
                        continue
                    fd = add_obj(f, o, dative=True)
                    F.append(fd)
                    if rich:
                        F.append(add_neg(fd))

    # ---- imperfect
    iv, iv_v = P(vb.iv), P(vb.iv_v)
    spi, spi_v = lst(vb.spi), lst(vb.spi_v)
    vstart = isv(iv.t[0])                 # ya:kul
    pre_ph = {"3ms": "ji", "3fs": "ti", "2ms": "ti", "1s": "?a", "1p": "ni",
              "2fs": "ti", "2p": "ti", "3p": "ji"}
    pre_sp = {"3ms": "ي", "3fs": "ت", "2ms": "ت", "1s": "أ", "1p": "ن",
              "2fs": "ت", "2p": "ت", "3p": "ي"}
    if "pu" in vb.flags or getattr(vb, "prefix_u", False):
        pre_ph = {k: (v[:-1] + "u" if v.endswith("i") else v) for k, v in pre_ph.items()}

    def impf(person):
        pp_ = pre_ph[person]
        if vstart:                         # ya:kul: the prefix is a bare consonant
            pp_ = "" if person == "1s" else pp_[:-1]
        if person in ("2fs", "3p", "2p"):
            sfx = "i" if person == "2fs" else "u"
            body = P(pp_) + iv_v + Pp(sfx)
            sps = []
            for s in spi_v:
                base_sp = (pre_sp[person] if not (vstart and person == "1s") else "ا") + s
                if vstart and person != "1s":
                    base_sp = pre_sp[person] + s
                if sfx == "i":
                    sps.append(base_sp + "ي")
                else:
                    sps += [base_sp + "وا", base_sp + "و"]
            return Form(sps, body, "impf." + person, person)
        body = P(pp_) + iv
        subj = "2ms/3fs" if person == "3fs" else person
        if vstart and person == "1s":
            body = P("?") + iv               # ?a:kul
        sps = []
        for s in spi:
            if vstart and person == "1s":
                sps += ["آ" + s[1:], s]          # آكل, اكل
            else:
                sps.append(pre_sp[person] + s)
            if defective == "a" and person in ("3ms", "1s", "1p") and s.endswith("ى"):
                sps.append(sps[-1][:-1] + "ي")
        if person == "1s" and not vstart:
            # the 1sg is written with أ and as often with a bare ا (عايز اعرف);
            # the bare spelling of a Form I verb is also its imperative, and
            # the reviewed gold reads it as the 1sg (اعرف aARaf, اقدر a?daR)
            sps += ["ا" + x[1:] for x in sps if x[:1] == "أ" and not ("ا" + x[1:]).startswith("ال")]
        return Form(list(dict.fromkeys(sps)), body, "impf." + person, subj)

    persons = ("3ms", "3fs", "1s", "1p", "2fs", "2p", "3p")
    if vb.cls == "IX":
        persons = tuple(p_ for p_ in persons if p_ != "1s")   # أحمر is the colour
    for person in persons:
        base = impf(person)
        if person == "3fs":
            base.feat = "impf.2ms/3fs"
        F.append(base)
        # b- and ha- prefixes
        for pre, tag in (("b", "b"), ("h", "ha")):
            f2 = prefixed(base, pre, person, hollow, vstart)
            F.append(f2)
            if pre == "b":
                n = add_neg(f2)
                if n:
                    F.append(n)
            if person == "1s" and pre == "h":
                pass
            if mid:
                for o in OBJ:
                    if not obj_ok(person if person != "3fs" else "3fs", o):
                        continue
                    fo = add_obj(f2, o)
                    F.append(fo)
                    if rich and pre == "b":
                        n = add_neg(fo)
                        if n:
                            F.append(n)
                    if True:
                        fd = add_obj(f2, o, dative=True)
                        F.append(fd)
                        if rich and pre == "b":
                            n = add_neg(fd)
                            if n:
                                F.append(n)
        # plain imperfect: negation (matiktibS = don't write!), objects
        if person != "1s":
            n = add_neg(base)
            if n:
                F.append(n)
        elif base.ph.t[:2] == ["?", "a"]:
            # ma + aARaf + S -> maARafS "I don't know": written like the 3ms
            # perfect negation; preferred with the lemma flag neg1s
            body = Ph(base.ph.t[1:])
            sh = body.end()
            body = body + Pp("iS" if sh == "CC" else "S")
            sps = [m + x[1:] + "ش" for x in base.sp for m in ("م", "ما")]
            F.append(Form(list(dict.fromkeys(sps)), P("m") + body,
                          "impf.1s+neg" + ("!" if "neg1s" in vb.flags else ""), "1s"))
        if mid:
            for o in OBJ:
                if not obj_ok(person, o):
                    continue
                fo = add_obj(base, o)
                F.append(fo)
                F.append(add_obj(base, o, dative=True))
                if rich:
                    if person != "1s":
                        for x in (fo, add_obj(base, o, dative=True)):
                            n = add_neg(x)
                            if n:
                                F.append(n)

    # ---- imperative
    if not getattr(vb, "no_imp", False):
        if vb.imp_pre:
            ims, imsp = P(vb.imp_pre[0]), [vb.imp_pre[1]]
            ims_v = ims
            imsp_v = imsp
        elif not isv(iv.t[0]) and not isv(iv.t[1]):       # CC-initial: prothesis
            vowel = "u" if (iv.t[2] == "u" or iv.t[2] == "u:") else "i"
            ims = P("?" + vowel) + iv
            ims_v = P("?" + vowel) + iv_v
            imsp = ["ا" + s for s in spi]
            imsp_v = ["ا" + s for s in spi_v]
        else:
            ims, ims_v, imsp, imsp_v = iv, iv_v, spi, spi_v
        imps = [Form(imsp, ims, "imp.ms", "2ms"),
                Form([s + "ي" for s in imsp_v], ims_v + Pp("i"), "imp.fs", "2fs"),
                Form([s + e for s in imsp_v for e in (("وا", "و") if len(s) > 2 else ("وا",))],
                     ims_v + Pp("u"), "imp.p", "2p")]
        for f in imps:
            # kul/kuli: the bare كل is kull, كلي kulli; their clitic forms
            # (كلها, خدلك xudlak, خديهولي) are the imperative
            if not (vb.cls == "Ia" and vb.lemma == "أكل" and f.feat in ("imp.ms", "imp.fs")):
                F.append(f)
            if mid:
                for o in OBJ:
                    if not obj_ok(f.subj, o):
                        # the reflexive dative of the addressee: خدلك xudlak,
                        # شوفيلك, اقعدلك ʔuʔʕudlak
                        if o == f.subj or (f.subj == "2p" and o == "2p"):
                            F.append(add_obj(f, o, dative=True))
                        continue
                    F.append(add_obj(f, o))
                    F.append(add_obj(f, o, dative=True))
                # object + dative chains (هاتهولي, جيبيهالي, ابعتهملي)
                for o in ("3ms", "3fs", "3p"):
                    for d in OBJ:
                        if d[0] == "3" or (d != f.subj and not obj_ok(f.subj, d)):
                            continue
                        F.append(add_chain(f, o, d))

    # ---- participles
    for kind, part in (("ap", vb.ap), ("pp", vb.pp)):
        if not part or ("no" + kind) in vb.flags or (kind == "pp" and "intr" in vb.flags):
            continue
        if kind == "ap" and getattr(vb, "ap_default", False) and participle_known(part[1]):
            # a default (unflagged) participle whose spelling the dictionary
            # or the gold already reads -- محقق muħaʔʔiʔ, محكمة maħkama,
            # مهندس muhandis -- keeps that reading for all its forms
            continue
        F.extend(participle_forms(part[0], part[1], kind, mid and kind == "ap",
                                  hollow_ap=(kind == "ap" and vb.cls == "Ih")))
        if kind == "ap" and vb.cls in ("II", "V", "Q", "Qt"):
            # the other participle (agent mitargim vs passive mitargam, مسخن,
            # مكيف): never the voice's reading, but listed in ambiguous.tsv so
            # the front end can choose it from the sentence
            t = P(part[0]).t
            vi = max(i for i, x in enumerate(t) if isv(x))
            other = {"i": "a", "a": "i"}.get(t[vi])
            if other:
                t2 = list(t)
                t2[vi] = other
                for f2 in participle_forms("".join(t2), part[1], "pp" if other == "a" else "ap", False):
                    if f2 is not None:
                        f2.amb_only = True
                        F.append(f2)
    out = []
    for f in F:
        if f is None:
            continue
        out.append(f)
        if f.feat.split(".")[0] in ("perf", "impf", "imp"):
            # a finite form is never a noun: $only keeps it from being found
            # under the article or a preposition (الحب is ilHubb, not the
            # verb), and the conjunction form is emitted instead
            f.only = True
            clit = "+obj." in f.feat or "+dat." in f.feat
            # و + clitic forms: the narrative perfect of the frequent verbs
            # (وقالي, وشفتها); the rest falls back to the rules
            if not clit or (tier <= 1 and f.feat.startswith("perf")):
                w = wa_form(f)
                if w is not None:
                    out.append(w)
    return out


def _drop1(ph):
    r = Ph()
    r.t, r.p = ph.t[1:], ph.p[1:]
    return r


def wa_form(f):
    """the conjunction و on a bare form: wi+katab, w+itkallim (gen_lists
    composes the ?i/?u rows itself)"""
    t = f.ph.t
    if t[:2] in (["?", "i"], ["?", "u"]):
        return None
    host = f.ph.copy()
    # the reviewed gold keeps the host's first vowel after wi- (wimiSi,
    # winiSu:f, wifid[il): no syncope across the conjunction
    for i, x in enumerate(host.t):
        if isv(x):
            host.p[i] = True
            break
    ph = P(CONJ_WAW) + host
    sps = [x for x in f.sp if not (f.feat == "impf.1s" and x[:1] == "ا")]
    out = Form(["و" + x for x in sps], ph, "wa+" + f.feat, f.subj, shadow=f.shadow)
    out.only = True
    out.host = f.ph
    return out


def prefixed(base, pre, person, hollow, vstart):
    """b-/ha- + an imperfect form."""
    t = base.ph
    if pre == "b":
        if person == "1s":
            ph = P("b") + _drop1(t) if t.t[:1] == ["?"] else P("b") + t
            sps = list(dict.fromkeys("ب" + ("ا" + s[1:] if s[:1] == "آ" else s[1:]) for s in base.sp))
        else:
            ph = Pp("bi") + t
            sps = ["ب" + s for s in base.sp]
    else:
        if person == "1s":
            ph = P("h") + _drop1(t) if t.t[:1] == ["?"] else P("h") + t
            sps = list(dict.fromkeys("ه" + ("ا" + s[1:] if s[:1] == "آ" else s[1:]) for s in base.sp))
        else:
            ph = P("ha") + t
            sps = ["ه" + s for s in base.sp]
    # the i of bi- never syncopates (mabitSufS, not mabtSufS); ti/ji/ni do
    f = Form(sps, ph, base.feat.replace("impf.", "impf." + ("b." if pre == "b" else "ha.")), base.subj)
    f.ph = contract(f.ph, pre, hollow)
    return f


def contract(ph, pre, hollow):
    """bi+ji+CV... : after syncope the j stands between i and C. Drop it for
    the hollow stems (bi?u:l), or everywhere with BI_CONTRACT."""
    t = phonology(ph).t
    if pre == "b" and len(t) > 3 and t[0] == "b" and t[1] == "i" and t[2] == "j" and not isv(t[3]):
        if hollow:
            r = Ph(ph.t[:2] + ph.t[4:])
            r.p = ph.p[:2] + ph.p[4:]
            return r
    if (pre == "b" and BI_CONTRACT and ph.t[:4] == ["b", "i", "j", "i"]
            and len(ph.t) > 5 and not isv(ph.t[4]) and not isv(ph.t[5])):
        r = Ph(ph.t[:2] + ph.t[4:])
        r.p = ph.p[:2] + ph.p[4:]
        return r
    return ph


def participle_forms(ph, sp, kind, with_obj, hollow_ap=False):
    """m / f / pl of a participle, and (active, frequent verbs) its object
    forms: m ka:tib+ak katbak, f katba+ak katba:k, pl katbi:n+ak katbi:nak."""
    out = []
    m = P(ph)
    defect = ph.endswith("i") and not ph.endswith("ii")
    if defect:
        stem = m.t[:-1]
        if kind == "ap" and not ph.startswith("mi"):
            fem = Ph(stem + ["j", "a"])            # ma:Si -> maSja
            pl = Ph(stem + ["j", "i:", "n"])
        else:
            fem = Ph(stem + ["i", "j", "j", "a"])  # mistanni -> mistannijja
            pl = Ph(stem + ["i", "j", "j", "i:", "n"])
        fsp = sp + "ة"
        plsp = [sp + "ين"]
    else:
        fem = m + Pp("a")
        pl = m + Pp("i:n")
        fsp = sp + "ة"
        plsp = [sp + "ين"]
    fsps = [fsp]
    if kind == "ap" and len(sp) == 4 and sp[1] == "ا" and sp[2] == sp[3]:
        fsps.append(sp[:3] + "ة")          # حاطة beside حاططة
        plsp.append(sp[:3] + "ين")
    if kind == "ap" and len(m.t) == 5 and m.t[1] == "a:" and m.t[2] == "j" and m.t[3] == "i":
        hollow_ap = True                   # Sa:jif, Aa:jiz
    out.append(Form(sp, m, kind + ".m"))
    out.append(Form(fsps, fem, kind + ".f"))
    out.append(Form(plsp, pl, kind + ".p"))
    if with_obj:
        for o in OBJ:
            # m + ه is the undotted feminine (كاتبه katba): not generated
            if o != "3ms":
                if hollow_ap and o in ("3fs", "1p", "2p", "3p", "1s"):
                    # Sa:jif+ha -> Sajfaha (glide participles elide before C)
                    hs = Ph(m.t[:-2] + m.t[-1:])
                    suf = OBJ_PH["CC"][o]
                    out.append(Form([join_sp(sp, OBJ_SP[o])], hs + Pp(suf), kind + ".m+obj." + o))
                else:
                    out.append(add_obj(Form(sp, m, kind + ".m"), o))
            ff = Form([fsp[:-1] + "ا"], fem, kind + ".f")
            ff.ph = fem.lengthen_final() if False else fem
            fo = add_obj(Form([fsp[:-1] + "ا"], fem, kind + ".f"), o)
            if fo is not None:
                fo.sp = [s.replace("اا", "ا") for s in fo.sp]
                out.append(fo)
            if o != "1s":
                out.append(add_obj(Form(plsp, pl, kind + ".p"), o))
    return out


# ---------------------------------------------------------------- adjectives, nouns
def lemma_ph(ph):
    """a lemma row's phonemes: every vowel but the last is protected from
    syncope (Aa:t[ifi stays, ka:tib+a still gives katba)"""
    r = P(ph)
    vs = [i for i, x in enumerate(r.t) if isv(x)]
    for i in vs[:-1]:
        r.p[i] = True
    return r


def rawform(sp, ph, feat):
    f = Form(sp, P(ph), feat)
    f.raw = True
    return f


def adjective_forms(row):
    sp, ph, plural, fem, kind = row["word"], row["ph"], row["pl"], row["fem"], row["kind"]
    out = []
    m = lemma_ph(ph)
    if kind == "ap":
        return participle_forms(ph, sp, "ap", row["tier"] <= 2)
    out.append(rawform(sp, ph, "adj.m"))
    if fem != "-":
        if fem:
            fsp, fph = fem.split(":", 1)
            out.append(rawform(fsp, fph, "adj.f"))
        elif ph.endswith("i") and sp.endswith("ي"):          # nisba
            out.append(Form(sp + "ة", Ph(m.t + ["j", "j", "a"]), "adj.f"))
        else:
            out.append(Form(sp + "ة", m + Pp("a"), "adj.f"))
    if (ph.endswith("i") and sp.endswith("ي") and len(sp) >= 4
            and not msa_reads().get(sp + "ا", "an").endswith(("a", "i:a:"))
            and sp + "ا" not in gold_keys() and sp + "ا" not in words_reads()):
        # (not where the dictionary has a -ja word of these letters: كوريا
        # kuːrja is the country, not كوري + -ijjan. ar_listx writes the
        # -ia names with two long vowels -- ليبيا li:bi:a:, ماليزيا
        # ma:li:zi:a:, كوميديا ku:mi:di:a:, جغرافيا -- and the bare "a" test
        # missed every one of them, so the country took the nisba adverb's
        # tanween: ليبيا libijjan, الكوميديا ilkumidijjan)
        # the nisba adverb, written with or without its tanween: رسميا,
        # رسمياً rasmijjan, نسبيا nisbijjan, يوميا jawmijjan
        out.append(Form([sp + "ا", sp + "\u064b\u0627", sp + "\u0627\u064b"],
                        Ph(m.t + ["j", "j", "a", "n"]), "adv"))
    for p in (plural or "").split(","):
        p = p.strip()
        if not p or p == "-":
            continue
        if p == "+":
            if ph.endswith("i") and sp.endswith("ي"):
                out.append(Form(sp + "ين", Ph(m.t + ["j", "j", "i:", "n"]), "adj.p"))
            else:
                out.append(Form(sp + "ين", m + Pp("i:n"), "adj.p"))
        elif p == "+a:t":
            out.append(Form(sp + "ات", m + Pp("a:t"), "adj.p"))
        else:
            psp, pph = p.split(":", 1)
            out.append(rawform(psp, pph, "adj.p"))
    return out


POSS = ("1s", "2ms", "2fs", "3ms", "3fs", "1p", "2p", "3p")


def noun_forms(row):
    """pronoun suffixes on a noun. ة nouns go through -it- (madrasa ->
    madrasti, madrastak, madrasitha); a vowel-final noun lengthens (?abu ->
    ?abu:ja, ?abu:k); 1s is -i after a consonant, -ja after a vowel."""
    sp, ph = row["word"], row["ph"]
    # an auto noun (lexicon/auto_nouns.tsv) has its base read by the voice
    # already; only its pronoun forms are generated
    out = [] if "auto" in row["flags"] else [rawform(sp, ph, "noun")]
    if "force" in row["flags"] and out:
        out[0].feat = "noun!"      # the row's base beats the MSA dictionary's reading
    hosts = []
    if sp.endswith("ة"):
        stem = lemma_ph(ph[:-1] if ph.endswith("a") else ph) + Ph("it")
        hosts.append((stem, sp[:-1] + "ت", "noun"))
    else:
        hosts.append((lemma_ph(ph), sp, "noun"))
    for extra in (row.get("pl") or "").split(","):
        extra = extra.strip()
        if extra and ":" in extra:
            psp, pph = extra.split(":", 1)
            out.append(rawform(psp, pph, "noun.pl"))
            if psp.endswith("ة"):
                hosts.append((lemma_ph(pph[:-1]) + Ph("it"), psp[:-1] + "ت", "noun.pl"))
            else:
                hosts.append((lemma_ph(pph), psp, "noun.pl"))
    for host, hsp, feat in hosts:
        f = Form(hsp, host, feat)
        du = hsp + "ين"
        wr = words_reads()
        if feat == "noun" and sp.endswith("ة") and not (
                du in wr or du[:1] in "وفبلك" and du[1:] in wr
                or re.sub("^(?:[وفبك]?ال|لل)", "", du) in wr) and not (
                "auto" in row["flags"] and not (row.get("gloss") or "").isdigit() or
                "auto" in row["flags"] and int(row["gloss"]) < 2):
            # the dual -te:n goes through the -it- like a vowel-initial suffix
            # (Sant[a -> Sant[ite:n, sa:Aa -> saAte:n, madrasa -> madraste:n),
            # not the plural -ti:n the rules give (شنطتين Sanattiːn). Not a
            # spelling that is (a proclitic / ال +) a hand row (بستين bi +
            # sitti:n, الميتين: ميتين mite:n "200"),
            # nor for a corpus-rare auto noun (تلة -> تلتين is "two thirds")
            out.append(Form(du, host + Pp("e:n"), "noun.du"))
        for o in POSS:
            shape = host.end()
            if o == "1s":
                if shape == "V" and host.t[-1] == "i":
                    continue                       # kursi: كرسيا is not written
                if shape == "V":
                    out.append(Form(join_sp(hsp, "يا"), host.lengthen_final() + Pp("ja"), feat + "+poss.1s"))
                else:
                    out.append(Form(hsp + "ي", host + Pp("i"), feat + "+poss.1s"))
                continue
            fo = add_obj(f, o)
            fo.feat = fo.feat.replace("obj.", "poss.")
            out.append(fo)
    return out


# ---------------------------------------------------------------- sources
def _rows(name):
    path = LEX / name
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        line = re.sub(r"\s+#.*$", "", line)
        out.append((n, [c.strip() for c in line.split("\t")]))
    return out


def load_verbs():
    out = []
    for n, c in _rows("verbs.tsv"):
        c += [""] * (6 - len(c))
        lemma, cls, vow, tier, flags, gloss = c[:6]
        fl = set(f for f in flags.split(",") if f) if flags and flags != "-" else set()
        subst = {}
        for f in list(fl):
            if "=" in f:
                a, b = f.split("=")
                subst[a] = b
                fl.discard(f)
        out.append({"lemma": lemma, "cls": cls, "vow": vow if vow != "-" else "",
                    "tier": int(tier) if tier.isdigit() else 0, "flags": fl, "gloss": gloss,
                    "subst": subst, "line": n})
    return out


def load_adjectives():
    out = []
    for n, c in _rows("adjectives.tsv"):
        c += [""] * (7 - len(c))
        word, ph, pl, fem, kind, tier, gloss = c[:7]
        kinds = kind.split(",") if kind else ["adj"]
        out.append({"word": word, "ph": ph, "pl": pl, "fem": fem if fem != "" else "",
                    "kind": kinds[0], "flags": set(kinds[1:]), "tier": int(tier or 3),
                    "gloss": gloss, "line": n})
    return out


def load_nouns():
    out = []
    for n, c in _rows("nouns.tsv") + _rows("auto_nouns.tsv"):
        c += [""] * (5 - len(c))
        word, ph, pl, flags, gloss = c[:5]
        out.append({"word": word, "ph": ph, "pl": pl if pl != "-" else "",
                    "flags": set(f for f in flags.split(",") if f and f != "-"),
                    "gloss": gloss, "line": n})
    return out


# feature priority: which reading a shared spelling gets (lower wins)
def priority(feat, passive_3fs=False):
    if feat.startswith("wa+"):
        feat = feat[3:]
    if feat.endswith("+neg!"):
        return -0.5
    base = feat.split("+")[0]
    pri = {
        "perf.3ms": 0, "perf.1s": 1, "perf.3p": 1, "perf.1p": 1, "perf.3fs": 2,
        "perf.2p": 2, "perf.2fs": 2, "imp.ms": 4, "imp.fs": 3, "imp.p": 4,
        "adj.m": 0, "adj.f": 0, "adj.p": 0, "noun": 0, "noun.pl": 1, "noun.du": 1.2,
        "ap.m": 1, "ap.f": 1, "ap.p": 1, "pp.m": 1, "pp.f": 1, "pp.p": 1,
    }.get(base, 1.5 if base.startswith("impf") else 2)
    if passive_3fs:
        # the passive / Form VII yields to an active form of the same
        # spelling (متكتبش is "don't write", not "wasn't written"). Its bare
        # -t perfect reads the 1s/2ms -t like every other perfect (A12, the
        # reviewed gold: اتقتلت itʔatalt, اتصدمت itsˤɑdɑmt); the front end
        # picks the 3fs -it from context.
        pri = pri + 2
    if "+" in feat:
        pri += 0.3
        # noun + possessive yields to a verb perfect of the same letters
        # (فضلنا fid[ilna "we stayed", فكرتك fakkaRtak) but beats imperatives
        if base in ("noun", "noun.pl"):
            pri = 1.4
        # 1sg subject + 3ms object (katabtu) is commoner than 3fs + 3ms
        if base == "perf.3fs":
            pri += 0.3
        # 3ms + 1p object is spelled like the 1p subject (فضلنا): the
        # subject reading is the commoner one when the two differ
        if base == "perf.3ms" and feat.endswith("obj.1p"):
            pri = 1.2
    if feat.endswith("+neg"):
        pri += 0.1
    if re.search(r"\+(?:obj|dat|poss)\.2fs(?:\+|$)", feat):
        # ـك is -ak and -ik alike: the 2ms reading is the voice's (the front
        # end makes it -ik from a cue), so the 2fs twin of the same form never
        # wins a tie (شافتك ʃafitak, not ʃafitik)
        pri += 0.05
    return pri


_CACHE = {}
TRACE = set((os.environ.get("ARZ_TRACE") or "").split(","))   # print every candidate of these spellings

# Automatic tier (blank tier column): the corpus tokens of a lemma's base
# forms, counted over gold/corpus_types.tsv. Clitic forms are generated for
# the frequent lemmas only, which is where they occur.
TIER1, TIER2 = 150, 15


def corpus_counts():
    if "cc" not in _CACHE:
        cc = {}
        f = HERE / "gold" / "corpus_types.tsv"
        for l in f.read_text(encoding="utf-8").split("\n"):
            if "\t" in l and not l.startswith("#"):
                w, c = l.split("\t")[:2]
                cc[w] = int(c)
        _CACHE["cc"] = cc
    return _CACHE["cc"]


def auto_tier(forms):
    cc = corpus_counts()
    n = sum(cc.get(s, 0) for f in forms if f is not None for s in set(f.sp))
    # tier 2 is the floor: the object forms of a rare verb are exactly the
    # rare / unseen words the rules get wrong (رتبتك ratabtak, نضفني)
    return 1 if n >= TIER1 else 2


def words_keys():
    """keys of lexicon/words.tsv (the hand rows, which win)"""
    if "wk" not in _CACHE:
        keys = set()
        for l in (HERE / "lexicon" / "words.tsv").read_text(encoding="utf-8").split("\n"):
            if l.startswith("#") and not l.startswith("#\t"):
                continue
            k = l.split("\t")[0].strip()
            if k and "\t" in l:
                keys.add(k)
        _CACHE["wk"] = keys
    return _CACHE["wk"]


# flag "noun": the lemma's 3ms spelling is a common noun or particle (غير
# Ge:R, صوت s[o:t, سبب sabab), so the forms that read like noun + suffix or
# bi + noun are not generated: the bare 3ms with its clitics, the imperative
# ms, and the b- 1sg (بسبب bisabab).
NOUNISH = ("perf.3ms", "perf.1p", "imp.ms", "impf.b.1s", "impf.1s")
# the letters of a lemma whose second one carries the shadda (Form II
# كلم -> كلّم, Form V اتكلم -> اتكلّم, geminate حب -> حبّ)
_base = lambda L: L[:-1] if L[-1:] in "ىيا" else L
GEM_CORE = {"II": lambda L: L, "IId": lambda L: _base(L)[:2], "V": lambda L: L[2:],
            "Vd": lambda L: _base(L)[2:4], "Ig": lambda L: L}
FORM2 = ("II", "IId", "III", "IIId", "Q")
# a verb form that lost to a noun / the dictionary is still a candidate with
# priority SHADOW+: never the voice's reading, but listed in ambiguous.tsv
SHADOW = 100
SHADOW_WHY = ("weak form, MSA entry", "short / ال-shaped, dictionary word", "noun + possessive",
              "suppressed (dispute / lemma ! flag / NEVER)")

# gen_lists.MASDAR_KEEP: Form V nouns that the voice reads as nouns (تطور
# tat[awwuR, not tit[awwaR); and the frequent ones the reviewed gold reads so
NEVER = {"تخصص", "تصرف", "تطور", "تقدم", "تحكم", "تغير", "تجمع", "تفوق", "تنوع",
         "تحول", "تعصب", "تشدد", "تفكك", "تجربه", "توقع", "توقعات", "تواصل"}


def disputes():
    f = HERE / "gold" / "paradigm_disputes.tsv"
    out = {}
    if f.exists():
        for l in f.read_text(encoding="utf-8").split("\n"):
            if l and not l.startswith("#") and not l.startswith("word\t") and "\t" in l:
                p = l.split("\t")
                out[p[0]] = p[1:]
    return out


POSS_SP = ("ي", "ك", "كي", "ه", "ها", "نا", "كم", "هم")


NOUN_MIN = 5      # corpus tokens that make an MSA-dictionary noun a real competitor


def lemma_words():
    """the noun / adjective lemma spellings of nouns.tsv and adjectives.tsv"""
    if "lw" not in _CACHE:
        _CACHE["lw"] = ({r["word"] for r in load_nouns() if "auto" not in r["flags"]}
                        | {r["word"] for r in load_adjectives()})
    return _CACHE["lw"]


def auto_words():
    if "aw" not in _CACHE:
        _CACHE["aw"] = {r["word"] for r in load_nouns() if "auto" in r["flags"]}
    return _CACHE["aw"]


def real_noun(n, msa, wk):
    """n is a noun the voice should read before a verb form of the same
    letters: a hand row, a paradigm noun/adjective, or an MSA-dictionary word
    that the corpus actually uses (NOUN_MIN tokens, ة and ه spellings together).
    The MSA dictionary alone is not enough: it holds the rare noun علمة and the
    verb كلم itself, and those were hiding علمتي ʕallimti and كلمي kallimi."""
    if n in wk or n in lemma_words():
        return True
    if n.endswith("ة") and words_reads().get(n[:-1] + "ه", "").endswith("a"):
        return True       # the undotted hand row of a feminine noun
    if n in msa or (n.endswith("ة") and n[:-1] + "ه" in msa):
        cc = corpus_counts()
        tw = n[:-1] + "ه" if n.endswith("ة") else n
        return cc.get(n, 0) + (cc.get(tw, 0) if tw != n else 0) >= NOUN_MIN
    return False


def msa_reads():
    if "msar" not in _CACHE:
        out = {}
        for name in ("ar_list", "ar_listx"):
            f = HERE.parent / "dictsource" / name
            for l in f.read_text(encoding="utf-8").split("\n"):
                l = l.strip()
                if l and not l.startswith("//"):
                    p = l.split()
                    if len(p) > 1:
                        out.setdefault(p[0], p[1])
        _CACHE["msar"] = out
    return _CACHE["msar"]


def gold_keys():
    """the spellings gold/corpus_top.tsv reads (its frequent words keep the
    reading the reviewed gold gives them)"""
    if "gk" not in _CACHE:
        out = set()
        for l in (HERE / "gold" / "corpus_top.tsv").read_text(encoding="utf-8").split("\n"):
            if l and not l.startswith("#") and "\t" in l:
                out.add(l.split("\t")[0])
        _CACHE["gk"] = out
    return _CACHE["gk"]


def words_reads():
    """lexicon/words.tsv: key -> reading"""
    if "wr" not in _CACHE:
        out = {}
        for l in (HERE / "lexicon" / "words.tsv").read_text(encoding="utf-8").split("\n"):
            if l.startswith("#") and not l.startswith("#\t"):
                continue
            c = l.split("\t")
            if len(c) >= 2 and c[0].strip():
                out[c[0].strip()] = c[1].strip()
        _CACHE["wr"] = out
    return _CACHE["wr"]


def msa_is_form2(s):
    """the hand row or MSA entry of s is the Form II verb itself (its middle
    radical doubled: جهز dZah:az, رتب Rat:ab, كلم kallim), not a noun"""
    r = words_reads().get(s) or msa_reads().get(s, "")
    return ":" in r.replace("a:", "").replace("i:", "").replace("u:", "") or bool(
        re.search(r"(s\[|dH|t\[|z\[|gH|dZ|[bcdfghjklmnpqrstvwxzAHRSXZDTQ?])\1", r.replace("'", "")))


def skeleton(ph):
    """the consonants of a mnemonic reading, geminates doubled (MSA and arz
    mnemonics folded together): Sad: and Sadd -> S d d, fikR -> f k R"""
    if not isinstance(ph, str):
        ph = "".join(ph)
    ph = ph.replace("'", "").replace(",", "").replace("-", "").replace(" $only", "")
    for a, b in (("dZ", "g"), ("Q", "gH"), ("q", "?"), ("T", "s"), ("D", "z"), ("Z", "z[")):
        ph = ph.replace(a, b)
    out = []
    i = 0
    while i < len(ph):
        two = ph[i:i + 2]
        if two in ("s[", "dH", "t[", "z[", "gH"):
            out.append(two); i += 2; continue
        c = ph[i]
        if c == ":" and out and out[-1] != "V":
            out.append(out[-1])
        elif c in "aeiou.:":
            if not out or out[-1] != "V":
                pass
        else:
            out.append(c)
        i += 1
    return tuple(x for x in out if x != "V")


def noun_poss(s, core, msa, wk, t_final=False, shadow=False, cls=None, stem=None):
    """an imperative fs that is noun + 1sg -i (شكلي Sakli), or a 3fs perfect
    + object that is a ة noun + possessive (صحتك s[iHHitak): the noun wins"""
    base = core.split("+")[0]
    clit = "+obj." in core or "+dat." in core
    isn = lambda n: real_noun(n, msa, wk)
    # ضربه is the undotted ضربة Dar[ba before Dar[abu "he hit him"
    if base == "perf.3ms" and core.endswith("obj.3ms") and s.endswith("ه") and isn(s[:-1] + "ة"):
        return True
    # صورتي is s[u:Ruti "my picture" before s[awwaRti "you (f) photographed"
    if base == "perf.2fs" and not clit and s.endswith("تي") and isn(s[:-2] + "ة"):
        return True
    if base == "imp.fs" and not clit and s.endswith("ي"):
        n = s[:-1]
        if n[:1] == "ا" and n not in lemma_words():
            return False       # اكتبي, اتكلمي: a prothetic ا is no noun
        if cls in FORM2 and msa_is_form2(n):
            return False
        if stem is not None:
            other = words_reads().get(n) or msa_reads().get(n)
            if other and skeleton(other) == skeleton(stem):
                return False   # شدي: the entry of شد is the verb itself (Sadd)
            if cls in FORM2 and n in wk and len(n) == 3 and re.fullmatch(
                    r"[^aeiou]+[aeiou][.:]*[^aeiou]+[aeiou][.:]*[^aeiou]+", words_reads()[n].replace("'", "")):
                return False   # خلصي xallas[i: the hand row خلص is the verb xilis[, not a noun
        return isn(n)
    # the 1sg (and the 2fs written without ي) only where the stem itself ends
    # in ت: صوتك s[o:tak, but عملته is Aamaltu, not عملة + -u
    if (base == "perf.3fs" or (base in ("perf.1s", "perf.2fs") and (t_final or shadow))) and clit:
        for suf in POSS_SP:
            if s.endswith(suf) and s[:-len(suf)].endswith("ت"):
                n = s[:-len(suf)][:-1] + "ة"
                if isn(n):
                    return True
    return False


def msa_keys():
    """keys of dictsource/ar_list and ar_listx: the MSA dictionary, mostly
    citation forms (nouns, particles, 3ms verbs)"""
    if "msa" not in _CACHE:
        keys = set()
        for name in ("ar_list", "ar_listx"):
            f = HERE.parent / "dictsource" / name
            for l in f.read_text(encoding="utf-8").split("\n"):
                l = l.strip()
                if l and not l.startswith("//"):
                    keys.add(l.split()[0])
        _CACHE["msa"] = keys
    return _CACHE["msa"]


# A form whose spelling the MSA dictionary already holds is emitted only when
# its shape cannot be a noun: a bare 3ms perfect (فكر fikr, سجن sign, كسر
# kasr), an imperative (دوري do:ri), a 1sg imperfect (أحسن ?aHsan, أهم,
# أقل), b+1sg (بعد baAd, بعض, بدل), a participle (عادة Aa:da) or a short
# perfect (بنت bint) yields to the entry that is there.
DERIVED = {"IV", "V", "Vd", "VI", "VII", "It", "Ith", "Itd", "VIII", "VIIIh", "VIIId",
           "VIIIg", "IX", "X", "Xh", "Xd", "Xg", "Qt"}


def strong(feat, cls=None):
    base = feat.split("+")[0] if not feat.startswith("wa+") else feat[3:].split("+")[0]
    if cls in DERIVED and base == "perf.3ms":
        return True          # اعترف iAtaRaf: not a noun shape
    if "+neg" in feat:
        return True
    if base.startswith(("impf.b.", "impf.ha.")) and not base.endswith(".1s"):
        return True
    if base in ("perf.3p", "perf.2p", "perf.2fs", "impf.2fs", "impf.2p", "impf.3p",
                "impf.3ms", "impf.2ms/3fs", "impf.1p"):
        return True
    if "+" in feat and base.startswith(("perf.", "impf.")) and base not in ("perf.3ms", "impf.b.1s"):
        return True
    return False


def exception_letters():
    """{letter: (lemma set, phoneme)} from qaf/theh/dhal/zah.tsv, as
    gen_lists.load_lexicons() reads them for the rules: a lemma there keeps
    its MSA consonant (قرر qaRRaR, علاقة Aala:qa, رقم Raqam) in every
    generated form, or the generated row would undo the exception list."""
    if "exc" not in _CACHE:
        import gen_lists
        lex = gen_lists.load_lexicons()
        out = {}
        for letter, (_, _, _, exc) in gen_lists.EXCEPTIONS.items():
            if letter == "ظ":
                continue      # zah.tsv's ظهر is the noun dˤahr; the verb is zˤahar
            words = lex[letter][0]
            out[letter] = (words, exc, gen_lists.key, gen_lists.lexicon_match)
        _CACHE["exc"] = out
    return _CACHE["exc"]


def exc_subst(word):
    """{letter: phoneme} for the exception lists that hold this lemma"""
    out = {}
    for letter, (words, exc, key, match) in exception_letters().items():
        if letter in word and match(key(word), words):
            out[letter] = exc
    return out


HAMZA_SP = "ءأإئؤآ"


def apply_exc(sp, ph, subst):
    """rewrite the ? / s / z / z[ of a hand-written lemma reading that stands
    for an exception letter of its spelling (ق in qaf.tsv -> q). The letters
    are aligned in order with the phonemes they can produce; nothing changes
    when the counts do not agree."""
    if not subst:
        return ph
    t = toks(ph)
    for letter, exc in subst.items():
        dflt = LETTER[letter]
        cands = set(letter)
        if dflt == "?":
            cands |= set(HAMZA_SP)
        src = [c for c in sp if c in cands or (c == "ذ" and dflt == "z") or (c == "ز" and dflt == "z")
               or (c == "س" and dflt == "s") or (c == "ص" and False)]
        if dflt == "?" and sp[:1] == "ا" and t[:1] == ["?"]:
            src = ["ا"] + src
        idx = [i for i, x in enumerate(t) if x == dflt]
        if len(idx) != len(src):
            # geminates: one letter, two tokens
            idx2 = [i for i in idx if not (i > 0 and t[i - 1] == dflt)]
            if len(idx2) != len(src):
                continue
            idx = idx2
        for i, c in zip(idx, src):
            if c == letter:
                t[i] = exc
                if i + 1 < len(t) and t[i + 1] == dflt:
                    t[i + 1] = exc
    return "".join(t)


def generate():
    """-> (rows {sp: ph}, info {sp: [(ph, feat, lemma, pri)]}, log)"""
    if "g" in _CACHE:
        return _CACHE["g"]
    cands = collections.defaultdict(list)
    log = []
    order = 0

    def put(forms, lemma, rank, passive=False, bump=0, cls=None, nounish=False, t_final=False,
            impfirst=False, w_root=False, is_verb=False, flags=()):
        nonlocal order
        for f in forms:
            if f is None:
                continue
            if is_verb:
                vspell.update(f.sp)
                vspell.update(f.alt_sp)
            if f.amb_only:
                ph_ = phonology(f.ph, None, keep_eo=False)
                for s in f.sp:
                    if s not in suppress:
                        cands[s].append((render(ph_), f.feat, lemma, SHADOW + 1, rank, order))
                order += 1
                continue
            if f.raw and (any(x in wk for x in f.sp)
                          or (f.feat in ("adj.m", "noun") and any(x in msa for x in f.sp))):
                # (flag force in nouns.tsv: feat noun!, the row wins)
                # a base form the dictionary already holds keeps its entry;
                # a broken plural / irregular feminine of the lemma row is the
                # Cairene form (طوال tˤuwaːl, حمر ħumr, تقال tuʔaːl, فاضيين),
                # not the MSA dictionary's homograph
                continue
            ph = f.ph if f.raw else phonology(f.ph, log, keep_eo=not is_verb_feat(f.feat))
            bad = problems(ph)
            if bad:
                log.append("%s %s %s: %s" % (lemma, f.feat, render(ph), ",".join(bad)))
                continue
            if f.host is not None:
                # the conjunction does not move the stress (tools-arz/gold/
                # stress.tsv: وكتبوا wiKAtabu, not the rule's wikaTAbu)
                r = render(ph, stress_index(phonology(f.host).t) + 1)
            else:
                r = render(ph)
            r += " $only" if f.only else ""
            core = f.feat[3:] if f.feat.startswith("wa+") else f.feat
            if nounish and core.split("+")[0] in NOUNISH and "+neg" not in core:
                # not the voice's reading, but listed in ambiguous.tsv so the
                # front end can choose the verb from context (علمني ʕallimni)
                for s in f.sp:
                    if is_verb and s not in suppress and not f.feat.startswith("wa+"):
                        cands[s].append((r, f.feat, lemma, SHADOW + priority(f.feat, passive), rank, order))
                order += 1
                continue
            pri = priority(f.feat, passive) + (5 if f.shadow else 0) + bump
            if impfirst and core.startswith("imp."):
                pri -= 3
            if cls in ("V", "Vd", "VI", "It", "Ith", "Itd", "Qt") and core.startswith("perf") and "+neg" in core:
                # ma + itCaCCaC + S is written like ma + tiCCvC + S, the
                # imperfect negation of a Form I/II verb (متعرفش matiARafS
                # "don't know"), which is the commoner reading
                pri += 2
            if t_final and core.startswith("perf.1s") and "+" in core:
                pri -= 1.1        # بعتلك baAattilak "I sent you"
            weak = (f.shadow or not strong(f.feat, cls)) and f.feat.split(".")[0] in ("perf", "impf", "imp", "wa+perf", "wa+impf", "wa+imp", "ap", "pp")
            for s in f.sp:
                why = skip_reason(s, f, core, weak, is_verb, w_root, t_final, cls, lemma)
                if why:
                    if s in TRACE:
                        print("TRACE %s %s:%s %s -> skipped: %s" % (s, lemma, f.feat, r, why))
                    if is_verb and why in SHADOW_WHY and not f.feat.startswith("wa+"):
                        cands[s].append((r, f.feat, lemma, SHADOW + pri, rank, order))
                    continue
                p_ = pri
                if core.startswith("impf.1s") and s[:1] == "ا" and "bare1s" not in flags:
                    # the 1sg written with a bare ا is also the imperative
                    # (اركب, ابعت, ادفع); the reviewed gold reads the bare
                    # spelling as the imperative 853 tokens to 92 (اعرف, اقدر
                    # are lexical 1sg: the lemma flag bare1s)
                    p_ += 3
                if s in TRACE:
                    print("TRACE %s %s:%s %s pri %.2f" % (s, lemma, f.feat, r, p_))
                cands[s].append((r, f.feat, lemma, p_, rank, order))
            for s in f.alt_sp:
                if s in suppress or (is_verb and s in vsuppress):
                    continue
                # the alternative spelling (a 2fs written without its ي: شافتك,
                # حسك) yields to a noun + possessive / a dictionary word as the
                # main spelling does, or it would beat the 2ms reading that
                # was shadowed
                why = skip_reason(s, f, core, weak, is_verb, w_root, t_final, cls, lemma)
                if why:
                    if is_verb and why in SHADOW_WHY and not f.feat.startswith("wa+"):
                        cands[s].append((r, f.feat, lemma, SHADOW + pri + 5, rank, order))
                    continue
                cands[s].append((r, f.feat, lemma, pri + 5, rank, order))
            # the same form written with its shadda (فكّرت, بيكلّمني,
            # اتكلّموا): a text that marks the geminate means this verb, and
            # without a row the rules read it as a CaCCaC stem without the
            # Cairene vowels or the bi-j- prefix
            gcore = GEM_CORE.get(cls) and GEM_CORE[cls](lemma.split("#")[0])
            if (gcore and f.feat.split(".")[0] in ("perf", "impf", "imp", "ap", "pp")
                    and "+obj" not in f.feat and "+dat" not in f.feat):
                for s0 in f.sp:
                    k = s0.find(gcore)
                    if k < 0 or s0 in suppress:
                        continue
                    s = s0[:k + 2] + "\u0651" + s0[k + 2:]
                    if s in TRACE:
                        print("TRACE %s %s:%s %s pri %.2f (shadda)" % (s, lemma, f.feat, r, pri))
                    cands[s].append((r, f.feat, lemma, pri, rank, order))
            order += 1

    def skip_reason(s, f, core, weak, is_verb, w_root, t_final, cls, lemma=""):
        if s in suppress or (s[:1] == "و" and s[1:] in suppress) or s in NEVER:
            return "suppressed (dispute / lemma ! flag / NEVER)"
        if is_verb and (s in vsuppress or (s[:1] == "و" and s[1:] in vsuppress)):
            return "verb ! flag"
        if (weak and core.split(".")[0] in ("ap", "pp") and s in msa
                and not (cls in FORM2 and core.split("+")[0] in ("ap.f", "ap.p") and s.startswith("م")
                         and (s.endswith("ة") or s.endswith("ات")))   # مغسلة maɣsala, a noun of place
                and not (cls in FORM2 and core == "ap.m"
                         and msa_reads().get(s, "").lstrip("'").startswith("ma"))   # مشرب mašrab, منفذ manfaz: the MSA noun of place
                # (an MSA mu-CaCCaC entry is the participle itself: مسخن, مكيف -> mi-)
                and (s not in gold_keys() or s in PART_GOLD_CAIRENE) and "ال" + s not in gold_keys()
                and freq_with_article(s) < PART_FREQ and s not in wk):
            pass      # a rare participle form: the Cairene one (حاضرة ħadˤra, نازلة nazla)
        elif weak and (s in msa or (s[:1] == "و" and f.feat.startswith("wa+") and s[1:] in msa)):
            # a Form II / III / quadriliteral form whose MSA entry is that
            # same verb (جهز dZah:az), or a rare MSA word (نضف, شجع, صلح in
            # its noun reading): the Cairene verb is the better reading
            s0 = s[1:] if (s[:1] == "و" and f.feat.startswith("wa+") and s not in msa) else s
            # ...and a Cairene CiCiC perfect (سرق siriʔ, عطس ʕitis) of a
            # word the corpus does not use often: the MSA entry is the CaCaC
            # verb (saraqa), not a noun
            ci_perf = (cls == "I" and core == "perf.3ms" and len(f.ph.t) > 1 and f.ph.t[1] == "i"
                       and freq_with_article(s0) < PART_FREQ)
            form2_rare = (cls in FORM2 and core.split(".")[0] in ("perf", "impf", "imp")
                          and (msa_is_form2(s0) or corpus_counts().get(s0, 0) < 3))
            if not (form2_rare or ci_perf) \
                    or s0 in wk or s0 in gold_keys():
                return "weak form, MSA entry"
        lam_imp = (is_verb and lemma[:1] == "ل" and core.startswith("imp.") and s.startswith("ال")
                   and "+obj" in core)     # الحقه ʔilħaʔu "catch him" (not +dat: المحلي)
        if (len(s) <= 3 or s.startswith("ال")) and not lam_imp and f.feat.split(".")[0] in ("perf", "impf", "imp", "wa+perf", "wa+impf", "wa+imp"):
            # a three-letter verb form (نرد niRudd, تمر timuRR) or one
            # spelled like ال + noun (الحق ilHa??) yields to the
            # dictionary word of the same letters
            rest = s[2:] if s.startswith("ال") and len(s) >= 4 else s
            ci_perf3 = (cls == "I" and core == "perf.3ms" and rest == s and len(f.ph.t) > 1
                        and f.ph.t[1] == "i" and freq_with_article(s) < PART_FREQ)
            if (rest in msa or rest in wk) and not (
                    rest not in wk and s not in gold_keys() and rest == s
                    and (ci_perf3 or (cls in FORM2 and (msa_is_form2(s) or corpus_counts().get(s, 0) < 3)))):
                return "short / ال-shaped, dictionary word"
        if f.feat.startswith("wa+") and s[1:] in wk:
            return "wa + hand row"          # و + a hand row: espeak composes it
        stem = f.ph.t[:-1] if core == "imp.fs" else None
        if stem and stem[:1] == ["?"] and len(stem) > 1 and stem[1] in ("i", "u"):
            stem = stem[2:]
        if noun_poss(s, core, msa, wk, t_final, f.shadow, cls, stem):
            return "noun + possessive"
        if w_root and not f.feat.startswith("wa+") and s[:1] == "و" and (s[1:] in msa or s[1:] in wk):
            return "wa + word"          # وضحك is wi+Dihik, not the و-root verb
        return None

    # spellings whose generated reading the reviewed gold disputes: not
    # emitted until a human settles them (gold/paradigm_disputes.tsv)
    suppress = set(disputes())
    vspell = set()           # every spelling some verb form has, emitted or not
    vsuppress = set()        # a verb row's !flags block verb forms only
    msa = msa_keys()
    wk = words_keys()
    seen_rows = set()
    lemma_classes = collections.Counter(r["lemma"] for r in load_verbs())
    for row in load_verbs():
        if (row["lemma"], row["cls"]) in seen_rows:
            log.append("verbs.tsv:%d duplicate %s %s" % (row["line"], row["lemma"], row["cls"]))
        seen_rows.add((row["lemma"], row["cls"]))
        vsuppress |= {f[1:] for f in row["flags"] if f.startswith("!")}
    for row in load_adjectives() + load_nouns():
        suppress |= {f[1:] for f in row.get("flags", ()) if f.startswith("!")}
    for row in load_verbs():
        for letter, exc in exc_subst(row["lemma"]).items():
            row["subst"].setdefault(letter, exc)
        try:
            vb = Verb(row)
            if not vb.tier:
                vb.tier = 3
                vb.tier = auto_tier(verb_forms(vb))
            row["tier_used"] = vb.tier
        except ValueError as e:
            log.append("verbs.tsv:%d %s" % (row["line"], e))
            continue
        # a lemma spelling that is more than one verb (خلص I xilisˤ / II
        # xallasˤ) is labelled with its class in the features (خلص#I:impf.3ms),
        # so the front end can tell the two readings apart
        label = row["lemma"] + ("#" + row["cls"] if lemma_classes[row["lemma"]] > 1 else "")
        put(verb_forms(vb), label, vb.tier, vb.passive_3fs,
            3.1 if "minor" in vb.flags else 0, vb.cls, "noun" in vb.flags,
            vb.cls in ("I", "II", "III", "Q") and row["lemma"].endswith("ت"),
            "impfirst" in vb.flags, row["lemma"][:1] == "و", True, vb.flags)
    def exc_row(row):
        sub = exc_subst(row["word"])
        if sub:
            row["ph"] = apply_exc(row["word"], row["ph"], sub)
            pls = []
            for p in (row.get("pl") or "").split(","):
                if ":" in p:
                    psp, pph = p.strip().split(":", 1)
                    p = psp + ":" + apply_exc(psp, pph, sub)
                pls.append(p)
            row["pl"] = ",".join(pls)
            if row.get("fem") and ":" in row["fem"]:
                fsp, fph = row["fem"].split(":", 1)
                row["fem"] = fsp + ":" + apply_exc(fsp, fph, sub)
        return row

    for row in load_adjectives():
        row = exc_row(row)
        try:
            put(adjective_forms(row), row["word"], row["tier"])
        except ValueError as e:
            log.append("adjectives.tsv:%d %s" % (row["line"], e))
    for row in load_nouns():
        row = exc_row(row)
        try:
            # an auto noun's forms yield to every verb form but the imperative
            put(noun_forms(row), row["word"], 1, bump=1.5 if "auto" in row["flags"] else 0)
        except ValueError as e:
            log.append("nouns.tsv:%d %s" % (row["line"], e))

    # the Form III masdar muCaCCa (مساعدة musaʕda, مقارنة muʔarna, مطالبة
    # mutˤalba): Cairene syncopates the MSA muCaːCaCa. One noun per Form III
    # lemma, with its possessives and -aːt plural, unless nouns.tsv has it.
    have = {r["word"] for r in load_nouns() if "auto" not in r["flags"]}
    for row in load_verbs():
        L = row["lemma"]
        if row["cls"] != "III" or len(L) != 4 or "nomasdar" in row["flags"]:
            continue
        sp = "م" + L + "ة"
        if sp in have:
            continue
        try:
            sub = dict(row["subst"])
            for letter, exc in exc_subst(L).items():
                sub.setdefault(letter, exc)
            c = [sub.get(x) or LETTER[x] for x in L[0] + L[2:]]
        except KeyError:
            continue
        ph = "mu" + c[0] + "a" + c[1] + c[2] + "a"
        nrow = {"word": sp, "ph": ph, "pl": "م" + L + "ات:" + ph[:-1] + "a:t",
                "flags": {"force"} if sp not in gold_keys() else set(), "gloss": "", "line": 0}
        try:
            put(noun_forms(nrow), "masdar:" + sp, 2, bump=0.5)
        except ValueError as e:
            log.append("masdar %s %s" % (sp, e))

    # the Form V masdar taCaCCuC (تأكد taʔakkud, تحرك taħarruk, تعود): one
    # noun per Form V lemma; it yields to every verb form of the same letters
    # (تكلم is tikallim before takallum)
    for row in load_verbs():
        L = row["lemma"]
        if row["cls"] != "V" or len(L) != 5 or "nomasdar" in row["flags"]:
            continue
        sp = "ت" + L[2:]
        if sp in have or sp in gold_keys() or sp in NEVER:
            continue
        try:
            sub = dict(row["subst"])
            for letter, exc in exc_subst(L).items():
                sub.setdefault(letter, exc)
            c = [sub.get(x) or LETTER[x] for x in L[2:]]
        except KeyError:
            continue
        ph = "ta" + c[0] + "a" + c[1] + c[1] + "u" + c[2]
        nrow = {"word": sp, "ph": ph, "pl": "", "flags": set(), "gloss": "", "line": 0}
        try:
            put(noun_forms(nrow), "masdar:" + sp, 2, bump=2.0)
        except ValueError as e:
            log.append("masdar %s %s" % (sp, e))

    # the masdars of Forms II (taCCiːC: تعديل taʕdiːl, التعديلات ittaʕdilaːt),
    # VII (ʔinCiCaːC), VIII (ʔiCtiCaːC: الاختلافات ilʔixtilafaːt) and X
    # (ʔistiCCaːC), with their -aːt plurals and possessives; the rules gave
    # te-/ti- and the MSA ʔaCtaCaːC
    def masdar_of(row):
        L, cls = row["lemma"], row["cls"]
        sub = dict(row["subst"])
        for letter, exc in exc_subst(L).items():
            sub.setdefault(letter, exc)
        rad = lambda xs: [sub.get(x) or LETTER[x] for x in xs]
        if cls == "II" and len(L) == 3:
            c = rad(L)
            return "ت" + L[:2] + "ي" + L[2], "ta" + c[0] + c[1] + "i:" + c[2]
        if cls == "VII" and len(L) == 5 and L.startswith("ان"):
            c = rad(L[2:])
            return L[:4] + "ا" + L[4], "?in" + c[0] + "i" + c[1] + "a:" + c[2]
        if cls == "VIII" and len(L) == 5 and L[0] == "ا" and L[2] in "تطد":
            c = rad(L[1] + L[3:])
            inf = LETTER[L[2]]
            return L[:4] + "ا" + L[4], "?i" + c[0] + inf + "i" + c[1] + "a:" + c[2]
        if cls == "X" and len(L) == 6 and L.startswith("است"):
            c = rad(L[3:])
            return L[:5] + "ا" + L[5], "?isti" + c[0] + c[1] + "a:" + c[2]
        return None
    for row in load_verbs():
        if "nomasdar" in row["flags"]:
            continue
        try:
            m = masdar_of(row)
        except KeyError:
            m = None
        if not m:
            continue
        sp, ph = m
        if sp in have:
            continue
        # the plural is raw (no phonology): its stem vowels are given short
        pl_ph = ph.replace("i:", "i").replace("a:", "a") + "a:t"
        nrow = {"word": sp, "ph": ph, "pl": sp + "ات:" + pl_ph, "flags": set(), "gloss": "", "line": 0}
        try:
            put(noun_forms(nrow), "masdar:" + sp, 2, bump=0.5)
        except ValueError as e:
            log.append("masdar %s %s" % (sp, e))

    # a generated masdar never claims a spelling that is a verb form (تكسر
    # tikassar, not the Form V masdar takassur): it yields to every verb form,
    # emitted or not
    for sp_ in list(cands):
        if sp_ in vspell:
            kept = [c for c in cands[sp_] if not c[2].startswith("masdar:")]
            if kept:
                cands[sp_] = kept
            else:
                del cands[sp_]

    # README: an undotted feminine participle/adjective (عامله Aamla, فاكره
    # fakRa) is the reading of C+ه, ahead of a verb + 3ms object
    for s in list(cands):
        if s.endswith("ة"):
            twin = s[:-1] + "ه"
            fem = [c for c in cands[s] if c[1].split("+")[0] in ("ap.f", "pp.f", "adj.f", "noun", "noun.pl") and "+" not in c[1]]
            if fem and twin in cands and twin not in suppress:
                c = fem[0]
                cands[twin].append((c[0], c[1] + "(ه)", c[2], -1, c[4], c[5]))
    rows, info = {}, {}
    for s, cs in cands.items():
        # a lemma's tier (1 frequent, 2 the rest) weighs like a priority
        # step: a frequent verb's form beats a rare verb's form of the same
        # letters (نقوله niʔuːlu "we say it", not naʔʔuːlu "they chose for
        # him"); within one lemma the tier is constant
        cs.sort(key=functools.cmp_to_key(_cand_cmp))
        if cs[0][3] < SHADOW:
            rows[s] = cs[0][0]
        info[s] = cs
    _CACHE["g"] = (rows, info, log)
    return _CACHE["g"]


def is_verb_feat(feat):
    return feat.replace("wa+", "").split(".")[0] in ("perf", "impf", "imp", "ap", "pp")


def _cand_cmp(a, b):
    """priority, then tier, then order; between two verb forms of different
    lemmas the tier weighs like a priority step (see generate())"""
    ka, kb = a[3], b[3]
    if a[2] != b[2] and is_verb_feat(a[1]) and is_verb_feat(b[1]):
        ka, kb = ka + a[4] - 1, kb + b[4] - 1
    for x, y in ((ka, kb), (a[4], b[4]), (a[5], b[5])):
        if x != y:
            return -1 if x < y else 1
    return 0


def rows():
    return generate()[0]


def _is_2fs_k(feats_a, feats_b):
    """the two readings differ only as the 2ms/2fs of a ك suffix"""
    norm = lambda fs: {f.replace("2fs", "2ms") for f in fs}
    return any("2fs" in f for f in feats_b) and norm(feats_a) == norm(feats_b)


def ambiguous():
    """spelling -> {reading: [lemma:feature, ...]} for spellings with 2+
    readings. The systematic -ak/-ik of a ك written after a consonant (كتبك
    katabak/katabik, بيتك be:tak/be:tik) is left out: it is one rule, stated
    in the file header, not 50,000 rows."""
    rows_, info, _ = generate()
    out = {}
    voice = voice_readings([s for s, cs in info.items() if s not in rows_])
    for s, cs in info.items():
        readings = collections.OrderedDict()
        if s not in rows_:
            # only shadow verb readings: the voice's own (dictionary / rules)
            # reading comes first
            v = voice.get(s)
            if not v:
                continue
            readings[v] = ["voice:default"]
        for r, feat, lemma, *_ in cs:
            readings.setdefault(r.replace(" $only", ""), []).append("%s:%s" % (lemma, feat))
        if len(readings) < 2:
            continue
        items = list(readings.items())
        first = items[0]
        rest = [it for it in items[1:] if not _is_2fs_k(first[1], it[1])]
        if rest and not all(f.split(":", 1)[1].startswith("wa+") for _, fs in [first] + rest for f in fs):
            out[s] = collections.OrderedDict([first] + rest)
    return out


def voice_readings(words):
    """{word: the built voice's -x reading, stress marks removed} (empty
    without a build)"""
    import subprocess
    exe = HERE.parent / "build" / "src" / "espeak-ng"
    if not words or not exe.exists():
        return {}
    r = subprocess.run([str(exe), "-xq", "-v", "arz"], input="\n".join(words), capture_output=True,
                       text=True, env={"ESPEAK_DATA_PATH": str(HERE.parent / "build")})
    out = {}
    for w, x in zip(words, r.stdout.split("\n")):
        x = x.strip().replace("'", "").replace(",", "")
        if x and " " not in x:
            out[w] = x
    return out


def write_ambiguous(path=LEX / "ambiguous.tsv"):
    amb = ambiguous()
    lines = ["# GENERATED by tools-arz/paradigms.py --ambiguous -- do not edit. Every",
             "# spelling the paradigm generator can read more than one way. The first",
             "# reading of a spelling is the one the voice uses (by feature priority:",
             "# perfect 3ms > 1sg/2ms > 3fs > 2fs written without its ي, a lexical",
             "# 3fs default for the it- passive); the front end may choose another from",
             "# sentence context. Columns: spelling, reading (espeak mnemonics, no",
             "# stress), features (lemma:form, ...).",
             "# Not listed, because it is one rule: a ك written after a consonant is",
             "# 2ms -ak by default and 2fs -ik with a feminine cue (كتبك katabak /",
             "# katabik, بيتك be:tak / be:tik, -lak / -lik); كي is always 2fs. Nor the",
             "# conjunction forms: و + X is ambiguous exactly as X is (wi- + each reading).",
             "spelling\treading\tfeatures"]
    for s in sorted(amb):
        for r, feats in amb[s].items():
            lines.append("%s\t%s\t%s" % (s, r, ",".join(dict.fromkeys(feats))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(amb)


def main():
    a = sys.argv[1:]
    if a[:1] == ["--show"]:
        want = set(a[1:])
        _, info, log = generate()
        for s, cs in sorted(info.items(), key=lambda kv: kv[1][0][5]):
            for r, feat, lemma, pri, *_ in cs:
                if lemma.split("#")[0] in want:
                    mark = "" if r == cs[0][0] else "   (loses to %s %s)" % (cs[0][0], cs[0][2] + ":" + cs[0][1])
                    print("%-16s %-22s %s%s" % (s, r, feat, mark))
        return
    if a[:1] == ["--ambiguous"]:
        print("ambiguous spellings:", write_ambiguous())
        return
    if a[:1] == ["--dump"]:
        r, info, _ = generate()
        with open(a[1], "w", encoding="utf-8") as fh:
            for s in sorted(r):
                c = info[s][0]
                fh.write("%s\t%s\t%s:%s\n" % (s, r[s], c[2], c[1]))
        print(len(r), "rows ->", a[1])
        return
    r, info, log = generate()
    by = collections.Counter()
    for s, cs in info.items():
        by[cs[0][1].split("+")[0].split(".")[0]] += 1
    print("rows:", len(r), "| by form:", dict(by.most_common()))
    print("ambiguous spellings:", len(ambiguous()))
    print("lemmas: verbs %d, adjectives %d, nouns %d" % (len(load_verbs()), len(load_adjectives()), len(load_nouns())))
    cls = collections.Counter(v["cls"] for v in load_verbs())
    print("verb classes:", dict(sorted(cls.items())))
    for l in log[:60]:
        print("  LOG", l)
    if len(log) > 60:
        print("  ... %d log lines" % len(log))


if __name__ == "__main__":
    main()
