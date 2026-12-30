"""Other languages for the same throat: spelling -> sounds, offline, plain Python. One person, many tongues.

    english("I'll send you the file at 5.")   -> sounds in the voice's own alphabet (Kokoro letters: A=ay I=eye W=ow O=oh Y=oy)
    say(text, "fr")                           -> en fr es it
Dictionaries: English from misaki (Apache-2.0); French and Italian from gruut's word lists. Spanish needs none: it is written as it is said."""
import functools
import json
import re
import sys
import unicodedata
import zlib

from masri import ROOT

PACK = ROOT / "open"
V = "AIOQWYaeiouyæɑɒɐɔəɚɛɜɪʊʌᵻøœ"


@functools.lru_cache(4)
def book(lang):
    return dict(l.split("\t") for l in zlib.decompress((PACK / f"tongue_{lang}.bin").read_bytes()).decode().split("\n"))


def pack(lang, D):
    D = {k: v for k, v in D.items() if k and v and "\t" not in k and "\n" not in k}
    (PACK / f"tongue_{lang}.bin").write_bytes(zlib.compress("\n".join(f"{k}\t{D[k]}" for k in sorted(D)).encode(), 9))
    return len(D)


# ── English ──
SMALL = {"a": "ɐ", "the": "ðə", "to": "tə", "of": "əv", "and": "ænd", "an": "ən", "for": "fɔɹ", "at": "æt", "is": "ɪz", "as": "æz", "or": "ɔɹ", "i": "ˌI", "was": "wʌz", "are": "ɑɹ", "you": "ju", "your": "jʊɹ", "he": "hi", "she": "ʃi", "we": "wi", "it": "ɪt", "in": "ɪn", "on": "ˌɔn", "that": "ðæt", "from": "fɹʌm", "with": "wɪð", "have": "hæv",
         "whatsapp": "wˈʌtsˌæp", "youtube": "jˈutˌub", "facebook": "fˈAsbˌʊk", "instagram": "ˈɪnstəɡɹˌæm", "tiktok": "tˈɪktˌɑk", "google": "ɡˈuɡᵊl", "iphone": "ˈIfˌOn", "wifi": "wˈIfˌI", "wi-fi": "wˈIfˌI", "ok": "ˌOkˈA", "okay": "ˌOkˈA", "chatgpt": "ʧˈæt ʤˌipˌitˈi", "claude": "klˈɔd", "online": "ˌɔnlˈIn", "offline": "ˌɔflˈIn", "email": "ˈimˌAl", "app": "ˈæp", "selfie": "sˈɛlfi", "deadline": "dˈɛdlˌIn", "laptop": "lˈæptˌɑp", "screenshot": "skɹˈinʃˌɑt", "vs": "vˈɜɹsəs", "mr": "mˈɪstəɹ", "mrs": "mˈɪsᵻz", "dr": "dˈɑktəɹ"}
ABC = dict(zip("abcdefghijklmnopqrstuvwxyz", "ˈA bˈi sˈi dˈi ˈi ˈɛf ʤˈi ˈAʧ ˈI ʤˈA kˈA ˈɛl ˈɛm ˈɛn ˈO pˈi kjˈu ˈɑɹ ˈɛs tˈi jˈu vˈi dˈʌbᵊlju ˈɛks wˈI zˈi".split()))
ONE = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TEN = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def number(n):
    if n < 20:
        return ONE[n]
    if n < 100:
        return TEN[n // 10 - 2] + (" " + ONE[n % 10] if n % 10 else "")
    if n < 1000:
        return ONE[n // 100] + " hundred" + (" " + number(n % 100) if n % 100 else "")
    for k, w in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= k:
            return number(n // k) + f" {w}" + (" " + number(n % k) if n % k else "")


def _year(m):
    n = int(m[0])
    return number(n) if n % 1000 < 10 or n % 100 == 0 and n % 1000 == 0 else number(n // 100) + " " + ("hundred" if n % 100 == 0 else ("oh " if n % 100 < 10 else "") + number(n % 100))


def _end(s, stem):
    """plural, past and -ing said the way English says them"""
    if s == "s":
        return stem + ("ᵻz" if stem[-1] in "szʃʒʧʤ" else "s" if stem[-1] in "ptkfθ" else "z")
    if s == "ed":
        return stem + ("ᵻd" if stem[-1] in "tdɾ" else "t" if stem[-1] in "pkfθʃsʧ" else "d")
    return (stem[:-1] + "ɾ" if stem[-1] == "t" and len(stem) > 1 and stem[-2] in "AIOWYiuæɑəɛɪɹʊʌ" else stem) + {"ing": "ɪŋ", "er": "əɹ", "ly": "li"}[s]


def _en(w, deep=0):
    B = book("en")
    if w in SMALL or w in B:
        return SMALL.get(w) or B[w]
    for s, cuts in (("s", ("'s", "es", "s")), ("ed", ("ed", "d")), ("ing", ("ing",)), ("er", ("er", "r")), ("ly", ("ly",))):
        for c in cuts:
            if w.endswith(c) and len(w) - len(c) > 2:
                b = w[: -len(c)]
                for x in (b, b + "e", b[:-1] if len(b) > 3 and b[-1] == b[-2] else b, b[:-1] + "y" if b[-1] == "i" else b):
                    if x in SMALL or x in B:
                        return _end(s, SMALL.get(x) or B[x])
    if deep < 2:                                                     # two words in one: screen+shot
        for i in range(len(w) - 3, 2, -1):
            if w[:i] in B and w[i:] in B:
                return B[w[:i]] + B[w[i:]].replace("ˈ", "ˌ")
    return None


def english(text):
    t = unicodedata.normalize("NFKC", text).replace("’", "'").replace("&", " and ").replace("%", " percent")
    t = re.sub(r"\$(\d[\d,.]*)", r"\1 dollars", t)
    t = re.sub(r"(\d+)(am|pm)\b", r"\1 \2", t, flags=re.I)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"\b(\d{1,2}):00\b", r"\1 o'clock", t)
    t = re.sub(r"\b(\d{1,2}):(\d\d)\b", lambda m: number(int(m[1])) + " " + ("oh " if m[2][0] == "0" else "") + number(int(m[2])), t)
    t = re.sub(r"(\d+)\.(\d+)", lambda m: number(int(m[1])) + " point " + " ".join(ONE[int(c)] for c in m[2]), t)
    t = re.sub(r"\b(1[1-9]|20)\d\d\b", _year, t)
    t = re.sub(r"\d+", lambda m: " " + number(int(m[0])) + " " if len(m[0]) < 12 else " ".join(ONE[int(c)] for c in m[0]), t)
    out = []
    W = re.findall(r"[A-Za-z][A-Za-z'\-]*|[.,!?;:…—]+", t)
    for i, w in enumerate(W):
        if not w[0].isalpha():
            out.append(w[0] if w[0] in ",.!?;:…—" else ",")
            continue
        for x in ([w] if w.lower() in SMALL else re.findall("[A-Z]{2,}(?![a-z])|[A-Z]?[a-z']+|[A-Z]", w) if re.search("[a-z][A-Z]", w) else w.split("-")):
            if not x:
                continue
            p = None if x.isupper() and 1 < len(x) < 5 and x.lower() not in SMALL and x.lower() not in ("it", "is", "no", "yes", "go", "so", "stop", "wow", "love", "good", "the", "you", "hey", "not", "now") else _en(x.lower().strip("'") if x.lower() not in book("en") else x.lower())
            if p is None and (x.isupper() or len(x) == 1):
                p = "".join(ABC[c] for c in x.lower() if c in ABC)
            if p is None:                                            # a name nobody listed: read by the open front end's letter rules
                sys.path.insert(0, str(PACK / "tiny-voca-neural-egyptian-code-switching/code"))
                from arz_frontend.latin import english_to_ipa
                p = english_to_ipa(x.lower())
                for a, b in (("eɪ", "A"), ("aɪ", "I"), ("oʊ", "O"), ("aʊ", "W"), ("ɔɪ", "Y"), ("tʃ", "ʧ"), ("dʒ", "ʤ"), ("ː", "")):
                    p = p.replace(a, b)
            nx = next((y for y in W[i + 1:i + 2] if y[0].isalpha()), "")
            if x.lower() == "the" and nx and (_en(nx.lower()) or "x").strip("ˈˌ")[0] in V:
                p = "ði"
            out.append(p)
    return re.sub(r" (?=[,.!?;:…—])", "", " ".join(out))


# ── Spanish: written as it is said ──
def spanish(text):
    out = []
    for w in re.findall(r"[^\W\d_]+|[.,!?;:…—]|\d+", text.lower()):
        if not w[0].isalpha():
            if w[0].isdigit():
                out += [_es(x) for x in _es_num(int(w)).split()]
            else:
                out.append(w)
            continue
        out.append(_es(w))
    return re.sub(r" (?=[,.!?;:…—])", "", " ".join(out))


def _es_num(n):
    U = "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte".split()
    T = "treinta cuarenta cincuenta sesenta setenta ochenta noventa".split()
    H = "ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos".split()
    if n <= 20: return U[n]
    if n < 30: return "veinti" + U[n - 20]
    if n < 100: return T[n // 10 - 3] + (" y " + U[n % 10] if n % 10 else "")
    if n == 100: return "cien"
    if n < 1000: return H[n // 100 - 1] + (" " + _es_num(n % 100) if n % 100 else "")
    return ("" if n < 2000 else _es_num(n // 1000) + " ") + "mil" + (" " + _es_num(n % 1000) if n % 1000 else "")


def _es(w):
    acc = next((i for i, c in enumerate(w) if c in "áéíóú"), None)
    vow = "aeiouáéíóúü"
    N = [(m.start(), m.end()) for m in re.finditer("[iuü]?(?:[aeoáéíóú])[iuy](?![aeiouáéíóú])|[iuü]?[aeoáéíóú]|[iuü]+", re.sub("(?<=[qg])u(?=[eiéí])", "_", w))]
    if acc is None and len(N) > 0:
        n = N[-2] if len(N) > 1 and (w[-1] in "aeiouns") else N[-1]
        acc = next((i for i in range(*n) if w[i] in "aeo"), n[1] - 1)
    p, i, one = "", 0, len(N) == 1 and len(w) < 4 and not re.search("[áéíóú]", w)
    while i < len(w):
        c, n = w[i], w[i + 1] if i + 1 < len(w) else ""
        k, s = 1, ""
        if c in vow:
            b = "aeiouu"["aeiouü".index(c)] if c in "aeiouü" else "aeiou"["áéíóú".index(c)]
            s = ("ˈ" if i == acc and not one else "") + ("j" if b == "i" and i != acc and n and n in vow else "w" if b == "u" and i != acc and n and n in vow else b)
        elif w[i:i + 2] == "ch": s, k = "ʧ", 2
        elif w[i:i + 2] == "ll": s, k = "ʝ", 2
        elif w[i:i + 2] == "rr": s, k = "r", 2
        elif w[i:i + 2] in ("qu",): s, k = "k", 2
        elif c == "g" and n == "u" and w[i + 2:i + 3] and w[i + 2] in "eiéí": s, k = "ɡ", 2
        elif c == "c": s = "s" if n and n in "eiéí" else "k"
        elif c == "z": s = "s"
        elif c == "g": s = "x" if n and n in "eiéí" else "ɡ"
        elif c == "j": s = "x"
        elif c == "ñ": s = "ɲ"
        elif c == "h": s = ""
        elif c == "y": s = "ʝ" if n and n in vow else "i"
        elif c == "v": s = "b" if i == 0 else "β"
        elif c == "b": s = "b" if i == 0 or w[i - 1] == "m" else "β"
        elif c == "d": s = "d" if i == 0 or w[i - 1] in "nl" else "ð"
        elif c == "r": s = "r" if i == 0 else "ɾ"
        elif c == "x": s = "ks"
        else: s = c
        p += s
        i += k
    return re.sub("([^aeiouAIOWY ]+)(ˈ)", lambda m: m[0], p)


# ── French and Italian: a word list, letter rules for the rest ──
def listed(text, lang):
    B, out, prev = book(lang), [], ""
    W = re.findall(r"[^\W\d_]+['’]|[^\W\d_]+(?:-[^\W\d_]+)*|[.,!?;:…—]|\d+", text.lower())
    for i, w in enumerate(W):
        w = w.replace("’", "'")
        if w in ",.!?;:…—":
            out.append(w)
            continue
        p = B.get(w) or B.get(w.replace("-", "")) or " ".join(x for x in (B.get(q) for q in w.split("-")) if x) or (B.get(w[:-1]) if w.endswith("'") else None)
        if p is None and w.endswith("'"):
            p = w[0]
        if p is None:
            p = _es(w) if lang == "it" else w
        nx = W[i + 1] if i + 1 < len(W) else ""
        if lang == "fr" and nx and nx[0] in "aeiouhéèêàâîôûœy" and w in LIAISON:
            p += LIAISON[w]
        if w.endswith("'") and nx:
            out.append(p + "\0")
        else:
            out.append(p)
    return re.sub(r" (?=[,.!?;:…—])", "", " ".join(out).replace("\0 ", ""))


LIAISON = {"les": "z", "des": "z", "mes": "z", "tes": "z", "ses": "z", "nos": "z", "vos": "z", "nous": "z", "vous": "z", "ils": "z", "elles": "z", "un": "n", "mon": "n", "ton": "n", "son": "n", "on": "n", "en": "n", "très": "z", "est": "t", "c'est": "t", "petit": "t", "deux": "z", "trois": "z", "aux": "z", "dans": "z", "chez": "z", "sans": "z"}


def say(text, lang):
    if lang == "en":
        return english(text)
    if lang == "es":
        return spanish(text)
    return listed(text, lang)


def guess(text):
    """Which tongue is a Latin line written in? English unless its small words or accents say otherwise."""
    w = set(re.findall(r"[^\W\d_]+", text.lower()))
    S = {"fr": set("le la les des est je tu il elle nous vous et dans pour avec une un pas que qui ça très bonjour merci mon ma c suis du au où oui".split()), "es": set("el la los las es yo tú él ella y en para con una un no que hola gracias mi está estoy del al muy por qué como buenos días".split()),
         "it": set("il la lo gli è io tu lui lei e nel per con una un non che ciao grazie mio sono sei del al molto come buongiorno questo di".split()), "en": set("the a is i you he she we they and in for with not that what hello thanks my am are of to this it do can".split())}
    n = {k: len(w & v) for k, v in S.items()}
    n["fr"] += 2 * bool(re.search("[çêœùûâ]", text.lower())); n["es"] += 2 * bool(re.search("[ñ¿¡áíóú]", text.lower())); n["it"] += bool(re.search("[òìù]", text.lower()))
    k = max(n, key=lambda q: (n[q], q == "en"))
    return k if n[k] else "en"


def build(folder):
    """Once: from the downloaded packages to our small packed word lists."""
    import glob
    import sqlite3
    import tarfile
    import tempfile
    import zipfile
    z = zipfile.ZipFile(glob.glob(folder + "/misaki*.whl")[0])
    D = {}
    for f in ("us_silver", "us_gold"):
        for k, v in json.loads(z.read(f"misaki/data/{f}.json")).items():
            v = v if isinstance(v, str) else v.get("DEFAULT") or next((x for x in v.values() if x), None)
            if v and (k == k.lower() or k.lower() not in D):
                D[k.lower()] = v
    print("en", pack("en", D), (PACK / "tongue_en.bin").stat().st_size)
    for lang in ("fr", "it"):
        t = tarfile.open(glob.glob(f"{folder}/gruut_lang_{lang}*.tar.gz")[0])
        n = next(m for m in t.getmembers() if m.name.endswith(f"gruut_lang_{lang}/lexicon.db"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            open(d + "/l.db", "wb").write(t.extractfile(n).read())
            q = sqlite3.connect(d + "/l.db")
            tab = [r[0] for r in q.execute("select name from sqlite_master where type='table'")]
            print(tab, [c[1] for c in q.execute("pragma table_info(word_phonemes)")])
            D = {}
            for w, p in q.execute("select word, phonemes from word_phonemes order by pron_order desc, id desc"):
                D[w.lower()] = p.replace(" ", "")
            q.close()
        fix = (("ʁ", "ʁ"), ("‿", ""), ("t͡ʃ", "ʧ"), ("d͡ʒ", "ʤ"), ("t͡s", "ʦ"), ("d͡z", "ʣ"), ("g", "ɡ"), ("ʀ", "ʁ"), ("ɾ", "ɾ" if lang == "it" else "ʁ"), (".", ""))
        for a, b in fix:
            D = {k: v.replace(a, b) for k, v in D.items()}
        import collections
        print(lang, pack(lang, D), (PACK / f"tongue_{lang}.bin").stat().st_size, collections.Counter("".join(list(D.values())[:20000])).most_common(60))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        build(sys.argv[1])
    sys.path.insert(0, str(ROOT / "open/tiny-voca-neural-egyptian-code-switching/code"))
    for x in ("I'll send you the file on WhatsApp at 5:30, okay?", "The deadline was in 2024, but nobody told the manager.", "She paid $25 for a screenshot of my iPhone!", "Kareem uploaded the videos yesterday."):
        print(guess(x), english(x))
    for x in ("Hola, ¿cómo estás? Yo estoy muy bien, gracias.", "Quiero comprar una casa cerca de la playa.", "Mañana tenemos una reunión a las 9."):
        print(guess(x), spanish(x))
    for x in ("Bonjour, je suis très content de vous voir.", "C'est une belle journée, on va au marché ?"):
        print(guess(x), listed(x, "fr"))
    for x in ("Ciao, come stai? Io sono molto felice oggi.", "Questo caffè è buonissimo, grazie mille!"):
        print(guess(x), listed(x, "it"))
