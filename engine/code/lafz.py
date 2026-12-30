"""Egyptian spelling -> sounds, offline, in plain Python.

Reads the Cairene word list and letter rules of the `arz` voice (an espeak-ng fork; the two DATA files are GPL-3) without running
espeak at all: a packed dictionary of 1.8 million spellings, and the letter rules for whatever is not in it."""
import functools
import re
import zlib
from bisect import bisect_right
from pathlib import Path

from masri import ROOT

SRC = ROOT / "open/espeak-arz/dictsource"
PACK = ROOT / "open/lafz.bin"

IPA = {"R": "r", "A": "ʕ", "Q": "ɣ", "H": "ħ", "X": "x", "x": "x", "S": "ʃ", "Z": "ʒ", "g": "ɡ", "?": "ʔ", "T": "s", "D": "z", "N": "n", "j": "j", ":": "ː"}
TOK = re.compile(r"gH|dH|ZH|dZ|tS|[stdz]\[|[aiueo]\.|.", re.S)


HEAVY = ("s[", "t[", "z[", "dH")

def ipa(m):
    """espeak's letters for sounds -> IPA (one space where the list writes a word break)."""
    out = []
    for word in m.replace("||", " ").split():
        t = [x for x in TOK.findall(word) if x not in ("'", ",", "%", "|", ".", "=", "_", "^", "[", "-", ";", "~")]
        if any(x in HEAVY for x in t):                               # a heavy letter darkens every a, and an i/u beside it
            u = [i for i, x in enumerate(t) if x != ":"]
            for j, i in enumerate(u):
                if t[i] == "a" or (t[i] in ("i", "u") and ((j and t[u[j - 1]] in HEAVY) or (j + 1 < len(u) and t[u[j + 1]] in HEAVY))):
                    t[i] += "."
        r = []
        for i, x in enumerate(t):
            nx, pv = t[i + 1] if i + 1 < len(t) else "", t[i - 1] if i else ""
            far = nx in ("", ":")                                    # long or last: the pure vowel
            if x == "a.": r.append("ɑ")
            elif x == "i.": r.append("i" if far else "e")
            elif x == "u.": r.append("u" if far else "o")
            elif x in "iu": r.append(x if far or not (pv in ("H", "A") or nx in ("H", "A")) else {"i": "e", "u": "o"}[x])
            elif x[-1] == "[": r.append(x[0] + "ˤ")
            else: r.append({"gH": "ɣ", "dH": "dˤ", "ZH": "ʒ", "dZ": "dʒ", "tS": "tʃ"}.get(x) or IPA.get(x, x[0]))
        out.append("".join(r))
    return " ".join(out)


# ── the dictionary: sorted, cut in blocks, each block zipped; one block is opened per word ──
def pack():
    D = {}
    for l in [*open(SRC / "arz_list", encoding="utf-8"), *open(SRC / "arz_listx", encoding="utf-8")]:
        l = l.split("//")[0].strip()
        if not l or l[0] in "(?_":
            continue
        p = l.split()
        ph = [f for f in p[1:] if f[0] != "$"]
        if len(ph) == 1 and "$atend" not in p:
            D[p[0]] = ph[0] + ("$" if "$only" in p else "")          # the later line wins, as in espeak
    K = sorted(D)
    heads, blocks = [], []
    for i in range(0, len(K), 400):
        heads.append(K[i])
        blocks.append(zlib.compress("\n".join(k + "\t" + D[k] for k in K[i:i + 400]).encode(), 9))
    h = zlib.compress("\n".join(f"{a}\t{len(b)}" for a, b in zip(heads, blocks)).encode(), 9)
    PACK.write_bytes(len(h).to_bytes(4, "little") + h + b"".join(blocks))
    return len(K), PACK.stat().st_size


@functools.lru_cache(1)
def _book():
    b = PACK.read_bytes()
    n = int.from_bytes(b[:4], "little")
    H = [x.split("\t") for x in zlib.decompress(b[4:4 + n]).decode().split("\n")]
    at, pos = 4 + n, []
    for _, k in H:
        pos.append((at, at + int(k)))
        at += int(k)
    return b, [h[0] for h in H], pos


@functools.lru_cache(256)
def _page(i):
    b, _, pos = _book()
    return dict(l.split("\t") for l in zlib.decompress(b[pos[i][0]:pos[i][1]]).decode().split("\n"))


def look(w, cut=False):
    """The dictionary's reading, or None. cut: a prefix or suffix was removed (entries marked for the whole word only don't count)."""
    i = bisect_right(_book()[1], w) - 1
    v = _page(i).get(w) if i >= 0 else None
    if v is None or (cut and v[-1] == "$"):
        return None
    return v.rstrip("$")


# ── the letter rules ──
SETS = {"A": "َُِ", "B": "اوي", "C": "بپڤچژگتةثجحخدذرزسشصضطظعغفقكلمنئؤءأآإه", "F": "صضطظ", "G": "ّ", "H": "ّ", "Y": "ّ"}
END = re.compile(r"([SP])(\d+)([a-z]*)$")
ATOM = re.compile(r"L\d\d|.", re.S)


@functools.lru_cache(1)
def _rules():
    G, L, cur = {}, {}, None
    for n, raw in enumerate(open(SRC / "arz_rules", encoding="utf-8")):
        l = raw.split("//")[0].rstrip()
        if not l.strip():
            continue
        if l[0] == ".":
            w = l.split()
            if w[0] == ".group":
                cur = G.setdefault(w[1] if len(w) > 1 else "", [])
            elif w[0].startswith(".L"):
                L[w[0][1:]] = sorted(w[1:], key=len, reverse=True); cur = None
            else:
                cur = None
            continue
        if cur is None:
            continue
        m = re.match(r"\s*(?:(\S+)\)\s*)?([^\s()]+)\s*(?:\((\S+))?\s*(.*)$", l)
        pre, mid, post, ph = m[1] or "", m[2], m[3] or "", "".join(m[4].split())
        e = END.search(post)
        end = (e[1], int(e[2]), e[3]) if e else None
        post = post[:e.start()] if e else post
        cur.append((ATOM.findall(pre)[::-1], mid, ATOM.findall(post), ph, end, n))
    for g in G.values():
        g.sort(key=lambda r: (r[3], r[5]))
    return G, L


def _fits(a, s, i, step, L):
    """One atom of a rule against the word s (with a space on both sides) at i, going right (+1) or left (-1):
    (letters eaten, points before distance) or None."""
    c = s[i] if 0 <= i < len(s) else None
    if c is None:
        return None
    if a[0] == "L" and len(a) == 3:
        for x in L.get(a, ()):
            if (s.startswith(x, i) if step > 0 else s.endswith(x, 0, i + 1)):
                return len(x), 20
        return None
    if a == "_":
        return (1, 21) if c == " " else None
    if a in SETS:
        return (1, 19 if a == "C" else 20) if c in SETS[a] else None
    if a == "K":
        return (1, 20) if c not in SETS["A"] else None
    return (1, 21) if c == a else None


def _match(s, i, flags, L, G):
    best, B = 0, None
    for pre, mid, post, ph, end, _ in G.get(s[i], ()):
        if not s.startswith(mid, i):
            continue
        pts, ok = 1 + 21 * (len(mid) - 1), True
        k, d = i + len(mid), -6
        for a in post:
            if a == "N":
                if "suffix cut" in flags: ok = False; break
                pts += 1; d = min(d + 6, 19) if d + 6 <= 18 else 19
                continue
            d = d + 6 if d + 6 <= 18 else 19
            r = _fits(a, s, k, 1, L)
            if not r: ok = False; break
            k += r[0]; pts += r[1] - d
        if not ok:
            continue
        right, k, d = d, i - 1, -2
        for j, a in enumerate(pre):
            if a == "_" and j == len(pre) - 1:
                if k < 0 or s[k] != " ": ok = False
                pts += 4
                break
            d = d + 2 if d + 2 <= 18 else 19
            r = _fits(a, s, k, -1, L)
            if not r: ok = False; break
            k -= r[0]; pts += 4 if a == "_" else r[1] - (right if a[0] == "L" else d)
        if ok and pts >= best:
            best, B = pts, (len(mid), ph, end)
    return B


def _spell(w, flags=()):
    """-> (sounds so far, ending or None, the ending's own sounds)"""
    G, L = _rules()
    s, i, out = f" {w} ", 1, []
    while i < len(s) - 1:
        m = _match(s, i, flags, L, G)
        if not m:
            i += 1
            continue
        n, ph, end = m
        if end and not (end[0] == "P" and "no prefix" in flags):
            return "".join(out), end, ph
        out.append(ph)
        i += n
    return "".join(out), None, ""


OWN = {"ألو": "?alo:", "كسرت": "kasart", "والله": "wa.l:a.:hi", "بالله": "bil:a:hi", "مروّح": "miraw:aH", "مروّحين": "miraw:aHi:n", "بيكسّروا": "bijkas:aru", "اضرب": "?idHRab", "الجاي": "?ilgaj:", "جاي": "gaj:", "ختم": "Xitm", "إدَّتني": "?id:itni", "السِحر": "?is:iHR", "ميّت": "maj:it"}               # where Cairo says it otherwise than the book


def word(w):
    """One spelling -> espeak's letters for its sounds."""
    if w in OWN:
        return OWN[w]
    ph = look(w)
    if ph is not None:
        return ph
    if len(w) > 2 and w[0] == "و":                                    # "and" + a word the book knows
        ph = look(w[1:])
        if ph is None and len(w) > 4 and w[1] in "بلف":
            ph = look(w[2:])
            ph = ph and {"ب": "bi", "ل": "li", "ف": "fi"}[w[1]] + ph
        if ph:
            return ("wi" if ph[0] in "jiAH?" and ph[0] != "A" and ph[0] != "H" else "wu") + ph
    flags, x, front, ptype = set(), w, "", ""
    ph, end, eph = _spell(x)
    sure, found = True, None
    for _ in range(50):
        if not (end and end[0] == "P"):
            break
        if sure and "k" not in end[2]:                               # is it still a prefix once the suffix is off?
            p2, e2, ep2 = _spell(x, flags | {"no prefix"})
            if e2:
                ph, end, eph = _spell(x[:-e2[1]], flags)
                if not (end and end[0] == "P"):
                    ph, end, eph = p2, e2, ep2
                sure = False
                continue
        ptype = end[2]
        x, front, sure = x[end[1]:], front + eph, True
        flags.add("prefix cut")
        found, end, eph = look(x, True), None, ""
        if found is None:
            ph, end, eph = _spell(x, flags & {"prefix cut"})
        else:
            ph = found
    if end and end[0] == "S":
        stem = x[:-end[1]]
        ph = None
        if front and "k" not in ptype:
            whole = w[:-end[1]]
            ph = look(whole, True)
            if ph is not None:
                front = ""
        if ph is None:
            ph = look(stem, True)
        if ph is None:
            ph = _spell(stem, flags | {"suffix cut"})[0] if end[2].find("q") < 0 else ph
        ph += eph
    return front + ph


# ── a word somebody took the trouble to mark: the marks rule, the book fills in what was left bare ──
MARKS = "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652"
LETTER = dict(zip("بپڤچژگتثجحخدذرزسشصضطظعغفقكلمنهويءأإؤئ", "b p v tʃ ʒ ɡ t s ɡ ħ x d z r z s ʃ sˤ dˤ tˤ zˤ ʕ ɣ f ʔ k l m n h w j ʔ ʔ ʔ ʔ ʔ".split()))
SUN = "تثدذرزسشصضطظنج"
PIECE = re.compile("(tʃ|dʒ|[^aeiouɑː ])ˤ?(ː?)((?:[aeiouɑ]ː?)?)")


def marked(w):
    """A word with harakat -> IPA. None if it carries none."""
    if not re.search(f"[{MARKS}]", w):
        return None
    bare = re.sub(f"[{MARKS}]", "", w)
    front = ""
    m = re.match("([وفبلك]?)(ال)(?=.{2})", w)
    if m and look(bare) is None or m and m[1] == "":
        front = {"": "ʔi", "و": "wi", "ف": "fi", "ب": "bi", "ل": "li", "ك": "ki"}[m[1]]
        w, bare = w[m.end():], bare[m.end():]
        front += LETTER.get(bare[0], "l")[0] if bare[0] in SUN else "l"
        w = re.sub(f"^(.[{MARKS}]?)ّ", r"\1", w) if bare[0] in SUN else w
    L = []                                                          # [letter, marks]
    for c in w:
        if c in MARKS:
            if L:
                L[-1][1] += c
        elif c != "ـ":
            L.append([c, ""])
    said = sounds(bare)
    book = [(a, v) for a, _, v in PIECE.findall(said)]
    two = [LETTER.get(c, "")[:1] for c, k in L if "ّ" in k]
    if two and all(set(k) <= {"ّ"} for _, k in L):                   # only a shadda is written
        if all(re.search(f"{s}ˤ?(?:ː|{s})", said) for s in two):
            return front + said                                     # and the book already doubles it
        i = next(i for i, (c, k) in enumerate(L) if k)              # a doubled verb: a before, and after it a (past) or i (now)
        now = re.match("(?:[بهو]?[يتن]|م)", bare) and i >= 2
        if i and not L[i - 1][1] and L[i - 1][0] not in "اوي":
            L[i - 1][1] = "\u064e"
        if i + 1 < len(L) and L[i + 1][0] not in "اىآةوي":
            L[i][1] += "\u0650" if now else "\u064e"
        if now and i == 3 and not L[1][1]:                          # bi-y-kassar: biykassar
            L[1][1] = "ْ"
    out, n = "", 0
    for i, (c, k) in enumerate(L):
        nx, nk = L[i + 1] if i + 1 < len(L) else ("", "")
        pv = L[i - 1] if i else ("", "")
        v = "a" if "\u064e" in k else "u" if "\u064f" in k else "i" if "\u0650" in k else ""
        if c in "اىآ":
            if i == 0:
                out += "ʔ" + ("aː" if c == "آ" else v or "i")
                n += 1
            elif c == "ى" or i == len(L) - 1:
                out = out.rstrip("a") + "a"
            else:
                out = out.rstrip("a") + "aː"
            continue
        if c == "ة":
            out = out.rstrip("a") + "a"
            continue
        if c in "وي" and i and not v and "ّ" not in k and "ْ" not in k and pv[0] not in "اىآ" and nx not in tuple("اىآ"):
            if "\u064e" in pv[1]:                                       # fatha + waw/ya: Cairo says oo / ee
                out = out[:-1] + ("oː" if c == "و" else "eː")
            else:
                out = out.rstrip("iu") + ("u" if c == "و" else "i") + ("ː" if nx else "")
            continue
        if c == "ه" and i == len(L) - 1 and "\u064f" in pv[1]:                 # his: -u, a silent h
            continue
        s = LETTER.get(c, "")
        if c in "ذث" and n < len(book) and book[n][0][0] in "dtzs":
            s = book[n][0][0]
        out += s * 2 if "ّ" in k and "ˤ" not in s else s[0] + s if "ّ" in k else s
        if v:
            out += v
        elif "ْ" not in k and nx and nx not in "اىآةوي":                    # bare: what does the book have in this place?
            if n < len(book) and book[n][0][0] == s[:1]:
                out += book[n][1].rstrip("ː")
            elif i == 0:
                out += "i"
        n += 1
    out = re.sub("^([^aeiouɑ])ˤ?(?=[^aeiouɑˤ])", lambda m: m[0] + "i", out)
    if "ˤ" in out:
        out = out.replace("a", "ɑ")
    out = re.sub("(?<=[ħʕ])[iu](?=[^ː])|[iu](?=[ħʕ])", lambda m: {"i": "e", "u": "o"}[m[0]], out)
    return front + out


# People-words with m- : said the way Cairo says them (he; she and they grow from him by rule). The book is often wrong here, or mixes its own family.
HE = """مصدق misˤɑddɑʔ|مكسر mikassar|متكسر mitkassar|متعصب mitʕɑsˤsˤɑb|مجهز miɡahhiz|مشغل miʃaɣɣal|متفق mittifiʔ|مسافر misaːfir|مسامح misaːmiħ|موافق miwaːfiʔ|مفكر mifakkar|محير miħajjar|متحير mitħajjar|منور minawwar|مخبي mixabbi|متغير mitɣajjar|
مأكد miʔakkid|متأكد mitʔakkid|متأخر mitʔaxxar|متوتر mitwattar|متحمس mitħammis|متعود mitʕawwid|متخيل mitxajjil|متضايق middˤɑːjiʔ|متشكر mutʃakkir|مؤدب muʔaddab|متردد mitraddid|متجمع mitɡammaʕ|متحرك mitħarrak|متميز mitmajjiz|متشرف mitʃarraf|متعلق mitʕallaʔ|متفاجئ mitfaːɡiʔ|
مستعجل mistaʕɡil|مستغرب mistaɣrab|مستريح mistarajjaħ|متجوز mitɡawwiz|متخانق mitxaːniʔ|متصالح mitsˤɑːliħ|متفائل mutafaːʔil|مزهق mizahhaʔ|متلخبط mitlɑxbɑtˤ|ملخبط milɑxbɑtˤ|
متعلم mitʕallim|منظم munɑzˤzˤɑm|مقتنع muʔtaniʕ|مختلف muxtalif|معلم miʕallim|مطلع mitˤɑllaʕ|مضيع midˤɑjjaʕ|مغير miɣajjar|مزعل mizaʕʕal|مكمل mikammil|مشرف miʃarraf|مجنن miɡannin|
متعب mutʕib|منعزل munʕazil|مدلع midallaʕ|متدلع middallaʕ|مبهدل mibahdil|متبهدل mitbahdil|متنرفز mitnarfiz|منرفز minarfiz|مفلس mifallis|مغمض miɣammɑdˤ|مفتح mifattaħ|مربي mirabbi|مخلي mixalli|مغطي miɣɑtˤtˤi|مستني mistanni|مستخبي mistaxabbi|متغدي mitɣaddi|متعشي mitʕaʃʃi|
مبرد mibarrad|مسخن misaxxan|مملح mimallaħ|محمر miħammar|متلج mitallig|مقفل miʔaffil|مسكر misakkar|معلق miʕallaʔ|مقطع miʔɑtˤtˤaʕ|متقطع mitʔɑtˤtˤaʕ|مفرفش mifarfiʃ|مدبدب midabdib|مزحلق mizaħlaʔ|مشخبط miʃɑxbɑtˤ|ملون milawwin|مدور midawwar"""
FIX = {"مركزة": "mirakkiza", "مركزين": "mirakkiziːn", "مناسبة": "munasba", "معاملة": "muʕamla", "محافظة": "muħafzˤɑ", "مغامرة": "muɣamra", "مائدة": "maːʔida", "مائلة": "majla", "مزاج": "mazaːɡ", "موقف": "mawʔif", "مواقف": "mawaːʔif", "مثلك": "mislak", "مصدقك": "misˤɑddɑʔak", "مصدقاك": "misˤɑddɑʔaːk", "مصدقني": "misˤɑddɑʔni",
       "مصدقاني": "misˤɑddɑʔaːni", "مصدقه": "misˤɑddɑʔu", "مسامحك": "misamħak", "مسامحاك": "misamħaːk", "مزعلني": "mizaʕʕalni", "مجنناني": "miɡanninaːni", "مجنني": "miɡanninni", "مخلياني": "mixallijaːni", "مستنيك": "mistanniːk", "مستنياك": "mistannijaːk", "قصة": "ʔisˤsˤɑ", "قصته": "ʔisˤsˤitu", "أخر": "ʔaːxir", "اخر": "ʔaːxir", "كت": "kutt"}
FIX.update(p.split(" ") for p in """وحشتني waħaʃtini|وحشتوني waħaʃtuːni|بيهنج bijhanniɡ|هيهنج hajhanniɡ|يهنج jihanniɡ|هنج hanniɡ|مهنج mihanniɡ|الهواء ʔilhawa|هواء hawa|استعجل ʔistaʕɡil|قلع ʔalaʕ|كسر kasar|ضرب dˤɑrɑb|
كشري kuʃari|الكشري ʔilkuʃari|مكرونة makaroːna|المكرونة ʔilmakaroːna|التلات ʔittalaːt|تخين tixiːn|تخينة tixiːna|صحي sˤeħi|اتصالحنا ʔitsˤɑlɑħnɑ|نضف nɑdˤdˤɑf|كداب kaddaːb|كدابة kaddaːba|كدابين kaddabiːn|تليفوني tilifoːni|تليفونك tilifoːnak|تليفونه tilifoːnu|كارثة karsa|الكارثة ʔilkarsa|تجربة taɡriba|التجربة ʔittaɡriba""".replace("\n", "").split("|"))

# the reviewed everyday lines of 29 Dec (evening)
FIX.update(p.split(" ") for p in """أصدق ʔɑsˤɑddɑʔ|اصدق ʔɑsˤɑddɑʔ|حصلت ħɑsˤɑlit|وحصلت wiħɑsˤɑlit|بدأت badaʔit|وبدأت wibadaʔit|ابتدت ʔibtadit|اشتركوا ʔiʃtirku|اشترك ʔiʃtirik|فعلوا faʕʕalu|فعل faʕʕal|وست wisitt|جعانة ɡaʕaːna|وجعانة wiɡaʕaːna|جعان ɡaʕaːn|وجعان wiɡaʕaːn|جعانين ɡaʕaniːn|
ركز rakkiz|وركز wirakkiz|طفي tˤɑffi|اطفي ʔitˤfi|خطف xɑtˤɑf|وخطف wixɑtˤɑf|أقسم ʔuqsim|اقسم ʔuqsim|بتقطع bitʔɑtˤtˤaʕ|بيقطع bijʔɑtˤtˤaʕ|الأولى ʔilʔuːla|الاولى ʔilʔuːla|تغيب tiɣiːb|يغيب jiɣiːb|بتغيب bitɣiːb|رفع rafaʕ|ورفع wirafaʕ|جدتي ɡidditi|جدتها ɡidditha|جدته ɡidditu|جدتك ɡidditak|جنب ɡamb|وجنب wiɡamb|جنبي ɡambi|جنبك ɡambak|جنبه ɡambu|جنبها ɡambaha|جنبنا ɡambina|لصاحبي lisˤɑħbi|لصاحبك lisˤɑħbak|لصاحبه lisˤɑħbu|قلتلها ʔultilha|قلتله ʔultilu|قلتلهم ʔultilhum|قلتلي ʔultili|برد bard|البرد ʔilbard|سافرتها safirtaha|زرتها zurtaha|شفتها ʃuftaha|شروط ʃuruːtˤ|الشروط ʔiʃʃuruːtˤ|بكوا baku|بتترعش bititreʕeʃ|بيترعش bijitreʕeʃ|يترعش jitreʕeʃ|الخبط ʔilxɑbtˤ|والخبط wilxɑbtˤ|الكدب ʔilkidb|والكدب wilkidb|بيصقف bijsˤɑʔʔɑf|يصقف jisˤɑʔʔɑf|صقف sˤɑʔʔɑf|صقفوا sˤɑʔʔɑfu|بيصقفوا bijsˤɑʔʔɑfu|سمنة samna|السمنة ʔissamna|تمسح timsaħ|يمسح jimsaħ|بيمسح bijimsaħ|بتمسح bitimsaħ|هتمسح hatimsaħ|حدوتة ħadduːta|الحدوتة ʔilħadduːta|حواديت ħawadiːt|سلحفة silħefa|السلحفة ʔissilħefa|للسلحفة lissilħefa|والسلحفة wissilħefa|رخم rixim|رخمة rixma|رخمين rixmiːn|وجعاني waɡʕaːni|وجعاك waɡʕaːk|وجعاه waɡʕaːh|وجعاها waɡʕaːha|تؤمر toʔmor|تؤمري toʔmori|تؤمروا toʔmoru|بكت bakit|وبكت wibakit|اختفت ʔixtafit|واختفت wixtafit|افطر ʔiftˤɑr|وافطر wiftˤɑr|افطري ʔiftˤɑri""".replace("\n", "").split("|"))


def grow(m, end):
    """him -> her (a) or them (iːn), the Cairene way: misaafir misafra, mikassar mikassara, mixabbi mixabbijja"""
    if m[-1] == "i":
        return m + ("jja" if end == "a" else "jjiːn")
    M = re.match(r"(.*?)([aeiouɑ])(ː?)((?:[^aeiouɑː]ˤ?)+)([aeiouɑ])((?:[^aeiouɑːˤ])ˤ?)$", m)
    if M:
        a, v, long, mid, last, c = M.groups()
        if last in "ie" and len(re.findall("[^ˤ]", mid)) < 2:
            m = a + v + mid + c                                      # the short i falls, and the long vowel before it shortens
    return m + ("ɑ" if "ˤ" in m and end == "a" else end)


FIX.update(p.split(" ") for p in """موقف mawqif|مواقف mawaːqif|موقفي mawqifi|موقفك mawqifak|موقفه mawqifu|قصة qisˤsˤɑ|قصته qisˤsˤitu|قصتي qisˤsˤiti|قصتك qisˤsˤitak|قصتها qisˤsˤitha|قصتنا qisˤsˤitna|اقتنع ʔiqtanaʕ|اقتنعت ʔiqtanaʕt|يقتنع jiqtineʕ|بيقتنع bijiqtineʕ|هيقتنع hajiqtineʕ|نقتنع niqtineʕ|تقتنع tiqtineʕ|مقتنع muqtaneʕ|مقتنعة muqtaneʕa|مقتنعين muqtaneʕiːn|اقنع ʔaʔnaʕ|أقنع ʔaʔnaʕ|اقناع ʔiqnaːʕ|إقناع ʔiqnaːʕ|اقنعني ʔaʔnaʕni|أقنعني ʔaʔnaʕni|يقنع jiʔneʕ|بيقنع bijiʔneʕ|يقنعني jiʔneʕni|اقنعك ʔaʔneʕak|أقنعك ʔaʔneʕak|تقنعني tiʔneʕni|تقنعنا tiʔneʕna|مقنع muqneʕ|مقولة maquːla|يستحق jistaħaqq|بيستحق bijistaħaqq|تستحق tistaħaqq|شيق ʃajjiq|شيقة ʃajjiqa|عبقري ʕabqari|عبقرية ʕabqarijja|أقصى ʔɑqsˤɑ|اقصى ʔɑqsˤɑ|أرقى ʔarqa|ارقى ʔarqa|قدوة qudwa|متوافق mutawaːfiq|مطلق mutˤlɑq|مطلقا mutˤlɑqan|ينتقد jintiqid|بينتقد bijintiqid|انتقد ʔintaqad|انتقاد ʔintiqaːd|نقد naqd|يتقبل jitqabbil|بيتقبل bijitqabbil|تتقبل titqabbil|بثق basiq|أثق ʔasiq|اثق ʔasiq|نثق nasiq|يثق jasiq|نقارن niqaːrin|بنقارن binqaːrin|قارن qaːrin|يقارن jiqaːrin|مقارنة muqarna|اكثر ʔaktar|أكثر ʔaktar|اكتر ʔaktar|افضل ʔɑfdˤɑl|فاللي falli|وفاللي wifalli|مغني muɣanni|مغنية muɣannijja|المغني ʔilmuɣanni|تبع tabaʕ|تبعي tabaʕe|تبعنا tabaʕna|بلاد bilaːd|البلاد ʔilbilaːd|بلادنا bilaːdna|بلادي bilaːdi|قريب ʔurɑjjib|قريبة ʔurɑjjiba|قريبين ʔurɑjjibiːn|قريبي ʔariːbi|قريبه ʔariːbu|قريبتي ʔaribti|قرايب ʔaraːjib|يوصل juwsˤɑl|هيوصل hajuwsˤɑl|توصل tuwsˤɑl|هتوصل hatuwsˤɑl|نوصل nuwsˤɑl|هنوصل hanuwsˤɑl|واثق waːsiq|واثقة wasqa|واثقين wasqiːn|الواثق ʔilwaːsiq""".split("|"))                          # what the scale (mizan.py) heard from real Cairenes: a true q in mawqif, qissa, iqtanaʕ ...
FIX.update(p.split(" ") for p in """حياتكم ħajatkum|حياتنا ħajatna|حياتهم ħajathum|حياتها ħajatha|حياتكو ħajatku|حاليا ħaliːjan|يدخلها jidxulha|يدخله jidxulu|يدخلوها jidxuluːha|هعرفكم haʕarrafkum|هعرفك haʕarrafak|أعرفكم ʔaʕarrafkum|أعرفك ʔaʕarrafak|هنعرفكم hanʕarrafkum|نعرفكم niʕarrafkum|مرتبك murattabak|مرتبي murattabi|مرتبه murattabu|حضني ħɑdˤɑnni|حضنته ħɑdˤɑntu|تقولهولي tiʔulhuːli|يقولهولي jiʔulhuːli|بتقولهولي bitʔulhuːli|بيقولهولي bijʔulhuːli|قالهولي ʔalhuːli|قلتهولك ʔultuhuːlak|ادهولي ʔiddihuːli|اداهولي ʔiddahuːli|هاتهولي hathuːli|مثل masal|بمثل bimasal|المثل ʔilmasal|العلماء ʔilʕulamaːʔ|علماء ʕulamaːʔ|مدمعة midammaʕa|مدمع midammaʕ|مدمعين midammaʕiːn|الحبال ʔilħibaːl|حبال ħibaːl|طفلة tˤifla|الطفلة ʔitˤtˤifla|ثانوي sanawi|الثانوي ʔissanawi|ثانوية sanawijja|عامة ʕamma|العامة ʔilʕamma|شغلانة ʃuɣlaːna|الشغلانة ʔiʃʃuɣlaːna|تفاصيل tɑfɑsˤiːl|التفاصيل ʔittɑfɑsˤiːl|تفاصيلها tɑfɑsˤilhɑ|تايلاند tajlaːnd|إندونيسيا ʔindunisja|اندونيسيا ʔindunisja|إندونسيا ʔindunisja|مضطر mudˤtˤɑrr|مضطرة mudˤtˤɑrrɑ|مضطرين mudˤtˤɑrriːn|فكراها fakraːha|فاكراها fakraːha|فاكراه fakraːh|إننا ʔinnana|اننا ʔinnana|أننا ʔinnana|روحتها ruħtaha|روحته ruħtu|روحتي ruħti|روحتوا ruħtu|بينكوا beːnku|بينكو beːnku|بينكم beːnkum|بيننا beːnna|بينهم beːnhum|خضتني xɑdˤdˤitni|صغيرة sˤoɣɑjjɑrɑ""".split("|"))
HERS = {}                                                             # she who is ...: never "she of ...": misafra Iskindiriyya, not misafrit
for _l in HE.replace("\n", "").split("|"):
    _w, _p = _l.split(" ")
    HERS[_w + "ة"] = grow(_p, "a")
    FIX.setdefault(_w, _p)
    FIX.setdefault(_w + "ة", grow(_p, "a"))
    FIX.setdefault((_w if _w[-1] == "ي" else _w + "ي") + "ين" if _w[-1] == "ي" else _w + "ين", grow(_p, "iːn"))

HERS["طفلة"] = "tˤifla"



# Verbs that double their middle letter. The book reads most of them like their quiet sisters (biywassaʕ, he makes room, as biywsaʕ). TWICE: always; TOLD: when somebody is there
# to have it done to him (biynazzilha, he brings her down, but biyinzil, he comes down). One stem gives every form, for in Cairo the stem never changes.
TWICE = """وسع wassaʕ|صغر sˤɑɣɣɑr|سخن saxxan|صلح sˤɑllɑħ|طول tˤɑwwil|بدل baddil|حول ħawwil|دور dawwar|شغل ʃaɣɣal|وري warri|عدي ʕaddi|صلي sˤɑlli|سلي salli|طمن tˤɑmmin|خوف xawwif|أثر ʔassar|اثر ʔassar|عين ʕajjin|سلم sallim|ضيق dˤɑjjɑʔ|زرر zarrar|خيط xɑjjɑtˤ|
خرم xarram|نوم nawwim|ملح mallaħ|قشر ʔaʃʃar|سبب sabbib|شخص ʃɑxxɑsˤ|عمر ʕammar|صوت sˤɑwwɑt|ضلم dˤɑllim|مول mawwil|فعل faʕʕal|كيف kajjif|حرك ħarrak|كتف kattif|عطل ʕɑtˤtˤɑl|علم ʕallim|عرفكم ʕarrafkum""".replace("\n", "")
TOLD = """سرح sarraħ|لزق lazzaʔ|صحي sˤɑħħi|بوظ bawwɑzˤ|ضيع dˤɑjjaʕ|مشي maʃʃi|وقع waʔʔaʕ|نزل nazzil|طلع tˤɑllaʕ|رجع raɡɡaʕ|وقف waʔʔaf|قعد ʔaʕʕad|فرح farraħ|زعل zaʕʕal|ضحك dˤɑħħɑk|غرق ɣɑrrɑʔ|خرج xarraɡ|كبر kabbar|قرب ʔarrab|سكت sakkit|نشف naʃʃif|ولع wallaʕ|خلص xɑllɑsˤ|هرب harrab|سهر sahhar|بسط bɑsˤsˤɑtˤ""".replace("\n", "")
_not_b = set("طول سبب شخص عمر صوت كيف ملح عين كتف نوم مول علم سلم حول".split())
for _t, _all in ((TWICE, True), (TOLD, False)):
    for _w, _s in (p.split(" ") for p in _t.split("|")):
        _y = _s[-1] == "i"
        _E = {"ه": "ːh" if _y else "u", "ها": "ːha" if _y else "ha", "هم": "ːhum" if _y else "hum", "ني": "ːni" if _y else "ni", "نا": "ːna" if _y else "na", "ك": "ːk" if _y else "ak", "كم": "ːkum" if _y else "kum", "كو": "ːku" if _y else "ku",
              "وه": "uːh", "وها": "uːha", "وهم": "uːhum", "وني": "uːni", "وك": "uːk", "وكم": "uːkum"}
        if _all:
            _E = {"": "", "وا": "u", "لي": "ːli" if _y else "li", "لك": "ːlak" if _y else "lak", "له": "ːlu" if _y else "lu", "لها": "ːlha" if _y else "laha", "لهم": "ːlhum" if _y else "luhum", "لنا": "ːlna" if _y else "lina", **_E}
        for _p, _q in (("ي", "ji"), ("ت", "ti"), ("ن", "ni"), ("أ", "ʔa"), ("بي", "bij"), ("بت", "bit"), ("بن", "bin"), ("ب", "ba"), ("هي", "haj"), ("هت", "hat"), ("هن", "han"), ("ه", "ha")):
            if _p in "ب" and _w in _not_b or _w == "عرفكم":
                continue
            for _e, _z in _E.items():
                _stem = _s[:-1] if _y and _z[:1] == "u" else _s
                _k = _p + (_w[:-1] if _y and _z[:1] == "u" else _w) + _e
                if len(_k) > 3 and _k not in FIX:
                    FIX[_k] = (_q + _stem + _z).replace("a", "ɑ" if "ˤ" in _s and _z in ("", "ha") else "a")

# done to it, he did or do!: raɡɡaʕu is both "he gave it back" and "give it back"
THEE = """رجع raɡɡaʕ|حمل ħammil|ظبط zˤɑbbɑtˤ|نزل nazzil|طلع tˤɑllaʕ|نضف nɑdˤdˤɑf|جهز ɡahhiz|جرب ɡarrab|كمل kammil|سخن saxxan|صلح sˤɑllɑħ|قطع ʔɑtˤtˤaʕ|وسع wassaʕ|سجل saɡɡil|قشر ʔaʃʃar|حمر ħammar|ركب rakkib|خلص xɑllɑsˤ|وقف waʔʔaf|طمن tˤɑmmin|كرر karrar|زود zawwid|علق ʕallaʔ|رتب rattib|حضر ħɑdˤdˤɑr|نشف naʃʃif|لون lawwin|وزع wazzaʕ|دمر dammar|كلم kallim|صدق sˤɑddɑʔ|قرب ʔarrab|ضيع dˤɑjjaʕ|ولع wallaʕ|حرك ħarrak|خوف xawwif|زعل zaʕʕal|فرح farraħ|شجع ʃaɡɡaʕ|سكت sakkit|دخل daxxal|خرج xarraɡ"""
for _w, _s in (p.split(" ") for p in THEE.split("|")):
    for _e, _z in (("ه", "u"), ("ها", "ha"), ("هم", "hum"), ("هولي", "huːli"), ("هولك", "huːlak"), ("هالي", "haːli"), ("وه", "uːh"), ("وها", "uːha")):
        if (_w, _e) not in (("دخل", "ه"), ("دخل", "ها"), ("حضر", "ه"), ("حضر", "ها"), ("خلص", "وه")):
            FIX.setdefault(_w + _e, (_s + _z).replace("a", "ɑ" if "ˤ" in _s else "a"))
FIX.update(p.split(" ") for p in "إيديا ʔidajja|ايديا ʔidajja|أثقش ʔasiqʃ|ماأثقش maʔasiqʃ|وتبقى witibʔa|ويبقى wijibʔa|ركبته rukbitu|ركبتها rukbitha|بثقش basiqʃ|مابثقش mabasiqʃ|تبقى tibʔa|يبقى jibʔa|بتبقى bitibʔa|بيبقى bijibʔa|هتبقى hatibʔa|هيبقى hajibʔa|القاتل ʔilqaːtil|قاتل qaːtil|البقاء ʔilbaqaːʔ|بالدقة biddaʔʔa|مما mimma|الدرج ʔiddurɡ|درج durɡ|درجي durɡi|بهدومي bihduːmi|بهدومه bihduːmu|بهدومك bihduːmak|بهدومنا bihdumna|بهدومها bihdumha|بهدومهم bihdumhum|شاله ʃaːlu|شالها ʃalha|شالهم ʃalhum|يقرب jiʔarrab|بيقرب bijʔarrab|بتقرب bitʔarrab|هيقرب hajʔarrab|تقرب tiʔarrab|لاقيه laʔiːh|لاقيها laʔiːha|لاقياه laʔjaːh|بعشرين biʕiʃriːn|بعشره biʕaʃara|بعشرة biʕaʃara|بأربعين biʔarbiʕiːn|باربعين biʔarbiʕiːn|بخمسين bixamsiːn|بستين bisittiːn|بسبعين bisabʕiːn|بتلاتين bitalatiːn|بتمانين bitamaniːn|بتسعين bitisʕiːn|بتغرب bitiɣrub|تغرب tiɣrub|هتغرب hatiɣrub|طفت tˤifjit|أنسى ʔansa|أنساك ʔansaːk|أنساكي ʔansaːki".split("|"))


# five hundred everyday words put right by the reviewed list of the espeak-arz project; AFTER: {word: (as the front end says it, as it should be)}
_a, _b = (Path(__file__).parent / "lafz_more.txt").read_text(encoding="utf-8").split("---\n")
FIX.update(l.split(" ") for l in _a.splitlines())
AFTER = {l.split(" ")[0]: l.split(" ")[1:] for l in _b.splitlines()}


import tasrif                                                          # the verb and the noun grown from their stems: they fill in what nobody reviewed by hand
GROWN = {**{w: s for w, s in tasrif.names().items() if w[0] not in "بلوف" or w[1:3] == "ال" or not look(w)}, **tasrif.verbs(), **{w: s for w, s in tasrif.names().items() if w[0] not in "بلوف"}}
JOIN = re.compile("([وف]?)(بال|لل|كال|هال|عال)([ء-ي]{3,})$")
AT = {"بال": "bi", "لل": "li", "كال": "ki", "هال": "ha", "عال": "ʕa"}


def joined(w):
    """wi+bi+l+..., li+l+..., bi+noun: the small words before a noun keep their own vowel whatever follows (the book said wibal-, wilal-, ba-)"""
    m = JOIN.match(w)
    if m and not look(w) and not look(w[len(m[1]):]):
        r = sounds("ال" + m[3])
        if r.startswith("ʔi"):
            return {"": "", "و": "wi", "ف": "fa"}[m[1]] + AT[m[2]] + r[2:]
    m = re.match("([وف]?)ب((?:[ء-ي]{3,}(?:ة|ات|ية))|م[ء-ي]{3,})$", w)
    if m and not look(w) and (m[2] in FIX or m[2] in GROWN or look(m[2])):
        return {"": "", "و": "wi", "ف": "fa"}[m[1]] + "bi" + sounds(m[2])


CODES = {}                                                            # code word -> sounds
WAS = {}                                                              # code word -> how it was written


def plain(t):
    """the line as people write it: no code words left"""
    return re.sub("زغظ[ء-ي]{4}", lambda m: WAS.get(m[0], m[0]), t)


def code(w):
    """a verb marked by nutq.who_did -> a word nobody else has touched, whose sounds are already decided"""
    from nutq import SHE_SAID, _verb, she
    for a in ("", "و", "ف"):                                         # marked by somebody else (or by an AI): the same rule
        v = w[len(a):-1]
        if w.startswith(a) and v + "\u0652" not in SHE_SAID and not (w in SHE_SAID) and _verb(v):
            SHE_SAID[v + "\u0652"] = she(_verb(v))
    for a, b in (("", ""), ("و", "wi"), ("ف", "fa")):
        if w.startswith(a) and w[len(a):] in SHE_SAID:
            r = b + SHE_SAID[w[len(a):]]
            k = next((c for c, v in CODES.items() if v == r), None)
            if not k:
                n, k = len(CODES), "زغظ"
                for s in ("بدرسم", "شفكنل", "حجقخت", "طعمصض"):
                    k += s[n % 5]
                    n //= 5
                CODES[k] = r
            return k
    return w


def fixed(w):
    if w in FIX:
        return FIX[w]
    m = re.match("(وال|بال|فال|ال|و|ف|)(.+)$", w)
    if m and m[2] in FIX and (m[1] in ("", "و", "ف") or m[2][0] in "مقأبش"):
        r = {"وال": "wil", "بال": "bil", "فال": "fil", "ال": "ʔil", "و": "wi", "ف": "fa", "": ""}[m[1]] + FIX[m[2]]
        return re.sub("(?<=[ħʕ])[iu](?=[^ː]|$)|[iu](?=[ħʕ])", lambda q: {"i": "e", "u": "o"}[q[0]], r)


@functools.lru_cache(20000)
def sounds(w):
    if w[0] in "وف" and w[1:] in CODES:
        return {"و": "wi", "ف": "fa"}[w[0]] + sounds(w[1:])
    if w in CODES:
        return re.sub("(?<=[ħʕ])[iu](?=[^ː]|$)|[iu](?=[ħʕ])", lambda q: {"i": "e", "u": "o"}[q[0]], CODES[w])
    if w[-1] == "ى" and w not in FIX and not look(w) and look(w[:-1] + "ي"):         # بتحسى is what some write for بتحسي
        return sounds(w[:-1] + "ي")
    r = fixed(w) or GROWN.get(w) or joined(w) or (ipa(OWN[w]) if w in OWN else marked(w) or ipa(word(w)))
    # Cairo says biyidrab, biyiktib; the book writes bidrab, biktib. Two listeners understood the first more than twice as well.
    m = re.match("([وف]?)بي(.{2,})$", w)
    if m and (look("ي" + m[2]) or "").startswith("j"):
        r = re.sub(r"^((?:[wf][iu])?)b([ie])(?=[^aeiouɑːj]ˤ?[^aeiouɑː])", r"\1bij\2", r)
    # "and" is wi-, never wu-; words of their own (wusuul, wuguud) keep their u
    if w[0] == "و":
        r = re.sub("^w[uo](?![^aeiouɑː]ˤ?[uo]ː)(?=[^aeiouɑː])", "wi", r)
    return r


HEARD = []                                                           # every word as the book said it, heavy letters still marked


def heavy(ipa):
    """Put the mark of the heavy letters (sˤ tˤ dˤ zˤ) back where the front end threw it away: its consonants are laid beside the book's own."""
    from difflib import SequenceMatcher
    A = [(m.start(), m[0]) for m in re.finditer("[^aeiouɑːˈˌ ,.?!…]", ipa)]
    B = [(m[1], m[2]) for w in HEARD for m in re.finditer("([^aeiouɑːˈˌˤ ,.?!…])(ˤ?)", w)]
    put = [a[0] for i, j, n in SequenceMatcher(None, [a for _, a in A], [b for b, _ in B], False).get_matching_blocks() for a, b in zip(A[i:i + n], B[j:j + n]) if b[1]]
    for i in range(1, len(A)):                                       # a doubled heavy letter is heavy twice; so is the article melted into it
        if A[i][0] in put and A[i][1] == A[i - 1][1] and not re.search("[aeiouɑ]", ipa[A[i - 1][0]:A[i][0]]):
            put.append(A[i - 1][0])
        if A[i - 1][0] in put and A[i][1] == A[i - 1][1] and A[i][0] == A[i - 1][0] + 1:
            put.append(A[i][0])
    return "".join(c + ("ˤ" if i in put else "") for i, c in enumerate(ipa))


def phonemize_words(words, espeak_root=None, chunk_size=0):
    """What the front end asks espeak for."""
    HEARD.extend(sounds(p) for w in words for p in w.split())
    return [" ".join("ˈ" + sounds(p) for p in w.split() if sounds(p)) for w in words]


if __name__ == "__main__":
    import time
    t = time.time()
    print(pack(), "%.0f s" % (time.time() - t))
