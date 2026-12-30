"""The line as it will be said, written in Arabic letters with every mark (fatha, damma, kasra, shadda, sukun): eyes can proofread what ears will hear.

    shape("أنا مش مصدقة", "ʔˈana mˈiʃ misˤɑddˈɐʔɐ.")  ->  "أَنَا مِشْ مِصَدَّقَة"
"""
import re

A, U, I, SH, SK = "\u064e", "\u064f", "\u0650", "\u0651", "\u0652"
MARK = {"a": A, "ɑ": A, "ɐ": A, "ʌ": A, "i": I, "e": I, "ʝ": I, "ɕ": I, "ɛ": I, "u": U, "o": U, "ɔ": U}
SAYS = {"ب": "bp", "پ": "p", "ڤ": "v", "ت": "td", "ث": "st", "ج": "ɡʒ", "چ": "ʒ", "ح": "ħ", "خ": "x", "د": "dt", "ذ": "zd", "ر": "r", "ز": "z", "س": "s", "ش": "ʃ", "ص": "s", "ض": "dz", "ط": "t", "ظ": "zd", "ع": "ʕ", "غ": "ɣ", "ف": "fv",
        "ق": "ʔqɡ", "ك": "k", "ل": "l", "م": "m", "ن": "nm", "ه": "h", "و": "w", "ي": "j", "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔj", "آ": "ʔ"}


def word(w, ipa):
    p = re.findall("[^ˈˌ .,?!…ˤː]", re.sub("[ˈˌˤ .,?!…]", "", ipa).replace("ː", ""))
    w = re.sub("[\u064b-\u0652ـ]", "", w)
    out, i, n = "", 0, len(p)
    vowel = lambda k: k < n and p[k] in MARK
    for j, c in enumerate(w):
        nx = w[j + 1] if j + 1 < len(w) else ""
        if c in "اىآ" or c == "ة":
            if j == 0:
                if i < n and p[i] == "ʔ":
                    i += 1
                if vowel(i):
                    out += c + ("" if c == "آ" else MARK[p[i]] if not (nx == "ل" and len(w) > 3) else "")
                    i += 1
                else:
                    out += c
            else:
                if c == "ة" and i < n and p[i] == "t":
                    i += 1
                    out += "ت"
                    continue
                if vowel(i):
                    i += 1
                out += c
            continue
        if c in "وي" and j and i and not (i < n and p[i] in SAYS[c]):       # a long vowel, already sounded
            out += c
            continue
        if i < n and p[i] in SAYS.get(c, ""):
            two = i + 1 < n and p[i + 1] == p[i] and (not nx or p[i] not in SAYS.get(nx, "") or nx == c == "")
            i += 2 if two else 1
            out += c + (SH if two else "")
            if vowel(i):
                out += MARK[p[i]]
                i += 1
            elif nx:
                out += SK if not two else ""
        elif c == "ل" and j and w[j - 1] == "ا" and i + 1 < n and p[i] == p[i + 1]:                 # the article melts into the sun letter
            out += c
            i += 0
            continue
        else:
            out += c
    left = [q for q in p[i:] if q not in MARK]
    return out if len(left) == 0 else None


def shape(text, ipa):
    """-> the line with its marks; a word that will not fit its sounds stays as it was written"""
    T, S = text.split(), [s for s in re.sub("‹.*?›", " † ", ipa).split() if re.sub("[.,?!…]", "", s)]
    if len(T) != len(S):
        return text
    out = []
    for t, s in zip(T, S):
        m = re.fullmatch("([^ء-ي]*)([ء-ي\u064b-\u0652ـ]+)([^ء-ي]*)", t)
        r = word(m[2], s) if m and "†" not in s else None
        out.append(m[1] + r + m[3] if r else t)
    return " ".join(out)
