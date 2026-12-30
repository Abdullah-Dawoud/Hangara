#!/usr/bin/env python3
"""Generate dictsource/arz_rules from upstream dictsource/ar_rules.

arz_rules is a *derived* file. Keeping it generated means an upstream change to
ar_rules rebases by re-running this script, and every Egyptian-specific decision
is visible here rather than buried in a 600-line diff of a near-identical file.

Run from the espeak-ng tree root:  python3 tools-arz/gen_rules.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dictsource" / "ar_rules"
DST = ROOT / "dictsource" / "arz_rules"

SHADDA = "ّ"
SUKUN = "ْ"

# ---------------------------------------------------------------- 1. L21
# "~" means "no letter from this group here" (docs/dictionary.md), so a group of
# every harakah plus ~ matches AN OPTIONAL DIACRITIC. That is what makes rule
# post-contexts diacritic-insensitive, which matters because this voice is fed
# fully vocalised text and *_list lookup is diacritic-sensitive (TransposeAlphabet
# folds 0x600-0x65f with transpose_map = NULL, so harakat are part of the key).
L21 = ".L21 ~  َ  ُ  ِ  ْ  ّ  ً  ٌ  ٍ  ٰ"

# Orthographic variants folded together, so a lexicon key written with bare ا / ي
# / ه also matches أ إ آ ٱ / ى / ة in real text. This is the same normalisation
# the rest of the pipeline uses for its lookup keys.
# L21 contains ~, so it also matches nothing. L25 is the same set without it:
# "there IS a diacritic here". Needed to tell "ق followed by a written vowel"
# from "ق followed straight by a consonant".
L25 = ".L25  َ  ُ  ِ  ْ  ّ  ً  ٌ  ٍ  ٰ"
L22 = ".L22 ا أ إ آ ٱ"     # alef variants
L23 = ".L23 ي ى"           # yeh / alef maksura
L24 = ".L24 ه ة"           # heh / teh marbuta

# ---------------------------------------------- SPEAKER SWITCH: the و conjunction
# The vowel of the conjunction و before a consonant (and before the article,
# a hamza or a glide-initial host). Textbook Cairene writes it wi- (wi-kull,
# wi-baʕdeːn) and so did this voice; the corpus speaker says wu-/u-: وبعدين
# heard ubadin, وكمان wukaman, ومش umiʃ, وكل ukul (data_vs_speech audit,
# 2026-11-29: wu beats wi with CTC delta > 4 on 77% of 671 tokens before a
# consonant, 48% of 97 before the article; F2 829 Hz against 1761 for bi-).
# It is a speaker variant, common in Cairo but not universal, so it is one
# switch: "wu" for this speaker (the voice default), "wi" for the textbook
# form. gen_lists.py reads it too (the fused و+ال forms and every words.tsv row
# whose و is the conjunction). A WRITTEN kasra (وِ) stays wi either way.
CONJ_WAW = "wu"

# ---------------------------------------------- the bi-yi- contraction
# The progressive 3ms بيـ + a CC-initial stem: textbook bi-ji-lʕab, but the
# ji- contracts in running Cairene speech and this speaker says bilʕab,
# biʃtaɣalu, bitkallim (data_vs_speech: bi+C heard 63%, biji 6%, n=123).
# "bi" = contracted (the voice default), "biji" = the full prefix. Before a
# CV stem the prefix is bi- already (بيقول biʔuːl). gen_lists.py applies the
# same choice to the words.tsv rows (the generated "prefixed imperfect" block
# writes bijiCC...). A loan spelled بيـ + CC reads bi-C as well, which is
# what it is (بيبسي bibsi, بيرلو birlu, بيدرو bidru) -- the biji- reading was
# the misparse.
BI_YI = "bi"

# Syllable-position default vowels (see _default_rules, context "syllable").
# L26: a written vowel that ends a consonant run -- long-vowel letters and ة.
# L27: a consonant that does NOT end a run: every consonant except ة, whose
# vowel is the preceding consonant's default one (ة (_ emits nothing).
L26 = ".L26 ا آ ى و ي ة"
L27 = ".L27 ب پ ڤ چ ژ گ ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ئ ؤ ء أ آ إ ه"
# L28: single-letter proclitics. و ف ب ل are written joined to the next word
# but are their own syllable (wi-, fa-, bi-, li-), so the consonant run of the
# host word starts after them: وكتب is wi-katab, not wik-tab. ه (future) and
# the imperfect prefixes ت ن ي أ are NOT here -- there the prefix consonant
# really is the first consonant of the run (ʔa-k-tib). The future ه is: هنعمل
# is ha-niʕ-mil, هتبقى ha-tib-ʔa. Before a CV stem its prefix vowel drops
# (هنروح han-ruːħ), which the two-letter rules in EXTRA_RULES handle.
PROCLITICS = "و ف ب ل ه"
L28 = ".L28 " + PROCLITICS
# L29: L27 without ت, for the final-syllable overrides of the boundary
# families. A word-final ت after consonants is the past-tense ending and the
# consonant before it is a coda (كنت kunt, عملت ʕamalt); those rules carry a
# literal ت, and a literal scores 5 points under a group in post-context, so
# the group rule must simply not match there.
L29 = ".L29 ب پ ڤ چ ژ گ ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ئ ؤ ء أ آ إ ه"
# L19: every letter, for the negation-prefix shapes "م + n letters + ش"
# (a fixed-length post-context is the only way espeak can look at the end
# of the word from its start).
L19 = ".L19 ا آ أ إ ى و ي ة ب پ ڤ چ ژ گ ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ئ ؤ ء ه"
# L31: L19 without the alefs, for the first letter after a negation م -- with
# an alef there the word starts with ما, and the ما rules own it (ماعرفش read
# as م + اعرفش gave ma-aʕrafʃ). L32: the imperfect prefixes that are not
# vowel letters, L33: the two that are.
L31 = ".L31 ى و ي ة ب پ ڤ چ ژ گ ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ئ ؤ ء ه"
L32 = ".L32 ت ن ب"
L33 = ".L33 و ي"
# L34: a final radical after which the Form V stem vowel is i (itkallim,
# itʕallim, itbaddil, itmaggid, itħassin); after the others -- r, the
# gutturals, the emphatics, q k g f -- it is a (itfarrag, itsˤarraf, itħarrak,
# itʔaxxar). Read off the 38 Form V stems in words.tsv: r 8/8 a, l 5/6 i,
# m 4/4 i, d 2/2 i, b 2/3 i, g f q 2/2 a.
L34 = ".L34 ل م ب د س ز ن ش ت ث ذ"
# L35: the imperfect prefix letters before the t- of Form V; L36: the
# progressive/future proclitics in front of them (بيتكلم, هتتكلم).
L35 = ".L35 ي ت ن"
L36 = ".L36 ب ه"
# L12: the long-vowel letters alone (L26 without ة), for "another long vowel
# follows".
L12 = ".L12 ا آ ى و ي"
# Single-letter groups. A literal letter in a pre-context scores LESS than a
# letter group there (ا) ب scored 90 against L26) ب at 97), so a rule that has
# to beat a group rule with the same shape must use a group too; ties go to
# the later rule.
L13 = ".L13 ا"
L14 = ".L14 ه"
# L15: L27 without ه, for faaAil -- a word-final ه after a consonant is ة
# (حاجه ħaːga), not the participle's last radical.
L15 = ".L15 ب پ ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ئ ؤ ء أ آ إ"
# L16: ا and و as long vowels, for the 3sg-suffix ه rule. ي is left out: the
# hollow-root feminine participles (عايزه ʕajza, خايفه xajfa, رايحه) are
# spelled with ه constantly and would all turn into -u.
L16 = ".L16 ا و"
# L17: ت alone, for the dative-clitic suffix rules (a literal letter in a
# pre-context scores under a group, see L13).
L17 = ".L17 ت"
# L18: ب alone, for the 1sg progressive (بعرف ba-ʕraf), see the ه rule.
L18 = ".L18 ب"

# Up to two optional diacritics: a letter can carry a shadda and a vowel.
D = "L21L21"
FOLD = {"ا": "L22", "ي": "L23", "ه": "L24"}


def optional_diacritic(word):
    """Word -> post-context string with an optional diacritic between letters."""
    return "L21".join(word)


# ---------------------------------------------- 2. consonant defaults
# The five MSA->Cairene consonant shifts. z[ is defined in phsource/ph_arz.
DEFAULTS = {
    "ث": "s",    # ث  /θ/ -> /s/  (learned reflex; see lexicon/README.md)
    "ج": "g",    # ج  /d͡ʒ/ -> /ɡ/
    "ذ": "z",    # ذ  /ð/ -> /z/
    "ظ": "z[",   # ظ  /ðˤ/ -> /zˤ/
    "ق": "?",    # ق  /q/ -> /ʔ/
}

# ---------------------------------------------- 3. definite article
# ar_rules hard-codes the assimilated consonant as an MSA phoneme, in five
# different groups (ا ب ف ك و). Three of the fourteen sun letters shift in
# Egyptian, so every one of those lines has to be regenerated.
# The exception reading, for the words listed in lexicon/*.tsv.
EXCEPTIONS = {
    "ق": ("qaf.tsv", "q"),     # keeps Classical /q/
    "ث": ("theh.tsv", "t"),    # inherited /t/
    "ذ": ("dhal.tsv", "d"),    # inherited /d/
    "ظ": ("zah.tsv", "dH"),    # inherited /dˤ/
}

SUN_ARZ = {
    "ت": "t",    # ت
    "ث": "s",    # ث   was T
    "د": "d",    # د
    "ذ": "z",    # ذ   was D
    "ر": "r",    # ر
    "ز": "z",    # ز
    "س": "s",    # س
    "ش": "S",    # ش
    "ص": "s[",   # ص
    "ض": "dH",   # ض
    "ط": "t[",   # ط   absent from the ال family upstream
    "ظ": "z[",   # ظ   was Z
    "ل": "l",    # ل
    "ن": "n",    # ن
}

# base family -> (group letter, [(spelling, P-count)], vowel part)
# The diacritised spellings are needed because rule matching is literal: the ل of
# بِالْ... is not reached by the pattern "بال".
# The sukun spellings carry moon-letter lines only: the ل of the article never
# takes a sukun before a sun letter, that is exactly the environment where it
# assimilates.
# The vowel is /i/, not MSA's /a/: the Cairene article is il-, as in
# القاهرة /ilqaːhira/. Every definite noun in the language runs through these.
ARTICLE = [
    # اَلْ is the normal fully-vocalised spelling and had no family at all, so it
    # fell through to the MSA fallback while الْ worked.
    ("ا", [("ال", 2), ("اَل", 3)], [("الْ", 3), ("اَلْ", 4)], "?i"),
    ("ب", [("بال", 3), ("بِال", 4)], [("بِالْ", 5)], "bi"),
    ("ف", [("فال", 3), ("فَال", 4)], [("فَالْ", 5)], "fi"),
    ("ك", [("كال", 3), ("كَال", 4)], [("كَالْ", 5)], "ki"),
    ("و", [("وال", 3), ("وَال", 4)], [("وَالْ", 5)], CONJ_WAW),
    # لل is the preposition ل fused with the article, and ar_rules has no
    # family for it at all -- للناس came out /lalanaːs/ rather than /linnaːs/.
    # It is spelled with one ل fewer than the others, so the article's own ل is
    # the second character and the sun-letter assimilation still applies.
    ("ل", [("لل", 2), ("لِل", 3)], [("لِلْ", 4)], "li"),
]

# Any existing article line with a real post-context. The bare "_) ال (P2 %al"
# fallback has an empty post-context and is deliberately left alone.
ART_LINE = re.compile(
    r"^\s*_\)\s*[بفكو]?[َِ]?الْ?\s*\("
    r"(?:L1[01]|[ء-ي]ّ?)P\d"
)


def article_exceptions(spellings, vowel):
    """Article lines for exception words beginning with a shifting sun letter.

    The sun-letter rule assimilates the article's ل to the letter's DEFAULT
    reflex while the stem, re-translated after the P<n> strip, takes the
    exception. The two disagree and the result is a cluster no Arabic variety
    has: الذهب came out /ʔizdahab/, الثاني /ʔistaːni/, الظهر /ʔizˤdˤuhr/.

    Only ث ذ ظ matter -- ق is a moon letter and does not assimilate.
    """
    out = []
    for letter, (name, exc) in sorted(SUN_EXCEPTIONS.items()):
        for word in exception_words(name):
            if not word.startswith(letter):
                continue
            ctx = optional_diacritic_ctx(word)
            for spell, p in spellings:
                out.append("      _) %s (%s%s  %s%s   // %s"
                           % (spell, ctx, "P%d" % p, vowel, exc, word))
    return out


def optional_diacritic_ctx(word):
    tok = lambda c: FOLD.get(c, c)
    return D.join(tok(c) for c in word) + D


def exception_words(name):
    return [w for w, _ in load_lexicon(name)]


# letter -> (lexicon file, the exception's phoneme) for the sun letters whose
# reflex shifts. ق is a moon letter, so it never assimilates.
SUN_EXCEPTIONS = {
    "ث": ("theh.tsv", "t"),
    "ذ": ("dhal.tsv", "d"),
    "ظ": ("zah.tsv", "dH"),
}


def article_block(spellings, sukun_spellings, vowel):
    out = []
    for spell, p in sukun_spellings:
        out.append("      _) %s (L11P%d  %s%s" % (spell, p, vowel, "l"))
    out.extend(article_exceptions(spellings, vowel))
    for spell, p in spellings:
        tag = "P%d" % p
        out.append("      _) %s (L10%s  %s" % (spell, tag, vowel))
        out.append("      _) %s (L11%s  %s%s" % (spell, tag, vowel, "l"))
        for letter, ph in SUN_ARZ.items():
            # Shadda variant first. Without it the article rule emits the
            # consonant AND .group <letter> emits a geminate for the shadda,
            # giving three consonants. Upstream ar has this variant for ش only,
            # which is why الشَّمْس is right there and الثَّقَافَة is not.
            out.append("      _) %s (%s%s%s  %s" % (spell, letter, SHADDA, tag, vowel))
            out.append("      _) %s (%s%s  %s%s" % (spell, letter, tag, vowel, ph))
    return out


# ---------------------------------------------- 4. misc line rewrites
# MSA /aw/ /aj/ are long monophthongs in Cairene. The a.u. / a.i. forms are the
# post-emphatic variants; ph_arabic has no dark e/o to map them onto, so they
# collapse to the plain monophthong and lose the vowel darkening. The
# coarticulation cue is gone but the phoneme is right, where a.u. was a diphthong
# and wrong on both counts. TODO: define e. / o. in ph_arz once there is a
# listening test to pick the formants against.
DIPHTHONG = {
    "au": "o:",     # fatha+waw   MSA /aw/ -> Cairene /oː/
    "ai": "e:",     # fatha+yeh   MSA /aj/ -> Cairene /eː/
    "a.u.": "o:",   # after a thick consonant
    "a.i.": "e:",
}

# ...but only in a CLOSED syllable. Cairene contracts /aw aj/ before a
# consonant, a sukun or a word boundary; before a vowel, and always across a
# geminate glide, they stay glides. Firing unconditionally broke the commonest
# words as soon as the text was vocalised -- قَوِي /ʔoːi/, سَيَّارَة /seːaːra/,
# زَيّ /zeː/, كُوَيِّس /kuːeːis/ -- while the bare spellings were right.
GLIDE_FALLBACK = {"o:": "aw", "e:": "aj"}
MONO_CONTEXTS = ["ْ", "C", "_"]


def load_lexicon(name):
    """lexicon/*.tsv -> [(word, note)], comments and blank lines dropped."""
    path = ROOT / "tools-arz" / "lexicon" / name
    out = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split("\t")
        out.append((parts[0].strip(), parts[-1].strip() if len(parts) > 2 else ""))
    return out


# Suffixes that ar_rules strips with an S-flag, written in the lexicon's
# normalised shape (ة -> ه). When one of these rules fires espeak re-translates
# the stem as a fresh word, so a rule anchored on the full form never gets a
# second chance: ديموقراطية matched at score 354, then ية (_S2 stripped and
# ديموقراط was translated with no exception rule in sight. Longest first.
SUFFIXES = ("هما", "كما", "يين", "يون", "يات", "يه", "ها", "هم", "هن", "ون",
            "ين", "وا", "كن", "ك", "ه", "ي")


# The article and the fused prepositions are removed by a P<n> rule, which
# re-translates the remainder as a fresh word -- so a lexicon entry written with
# its ال, as الفلق or القدس, is never seen again once ال is gone. The stripped
# form is generated too; its pre-context is unanchored, so it covers the
# prefixed spellings as well.
PROCLITICS = ("وال", "فال", "بال", "كال", "لل", "ال")


def proclitic_forms(word, i):
    out = [(word, i)]
    for pre in PROCLITICS:
        if word.startswith(pre) and i >= len(pre) and len(word) - len(pre) >= 3:
            out.append((word[len(pre):], i - len(pre)))
    return out


def stems(word, i):
    """`word` and every suffix-stripped form of it that still contains the
    target at index `i`.

    A stem ending at the target is fine -- its post-context is L21L21_, which
    anchors the word end, and the pre-context still discriminates: موسيق needs
    that rule, because espeak strips يين from موسيقيين and re-translates it. A
    stem that is *only* the target is not: with neither pre- nor post-context
    left it fires on every occurrence of the letter."""
    out, w = [word], word
    while True:
        for suf in SUFFIXES:
            # A short stem makes an over-broad rule: stripping ون from قانون
            # leaves قان, whose rule then fires on برتقان /burtuʔaːn/. Four
            # letters is the shortest stem that carries enough context.
            keeps_target = len(w) - len(suf) > i
            has_context = i > 0 or len(w) - len(suf) > i + 1
            if (w.endswith(suf) and keeps_target and has_context
                    and len(w) - len(suf) >= 4):
                w = w[: -len(suf)]
                out.append(w)
                break
        else:
            return out


def context_for(word, i):
    """Rule pre- and post-context for the target letter at index i of `word`.

    The pre-context is deliberately left unanchored so a fused proclitic
    (و ف ب ك ل ال ...) matches for free; the post-context is anchored with _
    so the rule fires on this word and not on anything that merely starts with
    it, which is what the lexicon means.
    """
    tok = lambda c: FOLD.get(c, c)
    pre = "".join(tok(c) + D for c in word[:i])
    post = D + "".join(tok(c) + D for c in word[i + 1:]) + "_"
    return pre, post


def exception_needs_vowel(form, i):
    """Does this exception rule have to supply the default vowel itself?

    An exception rule outscores the default-vowel rule -- 93 against 55 for
    ثلاثة -- and then emits a bare consonant, so the vowel simply vanishes:
    ثلاثة came out /tlaːt/, which is not a possible Cairene word. The exception
    has to do what "X (C" would have done. Group B (ا و ي) is excluded for the
    same reason it is there: those spell a long vowel of their own.
    """
    nxt = form[i + 1:i + 2]
    return bool(nxt) and nxt in CONSONANTS


def exception_block(letter, name, phoneme):
    seen, out, over = set(), [], []
    for word, note in load_lexicon(name):
        for i, c in enumerate(word):
            if c != letter:
                continue
            forms = [(f, j) for w, j in proclitic_forms(word, i)
                     for f in stems(w, j)]
            # The 3sg suffix ه used to be stripped by ه (_S1, which re-translated
            # the stem and gave an anchored exception rule its chance. The
            # silent-ه rule outscores it, so ذراعه no longer reaches the ذراع
            # rule. Generate the suffixed form directly instead.
            # Four letters, for the same reason the stems have a floor: العلق
            # strips to the 3-letter علق, and adding ه to that made it match
            # معلقة /maʕlaʔa/.
            forms += [(f + "ه", j) for f, j in list(forms)
                      if not f.endswith("ه") and len(f) >= 4]
            for form, j in forms:
                pre, post = context_for(form, j)
                # rule_pre[80] / rule_post[80] in compiledict.c are the parse
                # buffers for the raw text of each side, so a long word
                # silently overruns. Check rather than hope.
                if len(pre.encode("utf-8")) >= 80 or len(post.encode("utf-8")) >= 80:
                    over.append(form)
                    continue
                key = (pre, post)
                if key in seen:
                    continue
                seen.add(key)
                lhs = ("%s) %s (%s" % (pre, letter, post) if pre
                       else "%s (%s" % (letter, post))
                tag = word if form == word else "%s < %s" % (form, word)
                if exception_needs_vowel(form, j):
                    # Two variants. The default vowel is only supplied when the
                    # text does not write one: adding it unconditionally made
                    # قُرْآن come out /qaurʔaːn/, the rule's vowel on top of the
                    # damma. post[len(D):] drops the leading optional-diacritic
                    # pair so the consonant must follow immediately.
                    bare = post[len(D):]
                    lhs_bare = ("%s) %s (%s" % (pre, letter, bare) if pre
                                else "%s (%s" % (letter, bare))
                    out.append("      %-58s %-4s // %s"
                               % (lhs_bare, phoneme + DEFAULT_VOWEL, tag))
                    lhs_dia = ("%s) %s (L25%s" % (pre, letter, bare) if pre
                               else "%s (L25%s" % (letter, bare))
                    out.append("      %-58s %-4s // %s, written vowel"
                               % (lhs_dia, phoneme, tag))
                else:
                    out.append("      %-58s %-4s // %s" % (lhs, phoneme, tag))
    if over:
        sys.exit("gen_rules: context too long for rule buffers: " + ", ".join(over))
    return out


def rewrite_group_defaults(lines):
    """Replace the five-line body of each shifted .group with Egyptian output."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\.group (.)$", line.rstrip())
        if m and m.group(1) in DEFAULTS:
            letter, ph = m.group(1), DEFAULTS[m.group(1)]
            out.append(line)
            i += 1
            exc = EXCEPTIONS.get(letter)
            while i < len(lines) and lines[i].strip():
                # every body line is "<letter><diacritics> [(post)]  <phoneme>";
                # keep the left-hand side, swap the phoneme, keep gemination.
                body = lines[i]
                # swap the phoneme token in place so upstream's column
                # alignment survives
                # Anchored to the output column. Written as "last token" it
                # ate the post-context of a rule with an empty output --
                # "ق (_        " became "ق ?        " -- and the last word of
                # any comment line in the body.
                # The post-context group must be greedy-anchored or the regex
                # backtracks out of it when the output is empty, and eats it.
                mm = re.match(r"^\s*\S+(?:\s*\([^\s]+)?(?=\s)\s+(\S+)"
                              r"(\s*(?://.*)?)$", body)
                if mm is None:
                    out.append(body)
                    i += 1
                    continue
                old = mm.group(1)
                new = ph + ":" if old.endswith(":") else ph
                out.append(body[: mm.start(1)] + new + mm.group(2))
                i += 1
            if exc:
                out.append("")
                out.append("      // exceptions: %s" % exc[0])
                out.extend(exception_block(letter, *exc))
            continue
        out.append(line)
        i += 1
    return out


# Consonants, as SetArabicLetters() defines LETTERGP_C. ا و ي are group B and
# are excluded: there they mark a long vowel and the existing rules handle them.
CONSONANTS = "ب پ ت ة ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ئ ؤ ء أ آ إ ه".split()

# The vowel a consonant-before-consonant gets when no harakah says otherwise.
# Overridable from the command line so it can be A/B'd against tools-arz/vowels.py.
DEFAULT_VOWEL = "a"
# Post-context the default vowel fires on. Measured on wikipron's 590 words
# with tools-arz/vowels.py, so it does not need re-litigating:
#
#              vowelless  syllable count  vowels  whole word
#   C               0.0%           78.5%   45.3%       37.6%
#   CC              0.5%           79.7%   45.9%       37.1%
#   C-final         0.5%           78.5%   45.4%       36.8%
#
# CC (fire only where CCC would result) buys syllable count and loses whole
# words. C-final (suppress before a word-final consonant, so ألف is ʔalf not
# ʔalaf) loses more: Arabic CVCVC is common and كتب needs that last vowel to be
# katab. Plain C is the only one with no unspeakable output left, which is the
# property that matters most for a TTS front end.
DEFAULT_CONTEXT = "syllable"

# Tried and rejected: a rule geminating the final consonant of a two-letter
# word, on the grounds that أم /ʔumm/, حب /ħabb/ and ست /sitt/ are geminate
# roots whose shadda undiacritized text never writes. Measured, every one of
# the frequent cases -- كل حد عم بص رد ست صح نص عز خد -- is already right from
# its dictionary entry, the wikipron score did not move, and the rule's only
# two effects were regressions: لك /lak/ and لأ /laʔ/ are not geminates.


def _default_rules(context, ph, vowel, initial=None):
    """(pre-context, post-context, output, comment) for one consonant group."""
    if context == "CC":
        return [("", "CC", ph + vowel, "default vowel, only where CCC would result")]
    if context == "syllable":
        return _syllable_rules(ph, vowel, initial)
    rules = [("", "C", ph + vowel, "default vowel before a consonant")]
    # The geminate needs one too. "Xّ" is matched as a two-letter rule that
    # emits ph: and stops, so a following consonant was left with no vowel at
    # all: فضّل came out /fadˤdˤl/, كمّل /kamml/, برّه /barrh/ -- codas Cairene
    # cannot say. 175 corpus types, and corpus_sweep could not see any of them
    # because the output still contains a vowel earlier in the word.
    rules.append(("", "GEM", None, None))
    if context == "C-final":
        # Cairene tolerates a word-final cluster: ألف is ʔalf, not ʔalaf. This
        # rule is the more specific of the two and wins on score, suppressing
        # the insertion there.
        rules.append(("", "C_", ph, "no vowel before a word-final consonant"))
    return rules


# The it- of Forms V/VII/VIII is written اتـ and is a syllable of its own
# (it-ʕallim, it-xa-tˤaf-t), so the consonant run of the stem starts after
# it exactly as it does after a proclitic. Without this the ا counted as a
# vowel letter (L26) and the whole stem came out on the wrong parity:
# اتخطفت itxatˤfat for itxatˤaft, اتصدمت itsˤadmat for itsˤadamt.
IT = "_L13\u062a"
SYLLABLE_PRES = [pre + "C" * p for pre in ("_", "_L28", IT, "L26", "L25") for p in range(4)]


def boost_suffix_rules(lines):
    """Re-emit suffix rules that the syllable rules would otherwise outscore.

    هم (_S2 scores 78; a syllable rule such as L26C) ه (L27_ scores 101, so on
    كتابهم the suffix was no longer stripped and the stem lost its dictionary
    entry (kataːbham for kitaːbhum). Only suffixes whose second letter is a
    consonant compete -- ها نا ني ون ين have a vowel letter there. For each such
    rule, emit a twin carrying each syllable pre-context; the extra pre-context
    puts it ahead of the syllable rule with the same one.
    """
    out, i, added = [], 0, 0
    l27 = set(L27.split()[1:])
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\.group (.)$", line.rstrip())
        out.append(line)
        i += 1
        if not (m and m.group(1) in CONSONANTS):
            continue
        letter = m.group(1)
        body = []
        while i < len(lines) and lines[i].strip():
            body.append(lines[i])
            i += 1
        out.extend(body)
        for b in body:
            mm = re.match(r"^(\s*)(?:(\S+)\) )?(%s(\S)\S*)\s+\((N?)_S(\d)\s+(\S+)" % re.escape(letter), b)
            if mm and mm.group(4) in l27:
                indent, own, suffix, _, nosuf, n, ph = mm.groups()
                for pre in SYLLABLE_PRES:
                    if own:
                        # the rule's own pre-context replaces the consonant
                        # slot nearest the suffix; skip pre-contexts with none
                        if not pre.endswith("C"):
                            continue
                        pre = pre[:-1] + own
                    out.append("%s%-18s %-8s // suffix, boosted over the syllable rules"
                               % (indent, "%s) %s (%s_S%s" % (pre, suffix, nosuf, n), ph))
                    added += 1
    print("  suffix rules boosted: %d" % added)
    return out


def _syllable_rules(ph, vowel, initial=None):
    """Default vowel by position in the consonant run.

    Arabic syllables are CV, CVC and, word-finally, CVCC; there is no CC onset.
    So in a run of consonants between two written vowels (or a word boundary)
    the consonants alternate onset / coda, and only an onset needs a vowel the
    text does not write. Which parity is onset depends on how the run starts:

      from a word boundary     C1 V C2 . C3 V C4 . C5 V ...   odd positions
      after a written vowel    V C1 . C2 V C3 . C4 V ...      even positions

    The last consonant of a run is the onset of the written vowel that follows
    and gets nothing. A run that ends at the word boundary keeps the previous
    behaviour there: the consonant before the final one gets a vowel (كتب is
    katab, عارف is ʕaːrif), except after a harakah (بِنت is bint).

    The old rule gave every consonant before a consonant a vowel, which put a
    syllable inside every cluster: أحسن came out ʔaħasan, بعدين baʕadiːn,
    يسمعنا jisamaʕana -- the single largest error class in listening tests.

    Positions are read off the pre-context: '_' or a vowel (L26 letter, L25
    harakah) followed by 0-3 consonants. Deeper than that falls through to the
    plain default. ة is excluded from L27 so a consonant before it still takes
    the default vowel that ة itself does not emit.
    """
    V, bare = ph + vowel, ph
    # ar_rules gives some word-initial consonants their own vowel before a
    # consonant -- the imperfect prefixes _) ت (C ti, _) ن (C ni. The position-1
    # rule has the same score and would win as the later one, so it carries
    # that vowel instead of the default: نشوف stays niʃuːf.
    first = initial or V
    rules = []
    # (pre, vowel-at-even-position)
    for pre, even in (("_", True), ("_L28", True), (IT, True), ("L26", False), ("L25", False)):
        for p in range(4):
            ctx = pre + "C" * p
            on = (p % 2 == 0) == even
            # the imperfect-prefix vowel (ti-, ni-) is a *word-initial*
            # consonant's; after the it- of Form V/VII/VIII the same letter is
            # a root consonant, so that family takes the plain default.
            head = pre in ("_", "_L28")
            emit = first if (on and p == 0 and head) else (V if on else bare)
            # a consonant before a written geminate is always an onset (a
            # coda plus a geminate would be CCC): تفرّح ti-far-raħ, تأمّن
            rules.append((ctx, "L27\u0651", first if (p == 0 and head) else V,
                          "onset before a written geminate"))
            rules.append((ctx, "L27", emit,
                          "position %d after %s: %s" % (p + 1, {"_": "boundary", "_L28": "proclitic", IT: "it- prefix", "L26": "vowel letter", "L25": "harakah"}[pre],
                                                        "onset" if on else "coda")))
            # A و before a written ا is a glide, not a long vowel, so the
            # consonant in front of it is an onset like any other and needs its
            # vowel: دواب dawaːb, كوارع kawaːriʕ, نوادر nawaːdir, جوافة gawaːfa.
            # L27 excludes و, so nothing fired there and the class came out
            # with a CC onset (dwaːb, kwaːriʕ). The post-context reaches past
            # the ا to a letter, which keeps the 3pl -وا suffix (كتبوا
            # katabu) and the word-final او of دوا / هوا out of it.
            # L19 not L27: the letter after the ا is a ي in the -ات and -ين
            # plurals of a و-medial root (روايات, نوايا, دواوين, هوايات), and
            # L27 has no ي or و, so those kept the hiatus (ruːaːjaːt) while
            # the singular رواية was already riwaːja.
            rules.append((ctx, "\u0648L13L19", emit,
                          "position %d before a وا glide: %s" % (p + 1, "onset" if on else "coda")))
    # Final syllable: the consonant before a word-final one is an onset, except
    # after a harakah (bint) or at position 2 from a vowel letter (kitaːb-hum
    # keeps b as coda; that one already reads as coda by parity).
    for ctx in ("_C", "_CCC", "_L28C", "_L28CCC", IT + "C", IT + "CCC"):
        rules.append((ctx, "L29_", V, "onset of the final syllable"))
    for ctx in ("L26", "L25CC"):
        rules.append((ctx, "L27_", V, "onset of the final syllable"))
    # و is in L26 and L28 both, so on وعملت this family competed with the
    # proclitic one and beat its ت rule by a point. Exclude ت here too.
    rules.append(("L26CC", "L29_", V, "onset of the final syllable"))
    # A word-final ت after consonants is the past-tense 1sg/2sg (or 3sg fem)
    # ending, and the shape is CVCC / CVCVCC: كنت kunt, شفت ʃuft, عملت
    # ʕamalt, خلصت xallasˤt. The generic rules read these as kunat, ʕamalat.
    # Corpus: 2,084 tokens of bare CCCت, most of the CCCت+suffix ones are
    # verbs too (عملته, سمحتي); the -ة+suffix nouns this misreads (حضرتك,
    # كلمتك) are ~200. The literal ت outscores the L27 group by one point.
    for pre in ("_", "_L28", IT):
        rules.append((pre + "C", "\u062a_", bare, "-t past: CVCC"))
        rules.append((pre + "C", "L27\u062a_", V, "-t past: C2 is an onset"))
        rules.append((pre + "CC", "\u062a_", bare, "-t past: C3 is a coda"))
    # After a long vowel the same shape is CVːCVCC: قابلت ʔaːbilt, شاورت
    # ʃaːwirt, ساعدت saːʕidt.
    rules.append(("L26", "L27\u062a_", V, "-t past after a long vowel: C1 is an onset"))
    rules.append(("L26C", "\u062a_", bare, "-t past after a long vowel: C2 is a coda"))
    # faːʕil, the active participle: after a long ا the last syllable's vowel
    # is i -- حاسس ħaːsis, كاتب kaːtib, ساكن saːkin, راجل raːgil. L13 is ا
    # alone: a literal ا here loses to the L26 rule above; a group ties and,
    # being later, wins.
    rules.append(("L13", "L15_", ph + "i", "faaAil: i before the final consonant"))
    # ...but before a vowel-initial suffix that i elides: عايزين ʕajz-iːn,
    # عارفك ʕarf-ak, يساعدك jisaʕd-ak, متابعين mutabʕ-iːn. The suffix is
    # matched together with the consonant (no strip, so the stem never gets
    # its i back); the front end shortens the ا. Before a consonant-initial
    # suffix (نا هم كم ها) the i stays
    # in verbs (حاولنا ħaːwilna, ساعدهم saʕidhum) and in broken plurals
    # (مشاكلنا maʃakilna), so those get the elision only when the middle
    # letter is ي -- the glide participles (عايز, شايف, خايف, رايح, عايش)
    # have no verb reading: عايزها ʕajzaha, شايفينها ʃajfiːnha, عايزكم.
    # Not for ت: there the letter is usually a feminine ة before its suffix
    # (ساعتها saːʕit-ha, حاجته ħaːgt-u), which has its own rules.
    if bare not in ("t",):
        # (_L13L31: the و-initial participles reach here with their و already
        # stripped as a proclitic -- واقفين waʔfiːn, واخدين waxdiːn; ابن and
        # اسم with suffixes are rows)
        # Any position: verbs too (يساعدك jisaʕdak, أقابلك ʔaʔablak), nouns
        # of the CaCaːCiC shape (مشاكلك maʃaklak, حبايبك ħabajbak) and the
        # mu-/mit- participles (متابعين mutabʕiːn) -- the prefix vowel of
        # those comes from the م rules in EXTRA_RULES.
        for pre in ("L13L31",):
            for suf, out in (("ين", "i:n"), ("ك", "ak"), ("ينه", "i:nu"),
                             ("ينها", "i:nha"), ("ينك", "i:nak"), ("ينهم", "i:nhum")):
                rules.append((pre, "_", bare + out, "faaAil + vowel-initial suffix: the i elides", suf))
        for pre in ("_L31L13ي", "_L28L31L13ي"):
            for suf, out in (("ها", "aha"), ("نا", "ina"), ("كم", "ukum"), ("هم", "uhum")):
                rules.append((pre, "_", bare + out, "glide participle + suffix: the i elides", suf))
    # The 1sg future: هقدر is ha-ʔdar, هعمل ha-ʕmil, هكتب ha-ktib -- after
    # a bare ه the first stem consonant is a coda, not an onset as after the
    # other proclitics. The 1pl/2sg/3sg forms carry their own vowel through
    # the هن/هت/هي rules. Two following consonants, so a three-letter noun
    # (هدف hadaf) is untouched. L14 is ه alone; it ties with the L28 family
    # and wins as the later rule.
    rules.append(("_L14", "L27L27", bare, "1sg future: stem-initial coda"))
    # The 1sg progressive the same way: بعرف ba-ʕraf, بحلم ba-ħlam, بسمع
    # ba-smaʕ, ببعت ba-bʕat (the rules gave baʕaraf). A bi- + noun of that
    # shape (بسعر bi-siʕr) reads wrong instead; the frequent ones are in
    # words.tsv, and in the corpus the verbs outnumber them three to one.
    rules.append(("_L18", "L27L27", bare, "1sg progressive: stem-initial coda"))
    # ...and the consonant after that coda is the onset even before a final
    # ت: ببعت ba-bʕat, not babʕt (the past -t rule would make it a coda).
    rules.append(("_L18C", "\u062a_", V, "1sg progressive: onset before final -t"))
    # ...and before a geminate glide (ضيّع dˤaj-jaʕ, زوّد zaw-wid).
    rules.append(("", "\u064a\u0651", V, "onset before a geminate yeh"))
    rules.append(("", "\u0648\u0651", V, "onset before a geminate waw"))
    # After a shadda the syllable restarts: the next consonant is an onset
    # (فكّر fak-kar, ضيّع dˤaj-jaʕ) unless it closes on a final ت (فكّرت
    # fakkart). G is espeak's shadda group.
    # (espeak's own Xّ (C -> X:a rule supplies the vowel after a geminate)
    rules.append(("G", "\u062a_", bare, "coda before final -t after a geminate"))
    # A consonant before a waw glide (و followed by ي) is an onset: قوي is ʔawi,
    # طويلة tˤawiːla. Without this the و has no rule of its own to give it one.
    rules.append(("", "وي", V, "onset before a waw glide"))
    # G1. The t- prefix + three radicals is Form V, whose middle radical is
    # geminate: يتكلم jitkallim, يتحرك jitħarrak, بيتدخل bitdaxxal, هتتعلم
    # hatitʕallim, متعلم mitʕallim -- the rules gave the passive's single
    # consonant (itdaxal, bitganab), and for the imperfect a vowel pattern that
    # is neither (the passive is bitkisir). The passive (اتكتب itkatab) is the
    # other reading of the perfect; in the hand-diacritised Egyptian text the
    # t-prefixed imperfects are Form V on 435 tokens against 104 passive, and
    # the lexicon's t-prefixed rows 95 to 13, so Form V is the default and
    # the passives that matter are rows. Matched on the middle radical: its
    # pre-context is the prefix plus the first radical, its post-context the
    # last radical (L34: the stem vowel is i, otherwise a) and the word end,
    # or the 3pl -وا / 2fs -ي.
    if bare not in ("", None):
        # Not the perfect اتـ: there the passive (اتعمل itʕamal, اتكسر
        # itkasar, اتطرد ittˤarad) outnumbered Form V in the corpus tail
        # when this was tried, and the rules' itCaCaC already reads it. The
        # imperfect and the participle gave a non-word for both readings.
        tpre = ("_L35\u062aL27", "_L28L35\u062aL27",
                "_L36L35\u062aL27", "_L28L36L35\u062aL27", "_\u0645\u062aL27", "_L28\u0645\u062aL27")
        for pre in tpre:
            for end in ("_", "\u0648\u0627_", "\u064a_", "\u0629_"):
                rules.append((pre, "L27" + end, bare + bare + "a", "Form V: geminate middle radical, stem vowel a"))
                rules.append((pre, "L34" + end, bare + bare + "i", "Form V: geminate middle radical, stem vowel i"))
    rules.append(("", "GEM", None, None))
    rules.append(("", "C", V, "default vowel before a consonant"))
    return rules


def add_default_vowels(lines, vowel, context="C"):
    """Give every consonant followed by another consonant a default vowel.

    espeak's Arabic reads short vowels off the harakat and cannot restore them,
    so on undiacritized text -- which is what this project actually has -- it
    emits bare consonant clusters: 9% of corpus tokens come out with no vowel
    at all, including ده, مش and لسه. fa_rules solves exactly this with
    `ب (L03  ba`, a default vowel before a consonant.

    A harakah between the two letters means the post-context C does not match,
    so this never fires on vocalised text and never overrides a written vowel.
    """
    out, i, added = [], 0, 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\.group (.)$", line.rstrip())
        if not (m and m.group(1) in CONSONANTS):
            out.append(line)
            i += 1
            continue
        letter = m.group(1)
        out.append(line)
        i += 1
        body, bare, initial = [], None, None
        while i < len(lines) and lines[i].strip():
            body.append(lines[i])
            mm = re.match(r"^(\s*)%s\s+(\S+)\s*(?://.*)?$" % re.escape(letter), lines[i])
            if mm and bare is None:
                bare = (mm.group(1), mm.group(2))
            mi = re.match(r"^\s*_\) %s \(C\s+(\S+)" % re.escape(letter), lines[i])
            if mi:
                initial = mi.group(1)
            body.append if False else None
            i += 1
        out.extend(body)
        # آ already carries its vowel (?a:), so appending the default one gives
        # قرآن -> qur?a:an, a spurious extra syllable in every word with آ
        # before a consonant. Skip any group whose bare phoneme is already
        # vowel-final.
        if bare and not re.search(r"[aiueo]:?$", bare[1]):
            indent, ph = bare
            for rule in _default_rules(context, ph, vowel, initial):
                pre, ctx, emit, why = rule[:4]
                # an optional fifth element: letters matched (consumed) together
                # with this one, so a suffix rule cannot strip them afterwards
                extra = rule[4] if len(rule) > 4 else ""
                if ctx == "GEM":
                    out.append("%s%s\u0651 (C%s%s:%s   // default vowel after a geminate"
                               % (indent, letter, " " * 7, ph, vowel))
                    continue
                lhs = ("%s) %s%s (%s" % (pre, letter, extra, ctx)) if pre else ("%s%s (%s" % (letter, extra, ctx))
                out.append("%s%-18s %-8s // %s" % (indent, lhs, emit, why))
            added += 1
    print("  default vowel %r before %s added to %d consonant groups"
          % (vowel, context, added))
    return out


# Cairene has no word-final long vowels: إذا is /ʔiza/, ذكي /zaki/, قوي /ʔawi/,
# ابو /abu/. espeak produces them from four groups at once (ا و ي ى, each with a
# plain, an L30 and two post-emphatic variants), so the shortening is added as a
# more specific (_ variant of every rule that ends in a long vowel and has no
# post-context of its own.
# Letters and marks that can spell a long vowel: the three vowel letters, alef
# maksura, and the harakat that combine with them (fatha+alef, damma+waw,
# kasra+yeh). Matching on the rule's letters rather than on its group is what
# reaches تَانِي, whose final iː comes from the kasra+yeh rule in the diacritic
# group rather than from .group ي.
VOWEL_SPELLING = set("اويى" + "\u064B\u064C\u064D\u064E\u064F\u0650\u0652\u0670")

RULE = re.compile(r"^(\s*)((?:\S+\)\s*)?)(\S+)(\s+)(\S*[aiu]\.?):\s*(//.*)?$")


# Extra rules appended to a group, as (group, rule text, comment).
EXTRA_RULES = [
    # A vowel letter before an alef is the onset of the next syllable, not a
    # long vowel of its own: مليان is /maljaːn/, not /maliːaːn/, and سوبيا is
    # /subja/. ar_rules has the mirror rule (ا) و -> w) but not this one.
    # The pre-context has to be carried along: a bare "ي (ا" scores 57 against
    # the 62 of "L30) ي", so the long-vowel rule wins and the glide never fires.
    ("ي", "L30) ي (ا", "j", "glide before alef, not a long vowel"),
    ("ي", "F) ي (ا", "j", "glide before alef, after a thick consonant"),
    ("ي", "FG) ي (ا", "j", "glide before alef, after a thick consonant + shadda"),
    # The waw glide needs the alef to be followed by something. A word-final
    # وا is the verbal plural ending -- كتبوا is /katabu/ -- and the glide rule
    # outscored it (83 against 78), turning it into /katabwa/. ي does not have
    # this problem: a word-final يا really is a glide, as in سوبيا /subja/.
    # The same before ي: طويلة is tˤa-wiː-la, قوي ʔa-wi. The thick-letter
    # variant matters most -- F) و read طويلة as tˤoːila.
    ("و", "L30) و (ي", "w", "glide before yeh, not a long vowel"),
    ("و", "F) و (ي", "w", "glide before yeh, after a thick consonant"),
    ("و", "FG) و (ي", "w", "glide before yeh, after a thick consonant + shadda"),
    # ...but a word-INTERNAL وا is a glide too: the -ات plural and the -ين
    # plural of a و-medial root put a consonant after the alef, which the
    # word-final verbal plural (كتبوا) never does. The singulars were already
    # right by the ا) و mirror rule in ar_rules -- رواية riwaːja, هواية
    # hiwaːja -- and only the plurals came out with the hiatus: روايات was
    # ruːaːjaːt, نوايا nuːaːja, دواوين duːaːwiːn.
    # The mirror of the وا glide, one letter further in: a ي before a
    # non-final و is the middle radical of a hollow root in its CuCuːC broken
    # plural (عيوب ʕujuːb, خيوط xujuːtˤ, طيور tˤujuːr) and the /j/ of a -ium
    # /-ior loan (بريميوم, بكالوريوس, ألمونيوم). Both wanted a glide; the
    # long-vowel rule gave the hiatus ʕiːuːb, bariːmiːuːm. Word-initial يو
    # (يوم, يوسف) is out of reach: the pre-context needs a consonant.
    # L27 not L19 after the و: the و has to be the long vowel of the syllable,
    # so a real consonant must follow it. Where the و is itself a glide -- كيوي
    # kiːwi, هيواجهك hajwaːgihak, الآسيوية ilʔaːsiwijja -- both letters would
    # have gone to glides and left a kjwi cluster.
    ("ي", "L30) ي (وL27", "j", "glide before a waw long vowel"),
    ("ي", "F) ي (وL27", "j", "glide before a waw long vowel, after a thick consonant"),
    ("ي", "FG) ي (وL27", "j", "glide before a waw long vowel, thick consonant + shadda"),
    ("و", "L30) و (اL19", "w", "glide before a non-final alef"),
    ("و", "F) و (اL19", "w", "glide before a non-final alef, after a thick consonant"),
    ("و", "FG) و (اL19", "w", "glide before a non-final alef, thick consonant + shadda"),
    ("ي", "و) ي", "i:", "long vowel after a waw glide"),
    ("ي", "و) ي (_", "i", "no long vowel word-finally"),
    # The active participle of a hollow root: شايف ʃaːjif, نايم naːjim, عايز
    # ʕaːjiz. ا) ي is the glide, and the final consonant needs its vowel; the
    # rule for that lives in the consonant groups and cannot see a ي before
    # it. L27 not C, so عايزة (ʕajza) keeps its ة reading.
    ("ي", "ا) ي (L27_", "ji", "hollow-root participle: glide plus vowel"),
    # The conjunction و as a prefix rule: strip it and look the rest up, so
    # وبتاع gets the lexicon's bitaːʕ (it was wibataːʕ by the rules) and
    # وشغل the lexicon's ʃuɣl. A whole-word dictionary hit still comes first,
    # so ولد, وقت, وحش are unaffected. Only و: ف/ب/ل-initial roots are far too
    # common (فكرة, بيت, لعب) to strip on sight.
    ("و", "_) و (CP1", CONJ_WAW, "conjunction: strip and re-translate the host"),
    ("و", "_) و (اP1", "w", "conjunction before a vowel-initial host"),
    # ...but a WRITTEN hamza is a consonant, and w + ʔ is a CC onset Cairene
    # cannot say: وأشوف came out wʔaʃuːf, وأكيد wʔakˈiːd. The conjunction keeps
    # its vowel there (wiʔaʃuːf), which is also what the front end's
    # proclitic-glottal rule expects to see. 136 hits in a 3,000-sentence scan.
    ("و", "_) و (أP1", CONJ_WAW, "conjunction before a hamza-initial host"),
    ("و", "_) و (إP1", CONJ_WAW, "conjunction before a hamza-initial host"),
    ("و", "_) و (يP1", CONJ_WAW, "conjunction before a ي-initial host (ويبقى wi-jibʔa)"),
    ("و", "_) و (وP1", CONJ_WAW, "conjunction before a و-initial host (وواحد wi-waːħid)"),
    # Vocalised spellings: وِبِاللِّيل is wi + بِاللِّيل, وَأنا wa + أنا. The
    # harakah goes with the و, so strip both (P2) and let the host's own
    # article family or lexicon reading apply.
    ("و", "_) وِ (CP2", "wi", "conjunction with a written kasra"),
    ("و", "_) وِ (اP2", "wi", "conjunction with a written kasra"),
    ("و", "_) وَ (CP2", "wa", "conjunction with a written fatha"),
    ("و", "_) وَ (اP2", "wa", "conjunction with a written fatha"),
    ("و", "_) وَ (أP2", "wa", "conjunction with a written fatha"),
    # The dative/directional ل the same way (لبرشلونة li-barʃiluːna, لمصر
    # li-masˤr, لبكرة li-bukra). Measured on the 400 most frequent ل-initial
    # corpus words: ~150 improved, 6 ل-initial roots regressed and went into
    # words.tsv. L27 not C: the C group scores 19, L27 20, and the boundary
    # parity rule for ل uses L27 -- a tie that the later rule (this one) wins.
    ("ل", "_) ل (L27P1", "li", "dative ل: strip and re-translate the host"),
    # Cairene keeps one long vowel per word, the stressed one; a long vowel
    # before another long vowel shortens: حاجات ħagaːt, كتابين kitabeːn,
    # مفاتيح mafatiːħ, فاهمين fahmiːn. The second one has to be followed by a
    # consonant: a word-final ا/ي/و is short itself, so باشا keeps baːʃa.
    ("ا", "L30) ا (CL12L27", "a", "shortens before a later long vowel"),
    ("ا", "F) ا (CL12L27", "a.", "shortens before a later long vowel"),
    ("ا", "FG) ا (CL12L27", "a.", "shortens before a later long vowel"),
    ("ي", "L30) ي (CL12L27", "i", "shortens before a later long vowel"),
    ("ي", "F) ي (CL12L27", "i", "shortens before a later long vowel"),
    ("ي", "FG) ي (CL12L27", "i", "shortens before a later long vowel"),
    ("و", "L30) و (CL12L27", "u", "shortens before a later long vowel"),
    ("و", "F) و (CL12L27", "u", "shortens before a later long vowel"),
    ("و", "FG) و (CL12L27", "u", "shortens before a later long vowel"),
    # A long vowel shortens before a consonant cluster -- Cairene has no CVːCC
    # syllable: عارفة is ʕarfa, كتابهم kitabhum, حبيبتي ħabibti, قابلت ʔabilt,
    # شايفة ʃajfa. "Cluster" here means the next consonant is a coda: followed
    # by another consonant and then a vowel letter, ة, or a third consonant
    # (the syllable rules give it no default vowel there). A final CC (لاعب
    # laːʕib) is not one -- its first consonant takes the final-syllable vowel.
    # The glide reading of a following ي/و counts as the first consonant.
    ("ا", "L30) ا (CCL26", "a", "long vowel shortens before a cluster"),
    ("ا", "L30) ا (CCC", "a", "long vowel shortens before a cluster"),
    ("ا", "F) ا (CCL26", "a.", "long vowel shortens before a cluster"),
    ("ا", "F) ا (CCC", "a.", "long vowel shortens before a cluster"),
    ("ا", "FG) ا (CCL26", "a.", "long vowel shortens before a cluster"),
    ("ا", "FG) ا (CCC", "a.", "long vowel shortens before a cluster"),
    ("ي", "L30) ي (CCL26", "i", "long vowel shortens before a cluster"),
    ("ي", "L30) ي (CCC", "i", "long vowel shortens before a cluster"),
    ("ي", "F) ي (CCL26", "i", "long vowel shortens before a cluster"),
    ("ي", "F) ي (CCC", "i", "long vowel shortens before a cluster"),
    ("ي", "FG) ي (CCL26", "i", "long vowel shortens before a cluster"),
    ("ي", "FG) ي (CCC", "i", "long vowel shortens before a cluster"),
    ("و", "L30) و (CCL26", "u", "long vowel shortens before a cluster"),
    ("و", "L30) و (CCC", "u", "long vowel shortens before a cluster"),
    ("و", "F) و (CCL26", "u", "long vowel shortens before a cluster"),
    ("و", "F) و (CCC", "u", "long vowel shortens before a cluster"),
    ("و", "FG) و (CCL26", "u", "long vowel shortens before a cluster"),
    ("و", "FG) و (CCC", "u", "long vowel shortens before a cluster"),
    ("ا", "L30) ا (يCL26", "a", "shortens before a glide plus cluster"),
    ("ا", "L30) ا (يCC", "a", "shortens before a glide plus cluster"),
    ("ا", "L30) ا (وCL26", "a", "shortens before a glide plus cluster"),
    ("ا", "L30) ا (وCC", "a", "shortens before a glide plus cluster"),
    ("ا", "F) ا (يCL26", "a.", "shortens before a glide plus cluster"),
    ("ا", "F) ا (يCC", "a.", "shortens before a glide plus cluster"),
    ("ا", "F) ا (وCL26", "a.", "shortens before a glide plus cluster"),
    ("ا", "F) ا (وCC", "a.", "shortens before a glide plus cluster"),
    ("ا", "FG) ا (يCL26", "a.", "shortens before a glide plus cluster"),
    ("ا", "FG) ا (يCC", "a.", "shortens before a glide plus cluster"),
    ("ا", "FG) ا (وCL26", "a.", "shortens before a glide plus cluster"),
    ("ا", "FG) ا (وCC", "a.", "shortens before a glide plus cluster"),
    ("و", "L30) و (اC", "w", "glide before alef, not a long vowel"),
    ("و", "F) و (اC", "w", "glide before alef, after a thick consonant"),
    ("و", "FG) و (اC", "w", "glide before alef, after a thick consonant + shadda"),
    # Egyptian writes ة as a bare ه constantly -- جبنه, شقه, حاجه, بابه -- so a
    # word-final ه after a consonant is nearly always the feminine ending and
    # not /h/. After a long vowel it is a real h (فيه, ليه), and the words where
    # it is the 3sg suffix are in lexicon/words.tsv, which beats a rule.
    # Emitting "a" here would double it: the preceding consonant already took a
    # default vowel because ه is itself in group C. Silent is what ة does.
    # Tried and rejected: reading a word-final ه as the 3sg /-u/ rather than
    # silencing it. 63% of the corpus's ه-final tokens never appear spelled
    # with ة, so the suffix reading looked like the majority case -- but the
    # frequent ones (كده إيه فيه ليه إنه عنده) are all in words.tsv already,
    # and among what is left the feminine nouns dominate. Measured: wikipron
    # whole word 47.5% -> 47.1%, corpus gold unchanged, and حاجه/شقه/جبنه all
    # break. Silent stays.
    ("ه", "C) ه (_", "", "word-final ه after a consonant is ة, not /h/"),
    # ...except after ت, where it is always the 3sg suffix: a verb's object
    # (عملته ʕamaltu, سمعته) or a possessive on an -ة noun written -ته (حاجته
    # ħagtu, فرصته). Strip it so the stem's past-tense ت rules apply.
    ("ه", "L17) ه (N_S1", "u", "3sg suffix after ت"),
    # A word-final ه after a long ا/و plus one consonant is the 3sg suffix:
    # بابه baːbu, راسه raːsu, قاله ʔaːlu, أشوفه ʔaʃuːfu, بيقوله bijʔuːlu,
    # كلامه kalaːmu. Corpus mining: of the ه-final types whose stem also
    # appears with ها/هم/ك and never with ة, this shape is 40% of tokens. The
    # ة-nouns of the same shape that the corpus writes with ه (حاجه, ساعه,
    # صوره) are in words.tsv, and a list hit comes first.
    ("ه", "L16C) ه (N_S1", "u", "3sg suffix after a long vowel + consonant"),
    # The sound plural + object: عايزينه ʕajziːnu, عارفينه, محتاجينه.
    ("ه", "ين) ه (N_S1", "u", "3sg suffix after the -iin plural"),
    # ar_rules strips only ها and هم as pronoun suffixes. The rest of the
    # paradigm was left to the syllable rules, which put the suffix inside the
    # stem's syllabification: دخلنا came out daxlana, بحبكم baħabkam. Strip
    # them too, so the stem is re-translated as its own word (دخل daxal,
    # بحب baħibb). A stem-final CC before the suffix (شكل+هم) is repaired in
    # the TTS front end (CCC -> CCuC before hum/kum, CCiC otherwise).
    # Only after a consonant: after a vowel letter the letters are the stem's
    # own (تاني taːni, جينا giːna, بصينا basˤeːna) and stripping them left
    # a two-letter stem with a short vowel (tani).
    ("ن", "L27) نا (N_S2", "na", "1pl suffix: دخلنا daxal-na"),
    ("ن", "L27) ني (N_S2", "ni", "1sg object: سألني saʔal-ni"),
    ("ك", "L27) كم (N_S2", "kum", "2pl suffix: بحبكم baħibb-kum"),
    # The dative clitic after a past-tense ت takes the epenthetic vowel on
    # its ل: جبتلك gibt-ilak, قلتلي ʔult-ili, عملتلك ʕamalt-ilak.
    ("ل", "L17) لك (N_S2", "ilak", "dative + 2sg after past -t"),
    ("ل", "L17) له (N_S2", "ilu", "dative + 3sg after past -t"),
    ("ل", "L17) لي (N_S2", "ili", "dative + 1sg after past -t"),
    ("ل", "L17) لها (N_S3", "ilha", "dative + 3sgf after past -t"),
    ("ل", "L17) لهم (N_S3", "iluhum", "dative + 3pl after past -t"),
    ("ل", "L17) لكم (N_S3", "ilukum", "dative + 2pl after past -t"),
    ("ل", "L17) لنا (N_S3", "ilna", "dative + 1pl after past -t"),
    # The negation circumfix ما...ش / م...ش: the final ش is a suffix, not the
    # onset of a last syllable -- ماخدش is ma-xad-ʃ, ماعرفتش ma-ʕrift-ʃ
    # (maʕraftiʃ once the front end breaks the cluster), ماقدرش maʔadarʃ.
    # Without the strip every one came out with a vowel before the ʃ:
    # maxdaʃ, maʕraftaʃ, maʔdaraʃ (66 corpus types, 756 tokens). Consonant
    # pre-context, so عيش, قماش, مفيش (long vowel + ش) are untouched.
    ("ش", "L27) ش (N_S1", "S", "negation suffix -ʃ"),
    # The past -t of a derived-form perfect (A12). Without a strip the parity
    # rules count the ت as a stem letter and put the stem's last vowel after
    # the final radical: اعتذرت came out aʕtazrat, انبسطت anbasˤtˤat,
    # استخدمت astaxdamat -- not a reading of anything (the 1s/2ms is
    # iʕtazart, the 3fs iʕtazarit). Stripped, the stem is re-translated as the
    # bare verb (اعتذر iʕtazar, استخدم istaxdim) and the -t added: the 1s/2ms
    # reading, which is what espeak emits for every bare ت-final perfect (the
    # speaker: -t on ~85% of 155 such tokens in the audit sample, -it ~12%,
    # CTC; arz_frontend's gender.py turns -t into -it/-ti from context).
    # ا + four letters (Forms VII, VIII, and V with ات) and است + three
    # (Form X); a proclitic in front is fine.
    ("ت", "_اL27L27L27L27) ت (N_S1", "t", "past -t on a Form V/VII/VIII perfect"),
    ("ت", "_إL27L27L27L27) ت (N_S1", "t", "past -t on a Form VII/VIII perfect"),
    ("ت", "_L28اL27L27L27L27) ت (N_S1", "t", "past -t on a Form V/VII/VIII perfect, after و/ف"),
    ("ت", "_استL27L27L27) ت (N_S1", "t", "past -t on a Form X perfect"),
    ("ت", "_L28استL27L27L27) ت (N_S1", "t", "past -t on a Form X perfect, after و/ف"),
    # C + و/ي + C + ت is a Form II perfect of a hollow root -- زودت zawwid-t,
    # عيطت ʕajjatˤ-t, فوتت fawwit-t, ضيقت dˤajjaʔ-t -- whose stem the rules
    # already read right (زود zawwid); unstripped, the parity rules gave the
    # non-word CuːCat / CiːCat (zˈuːdat, ʕˈiːtˤɑt). The plene-spelled Form I
    # hollow 1s (شوفت ʃuft, روحت ruħt, قومت ʔumt) are rows.
    # G1. The feminine of a م-initial participle: ممتازة, مفيدة, متاحة,
    # محتاجة, متعلمة came out mamtaːza, mafiːda, mataːħa -- the masculine is a
    # lexicon row (ممتاز mumtaːz) that the feminine never reached, because ة
    # is no suffix and the rules read the م as ma-. For the participle shapes
    # (م C ا C, م C ي C, م C C ا C) strip the ة and
    # re-translate the stem, so a listed masculine gives its reading + a and an
    # unlisted one reads exactly as it did. These shapes take no elision before
    # the -a (mumtaːza, mufiːda); the participles that do -- faaʕil, Form III,
    # and the Form VII/VIII مـCtaCiC (مقتنعة muʔtanʕa, منتشرة muntaʃra) --
    # have other shapes and are left alone.
    ("ة", "_مL27L13L27) ة (N_S1", "a", "participle + ة: م C ا C"),
    ("ة", "_مL27يL27) ة (N_S1", "a", "participle + ة: م C ي C"),
    ("ة", "_مL27L27L13L27) ة (N_S1", "a", "participle + ة: م C C ا C"),
    ("ة", "_L28مL27L13L27) ة (N_S1", "a", "participle + ة after و/ف"),
    ("ة", "_L28مL27يL27) ة (N_S1", "a", "participle + ة after و/ف"),
    ("ة", "_L28مL27L27L13L27) ة (N_S1", "a", "participle + ة after و/ف"),
    ("ت", "_L27L33L27) ت (N_S1", "t", "past -t on a Form II hollow perfect"),
    ("ت", "_L28L27L33L27) ت (N_S1", "t", "past -t on a Form II hollow perfect, after a proclitic"),
    # ...but the verb before the ش usually ends in a suffix of its own, and the
    # consonant-only pre-context above never sees those: عملوش, عملناش,
    # عرفهاش, قلتلكش came out with the stem misread (ʕamluːʃ, ʕamlanaːʃ,
    # ʕamlatha:ʃ) because nothing stripped the tail and the parity rules
    # counted the suffix letters as stem. Each frequent suffix gets its
    # negated twin: strip suffix+ش together, re-translate the stem, emit the
    # suffix with the lengthened final vowel Cairene gives it before -ʃ
    # (ʕamal-uːʃ, ʕamal-naːʃ, ʕiruf-huːʃ, ʔult-ilakʃ).
    ("و", "L27) وش (N_S2", "u:S", "negated 3pl: عملوش ʕamal-uːʃ"),
    ("و", "L27) وهاش (N_S4", "u:ha:S", "negated 3pl + 3sgf object"),
    ("و", "L27) وهوش (N_S4", "u:hu:S", "negated 3pl + 3sg object"),
    ("و", "L27) ونيش (N_S4", "u:ni:S", "negated 3pl + 1sg object"),
    ("و", "L27) وكش (N_S3", "u:kS", "negated 3pl + 2sg object"),
    ("ن", "L27) ناش (N_S3", "na:S", "negated 1pl: عملناش ʕamal-naːʃ"),
    ("ن", "L27) نيش (N_S3", "ni:S", "negated 1sg object: كلمنيش kallim-niːʃ"),
    ("ه", "L27) هاش (N_S3", "ha:S", "negated 3sgf object: عرفهاش"),
    ("ه", "L27) هوش (N_S3", "hu:S", "negated 3sg object: عرفهوش"),
    ("ه", "L27) همش (N_S3", "humS", "negated 3pl object: عرفهمش"),
    ("ك", "L27) كيش (N_S3", "ki:S", "negated 2sgf object: عندكيش"),
    ("ت", "L27) توش (N_S3", "tu:S", "negated past -t + 3sg object / 2pl: عملتوش"),
    ("ل", "L17) لكش (N_S3", "ilakS", "negated dative + 2sg after past -t: قلتلكش"),
    ("ل", "L17) لوش (N_S3", "ilu:S", "negated dative + 3sg after past -t: قلتلوش"),
    ("ل", "L17) ليش (N_S3", "ili:S", "negated dative + 1sg after past -t: قلتليش"),
    ("ل", "L17) لهاش (N_S4", "ilha:S", "negated dative + 3sgf after past -t"),
    ("ل", "L17) لهمش (N_S4", "iluhumS", "negated dative + 3pl after past -t"),
    ("ل", "L17) لكمش (N_S4", "ilukumS", "negated dative + 2pl after past -t"),
    ("ل", "L17) لناش (N_S4", "ilna:S", "negated dative + 1pl after past -t"),
    # The negation prefix ما / م. The parity rules cannot know where the stem
    # starts, so متنساش came out ma-t-nasaːʃ, مايلعبش ma-j-lʕabʃ and مخلصناش
    # read its stem as the participle muxlisˤ. Strip the prefix and
    # re-translate the verb (tinsaːʃ, jilʕabʃ, xallasˤnaːʃ). The only thing
    # that tells a fused negation from a ما-initial name (مايل, ماتريكس) or a
    # m-participle (متأكد, متوحش) is the final ش, so the post-context spells
    # out the whole word: 2-7 letters then ش after ما, 3-7 after م. Rows
    # (ماتش, مافيش, مش) are looked up before any rule. The b flag matters:
    # without it espeak "confirms" a prefix by first removing any suffix and
    # re-matching, and once ناش is gone this rule no longer matches, so the
    # prefix was dropped and مخلصناش read its stem as the participle مخلص.
    # Three consonants then ش is the bare 3sg.m past, and there the old
    # parity reading was the Cairene one -- ما + CVCVC + ʃ contracts to
    # ma-CCVCʃ (ماعرفش maʕrafʃ, ماقدرش maʔdarʃ, ماكملش makmalʃ) -- so that
    # shape is left alone; three letters with a vowel letter among them
    # (مابقاش ma-baʔaːʃ) and every longer shape are stripped.
    # Three consonants then ش is the bare 3sg.m past, and there the old
    # parity reading was the Cairene one -- ما + CVCVC + ʃ contracts to
    # ma-CCVCʃ (ماعرفش maʕrafʃ, ماقدرش maʔdarʃ, ماكملش makmalʃ) -- so that
    # shape is left alone unless it starts with an imperfect prefix (ماتحطش
    # ma-tiħutˤtˤʃ, مابحبش ma-baħibbʃ); three letters with a vowel letter
    # among them (مابقاش ma-baʔaːʃ) and every longer shape are stripped.
    ("م", "_) ما (L26L19L19ش_P2k", "ma", "negation ما + 3 letters + ش"),
    ("م", "_) ما (L19L26L19ش_P2k", "ma", "negation ما + 3 letters + ش"),
    ("م", "_) ما (L19L19L26ش_P2k", "ma", "negation ما + 3 letters + ش"),
    ("م", "_) ما (L32L27L27ش_P2k", "ma", "negation ما + 3 letters + ش"),
    ("م", "_) ما (L19L19ش_P2k", "ma", "negation ما + 2 letters + ش"),
    ("م", "_) ما (L19L19L19L19ش_P2k", "ma", "negation ما + 4 letters + ش"),
    ("م", "_) ما (L19L19L19L19L19ش_P2k", "ma", "negation ما + 5 letters + ش"),
    ("م", "_) ما (L19L19L19L19L19L19ش_P2k", "ma", "negation ما + 6 letters + ش"),
    ("م", "_) ما (L19L19L19L19L19L19L19ش_P2k", "ma", "negation ما + 7 letters + ش"),
    ("م", "_) م (L33L19L19ش_P1k", "ma", "negation م + 3 letters + ش"),
    ("م", "_) م (L31L26L19ش_P1k", "ma", "negation م + 3 letters + ش"),
    ("م", "_) م (L31L19L26ش_P1k", "ma", "negation م + 3 letters + ش"),
    ("م", "_) م (L32L27L27ش_P1k", "ma", "negation م + 3 letters + ش"),
    ("م", "_) م (L31L19L19L19ش_P1k", "ma", "negation م + 4 letters + ش"),
    ("م", "_) م (L31L19L19L19L19ش_P1k", "ma", "negation م + 5 letters + ش"),
    ("م", "_) م (L31L19L19L19L19L19ش_P1k", "ma", "negation م + 6 letters + ش"),
    ("م", "_) م (L31L19L19L19L19L19L19ش_P1k", "ma", "negation م + 7 letters + ش"),
    # After a long ا the ية / يات ending is a glide, not the nisba: المراية
    # maraːja, حكايات ħikaːjaːt, كوبايات (the ية (_S2 rule gave maraijja).
    ("ي", "L13) ية (_", "ja", "-aaya: glide after a long alef"),
    # Vocalised text. A nisba before the tanween is -ijjan (شخصيًا
    # ʃaxsˤijjan, رسميًا, حاليًا); the ًا strip left ʃaxsˤi + an.
    ("ي", "ي (ًا", "ij:", "nisba before tanween-alef"),
    ("", "ي) ًا (_", "an", "tanween after a nisba: no strip, the ي rule above gives ijj"),
    # A shadda on a glide after a consonant is a geminate glide, not a long
    # vowel: ضيّع dˤajjaʕ, زوّد zawwid, ميّة mijja, ليّا lijja (the ar_rules
    # reading was diːʕ, zuːd, miː).
    ("ي", "L30) يّ", "j:", "geminate glide"),
    ("ي", "F) يّ", "j:", "geminate glide after a thick consonant"),
    ("ي", "L30) يّ (C", "j:a", "geminate glide + default vowel before a consonant (ضيّع)"),
    ("ي", "F) يّ (C", "j:a", "the same after a thick consonant"),
    ("و", "L30) وّ", "w:", "geminate glide"),
    ("و", "F) وّ", "w:", "geminate glide after a thick consonant"),
    ("و", "L30) وّ (C", "w:a", "geminate glide + default vowel before a consonant (زوّد)"),
    ("و", "F) وّ (C", "w:a", "the same after a thick consonant"),
    # A و before the nisba ending is a glide too: مستوية mustawijja, سنوية
    # sanawijja, قويين ʔawijjiːn (the rules read و as uː: mastuijja).
    ("و", "L30) و (ية", "w", "glide before the nisba"),
    ("و", "L30) و (يين", "w", "glide before the nisba plural"),
    ("ي", "و) ية (_", "ijja", "nisba after a waw glide, not stripped"),
    ("ي", "و) يين (_", "ijji:n", "nisba plural after a waw glide"),
    ("ي", "L13) يات (_", "ja:t", "-aayaat"),
    # ل before a hamza-initial host keeps the glottal: لأول liʔawwil, لإيه
    # liʔeːh (the host's own output starts with a bare vowel).
    # The mu-/mi- of a Form III / VI participle when a vowel-initial suffix
    # is matched with the stem consonant (no dictionary lookup then): متابعين
    # mutabʕiːn, مهاجمين muhagmiːn, متعاونين mitʕawniːn, متضايقين
    # mitdˤajʔiːn. Without these the position rules read the م as ma-.
    # G1. The Form V participle مت + three radicals is mit-: متعلم
    # mitʕallim, متأخر mitʔaxxar, متغرق mitɣarraʔ, متحددة mitħaddida (the
    # rules gave ma-, and the geminate comes from the Form V syllable rules).
    ("م", "_) م (تL27L27L27_", "mi", "Form V participle mit-"),
    ("م", "_) م (تL27L27L27ة_", "mi", "Form V participle mit- + ة"),
    ("م", "_) م (تL27L27L27ين_", "mi", "Form V participle mit- + -iːn"),
    ("م", "_) م (تL27L27L27ات_", "mi", "Form V participle mit- + -aːt"),
    # derived-form participles the dictionary does not hold: the rules' default
    # م (C is the noun-of-place ma-, which the speaker never says on these
    # (acoustic audit: the emphatic ones mɑstɑlħɑːt, mɑtlɑɣbɑt are mu-/mi-,
    # per-clip excess 0.95 over ~700 clips). The reviewed gold reads مست- mu-
    # 13:9, مت- mi- 21:10, مCت- (VIII) mu- 53:30 (ma- only on maCCuːC).
    ("م", "_) م (تL27L27L27L27_", "mi", "quadriliteral participle mit- (متلغبط mitlaɣbatˤ)"),
    ("م", "_) م (تL27L27L27L27ة_", "mi", "quadriliteral participle mit- + ة"),
    ("م", "_) م (تL27L27L27L27ين_", "mi", "quadriliteral participle mit- + -iːn"),
    ("م", "_) م (ستL27L27L27_", "mu", "Form X participle musta- (مستضيف)"),
    ("م", "_) م (ستL27L27L27ة_", "mu", "Form X participle musta- + ة"),
    ("م", "_) م (ستL27L27L27ين_", "mu", "Form X participle musta- + -iːn"),
    ("م", "_) م (ستL27L27L27ات_", "mu", "Form X participle musta- + -aːt"),
    ("م", "_) م (ستL27يL27_", "mu", "Form X hollow participle (مستفيد mustafiːd)"),
    ("م", "_) م (ستL27يL27ين_", "mu", "Form X hollow participle + -iːn"),
    ("م", "_) م (L27تL27L27_", "mu", "Form VIII participle muCtaCiC (مكتسب, مفتكر)"),
    ("م", "_) م (L27تL27L27ة_", "mu", "Form VIII participle + ة"),
    ("م", "_) م (L27تL27L27ين_", "mu", "Form VIII participle + -iːn"),
    ("م", "_) م (L27تL27L27ات_", "mu", "Form VIII participle + -aːt (مكتسبات)"),
    ("م", "_) م (L27طL27L27_", "mu", "Form VIII participle with the ط infix (مصطلح, مضطر)"),
    ("م", "_) م (L27طL27L27ة_", "mu", "Form VIII ط-infix participle + ة"),
    ("م", "_) م (L27طL27L27ين_", "mu", "Form VIII ط-infix participle + -iːn"),
    ("م", "_) م (L27طL27L27ات_", "mu", "Form VIII ط-infix participle + -aːt (مصطلحات)"),
    # the Form III masdar plural مCاCCات (مواصفات, مفاوضات): mu-; a
    # maCaːCiC broken plural has no -aːt (مCاCCة is also the participle
    # fem, مسافرة, and is left to the dictionary)
    ("م", "_) م (L27اL27L27ات_", "mu", "Form III masdar plural (مواصفات, مفاوضات)"),
    ("م", "_) م (واL27L27ات_", "mu", "Form III masdar plural of a w-initial root (مواصفات)"),
    ("م", "_) م (L19L13L19L19ين_", "mu", "Form III participle + vowel-initial suffix"),
    ("م", "_) م (تL19L13L19L19ين_", "mi", "Form VI participle + vowel-initial suffix"),
    ("م", "_) م (L19L13L19L19ينه_", "mu", "Form III participle + vowel-initial suffix"),
    ("م", "_) م (تL19L13L19L19ينه_", "mi", "Form VI participle + vowel-initial suffix"),
    ("م", "_) م (L19L13L19L19ينها_", "mu", "Form III participle + vowel-initial suffix"),
    ("م", "_) م (تL19L13L19L19ينها_", "mi", "Form VI participle + vowel-initial suffix"),
    ("م", "_) م (L19L13L19L19ينك_", "mu", "Form III participle + vowel-initial suffix"),
    ("م", "_) م (تL19L13L19L19ينك_", "mi", "Form VI participle + vowel-initial suffix"),
    ("م", "_) م (L19L13L19L19ينهم_", "mu", "Form III participle + vowel-initial suffix"),
    ("م", "_) م (تL19L13L19L19ينهم_", "mi", "Form VI participle + vowel-initial suffix"),
    # A progressive/future prefix on a waw-initial stem: بيوزع bijwazzaʕ,
    # بيوقف bijwaʔʔaf, هيوصل hajwasˤsˤal, بتوصل bitwasˤsˤal, بنوريك binwarriːk.
    # The rules read the ي/و as a long vowel (biːuːzaʕ). These stems are
    # Form II (وزّع, وقّف, وصّل, ورّي), so the و takes the a; a consonant then
    # any letter after it, so بيوم bijoːm, بيوت bijuːt, بنوك bunuːk and
    # بيواجه (و + ا) are untouched (بيومين, بيوتنا, بتوع are rows).
    ("ب", "_) بيو (L27L19", "bijwa", "b- + ji- + waw-initial stem"),
    ("ب", "_) بتو (L27L19", "bitwa", "b- + ti- + waw-initial stem"),
    ("ب", "_) بنو (L27L19", "binwa", "b- + ni- + waw-initial stem"),
    ("ه", "_) هيو (L27L19", "hajwa", "ha- + ji- + waw-initial stem"),
    ("ه", "_) هتو (L27L19", "hatwa", "ha- + ti- + waw-initial stem"),
    ("ه", "_) هنو (L27L19", "hanwa", "ha- + ni- + waw-initial stem"),
    # Word-final يو after a consonant is the -io/-inho of loanwords and names:
    # موريسيو murisju, فابينيو fabinju, كوتينيو kutinju, راديو radju,
    # سيناريو sinarju (the rules gave iːu).
    ("ي", "L27) يو (_", "ju", "loanword -io"),
    # Word-final ينج after a consonant is the English -ing of a loanword:
    # هولدينج hoːldinɡ, بوكسينج boksinɡ, الكولينج, بولينج, الشوبينج, وينج
    # winɡ. The rules read the ي as a long vowel and gave the ن the default
    # vowel: huldiːnaɡ, buksiːnaɡ. No Arabic word ends in -iːnag.
    ("ي", "L27) ين (ج_", "in", "loanword -ing"),
    # A word-final آ after a consonant is the tanween alef typed with the
    # madda key: شكرآ ʃukran, طبعآ, اصلآ, تقريبآ, دايمآ (the rules gave a
    # glottal and a long vowel, ʃakraʔaː).
    ("آ", "L27) آ (_", "n", "آ typed for the tanween alef (the consonant before it already has its a)"),
    # A word-final ى after a consonant, in a word no dictionary entry holds,
    # is the ي of the 1sg possessive, the nisba or a name, typed with the
    # undotted form: عندى ʕandi, اولادى wilaːdi, المصرى ilmasˤri, حمدى
    # ħamdi. The alif-maqsura words (على, حتى, مستشفى, معنى, the defective
    # verbs) are dictionary entries and never reach this rule.
    ("ى", "L27) ى (_", "i", "undotted final ي after a consonant"),
] + [
    # ...except the shapes whose ى really is the -a: an imperfect verb
    # (يعلى jiʕla, بيرعى, فيبقى, هابقى ha-abʔa, هتعلى, تستلقى) -- its stem
    # vowel is lexical (jimʃi, jinsa), and the rows and paradigms hold the
    # frequent ones -- and the elative aCCa (احلى, اعمى, اعلى, اقصى, أعطى).
    # A pre-context cannot say "the word begins with", so every length of
    # the middle is spelled out (L19 is any letter).
    ("ى", "_%s%s%s) ى (_" % (pre, imp, "L19" * n), "a", "imperfect verb: final ى is -a")
    for pre in ("", "و", "ف", "ب", "ه", "ح", "وب", "وه", "وح", "فب", "فه", "فح")
    for imp in (("ي", "ت", "ن") + (("ا",) if pre and pre[-1] in "بهح" else ()))
    for n in range(1, 6)
] + [
    ("ى", "_%sات%s) ى (_" % (pre, "L19" * n), "a", "the it- perfect: final ى is -a (اتلاقى itlaːʔa)")
    for pre in ("", "و", "ف") for n in range(1, 6)
] + [
    ("ى", "_اL27L27) ى (_", "a", "the elative aCCa"),
    ("ى", "_أL27L27) ى (_", "a", "the elative aCCa"),
] + [
    ("ل", "_) ل (أP1", "li?", "dative ل before a hamza-initial host"),
    ("ل", "_) ل (إP1", "li?", "dative ل before a hamza-initial host"),
    ("ل", "_) ل (اP1", "li?", "dative ل before an alef-initial host"),
    # The preposition ب the same way. ب is NOT strippable on sight -- ب-initial
    # roots are far too common -- but a word written بأ / بإ / بآ is almost
    # always the clitic plus a hamza-initial host, and without the strip the
    # host lost its vowel while the ب took an a: بإن was baʔan for biʔinn,
    # بإيدي baʔiːdi for biʔiːdi, بأسبوع baʔsbuːʕ for biʔusbuːʕ, بأمي baʔami
    # for biʔummi. ~2,900 corpus tokens over 600-odd types. The double glottal
    # (the rule's ? plus the host's own) is collapsed in the engine
    # (translate.c ArzGlottalJoin), the same for the ل rules above. The 1sg bi-imperfect بأقول / بأعمل is the
    # other reading of this spelling and wants ba-, not bi-; those are rows.
    ("ب", "_) ب (أP1", "bi?", "the preposition ب before a hamza-initial host"),
    ("ب", "_) ب (إP1", "bi?", "the preposition ب before a hamza-initial host"),
    ("ب", "_) ب (آP1", "bi?", "the preposition ب before an alef-madda host"),
    # The vocative يا is written fused: ياخويا ja-xuːja, ياعم ja-ʕamm, يافندم
    # ja-fandim, ياجماعة. Strip it (P2) and re-translate the host. Whole-word
    # hits (ياخد, ياكل, ياريت, يارب, ياسمين) come first as always.
    ("ي", "_) يا (CP2", "ja", "vocative يا before a consonant-initial host"),
    ("ي", "_) يا (أP2", "ja", "vocative يا before a hamza-initial host"),
    # ...and before a bare-alef host, the commoner typing: يااحمد ja-ʔaħmad,
    # يااخي, يااستاذ (the long-vowel rules gave jaːaːħmad).
    ("ي", "_) يا (اL19L19P2", "ja?", "vocative يا before an alef-initial host"),
    # Word-initial اتـ is the it- of Forms V/VII/VIII and the numeral اتنين:
    # اتعلم itʕallim, اتبسط itbasatˤ, اتصال ittisˤaːl, اتنين itneːn. The bare
    # alef rule gave a- (atʕalam). Two post letters outscore _) ا.
    ("ا", "_) ا (ت", "i", "it- of the derived verb forms"),
    # ...and after a short vowel, which is where the diacritised spellings put
    # it: بَرَّه is /barra/ and مِعَادُه is /miʕaːdu/, both of which came out with a
    # trailing h. The vowel before it is already spoken, so the ه is silent
    # whether it is a written ة or the 3sg suffix.
    ("ه", "A) ه (_", "", "word-final ه after a short vowel is silent too"),
    # After a LONG vowel it is a real /h/ and must not be stripped. ه (_S1
    # re-translates the stem as a fresh word, and the final-vowel shortening
    # then treats a vowel that is word-internal in the real word as word-final:
    # معاه -> /maʕah/, أبوه -> /ʔabuh/, وراه -> /wrah/. 790 tokens, 273 types.
    # This rule carries a pre-context, so it outscores ه (_S1 and the strip
    # never happens.
    ("ه", "B) ه (_", "h", "word-final ه after a long vowel is a real /h/"),
    # ...and after a shadda, which is neither a consonant (C) nor a short
    # vowel (A), so برّه came out /barrh/ and إنّه /ʔannh/. LETTERGP_G is the
    # shadda; the vowel before the geminate is already spoken.
    ("ه", "G) ه (_", "", "word-final ه after a geminate is silent too"),
    # A word-final ي after an alef is a glide, not the nisba suffix. ي (_S1
    # scored 57 against the 55 of "ا) ي", so شَاي lost its yeh to the suffix
    # rule, and the alef it left behind was then shortened: /ʃai/, not /ʃaːj/.
    ("ي", "ا) ي (_", "j", "word-final yeh after alef is a glide"),
    # يِة is the feminine ending after a glide: كُوبَايِة is /kubaːja/. The MSA
    # rule يِ -> ji: fires first and the silent ة then leaves the word ending
    # in a long iː.
    ("ي", "يِة (_", "ja", "word-final yeh+kasra+ta marbuta is /ja/"),
    # MSA يِ is /jiː/; Cairene is short. عَايِز came out /ʕaːjiːz/ and
    # بِيِكْتِب /biːiktib/. The bare spellings were right again.
    ("ي", "يِ (C", "ji", "yeh+kasra before a consonant is short"),
    # The bi-imperfect, Cairene's present tense, is 2.9% of corpus tokens:
    # بيقول /biʔuːl/, بتقول /bitʔuːl/, بنتكلم /binitkallim/. The prefix vowel is
    # short, where ي and the default vowel were giving biː- and bata-. The short
    # words this could damage -- بيت بين بيض بيع -- are all dictionary entries,
    # and a dictionary hit beats a rule.
    ("ب", "_) بي (C", "bi", "bi-imperfect prefix, 3sg masc"),
    ("ب", "_) بت (C", "bit", "bi-imperfect prefix, 2sg / 3sg fem"),
    ("ب", "_) بن (C", "bin", "bi-imperfect prefix, 1pl"),
    # Before a CC-initial stem the prefix keeps its own vowel: بنشرب is
    # bi-niʃ-rab, بتكتب bi-tik-tib, بيكتب bi-jik-tib. Only before CV does the
    # vowel drop (بنروح bin-ruːħ). Two post-context groups outscore the (C rule.
    ("ب", "_) بن (L27L27", "bini", "bi-imperfect 1pl before a CC stem"),
    ("ب", "_) بت (L27L27", "biti", "bi-imperfect 2sg/3sgf before a CC stem"),
    ("ب", "_) بي (L27L27", BI_YI, "bi-imperfect 3sgm before a CC stem (BI_YI)"),
    # The future prefix the same way: هنروح han-ruːħ but هنعمل ha-niʕ-mil.
    ("ه", "_) هن (C", "han", "future 1pl"),
    ("ه", "_) هت (C", "hat", "future 2sg / 3sg fem"),
    ("ه", "_) هي (C", "haj", "future 3sg masc"),
    ("ه", "_) هن (L27L27", "hani", "future 1pl before a CC stem"),
    ("ه", "_) هت (L27L27", "hati", "future 2sg/3sgf before a CC stem"),
    ("ه", "_) هي (L27L27", "haji", "future 3sgm before a CC stem"),
    # The imperfect prefix vowel is /i/: يقدر /jiʔdar/, نشوف /niʃuːf/, تقدر
    # /tiʔdar/. ت was excluded at first because it broke the numerals, but that
    # was fixing a rule with a hole -- تلاتة تمانية تعلب are a closed set of
    # about ten words and now sit in words.tsv, where a dictionary hit beats
    # the rule anyway.
    ("ي", "_) ي (C", "ji", "imperfect prefix 3sg masc"),
    ("ن", "_) ن (C", "ni", "imperfect prefix 1pl"),
    ("ت", "_) ت (C", "ti", "imperfect prefix 2sg / 3sg fem"),
    # The conjunction is /wi/ before a consonant, not a bare /w/: وكل is
    # /wikull/, وفي /wifi/, ومش /wimiʃ/, وهو /wihuwwa/. ar_rules gives it the
    # unstressed w% of MSA, which leaves an unpronounceable onset in Cairene.
    ("و", "_) و (C", CONJ_WAW, "the conjunction is /wi/ before a consonant"),
    # Tried and rejected: extending the imperfect prefix to a following vowel
    # letter (_) ي (B etc.) for يوصل /jiwsˤal/. It inserts the vowel before a
    # LONG one -- نوصل became /niuːsˤal/ -- and measured worse across the board:
    # held-out corpus gold 88.7% -> 87.3% of tokens, wikipron whole word 49.2%
    # -> 48.6%. The handful of real cases are lexical instead.
    # The attached 2sg pronoun is /-ak/ in Cairene, not MSA /-ka/: بيتك is
    # /beːtak/. After a long vowel it is bare /-k/ -- أبوك /ʔabuːk/. 2.0% of
    # corpus tokens end in ك, so the MSA reading was audible constantly.
    # N: the rule fails once a suffix has been removed, so the STEM's own
    # final ك is not stripped a second time on the re-translation pass --
    # يباركك was jibaːri-ak-ak, امسكها amsa-ak-ha, ملكهم mil-ak-hum. The same
    # guard is on every suffix rule below.
    ("ك", "C) ك (N_S1", "ak", "2sg suffix, Cairene /-ak/ not MSA /-ka/"),
    # No S1: the strip re-translates the stem, and the final-vowel shortening
    # then eats a vowel that is word-internal in the real word -- فداك became
    # /fadak/, رضاك /ridˤak/. Same defect the ه rule above has.
    ("ك", "B) ك (_", "k", "after a long vowel the 2sg suffix is bare /-k/"),
]

# Elongation.  The corpus is full of held letters -- ياااه, هههه, أوووه,
# حلوووو, لللي, مجننني -- and each extra letter was being read: هههه came out
# /hahha/, كووول /kuːwwl/, يااا /jaːʔaːa/ with a hiatus.  Arabic orthography
# never writes the same letter three times in a row, so a run of three or more
# is one letter held: the third and every one after it is silent.  Two in a
# row is left alone; it is a real geminate spelling (الله) and, for و and ي,
# the conjunction on a و/ي-initial host (وواحد wi-waːħid).
ELONGATION = "ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءأإآة"
EXTRA_RULES += [(c, lhs, "", "elongation: one letter held")
                for c in ELONGATION
                for lhs in ("%s%s) %s" % (c, c, c), "%s) %s (%s" % (c, c, c))]


def add_extra_rules(lines):
    out, i, added = [], 0, 0
    while i < len(lines):
        line = lines[i]
        # the bare ".group" (no letter) is espeak's default group: the tanween
        # rules live there, and an EXTRA_RULES entry with group "" targets it
        m = re.match(r"^\.group(?: (\S)| *)\s*(?://.*)?$", line.rstrip())
        out.append(line)
        i += 1
        if not m:
            continue
        letter = m.group(1) or ""
        while i < len(lines) and lines[i].strip():
            out.append(lines[i])
            i += 1
        for g, lhs, ph, why in EXTRA_RULES:
            if g == letter:
                out.append("      %-22s %-6s // %s" % (lhs, ph, why))
                added += 1
    print("  extra rules: %d" % added)
    return out


# The attached-pronoun and sound-plural suffix rules carry MSA case endings,
# which Cairene does not pronounce -- this is the i'rab that a hand-written
# front end has to strip in code. 7.41% of our corpus tokens end in one of
# these, so the spurious vowel was on roughly one word in twenty.
#
#   matched letters -> (MSA output, Cairene output)
SUFFIX_FIX = {
    "ها":  ("ha:",     "ha"),        # 1.57% of tokens: /-ha/, not /-haː/
    "ين":  ("'i:na",   "'i:n"),      # 1.56%: sound masculine plural, no case vowel
    "وا":  ("u:",      "u"),         # 1.38%: verbal plural ending
    "ون":  ("'u:na",   "'u:n"),      # 0.62%
    # Cairene has no feminine-plural or dual pronoun, so these four suffix
    # rules describe nothing it says -- and they fire on any word that merely
    # ends in those letters. كن (_S2 took the last two letters off يمكن as if
    # they were a pronoun, leaving /jmku/. Removed outright; remapping them
    # only changed what the wrong answer sounded like. هما and كما survive as
    # words in lexicon/words.tsv, which is where they belong.
    "هما": ("h'uma:",  None),
    "هن":  ("h'un:a",  None),
    "كن":  ("k'un:a",  None),
    "كما": ("k'uma:",  None),
    # Bare kasratan and dammatan are pure i'rab and are silent; fathatan is not
    # -- شكراً is /ʃukran/ -- so ًا keeps its rule.
    "ٍ":   ("in",      ""),
    "ٌ":   ("un",      ""),
}


# The MSA sound-plural ون is rare in Egyptian speech, and the strip it does
# re-translates whatever is left: دهون became da + uːn through the lexicon's
# ده. Without it the rules read دهون duhuːn, يكون jikuːn, صابون sˤabuːn.
DROP_SUFFIX_RULES = {("ون", "S2")}


def fix_suffixes(lines):
    out, fixed, seen = [], 0, set()
    for line in lines:
        m = re.match(r"^(\s*)(\S+)(\s*\(_S\d+)(\s+)(\S+)(\s*(?://.*)?)$", line)
        if m and (m.group(2), m.group(3).strip("( _")) in DROP_SUFFIX_RULES:
            continue
        if m:
            indent, match, ctx, gap, ph, comment = m.groups()
            # N (RULE_NO_SUFFIX): the rule fails once a suffix has been
            # removed, so a re-translated stem does not lose its own final
            # letter to the same rule -- ك (_S1 took the ك of يبارك in
            # يباركك and of امسك in امسكها. Every suffix rule gets it.
            if "(N_S" not in ctx:
                ctx = ctx.replace("(_S", "(N_S")
                line = indent + match + ctx + gap + ph + comment
            want = SUFFIX_FIX.get(match)
            if want and ph == want[0]:
                seen.add(match)
                if want[1] is None:
                    fixed += 1
                    continue                 # drop the rule entirely
                new = want[1]
                pad = gap + " " * max(0, len(ph) - len(new)) if new else gap
                out.append("%s%s%s%s%s%s" % (indent, match, ctx, pad, new, comment))
                fixed += 1
                continue
                if want[1] is None:
                    fixed += 1
                    continue                 # drop the rule entirely
                new = want[1]
                pad = gap + " " * max(0, len(ph) - len(new)) if new else gap
                out.append("%s%s%s%s%s%s" % (indent, match, ctx, pad, new, comment))
                fixed += 1
                continue
        out.append(line)
    # Per key, not per line: وا legitimately appears twice in ar_rules with
    # different outputs, so a line that does not match is normal. A KEY that
    # never matched means the upstream rule changed and the fix was about to be
    # skipped silently.
    missed = set(SUFFIX_FIX) - seen - {k for k, _ in DROP_SUFFIX_RULES}
    if missed:
        sys.exit("gen_rules: no rule matched these suffix fixes, so they would "
                 "have been skipped silently: %s" % ", ".join(sorted(missed)))
    print("  MSA case endings removed from %d suffix rules" % fixed)
    return out


# ar_rules pins the stress of the nisba and sound-plural suffixes by hand, and
# it pins it on the wrong syllable for three of the five.  The mark goes on the
# FIRST vowel of the suffix, which is right for -iyya (masˤ'riyya) and for the
# bare -iin/-uun (mudarris'iin), and wrong the moment the suffix has two
# vowels: 'ijjiin/'ijjuun/'ijjaat put it on the -iy-, so المصريين came out
# ilmasˤr'ijjiin against Cairene ilmasˤriyy'iin, and الحلويات ilħilw'ijjaat
# against ilħilwiyy'aat.  All four suffixes end in a superheavy syllable that
# the Cairene rule stresses on its own, and -iyya's heavy penult likewise, so
# the honest fix is to take the hand mark off all of them and let stressRule 16
# govern -- the same call gen_lists.py makes for the lexicon rows.
NISBA_STRESS = ("'ij:a:t", "'ij:i:n", "'ij:u:n", "'ij:a", "'i:n")


def unpin_suffix_stress(lines):
    out, fixed = [], 0
    for line in lines:
        m = re.match(r"^(\s*\S+\s*\((?:N_)?S\d+\s+)('\S+)(\s*(?://.*)?)$", line)
        if m and m.group(2) in NISBA_STRESS:
            line = m.group(1) + " " + m.group(2)[1:] + m.group(3)
            fixed += 1
        out.append(line)
    if fixed < len(NISBA_STRESS):
        sys.exit("gen_rules: expected %d hand-pinned suffix stresses, unpinned "
                 "%d -- the upstream ar_rules suffix block changed"
                 % (len(NISBA_STRESS), fixed))
    print("  hand-pinned stress removed from %d suffix rules" % fixed)
    return out


def shorten_final_vowels(lines):
    """Add a word-final variant of every rule that spells a long vowel.

    Cairene has no word-final long vowel: إذا is /ʔiza/, ذكي /zaki/, ابو /abu/,
    تاني /taːni/. The (_ variant is the more specific rule and wins on score.
    """
    out, added = [], 0
    for line in lines:
        out.append(line)
        m = RULE.match(line)
        if not m:
            continue
        indent, pre, match, gap, ph, comment = m.groups()
        if not match or not set(match) <= VOWEL_SPELLING:
            continue
        out.append("%s%s%s (_%s%s   // no long vowel word-finally"
                   % (indent, pre, match, gap[:-1] or " ", ph))
        added += 1
    print("  final-vowel shortening: %d rules" % added)
    # ى is only ever word-final, so ar_rules wrote its long-vowel rules with
    # (_ already -- L30) ى (_ a: -- and the variant above would only tie with
    # them. Rewrite those in place: هتبقى is hatibʔa, not hatibʔaː.
    fixed = 0
    for i, line in enumerate(out):
        m = re.match(r"^(\s*\S*\)?\s*ى \(_\s+)(a\.?):(\s*(?://.*)?)$", line)
        if m:
            out[i] = m.group(1) + m.group(2) + "   // no long vowel word-finally" 
            fixed += 1
    print("  final ى shortened in place: %d rules" % fixed)
    return out


# ---------------------------------------------------------------- 6. emphatic vowel backing
# Blind listening test 2026-09-21: 18 emphatic minimal pairs, the user picked
# the backed vowel in 16/18 (حط and بعضها stay plain as lexicon exceptions).
# Settled policy: a vowel immediately next to an emphatic consonant (ص ض ط ظ)
# takes the backed allophone -- a/i/u become ɑ/e/o, mnemonics a./i./u. This
# is what keeps صار distinct from سار after clean_phonemes strips ˤ; the
# front-end's design depends on the voice emitting them.
EMPHATICS = "صضطظ"
_EMPH_PH = ("s[", "dH", "t[", "z[")  # mnemonics for sˤ dˤ tˤ zˤ
_BACK_VOWEL = {"a": "a.", "i": "i.", "u": "u."}
# Post-contexts meaning "the next character is a consonant". A twin rule is
# emitted for each with the next character pinned to an emphatic; the literal
# outscores the L27 group, so the twin wins exactly there.
_BACK_POST = {
    "L27": "{e}",
    "L27ّ": "{e}ّ",
    "L29_": "{e}_",
    "L27_": "{e}_",
}


def _back_trailing_vowel(out):
    """Back a plain vowel at the end of a rule output: s[a -> s[a., t[i: -> t[e:.

    Leaves already-backed vowels, vowel-less outputs and comment markers alone.
    """
    if "." in out or out.startswith("/"):
        return out
    m = re.match(r"^(.*?)([aiu])(:?)$", out)
    if not m:
        return out
    base, v, leng = m.groups()
    return "%s%s%s" % (base, _BACK_VOWEL[v], leng)


def _split_rule(line):
    """Split a rule line into (head, output, tail). head is everything up to
    the phoneme output, tail is the comment. Returns None if not a rule."""
    stripped = line.rstrip()
    if not stripped or stripped.startswith("//") or stripped.startswith("."):
        return None
    m = re.match(r"^(\s*(?:\S+\) )?\S+(?: \(\S+)?\s+)(\S+)(.*)$", stripped)
    if not m:
        return None
    return m.groups()


def _back_emphatic_groups(lines):
    """Back trailing plain vowels in the 4 emphatic groups' own rules.

    Every phoneme output in these groups starts with the emphatic, so a
    trailing vowel is always immediately after it. (Verified: the only
    exceptions are the elongation hold-rules, which have no output.)
    """
    out, group, n = [], None, 0
    for line in lines:
        m = re.match(r"^\.group (.)$", line.rstrip())
        if m:
            group = m.group(1)
        elif group and group in EMPHATICS:
            parts = _split_rule(line)
            if parts:
                head, phon, tail = parts
                new = _back_trailing_vowel(phon)
                if new != phon:
                    if not new.startswith(_EMPH_PH):
                        sys.exit("gen_rules: backing non-emphatic output %r" % line)
                    line = head + new + tail
                    n += 1
        out.append(line)
    print("  emphatic backing: %d rule outputs backed in ص/ض/ط/ظ groups" % n)
    return out


def _expand_thick_precontext(lines):
    """Expand the dead F)/FG) pre-contexts ("after a thick consonant").

    ar_rules uses F) for this, but F was never defined as a letter group, so
    those rules never fire. Expand each into explicit ص/ض/ط/ظ (FG: + shadda)
    pre-contexts, backing any plain vowel in the output. The (C post-context
    in the originals refers to an undefined group, so it is replaced with
    (L27 (consonant) to make the expanded rules actually match.
    """
    out, n = [], 0
    for line in lines:
        m = re.match(r"^(\s*)FG?\) (.*)$", line.rstrip())
        if not m:
            out.append(line)
            continue
        indent, rest = m.groups()
        gem = line.rstrip().startswith(indent + "FG)")
        # (C is an undefined group; the live L30) twin uses it too (dead).
        # Replace with (L27 so the rule can match a following consonant.
        rest = re.sub(r"\(C(\s)", r"(L27\1", rest)
        rest = re.sub(r"\(C$", r"(L27", rest)
        for e in EMPHATICS:
            pre = e + ("ّ" if gem else "")
            newline = "%s%s) %s" % (indent, pre, rest)
            parts = _split_rule(newline)
            if parts:
                head, phon, tail = parts
                new_phon = _back_trailing_vowel(phon)
                if new_phon != phon:
                    newline = head + new_phon + tail
            out.append(newline)
            n += 1
    print("  emphatic backing: %d thick-precontext rules expanded" % n)
    return out


def _add_backing_twins(lines):
    """Add "vowel before an emphatic" twins in non-emphatic consonant groups.

    For each rule emitting ph+vowel where the next character is a consonant,
    add twins with the next character pinned to each emphatic and the vowel
    backed. The literal post-context outscores the L27 group, so the twin
    wins exactly when the consonant stands before ص/ض/ط/ظ. Twins are placed
    at the end of their group, so they also win any tie as the later rule.
    """
    out, n = [], 0
    group, body = None, []

    def twins_for(group, body):
        twins = []
        for line in body:
            parts = _split_rule(line)
            if not parts:
                continue
            head, phon, _ = parts
            m = re.match(r"^(\s*)(?:(\S+)\) )?(\S+?)(?: \((\S+))?\s*$", head.rstrip())
            if not m:
                continue
            indent, pre, letters, post = m.groups()
            if letters != group or not post or post not in _BACK_POST:
                continue
            new_phon = _back_trailing_vowel(phon)
            if new_phon == phon:
                continue
            for e in EMPHATICS:
                epost = _BACK_POST[post].format(e=e)
                lhs = ("%s) %s (%s" % (pre, letters, epost)) if pre else ("%s (%s" % (letters, epost))
                twins.append("%s%-18s %-8s // backed vowel before emphatic %s"
                             % (indent, lhs, new_phon, e))
        return twins

    for line in lines:
        m = re.match(r"^\.group (.)$", line.rstrip())
        if m:
            if group and group not in EMPHATICS and group in CONSONANTS:
                t = twins_for(group, body)
                out.extend(t)
                n += len(t)
            group, body = m.group(1), []
            out.append(line)
            continue
        if group is not None:
            body.append(line)
        out.append(line)
    # last group
    if group and group not in EMPHATICS and group in CONSONANTS:
        t = twins_for(group, body)
        out.extend(t)
        n += len(t)
    print("  emphatic backing: %d before-emphatic twin rules added" % n)
    return out


def apply_emphatic_backing(lines):
    """Apply the settled emphatic-vowel-backing policy (2026-09-21)."""
    lines = _back_emphatic_groups(lines)
    lines = _expand_thick_precontext(lines)
    lines = _add_backing_twins(lines)
    lines = _back_article_before_emphatic(lines)
    return lines


def _back_article_before_emphatic(lines):
    """Back the vowel in ال before a geminate emphatic: _) ال (صّP2 ?i -> ?i.

    The definite article assimilates before sun letters; before emphatics the
    user's listening test picked the backed vowel. The L10P2 sun-letter rule
    is left alone -- article+emphatic words (الصفر, الضرب) are covered by
    lexicon overrides in words.tsv, which correctly handle the assimilation.
    """
    out, n = [], 0
    for line in lines:
        m = re.match(r"^(\s*_\)) ال \(([صضطظ])ّ(P2\s+)(\?i)(\s*(?://.*)?)$", line.rstrip())
        if m:
            indent_pre, emph, p2, vowel, tail = m.groups()
            line = "%s ال (%sّ%s?i.%s" % (indent_pre, emph, p2, tail)
            n += 1
        out.append(line)
    print("  emphatic backing: %d article-before-emphatic rules backed" % n)
    return out


def main():
    lines = SRC.read_text(encoding="utf-8").split("\n")

    # 0. .L30 is documented as "Non-thick consonants" but omits ق, which is not
    # thick. The consequence is that L30) و  u: and L30) ي  i: never fire after
    # it, so a long vowel there is read as the glide: يقول -> jʔwl, with no
    # vowel at all. ar has the same defect (jqwl); fixed here, to be filed
    # separately against ar.
    for i, line in enumerate(lines):
        if line.startswith(".L30 ") and " ق " not in line:
            patched = line.replace(" ف ", " ف ق ")
            if patched == line:
                sys.exit("gen_rules: .L30 has no ' ف ' to anchor the ق fix to")
            # ي too: "L30) و  u:" cannot fire after it, so اليوتيوب came out
            # /ʔiljwtiːwb/ with a jw onset.
            patched2 = patched.replace(" ن ", " ن ي ")
            if patched2 == patched:
                sys.exit("gen_rules: .L30 has no ' ن ' to anchor the ي fix to")
            lines[i] = patched2
            break
    else:
        sys.exit("gen_rules: .L30 not found, or already lists ق")

    # 0b. Both orders of the accusative tanween occur in real text: ar_rules
    # reorders fatha/damma/kasra before a shadda but says nothing about ـاً,
    # which is 3559 tokens in our corpus against 3128 for ـًا. Without this
    # أهلاً comes out ?'ahal,a: where أهلًا is correctly ?'ahlan. The reorder
    # needs the two-for-two .replace that this branch fixes in translate.c.
    TANWEEN = "      \u0627\u064b        \u064b\u0627   // alef+fathatan > fathatan+alef"
    # ar_rules reorders fatha, kasra and sukun around a shadda but not damma.
    # The shadda then lands after the vowel, where it lengthens it instead of
    # geminating the consonant: إِنُّه came out /ʔinuːh/, كُلُّه /kuluːh/,
    # لَكِنُّه /lakinuːh/ -- gemination lost and the /h/ kept.
    DAMMA = "      \u064f\u0651        \u0651\u064f   // Damma Shadda > Shadda Damma"
    # The tanween trio has the same gap. Unicode canonical order puts fathatan
    # (ccc 27) before shadda (33), so this is the NORMAL encoding: جِدًّا came out
    # /ɡidːa/ with the /n/ gone entirely.
    TANW = ["      \u064b\u0651        \u0651\u064b   // Fathatan Shadda > Shadda Fathatan",
            "      \u064c\u0651        \u0651\u064c   // Dammatan Shadda > Shadda Dammatan",
            "      \u064d\u0651        \u0651\u064d   // Kasratan Shadda > Shadda Kasratan"]
    # Perso-Arabic and presentation-form letters that reach Arabic text from a
    # Persian/Urdu keyboard or from a badly converted PDF. Nothing maps them, so
    # they fall through every rule and every list: موبایل (farsi yeh) came out
    # as "m wi b a l-e-t-e-s..." -- espeak spelling the unknown letter out one
    # character at a time. Worse, ڈ ۀ ﷺ made the voice spell their Unicode hex
    # codepoints aloud with Arabic digit names (ڈ -> "ستة تمانية تمانية"). Both
    # the corpus and the wikipron gold contain them. A later corpus-wide scan
    # found one more unmapped letter, ڊ (dal with dot below), spelling its
    # hex codepoint aloud the same way.
    FOREIGN = [
        "      ی        ي   // farsi yeh > yeh",
        "      ک        ك   // keheh > kaf",
        "      ھ        ه   // heh doachashmee > heh",
        "      ىٔ        ئ   // alef maksura + hamza > yeh hamza",
        "      ﻻ        لا   // lam-alef ligature > lam alef",
        "      ﻵ        لآ   // lam-alef madda ligature",
        "      ڈ        د   // ddal > dal (Urdu retroflex)",
        "      ڊ        د   // dal with dot below > dal (Sindhi variant)",
        "      ۀ        ة   // heh with yeh above > teh marbuta",
    ]
    for i, line in enumerate(lines):
        if "Fatha Shadda" in line:
            lines.insert(i, TANWEEN)
            lines.insert(i + 1, DAMMA)
            for k, t in enumerate(TANW):
                lines.insert(i + 2 + k, t)
            for k, t in enumerate(FOREIGN):
                lines.insert(i + 2 + len(TANW) + k, t)
            break
    else:
        sys.exit("gen_rules: the .replace reorder block was not found")

    # 0c. The bare-article fallback was never converted. Every one of the five
    # families was regenerated with the Cairene /il-/, but the catch-all
    # "_) ال (P2  %al" -- which is what a following bare ا lands on -- stayed
    # MSA: الاقتصاد /alʔiqtisˤaːd/, الاسم /alism/, الايام /alajaːm/.
    # It also has to carry the glottal onset, like the الْ/اَلْ lines just
    # below it do: Cairene has no vowel-initial word, so الاسم is /ʔilism/
    # and الاتحاد /ʔilittiħaːd/, never /ilism/, /ilittiħaːd/.
    for i, line in enumerate(lines):
        if line.strip().startswith("_) ال (P2"):
            lines[i] = line.replace("%al", "?il")
            break
    else:
        sys.exit("gen_rules: the bare-article fallback was not found")

    # 1. L21 group, declared next to the other named groups
    for i, line in enumerate(lines):
        if line.startswith(".L30"):
            lines[i : i + 1] = [line, "", "// optional diacritic: '~' = no letter"
                                        " from this group, so L21 matches a harakah"
                                        " or nothing", L21, L25, "", L22, L23, L24, "", L26, L27, L28, L29, L12, L13, L14, L15, L16, L17, L18, L19, L31, L32, L33, L34, L35, L36]
            break
    else:
        sys.exit("gen_rules: .L30 anchor not found in ar_rules")

    # 2. consonant defaults
    lines = rewrite_group_defaults(lines)

    # 3. definite article, regenerated per family
    for group_letter, spellings, sukun_spellings, vowel in ARTICLE:
        hits = [i for i, l in enumerate(lines) if ART_LINE.match(l)]
        # keep only hits inside this family's .group
        start = lines.index(".group " + group_letter)
        end = next((j for j in range(start + 1, len(lines))
                    if lines[j].startswith(".group ")), len(lines))
        hits = [i for i in hits if start < i < end]
        if hits:
            at = hits[0]
            for i in reversed(hits):
                del lines[i]
        else:
            # A family ar_rules has no lines for at all, as لل. Append to the
            # end of the group rather than replacing anything.
            at = end
            while at > start and not lines[at - 1].strip():
                at -= 1
        lines[at:at] = article_block(spellings, sukun_spellings, vowel)

    # 4. diphthongs -> monophthongs, and pausal ة
    out = []
    for line in lines:
        m = re.match(r"^(\s*)((?:\S+\)\s+)?)(\S+)(\s+)(au|ai|a\.u\.|a\.i\.)(\s*//.*)?$", line)
        if m:
            indent, pre, match, gap, old, comment = m.groups()
            mono = DIPHTHONG[old]
            for ctx in MONO_CONTEXTS:
                out.append("%s%s%s (%s%s%s%s"
                           % (indent, pre, match, ctx, gap[:-1] or " ", mono,
                              comment or ""))
            out.append("%s%s%s%s%s   // glide before a vowel"
                       % (indent, pre, match, gap, GLIDE_FALLBACK[mono]))
            continue
        out.append(line)
    lines = out

    # 5. pausal ة. ar maps ة to /t/ unconditionally, so every feminine noun ends
    # in a consonant that is not pronounced in either dialect in pause. The
    # preceding fatha already supplies the vowel, so the word-final rule emits
    # nothing (trailing space = empty output, as en_rules does for silent h).
    for i, line in enumerate(lines):
        if line.strip().startswith("ة (_"):
            lines[i] = line[: line.index("ة (_") + len("ة (_")] + " "
            break
    else:
        sys.exit("gen_rules: pausal ة rule not found")

    # 5a2. L30 is the "a consonant precedes" group the long-vowel rules key on.
    # ar_rules wrote it before these letters existed, so چوج came out ʒwig: the
    # و after چ had no long-vowel rule and fell through to the glide.
    for i, line in enumerate(lines):
        if line.startswith(".L30 ") and "چ" not in line:
            lines[i] = line.replace(".L30 ب پ", ".L30 ب پ ڤ چ ژ گ")
            break

    # 5b. ڤ and چ carry /v/ and /ʒ/ in loanwords and have no rules at all, so
    # espeak falls back to spelling the word out one letter at a time:
    # تلڤزيون came back as "t l l-e-t-e-s..." rather than /tilivizjoːn/.
    lines += ["", ".group ڤ", "         ڤ           v", "         ڤ (_        v",
              "         ڤّ           v:", "",
              # چ carries /ʒ/. It used to be written ʃ here because the table
              # had no ʒ -- the base Z is ð -- but ph_arz now defines ZH for
              # exactly this sound, so چ can say what it is. ژ is the same
              # sound from the Persian keyboard and had no group at all, so
              # ژاكيت lost the letter entirely and came out aːkiːt.
              ".group چ", "         چ           ZH", "         چ (_        ZH",
              "         چّ           ZH:", "",
              ".group ژ", "         ژ           ZH", "         ژ (_        ZH",
              "         ژّ           ZH:", ""]

    # 6. Tatweel is a typographic stretch with no phonetic value, but it is a
    # letter to the rules, so بـ reads as a bare b and ـ on its own is spoken
    # by name. An empty output (trailing space, as en_rules does for silent h)
    # drops it.
    lines += ["", ".group ـ", "         ـ           ", ""]

    # The nisba suffix rule emits 'ij:ah. That final h is MSA -iyyah; Cairene
    # is -iyya, so عربية came out ʕarabijjah against a gold ʕarabijja.
    for i, line in enumerate(lines):
        if "ية (_S2" in line:
            lines[i] = line.replace("'ij:ah", "'ij:a ")
            break
    else:
        sys.exit("gen_rules: the ية (_S2 rule was not found")

    lines = fix_suffixes(lines)
    lines = unpin_suffix_stress(lines)
    lines = add_extra_rules(lines)
    lines = shorten_final_vowels(lines)
    lines = add_default_vowels(lines, DEFAULT_VOWEL, DEFAULT_CONTEXT)
    lines = boost_suffix_rules(lines)
    lines = apply_emphatic_backing(lines)

    DST.write_text("\n".join(lines), encoding="utf-8")
    print("wrote %s (%d lines)" % (DST, len(lines)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DEFAULT_VOWEL = sys.argv[1]
    if len(sys.argv) > 2:
        DEFAULT_CONTEXT = sys.argv[2]
    main()
