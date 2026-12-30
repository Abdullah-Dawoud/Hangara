"""The fifth throat. The voice itself is a neural one (KemeTone's Egyptian brain with a share of Kokoro's sound maker, Apache-2.0); what is
ours is everything around it: Egyptian spelling and sounds offline, people, feelings, and a body that costs no quality.

  feelings   are written into the melody, the timing and the strength BEFORE the sound exists, so nothing is ever bent afterwards
  body       a child or a giant is spoken lower/slower (or higher/faster) and played back at another speed: pure resampling, no buzz
  person     a mix of human timbres, a pitch, a body, a way of moving

    x, sr, marks, report = Hangara().say("nour", "انت فين؟", "happy", to="m")
"""
import io
import json
import re
import sys
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import fftconvolve, firwin2, resample

from manner import manner, time as his_time, tune as his_tune
from masri import ROOT

SR = 24000
PACK = ROOT / "open" / "hangara.bin"
BODY8 = ROOT / "open" / "hangara8.bin"                               # everything the voice learned, in one file (pack8)
MOUTH = ROOT / "open" / "mouth.pt"
HEART = ROOT / "open" / "throat8.pt"
FRONT = ROOT / "open/tiny-voca-neural-egyptian-code-switching/code"
MEN = "am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck bm_daniel bm_fable bm_george em_alex im_nicola pm_alex hm_psi".split()
WOMEN = "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nova af_river af_sarah af_sky bf_alice bf_emma bf_isabella bf_lily ef_dora ff_siwis hf_alpha hf_beta if_sara pf_dora".split()
OLD = ["am_santa", "em_santa", "bm_lewis"]
VOICE = {"ziad": {"am_adam": 1}, "karim": {"am_onyx": .65, "bm_daniel": .35}, "nour": {"af_heart": .6, "af_aoede": .4},
         "hakim": {"im_nicola": .6, "bm_daniel": .4}, "teta": {"af_river": .5, "bf_alice": .5}, "tota": {"af_nova": .5, "af_river": .5}}
BODY = {"ziad": (132, 1.0), "karim": (98, .97), "nour": (212, 1.0), "hakim": (106, .94), "teta": (180, .97), "tota": (285, 1.15)}      # usual pitch, size of the head
EGYPT = .45                                                           # the share of the one Egyptian timbre in every voice: it carries the accent, the rest carries the person
HOW_SEX = {"ziad": "m", "karim": "m", "hakim": "m", "nour": "f", "teta": "f", "tota": "f"}


# ── packing: every number in 8 bits, each row with its own scale ──
def pack(share=.35, te=(.8, .1, .1)):
    import torch
    from big import load
    O = ROOT / "open"
    K, B = load(O / "kemetone/kemetone.pth"), load(O / "Kokoro-82M/kokoro-v1_0.pth")
    S, b = K.state_dict(), B.state_dict()
    N = load(O / "Nabra-82M-v0.1/kokoro_arabic.pth").state_dict()
    for k in S:
        if k.startswith("decoder.") and S[k].is_floating_point():
            S[k] = (1 - share) * S[k] + share * b[k]
        if k.startswith("text_encoder.") and S[k].is_floating_point():
            S[k] = te[0] * S[k] + te[1] * b[k] + te[2] * N[k]
    V = {p.stem: torch.load(p, weights_only=True)[120, 0] for p in sorted((O / "Kokoro-82M/voices").glob("*.pt"))}
    V["keme"] = torch.load(O / "kemetone/voices/kemetone.pt", weights_only=True)[120, 0]
    head, blob = [], io.BytesIO()
    for k, t in [*S.items(), ("voices", torch.stack(list(V.values())))]:
        if k.endswith("position_ids"):
            continue
        a = t.float().numpy()
        if a.ndim < 2 or len(a) == 1 or k == "voices":
            a = a.astype(np.float32 if k == "voices" else np.float16)
            blob.write(a.tobytes())
            head.append([k, list(a.shape), str(a.dtype)])
            continue
        s = np.abs(a.reshape(len(a), -1)).max(1) / 127 + 1e-12
        blob.write(s.astype(np.float32).tobytes())
        blob.write(np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))).astype(np.int8).tobytes())
        head.append([k, list(a.shape), "q"])
    h = json.dumps(dict(items=head, voices=list(V))).encode()
    PACK.write_bytes(len(h).to_bytes(4, "little") + h + zlib.compress(blob.getvalue(), 6))
    return PACK.stat().st_size / 1e6


def pack8():
    """the finished voice -> one file, 8 bits a number"""
    Hangara.whole = False
    h = Hangara()
    head, blob = [], io.BytesIO()
    import torch
    for k, x in [*h.m.state_dict().items(), ("voices", torch.stack(list(h.V.values())))]:
        if k.endswith("position_ids"):
            continue
        a = x.float().numpy()
        if a.ndim < 2 or len(a) == 1 or k == "voices":
            a = a.astype(np.float32 if k == "voices" else np.float16)
            blob.write(a.tobytes())
            head.append([k, list(a.shape), str(a.dtype)])
        else:
            s = np.abs(a.reshape(len(a), -1)).max(1) / 127 + 1e-12
            blob.write(s.astype(np.float32).tobytes() + np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))).astype(np.int8).tobytes())
            head.append([k, list(a.shape), "q"])
    b = json.dumps(dict(items=head, voices=list(h.V))).encode()
    BODY8.write_bytes(len(b).to_bytes(4, "little") + b + zlib.compress(blob.getvalue(), 6))
    Hangara.whole = True
    return BODY8.stat().st_size / 1e6


def pack_tongues():
    """The parts of Kokoro that read and time other languages, 8 bits a number."""
    from big import load
    S = {k: v for k, v in load(ROOT / "open/Kokoro-82M/kokoro-v1_0.pth").state_dict().items() if not k.startswith("decoder.") and not k.endswith("position_ids")}
    head, blob = [], io.BytesIO()
    for k, t in S.items():
        a = t.float().numpy()
        if a.ndim < 2 or len(a) == 1:
            blob.write(a.astype(np.float16).tobytes())
            head.append([k, list(a.shape), "float16"])
        else:
            s = np.abs(a.reshape(len(a), -1)).max(1) / 127 + 1e-12
            blob.write(s.astype(np.float32).tobytes() + np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))).astype(np.int8).tobytes())
            head.append([k, list(a.shape), "q"])
    h = json.dumps(dict(items=head, voices=[])).encode()
    TONGUES.write_bytes(len(h).to_bytes(4, "little") + h + zlib.compress(blob.getvalue(), 6))
    return TONGUES.stat().st_size / 1e6


def unpack(PACK=PACK):
    import warnings

    import torch
    from big import _quiet
    warnings.filterwarnings("ignore")
    b = PACK.read_bytes()
    n = int.from_bytes(b[:4], "little")
    h, d, at, S = json.loads(b[4:4 + n]), zlib.decompress(b[4 + n:]), 0, {}

    def take(dt, shape):
        nonlocal at
        a = np.frombuffer(d, dt, int(np.prod(shape)) if shape else 1, at).reshape(shape)
        at += a.nbytes
        return a
    for k, sh, dt in h["items"]:
        if dt == "q":
            s = take(np.float32, sh[:1])
            S[k] = torch.from_numpy(take(np.int8, sh).astype(np.float32) * s.reshape(-1, *[1] * (len(sh) - 1)))
        else:
            S[k] = torch.from_numpy(take(dt, sh).astype(np.float32))
    V = dict(zip(h["voices"], S.pop("voices"))) if h["voices"] else {}
    _quiet()
    from kokoro.model import KModel
    real, torch.load = torch.load, lambda *a, **k: {}
    try:
        m = KModel("x", str(ROOT / "open/kemetone/config.json"), "x")
    finally:
        torch.load = real
    for q in m.modules():
        if hasattr(q, "weight_g"):
            torch.nn.utils.remove_weight_norm(q)
    r = m.load_state_dict(S, strict=False)
    assert not r.unexpected_keys and all(".norm." in k or "position_ids" in k or not V and k.startswith("decoder.") for k in r.missing_keys), r
    if not V:
        m.decoder = None
    return m.eval(), V


# ── spelling -> sounds ──
class Lips:
    """Egyptian text -> IPA, offline: the open Cairene front end (context, gender, numbers, English words) fed by our own reader lafz.py."""
    def __init__(self):
        sys.path.insert(0, str(FRONT))
        import lafz
        from arz_frontend import pipeline as P
        home = str(ROOT / "open/espeak-arz/build")
        P.resolve_espeak, P.verify_arz_voice, P.phonemize_words = lambda r=None: (home, ""), lambda r=None: None, lafz.phonemize_words
        self.g = P.EgyptianG2P(home)

    def __call__(self, text, to=None, lang_=None):
        """-> one IPA line with its stops kept"""
        bits = re.split("([؟?!…]+|[.،,؛;:\n]+)", re.sub("[\"«»“”()\\[\\]*]", " ", text))
        said, stops = [], []
        for i in range(0, len(bits), 2):
            after = bits[i + 1] if i + 1 < len(bits) else "."
            if bits[i].strip():
                said.append(bits[i].strip())
                stops.append(after)
            elif stops and i + 1 < len(bits):
                stops[-1] += after

        def mark(s):
            return "?" if re.search("[؟?]", s) else "!" if "!" in s else "…" if "…" in s or s.count(".") > 1 else "." if re.search("[.\n]", s) else ","
        import lafz
        import nutq

        def one(p):
            lafz.HEARD.clear()
            p = re.sub("[ء-ي]{2,}\u0652(?![ء-ي])", lambda m: lafz.code(m[0]) if len(m[0]) > 4 or m[0] in nutq.SHE_SAID or m[0][1:] in nutq.SHE_SAID else m[0], p)                # she did it: a code word carries the decision through the front end
            self.g._cache.clear()                                    # a word said before must be heard again, or its heavy letters are forgotten
            r = lafz.heavy(self.g(p, addressee=to))
            for w in re.findall("[ء-ي]+", p):
                if w in lafz.HERS:
                    s = lafz.HERS[w]
                    r = re.sub("(" + "ˈ?".join(re.escape(c) for c in s[:-1]) + ")[ie]t(?= )", lambda m: m[1] + s[-1], r)
                if w in lafz.AFTER:
                    r = re.sub("(?<![^ ])" + re.escape(lafz.AFTER[w][0]) + "(?![^ .,?!…])", lafz.AFTER[w][1], r, count=1)
            if "بَرْد" in p:
                r = r.replace("bˈirid", "bˈard")
            if "سافرتها" in p:                                       # I / you travelled it, not she
                r = r.replace("safrˈitha", "safirtˈaha")
            r = re.sub("t[iˈ]*(ˈ?)h([aɑ])ːʃ", lambda m: "t" + ("ɑ" if "ˤ" in r else "a") + "h" + m[1] + m[2] + "ːʃ", r)              # ma-saddaʔtahaash
            if "نَفَسي" in p:
                r = r.replace("nˈifsi", "nˈafasi").replace("nˈafsi", "nˈafasi")
            if re.search("نفسي (في|أ|ا|آ)", p):                        # I long for, not my self
                r = re.sub("nˈafsi(?= [fʔ])", "nˈifsi", r)
            if re.search("(?<![ء-ي])نفس(ك|كَ|كِ|ه|ها|نا|هم|كم|كو) (في|تـ?[ء-ي]{2}|ي[ء-ي]{2}|ن[ء-ي]{2}|أ[ء-ي]{2})", p):
                r = re.sub("nafs(?=ˈ?(?:aha|ina|uhum|uku))|nˈafs(?=(?:ak|ik|u)(?: |$))", lambda m: m[0].replace("a", "i"), r, count=1)
            deep = {w.replace("ˤ", ""): w for w in r.split(" ") if "ˤ" in w}                    # the same word twice: heavy both times
            return flow(" ".join(deep.get(w, w) for w in r.split(" ")))

        def flow(r):
            """words that run into each other in Cairo's mouth"""
            r = re.sub("lˈisˤsˤa (sˤ?)(?=oɣ)", "lˈissa sˤ", r).replace("lˈisˤsˤa", "lˈissa")
            # illeela-di: "this" after its noun leans on the word before it. Weighed in real Cairenes (di1): di is 3.5 dB weaker than the a before it, and that a is half as long again
            r = re.sub("(?<![^ ])((?:[wfblkʔ]?[iae]?|ʕa|wi[bl][ie]?)(?:[ie]l|l(?=[^aeiouɑː ˈ])|lˈ(?=ʔ)|([^aeiouɑː ˈlʔ]ˤ?)ˈ?\\2|ll?ˈ?(?=l|ʔ))[^ ]{2,}) dˈ([ia])(?![^ .,?!…])", r"\1 d\3", r)
            # "believe me" is said with a plain s in Cairo: the whole verb, and nothing else that is written with ص
            r = re.sub("[^ ]*sˤˈ?[ɑa]ddˈ?[ɑaie]ʔ[^ ]*", lambda m: m[0].replace("sˤ", "s").replace("ɑ", "a"), r)
            r = r.replace("taʕˈalli", "taʕˈaːli").replace("jˈa ʔˈibni", "jˈabni").replace("jˈa ʔˈibn ", "jˈabn ").replace("jˈa ʔˈuxti", "jˈaxti")
            r = re.sub("(?<![^ ])ʕˈ?alˈ?a ʔˈ?allˈ?aːh", "ʕalallˈaːh", r)
            r = re.sub("(?<![^ ])(w|f)([ia])ʔ[ie](?=(?:ˈ?[^aeiouɑː]ˤ?){2}|ˈ?[^aeiouɑː]ˤ?ˈ?[^aeiouɑː])", r"\1\2", r)          # and + it-: witxarragit, no catch between them
            r = re.sub("ʔˈinn ʃˈaːʔ[ai]? ʔ?allˈaːh", "ʔinʃɑʔˈɑllɑ", r)
            r = re.sub("(?<=[aiuɑ]) ʔ[ie](?!nn)(?=l(?:ˤ?[^aeiouɑː ]|ˈ|[aeiouɑ])|([^aeiouɑː ˈ]ˤ?)ˈ?\\1)(?=[^ ]{5})", " ", r)           # wallaahi l-aziim: the article gives up its first sound after a vowel
            return r

        def many(p):
            """one phrase in one or more languages: Latin letters belong to the language they are written in"""
            if not re.search("[A-Za-z\u00c0-\u024f]", p):
                return one(p)
            import tongues
            lang = lang_ if lang_ else "en" if re.search("[ء-ي]", p) else tongues.guess(text)
            if lang == "ar":
                return one(p)
            out = []
            for b in re.findall("[^A-Za-z\u00c0-\u024f]+|[A-Za-z\u00c0-\u024f](?:[^ء-ي]*[A-Za-z\u00c0-\u024f0-9%'’])?", p):
                if re.search("[A-Za-z\u00c0-\u024f]", b):
                    e = tongues.say(b, lang)
                    out.append("‹" + (e.replace("ɾ", "t") if re.search("[ء-ي]", p) else e) + "›")                 # meeting, not meering, inside an Arabic line
                elif re.search("[ء-ي0-9٠-٩]", b):
                    m = re.match("(.*?)(?:^|(?<= ))([وفبكل]?)(ال|لل)ـ? ?$", b.strip(), re.S)          # the article leans on the foreign word: il-meeting
                    if m:
                        if m[1].strip():
                            out.append(one(m[1].strip()))
                        out.append({"": "il", "و": "wil", "ف": "fil", "ب": "bil", "ك": "kil", "ل": "lil"}[m[2]] if m[3] == "ال" else "lil")
                    else:
                        out.append(one(b.strip()))
            return " ".join(out).replace("il ‹", "il‹")
        R = [many(p) for p in said]
        return " ".join(self.weigh(r) + mark(s) for r, s in zip(R, stops) if r)

    @staticmethod
    def weigh(s):
        """The weight of a word sits on the word, not on the little 'and' or 'will' glued before it."""
        s = re.sub(r"(?<![^ ])wˈi(m|f|k|b|l)([ia])(?=(?:ʃ|n|ss|)(?: |$))", r"wi\1ˈ\2", s)                      # wi-mísh, wi-fí, wi-báss
        s = re.sub(r"(?<![^ ])wˈi([^aeiouɑː ˈ]ˤ?)([aeiouɑ])(?=[^aeiouɑː ˈ]ˤ?[aeiouɑ])", r"wi\1ˈ\2", s).replace("wˈalaw", "walˈaw")
        s = re.sub(r"(?<![^ ])([bl])ˈi([^aeiouɑː ˈ]ˤ?)([aeiouɑ])(?=[^aeiouɑː ˈ]ˤ?[aeiouɑ])", r"\1i\2ˈ\3", s)      # wi-kída, wi-xárag, wa-láw
        return re.sub(r"(?<![^ ])((?:wi)?h)ˈ([aɑ][tnj])([aeiouɑ])(?=[^aeiouɑː ][aeiouɑ])", r"\1\2ˈ\3", s)            # ha-túʔaʕ


TONGUES = ROOT / "open" / "tongues.bin"                              # the brain that reads other languages (Kokoro's own reader and timing, Apache-2.0)
VOW = "aeiouɑ"
VOWELS = VOW + "AIOWYæɒɐɔəɚɛɜɪʊʌᵻyøœ"


def strip(ipa):
    """foreign spans are written between ‹ and ›  -> the line without the marks, and for every letter: is it foreign?"""
    out, own, on = [], [], False
    for c in ipa:
        if c in "‹›":
            on = c == "‹"
        else:
            out.append(c)
            own.append(on)
    return "".join(out), own


STOPS = " ,.!?…;:"
OPEN = np.array([0, 0, -1, -.6, 0, .5, 1, 1.1, 1, .8])
GRID = [0, 100, 250, 500, 1000, 2000, 3200, 5000, 8000, 12000]


def tone(x, a, b=None):
    """A gentle equaliser that may travel from curve a to curve b (dB on GRID): linear, so it cannot buzz."""
    def go(c):
        return fftconvolve(x, firwin2(1025, GRID, 10 ** (np.asarray(c, float) / 20), fs=SR), "same")
    y = go(a)
    if b is not None and np.abs(np.subtract(a, b)).max() > .3:
        u = np.linspace(0, 1, len(x))
        y = y * (1 - u) + go(b) * u
    return y


def still(x, step=40, low=2300):
    """The throat whistles: thin tones that stand still (every 40 Hz, the pace of its frames) while the voice moves. Together they are a faint buzz.
    Where such a line stands above its neighbours it is brought down to them; the voice between the lines is not touched."""
    from scipy.signal import istft, stft
    n, hop = 4800, 1200
    f, t, X = stft(x, SR, nperseg=n, noverlap=n - hop)
    c = np.arange(low // step * step, 11980, step) // 5
    A = np.abs(X)
    near = np.median(np.stack([A[c + d] for d in (-5, -4, -3, 3, 4, 5)]), 0) + 1e-12
    long = np.sqrt(smooth(A[c] ** 2, 4, axis=1) / smooth(near ** 2, 4, axis=1))                       # a tone lasts; a harmonic of the voice passes by
    tone_ = np.clip((20 * np.log10(long) - 1) / 3, 0, 1)
    for d in (-2, -1, 0, 1, 2):
        a = A[c + d]
        X[c + d] *= 1 - tone_ * (1 - np.minimum(1, .8 * near / np.maximum(a, 1e-12)))
    gone = x - istft(X, SR, nperseg=n, noverlap=n - hop)[1][: len(x)]
    env = lambda y: np.sqrt(np.convolve(y ** 2, np.ones(240) / 240, "same") + 1e-12)
    return x - gone * np.minimum(1, .7 * env(x) / env(gone))         # and it leaves nothing behind in the silences: never takes away more than is there


CLEAR = np.array([-12.0, -16.0, -19.5, -27.0])                       # how much of an open voice lies in 1-2, 2-4, 4-7 and 7-11.5 kHz, against 0.1-1 kHz


def opened(x, how=.9, most=10):
    """A voice that sounds closed is opened as far as it is closed, and no further."""
    from scipy.signal import stft
    f, _, X = stft(x, SR, nperseg=1024)
    P = np.abs(X) ** 2
    P = P[:, P.sum(0) > P.sum(0).max() * 10 ** -2.5].mean(1)
    s = [10 * np.log10(P[(f >= a) & (f < b)].sum() + 1e-12) for a, b in ((100, 1000), (1000, 2000), (2000, 4000), (4000, 7000), (7000, 11500))]
    g = np.clip(how * (CLEAR - (np.array(s[1:]) - s[0])), 0, most)
    return fftconvolve(x, firwin2(1025, [0, 700, 1450, 2900, 5300, 7600, 12000], 10 ** (np.r_[0, 0, g, g[-1]] / 20), fs=SR), "same")


def even(x, most=4.5):
    """no syllable jumps out of its neighbours: what stands more than `most` dB above the second around it is brought back"""
    n, h = int(.06 * SR), 240
    e = 10 * np.log10(np.convolve(x ** 2, np.ones(n) / n, "same")[::h] + 1e-9)
    on = e > e.max() - 22
    if on.sum() < 40:
        return x
    mid = np.array([np.percentile(e[max(0, i - 60): i + 61][on[max(0, i - 60): i + 61]], 60) if on[max(0, i - 60): i + 61].any() else e[i] for i in range(len(e))])
    g = smooth(-.75 * np.maximum(0, e - mid - most), 3)
    return x * 10 ** (np.interp(np.arange(len(x)), np.arange(len(g)) * h, g) / 20)


def hue(me, k, force):
    """The colour of a person in a mood at the start and at the end of the line: two curves for tone()."""
    o, near = np.log2(np.maximum(GRID, 60) / np.float64(700)), np.array([0, 0, 0, 0, 0, .5, 1, .6, .2, 0])

    def at(j):
        slope = 1.1 * k["tilt"][j] * force + .5 * k["press"][j] * force - 1.2 * me.get("dark", 0)
        return np.clip(slope * np.clip(o, -1.5, 3), -7, 7) + near * (.35 * me.get("ring", 0) + .6 * k["near"] * force)
    return at(0), at(1)


# Letters the voice never had: the vowels that stand beside a heavy letter (ص ط ض ظ) are shares of vowels it knows. slot: {known letter: share}
HEAVY = {"ʝ": {"i": .7, "ɑ": .3}, "ɕ": {"ʌ": .5, "i": .5}, "ɐ": {"a": .5, "ɑ": .5}}
# Weighed in 27 Cairenes (sad3, sad4): a ص darkens its vowels nearly as much as a ط (-1.1 against -1.2 bark after it, -1.7 against -2.1 before it), in the next syllable too.
# But not in every word: مصر صعب صفة خالص صحاب are the darkest, صدّق حصل صغير فرصة شخصية the lightest. There is no one rule for the letter; there is a habit for the word.
DEEP = {"s": .7, "z": .8, "t": .9, "d": .9}
LIGHTER = re.compile("sˤɑdd[ɑi]ʔ|ʔɑsˤd|sˤoɣɑjj|ħɑsˤɑl(?!l)|fursˤ|ʃɑxsˤ[ei]jj|[tj]esˤħ")
TONGUE = {"i": "ʝ", "e": "ɕ"}


def sink(x, spots, size=1.0, warp=.8):
    """What makes a letter heavy: the back of the tongue comes down and the second formant sinks with it, just before the letter and just after.
    Only the smooth outline of the spectrum moves, so nothing buzzes. spots: [(from s, to s)]"""
    if not spots:
        return x
    from scipy.signal import istft, stft
    n, hop = 768, 96
    f, t, X = stft(x, SR, nperseg=n, noverlap=n - hop)
    w = np.zeros(len(t))
    for p, q, *deep in spots:
        w = np.maximum(w, np.interp(t, [p - .09, p - .02, q + .03, q + .13], [0, 1, 1, 0]) * (deep[0] if deep else 1))
    c = np.fft.irfft(np.log(np.abs(X) + 1e-4 * np.abs(X).max()), axis=0)
    c[30:-29] = 0
    e = np.fft.rfft(c, axis=0).real
    k = np.array([0, 700, 1100, 1900, 3200, 24000]) * size
    g = np.interp(f, k, np.array([0, 700, 1100 / warp ** .8, 1900 / warp, 3300, 24000]) * size)
    d = np.stack([np.interp(g, f, e[:, i]) for i in range(e.shape[1])], 1) - e
    return istft(X * np.exp(np.clip(d, -2, 1.6) * w), SR, nperseg=n, noverlap=n - hop)[1][: len(x)]


# an r with no i beside it is heavy in Cairo (naharda, barra, ba'ra: .94 of a full heavy a in 623 real ones, and ours the same) except in these: she-who-does (ʔadra from ʔaadir: its i is gone
# but the a stays light, .13), madrasa .12, fikra .13, and what is made from ghayyar .1
LIGHT_R = re.compile("^(?:[wfbhlk]i?|ʔ?il|l|wil|bil|lil|hal|miʃ)?(?:ʔadra|ʕarfa|fakra|farʔa|sahra|xasra|ʃakra|barda|sarʔa|ħarʔa|warsa|kasra|naʃra|zajra|dajra|ħajra|ɣajra|ʃarba|ʃarja|ʔarja|harba|ʔaxra|kafra|naːdra|nadra|mahra|ʕabra|ɡahza|m[iu]safra|minawwara|m[iu]kasːra|madrasa|madras(?:it|t).*|fikra|fikrit.*|bukraː?|.*ɣajjar.*|ʕarfaː.*|ʔadraː.*|fakraː.*)$")


def light(w):
    """a word with nothing heavy in it (its r stands beside an i): every a in it is the light a of mama and imbaariH"""
    z = w.replace("ˈ", "").strip(".,!?…;:")
    if re.search("[ɑˤ]", z) or re.search("^(ʔi)?rraːɡil|allaːh", z):
        return False
    return bool(LIGHT_R.match(z)) and not z.startswith("bukra") or all(re.search("[ie]ː?r|r+[ie]", z[max(0, m.start() - 2): m.end() + 2]) for m in re.finditer("r+", z))


def second(x, t, size=1.0, w=.016):
    """the second formant (Hz) at a moment, or None"""
    from scipy.linalg import solve_toeplitz
    from scipy.signal import lfilter, resample_poly
    y = x[max(0, int((t - w) * SR)): int((t + w) * SR)]
    if len(y) < 480:
        return None
    y = resample_poly(y, 13, 30)                                     # 10.4 kHz
    y = lfilter([1, -.95], 1, y) * np.hamming(len(y))
    r = np.correlate(y, y, "full")[len(y) - 1:][:12]
    if r[0] < 1e-9:
        return None
    try:
        z = np.roots(np.r_[1, -solve_toeplitz(r[:-1], r[1:])])
    except Exception:
        return None
    z = z[z.imag > 0]
    f, b = np.angle(z) * 5200 / np.pi, -np.log(np.abs(z)) * 10400 / np.pi
    f = np.sort(f[(b < 500) & (f > 200)])
    return f[1] if len(f) > 1 and 200 < f[0] < 1150 * size and 750 * size < f[1] < 2700 * size else None


def bright_a(x, spots, size=1.0, much=1.6):
    """The voice is not steady about its light a: in one word the first is light and the next heavy (maamɑ, imbɑɑriH). It listens to every one of them, and an a that sank is
    brought back where a Cairene keeps it. Only the smooth outline of the spectrum moves. spots: [(from s, to s, where the second formant belongs, Hz)]"""
    jobs = []
    for a, b, aim in spots:
        z = [second(x, a + (b - a) * u, size) for u in (.3, .5, .7)]
        z = [q for q in z if q]
        if len(z) > 1 and np.median(z) < aim * .97:
            jobs.append((a, b, float(np.median(z)), float(np.median(z) * min((aim / np.median(z)) ** much, 1.42))))
    if not jobs:
        return x
    from scipy.signal import istft, stft
    n, hop = 768, 96
    f, t, X = stft(x, SR, nperseg=n, noverlap=n - hop)
    c = np.fft.irfft(np.log(np.abs(X) + 1e-4 * np.abs(X).max()), axis=0)
    c[30:-29] = 0
    e = np.fft.rfft(c, axis=0).real
    d = np.zeros_like(e)
    for a, b, was, now in jobs:
        w = np.interp(t, [a - .025, a + .012, b - .012, b + .025], [0, 1, 1, 0])
        g = np.interp(f, [0, 820 * size, now, max(2900 * size, now * 1.25), 24000], [0, 820 * size, was, max(2900 * size, now * 1.25), 24000])
        i = np.flatnonzero(w > 0)
        d[:, i] += np.stack([np.interp(g, f, e[:, k]) - e[:, k] for k in i], 1) * w[i]
    y = istft(X * np.exp(np.clip(d, -1.8, 1.8)), SR, nperseg=n, noverlap=n - hop)[1][: len(x)]
    return np.pad(y, (0, len(x) - len(y)))


def hush(x, spots, much=1.0):
    """The hiss of a ص is lower and rounder than that of a س (350 Hz lower in real mouths; ours was 100): the tongue is hollow and the lips a little round."""
    if not spots or not much:
        return x
    w = np.zeros(len(x))
    for a, b in spots:
        i, j, f = max(0, int((a - .008) * SR)), min(len(x), int((b + .008) * SR)), int(.012 * SR)
        if j - i > 2 * f:
            r = np.ones(j - i)
            r[:f] = np.sin(np.linspace(0, np.pi / 2, f)) ** 2
            r[-f:] = r[:f][::-1]
            w[i:j] = np.maximum(w[i:j], r)
    y = fftconvolve(x, firwin2(513, [0, 900, 1600, 3400, 4800, 7000, 12000], 10 ** (np.array([0, 0, 3.2, 3.0, 0, -3.0, -3.5]) * much / 20), fs=SR), "same")
    return x + (y - x) * w


def glottis(x, F, size, airy=0.0, bright=0.0):
    """How the folds meet. When they stay a little open the first tone grows over the second (sadness, tenderness, awe: +4 to +7 dB in a real actress); when they meet hard the
    upper tones come forward (anger, excitement: +5 to +7 dB above 1 kHz). Both are only gains that glide with the pitch: no noise is added, nothing can buzz. F: her pitch, 80 times a second of the throat's time."""
    if abs(airy) < .2 and abs(bright) < .2:
        return x
    from scipy.signal import istft, stft
    n, hop = 2048, 256
    f, t, X = stft(x, SR, nperseg=n, noverlap=n - hop)
    F = np.asarray(F, float)
    on = F > 45
    if on.sum() < 5:
        return x
    p = np.interp(np.arange(len(F)), np.flatnonzero(on), F[on]) * size                     # what is heard after the body is put on
    at = (np.arange(len(F)) + .5) * 300 / size / SR
    p, v = np.interp(t, at, p), smooth(np.interp(t, at, on.astype(float)), 2)
    low = airy / (1 + (f[:, None] / (1.45 * p[None])) ** 8)                                # only the first tone
    high = bright * np.interp(f, [0, 700, 1300, 4500, 7000, 12000], [0, 0, 1, 1, .5, 0])[:, None]
    e = np.sqrt((x ** 2).mean())
    y = istft(X * 10 ** ((low + high) * v[None] / 20), SR, nperseg=n, noverlap=n - hop)[1][: len(x)]
    y = np.pad(y, (0, len(x) - len(y)))
    return y * e / (np.sqrt((y ** 2).mean()) + 1e-12)


SMALL = set("min mn fi ʕala ja li la ma wi wana da di dˈa ʔilli illi ʔinn law ʔaw ʔana lak lik ʕan maʕ bi ʔan wida wimin wifi wiʕala kida ʔinta ʔinti bass".split())


class Hangara:
    deep, soft_s, _woman = DEEP, True, None
    whole = True
    round_s = .6
    lifts = (2050, 1850, .88)                                        # where the second formant of a long and a short light a belongs in a woman's mouth (Hz); a man's share of it
    fair = .25                                                       # how far the long light a leans to the front
    luck = 0
    felt = (.9, 1.0)                                                 # a feeling must not close the voice: it stays as open as the calm one (it was .3, .6 and sounded thick)
    pure = .5                                                        # how far a cycle that is unlike its neighbours is brought to them (purify.py)
    throws = 3                                                       # it listens to itself (oddly.py); a sentence with a squeak in it is said again, at most so many times
    roof = (10, 5)                                                   # how high a lived feeling may climb: free up to here, then ever harder (semitones)
    calm, clear = True, .9                                           # take the throat's own whistle out; open a closed voice
    easy = .6                                                        # a machine opens every line high and lets it fall; people start in the middle (measured, vowel by vowel)
    wide = .85                                                       # real Cairenes move their voice more than the melody we were given
    watch = .8                                                       # how much of the real Egyptian timing (saa.py) is used
    air = 2.7                                                        # dB
    own_tune, own_clock = 0.6, 0.0                                   # how much of the tune and the clock is the Egyptian voice's own, the rest is the conductor's
    live, drag = .3, 0.0                                            # her tune and her clock (she is not Egyptian)
    dye = 1.0                                                        # how deep the colour of a feeling goes into the voice
    spirit_way = dict(melody=.7, range=1.0, up=0.0, time=.9, gain=.5, deep=1.6, size=1.25)   # how much of the performance is his
    # weighed on 33 lines against the performances: anger and surprise are heard better, and with every word whole, as a light hand on his own tune (the actor's anger was not even heard as anger)
    halves = {"angry": .8, "shouting": 1.0, "surprised": .7, "scared": .7, "crying": .9, "sad": .9, "tender": .9, "sarcastic": 1.0, "begging": .9, "tired": .9, "disgusted": .9, "proud": .9}
    lag = 1.8                                                        # this mouth speaks 44 ms before its letters (measured): hand them over that much later, in 25 ms frames

    def __init__(self, listen=False, threads=None):
        import torch
        self.t = torch
        if threads:
            torch.set_num_threads(threads)
        one = BODY8.exists() and self.whole
        self.m, self.V = unpack(BODY8 if one else PACK)
        from maestro import Maestro
        self.maestro = Maestro()
        if MOUTH.exists() and not one:                                           # what it learned from the Egyptian reader (teach.py)
            S = torch.load(MOUTH, weights_only=True)
            self.m.text_encoder.load_state_dict({k.removeprefix("te."): v.float() for k, v in S.items() if not k.startswith("de.")})
            if any(k.startswith("de.") for k in S):
                self.m.decoder.decode.load_state_dict({k[3:]: v.float() for k, v in S.items() if k.startswith("de.")})
        e = self.m.text_encoder.embedding.weight.data
        for k, d in HEAVY.items():
            e[self.m.vocab[k]] = sum(w * e[self.m.vocab[a]] for a, w in d.items())
        if HEART.exists() and not one:                                           # what anger, joy and tears do to a voice (teach_heart.py)
            self.m.decoder.load_state_dict({k: v.float() for k, v in torch.load(HEART, weights_only=True)["decoder"].items()})
        from soul import BOX, Soul
        self.soul = Soul() if BOX.exists() else None
        from ruh import BOX as SPIRIT, Ruh
        self.ruh = Ruh() if SPIRIT.exists() else None
        self.lips, self.said, self._abroad = None, "", None
        from saa import BOX as WATCH, Saa
        self.saa = Saa() if WATCH.exists() else None

    @property
    def abroad(self):
        """the reader of other languages, taken out of its box the first time somebody needs it"""
        if self._abroad is None:
            self._abroad = unpack(TONGUES)[0]
        return self._abroad

    # ── who ──
    def timbre(self, me, egypt=None):
        """-> (sound of the voice, usual pitch, body size)"""
        known = me["name"] in VOICE and me["sex"] == HOW_SEX[me["name"]] and "voice" not in me
        r = np.random.default_rng(me["seal"])
        w = VOICE[me["name"]] if known else me.get("voice")
        if isinstance(w, str):
            w = {w: 1}
        if not w:
            pool = WOMEN if me["reader"] == "f" else MEN + (OLD * 2 if me["age"] > 58 else [])
            w = {}
            for i, q in zip(r.choice(len(pool), 3, replace=False), r.dirichlet([2, 1.2, .5])):
                w[pool[i]] = w.get(pool[i], 0) + float(q)
        z = sum(w.values())
        a = 0 if "keme" in w else EGYPT if egypt is None else egypt
        if self._woman is None:                                      # what makes a voice a woman's: the Egyptian timbre is hers, so a man gets it without that part
            M, W = (sum(self.V[k] for k in x) / len(x) for x in (MEN, WOMEN))
            u, k = (W - M)[:128], (self.V["keme"] - M)[:128]
            self._woman = self.t.cat([u * float(k @ u / (u @ u)), self.t.zeros(128)])
        s = sum(self.V[k] * (q / z) for k, q in w.items()) * (1 - a) + (self.V["keme"] - (0 if me["reader"] == "f" else 1) * self._woman) * a
        if known:
            return (s, *BODY[me["name"]])
        size = float(np.clip(np.sqrt(me["throat"] * me["mouth"]), .7, 1.4))
        if me["age"] >= 13 and me.get("growl", 0) < .2:
            size = 1 + .6 * (size - 1)
        return s, me["hz"], size

    @staticmethod
    def spell(ipa):
        """How the voice wants it written, one letter for one letter: long e and long o have letters of their own (teach.py)."""
        if Hangara.soft_s:                                           # the few words whose ص is lighter in real mouths
            ipa = " ".join(w.replace("ɑ", "ɐ") if "sˤ" in w and LIGHTER.search(w.replace("ˈ", "")) else w for w in ipa.split(" "))
        ipa = re.sub("(?<=ˤ)(ˈ?)([ie])|(?<!(?<![^ ])m)(?<!(?<![^ ])mˈ)([ie])(?=ː?[stdz]ˤ)", lambda m: (m[1] or "") + TONGUE[m[2] or m[3]], ipa)
        return re.sub("[eo](?=ː)", lambda m: "ɛɔ"["eo".index(m[0])], ipa)

    @staticmethod
    def breaks(q, du, key=(), wait=None):
        """A long stop must not reach the voice as a long stop: it would go on singing the last letter. It gets a short one, and the rest is real silence, put in afterwards.
        -> times, [(first and last letter of the stop, seconds of silence)]"""
        du, out, i = du.copy(), [], 1
        for i, c in enumerate(q, 1):                                 # and no letter inside a word is held longer than a Cairene holds it
            long = i < len(q) and q[i] == "ː"
            x, most = du[i] + (du[i + 1] if long else 0), (.165 if long else .115) if c in VOW else .13 if c in "fsʃxħtkzɡʒq" else .095
            if i in key:                                             # the word the feeling sits on may be sung
                most = .30 if long else .20
            if c not in " ,.!?…;:ˈˌː" and x > most:
                du[i: i + 1 + long] *= (most + .3 * (x - most)) / x
        i = 1
        while i <= len(q):
            j = i
            while j <= len(q) and q[j - 1] in " ,.!?…;:":
                j += 1
            if j > i:
                if 1 < i and j <= len(q):                            # between two words
                    stop_ = any(c != " " for c in q[i - 1:j - 1])
                    room, all_ = .11 if stop_ else .03, du[i:j].sum()
                    if wait and not stop_ and any(z in wait for z in range(i, j)):               # the breath before the word that matters
                        du[i:j] = .06 / (j - i)
                        out.append((i, j, max(wait[z] for z in range(i, j) if z in wait)))
                        i = j
                        continue
                    if all_ > room:
                        du[i:j] *= room / all_
                        if not stop_:                                # between two plain words nobody goes silent: whoever waits, waits on the end of the word he is saying
                            v = next((k for k in range(i - 1, max(0, i - 5), -1) if q[k - 1] in VOW), None)
                            if v:
                                du[v] += min(.05, .45 * (all_ - room))
                        elif all_ - room > .05:
                            out.append((i, j, Hangara.rest * (all_ - room)))
                i = j
            i += 1
        return du, out

    twice = {"j": .085, "m": .095, "l": .095, "n": .095, "w": .09, "r": .08, "b": .10, "d": .10, "t": .115, "s": .135, "ʃ": .135}

    def weights(self, q, du):
        """To the hundredth of a second: a doubled letter (mayya) that is held too long is as strange as one that is not held at all. Real Cairenes: j 66 ms, m 81, l 83, s 125; ours stood 30-40 percent over that.
        And a word that ends in two letters (ghiriqt) must give both of them their time, or the last is swallowed."""
        du, n = du.copy(), len(q)
        i = 1
        while i <= n:
            c = q[i - 1]
            j = i + 1
            while j <= n and q[j - 1] in "ˈˌ":
                j += 1
            if c in self.twice and j <= n and q[j - 1] == c:
                x, most = du[i:j + 1].sum(), self.twice[c]
                if x > most:
                    du[i:j + 1] *= (most + .3 * (x - most)) / x
                i = j + 1
                continue
            if c not in " ,.!?…;:ˈˌː" + VOWELS and j <= n and q[j - 1] not in " ,.!?…;:ː" + VOWELS and (j == n or q[j] in " ,.!?…;:"):
                du[i], du[j] = max(du[i], .055), max(du[j], .08)
            i += 1
        return du

    soft = (.6, .5, .4)                                             # the catch before a letter (saddaʔni), between vowels (baʔa), after a letter

    def gently(self, tx, q, start, F, E, far):
        """The catch (ء and Cairo's ق) as Cairenes do it: the throat narrows, it does not shut. Measured on real people: 7 dB deep before a letter, ours fell 15 and
        what followed sounded like a new vowel. The voice goes on through it, and keeps a share of its strength and of the vowel it cuts."""
        tx, F, E, at = tx.clone(), F.copy(), E.copy(), np.arange(len(F)) + .5
        say = [i for i, c in enumerate(q, 1) if c not in "ˈˌː"]
        for n, i in enumerate(say):
            if q[i - 1] != "ʔ" or far[i] or not n or n + 1 >= len(say):
                continue
            a, b = say[n - 1], say[n + 1]
            va, vb = q[a - 1] in VOW, q[b - 1] in VOW
            if va and vb:
                s, near = self.soft[1], (tx[..., a] + tx[..., b]) / 2
            elif va and q[b - 1] not in " ,.!?…;:":
                s, near = self.soft[0], tx[..., a]
                if n + 2 >= len(say) or q[say[n + 2] - 1] in " ,.!?…;:":            # ghiriʔt: the catch is all that is left of the q, it must be heard
                    s *= .35
            elif vb and q[a - 1] not in " ,.!?…;:":
                s, near = self.soft[2], tx[..., b]
            else:
                continue
            tx[..., i] = (1 - .6 * s) * tx[..., i] + .6 * s * near
            u, v = start[i] - 2, start[i + 1] + (2 if vb else 0)
            z, side = np.flatnonzero((at > u) & (at < v)), np.flatnonzero(((at > u - 7) & (at <= u)) | ((at >= v) & (at < v + 7) & vb))
            if len(z) and len(side):
                E[z] = np.maximum(E[z], (1 - s) * E[z] + s * np.interp(at[z], at[side], E[side]))
                w = side[F[side] > 45]
                if len(w):
                    F[z] = np.where(F[z] > 45, F[z], np.interp(at[z], at[w], F[w]) * .97)
        return tx, F, E

    voice_all = True

    def sounded(self, f, q, start, far):
        """A vowel is a sounding thing. Where the melody we were given falls silent on one (the last "di" of a line was whispered away: 20 ms heard, Cairenes 50-80), the voice goes on through it."""
        on, at, M = f > 45, np.arange(len(f)) + .5, len(f)
        if on.sum() < 4:
            return f
        need = np.zeros(M, bool)
        for i, c in enumerate(q, 1):
            if c in VOW and not far[i]:
                j = i + 1 + (i < len(q) and q[i] == "ː")
                a = i - 1
                while a > 0 and q[a - 1] in "ˈˌ":
                    a -= 1
                a = a if a > 0 and q[a - 1] in "bdɡzmnlrwjʕɣ" and not far[a] else i          # and so is a voiced letter that leads into it
                need |= (at > start[a] + 2) & (at < start[j] + (2 if j <= len(q) and q[j - 1] in " ,.!?…;:" else 1))
        new = need & ~on
        if not new.any():
            return f
        l = np.interp(at, at[on], np.log2(f[on]))
        end = np.flatnonzero(on)[-1]
        l = np.where(at > end + 1, l - .010 * (at - end - 1), l)     # after the last sounding moment it goes on sinking a little
        return np.where(new, 2 ** l, f)

    lip = (1, -.5)
    hiss = {"x": (1, -2, {"x": .6})}                                                        # letter: (how far its voice is taken out, how much stronger it is blown, {other letters mixed in})

    def breathe(self, tx, q, start, F, E, far):
        """a letter made of breath has no voice in it"""
        tx, F, E, at = tx.clone(), F.copy(), E.copy(), np.arange(len(F)) + .5
        for i, c in enumerate(q, 1):
            if c in self.hiss and not far[i]:
                dry, push, mix = self.hiss[c]
                z = (at > start[i] + self.lip[0]) & (at < start[i + 1] + self.lip[1])
                if dry:
                    F[z] = 0
                E[z] += push
                if mix:
                    tx[..., i] = (1 - sum(mix.values())) * tx[..., i] + sum(w * self.letter(m) for m, w in mix.items())
        return tx, F, E

    def letter(self, c):
        """how the voice thinks of a letter by itself, between two calm vowels"""
        self._letters = getattr(self, "_letters", {})
        if c not in self._letters:
            t, m = self.t, self.m
            ids = t.tensor([[0, *[m.vocab[x] for x in "ˈa" + c + "a"], 0]])
            self._letters[c] = m.text_encoder(ids, t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool))[..., 3]
        return self._letters[c]

    @staticmethod
    def silence(x, at, gaps):
        """opens the line at the quietest point of every stop. The voice dies away into the stop and grows out of it; it is never cut. -> wave, a clock: old moment -> new moment"""
        e = np.sqrt(np.convolve(x ** 2, np.ones(240) / 240, "same"))
        cut, f = [], 144
        for i, j, sec in gaps:
            a, b = int(at[i] * SR), min(len(x) - f, int((at[j] + .02) * SR))
            if b - a > 2 * f:
                cut.append((a + f + int(np.argmin(e[a + f:b])), int(sec * SR)))
        out, p, n0 = [], 0, 1200
        fall = np.cos(np.linspace(0, np.pi / 2, n0)) ** 2
        for c, n in cut:
            gap = np.zeros(n)
            k = min(n0, n, len(x) - c)
            gap[:k] += (x[c:c + n0][:k]) * fall[:k] if k == n0 else x[c:c + k] * np.linspace(1, 0, k) ** 2          # what would have followed, dying away
            k = min(n0, n, c)
            gap[n - k:] += x[c - k:c] * (fall[::-1] if k == n0 else np.linspace(0, 1, k) ** 2)                      # what came before, growing back
            out += [x[p:c], gap]
            p = c
        return np.concatenate([*out, x[p:]]), lambda s: s + sum(n for c, n in cut if s * SR >= c) / SR

    rest, floor = .7, 57                                             # how much of the conductor's stops is kept; how far under the voice the air of the room lies (dB)

    def room_tone(self, x):
        """There is no absolute silence between people. The faintest air, the same from the first moment to the last, so that no stop sounds as if the sound was switched off."""
        if not self.floor:
            return x
        n = np.random.default_rng(len(x)).normal(size=len(x) + 4096)
        n = fftconvolve(n, firwin2(513, [0, 60, 150, 500, 1500, 4000, 8000, 12000], [0, .3, 1, .7, .35, .16, .07, .02], fs=SR), "same")[2048:2048 + len(x)]
        e = np.sqrt(np.convolve(x ** 2, np.ones(480) / 480, "same"))
        n *= np.percentile(e, 90) * 10 ** (-self.floor / 20) / np.sqrt((n ** 2).mean())
        f = min(960, len(x) // 4)
        n[:f] *= np.linspace(0, 1, f)
        n[-f:] *= np.linspace(1, 0, f)
        return x + n

    # ── the sound ──
    def sing(self, ipa, me, k, force=1.0, bend=None, pace=1.0, act=None, spirit=None):
        """One sentence. k: a feeling (feel.feel). act: (feeling, which performance) lived by the actress (soul.py).
        spirit: (whose performances, how strongly, which one, is this the opening / the closing sentence): a whole performance (ruh.py). -> wave, [(time, sound, stressed)]"""
        t, m = self.t, self.m
        tim, hz, size = self.timbre(me)
        size = size * (1 - k["smile"] * min(force, 1.3))             # spread lips make a shorter throat: a smile is heard, though the pitch is the same
        if act:
            from soul import PLAY
            part = PLAY[act[0]]                                      # keep: how much of the numbers of feel.py stays under the lived performance
            z = part.get("keep", 0)
            k = {**k, **{a: tuple(x * (.4 + .6 * z) for x in k[a]) for a in ("tilt", "vol")}, "near": k["near"] * (.5 + .5 * z), "move": tuple(x * z for x in k["move"]), "open": 1 + (k["open"] - 1) * z, "last": k["last"] * z,
                 "hit": (.3 + .7 * z) * k["hit"], "rate": 1 + (k["rate"] - 1) * z, "trem": (.5 + .5 * z) * k["trem"]}
            u, z = self.soul.colour(act[0]) * self.dye * part.get("dye", 1) * min(force, 1.5), min(.5, part.get("her", 0) * force)      # her: a little of the one who knows how it feels
            tim = tim + self.t.tensor(np.r_[u + z * (self.soul.her - tim[:128].numpy()), np.zeros(128)], dtype=self.t.float32)
        ipa, alien = strip(ipa)
        spots = [i - n for n, i in enumerate(i for i, c in enumerate(ipa) if c == "°")]              # the words the feeling sits on (nabr.py)
        alien, ipa = [f for c, f in zip(ipa, alien) if c != "°"], ipa.replace("°", "")
        if any(alien) and not any(c not in " ,.!?…;:ˈˌː" and not f for c, f in zip(ipa, alien)) and not act:       # a line all in another language: the timbre he speaks it with
            tim = self.timbre(me, .3)[0]
        q = [c for c in ipa if c in m.vocab]
        voc = self.spell(ipa)
        ids = t.tensor([[0, *[m.vocab[c if f else v] for c, v, f in zip(ipa, voc, alien) if c in m.vocab], 0]])
        far = np.array([False, *[f and c not in " ,.!?…;:" for c, f in zip(ipa, alien) if c in m.vocab], False])
        abroad = any(alien) and not any(c not in " ,.!?…;:" and not f for c, f in zip(ipa, alien))      # the whole line is in another language
        n, mask = t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool)
        way = self.V["keme"][None, 128:]
        brain = m
        if abroad:                                                   # then somebody who knows it sets the time and the tune
            e_ = .3 if not act else EGYPT
            brain, way = self.abroad, (tim[None, 128:] - e_ * self.V["keme"][None, 128:]) / (1 - e_)
        with t.no_grad():
            p = brain.predictor
            d = p.text_encoder(brain.bert_encoder(brain.bert(ids, attention_mask=(~mask).int())).transpose(-1, -2), way, n, mask)
            share = t.sigmoid(p.duration_proj(p.lstm(d)[0])).sum(-1)[0].numpy()
            # time: every sound lasts what an Egyptian gave it; words run into each other; only real stops are silent
            sy, st, own, c, (tune, voiced, _), _ = self.maestro.read(ipa, me["reader"], alien=alien)
            pos = {}
            for i, ch in enumerate(ipa):
                if ch in m.vocab:
                    pos[i] = len(pos) + 1
            du, strong = np.zeros(len(share)), np.zeros(len(share))
            for i, mine in enumerate(own):
                mine = [pos[j] for j in mine if j in pos]
                if not mine:
                    continue
                w = np.array([0 if q[j - 1] in "ˈˌ" else max(share[j], .3) for j in mine])
                du[mine] += (c[i + 1] - c[i]) * w / max(w.sum(), 1e-9)
                if st[i] == 1:
                    strong[next((j for j in mine if q[j - 1] in VOWELS), mine[-1])] = 1
            if self.own_clock and not abroad:
                mine_ = np.where([False, *[ch in "ˈˌ" for ch in q], False], 0, share / 40)
                w_ = np.array([True, *[ch not in " ,.!?…;:" for ch in q], True])
                du = np.where(w_, (1 - self.own_clock) * du + self.own_clock * mine_ * du[w_].sum() / max(mine_[w_].sum(), .01), du)
            if abroad:
                du = np.where([False, *[ch in "ˈˌ" for ch in q], False], 0, share / 40)
            elif self.watch and self.saa:                            # what real Cairenes do with every letter in this place (saa.py)
                from saa import letters
                L_, was = letters(ipa), du.copy()
                for (s_, _, _, mine), z_ in zip(L_, self.saa.gain(L_)):
                    if s_ not in "#|":
                        for j in mine:
                            if j in pos and not far[pos[j]]:
                                du[pos[j]] *= np.exp(np.clip(self.watch * z_, -.27 if s_[-1] == "ː" else -.6, .6))        # a long vowel stays long
                w_ = np.array([True, *[ch not in " ,.!?…;:" for ch in q], True])
                du[w_] *= was[w_].sum() / du[w_].sum()               # the line as a whole keeps its pace
            words = re.split("( )", "".join(q))                          # small words lean on their neighbours: they carry no beat
            at = 1
            for w in words:
                if re.sub("[ˈˌ,.!?…]", "", w) in SMALL:
                    strong[at: at + len(w)] = 0
                at += len(w)
            du[0], du[-1] = .16 if far[1:4].any() else .06, .09
            base = np.r_[0, np.cumsum(du)]                               # the conductor's clock, letter by letter
            zero = c[1] - .06                                            # where our clock starts on his
            if not strong.any():                                         # a line of small words only: the last one takes the beat
                v = [i for i, ch in enumerate(q, 1) if ch in VOWELS]
                strong[v[-1:]] = 1
            keyed = []
            for i in spots:
                w_ = [pos[j] for j in range(i, next((j for j in range(i, len(ipa)) if ipa[j] in " ,.!?…;:"), len(ipa))) if j in pos]
                v = [j for j in w_ if strong[j]] or [j for j in w_ if q[j - 1] in VOWELS][-1:]
                if v:
                    strong[v[0]] = 1
                    keyed.append((w_[0], v[0]))
            last = int(np.flatnonzero(strong)[-1]) if strong.any() else 0
            speed = float(np.clip(np.clip(me["pace"], .85, 1.15) * pace / (1 + (k["rate"] - 1) * force), .7, 1.4))
            hit = k["hit"] * force
            e0_ = du / float(np.clip(np.clip(me["pace"], .85, 1.15) * pace, .7, 1.4))          # how long the calm line would be
            du = du / speed * (1 + strong * np.clip(.12 * hit, -.05, .25))
            stop = np.array([0, *[ch in ",.!?…;:" for ch in q], 0], bool)
            du[stop] *= np.clip(me["pause"] ** .5 * (1 + (k["pause"] - 1) * force), .6, 1.8)
            if k["last"] and last:
                du[last] *= 1 + .07 * abs(k["last"]) * force
            own_way = manner(me)                                         # attitude: when and how high, never which sound
            if k["way"]:                                                 # and what the feeling does to it
                steps = {**{w: 0 for w in ("chop", "run")}, **k["way"]}
                own_way = {w: v + force * ((steps.get(w, 1) - 1) if w == "gap" else steps.get(w, 0)) for w, v in own_way.items()}
                own_way["drag"], own_way["rush"] = min(own_way["drag"], 1.0), min(own_way["rush"], .7)
                for i in np.flatnonzero(strong) if steps["chop"] else ():             # the lips press before they strike
                    j = i - 1
                    while j > 0 and q[j - 1] in "ˈˌ":
                        j -= 1
                    if j > 0 and q[j - 1] not in " ,.!?…;:ː" + VOWELS:
                        du[j] += min(.045, steps["chop"] * force * max(du[j], .05))
                if steps["run"]:
                    from manner import phrases
                    for a, b in phrases(q):
                        u = np.linspace(-1, 1, b - a)
                        du[a:b] *= 1 - steps["run"] * force * u
            du = his_time(q, du, strong, own_way)
            for z in re.finditer("[aɑ](?= d[ia](?:$|[ ,.?!…]))", "".join(q)):
                du[z.start() + 1] *= 1.45
            K, wait = {"long": .25, "jump": 1.2, "wait": 0, "firm": .15, **k["key"]} if keyed else {}, {}
            for a, b in keyed:
                long = b < len(q) and q[b] == "ː"
                more = max(.02, K["long"] * force * max(sum(du[b:b + 1 + long]), .07))
                du[b] += more * (.5 if long else 1)
                du[b + long] += more * .5 * long
                if K["firm"] and a < b and q[a - 1] not in "ˈˌ" + VOWELS:                       # its first letter is pressed
                    du[a] *= 1 + K["firm"] * force
                if K["wait"] and a > 2 and q[a - 2] == " ":
                    wait[a - 1] = float(np.clip(K["wait"] * force, 0, .35))
            du = self.weights(q, du) if not abroad else du
            lived = None
            if act:
                from soul import PLAY
                beats = np.flatnonzero(strong)
                w = PLAY[act[0]]
                lived = self.soul.play(self.soul.pick(act[0], len(beats), ipa, act[1]), len(beats), w["height"])
                a0, b0 = 1, len(du) - 2
                while b0 > a0 and stop[b0]:
                    b0 -= 1

                def beat_of(at, edges):
                    """a moment -> how many beats have passed"""
                    x = np.r_[edges[a0], [(edges[i] + edges[i + 1]) / 2 for i in beats], edges[b0 + 1]]
                    return np.interp(at, np.maximum.accumulate(x) + np.arange(len(x)) * 1e-6, np.arange(len(x)))
                e0 = np.r_[0, np.cumsum(du)]
                r = np.exp(np.clip(lived[2](beat_of((e0[:-1] + e0[1:]) / 2, e0)) * w.get("drag", .8) * self.drag * force, -.45, .7))
                r[stop] = 1
                r /= max(1, (du[a0:b0 + 1] * r[a0:b0 + 1]).sum() / du[a0:b0 + 1].sum() / 1.3)       # he may drag, he may not fall asleep
                new = du * r
                du = np.where(r < 1, np.maximum(new, np.minimum(du, .034)), new)
            roles = []
            if spirit and self.ruh and not abroad:
                from manner import phrases
                e0, Q_ = np.r_[0, np.cumsum(du)], phrases(q)
                for n_, (a, b) in enumerate(Q_):
                    end = q[b - 2] if b >= 2 and q[b - 2] in ",.!?" else "."
                    hi = b - 1 if q[b - 2] in STOPS else b                           # one past the last letter that sounds
                    beats = [i for i in range(a, hi) if strong[i]] or [i for i in range(a, hi) if q[i - 1] in VOW][-1:]
                    if not beats:
                        continue
                    i_ = self.ruh.pick(spirit[0], len(beats), end, n_ == 0, n_ == len(Q_) - 1, me["reader"] != "f", ipa[:40] + str(n_), spirit[2])
                    pit_, gain_, time_ = self.ruh.play(i_, len(beats))

                    def coord(at, edges, a=a, hi=hi, beats=beats):
                        """a moment -> how many beats of this phrase have passed"""
                        x = np.r_[edges[a], [(edges[i] + edges[i + 1 + (i < len(q) and q[i] == "ː")]) / 2 for i in beats], edges[hi]]
                        return np.interp(at, np.maximum.accumulate(x) + np.arange(len(x)) * 1e-6, np.arange(len(x)))
                    r = np.exp(np.clip(time_(coord((e0[:-1] + e0[1:]) / 2, e0)) * self.spirit_way["time"] * spirit[1], -.42, .5))
                    r[: a], r[hi:], r[stop] = 1, 1, 1
                    new = du * r
                    du = np.where(r < 1, np.maximum(new, np.minimum(du, .036)), new)
                    roles.append((a, hi, coord, pit_, gain_))
            if roles:                                                    # nobody falls asleep or trips over his tongue
                r = du[~stop].sum() / e0_[~stop].sum()
                du = np.where(stop, du, du * np.clip(r, 1.0 if spirit[3]["time"] > 1.04 else .84, 1.2) / r)          # sorrow and tenderness never hurry
            du, silent = self.breaks(q, du, [b for _, b in keyed], wait) if not abroad else (du, [])
            edge = np.r_[0, np.cumsum(du)] * 40 * size                   # in the voice's frames (25 ms), kept exact: a frame may belong to two sounds
            hand = edge + self.lag * size
            hand[0] = 0
            T = int(np.ceil(hand[-1]))
            g = np.arange(T)[None]
            A = np.clip(np.minimum(hand[1:, None], g + 1) - np.maximum(hand[:-1, None], g), 0, 1)
            A[-1, -1] += 1 - A[:, -1].sum()
            A = t.tensor(A[None], dtype=t.float32)
            f, e = p.F0Ntrain(d.transpose(-1, -2) @ A, way)
            f_abroad = f
            e = e[0].numpy().astype(float)
            here = np.interp((np.arange(2 * T) + .5) / 2, edge, base) + zero
            clock = (np.arange(len(tune)) + .5) * 256 / 24000
            good = np.flatnonzero(voiced)
            f = 2 ** np.interp(here, clock[good], tune[good]) if len(good) else np.full(2 * T, 120.)
            f = np.where(np.interp(here, clock, voiced.astype(float)) > .5, f, 0)
            if abroad:
                f = f_abroad[0].numpy().astype(float)
            elif self.own_tune:                                      # the Egyptian voice's own melody (a share of it), and its own knowledge of where the voice rests
                g = f_abroad[0].numpy().astype(float)
                both, u_ = (f > 45) & (g > 45), self.own_tune
                lift = np.median(12 * np.log2(f[both] / g[both])) if both.any() else 0
                g = g * 2 ** (lift / 12)
                f = np.where(g > 45 * 2 ** (lift / 12), np.where(f > 45, 2 ** ((1 - u_) * np.log2(np.maximum(f, 1)) + u_ * np.log2(np.maximum(g, 1))), g), 0)
            if self.voice_all and not abroad:
                f = self.sounded(f, q, edge * 2, far)
            # melody
            M, on = len(f), f > 45
            U, start = np.linspace(0, 1, M), edge * 2

            def line(c):
                return (c[0] + (c[1] - c[0]) * U) * force
            l = 12 * np.log2(np.maximum(f, 45))
            own = np.where(on, l - (np.median(l[on]) if on.any() else 0), 0)
            shape = own * (1 if abroad else self.wide) * np.clip(me["swing"] * own_way["open"], .6, 1.6) * (1 + (k["open"] - 1) * force) + his_tune(q, start, strong, own_way, M)
            if self.easy and not abroad:
                from manner import phrases
                for a, b in phrases(q):
                    if start[b] - start[a] > 12:
                        u_ = (np.arange(M) + .5 - start[a]) / (start[b] - start[a])
                        shape = shape + np.where((u_ >= 0) & (u_ <= 1), self.easy * (.5 if lived else 1) * np.interp(u_, [0, .1, .25, .45, .8, 1], [-2, -1.8, -.9, -.2, 0, 1.0]), 0)
            lean = np.zeros(M)
            for i in np.flatnonzero(strong):
                a, b = start[i], start[i + 1]
                lean = np.maximum(lean, np.exp(-.5 * ((np.arange(M) - (a + b) / 2) / max(4, .7 * (b - a))) ** 2) * (1.15 if i == last else .8))
            lean *= hit
            shape = shape + 1.4 * lean + line(k["move"])
            for a, b in keyed:                                           # the leap: up on the vowel, or down when the heart falls
                c_, d_ = (start[b] + start[b + 1]) / 2, max(5, .8 * (start[b + 1] - start[b]))
                shape = shape + force * K["jump"] * np.exp(-.5 * np.clip((np.arange(M) - c_) / d_, -4, 4) ** 2)
            if lived:
                z = beat_of(np.arange(M) + .5, start)
                shape = (1 - .2 * self.live * w.get("live", 1)) * shape + force * (self.live * w.get("live", 1) * np.clip(lived[0](z), -8, 13) + w.get("up", 0))
            strength = np.zeros(M)
            if roles:                                                    # his height and his strength, whole; ours only where he has nothing to say
                w_, lived_ = np.zeros(M), np.zeros(M)
                for a, hi, coord, pit_, gain_ in roles:
                    z = coord(np.arange(M) + .5, start)
                    here = (np.arange(M) >= start[a] - 1) & (np.arange(M) <= start[hi] + 1)
                    lived_, w_ = np.where(here, pit_(z), lived_), np.where(here, 1.0, w_)
                    strength = np.where(here, gain_(z), strength)
                way_, w_ = self.spirit_way, smooth(w_, 2) * min(1.0, spirit[1]) * self.spirit_way["melody"]
                more_ = lived_ * way_["range"] * spirit[3]["range"] * max(1.0, spirit[1]) + way_["up"] + spirit[3]["up"]
                mid_ = np.median(more_[on & (w_ > .3)]) if (on & (w_ > .3)).any() else 0
                more_ = more_ - .75 * max(0, mid_ - 2.2) - .75 * min(0, mid_ + 2.2)                 # he may leap as far as he likes, but he stands on his own height: he does not become a thinner or a thicker man
                shape = (1 - w_) * shape + w_ * more_
                strength = np.clip(smooth(strength, 3), -5, 4) * way_["gain"] * spirit[1]
            if k["last"] and last:
                z = np.clip((np.arange(M) - start[last]) / max(6, 1.2 * (start[last + 1] - start[last])), 0, 1)
                shape = shape + .9 * k["last"] * force * z * z * (3 - 2 * z)
            if k["snap"]:                                                # hot blood moves the voice faster, not only further: every turn of the melody is sharper
                shape = shape + np.clip(k["snap"] * force * (shape - smooth(shape, 7)), -3, 3)
            if bend:
                g = np.array(bend, float)
                shape = shape + smooth(np.interp(U, g[:, 0], g[:, 1]), 4)
            shake, w = .8 * (k["trem"] * force + me["waver"]), 0
            if shake:
                r = np.random.default_rng(zlib.crc32(ipa.encode()))
                w = np.sin(np.cumsum(2 * np.pi * .0125 / size * (5 + np.clip(4 * smooth(r.normal(size=M), 20), -.8, .8))))
                shape = shape + shake * w
            shape = shape * (np.clip(1 - .035 * 12 * np.log2(hz / size / 220), .55, 1) if hz / size > 220 else 1)       # a small child has less room above
            top, more = self.roof if lived or roles else (7, 5)
            shape = np.where(shape > top, top + more * np.tanh((shape - top) / more), np.where(shape < -6, -6 + 3 * np.tanh((shape + 6) / 3), shape))
            F = np.where(on, np.clip(2 ** ((12 * np.log2(hz / size) + shape) / 12), 52, 520), 0)
            vol = line(k["vol"]) + (.8 if act or k["way"] else 1.6) * lean
            if lived:
                e = e + np.where(e > -2, np.clip(smooth(lived[1](z), 2), -1, 1.2) * part.get("push", .5) * force, 0)
            E = e + np.where(e > -2, .035 * vol, 0)                     # effort, felt by the voice itself and not only by the volume knob
            tx = m.text_encoder(ids, n, mask)
            if self.fair and not abroad:                                # imbaariH, kitaab, naas: the long light a of Cairo leans to the front, towards ee (real -.77, ours stood at -.05)
                u_, ids_ = 0, ids.clone()
                for word_ in ipa.split(" "):
                    if light(word_):
                        for m_ in re.finditer("aː", word_):
                            if pos.get(u_ + m_.start()) and not far[pos[u_ + m_.start()]]:
                                ids_[0, pos[u_ + m_.start()]] = m.vocab["ɛ"]
                    u_ += len(word_) + 1
                if (ids_ != ids).any():
                    tx = (1 - self.fair) * tx + self.fair * m.text_encoder(ids_, n, mask)
            if any(self.soft):
                tx, F, E = self.gently(tx, q, start, F, E, far)
            if self.hiss:
                tx, F, E = self.breathe(tx, q, start, F, E, far)
            F, E = t.tensor(F[None], dtype=t.float32), t.tensor(E[None], dtype=t.float32)
            self.last = ids, A, edge, F, E, tim[None, :128]
            if far.any():                                            # every letter is read by the brain that knows its language; one throat says them all
                tx = t.where(t.tensor(far)[None, None], self.abroad.text_encoder(ids, n, mask), tx)
            t.manual_seed(zlib.crc32((ipa + me["name"]).encode()) + self.luck)          # the noise in the throat is thrown like a die: the same line must always be the same
            x = m.decoder(tx @ A, F, E, tim[None, :128]).squeeze().numpy().astype(float)
        if self.calm:
            x = still(x)
        if abs(size - 1) > .004:
            z = int(2400 / size)
            x = resample(np.pad(x, 2400), int(round((len(x) + 4800) / size)))[z:-z]
        at = start[:-1] * 300 / size / SR
        x = sink(x, [(at[pos[m.start()]], at[pos[m.start()] + 1], self.deep[m[0]]) for m in re.finditer("[stdz](?=ˤ)", ipa)], size)
        if self.lifts and not abroad:
            u_, spot = 0, []
            for word_ in ipa.split(" "):
                if light(word_):
                    for m_ in re.finditer("a(ː?)", word_):
                        i = pos[u_ + m_.start()]
                        if not far[i]:
                            end = i + 1 + (len(m_[1]) if m_[1] else 0)
                            spot.append((at[i], at[end] if end < len(at) else len(x) / SR, (self.lifts[0] if m_[1] else self.lifts[1]) * (1.0 if me["reader"] == "f" else self.lifts[2]) * size))
                u_ += len(word_) + 1
            x = bright_a(x, spot, size)
        x = hush(x, [(at[pos[m.start()]], at[pos[m.start()] + 1]) for m in re.finditer("s(?=ˤ)", ipa)], self.round_s)
        glide = F[0].numpy()
        a_, b_ = hue(me, k, force)
        if not abroad:                                               # the Egyptian timbre is recorded a little closed: open it
            a_, b_ = (z_ + self.air * (self.felt[0] if act else 1) * OPEN for z_ in (a_, b_))
        x = tone(x, a_, b_)
        if self.clear and not abroad:
            x = opened(x, self.clear * (self.felt[1] if act else 1))
        x = glottis(x, glide, size, k["airy"] * force, k["bright"] * force)
        x = x * 10 ** (np.interp(np.linspace(0, 1, len(x)), U, smooth(.7 * vol + strength + shake * .6 * w, 2)) / 20)
        x, clock = self.silence(x, np.r_[at, len(x) / SR], silent)
        return x, [(float(clock(at[i + 1])), ch, bool(strong[i + 1])) for i, ch in enumerate(q) if ch not in "ˈː "]

    def wear(self, wav, who, mood="normal", bend=None, pace=1.0, force=1.0):
        """Any recorded or generated voice (a file or (wave, rate)) put on: it keeps its words, and takes this person's pitch and body and this feeling."""
        import soundfile as sf
        from math import gcd

        from born import born
        from cast import play
        from feel import feel
        from keep import Wave
        me = born(who)
        x, sr = sf.read(wav) if isinstance(wav, (str, bytes)) or hasattr(wav, "suffix") else wav
        x = np.asarray(x, float)
        x = x.mean(1) if x.ndim > 1 else x
        if sr != SR:
            from scipy.signal import resample_poly
            x = resample_poly(x, SR // gcd(SR, sr), sr // gcd(SR, sr))
        _, hz, size = self.timbre(me)
        now = np.median(Wave(x, SR).l[Wave(x, SR).on])
        up = 12 * (np.log2(hz) - now)                                # how far this voice is from the person: the body goes half of the way, by pure resampling
        size = float(np.clip(2 ** (.42 * up / 12), .74, 1.3))
        x = resample(np.pad(x, 2400), int(round((len(x) + 4800) / size)))
        x, sr, marks = play(Wave(x, SR), {**me, "hz": hz, "throat": 1, "mouth": 1}, mood, force, bend, pace * float(np.clip(1 / size, .8, 1.25)), colour=lambda y: tone(y, *hue(me, feel(mood), force)))
        return x, sr, marks, dict(said="", wrote="", phones=[])

    def write(self, who, text, to=None):
        from born import is_woman
        from nutq import nutq
        from people import hers
        return nutq(hers(text) if is_woman(who) else text, to or "m")

    def sounds(self, who, text, to=None, lang=None):
        """What will be said, in letters of sound: an AI may proofread it, or hand its own back between two slashes"""
        m = re.fullmatch(r"\s*/(.+)/\s*", text, re.S)
        if m:
            return m[1]
        from tags import TAG
        from nutq import called
        text = TAG.sub(" ", text).strip()
        self.lips = self.lips or Lips()
        to = to or called(text)
        w = text if lang not in (None, "ar") or not re.search("[ء-ي]", text) else self.write(who, text, to)
        return self.lips(w, to or "m", lang)

    def marked(self, who, text, to=None, lang=None):
        """the line with every mark written, as it will be said"""
        from tags import TAG
        from tashkeel import shape
        text = TAG.sub(" ", text).strip()
        s = self.sounds(who, text, to, lang)
        import lafz
        return shape(lafz.plain(self.write(who, text, to)), s)

    def say(self, who, text, mood="normal", to=None, good=4.0, bend=None, pace=1.0, force=1.0, take=0, lang=None, human=False):
        """A line may hold directions in square brackets (tags.py): [sad] [crying] [whisper] [laugh] [sigh] [pause .5] [slow] ..., each where it happens.
        human=True: the feeling itself may bring a sound. Everything else as in one()."""
        import nafas
        import tags
        from born import born
        plan, notes = tags.parse(text, mood, force, pace) if "[" in text or "(" in text else ([dict(say=text, mood=mood, force=force, pace=pace)], [])
        if human and not any("do" in z for z in plan):
            z = nafas.with_feeling([("say", "")], mood, text)
            plan = [*([{"do": z[0][1]}] if z[0][0] == "do" else []), *plan, *([{"do": z[-1][1]}] if len(z) > 1 and z[-1][0] == "do" else [])]
        if not any("say" in z for z in plan) and not any("do" in z for z in plan):
            raise ValueError("nothing to say in this line")
        if len(plan) == 1 and "say" in plan[0]:
            z = plan[0]
            x, sr, V, r = self.one(who, z["say"], z["mood"], to, good, bend, z["pace"], z["force"], take, lang)
            return x, sr, V, {**r, "notes": notes}
        from nutq import called
        to = to or called(tags.TAG.sub(" ", text))
        me, X, V, P, H, said, wrote, at, gap = born(who), [], [], [], [], [], [], 0.0, 0.0
        hz = self.timbre(me)[1]
        for n, z in enumerate(plan):
            more = plan[n + 1] if n + 1 < len(plan) else {}
            if "rest" in z:
                gap = max(gap, z["rest"])
                continue
            if X:
                X.append(np.zeros(int(gap * SR)))
                at += len(X[-1]) / SR
            if "say" in z:
                t = z["say"] + ("،" if more and re.search("[ء-يA-Za-z0-9\u064b-\u0652]$", z["say"]) else "")
                x, _, v, r = self.one(who, t, z["mood"], to, good, bend, z["pace"], z["force"], take, lang)
                V += [(p + at, s) for p, s in v]
                P += [(round(p + at, 3), c) for p, c in r["phones"]]
                said.append(r["said"])
                wrote.append(r["wrote"])
                gap = nafas.GAP.get(more.get("do"), .05)
            else:
                b = z["do"]
                x = nafas.nafas(b, me, hz, take, text)
                H.append((b, round(at, 3), round(at + len(x) / SR, 3)))
                V += [(at + .06 + .17 * i, .7) for i in range(int(len(x) / SR / .17))] if b in ("laugh", "chuckle", "sob") else [(at + .05, .4)]
                gap = nafas.GAP.get(b, .1)
            X.append(x.astype(float))
            at += len(x) / SR
        if "rest" in plan[-1]:
            X.append(np.zeros(int(gap * SR)))
        self.said = " ".join(said)
        x = np.concatenate(X)
        return self.room_tone(x).astype(np.float32), SR, V, dict(said=self.said, wrote=" ".join(wrote), phones=P, human=H, notes=notes)

    def one(self, who, text, mood="normal", to=None, good=4.0, bend=None, pace=1.0, force=1.0, take=0, lang=None):
        """mood: a feeling, a mix, a turn, or numbers (feel.py). take: 0, 1, 2 ... another performance of the same feeling. lang: ar en fr es it, found by itself if not given"""
        from born import born
        from feel import feel
        from throat import level
        from soul import acting
        from oddly import bad, mend
        from purify import purify
        me, k, part = born(who), feel(mood), acting(mood) if self.soul else None
        role = half = None
        if self.ruh:
            import ruh
            half = self.halves.get(mood) if isinstance(mood, str) else None
            role = None if half else ruh.part(mood)
            if half:
                force = min(1.0, force * half)
            if role:                                                 # a performance, and no effects on top of it
                part, k, force = None, feel("normal"), min(1.55, force * self.spirit_way.get("size", 1.0))
                deep = ruh.deep(mood, force * self.spirit_way.get("deep", 1.0))          # and how the whole body stands behind it: a little, never another voice
                k = {**k, "tilt": (deep["effort"],) * 2, "vol": (1.5 * deep["effort"],) * 2, "rate": 1 + (deep["time"] - 1) / max(.3, force), "pause": 1 + (deep["pause"] - 1) / max(.3, force)}
        ipa = self.said = self.sounds(who, text, to, lang)
        if ("*" in text if role else mood != "normal" or "*" in text) and re.search("[ء-ي]", text) and not re.search("[A-Za-z]", text):          # which word does the feeling sit on
            import nabr
            ipa = nabr.lean(text, ipa, lambda w: self.lips(self.write(who, w, to), to or "m"))
        X, P, at = [], [], 0.0
        S = [s for s in re.findall("[^.!?…]+[.!?…]*", ipa) if s.strip()]
        for i, s in enumerate(S):
            u0, u1 = i / len(S), (i + 1) / len(S)
            kk = {a: ((b[0] + (b[1] - b[0]) * u0, b[0] + (b[1] - b[0]) * u1) if isinstance(b, tuple) else b) for a, b in k.items()}
            b = [[(p - u0) / (u1 - u0), v] for p, v in bend] if bend else None
            act = part and part[min(len(part) - 1, int(u0 * len(part) + 1e-6)) if len(S) > 1 else -1 if len(part) > 1 else 0]
            r_ = role and role[min(len(role) - 1, int(u0 * len(role) + 1e-6)) if len(S) > 1 else -1 if len(role) > 1 else 0]
            r_ = r_ and r_[0] and (r_[0], float(np.clip(r_[1] * force, 0, 1.5)), take + i, deep)
            best, luck = None, self.luck
            for j in range(max(1, self.throws)):
                self.luck = luck + j
                x, ph = self.sing(s.strip(), me, kk, force * (act[1] if act else 1), b, pace, act and (act[0], take + i), r_)
                x = purify(x, self.pure, 9000)                           # no hoarse cycle, no buzz inside a vowel
                w = bad(x) if self.throws > 1 else 0
                if w >= .9:                                          # first by hand, and only if that is not enough is it said again
                    x = mend(x)
                    w = bad(x)
                if best is None or w < best[0]:
                    best = w, x, ph
                if best[0] < .9:
                    break
            self.luck, (_, x, ph) = luck, best
            X.append(x)
            P += [(a + at, c, f) for a, c, f in ph]
            at += len(x) / SR
        x = np.concatenate(X)
        q = np.flatnonzero(np.abs(x) > .012 * np.abs(x).max())       # no dead air at the ends
        a, b = max(0, q[0] - 720), min(len(x), q[-1] + 2400)
        x = x[a:b]
        P = [(round(max(0, c - a / SR), 3), d, e) for c, d, e in P]
        low = max(min(k["soft"][0], 1.0) * force if k["soft"][0] > 1 else 0, me.get("whisper", 0))
        if low > .3:
            from keep import hush
            x = hush(x, SR)
        g, h = me.get("growl", 0), max(me.get("rough", 0), me.get("creak", 0)) - .35
        if g > .05 or h > .05:                                       # beasts and very hoarse people pass through the wave throat
            from keep import Wave, sing
            W = Wave(x, SR)
            x = sing(W, np.arange(W.n, dtype=float), W.l, 1.0, np.ones(W.n), rough=float(np.clip(h, 0, 1)), growl=float(g))
        x = even(x)
        if self.throws > 1 and bad(x) >= .9:                         # a last look, after everything
            x = mend(x)
        f = int(.01 * SR)
        x[:f] *= np.linspace(0, 1, f)
        x[-f:] *= np.linspace(1, 0, f)
        x = self.room_tone(x)
        x = level(x, SR, .1 * 10 ** (.45 * k["vol"][1] * force / 20)).astype(np.float32)
        V = [(a, 1.0 if s else .5) for a, c, s in P if c in "aeiouɑ"]
        return x, SR, V, dict(said=ipa.replace("°", ""), wrote=text if ipa in text else __import__("lafz").plain(self.write(who, text, to)), phones=[(a, c) for a, c, _ in P], key=re.findall("°([^ ,.!?…]+)", ipa))


if __name__ == "__main__":
    print("%.1f MB" % pack())
