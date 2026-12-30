"""Any sound, described. The raw matter is a small box of real moments (a real knock, a real coin, real rain: seeds.py), and everything
else is what you do to them, the way a film foley artist works. A sound is data, so an AI can invent one, change one, and keep it.

    sound("knock")                                                    a real one, never twice the same
    sound({"of": "knock", "size": 2.5, "force": 1, "times": [0, .4]}) a giant at the door
    sound({"of": "coin", "many": 60, "over": 2, "fall": 1})           a treasure pouring out
    sound([{"of": "thunder", "size": .5}, {"of": "ting", "at": .3, "bend": [[0, 0], [1, -12]]}])     layers
    learn("dragon", {...})  then  sound("dragon")                     a new word in the engine

WORDS (all optional, any combination):
  layers  [description, ...] treated as one thing (so a whole car can take one path)
  of      a seed, a known sound, or a list to pick from; "tone"/"noise" draw one from nothing (f, amp, bright, width)
  size    .1 tiny .. 10 huge: deeper, slower      force  0..1.5: soft and dull .. hard and bright      pitch  semitones, length unchanged
  bend    [[0..1, semitones], ...] over its life  amp    [[0..1, level], ...]                          speed  playing faster/slower, with pitch
  dur     seconds: beds go on for ever without a loop; single sounds are stretched                      skip/cut   seconds dropped from its start / kept
  times   [s, ...] once at each moment            every + dur   again and again, gap in seconds, "loose" 0..1 uneven
  many + over   scattered crowd of copies; fall 1: gravity, each lands and bounces; spread 0..1 left to right; vary 0..1 how different they are
  skin    colour it with the body of another sound (a door of "glass")      back  true: backwards      low/high  Hz cut
  drive   0..1 torn        shake [Hz, depth]        ring  Hz, a metal robot body        flutter  Hz, chopped (blades, purring)
  at, gain, pan -1..1, path [[s, metres right, metres ahead], ...] it moves: doppler, distance, both ears
  place   dry room hall street open cave, wet 0..1       through  wall phone radio megaphone underwater mask far
"""
import json
import re

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter, fftconvolve, sosfilt

from masri import ROOT
from recipes import AR, KNOWN
from sfx import SR, put

BOX = ROOT / "data" / "nature"
MINE = BOX / "learned.json"
KEYS = set("of layers size force pitch bend amp speed dur skip cut times every loose many over fall spread vary skin back low high drive shake ring flutter at gain pan path place wet through f bright width seed fade".split())
_box, _known = {}, {}


class Seed(dict):
    """a real moment's card; its sound is opened only when somebody plays it"""
    def __missing__(self, k):
        if k != "cuts":
            raise KeyError(k)
        y, _ = sf.read(BOX / self["file"], dtype="float32")
        self["cuts"] = [y[a: a + n] for a, n in self["where"]]
        return self["cuts"]


def seeds():
    """name -> list of real moments, mono 44.1 kHz."""
    if not _box:
        for name, q in json.loads((BOX / "index.json").read_text(encoding="utf-8")).items():
            q["where"] = q.pop("cuts")
            _box[name] = Seed(q)
    return _box


def _plain(s):
    s = re.sub("[\u064b-\u0652\u0640]", "", str(s).lower())
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ة", "ه"), ("ى", "ي"), ("ؤ", "و"), ("ئ", "ي")):
        s = s.replace(a, b)
    s = s.replace("توك توك", "توكتوك").replace("tuk tuk", "motorcycle")
    W = [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in re.findall(r"\w+", s) if w not in SMALL]
    return [ALIKE.get(w, w) for w in W]


# many ways to say one thing: every word of a line counts as the first word of that line
ALIKE = {w: g.split()[0] for g in """جري بيجري بتجري يجري جريان
كسر بيتكسر بتتكسر اتكسر اتكسرت مكسور تكسير بتكسر
ازاز كوبايه كبايه شباك زجاج
عيط بيعيط بتعيط عياط بكاء بيبكي بتبكي
ضحك بيضحك بتضحك ضحكه ضحكات
صرخ بيصرخ بتصرخ صريخ صرخه بيصوت بتصوت صويت
فرامل بتفرمل بيفرمل فرمل فرمله
خبط بيخبط بتخبط خبطه
عربيه عربيات سياره
موتوسيكل توكتوك مكنه
اتوبيس ميكروباص ميني
صراصير صرصار صرصور
قنبله مدفع انفجار انفجر بينفجر
قلب نبض دقات
مطر مطره بتمطر شتا
رعد برق
خطوات مشي بيمشي بتمشي ماشي خطوه
مشاجره خناقه بيتخانقوا بتتخانق غضبانه
مفاتيح مفتاح
تصفيق بيصقف بيصقفوا سقفه تصقيف
تليفون موبايل محمول
سرينه سارينه
حصان خيل فرس
كلب كلاب
قطه قطط بسه
حمام يمام
رشاش الي
طلقه رصاص رصاصه طلقات نار
وحش غول
ريح هوا رياح
شخير بيشخر بتشخر
عطسه بيعطس بتعطس
كحه بيكح بتكح
مواعين غسيل
غليان بتغلي بيغلي
طشه قلي بيقلي بتحمر تحمير
running run jogging sprint
creak creaking squeak squeaking creaky
boiling boil bubbling simmer
jingle jingling
heartbeat heart beating pulse
gun gunshot pistol rifle shot shooting
laser blaster
bark barking barks
crying cry cries sobbing weeping
laugh laughing laughter giggle
scream screaming yell
footsteps steps walking footstep
siren sirens
shatter shattering smash breaking broken break
thunder thunderstorm lightning
rain raining rainfall
applause clapping ovation
car automobile vehicle
""".strip().splitlines() for w in g.split()}
SMALL = set("a an the of in on with sound is to and for some بصوت صوت في من على علي ال و someone something somebody".split())


LOOSE = set(_plain("جامد خفيف كبير صغير بعيد قريب عالي واطي قديم جديد حد حقل رمضان حديد خشب بلدي big small loud soft far away distant near old new heavy light wooden metal real strong slow fast close to"))


def best(words):
    """The one sound these words mean, or None when no name really says it (a wrong sound is worse than a question)."""
    near = find(words, 2)
    if not near:
        return None
    k, v = near[0]
    core = [w for w in _plain(words) if w not in LOOSE]
    mine = set(_plain(k)) | {w for a in ((seeds()[k].get("ar", []) if k in seeds() else AR.get(k, []))) for w in _plain(a)}
    return k if v >= .6 or (v >= .45 and near[1][1] <= .25) or (core and v >= .4 and all(w in mine for w in core)) else None


def find(words, n=5):
    """Any description, English or Egyptian -> the closest sounds we have, best first: [(name, how close 0..1)]"""
    from difflib import SequenceMatcher
    W = _plain(words)
    if not W:
        return []
    out = {}
    cards = [(k, " ".join([k, *q.get("ar", []), q.get("like", "")]), k, q.get("ar", [])) for k, q in seeds().items()] + [(k, k + " " + " ".join(AR.get(k, [])), k, AR.get(k, [])) for k in known()]
    for k, text, name, ar in cards:
        T, N = _plain(text), set(_plain(name)) | {w for a in ar for w in _plain(a)}
        s = 0
        for w in W:
            best = max((1.0 if w == x else .82 if len(w) > 3 and len(x) > 3 and w[:4] == x[:4] and (x.startswith(w[:-1]) or w.startswith(x[:-1])) else .6 * (SequenceMatcher(None, w, x).ratio() > .8)) * (1 if x in N else .55) for x in T)
            s += best
        full = max([len(set(W) & set(_plain(a))) / len(set(W) | set(_plain(a))) for a in [name, *ar]])
        out[k] = max(out.get(k, 0), (.75 * s / len(W) + .25 * full) - (.01 if k in known() else 0))
    return [(k, round(v, 2)) for k, v in sorted(out.items(), key=lambda q: -q[1])[:n]]


def known():
    if not _known:
        _known.update(KNOWN)
        if MINE.exists():
            _known.update(json.loads(MINE.read_text(encoding="utf-8")))
    return _known


def names():
    return dict(seeds=sorted(seeds()), known=sorted(known()))


def learn(name, spec):
    """Keep an invented sound under a name; from now on it can be used inside other sounds."""
    sound(spec, seconds=1)                                       # refuse nonsense now, not later
    d = json.loads(MINE.read_text(encoding="utf-8")) if MINE.exists() else {}
    d[name] = spec
    MINE.write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")
    known()[name] = spec


# ---------------------------------------------------------------- small tools
def line(c, n):
    c = np.asarray(c, float)
    return np.full(n, float(c)) if c.ndim == 0 else np.interp(np.linspace(0, 1, n), c[:, 0], c[:, 1])


def warp(y, rate):
    """Play at a changing speed (rate: number or one per output moment)."""
    if np.isscalar(rate):
        if abs(rate - 1) < 1e-3:
            return y
        n = max(8, int(len(y) / rate))
        if rate > 1:
            y = sosfilt(butter(6, min(0.98, 0.92 / rate), output="sos"), y)
        at = np.arange(n) * rate
    else:
        at = np.cumsum(rate)
        at = at[at < len(y) - 2]
    at = np.clip(at, 1, len(y) - 3.001)
    i, u = at.astype(int), at % 1
    a, b, c, d = y[i - 1], y[i], y[i + 1], y[i + 2]
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


def stretch(r, y, k):
    """Longer or shorter at the same pitch: overlapping slices, each placed where it fits the last one best."""
    if abs(k - 1) < 0.02 or len(y) < 4096:
        return y
    w, h = 2048, 1024
    n = int(len(y) * k)
    p = np.pad(y, (0, w * 3))
    o, win = np.zeros(n + 2 * w), np.hanning(w + 1)[:-1]
    last = 0
    for c in range(0, n, h):
        g = int(c / k)
        if c:
            want = p[last + h: last + h + w]
            lo = max(0, g - 400)
            q = fftconvolve(p[lo: g + 400 + w], want[::-1], "valid")
            g = lo + int(np.argmax(q))
        o[c: c + w] += p[g: g + w] * win if c else p[g: g + w] * np.where(np.arange(w) < h, 1, win)
        last = g
    return o[:n]


def bed(r, cuts, n):
    """A sound that goes on: slices of the real thing in an order never repeated, melted into each other."""
    o, at, f = np.zeros(n + SR), 0, int(0.35 * SR)
    prev = None
    while at < n:
        y = cuts[r.integers(len(cuts))]
        m = min(len(y), int(r.uniform(2.2, 5.0) * SR))
        for _ in range(6):
            a = int(r.integers(0, max(1, len(y) - m)))
            if prev is None or abs(a - prev) > SR:
                break
        prev = a
        x = y[a: a + m].copy()
        g = min(f, len(x) // 3)
        x[:g] *= np.sin(np.linspace(0, np.pi / 2, g)) if at else 1
        x[-g:] *= np.cos(np.linspace(0, np.pi / 2, g))
        e = min(len(o) - at, len(x))
        o[at: at + e] += x[:e]
        at += len(x) - g
    return o[:n]


def tilt(y, db):
    """Harder = brighter. db: at 6 kHz against 400 Hz."""
    if abs(db) < 0.3:
        return y
    F = np.fft.rfftfreq(len(y), 1 / SR)
    return np.fft.irfft(np.fft.rfft(y) * 10 ** (db * np.clip(np.log2(np.maximum(F, 60) / 400) / 3.9, -0.6, 1.2) / 20), len(y))


def each(f, y):
    return f(y) if y.ndim == 1 else np.stack([f(y[:, 0]), f(y[:, 1])], 1)


def colour(y):
    S = np.abs(np.fft.rfft(y, 1 << 15 if len(y) < 1 << 15 else len(y))) ** 2
    F = np.fft.rfftfreq(2 * (len(S) - 1), 1 / SR)
    g = np.geomspace(60, 18000, 90)
    c = np.array([S[(F >= a) & (F < b)].mean() + 1e-12 for a, b in zip(g[:-1] * 0.97, g[1:] * 1.03)])
    c = smooth(10 * np.log10(c), 1.6)
    return np.sqrt(g[1:] * g[:-1]), c - c.max()


def reskin(y, other, k=0.8):
    g, a = colour(y)
    _, b = colour(other)
    F = np.fft.rfftfreq(len(y), 1 / SR)
    return np.fft.irfft(np.fft.rfft(y) * 10 ** (np.clip(np.interp(np.maximum(F, 60), g, k * (b - a)), -30, 24) / 20), len(y))


def band(y, lo=None, hi=None, n=2):
    if lo:
        y = sosfilt(butter(n, min(lo, SR * 0.45), "high", fs=SR, output="sos"), y, axis=0)
    if hi and hi < SR * 0.45:
        y = sosfilt(butter(n, hi, fs=SR, output="sos"), y, axis=0)
    return y


def through(r, y, how):
    """What the sound went through before it reached us. Works on voices too."""
    k = np.sqrt((y ** 2).mean()) + 1e-9
    if how == "wall":
        y = band(y, 40, 380, 2) + 0.05 * band(y, None, 1500, 1)
    elif how == "phone":
        y = np.tanh(band(y, 380, 3300, 3) / k * 0.9)
    elif how == "radio":
        y = np.tanh(band(y, 300, 4200, 3) / k * 1.3) + 0.035 * band(r.normal(0, 1, y.shape), 500, 6000) * (1 + 0.5 * smooth(r.normal(0, 1, len(y)), 900) * 30)[(slice(None),) + (None,) * (y.ndim - 1)]
    elif how == "megaphone":
        z = np.tanh(band(y, 550, 3600, 2) / k * 2.2)
        e = int(0.011 * SR)
        z[e:] += 0.35 * z[:-e]
        y = z
    elif how == "underwater":
        t = np.arange(len(y)) / SR
        y = band(y, None, 420, 3)
        at = np.clip(np.arange(len(y)) + 60 * np.sin(2 * np.pi * 0.7 * t) + 25 * np.sin(2 * np.pi * 2.3 * t), 0, len(y) - 1).astype(int)
        y = y[at]
    elif how == "mask":
        y = band(y, None, 1700, 2) + 0.12 * y + 1.2 * band(band(y, 600, None, 2), None, 1000, 2)
    elif how == "far":
        y = band(y, 120, 1500, 1)
    else:
        raise ValueError(f"through: wall phone radio megaphone underwater mask far, not {how}")
    return y * k / (np.sqrt((y ** 2).mean()) + 1e-9)


# ---------------------------------------------------------------- one sound
def _source(r, name, dur, depth):
    """-> mono sound, is it a bed."""
    if isinstance(name, (list, tuple)):
        name = name[r.integers(len(name))]
    S = seeds()
    if name in S:
        q = S[name]
        if q["kind"] == "bed":
            a, b = (bed(r, q["cuts"], int((dur or 5) * SR)) for _ in (0, 1))      # rain is not a point: each ear gets its own
            return np.stack([0.9 * a + 0.42 * b, 0.9 * b + 0.42 * a], 1), True
        c = q["cuts"]
        i = r.integers(len(c))
        if len(c) > 1 and i == q.get("last"):                    # the same door never knocks twice in exactly the same way
            i = (i + 1) % len(c)
        q["last"] = i
        return c[i].copy(), False
    if name in ("talk", "crickets"):                             # Egyptian chatter made of our own readers; a night drawn from nothing
        from world import W
        z = W["crowd" if name == "talk" else "night"](r, dur=dur or 6, **({"people": 14} if name == "talk" else {}))[0]
        return z / (np.sqrt((z ** 2).mean()) + 1e-9) * 0.12, True
    K = known()
    if name in K:
        if depth > 5:
            raise ValueError(f"{name} is made of itself")
        z = _make(r, K[name], depth + 1, dur)
        return z, dur is not None and abs(len(z) / SR - dur) < 1.5
    hit = best(name)
    if hit:                               # said in other words, or in Egyptian: we understood
        return _source(r, hit, dur, depth)
    raise ValueError(f"no sound called {name}. near: {', '.join(k for k, v in near if v > .2) or 'none'}. or build it from any seed, tone, noise")


def _one(r, q, depth, dur=None, vary=0.0):
    """A single copy, mono or stereo."""
    of = q.get("of", "tone" if "f" in q else None)
    if of in ("tone", "noise", "grit"):
        n = int((dur or 1.0) * SR)
        if of == "tone":
            p = 2 * np.pi * np.cumsum(line(q.get("f", 440), n)) / SR
            b = q.get("bright", 0.3)
            y = sum(np.sin(k * p) * b ** (k - 1) for k in range(1, 16))
        else:
            from sfx import bump, paint
            f, w = line(q.get("f", 1000), 400), q.get("width", 0.8)
            y = paint(r, n, lambda u, h: bump(h, np.interp(u, np.linspace(0, 1, 400), f), w), 56)
        e = min(n // 4, 400)
        y[:e] *= np.linspace(0, 1, e); y[-e:] *= np.linspace(1, 0, e)
        isbed = True
        y = y / (np.abs(y).max() + 1e-9)
    else:
        size, sp = float(q.get("size", 1)), float(q.get("speed", 1))
        k = sp / size ** 0.62
        if vary:
            k *= 2 ** (r.normal(0, 0.9 * vary) / 4)
        y, isbed = (_make(r, q["layers"], depth + 1), True) if "layers" in q else _source(r, of, dur * k if dur else None, depth)
        if y.ndim == 2 and ("path" in q or "bend" in q or "pitch" in q):
            y = y.mean(1)
        a = int(q.get("skip", 0) * k * SR)
        if a:
            y = y[a:]; e = min(200, len(y)); y[:e] = (y[:e].T * np.linspace(0, 1, e)).T
        if "cut" in q:
            y = y[: max(300, int(q["cut"] * k * SR))].copy()
            e = min(len(y) // 2, int(0.06 * k * SR)); y[-e:] = (y[-e:].T * np.cos(np.linspace(0, np.pi / 2, e))).T
        if y.ndim == 2:
            y = np.stack([warp(y[:, e], k) for e in (0, 1)], 1)
        else:
            y = warp(y, k)
            if dur and not isbed and q.get("of") and abs(len(y) / SR / dur - 1) > 0.03:
                y = stretch(r, y, dur * SR / len(y))
    if "pitch" in q or "bend" in q:
        c = q.get("pitch", 0) + line(q.get("bend", 0), len(y))
        y = stretch(r, y, float(np.mean(2 ** (c / 12)))) if np.abs(c).max() > 0.1 else y
        y = warp(y, 2 ** (line(q.get("bend", 0), len(y)) / 12 + q.get("pitch", 0) / 12))
    hard = float(q.get("force", 0.8))
    db = 15 * (hard - 0.8) + (r.normal(0, 4 * vary) if vary else 0)
    y = each(lambda c: tilt(c, db), y) * (0.25 + 0.94 * hard)
    if "skin" in q:
        o = _source(r, q["skin"], None, depth)[0]
        o = o if o.ndim == 1 else o.mean(1)
        y = each(lambda c: reskin(c, o), y)
    if isbed and "layers" not in q and of not in ("tone", "noise", "grit"):            # what goes on comes and leaves softly
        t = np.arange(len(y)) / SR
        g = np.sin(np.clip(np.minimum(t / min(0.25, t[-1] / 5), (t[-1] - t) / min(1.0, t[-1] / 3)), 0, 1) * np.pi / 2) ** 2
        y = y * (g if y.ndim == 1 else g[:, None])
    if q.get("back"):
        y = y[::-1].copy()
    if "low" in q or "high" in q:
        y = band(y, q.get("low"), q.get("high"))
    t = np.arange(len(y)) / SR
    m = (lambda g: g) if y.ndim == 1 else (lambda g: g[:, None])
    if "ring" in q:
        y = 0.35 * y + y * m(np.sin(2 * np.pi * q["ring"] * t)) * 1.3
    if "shake" in q:
        y = y * m(1 + q["shake"][1] * np.sin(2 * np.pi * q["shake"][0] * t + 0.4 * np.sin(2 * np.pi * 0.37 * t)))
    if "flutter" in q:
        p = np.cumsum(line(q["flutter"], len(y))) / SR % 1
        y = y * m(np.exp(-p / 0.22) * np.minimum(1, p / 0.03))
    if q.get("drive"):
        k = np.percentile(np.abs(y), 99.5) + 1e-9
        g = 1 + 9 * q["drive"]
        y = np.tanh(y / k * g) * k / np.tanh(g) * (1 - 0.35 * q["drive"])
    if "amp" in q:
        y = y * m(line(q["amp"], len(y)))
    return y


def _make(r, s, depth=0, dur=None):
    """Any description -> sound, mono or stereo, not levelled."""
    if isinstance(s, str):
        return _make(r, {"of": s}, depth, dur)
    if isinstance(s, (list, tuple)):
        L = []
        s = [{"of": q} if isinstance(q, str) else dict(q) for q in s]
        own = max([q["dur"] + q.get("at", 0) for q in s if "dur" in q], default=0)
        if dur and own and dur > 1.4 * own:                      # a place that lasts longer than written: what happened in it happens again
            for q in s:
                if "dur" not in q and "many" not in q:
                    T = [q.pop("at", 0) + x for x in q.get("times", [0])]
                    q["times"] = [round(x + k * own * r.uniform(0.9, 1.1), 3) for k in range(int(dur / own) + 1) for x in T if x + k * own * 1.1 < dur - 1]
                elif "many" in q:
                    q["many"], q["over"] = int(q["many"] * dur / own), dur - 1
        for q in s:
            if q.get("times") == []:
                continue
            if dur and "dur" in q:                               # a longer whole: the parts that last are made longer, the blows stay blows
                q["dur"] = max(0.1, dur - q.get("at", 0))
            L.append((q.pop("at", 0), _make(r, q, depth)))
        n = max(int(a * SR) + len(x) for a, x in L)
        z = np.zeros((n, 2)) if any(x.ndim == 2 for _, x in L) else np.zeros(n)
        for a, x in L:
            i = int(a * SR)
            z[i: i + len(x)] += x[:, None] if z.ndim == 2 and x.ndim == 1 else x
        return z
    bad = set(s) - KEYS
    if bad:
        raise ValueError(f"unknown word {', '.join(sorted(bad))}; words: {' '.join(sorted(KEYS))}")
    q = dict(s)
    d = q.get("dur", None) if dur is None or "dur" in q and depth == 0 else dur
    vary = q.get("vary", 0.12 if {"times", "every", "many"} & set(q) else 0.0)
    inner = {k: v for k, v in q.items() if k not in ("times", "every", "loose", "many", "over", "fall", "spread", "vary", "at", "gain", "pan", "path", "place", "wet", "through", "fade")}
    side = q.get("spread", 0.0)
    if {"times", "every", "many"} & set(q):
        inner.pop("dur", None)
        if "times" in q:
            T = [(float(t), 1.0) for t in q["times"]]
        elif "every" in q:
            T, t, lo = [], 0.0, q.get("loose", 0.08)
            total = d or 3.0
            while t < total:
                T.append((max(0, t), 1.0))
                t += (line(q["every"], 100)[min(99, int(100 * t / total))]) * float(np.exp(r.normal(0, lo)))
        else:
            over, m = float(q.get("over", d or 1.0)), int(min(q["many"], 1500))
            T = [(t, float(np.clip(r.pareto(2.2) * 0.45 + 0.1, 0.05, 1))) for t in over * r.beta(1.3, 1.9, m)]
            if q.get("fall"):
                more = []
                for t, g in T:
                    v = 0.32 * r.uniform(0.5, 1.2) * q["fall"]
                    for _ in range(4):
                        t, g = t + v, g * 0.45
                        v *= r.uniform(0.45, 0.65)
                        if v < 0.02 or g < 0.02:
                            break
                        more.append((t, g))
                T += more
        P = []
        for t, g in T:
            w = dict(inner)
            if g < 1 and w.get("of") not in ("tone", "noise"):
                w["force"] = w.get("force", 0.8) * (0.55 + 0.45 * g)
            P.append((t, _one(r, w, depth, None, vary) * g ** 0.8, r.uniform(-side, side) if side else 0.0))
        n = int(max(t for t, _, _ in P) * SR) + max(len(x) for _, x, _ in P) + 1
        stereo = side > 0 or any(x.ndim == 2 for _, x, _ in P)
        y = np.zeros((n, 2)) if stereo else np.zeros(n)
        for t, x, a in P:
            i = int(t * SR)
            if stereo:
                x = np.stack([x * np.cos((a + 1) * np.pi / 4), x * np.sin((a + 1) * np.pi / 4)], 1) * 1.414 if x.ndim == 1 else x
            y[i: i + len(x)] += x
    else:
        y = _one(r, inner, depth, d)
    if "fade" in q:
        a, b = q["fade"]
        t = np.arange(len(y)) / SR
        g = np.clip(t / max(a, 1e-3), 0, 1) * np.clip((t[-1] - t) / max(b, 1e-3), 0, 1)
        g = np.sin(g * np.pi / 2) ** 2
        y = y * (g if y.ndim == 1 else g[:, None])
    if "through" in q:
        for h in [q["through"]] if isinstance(q["through"], str) else q["through"]:
            y = through(r, y, h)
    if "path" in q:
        from world import place
        m = y if y.ndim == 1 else y.mean(1)
        y = place(m, q["path"])
    elif "pan" in q:
        y = y if y.ndim == 2 else np.stack([y, y], 1)
        y = y * np.array([np.cos((q["pan"] + 1) * np.pi / 4), np.sin((q["pan"] + 1) * np.pi / 4)]) * 1.414
    if "place" in q:
        from world import space, wide
        y = space(r, wide(r, y, 0.12) if y.ndim == 1 else y, q["place"], q.get("wet"))
    return y * q.get("gain", 1.0)


def finish(y, loud=1.0):
    y = y - y.mean(0)
    n = int(0.003 * SR)
    y[:n] *= np.linspace(0, 1, n)[:, None]
    q = min(len(y) // 3, int(0.04 * SR))
    y[-q:] *= np.cos(np.linspace(0, np.pi / 2, q))[:, None]
    y /= np.abs(y).max() + 1e-9
    k = max(1, int(0.3 * SR) // 8)
    e = np.sqrt(np.convolve((y[::8] ** 2).mean(1), np.ones(k) / k, "same").clip(0).max())
    y = y * np.clip(0.19 / (e + 1e-9), 0.5, 3.0)                 # equal loudness, not equal peaks
    a = np.abs(y).max(1)                                         # the peaks step back for a few thousandths of a second; nothing is crushed
    b = 64
    p = np.array([a[i: i + b].max() for i in range(0, len(a), b)])
    g = np.minimum(1, 0.94 / np.maximum(p, 1e-6))
    g = np.minimum.reduce([np.roll(g, s) for s in (-2, -1, 0, 1, 2)])
    g = np.minimum(g, smooth(g, 3))
    return np.clip(y * np.interp(np.arange(len(y)), np.arange(len(g)) * b + b / 2, g)[:, None], -0.97, 0.97) * loud


def check(s, depth=0):
    """Read a description without making it; complain in words an AI can act on."""
    if isinstance(s, (list, tuple)):
        for q in s:
            check(q, depth)
        return
    q = {"of": s} if isinstance(s, str) else s
    bad = set(q) - KEYS
    if bad:
        raise ValueError(f"unknown word {', '.join(sorted(bad))}; words: {' '.join(sorted(KEYS))}")
    for n in ([q["of"]] if isinstance(q.get("of"), str) else q.get("of", [])) + ([q["skin"]] if "skin" in q else []):
        if n not in ("tone", "noise", "grit", "talk", "crickets") and n not in seeds() and n not in known():
            near = find(n, 6)
            if not best(n):
                raise ValueError(f"no sound called {n}; near: {', '.join(k for k, v in near if v > .2) or 'none'}. Ask with other words (English or Arabic), or build it: a description made of any sounds we have, tone, noise")
    if "layers" in q:
        check(q["layers"], depth + 1)
    elif "of" not in q and "f" not in q:
        raise ValueError("every sound needs 'of'")


def sound(spec, seed=0, seconds=None, raw=False):
    """-> stereo, 44.1 kHz."""
    from world import wide
    r = np.random.default_rng([seed, *json.dumps(spec, sort_keys=True, default=str).encode()[:400]])
    for q in (_box or {}).values():
        q.pop("last", None)
    y = _make(r, spec, 0, seconds)
    y = np.asarray(wide(r, y, 0.1) if y.ndim == 1 else y, float)
    lo = 25
    y = band(y, lo, None, 2)
    return y if raw else finish(y)
