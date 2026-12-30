"""What people do between words: a laugh, a chuckle, a sigh, a gasp, a sob, a sniff, a cleared throat. Real people, single clips given away freely (CC0, freesound through FSD50K).
They are never added by themselves to a plain voice: a tag in the line asks for one ([laugh], [ضحكة], [sigh], [تنهيدة] ...), or a scene that says a feeling may choose one (studio.py).

    python nafas.py    cuts them out of open/nafs and builds open/nafas.bin"""
import io
import json
import re
import zlib

import numpy as np

from masri import ROOT

BOX = ROOT / "open/nafas.bin"
SR = 24000
# (what, whose, clip, from s, to s, pitch of it or 0 for pure breath)
CUT = [("laugh", "m", 389640, 4.48, 5.55, 229), ("laugh", "m", 389640, .70, 2.0, 300), ("laugh", "f", 319365, 0, 2.2, 393), ("laugh", "f", 433921, .30, 2.12, 334), ("laugh", "f", 402395, .85, 2.09, 300), ("laugh", "k", 346903, 2.59, 4.18, 400), ("laugh", "k", 344018, 0, 1.5, 480),
       ("chuckle", "m", 389640, 4.48, 5.10, 229), ("chuckle", "f", 377742, .87, 1.80, 286), ("chuckle", "f", 433921, .80, 1.65, 334), ("chuckle", "k", 344001, 0, .95, 416),
       ("sigh", "m", 318088, 0, 1.4, 0), ("sigh", "m", 336539, 1.18, 3.0, 0), ("sigh", "m", 334061, .1, 1.7, 0), ("sigh", "f", 318089, .05, 1.4, 0), ("sigh", "f", 346213, 3.70, 4.80, 0), ("sigh", "f", 427722, 1.05, 2.02, 0), ("sigh", "k", 188209, 16.25, 16.95, 0),
       ("gasp", "m", 401333, .22, .90, 0), ("gasp", "m", 344417, 0, .5, 0), ("gasp", "f", 346213, .36, 1.28, 0), ("gasp", "f", 232472, 3.48, 4.02, 0), ("gasp", "k", 188209, 10.28, 10.95, 0), ("gasp", "k", 188209, .2, .9, 0),
       ("sob", "m", 336538, 11.68, 13.21, 200), ("sob", "f", 368388, 6.62, 8.05, 0), ("sob", "f", 99499, 18.05, 19.0, 408), ("sob", "k", 99499, 18.05, 19.0, 408), ("sniff", "m", 157163, 2.7, 3.4, 0), ("sniff", "f", 157163, 2.7, 3.4, 0),
       ("throat", "m", 51136, 4.3, 4.9, 0), ("throat", "f", 336672, 6.0, 6.9, 0)]
NAMES = {"laugh": "ضحكة|يضحك|بيضحك|بتضحك|تضحك", "chuckle": "ضحكة خفيفة|ضحكة صغيرة|كركرة", "sigh": "تنهيدة|يتنهد|بيتنهد|بتتنهد|تتنهد", "gasp": "شهقة|يشهق|تشهق", "sob": "عياط|يعيط|بيعيط|بتعيط|شهقة عياط", "sniff": "شم|يشم مناخيره|نشقة", "throat": "نحنحة|كحة|يتنحنح"}
WORD = {a: k for k, v in NAMES.items() for a in [k, *v.split("|")]}
TAG = re.compile(r"\s*[\[(]\s*(" + "|".join(sorted(map(re.escape, WORD), key=len, reverse=True)) + r")\s*[\])]\s*")
LOUD = {"laugh": -3, "chuckle": -6, "sigh": -8, "gasp": -5, "sob": -6, "sniff": -11, "throat": -8}      # against the voice, dB
LIKE = {"laugh": 1.55, "chuckle": 1.35, "sob": 1.7}                  # a laugh stands above the speaking pitch
MOOD = {"happy": "chuckle", "sad": "sigh", "tired": "sigh", "crying": "sob", "surprised": "gasp", "scared": "gasp", "sarcastic": "chuckle", "begging": "sniff"}   # what a feeling may bring with it
_B = None


def split(text):
    """a line with tags -> [("say", words) or ("do", what)]"""
    out, p = [], 0
    for m in TAG.finditer(text):
        if re.search("[^\\s.,!?؟،…]", text[p:m.start()]):
            out.append(("say", text[p:m.start()].strip()))
        out.append(("do", WORD[m[1]]))
        p = m.end()
    if re.search("[^\\s.,!?؟،…]", text[p:]):
        out.append(("say", text[p:].strip()))
    return out


GAP = {"laugh": .10, "chuckle": .08, "sigh": .12, "gasp": .09, "sob": .10, "sniff": .10, "throat": .16}


def with_feeling(plan, mood, seed=""):
    """what this feeling brings with it, and where: a sigh or a gasp comes before the words, a laugh before or after, a sob where the voice stops"""
    if isinstance(mood, (list, tuple)):
        mood = mood[0]
    elif isinstance(mood, dict):
        mood = max((m for m in mood if m in MOOD and isinstance(mood[m], (int, float))), key=lambda m: mood[m], default=None)
    what = MOOD.get(mood)
    if not what or any(a == "do" for a, _ in plan):
        return plan
    after = what in ("chuckle", "sob") and zlib.crc32(seed.encode()) % 2
    return [*plan, ("do", what)] if after else [("do", what), *plan]


def box():
    global _B
    if _B is None:
        import struct
        b = BOX.read_bytes()
        n = struct.unpack("<I", b[:4])[0]
        _B = json.loads(b[4:4 + n]), b[4 + n:]
    return _B


def nafas(what, me, hz, take=0, seed=""):
    """one real human sound, brought to this person's body -> wave at 24 kHz, as loud as it should be beside a voice of level 0.1"""
    import soundfile as sf
    from scipy.signal import resample
    head, body = box()
    sex = "k" if me["age"] < 13 else me.get("sex", "m")
    own = [r for r in head if r["what"] == what and r.get("of") and r["who"] == sex]          # laughed in one of our own voices: nothing to stretch
    if own:
        name = me["name"] if any(r["of"] == me["name"] for r in own) else min(own, key=lambda r: abs(np.log(r["of_hz"] / hz)))["of"]
        own = [r for r in own if r["of"] == name]
    pool = own or [r for r in head if r["what"] == what and r["who"] == sex] or [r for r in head if r["what"] == what and r["who"] == {"k": "f", "m": "f", "f": "m"}[sex]] or [r for r in head if r["what"] == what]
    r = pool[(take if own else zlib.crc32((me["name"] + what + seed).encode()) + take) % len(pool)]
    x = sf.read(io.BytesIO(body[r["at"]:r["at"] + r["n"]]))[0]
    if r.get("of"):
        s = 1.0 if r["of"] == me["name"] else float(np.clip(hz / r["of_hz"], .88, 1.14))
    elif r["hz"]:
        s = float(np.clip(LIKE.get(what, 1.3) * hz / r["hz"], .74, 1.3))
    else:                                                            # breath has no pitch, only a size of head
        s = float(np.clip((hz / {"m": 115, "f": 205, "k": 280}[r["who"]]) ** .4, .82, 1.2))
    x = resample(np.pad(x, 2400), int((len(x) + 4800) / s))
    c = int(2400 / s)
    x = x[c:-c]
    n = np.sqrt(np.convolve(x ** 2, np.ones(1200) / 1200, "same"))
    return x / (n.max() + 1e-9) * .15 * 10 ** (LOUD[what] / 20)


def build():
    import struct

    import soundfile as sf
    from scipy.signal import butter, resample_poly, sosfiltfilt
    I = json.load(open(ROOT / "open/nafs/picked.json", encoding="utf-8"))["info"]
    head, body = [], b""
    for what, who, i, a, b, hz in CUT:
        x, sr = sf.read(ROOT / f"open/nafs/wav/{i}.wav")
        x = x.mean(1) if x.ndim > 1 else x
        x = x[int(a * sr):int(b * sr)]
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
        x = sosfiltfilt(butter(3, 90 if who == "m" else 130, "high", fs=SR, output="sos"), x)
        e = np.sqrt(np.convolve(x ** 2, np.ones(480) / 480, "same"))
        x = x * np.clip(((e / e.max()) / 10 ** (-34 / 20)) ** 1.5, 0, 1)                       # the room under it goes away with it
        f, h = int(.012 * SR), int(min(.16, .2 * len(x) / SR) * SR)
        x[:f] *= np.linspace(0, 1, f)
        x[-h:] *= np.linspace(1, 0, h) ** 1.5
        w = io.BytesIO()
        sf.write(w, x / np.abs(x).max() * .8, SR, format="OGG", subtype="VORBIS")
        w = w.getvalue()
        head.append(dict(what=what, who=who, hz=hz, at=len(body), n=len(w), id=i, by=I[str(i)]["by"], title=I[str(i)]["title"]))
        body += w
    for f in sorted((ROOT / "open/laf_cut").glob("*.wav")):          # laughs of ziad, karim and nour themselves: performed by the open actor (VoxCPM2, Apache-2.0) in their own invented voices
        what, name, _ = f.stem.split("_")
        x, sr = sf.read(f)
        w = io.BytesIO()
        sf.write(w, x, SR, format="OGG", subtype="VORBIS")
        w = w.getvalue()
        head.append(dict(what=what, who="f" if name == "nour" else "m", hz=0, of=name, of_hz={"karim": 100, "ziad": 150, "nour": 215}[name], at=len(body), n=len(w), id=f.stem, by="ours", title=""))
        body += w
    j = json.dumps(head, ensure_ascii=False).encode()
    BOX.write_bytes(struct.pack("<I", len(j)) + j + body)
    print(len(head), "sounds", BOX.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    build()
