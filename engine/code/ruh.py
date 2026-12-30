"""The soul of a line (الروح). A feeling is not a list of effects put on a calm voice: it is one whole performance, where height, time and strength belong to each other.
open/ruh.npz holds some hundreds of phrases performed in Egyptian by an open voice actor (VoxCPM2, Apache-2.0) in the voices of our own characters, kept as pure movement
between one leaned-on syllable and the next: no words, no sound of his. An angry phrase takes one of his angry phrases of the same size and the same ending, and lives it whole.
Nothing is done to the colour of the voice: that was what made it sound thin, thick, or like a broken loudspeaker.

    python ruh.py    builds it from open/actor_play (tools/rehearsal.py)"""
import json
import re
import sys
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import medfilt

from masri import ROOT

BOX = ROOT / "open/ruh.npz"
P = 10                                                               # points between two beats
MOODS = "angry excited happy sad surprised scared crying tender sarcastic serious".split()
ENDS = ",.!?"
# a feeling we have no scenes for borrows the nearest: (whose, how strongly)
AS = {**{m: (m, 1.0) for m in MOODS}, "tired": ("sad", .8), "begging": ("crying", .8), "shouting": ("angry", 1.25), "proud": ("serious", 1.1), "disgusted": ("sarcastic", 1.0)}
RAISE = {"a": 0, "ɑ": 0, "e": 1.5, "o": 1.5, "i": 3, "u": 3}         # an i is weaker than an a in every mouth (dB)
STOP = " ,.!?…;:"
# what every study of real voices agrees on, laid thinly under the performance: up (semitones), range, time, pause, effort (how hard the breath pushes: a louder voice is a brighter one)
_D = dict(up=0., range=1., time=1., pause=1., effort=0.)
DEEP = {"angry": dict(up=.3, range=1.15, time=.97, effort=.30), "shouting": dict(up=1., range=1.15, effort=.45), "excited": dict(up=.6, range=1.2, time=.94, pause=.8, effort=.15), "happy": dict(up=.4, range=1.15, time=.98, effort=.05),
        "sad": dict(up=-.6, range=.75, time=1.12, pause=1.35, effort=-.2), "tired": dict(up=-.8, range=.7, time=1.14, pause=1.3, effort=-.25), "crying": dict(up=.3, range=.9, time=1.08, pause=1.4, effort=-.15), "begging": dict(up=.4, time=1.05, pause=1.2, effort=-.1),
        "surprised": dict(up=.6, range=1.2), "scared": dict(up=.6, range=.8, time=.93, pause=1.25, effort=-.2), "tender": dict(up=-.6, range=.8, time=1.08, pause=1.1, effort=-.25), "sarcastic": dict(range=1.2, time=1.05), "disgusted": dict(up=-.4, time=1.05, effort=.1),
        "serious": dict(up=-.4, range=.85, time=1.04, pause=1.15, effort=.05), "proud": dict(up=.2, time=1.04, pause=1.1, effort=.1)}


def deep(mood, force=1.0):
    """a feeling or a mix -> how the body stands behind it"""
    if isinstance(mood, (list, tuple)):
        z = [deep(m, force) for m in mood]
        return {a: float(np.mean([y[a] for y in z])) for a in _D}
    w = {mood: 1.0} if isinstance(mood, str) else {m: v for m, v in mood.items() if m in DEEP and isinstance(v, (int, float))}
    return {a: b + min(1.4, force) * sum(v * (DEEP.get(m, {}).get(a, b) - b) for m, v in w.items()) for a, b in _D.items()}


def part(mood):
    """the feeling asked for -> [(whose performances, how strongly)] for each part of the line; None when it is calm or only numbers"""
    if isinstance(mood, str):
        return [AS[mood]] if mood in AS else None
    if isinstance(mood, (list, tuple)):
        z = [part(m) or [(None, 0)] for m in mood]
        return [y for x in z for y in x] if any(y[0] for x in z for y in x) else None
    w = {m: v for m, v in mood.items() if m in AS and isinstance(v, (int, float)) and v > .1}
    if not w:
        return None
    m = max(w, key=w.get)
    return [(AS[m][0], float(min(1.3, AS[m][1] * min(1.0, w[m] + .4 * (sum(w.values()) - w[m])))))]


def letters(ipa):
    """the sounds in the order the ear counts them -> [(sound, is it a beat, phrase)], [how every phrase ends]"""
    from ear import ID
    from hangara import SMALL
    out, ends, n = [], [], 0
    for w in re.sub("[‹›°ˌ]", "", ipa).split(" "):
        small = re.sub("[ˈ,.!?…]", "", w) in SMALL
        for m in re.finditer("([^aeiouɑːˤˈ ,.?!…])ˤ?|(ˈ?)([aeiouɑ])(ː?)|([,.?!…]+)", w):
            if m[5]:
                ends.append("?" if "?" in m[5] else "!" if "!" in m[5] else "," if m[5] == "," else ".")
                n += 1
                out.append(("", False, n))
            elif m[1]:
                if m[1] in ID and not (out and out[-1][0] == m[1]):
                    out.append((m[1], False, n))
            else:
                out.append((m[3] + m[4], bool(m[2]) and not small, n))
    return [z for z in out if z[0]], ends


def build():
    import pickle

    import soundfile as sf
    from scipy.signal import resample_poly
    sys.path.insert(0, str(ROOT / "tools"))
    from hangara import Hangara
    from mizan import Fast, weigh
    from scenes import CALM, SCENES
    from throat import pitch_of
    raw = ROOT / "data/ruh_raw.pkl"
    done = pickle.load(open(raw, "rb")) if raw.exists() else {}
    h, ear = Hangara(threads=6), Fast()
    h.ruh = h.soul = None
    P_ = [(f, f.stem, *f.stem.split("_")[::2], (CALM if f.stem[:5] == "calm_" else SCENES[f.stem.split("_")[0]])[int(f.stem.split("_")[1])], 0.) for f in sorted((ROOT / "open/actor_play").glob("*.wav"))]
    best = ROOT / "open/actor_best.json"                             # of every line, the take that strangers felt the most and that is still Egyptian
    if best.exists():
        P_ = [q for q in P_ if q[2] in ("calm", "serious")] + [(ROOT / q["f"], q["f"].replace("\\", "/").split("open/")[-1], q["m"], q["w"], q["t"], q["felt"]) for q in json.load(open(best, encoding="utf-8"))]
    use = {q[1]: q[5] for q in P_}
    for f, key, m, w, t, _ in P_:
        if key in done:
            continue
        x, sr = sf.read(f)
        x = resample_poly(x, 1, sr // 24000).astype(float)
        y = h.say(w, t, "normal", "m")[0].astype(float)
        ipa = re.sub("[‹›]", "", h.said)
        a, b = weigh(ear, x, 24000, ipa), weigh(ear, y, 24000, ipa)
        if not a or not b:
            continue
        l, on = pitch_of(x, 24000)
        e = 10 * np.log10(np.convolve(x ** 2, np.ones(720) / 720, "same")[::120] + 1e-9)
        done[key] = dict(mood=m, who=w, text=t, ipa=ipa, his=a, ours=b, l=12 * l, on=on.astype(bool), e=e, bad=float(np.mean([z[0].rstrip("ː") != z[4].rstrip("ː") and z[5] > 1.0 for z in a[0]])))
    pickle.dump(done, open(raw, "wb"))
    R = [{**done[k], "felt": v} for k, v in use.items() if k in done]
    base = {w: float(np.median(np.concatenate([r["l"][r["on"]] for r in R if r["mood"] == "calm" and r["who"] == w]))) for w in ("nour", "ziad")}
    L, lost = [], 0
    for r in R:
        S, ends = letters(r["ipa"])
        if len(S) != len(r["his"][0]) or [s[0].rstrip("ː") for s in S] != [z[0].rstrip("ː") for z in r["his"][0]] or r["bad"] > .3 or r["his"][1] < -1.6:
            lost += 1
            continue
        A, B, l = r["his"][0], r["ours"][0], r["l"].copy()
        w = medfilt(l, 5)
        good = r["on"] & (np.abs(w - base[r["who"]] - 3) < 15) & (np.abs(l - w) < 2.5)
        if good.sum() < 20:
            lost += 1
            continue
        at = np.arange(len(l)) * .005
        c = smooth(np.interp(at, at[good], l[good]), 6) - base[r["who"]]                          # 30 ms: his gestures, not the tremble of his pipe
        V = [(A[i][2], r["e"][min(len(r["e"]) - 1, int(A[i][2] / .005))] + RAISE[S[i][0][0]]) for i in range(len(S)) if S[i][0][0] in RAISE]
        mid = np.median([v for _, v in V])
        for n, end in enumerate(ends):
            I = [i for i, s in enumerate(S) if s[2] == n]
            beats = [i for i in I if S[i][1]] or [i for i in I if S[i][0][0] in RAISE][-1:]
            if len(I) < 3 or not beats:
                continue
            def edges(Z):
                z = np.array([Z[I[0]][2] - Z[I[0]][3] / 2, *[Z[i][2] for i in beats], Z[I[-1]][2] + Z[I[-1]][3] / 2])
                return np.maximum.accumulate(z + np.arange(len(z)) * 1e-4)
            ea, eb = edges(A), edges(B)

            def rest(Z, a, b):
                """silences inside, that belong to nobody's syllable"""
                return sum(max(0, (Z[j][2] - Z[j][3] / 2) - (Z[i][2] + Z[i][3] / 2) - .09) for i, j in zip(I, I[1:]) if a <= Z[i][2] and Z[j][2] <= b)
            tm = np.array([np.log(max(.03, ea[i + 1] - ea[i] - rest(A, ea[i], ea[i + 1])) / max(.03, eb[i + 1] - eb[i] - rest(B, eb[i], eb[i + 1]))) for i in range(len(ea) - 1)])
            g = np.concatenate([np.linspace(p, q, P, endpoint=False) for p, q in zip(ea, ea[1:])] + [[ea[-1]]])
            v = [(p, q - mid) for p, q in V if ea[0] - .05 <= p <= ea[-1] + .05]
            L.append(dict(mood=r["mood"], who=r["who"], end=end, first=n == 0, last=n == len(ends) - 1, K=len(beats), pit=np.interp(g, at, c), gain=smooth(np.interp(g, *zip(*v)), 2) if v else np.zeros(len(g)), time=tm, bad=r["bad"] - .25 * r["felt"]))
    calm = float(np.median(np.concatenate([x["time"] for x in L if x["mood"] == "calm"])))
    X = [x for x in L if x["mood"] != "calm"]
    for x in X:
        x["time"] = np.clip(x["time"] - calm, -.6, .75)
    np.savez_compressed(BOX, pit=np.int8(np.round(np.clip(np.concatenate([x["pit"] for x in X]), -15, 15) * 8)), gain=np.int8(np.round(np.clip(np.concatenate([x["gain"] for x in X]), -12, 12) * 10)), time=np.int8(np.round(np.concatenate([x["time"] for x in X]) * 100)),
                        K=np.int8([x["K"] for x in X]), mood=np.int8([MOODS.index(x["mood"]) for x in X]), end=np.int8([ENDS.index(x["end"]) for x in X]), first=np.int8([x["first"] for x in X]), last=np.int8([x["last"] for x in X]), man=np.int8([x["who"] != "nour" for x in X]), bad=np.float16([x["bad"] for x in X]))
    print(len(X), "phrases,", lost, "lines not used,", BOX.stat().st_size // 1024, "KB; his calm against ours: time x%.2f" % np.exp(calm))
    for m in ["calm", *MOODS]:
        Z = [x for x in L if x["mood"] == m]
        if Z:
            print("%-10s %3d  beats %s  height %+.1f  moves %.1f st  time x%.2f  last beat x%.2f  strength moves %.1f dB" % (m, len(Z), np.percentile([x["K"] for x in Z], [10, 50, 90]).round(), np.median([np.median(x["pit"]) for x in Z]), np.median([np.percentile(x["pit"], 95) - np.percentile(x["pit"], 5) for x in Z]), np.exp(np.median([np.mean(x["time"]) for x in Z])), np.exp(np.median([x["time"][-1] for x in Z])), np.median([x["gain"].std() for x in Z])))


class Ruh:
    def __init__(self):
        z = np.load(BOX)
        self.K, self.mood, self.end, self.first, self.last, self.man, self.bad = (z[k].astype(float) for k in ("K", "mood", "end", "first", "last", "man", "bad"))
        self.K = self.K.astype(int)
        self.pit, self.gain, self.time = z["pit"] / 8., z["gain"] / 10., z["time"] / 100.
        self.a, self.b = np.r_[0, np.cumsum((self.K + 1) * P + 1)], np.r_[0, np.cumsum(self.K + 1)]

    def pick(self, mood, beats, end, first, last, man, seed="", take=0):
        """one of his phrases: the same feeling, as many beats, the same ending"""
        i = np.flatnonzero(self.mood == MOODS.index(mood))
        e = ENDS.index(end if end in ENDS else ".")
        d = self.K[i] - beats
        cost = np.where(d < 0, 1.3, .9) * np.abs(d) + 1.6 * (self.end[i] != e) * np.where((self.end[i] == 3) | (e == 3), 1.5, .7) + .5 * (self.first[i] != first) + .7 * (self.last[i] != last) + .5 * (self.man[i] != man) + 3 * self.bad[i]
        cost = cost + np.random.default_rng(zlib.crc32((mood + seed).encode())).uniform(0, .7, len(i))
        return int(i[np.argsort(cost)[take % len(i)]])

    def play(self, i, beats):
        """-> functions of the beat (0 the start of the phrase, 1 its first beat ... beats+1 its end): semitones from his calm voice, dB, log of time"""
        K, p, g, t = self.K[i], self.pit[self.a[i]:self.a[i + 1]], self.gain[self.a[i]:self.a[i + 1]], self.time[self.b[i]:self.b[i + 1]]
        x, y = np.arange(len(p)) / P, np.arange(K + 1) + .5
        if K > beats:                                                # a longer phrase of his: how it opens, and how it closes
            cut = K - beats
            x, y = np.where(x <= 1, x, np.maximum(1 + 1e-3 * x, x - cut)), np.where(y <= 1, y, np.maximum(1, y - cut))
            keep = (np.arange(len(p)) / P <= .9) | (np.arange(len(p)) / P >= 1 + cut)
            x, p, g = x[keep], p[keep], g[keep]
            keep = (np.arange(K + 1) < 1) | (np.arange(K + 1) >= 1 + cut)
            y, t = y[keep], t[keep]
        elif K < beats:
            x, y = x * (beats + 1) / (K + 1), y * (beats + 1) / (K + 1)
        return (lambda u: np.interp(u, x, p)), (lambda u: np.interp(u, x, g)), (lambda u: np.interp(u, y, t))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
