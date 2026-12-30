"""Feelings that were lived, not computed. open/soul.npz holds some hundreds of short performances of one actress (EMNS corpus, Apache-2.0), kept as pure movement:
what the feeling did to the pitch, the strength and the time between one leaned-on syllable and the next, with her words, her language and her voice taken out.
A line that must be said angrily takes one of her angry lines with as many beats, and lives it on its own words. With it goes the colour of the feeling: how
the 128 numbers of a voice move when it is angry, sad, ... (found by letting our own frozen throat repeat her lines).

    python soul.py    builds it (needs data/acting.pkl, data/hue.npz)"""
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import medfilt

from masri import ROOT

BOX = ROOT / "open/soul.npz"
P = 10                                                               # points between two beats
MOODS = "neutral happy sad angry excited disgust sarcastic surprised".split()
# our feeling -> src: whose performances; level: least and most intensity; height: how much of her height is kept; up: semitones; hue: colour, dye: how deep; her: how much of
# her own throat; live, drag, push: how much of her melody, time and strength; keep: how much of the numbers of feel.py stays. Chosen by two strange judges of feeling,
# a ruler of cleanness and a listener of words, out of seven recipes for each (scratch test of 29 Dec 2026)
_half, _her = dict(live=.5, dye=1, keep=.8, drag=.5, push=.5), dict(live=.7, dye=.8, keep=.7, her=.3, drag=.5, push=.5)
PLAY = {
    "happy": dict(src=("happy", "excited"), level=(3, 7), height=.8, hue={"happy": 1}, live=.3, dye=.5, keep=1.1, drag=.2, push=.4), "excited": dict(src=("excited",), level=(6, 10), height=.9, hue={"excited": 1}, live=.6, dye=.6, keep=1.1, drag=.4, push=.5),
    "angry": dict(src=("angry",), level=(5, 10), height=.2, hue={"angry": 1}, live=.3, dye=1.8, her=.3, keep=1, drag=.2, push=.5),
    "sad": dict(src=("sad",), level=(4, 8), height=.35, hue={"sad": 1}, live=.4, dye=1, keep=1, her=.35, up=1.5, drag=.5, push=.5),
    "crying": dict(src=("sad",), level=(7, 10), height=.8, hue={"sad": 1.2}, live=.7, dye=1, keep=.8, her=.35, up=1.5, drag=.5, push=.5),
    "surprised": dict(src=("surprised",), level=(4, 10), height=1, hue={"surprised": 1}, live=.5, dye=1, keep=1, drag=.3, push=.5),
    "sarcastic": dict(src=("sarcastic",), level=(2, 9), height=.8, hue={"sarcastic": 1}, **_half), "disgusted": dict(src=("disgust",), level=(3, 9), height=.9, hue={"disgust": 1}, live=.6, dye=.6, keep=1, drag=.3, push=.4),
    "scared": dict(src=("sad", "surprised"), level=(7, 10), height=.9, hue={"sad": .6, "surprised": .5}, **_her), "begging": dict(src=("sad",), level=(6, 10), height=.7, hue={"sad": .8}, **_her),
    "shouting": dict(src=("angry",), level=(7, 10), height=.7, up=.5, hue={"angry": 1}, live=.2, dye=1.2, keep=1, drag=.2, push=.5),
    "tender": dict(src=("sad", "neutral"), level=(0, 5), height=.2, hue={"sad": .4}, live=.1, dye=.5, keep=1.1, drag=.15, push=.2), "tired": dict(src=("sad",), level=(2, 7), height=0, hue={"sad": .5}, live=.1, dye=.5, keep=1.15, drag=.15, push=.2),
    "proud": dict(src=("happy", "sarcastic"), level=(2, 5), height=.4, hue={"happy": .4, "angry": .3}, live=.2, dye=.8, keep=1.1, drag=.2, push=.3),
    "serious": dict(src=("neutral", "disgust"), level=(0, 4), height=.3, hue={"angry": .35}, live=.1, dye=1, keep=1.1, drag=.15, push=.2),
}


def build(show=True):
    import pickle
    R = pickle.load(open(ROOT / "data/acting.pkl", "rb"))
    from acting import strength
    L, neutral = [], [[], [], []]
    for r in R:
        a, b = strength(r["N"]), r["en"]
        n = min(len(a), len(b))
        if n < 60 or np.corrcoef(a[6:n], b[:n - 6])[0, 1] < .38:         # the marks do not fit the voice: leave it
            continue
        q, e = " " + r["q"] + " ", r["edge"] * 2                      # steps of 12.5 ms
        beat = [i for i in range(1, len(q) - 1) if q[i - 1] == "ˈ"]
        if not beat:
            continue
        g = np.arange(n) + .5
        k = (np.arange(len(r["l"])) + .5) * r["step"] * 80
        on = r["on"].astype(bool)
        l = 12 * r["l"][on]
        w = medfilt(l, 9)
        mid = np.median(w)
        w = np.where((w < mid - 9) | (w > mid + 15), np.nan, w)      # half and double pitch are mistakes of the ruler, not of the actress
        fine = np.isfinite(w)
        real = smooth(np.interp(g, k[on][fine], w[fine]), 1.2)
        f = r["f0"][:n]
        v = f > 60
        calm = 12 * np.interp(g - 6, g[v], smooth(np.log2(f), 1)[v] if v.all() else np.log2(f[v]))
        pit = real - .5 * calm - .5 * np.median(calm)
        ok = (a[:n] > np.percentile(a[:n], 95) - 7) & (np.interp(g - 6, g, b[:n]) > 1)
        stren = smooth(np.interp(g, g[ok], (a[:n] - np.interp(g - 6, g, b[:n]))[ok]), 2)
        d = np.diff(r["edge"]) / 40
        say = [i for i in range(1, len(q) - 1) if q[i] not in "ˈˌ ,.!?…;:"]
        lg = np.log(np.maximum(d[say], .02) / np.maximum(r["du"][say], .02))
        lg = np.convolve(np.pad(lg, 1, "edge"), [.25, .5, .25], "valid")
        first, last = say[0], say[-1]
        at = np.r_[e[first], [(e[i] + e[i + 1]) / 2 for i in beat], e[last + 1]]
        if (np.diff(at) < 1).any():
            continue
        c = np.concatenate([np.linspace(x, y, P, endpoint=False) for x, y in zip(at, at[1:])] + [[at[-1]]])
        mid = np.array([(e[i] + e[i + 1]) / 2 for i in say])
        rest = [(float(np.interp(e[i], at, np.arange(len(at)))), float(d[i])) for i in range(first, last) if q[i] in " ,…;:" and d[i] > .1]
        L.append(dict(name=r["name"], mood=r["mood"], level=r["level"], K=len(beat), pit=np.interp(c, g, pit), stren=np.interp(c, g, stren), time=np.interp(c, mid, lg), rest=rest))
        if r["mood"] == "neutral":
            for z, w in zip(neutral, ("pit", "stren", "time")):
                z.append(np.median(L[-1][w]))
    c0 = [float(np.median(z)) for z in neutral]
    for x in L:
        for w, c, lo, hi in zip(("pit", "stren", "time"), c0, (-9, -3.2, -.7), (14, 3.2, 1.0)):
            x[w] = np.clip(x[w] - c, lo, hi)
    H = np.load(ROOT / "data/hue.npz")
    size = [len(x["pit"]) for x in L]
    np.savez_compressed(BOX, pit=np.int8(np.round(np.concatenate([x["pit"] for x in L]) * 8)), stren=np.int8(np.round(np.concatenate([x["stren"] for x in L]) * 35)), time=np.int8(np.round(np.concatenate([x["time"] for x in L]) * 100)),
                        size=np.int16(size), mood=np.int8([MOODS.index(x["mood"]) for x in L]), level=np.int8([x["level"] for x in L]), hue=np.float16(H["hue"]), good=np.ones(len(L), np.float16),
                        rest=np.float16([(i, *y) for i, x in enumerate(L) for y in x["rest"]]))
    if show:
        print(len(L), "performances", BOX.stat().st_size // 1024, "KB; her calm:", np.round(c0, 2))
        for m in MOODS:
            X = [x for x in L if x["mood"] == m]
            hi = [x for x in X if x["level"] >= np.median([y["level"] for y in X])]
            print("%-10s %3d  beats %s  height %+.1f  swing %.1f  strength %+.2f  time x%.2f" % (m, len(X), np.percentile([x["K"] for x in X], [10, 50, 90]), np.mean([np.median(x["pit"]) for x in hi]), np.mean([x["pit"].std() for x in hi]), np.mean([np.median(x["stren"]) for x in hi]), np.exp(np.mean([np.median(x["time"]) for x in hi]))))


def acting(mood):
    """the feeling asked for -> [(feeling to live, how strongly)], one for each part of the line; None when it is only numbers or calm"""
    if isinstance(mood, str):
        return [(mood, 1.0)] if mood in PLAY else None
    if isinstance(mood, (list, tuple)):
        z = [acting(m) for m in mood]
        return [y for x in z for y in x] if all(z) else None
    w = {m: v for m, v in mood.items() if m in PLAY and isinstance(v, (int, float)) and v > .15}
    if not w:
        return None
    m = max(w, key=w.get)
    return [(m, float(min(1.4, w[m] + .5 * (sum(w.values()) - w[m]))))]


class Soul:
    def __init__(self):
        z = np.load(BOX)
        self.at = np.r_[0, np.cumsum(z["size"].astype(int))]
        self.pit, self.stren, self.time = z["pit"] / 8., z["stren"] / 35., z["time"] / 100.
        self.mood, self.level, self.good, self.rest = z["mood"], z["level"], z["good"].astype(float), z["rest"].astype(float)
        self.her = z["her"].astype(float)
        self.hue = dict(zip(MOODS, z["hue"].astype(float)))

    def colour(self, mood):
        return sum(w * self.hue[m] for m, w in PLAY[mood]["hue"].items())

    def pick(self, mood, beats, text="", take=0):
        """which of her performances: same number of beats, right intensity; another take = another performance"""
        w = PLAY[mood]
        K = (np.diff(self.at) - 1) // P - 0                          # beats + 1 stretches
        K = K - 1
        c = np.array([m in [MOODS.index(s) for s in w["src"]] for m in self.mood]) & (self.good > 0)
        i = np.flatnonzero(c)
        cost = .7 * np.maximum(0, np.maximum(w["level"][0] - self.level[i], self.level[i] - w["level"][1])) + np.abs(K[i] - beats) * np.where(K[i] < beats, 1.6, 1.) - 2.2 * self.good[i] + np.random.default_rng(zlib.crc32((mood + text).encode())).uniform(0, .9, len(i))
        return int(i[np.argsort(cost)[take % len(i)]])

    def play(self, i, beats, height=1.0):
        """-> functions of the beat (0 the start, 1 the first beat ... beats+1 the end): semitones, strength, log of time; and rests [(beat, seconds)]"""
        a, b = self.at[i], self.at[i + 1]
        K = (b - a - 1) // P - 1
        x = np.arange(b - a) / P
        if K > beats:                                                # a longer line of hers: its opening stretch and its last beats
            x = x - (K - beats)
        else:
            x = x * (beats + 1) / (K + 1)
        p = self.pit[a:b]
        p = p - np.median(p) * (1 - height)
        f = lambda y: (lambda u: np.interp(u, x, y))
        r = [(q[1] - (K - beats) if K > beats else q[1] * (beats + 1) / (K + 1), q[2]) for q in self.rest if int(q[0]) == i]
        return f(p), f(self.stren[a:b]), f(self.time[a:b]), [q for q in r if .4 < q[0] < beats + .8]


if __name__ == "__main__":
    build()
