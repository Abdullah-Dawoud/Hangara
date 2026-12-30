"""The Egyptian watch (الساعة): how long a Cairene keeps every letter, learned by letting real people and our engine say the same sentences and
weighing both with the same ear (mizan.py). What it learned is only the difference, so whatever the ear always gets wrong falls out.

    python saa.py learn A        data/mizan/pairA.pkl -> open/saa.npz  (a second; 1 KB)
    Saa().gain(letters)          -> for every letter: how much longer or shorter"""
import json
import pickle
import sys

import numpy as np

from masri import ROOT

BOX = ROOT / "open/saa.npz"
SOUND = ["#", "|", *"aɑiueo", "aː", "ɑː", "iː", "uː", "eː", "oː", *"btdkɡqʔfszʃʒxɣħʕhmnlrwjvp"]
ID = {c: i for i, c in enumerate(SOUND)}
KIND = [("V", "aɑiueo"), ("hiss", "fszʃʒxħ"), ("ring", "mnlrwj"), ("hard", "tkqp"), ("soft", "bdɡ"), ("back", "ʔʕhħɣ"), ("nose", "mn"), ("stop", "#"), ("space", "|")]
REACH = 3                                                            # how many neighbours it looks at on each side


def letters(ipa):
    """a line -> [(sound, how many, stressed?, letters of the line it owns)], with '|' between words and '#' at the stops"""
    out, i, hit = [("#", 1, 0, [])], 0, 0
    while i < len(ipa):
        c, own = ipa[i], [i]
        i += 1
        if c in "ˈˌ":
            hit = c == "ˈ"
            continue
        if c in "ˤː":
            out[-1][3].append(i - 1)
            continue
        if c == " ":
            c = "|"
        elif c in ",.?!…;:":
            c = "#"
        elif c not in ID:
            c = {"g": "ɡ", "ʤ": "ʒ", "ʧ": "ʃ"}.get(c, "|")
        if i < len(ipa) and ipa[i] == "ː" and c in "aeiouɑ":
            own.append(i)
            c += "ː"
            i += 1
        v = c[0] in "aeiouɑ"
        if c in "#|" and out[-1][0] in "#|":
            out[-1] = ("#" if "#" in (c, out[-1][0]) else "|", 1, 0, out[-1][3] + own)
        elif out[-1][0] == c and not v:
            out[-1] = (c, out[-1][1] + 1, 0, out[-1][3] + own)
        else:
            out.append((c, 1, int(v and hit), own))
        if v:
            hit = 0
    if out[-1][0] != "#":
        out.append(("#", 1, 0, []))
    return out


def looks(L):
    """what the watch knows about every letter: itself, its neighbours, its place"""
    n = len(L)
    kind = np.array([[a[0] in k for _, k in KIND] + [a[0].endswith("ː"), a[1] > 1, a[2]] for a in L], np.float32)
    one = np.zeros((n, len(SOUND)), np.float32)
    one[np.arange(n), [ID[a[0]] for a in L]] = 1
    pad = np.pad(kind, ((REACH, REACH), (0, 0)))
    X = [one] + [pad[REACH + d: REACH + d + n] for d in range(-REACH, REACH + 1)]
    more = np.zeros((n, 8), np.float32)
    words = [i for i, a in enumerate(L) if a[0] in "#|"]
    for a, b in zip(words[:-1], words[1:]):
        v = [i for i in range(a + 1, b) if L[i][0][0] in "aeiouɑ"]
        for i in range(a + 1, b):
            more[i] = [len(v) / 4, sum(j < i for j in v) / 4, sum(j > i for j in v) / 4, i == a + 1, i == b - 1, L[b][0] == "#", L[a][0] == "#", (b - a) / 8]
    return np.concatenate([*X, more], 1)


class Saa:
    def __init__(self, box=BOX):
        q = np.load(box)
        self.w, self.b = q["w"], float(q["b"])

    def gain(self, L):
        return looks(L) @ self.w + self.b


def rows(R):
    """pairs -> looks, real minus ours (log), whose line. A letter the ear could not find in the real line is left out."""
    X, Y, W, C = [], [], [], []
    for r in R:
        L = letters(r["ipa"])
        F, own = looks(L), {i: k for k, a in enumerate(L) for i in a[3]}
        P = [p for p in r["P"] if p[0]]
        a, b = (np.log(np.clip([z[3] for z in r[k]], .012, .4)) for k in ("heard", "ours"))
        y = (a - np.median(a)) - (b - np.median(b))
        for p, u, z in zip(P, y, r["heard"]):
            if z[5] < 2.5:
                X.append(F[own[p[2][0]]]); Y.append(u); W.append(r["who"]); C.append(p[0])
    return np.array(X), np.array(Y), np.array(W), np.array(C)


def ridge(X, Y, l=1000):
    """a straight line drawn through the middle, not through the mean: a hesitation must not pull it"""
    m, s = X.mean(0), X.std(0) + .05
    A, w = np.c_[(X - m) / s, np.ones(len(X))], np.ones(len(Y))
    for _ in range(8):
        B = A * w[:, None]
        q = np.linalg.solve(B.T @ A + l * np.diag(np.r_[np.ones(X.shape[1]), 0]), B.T @ Y)
        w = 1 / np.maximum(np.abs(Y - A @ q), .25)
    return q[:-1] / s, q[-1] - (q[:-1] * m / s).sum()


def learn(tag, add=False, rate=1.0):
    """add: the engine already wears a watch; what is learned now is what it still gets wrong"""
    X, Y, W, C = rows(pickle.load(open(ROOT / f"data/mizan/pair{tag}.pkl", "rb")))
    who = sorted(set(W))
    P = np.zeros(len(Y))
    for k in range(4):                                               # judged only on people it did not learn from
        o = np.isin(W, who[k::4])
        w, b = ridge(X[~o], Y[~o])
        P[o] = X[o] @ w + b
    print(f"{len(Y)} letters, {len(who)} people. On strangers: distance from real {np.abs(Y).mean():.3f} -> {np.abs(Y - P).mean():.3f}, explained {100 * (1 - ((Y - P) ** 2).sum() / (Y ** 2).sum()):.0f}%")
    print("longer (+) or shorter (-) than ours, %:", {c: round(100 * float(np.exp(np.median(Y[C == c])) - 1)) for c in SOUND if (C == c).sum() > 80})
    w, b = ridge(X, Y)
    if add:
        q = np.load(BOX)
        w, b = q["w"] + rate * w, q["b"] + rate * b
    np.savez(BOX, w=np.float32(w), b=np.float32(b))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    learn(sys.argv[2], *([True, float(sys.argv[3])] if len(sys.argv) > 3 else []))
