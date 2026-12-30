"""Auditions: every one of the actress's performances is played by a woman and a man of ours, in Egyptian, on lines whose words say nothing. Kept in soul.npz as
'good' (0 = never use): clear words first, then a clean voice, then how much a stranger hears the feeling.   python casting.py"""
import sys

import numpy as np

LINES = ["الترابيزة جنب الشباك في الصالة.", "قال لي إنه راجع البيت قبل آخر الأسبوع."]
HEAR = {"happy": ("hap",), "excited": ("hap", "sur"), "angry": ("ang", "dis"), "sad": ("sad", "fea"), "surprised": ("sur",), "sarcastic": ("dis", "ang"), "disgust": ("dis", "ang"), "neutral": ("neu", "cal", "sad")}
OURS = {"happy": "happy", "excited": "excited", "angry": "angry", "sad": "crying", "surprised": "surprised", "sarcastic": "sarcastic", "disgust": "disgusted", "neutral": "serious"}


def main():
    from scipy.signal import resample_poly

    import soul
    from big import Judge
    from born import born
    from feel import feel
    from hangara import Hangara
    from heart import Heart
    from tune import Listener, score
    h, H, J, ear = Hangara(threads=6), Heart("ac"), Judge(), Listener()
    S, B = h.soul, [3, 5]
    P = [h.sounds("karim", t) for t in LINES]
    good = np.zeros(len(S.mood))
    K = (np.diff(S.at) - 1) // soul.P - 1
    pick, table = S.pick, {}
    for m, mood in enumerate(soul.MOODS):
        i = np.flatnonzero((S.mood == m) & (K >= 3) & (K <= 8))
        i = i[np.argsort(-S.level[i] + .01 * np.abs(K[i] - 5))][:26 if m else 10]
        T = []
        for j in i:
            S.pick = lambda *a, j=j, **k: int(j)
            X = [h.sing(p, born(w), feel(OURS[mood]), act=(OURS[mood], 0))[0] for p, w in zip(P, ("nour", "karim"))]
            wrong = float(score(LINES, ear([resample_poly(x, 2, 3) for x in X])).mean())
            mos = float(np.mean([J(x, 24000) for x in X]))
            f = float(np.mean([sum(H(x)[q].get(e, 0) for e in HEAR[mood]) for x in X for q in "ac"]))
            T.append((j, wrong, mos, f))
        T = np.array(T)
        s = 1.2 * T[:, 3] - .06 * np.maximum(T[:, 1] - 2, 0) + .8 * np.minimum(T[:, 2] - 4.1, 0)
        r = np.argsort(-s)
        for n, k in enumerate(r):
            good[int(T[k, 0])] = max(.05, 1 - n / len(r)) if T[k, 1] < 14 else 0
        b = r[: len(r) // 3]
        print("%-10s all: wrong %.1f mos %.2f felt %.2f | chosen: wrong %.1f mos %.2f felt %.2f" % (mood, *T[:, 1:].mean(0), *T[b, 1:].mean(0)), flush=True)
    S.pick = pick
    z = dict(np.load(soul.BOX))
    z["good"] = np.float16(good)
    np.savez_compressed(soul.BOX, **z)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
