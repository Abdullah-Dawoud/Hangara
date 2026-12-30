"""SalamaCast (CC0, archive.org): cut at pauses, write down the words, level, measure pitch.

Whisper writes each clip twice, two different ways. Clips where the two do not
agree are dropped, since the transcript can not be trusted.
The last tenth of each episode is kept aside and never trained on.
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import torch

from prep import ROOT as A
from prep import one

SR, SPK = 16000, "SALAMA"


def cuts(x):
    """Pieces of 2 to 11 seconds that begin and end in a pause."""
    T = len(x) // 160
    db = 20 * np.log10(np.sqrt((x[: T * 160].reshape(T, 160) ** 2).mean(1)) + 1e-6)
    db = np.convolve(db, np.ones(5) / 5, "same")
    quiet = db < np.percentile(db, 95) - 28
    runs, i = [], 0
    while i < T:
        if quiet[i]:
            j = i
            while j < T and quiet[j]:
                j += 1
            if j - i >= 18:
                runs.append((i, j))
            i = j
        else:
            i += 1
    out, start = [], None
    for k in range(len(runs) - 1):
        a = runs[k][1] if start is None else start
        b, nxt = runs[k + 1][0], runs[k + 2][0] if k + 2 < len(runs) else T
        gap = runs[k + 1][1] - runs[k + 1][0]
        if b - a >= 200 and (gap > 45 or nxt - a > 1000 or b - a > 500):
            if b - a <= 1100:
                out.append((max(0, a - 6), min(T, b + 8)))
            start = None
        elif b - a > 1100:
            start = None
        else:
            start = a
    return out


def main():
    from tune import Listener, clean, edits

    ear = Listener()

    @torch.no_grad()
    def write(ys, beams):
        out = []
        for i in range(0, len(ys), 8):
            f = ear.p([y.astype(np.float32) for y in ys[i : i + 8]], sampling_rate=SR, return_tensors="pt").input_features
            g = ear.m.generate(f.to(ear.dev, torch.float16), language="ar", task="transcribe", num_beams=beams, max_new_tokens=160)
            out += ear.p.batch_decode(g, skip_special_tokens=True)
        return out

    rows, drop = [], 0
    for ep in ("SalamaCast_00", "SalamaCast_02", "Mutanabi_SalamaCast"):
        x, sr = sf.read(A.parent / "salamacast" / f"{ep}.wav", dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        if sr != SR:
            from scipy.signal import resample_poly
            x = resample_poly(x, SR // 100, sr // 100).astype(np.float32)
        c = cuts(x)
        ys = [x[a * 160 : b * 160] for a, b in c]
        for k, ((a, b), y, t1, t2) in enumerate(zip(c, ys, write(ys, 1), write(ys, 4))):
            p, q = clean(t1).replace(" ", ""), clean(t2).replace(" ", "")
            rate = len(q) / ((b - a) / 100)
            if len(q) < 6 or not 4 < rate < 22 or edits(q, p) > 0.12 * len(q) or re.search(r"[a-z\d]", q):
                drop += 1
                continue
            u = f"SALAMA-{ep}-{k:04d}"
            sf.write(A / "clips" / f"{u}.flac", y, SR)
            rows.append({"utt": u, "speaker": SPK, "text": t2.strip(), "held": a * 160 > 0.9 * len(x), "sec": (b - a) / 100})
        print(ep, "clips", len(c), "kept so far", len(rows), "dropped", drop, flush=True)
    with ProcessPoolExecutor(4) as ex:
        ok = {u: r for u, r in zip([r["utt"] for r in rows], ex.map(one, [r["utt"] for r in rows], chunksize=8)) if r}
    rows = [r for r in rows if r["utt"] in ok]
    json.dump(rows, open(A / "salama.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("minutes to train on %.1f, held out %.1f" % tuple(sum(r["sec"] for r in rows if r["held"] == h) / 60 for h in (False, True)))
    print("speech over background dB %.1f, median pitch %.0f Hz" % (np.median([v[1] for v in ok.values()]), np.median([v[3] for v in ok.values()])))
    for r in rows[5::len(rows) // 8]:
        print("  ", r["sec"], r["text"][:110])


if __name__ == "__main__":
    main()
