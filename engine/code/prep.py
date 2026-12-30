"""Decode clips, level them, and measure pitch with WORLD. One .npz per clip."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

ROOT = Path(r"C:\Users\Domain\egy-larynx\data\arzen")
HOP, SR = 160, 16000


def one(u):
    dst = ROOT / "npz" / f"{u}.npz"
    x, sr = sf.read(ROOT / "clips" / f"{u}.flac", dtype="float64")
    assert sr == SR and x.ndim == 1
    x = x - x.mean()
    T = len(x) // HOP
    x = x[: T * HOP]
    fr = np.sqrt((x.reshape(T, HOP) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(fr)
    noise, speech = np.percentile(db, 5), np.percentile(db, 90)
    active = fr[db > speech - 25]
    x = x * (0.06 / np.sqrt((active ** 2).mean()))
    peak = np.abs(x).max()
    if peak > 0.98:
        x = x * 0.98 / peak
    f0, t = pw.harvest(x, SR, f0_floor=65, f0_ceil=500, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, SR)[:T]
    f0 = np.pad(f0, (0, T - len(f0)))
    v = f0 > 0
    if v.sum() < 10:
        return None
    lf = np.interp(np.arange(T), np.where(v)[0], np.log(f0[v]))
    np.savez(dst, x=x.astype(np.float32), f0=np.exp(lf).astype(np.float32), v=v)
    return u, float(speech - noise), float(v.mean()), float(np.median(f0[v])), T / 100


if __name__ == "__main__":
    (ROOT / "npz").mkdir(exist_ok=True)
    s = json.load(open(ROOT / "split.json", encoding="utf-8"))
    ids = s["train"] + s["test"]
    with ProcessPoolExecutor(4) as ex:
        res = [r for r in ex.map(one, ids, chunksize=8) if r]
    snr = np.array([r[1] for r in res])
    print("clips ok", len(res), "of", len(ids))
    print("speech minus noise floor, dB: median %.1f, worst 10%% %.1f" % (np.median(snr), np.percentile(snr, 10)))
    print("median pitch Hz %.0f" % np.median([r[3] for r in res]), "voiced share %.2f" % np.mean([r[2] for r in res]))
    print("minutes %.1f" % (sum(r[4] for r in res) / 60))
    ok = {r[0]: r[1] for r in res}
    s["ok"] = ok
    json.dump(s, open(ROOT / "split.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
