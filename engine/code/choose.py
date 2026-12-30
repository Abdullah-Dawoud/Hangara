"""Out of the fetched candidates keep the truest: a listener that understands sound and words (CLAP, Apache-2.0; for building only) hears every piece and
says how much it is what was asked for and nothing else; dirty, clipped or dull recordings lose. The winners join the box data/nature.
python choose.py            -> data/nature/w_*.ogg, index.json"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from masri import ROOT
from seeds import BOX, clean, env, events, steady, trim
from wish import WISH

SR, O = 44100, ROOT / "open/fsd"
LONG = {"door open": 2.5, "door squeak": 4, "sliding door": 3, "phone ring": 6, "toilet flush": 9, "kettle whistle": 5, "pour drink": 5, "stir cup": 4, "eating crunch": 3, "cash register": 2.5, "drill": 4, "rattle chain": 3,
        "explosion big": 6, "gun burst": 3, "thunder crack": 8, "water splash": 3, "crowd cheer": 7, "man laugh": 5, "woman laugh": 5, "child laugh": 5, "evil laugh": 6, "crowd laugh": 6, "baby cry": 7, "woman cry": 7, "snore": 5,
        "breath heavy": 5, "whistle person": 5, "woman scream": 3.5, "man scream": 3.5, "cat angry": 4, "rooster crow": 4, "cow": 4, "sheep baa": 3, "horse neigh": 4, "duck": 3, "pigeon": 4, "crow bird": 3, "owl": 5, "fly": 5, "wolf": 7,
        "lion roar": 5, "monster roar": 5, "car start engine": 5, "car passing": 8, "car revving": 6, "car skid tires": 4, "car crash real": 5, "truck": 8, "bus": 7, "motorcycle": 8, "train pass": 10, "train horn": 6, "metro": 9,
        "airplane": 10, "siren police": 8, "alarm beep": 4, "bell big": 7, "gong": 7, "tabla roll": 6, "tambourine": 4, "drum roll": 4, "cymbal crash": 5, "piano sad": 7, "guitar chord": 5, "harp magic": 5, "trumpet fanfare": 5,
        "swoosh magic": 4, "rocks fall": 5, "alarm clock": 5, "microwave": 5, "phone beep": 3, "glass shatter": 3.5, "plate smash": 3, "paper crumple": 3, "zipper": 2, "spray": 2.5, "tape": 3, "crushing": 3, "doorbell": 4, "keys": 2.5,
        "burp": 2.5, "yawn": 4, "bubbles": 4, "sword swing": 2.5, "clothes rustle": 2.5, "phone vibrate": 3, "ball bounce": 3, "wood crack": 2}


class Clap:
    def __init__(self):
        import torch
        import transformers
        transformers.logging.set_verbosity_error()
        p = str(ROOT / "open/ear-clap")
        self.t, self.m, self.p = torch, transformers.ClapModel.from_pretrained(p).eval(), transformers.AutoProcessor.from_pretrained(p)

    def _v(self, o):
        o = getattr(o, "pooler_output", o)
        return (o / o.norm(dim=-1, keepdim=True)).numpy()

    def words(self, L):
        with self.t.inference_mode():
            return self._v(self.m.get_text_features(**self.p(text=L, return_tensors="pt", padding=True)))

    def sounds(self, L, sr=SR):
        A = [resample_poly(x, 160, 147) if sr == 44100 else x for x in L]
        with self.t.inference_mode():
            return self._v(self.m.get_audio_features(**self.p(audio=A, sampling_rate=48000, return_tensors="pt")))


def pieces(name, kind, y):
    """The moments worth hearing inside a recording: [(from, to)] in seconds."""
    d = env(y)
    if kind == "bed":
        a, b, _ = steady(y, 12)[0]
        return [(a, b)] if b - a > 1.2 else []
    long = LONG.get(name, 1.4)
    E = events(y, long=long, gap=max(.12, .35 * long), rise=7)
    if not E or long > 2.4:                                          # something that swells instead of starting: the loud stretch, whole
        n = min(int(long * 100), len(d) - 2)
        a = int(np.argmax(np.convolve(10 ** (d / 10), np.ones(n), "valid")))
        w = np.convolve(d, np.ones(5) / 5, "same")
        fl = max(w[a: a + n].max() - 34, np.percentile(d, 4) + 5)
        while a > 0 and w[a] > fl and n < 1.35 * long * 100:          # never start in the middle of it
            a -= 1; n += 1
        on = np.flatnonzero(w[a: a + n] > fl)
        if not len(on) or n < 4:
            return [(q[0], q[1]) for q in E[:3]]
        E = [((a + on[0]) / 100 - .03, (a + on[-1]) / 100 + .1, w[a: a + n].max())] + ([e for e in E if e[1] - e[0] > .5 * long][:2])
    return [(max(0, a), min(len(y) / SR, b)) for a, b, _ in sorted(E, key=lambda q: -q[2])[:4]]


def dirt(x, y, a, b):
    """how far the recording is from clean: hiss behind it, clipping, a dull telephone band"""
    p = np.abs(x).max() + 1e-9
    clip = np.mean(np.abs(x) > .985 * p) * 100
    d = env(y)
    snr = env(x).max() - np.percentile(d, 5)
    S = np.abs(np.fft.rfft(x[: 2 ** 18])) ** 2
    f = np.fft.rfftfreq(len(x[: 2 ** 18]), 1 / SR)
    air = 10 * np.log10(S[(f > 6000) & (f < 14000)].sum() / S.sum() + 1e-12)
    return .05 * np.clip((38 - snr) / 38, 0, 1) + .06 * np.clip(clip / .5, 0, 1) + .05 * np.clip((-52 - air) / 25, 0, 1), snr, clip, air


def main():
    J = json.loads((O / "picked.json").read_text(encoding="utf-8"))
    C = Clap()
    T = C.words([w[4] for w in WISH])
    idx = json.loads((BOX / "index.json").read_text(encoding="utf-8"))
    idx = {k: v for k, v in idx.items() if not v["file"].startswith("w_")}
    size, report = 0, []
    for wi, w in enumerate(WISH):
        name, kind = w[0], w[1]
        P = []
        for i in J["pick"][name]:
            f = O / "wav" / f"{i}.wav"
            if not f.exists():
                continue
            try:
                y, sr = sf.read(f, always_2d=True)
            except Exception:
                continue
            y = y[: sr * 60].mean(1)
            if sr != SR or len(y) < .08 * SR or np.abs(y).max() < .004:
                continue
            y = sosfiltfilt(butter(2, 30 if kind == "bed" or "explosion" in name or "thunder" in name else 45, "high", fs=SR, output="sos"), y)
            for a, b in pieces(name, kind, y):
                x = y[int(a * SR): int(b * SR)]
                if len(x) > .05 * SR and np.abs(x).max() > .003:
                    P.append((i, a, b, x, dirt(x, y, a, b)))
        if not P:
            report.append((name, None)); print("   nothing for", name); continue
        V = C.sounds([np.pad(p[3], int(.15 * SR)) / np.abs(p[3]).max() * .8 for p in P])
        S = V @ T.T
        mine = S[:, wi]
        rank = (S > mine[:, None]).sum(1)                             # how many other wishes it resembles more
        score = mine - .012 * np.minimum(rank, 8) - np.array([p[4][0] for p in P])
        order, take, per = np.argsort(-score), [], {}
        most = 2 if kind == "bed" else 3 if LONG.get(name, 1.4) > 2.4 else 6
        for o in order:
            i = P[o][0]
            if score[o] < score[order[0]] - .13 or len(take) >= most or per.get(i, 0) >= (1 if kind == "bed" else 3):
                continue
            per[i] = per.get(i, 0) + 1
            take.append(o)
        cuts = []
        for o in take:
            i, a, b, x, (_, snr, *_) = P[o]
            if snr < 42 and kind == "hit":                            # the room's hiss goes, gently
                y = sf.read(O / "wav" / f"{i}.wav", always_2d=True)[0][: SR * 60].mean(1)
                x = clean(y, .7)[int(a * SR): int(b * SR)]
            cuts.append(trim(x, kind))
        if kind == "bed":
            cuts = [x * .12 / np.sqrt((x ** 2).mean()) for x in cuts]
            cuts = [x * min(1, .97 / np.abs(x).max()) for x in cuts]
        else:
            cuts = [x / np.abs(x).max() * .9 for x in cuts]
        pos, parts, at = [], [np.zeros(2048)], 2048
        for x in cuts:
            pos.append((at, len(x)))
            parts += [np.clip(x, -.98, .98), np.zeros(2048)]
            at += len(x) + 2048
        f = "w_" + name.replace(" ", "_") + ".ogg"
        z = np.concatenate(parts).astype(np.float32)
        with sf.SoundFile(BOX / f, "w", SR, 1, format="OGG", subtype="VORBIS", compression_level=.7) as o:
            for i in range(0, len(z), 8192):
                o.write(z[i: i + 8192])
        size += (BOX / f).stat().st_size
        ids = list(dict.fromkeys(P[o][0] for o in take))
        idx[name] = dict(kind=kind, file=f, cuts=pos, ar=w[5].split(",") if len(w) > 5 else [], like=w[4], sure=round(float(mine[take[0]]), 3), rank=int(rank[take[0]]),
                         by=[dict(title=J["info"][i]["title"], page=f"https://freesound.org/s/{i}/", licence="CC0", by=J["info"][i]["by"]) for i in ids])
        print("%-20s %s %d of %2d  like %.2f rank %2d  snr %2.0f air %3.0f  %4.1fs %5.1f KB  %s" % (name, kind, len(take), len(P), mine[take[0]], rank[take[0]], P[take[0]][4][1], P[take[0]][4][3], sum(map(len, cuts)) / SR,
              (BOX / f).stat().st_size / 1e3, " / ".join(J["info"][i]["title"][:34] for i in ids)), flush=True)
    (BOX / "index.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(len(idx), "seeds; new", round(size / 1e6, 1), "MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
