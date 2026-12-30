"""Turn the free recordings into the small box of moments nature.py plays with: cut, cleaned of their room noise, packed.
python seeds.py [sheet folder]    -> data/nature/*.ogg + index.json (with the licence of every source)"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d as smooth, minimum_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft

from masri import ROOT
from unpack import D, SR, load, names

BOX = ROOT / "data" / "nature"
# name: kind, how strong it naturally is, [(recording, "auto" or [(from, to), ...] seconds, options)]
#   options: hp high-pass Hz, top how many of the best, clean 0..1.5, long max seconds, gap min seconds between events
PLAN = {
    "knock": ("hit", [("Knocking_on_wood_or_door", "auto", dict(top=6, long=0.7)), ("Knock_on_door", "auto", dict(top=3, long=0.5, hp=60))]),
    "thud": ("hit", [("Dull_thud", [(0, 0.42)], {})]),
    "wood": ("hit", [("Wood_and_cutlery", [(0.5, 0.93)], {}), ("Clonk_debris_falling_off_table", [(0.55, 1.08)], {})]),
    "slam": ("hit", [("Closing_an_old_door", [(3.86, 4.7)], dict(hp=40, clean=1.2)), ("Squeaky_door", [(6.9, 8.0)], dict(hp=30)), ("Garage_door_closing", [(5.25, 6.6)], dict(hp=30))]),
    "latch": ("hit", [("Springlocked_cellar_door", "auto", dict(top=7, long=0.7, hp=60)), ("Door_handle_creaking", [(0.08, 0.34), (0.34, 0.6)], dict(hp=60)), ("Closing_an_old_door", [(1.1, 1.27), (1.27, 1.6), (1.6, 1.95)], dict(hp=150, clean=1.2))]),
    "hinge": ("hit", [("Squeaky_door", [(4.6, 7.0), (0.9, 3.8)], dict(hp=150)), ("Squeaky_door_hinge", [(1.9, 5.6)], dict(hp=150)), ("Door_handle_creaking", [(0.36, 1.35), (1.6, 3.0)], dict(hp=120))]),
    "creak": ("hit", [("Creaky_wooden_casket", [(0, 1.38)], dict(hp=80)), ("Metal_cabinet_door_jarring", [(0.4, 3.9), (4.6, 9.0), (10.3, 12.3)], dict(hp=60))]),
    "metal": ("hit", [("Hitting_a_wire_cage", "auto", dict(top=5, long=1.6, hp=60))]),
    "clang": ("hit", [("Hitting_wooden_pole", "auto", dict(top=8, long=0.7))]),
    "ting": ("hit", [("Ting", [(0.3, 5.0)], {})]),
    "gate": ("hit", [("Garage_door_closing", [(2.4, 5.2)], dict(hp=60)), ("Elevator_door_closing", [(0.4, 3.0)], dict(hp=60))]),
    "coin": ("hit", [("Coins_dropped_in_metallic_moneybox", "auto", dict(top=8, long=0.9, hp=350)), ("Coins_dropped_on_wooden_floor", "auto", dict(top=6, long=0.9, hp=350))]),
    "coins": ("bed", [("Shaking_coins_in_palm", [(0.1, 3.5)], dict(hp=400))]),
    "cutlery": ("hit", [("Cutlery_on_table", "auto", dict(top=6, long=0.7, hp=150)), ("Wood_and_cutlery", [(0.93, 1.16), (1.16, 2.1)], dict(hp=150))]),
    "debris": ("hit", [("Clonk_debris_falling_off_table", [(0.0, 0.5), (1.08, 1.38), (1.38, 2.04), (2.04, 3.0)], dict(hp=60))]),
    "blast": ("hit", [("Explosion_10", [(0.05, 2.0)], {})]),
    "boom": ("hit", [("Explosion-LS100155", [(0.56, 1.6)], dict(hp=25)), ("Explosions-LS100150", [(3.6, 5.2)], dict(hp=25)), ("Explosions-LS100152", [(3.33, 7.1)], dict(hp=25)), ("Explosions-LS100155", [(4.08, 9.8)], dict(hp=25))]),
    "shot": ("hit", [("Gunshots_8", "auto", dict(top=8, long=0.8))]),
    "thunder": ("hit", [("Rain_and_thunder", [(3.6, 12.5)], dict(clean=1.0)), ("Thunder_and_rain_on_a_v", [(4.3, 14.0)], dict(clean=1.1)), ("Rain_thunder_steps", [(17.4, 27.0)], dict(clean=1.1))]),
    "rain": ("bed", [("Rain_on_a_veranda_and_t", [(6, 11.5), (24, 29)], dict(hp=90, clean=0))]),
    "drizzle": ("bed", [("Rain_1_", [(5, 16)], dict(hp=120, clean=0))]),
    "fire": ("bed", [("Fire_Crackle", [(1, 14)], dict(hp=60, clean=0.9))]),
    "burning": ("bed", [("Dry_grass_burning_in_open_fireplace", [(8, 16)], dict(hp=150, clean=0))]),
    "wind": ("bed", [("Howling_wind", "steady", dict(secs=12))]),
    "beach": ("bed", [("On_a_pebble_beach", "steady", dict(secs=14, hp=40))]),
    "river": ("bed", [("Shallow_small_river_with_stony_riverbed", "steady", dict(secs=8, hp=80))]),
    "splash": ("hit", [("Bathtub_water_splashes", "auto", dict(top=7, long=1.3, hp=60, gap=0.8))]),
    "pour": ("bed", [("Pouring_water_in_mug_in_sink", "steady", dict(secs=6, hp=80)), ("Boiling_water_being_poured_into_a_mug_for_tea", [(3.2, 6.6)], dict(hp=80))]),
    "bubbles": ("bed", [("Water_bubbles_chortling", "steady", dict(secs=7, hp=60))]),
    "drip": ("hit", [("Drip_coffee_maker_dripping", "auto", dict(top=6, long=0.5, hp=100, gap=0.4))]),
    "fry": ("bed", [("Frying_fries_going_in_and_out_of_oil", [(5.9, 14)], dict(hp=120))]),
    "gravel": ("hit", [("Walking-on-gravel-38827", "steps", dict(top=8, long=0.65, hp=70))]),
    "leaves": ("hit", [("Forest_track_3", "steps", dict(top=7, long=0.7, hp=90))]),
    "steps": ("bed", [("Church_people_walking_steps_with_reverb", [(3, 13)], dict(hp=50, clean=0.8))]),
    "horn": ("hit", [("Car_Horn", [(0.5, 1.15), (1.89, 2.6)], dict(hp=200))]),
    "engine": ("bed", [("1997AccordSE_enginestart", [(3.4, 7.8)], dict(hp=25, clean=0))]),
    "ignition": ("hit", [("1997AccordSE_enginestart", [(0.05, 3.2)], dict(hp=30, clean=0))]),
    "road": ("bed", [("Car_on_cobblestone", [(1.6, 7.9)], dict(hp=40, clean=0))]),
    "carpass": ("hit", [("Cars_passing_over_bridge", "passes", dict(top=3, long=9, hp=35))]),
    "motorbike": ("hit", [("Motorbike_1", "whole", dict(long=9, hp=35)), ("Motorbike_2", "whole", dict(long=9, hp=35)), ("Motorbike_3", "whole", dict(long=9, hp=35))]),
    "helicopter": ("bed", [("Helicopter_over_a_lake", [(9, 18)], dict(hp=25, clean=0))]),
    "applause": ("bed", [("277021_sandermotions_applause-2", [(0.9, 5.4)], dict(hp=120, clean=0))]),
    "clap": ("hit", [("Clapping_hurray", "auto", dict(top=10, long=0.12, hp=200, till=5.5))]),
    "cat": ("hit", [("Meow_of_a_Siamese_cat_-_freemaster2", "whole", dict(long=3, hp=150)), ("Meow_of_a_pleading_cat", "auto", dict(top=2, long=1.6, hp=150, gap=0.6))]),
    "purr": ("bed", [("Purring_cat", "steady", dict(secs=6, hp=25))]),
    "rooster": ("hit", [("Medium_rooster_crowing", "whole", dict(long=3.5, hp=200)), ("Small_rooster_crowing", "whole", dict(long=3.5, hp=200))]),
    "goats": ("bed", [("Herd_of_goats_bleating", "steady", dict(secs=9, hp=120))]),
    "sheep": ("hit", [("Sheep_bleating", "auto", dict(top=4, long=2, hp=120, gap=0.6))]),
    "gallop": ("bed", [("Six_Horses_Galloping_By", "steady", dict(secs=6, hp=40))]),
    "lion": ("hit", [("Lion_raring-sound1TamilNadu178", "auto", dict(top=3, long=3.5, hp=40, gap=1.2))]),
    "growl": ("hit", [("Monster_growls", "auto", dict(top=4, long=3, hp=35, gap=0.8))]),
    "key": ("hit", [("Typing_-_Model_M_1986", "auto", dict(top=12, long=0.16, hp=150, gap=0.09))]),
    "tick": ("hit", [("Clock_ticking", "auto", dict(top=6, long=0.35, hp=120))]),
    "firework": ("hit", [("Fireworks_piece", "auto", dict(top=6, long=1.6, hp=40, gap=0.7))]),
    "paper": ("hit", [("Book_paper_pages_assorted", "auto", dict(top=9, long=0.9, hp=150, gap=0.5))]),
    "saw": ("bed", [("Sawing_or_winding_something", "steady", dict(secs=5, hp=80))]),
    "siren": ("hit", [("Motorsirene_-_Feuerwehralarm", "whole", dict(long=11, hp=120))]),
    "whoomp": ("hit", [("Cartoon_Punch_Slowed", [(0.8, 1.75)], {})]),
    "cheer": ("hit", [("Clapping_hurray", [(5.9, 8.0), (10.2, 11.4)], dict(hp=150, clean=0))]),
}


def env(y, k=441):
    n = len(y) // k
    return 20 * np.log10(np.sqrt((y[: n * k].reshape(n, k) ** 2).mean(1)) + 1e-6)


def events(y, long=1.0, gap=0.12, rise=8, **_):
    d = env(y)
    fl = np.percentile(d, 8)
    top = np.percentile(d, 99.5)
    on = [j for j in range(3, len(d) - 3) if d[j] - d[max(0, j - 6): j - 1].max() > rise and d[j: j + 3].max() > max(fl + 12, top - 28)]
    on = [j for i, j in enumerate(on) if i == 0 or j - on[i - 1] > gap * 100]
    out = []
    for i, j in enumerate(on):
        stop = on[i + 1] - 2 if i + 1 < len(on) else len(d)
        stop = min(stop, j + int(long * 100))
        p = d[j: j + 6].max()
        s = smooth(d, 1.5)
        e = next((q for q in range(j + 5, stop) if s[q] < max(p - 48, fl + 3)), stop)
        if e - j > 5:
            out.append((max(0, j / 100 - 0.012), e / 100, p))
    return out


def steps(y, long=0.6, **_):
    """Soft events with no sharp start: the hills of the loudness."""
    from scipy.signal import find_peaks
    s = smooth(env(y), 5)
    p, _ = find_peaks(s, distance=28, prominence=2.5)
    v = lambda a, b: a + int(np.argmin(s[a:b])) if b > a else a
    out = []
    for i, j in enumerate(p):
        a = v(p[i - 1] if i else max(0, j - 40), j)
        b = v(j, p[i + 1] if i + 1 < len(p) else min(len(s), j + 60))
        out.append((max(a, j - int(long * 45)) / 100, min(b, j + int(long * 60)) / 100, s[j]))
    return out


def steady(y, secs):
    """The stretch with no accident in it: even loudness, no knocks."""
    d = env(y)
    n = int(secs * 100)
    if len(d) <= n + 20:
        return [(0.05, len(d) / 100 - 0.05, 0)]
    best = min(range(5, len(d) - n - 5, 25), key=lambda a: d[a: a + n].std() + 0.4 * (d[a: a + n].max() - np.percentile(d[a: a + n], 90)) + 0.15 * (np.percentile(d, 95) - np.median(d[a: a + n])))
    return [(best / 100, (best + n) / 100, 0)]


def clean(y, k):
    """Take away the hiss and hum of the room where it was recorded, gently, never below a natural floor."""
    if not k:
        return y
    _, _, Z = stft(y, SR, nperseg=2048, noverlap=1536)
    P = np.abs(Z) ** 2
    e = P.sum(0)
    q = np.argsort(e)[max(1, len(e) // 200): max(6, len(e) // 12)]
    N = smooth(np.median(P[:, q], 1) / 0.69, 2)[:, None]
    g = np.clip(1 - 1.6 * k * N / (smooth(smooth(P, 1.2, axis=1), 1.5, axis=0) + 1e-14), 0.0, 1) ** 0.7
    g = np.maximum(smooth(g, 1.0, axis=1), 0.06)
    return istft(Z * g, SR, nperseg=2048, noverlap=1536)[1][: len(y)]


def trim(x, kind):
    f = int(0.004 * SR) if kind == "hit" else int(0.05 * SR)
    b = min(len(x) // 3, int(0.09 * SR))
    x = x.copy()
    x[:f] *= np.linspace(0, 1, f)
    x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 1.5
    return x


def build():
    BOX.mkdir(exist_ok=True)
    src = json.loads((D / "sources.json").read_text(encoding="utf-8"))
    stem = {k.rsplit(".", 1)[0]: v for k, v in src.items()}
    have, idx, total = set(names()), {}, 0
    for name, (kind, L) in PLAN.items():
        cuts, credit = [], []
        for f, how, o in L:
            if f not in have:
                print("  waiting for", f); continue
            m = load(f)
            y = m[:, int(np.argmax((m ** 2).sum(0)))].astype(float)   # one microphone, not a blur of two
            if o.get("hp"):
                y = sosfiltfilt(butter(2, o["hp"], "high", fs=SR, output="sos"), y)
            y = y[: int(o["till"] * SR)] if o.get("till") else y
            c = clean(y, o.get("clean", 0.8))
            E = (events(y, **o) if how == "auto" else steps(y, **o) if how == "steps" else steady(y, o["secs"]) if how == "steady" else whole(y, **o) if how == "whole"
                 else passes(y, **o) if how == "passes" else [(a, b, 0) for a, b in how])
            E = sorted(sorted(E, key=lambda q: -q[2])[: o.get("top", 99)])
            for a, b, _ in E:
                x = trim(c[int(a * SR): int(b * SR)], kind)
                if len(x) > 1500 and np.abs(x).max() > 1e-4:
                    cuts.append(x)
            credit.append(stem.get(f, {}))
        if not cuts:
            continue
        rms = [np.sqrt((x ** 2).mean()) for x in cuts]
        if kind == "bed":
            cuts = [x * 0.12 / r for x, r in zip(cuts, rms)]
        else:                                                     # siblings keep half of their differences in strength
            p = [np.abs(x).max() for x in cuts]
            cuts = [x / q * (q / max(p)) ** 0.25 * 0.9 for x, q in zip(cuts, p)]
        gap, pos, parts, at = np.zeros(2048), [], [np.zeros(2048)], 2048
        for x in cuts:
            pos.append((at, len(x)))
            parts += [np.clip(x, -0.98, 0.98), gap]
            at += len(x) + 2048
        f = name + ".ogg"
        z = np.concatenate(parts).astype(np.float32)
        with sf.SoundFile(BOX / f, "w", SR, 1, format="OGG", subtype="VORBIS", compression_level=0.72) as o:
            for i in range(0, len(z), 8192):                      # in small bites: the packer falls over on long ones
                o.write(z[i: i + 8192])
        total += (BOX / f).stat().st_size
        idx[name] = dict(kind=kind, file=f, cuts=pos, by=credit)
        print("%-10s %s %2d moments %5.1fs %6.1f KB  %s" % (name, kind, len(cuts), sum(map(len, cuts)) / SR, (BOX / f).stat().st_size / 1e3, " ".join("%.2f" % (len(x) / SR) for x in cuts)))
    (BOX / "index.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(len(idx), "seeds, %.2f MB" % (total / 1e6))


def whole(y, long=4, **_):
    """The loudest stretch of this length, without the silence around it."""
    d = env(y)
    n = min(int(long * 100), len(d) - 2)
    p = np.convolve(10 ** (d / 10), np.ones(n), "valid")
    a = int(np.argmax(p))
    w = smooth(d[a: a + n], 3)
    on = np.flatnonzero(w > max(w.max() - 30, np.percentile(d, 5) + 6))
    return [(max(0, (a + on[0] - 4) / 100), min((a + on[-1] + 12) / 100, len(y) / SR), 0)]


def passes(y, long=9, **_):
    from scipy.signal import find_peaks
    s = smooth(env(y), 40)
    p, _ = find_peaks(s, distance=500, prominence=6)
    return [(max(0, j / 100 - long / 2), min(len(s) / 100, j / 100 + long / 2), s[j]) for j in p]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
    if len(sys.argv) > 1:
        import nature
        from picture import sheet
        S = nature.seeds()
        Y = [np.concatenate([np.r_[x, np.zeros(3000)] for x in q["cuts"]])[: SR * 25] for q in S.values()]
        print(" | ".join("%d %s" % (i, n) for i, n in enumerate(S)))
        sheet(Y, SR, sys.argv[1], cols=8)
