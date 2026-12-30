"""The second shopping round. New sounds that were missing, and better takes for the ones the listener was least sure of (many more candidates; a take is only replaced by a clearly truer one).
python more.py list | get | choose"""
import csv
import json
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

import choose
from choose import BOX, LONG, SR, Clap, clean, dirt, pieces, trim
from fetch import O, URL, catalogue, pick
from wish import WISH

NEW = [q.split(" | ") for q in """
page turn | hit | Writing,Crumpling_and_crinkling | +page turn book flip magazine | turning a page of a book | تقليب صفحة,ورق كتاب
book close | hit | Thump_and_thud,Slam | +book clos shut drop | a heavy book being closed | قفل كتاب
plastic bag | hit | Crumpling_and_crinkling | +plastic bag rustl | rustling a plastic bag | كيس بلاستيك
broom sweeping | bed | Domestic_sounds_and_home_sounds,Scratching_(performance_technique) | +sweep broom floor | sweeping the floor with a broom | كنس,مقشة
chair creak | hit | Squeak,Creak,Domestic_sounds_and_home_sounds | +chair squeak creak wood | an old wooden chair creaking | كرسي بيزيّق
chair drag | hit | Domestic_sounds_and_home_sounds,Squeak | +chair drag scrap floor mov | a chair dragged across the floor | جر كرسي
bed creak | hit | Squeak,Creak | +bed squeak spring creak mattress | an old bed squeaking | سرير بيزيّق
knife chop | hit | Chopping_(food) | chop knife cut vegetable board | chopping vegetables on a wooden board | تقطيع خضار,سكينة
egg crack | hit | Crack,Domestic_sounds_and_home_sounds | +egg crack break shell | cracking an egg | كسر بيضة
bottle open | hit | Domestic_sounds_and_home_sounds,Burst_and_pop | +bottle open cork cap pop | opening a bottle with a pop | فتح ازازة
ice glass | hit | Glass,Chink_and_clink | +ice glass cube | ice cubes dropping into a glass | تلج في كباية
blender | bed | Domestic_sounds_and_home_sounds,Mechanical_fan,Mechanisms,Engine | +blender mixer kitchen | an electric kitchen blender running | خلاط
washing machine | bed | Domestic_sounds_and_home_sounds,Mechanisms | +washing machine laundry | a washing machine running | غسالة
shower | bed | Water,Water_tap_and_faucet | +shower water bath | a shower running in a bathroom | دش
hair dryer | bed | Domestic_sounds_and_home_sounds,Mechanical_fan | +dryer hair blow | a hair dryer running | سشوار
teeth brushing | bed | Domestic_sounds_and_home_sounds | +brush teeth tooth | someone brushing teeth | غسيل سنان
snoring man | hit | Human_voice,Respiratory_sounds | +snor sleep | a man snoring loudly in his sleep | شخير
kissing | hit | Human_voice,Human_group_actions,Respiratory_sounds | +kiss smack lips | a loud kiss | بوسة
crowd boo | hit | Crowd,Shout | +boo crowd | a crowd booing | الناس بتستهجن
crowd shock | hit | Crowd,Gasp | crowd gasp shock surpris audience | a crowd gasping in shock | الناس اتخضت
shouting crowd | bed | Shout,Crowd | crowd protest shout chant demonstration | an angry crowd shouting | مظاهرة,ناس بتزعق
footsteps run stairs | hit | Run,Walk_and_footsteps | +run stairs steps | running up the stairs | جري على السلم
footsteps water | hit | Walk_and_footsteps,Splash_and_splatter | +water step walk puddle | walking through water | مشي في مية
footsteps metal | hit | Walk_and_footsteps | +metal step walk | footsteps on a metal floor | مشي على حديد
door bang many | hit | Knock,Thump_and_thud | bang door knock loud fist | banging hard on a door with a fist | تخبيط جامد على الباب
elevator | hit | Mechanisms,Bell,Sliding_door | +elevator lift ding | an elevator arriving with a ding | اسانسير
buzzer wrong | hit | Buzz,Alarm | buzzer wrong error game | a wrong answer buzzer | إجابة غلط
correct ding | hit | Bell,Chime,Ding | ding correct right notif success | a bright correct answer ding | إجابة صح
notification | hit | Bell,Chime,Telephone,Ringtone | +notif message alert phone | a short phone notification sound | إشعار,رسالة
siren alarm big | bed | Siren,Alarm | alarm siren evacuat air raid warning | a loud emergency alarm siren | صفارة إنذار
school bell | hit | Bell,Alarm | +school bell ring | a school bell ringing | جرس المدرسة
donkey | hit | Domestic_animals_and_pets,Livestock_and_farm_animals_and_working_animals,Animal | +donkey bray | a donkey braying | حمار
turkey bird | hit | Livestock_and_farm_animals_and_working_animals,Fowl | +turkey gobbl | a turkey gobbling | ديك رومي
mosquito | hit | Insect,Buzz | +mosquito | a mosquito buzzing | ناموسة
bees | bed | Insect,Buzz | +bee hive buzz | a swarm of bees buzzing | نحل
snake | hit | Hiss,Animal,Rattle | +snake hiss rattl | a snake hissing | تعبان
elephant | hit | Wild_animals,Animal | +elephant trumpet | an elephant trumpeting | فيل
monkey | hit | Wild_animals,Animal | +monkey chimp ape | a monkey screaming | قرد
eagle | hit | Bird,Wild_animals,Bird_vocalization_and_bird_call_and_bird_song | eagle hawk falcon scream | an eagle screaming | نسر,صقر
bat wings | hit | Bird,Wild_animals | +wing flap | birds flapping their wings | جناحات
digging | hit | Domestic_sounds_and_home_sounds,Tools | +dig shovel dirt sand spade | digging in the ground with a shovel | حفر,جاروف
rocks fall | hit | Crushing,Rattle,Thump_and_thud | +rock fall stone slide avalanche rubble | rocks falling down a hill | حجارة بتقع
lava bubbling | bed | Boiling,Bubbles,Liquid | bubbl boil mud lava thick | thick mud bubbling slowly | فقاقيع تقيلة
electric spark | hit | Buzz,Crackle | +electr spark zap shock arc | electric sparks zapping | كهربا,ماس
glass scrape | hit | Squeak,Scratching_(performance_technique) | scrap scratch squeal chalk nail | fingernails scraping on a blackboard | خربشة,ضوافر على سبورة
rope | hit | Creak,Squeak | +rope creak tight | a rope creaking under tension | حبل بيشد
flag wind | bed | Wind | +flag flap wind sail | a flag flapping in the wind | علم بيرفرف
tent zipper | hit | Zipper_(clothing) | +zip tent bag | a long zipper opening | سوستة شنطة
tractor | bed | Engine,Motor_vehicle_(road) | +tractor diesel | a tractor engine running | جرار
tuk tuk | bed | Engine,Motorcycle,Motor_vehicle_(road) | moped scooter tuk rickshaw two-stroke small | a small two-stroke rickshaw engine | توك توك,موتوسيكل صغير
ship horn | hit | Boat_and_Water_vehicle,Vehicle_horn_and_car_horn_and_honking | +horn ship boat fog | a ship horn | صفارة مركب
rocket | hit | Vehicle,Explosion,Whoosh_and_swoosh_and_swish,Hiss | +rocket launch missile | a rocket launching | صاروخ
drone | bed | Aircraft,Engine,Buzz | +drone quadcopter | a small drone flying | درون
oud | hit | Plucked_string_instrument,Musical_instrument,Guitar | oud arab lute middle | an oud playing an Arabic phrase | عود
flute sad | hit | Wind_instrument_and_woodwind_instrument,Musical_instrument | flute ney melody sad | a sad flute melody | ناي,فلوت
violin | hit | Bowed_string_instrument | violin melody sad solo | a sad solo violin | كمان,كمنجة
bass drum | hit | Bass_drum,Drum | +bass drum hit deep big | one deep bass drum hit | طبلة كبيرة,دقة
music box | hit | Musical_instrument,Chime | +music +box | an old music box playing | صندوق موسيقى
""".strip().split("\n")]
LONG.update({"plastic bag": 3, "chair creak": 2.5, "chair drag": 2.5, "bed creak": 2.5, "ice glass": 2.5, "snoring man": 6, "crowd boo": 6, "crowd shock": 4, "footsteps run stairs": 4, "footsteps water": 4, "footsteps metal": 4, "door bang many": 3, "elevator": 5, "school bell": 5,
             "donkey": 6, "turkey bird": 3, "mosquito": 5, "snake": 4, "elephant": 4, "monkey": 4, "eagle": 4, "bat wings": 3, "digging": 4, "rocks fall": 5, "electric spark": 2.5, "glass scrape": 3, "rope": 3, "tent zipper": 2.5, "ship horn": 6, "rocket": 7, "oud": 8, "flute sad": 8, "violin": 8, "music box": 8, "notification": 2.5})
OLD = {w[0]: w for w in WISH}


def weak(idx):
    return [k for k, v in idx.items() if k in OLD and v.get("sure") is not None and (v["rank"] >= 4 or v["sure"] < .32)]


def plan(k=14):
    idx = json.loads((BOX / "index.json").read_text(encoding="utf-8"))
    Q = catalogue()
    W = [w for w in NEW if w[0] not in idx or idx[w[0]].get("round") == 2] + [OLD[n] for n in weak(idx)]
    return idx, Q, W, {w[0]: pick(Q, w, k) for w in W}


def main(what):
    idx, Q, W, P = plan()
    need = sorted({i for p in P.values() for i in p})
    todo = [i for i in need if not (O / f"wav/{i}.wav").exists()]
    print("weak:", ", ".join("%s %.2f/%d" % (n, idx[n]["sure"], idx[n]["rank"]) for n in weak(idx)))
    print("nothing in the shop for:", [n for n, p in P.items() if not p])
    print(len(W), "wishes,", len(need), "clips,", len(todo), "to get", flush=True)
    if what == "get":
        (O / "list2.txt").write_text("\n".join(f'url = "{URL}/{Q[i]["set"]}/{i}.wav"\noutput = "{(O / "wav" / (i + ".wav")).as_posix()}"' for i in todo), encoding="utf-8")
        r = subprocess.run(["curl.exe", "-sSfL", "--retry", "4", "--retry-delay", "5", "-Z", "--parallel-max", "4", "-K", str(O / "list2.txt")])
        print("done", r.returncode, "missing", sum(not (O / f"wav/{i}.wav").exists() for i in todo))
    if what != "choose":
        return
    C = Clap()
    ALL = WISH + [w for w in NEW if w[0] not in OLD]
    T, no = C.words([w[4] for w in ALL]), {w[0]: i for i, w in enumerate(ALL)}
    size = 0
    for w in W:
        name, kind = w[0], w[1]
        Z = []
        for i in P[name]:
            f = O / f"wav/{i}.wav"
            if not f.exists():
                continue
            y, sr = sf.read(f, always_2d=True)
            y = y[: sr * 60].mean(1)
            if sr != SR or len(y) < .08 * SR or np.abs(y).max() < .004:
                continue
            y = sosfiltfilt(butter(2, 30 if kind == "bed" or name in ("rocks fall", "rocket", "bass drum") else 45, "high", fs=SR, output="sos"), y)
            for a, b in pieces(name, kind, y):
                x = y[int(a * SR): int(b * SR)]
                if len(x) > .05 * SR and np.abs(x).max() > .003:
                    Z.append((i, a, b, x, dirt(x, y, a, b)))
        if not Z:
            print("   nothing for", name); continue
        S = np.concatenate([C.sounds([np.pad(p[3], int(.15 * SR)) / np.abs(p[3]).max() * .8 for p in Z[j:j + 24]]) for j in range(0, len(Z), 24)]) @ T.T
        mine = S[:, no[name]]
        rank = (S > mine[:, None]).sum(1)
        score = mine - .012 * np.minimum(rank, 8) - np.array([p[4][0] for p in Z])
        order, take, per = np.argsort(-score), [], {}
        b0, o0 = idx.get(name), order[0]
        if b0 and b0.get("sure") is not None and mine[o0] - .012 * min(rank[o0], 8) < b0["sure"] - .012 * min(b0["rank"], 8) + .03:
            print("%-20s the old one stays (%.2f/%d, best new %.2f/%d)" % (name, b0["sure"], b0["rank"], mine[o0], rank[o0])); continue
        if not b0 and (mine[o0] < .30 or rank[o0] > 6):
            print("%-20s not true enough: %.2f rank %d %s" % (name, mine[o0], rank[o0], Q[Z[o0][0]]["title"][:40])); continue
        most = 2 if kind == "bed" else 3 if LONG.get(name, 1.4) > 2.4 else 6
        for o in order:
            i = Z[o][0]
            if score[o] < score[o0] - .11 or len(take) >= most or per.get(i, 0) >= (1 if kind == "bed" else 3):
                continue
            per[i] = per.get(i, 0) + 1
            take.append(o)
        cuts = []
        for o in take:
            i, a, b, x, (_, snr, *_) = Z[o]
            if snr < 42 and kind == "hit":
                x = clean(sf.read(O / f"wav/{i}.wav", always_2d=True)[0][: SR * 60].mean(1), .7)[int(a * SR): int(b * SR)]
            cuts.append(trim(x, kind))
        cuts = [x * .12 / np.sqrt((x ** 2).mean()) for x in cuts] if kind == "bed" else [x / np.abs(x).max() * .9 for x in cuts]
        cuts = [x * min(1, .97 / np.abs(x).max()) for x in cuts]
        pos, parts, at = [], [np.zeros(2048)], 2048
        for x in cuts:
            pos.append((at, len(x)))
            parts += [np.clip(x, -.98, .98), np.zeros(2048)]
            at += len(x) + 2048
        f = "w_" + name.replace(" ", "_") + ".ogg"
        z = np.concatenate(parts).astype(np.float32)
        with sf.SoundFile(BOX / f, "w", SR, 1, format="OGG", subtype="VORBIS", compression_level=.7) as o_:
            for i in range(0, len(z), 8192):
                o_.write(z[i: i + 8192])
        size += (BOX / f).stat().st_size
        ids = list(dict.fromkeys(Z[o][0] for o in take))
        idx[name] = dict(kind=kind, file=f, cuts=pos, ar=w[5].split(",") if len(w) > 5 else [], like=w[4], sure=round(float(mine[o0]), 3), rank=int(rank[o0]), round=2,
                         by=[dict(title=Q[i]["title"], page=f"https://freesound.org/s/{i}/", licence="CC0", by=Q[i]["by"]) for i in ids])
        print("%-20s %s %d of %2d  like %.2f/%d%s  snr %2.0f  %.1fs  %s" % (name, kind, len(take), len(Z), mine[o0], rank[o0], " (was %.2f/%d)" % (b0["sure"], b0["rank"]) if b0 else "", Z[o0][4][1], sum(map(len, cuts)) / SR, " / ".join(Q[i]["title"][:30] for i in ids)), flush=True)
    (BOX / "index.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    print(len(idx), "seeds now;", round(size / 1e6, 1), "MB written")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "list")
