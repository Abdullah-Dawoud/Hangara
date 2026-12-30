"""Who is speaking. A person is a handful of numbers, so there is no list to choose from: any person can be described.

    born("karim")                                        somebody we already know
    born({"name": "عم حسين", "sex": "m", "age": 66})      a stranger: what is not said is drawn from his name, always the same
    born({"like": "nour", "nose": 0.7, "pace": 1.2})     somebody we know, changed
"""
import hashlib

import numpy as np

# what may be said about a person, its limits, and what it does (this text is also what an AI reads)
KNOBS = {
    "sex": "m or f", "age": "4..95", "hz": "usual pitch 45..520", "throat": "back cavity .68 giant .. 1.5 tiny", "mouth": "front cavity .68..1.5",
    "press": "folds -1 soft .. 1 hard", "air": "breathy -.3..1", "rough": "hoarse 0..1", "creak": "0..1", "nose": "nasal 0..1", "ring": "carrying -6..8", "dark": "-1 bright .. 1 dark",
    "chest": "-4..6", "teeth": "s colour .8..1.25", "clear": "lazy .75 .. crisp 1.3", "waver": "old shake 0..0.6", "pace": "slow .7 .. fast 1.5", "swing": "melody flat .4 .. wide 1.8", "pause": ".3..2.5",
    "face": "weights of 5 mouths", "way": "whose rhythm 1..5, 0 plain",
    "voice": "human timbres to mix, like af_heart or {af_heart: .6, bf_emma: .4}",
    "manner": "attitude, how he moves through a sentence: plain calm cocky lively wise grandma child boss shy gossip soldier seller lazy nervous posh villain clown storyteller tough, a mix {villain:.6, posh:.4}, or numbers rush drag lean bounce start ends hold open gap",
    "own": "how marked his private colour is 0..2", "growl": "beast 0..1", "whisper": "0..1"}
LIMIT = dict(age=(4, 95), hz=(45, 520), throat=(0.68, 1.5), mouth=(0.68, 1.5), press=(-1, 1), air=(-0.3, 1), rough=(0, 1), creak=(0, 1), nose=(0, 1), own=(0, 2), growl=(0, 1), ring=(-6, 8), dark=(-1, 1), chest=(-4, 6), teeth=(0.8, 1.25),
             clear=(0.75, 1.3), waver=(0, 0.6), pace=(0.7, 1.5), swing=(0.4, 1.8), pause=(0.3, 2.5), whisper=(0, 1))

KNOWN = {
    "ziad": dict(sex="m", age=22, hz=152, throat=1.05, mouth=1.08, press=0.45, air=-0.1, ring=3.5, dark=-0.25, clear=1.1, teeth=1.05, pace=1.08, swing=1.15, pause=0.55, face=[0, 0, 1.3, 0, 0], way=1),
    "karim": dict(sex="m", age=38, hz=95, throat=0.9, mouth=0.96, press=-0.1, air=0.05, creak=0.22, dark=0.2, chest=2.5, clear=0.95, teeth=0.95, pace=0.92, swing=0.8, pause=1.2, face=[0, 0, 0, 0, 1.5], way=3),
    "nour": dict(sex="f", age=25, hz=222, throat=1.0, mouth=1.04, press=-0.15, air=0.12, clear=1.05, pace=1.02, swing=1.05, pause=0.75, face=[0, 1.2, 0, 0, 0], way=2),
    "hakim": dict(sex="m", age=55, hz=108, throat=0.92, mouth=0.94, press=0.3, ring=5, chest=2, clear=1.15, teeth=0.97, rough=0.12, pace=0.92, swing=1.05, pause=1.4, face=[0, 1.4, 0, 0, 0], way=4),
    "teta": dict(sex="f", age=74, hz=174, throat=0.94, mouth=0.95, press=0.1, air=0.25, rough=0.28, nose=0.25, dark=0.1, waver=0.25, teeth=0.94, clear=0.95, pace=0.9, swing=0.95, pause=1.25, face=[0, 0, 0, 0, 1.4], way=5),
    "tota": dict(sex="f", age=6, hz=280, throat=1.11, mouth=1.13, press=0.1, air=-0.1, teeth=1.1, clear=1.12, pace=0.98, swing=1.15, pause=0.7, face=[0.8, 0, 0, 0, 0], way=1),
}
_seen = {}


def _draw(key, sex, age):
    """A stranger. Pitch, both cavities, folds, nose, face and rhythm vary independently, the way they do in a crowd."""
    r = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:12], 16))
    sex = sex or ("m" if r.random() < 0.5 else "f")
    age = age if age is not None else float(r.choice([r.uniform(18, 30), r.uniform(30, 50), r.uniform(50, 75)]))
    kid = np.clip((15 - age) / 9, 0, 1)
    old = np.clip((age - 55) / 30, 0, 1.2)
    n = lambda s: float(np.clip(r.normal(0, s), -2.2 * s, 2.2 * s))
    big = n(0.05)
    g = dict(sex=sex, age=age, throat=1 + big + n(0.045), mouth=1 + big + n(0.05), own=float(r.uniform(0.75, 1.25)), press=n(0.5), air=n(0.16) + 0.05, rough=max(0, n(0.16)), creak=max(0, n(0.15)), nose=max(0, n(0.3)), ring=n(2.8), dark=n(0.38),
             chest=n(1.6), teeth=1 + n(0.07), clear=1 + n(0.1), waver=0.0, pace=float(np.exp(n(0.13))), swing=float(np.exp(n(0.24))), pause=float(np.exp(n(0.35))), way=int(r.integers(1, 6)))
    w = r.dirichlet(np.ones(5) * 0.45)
    g["face"] = [float(x) for x in w * r.uniform(1.0, 1.7)]
    g["hz"] = (112 if sex == "m" else 208) * 2 ** (n(3.0 if sex == "m" else 2.4) / 12)
    if kid > 0:
        g["hz"] = g["hz"] ** (1 - kid) * (300 * 2 ** (n(1.6) / 12)) ** kid
        g["throat"] += 0.2 * kid; g["mouth"] += 0.2 * kid; g["creak"] = 0; g["chest"] *= 1 - kid; g["teeth"] += 0.08 * kid; g["press"] *= 0.5
    if old > 0:
        g["hz"] *= 2 ** ((1.5 if sex == "m" else -2.2) * old / 12)
        g["rough"] += 0.22 * old; g["air"] += 0.15 * old; g["waver"] = 0.2 * old; g["pace"] *= 1 - 0.13 * old; g["teeth"] -= 0.05 * old
    return g


def born(who):
    """-> every number of this person. Unknown words are refused in plain language."""
    key = who if isinstance(who, str) else repr(sorted(who.items(), key=str))
    if key in _seen:
        return _seen[key]
    if isinstance(who, str):
        g = dict(KNOWN[who]) if who in KNOWN else _draw(who, None, None)
        g["name"] = who
    else:
        bad = set(who) - set(KNOBS) - {"like", "name"}
        if bad:
            raise ValueError(f"unknown voice knob {', '.join(bad)}; use {', '.join(KNOBS)}")
        base = who.get("like")
        if base:
            g = dict(born(base))
        else:
            g = _draw(str(who.get("name", "someone")), who.get("sex"), who.get("age"))
        g.update({k: v for k, v in who.items() if k != "like"})
        g.setdefault("name", str(base or "someone"))
    for k, (a, b) in LIMIT.items():
        if k in g:
            g[k] = float(np.clip(float(g[k]), a, b))
    g["reader"] = "f" if g["sex"] == "f" or g["age"] < 13 else "m"
    if g["sex"] == "m" and g["age"] < 13:
        g["press"] = g.get("press", 0) + 0.1
    f = list(g.get("face") or [0] * 5)
    g["face"] = (f + [0] * 5)[:5]
    g.setdefault("own", 0.6); g["seal"] = int(hashlib.md5(str(g["name"]).encode()).hexdigest()[:7], 16)
    g.setdefault("way", 0); g.setdefault("waver", 0.0)
    _seen[key] = g
    return g


def is_woman(who):
    return born(who)["sex"] == "f"
