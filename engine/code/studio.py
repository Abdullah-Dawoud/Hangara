"""One call for an AI: a list of things that are said and things that happen -> one sound file and a timeline for the picture.

    python studio.py script.json out_folder

script = {"items": [
  {"fx": "rain", "at": 0, "dur": 20, "gain": 0.4},
  {"id": "a", "who": "nour", "mood": "happy", "say": "...", "at": 1.5},
  {"who": "karim", "mood": "serious", "say": "...", "at": "+0.4"},          0.4 s after the previous line ends ("-0.3": before it ends)
  {"fx": "engine", "at": "@a+0.5", "dur": 5, "path": [[0,-40,5],[5,40,5]]}  0.5 s after item "a" starts ("@a.end+0.5": after it ends)
  {"who": "nour", "say": "...", "face": "wide eyes, open mouth", "fit": 2.4}  the feeling is read from the face in the picture (words, ARKit numbers or AU codes; wagh.py), and the line lasts as long as the shot
  {"who": "karim", "wav": "any.wav", "mood": "sad"}                         any recorded or generated voice puts this person and feeling on
  {"fx": [{"of": "lion", "size": 4}, {"of": "thunder", "gain": 0.4}]}       a sound nobody has a name for
 ],
 "people": {"gaber": {"sex": "m", "age": 60, "rough": 0.6}}                 anybody, described once, then called by name
 "sounds": {"my door": {"of": "door slam", "size": 2}}}                     a new sound, kept in the engine for ever
Out: mix.wav, voice.wav, effects.wav (same length, so the video engine may mix them itself) and timeline.json:
start, end, syllables, every single sound with its moment (phones, for exact lips) and mouth opening, brow and push (25 a second) of every line, start and end of every effect.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import world
import nature
from born import born, is_woman
from feel import feel
from nutq import called
from world import SR

TALK = {"id", "who", "mood", "say", "at", "to", "gain", "path", "through", "place", "wet", "bend", "pace", "force", "wav", "take", "lang", "human", "face", "fit"}


NAMES = {"text": "say", "voice": "who", "voice_id": "who", "speaker": "who", "speed": "pace", "style": "force", "strength": "force", "emotion": "mood", "seed": "take", "start": "at", "duration": "fit"}


def when(at, prev, book):
    if isinstance(at, (int, float)):
        return float(at)
    m = re.fullmatch(r"@([^.+\-]+)(\.end)?([+-][\d.]+)?", at)
    if m:
        a = book[m[1]]
        return a["end" if m[2] else "start"] + float(m[3] or 0)
    return prev + float(at)


def check(items, people):
    """Say what is wrong in words an AI can act on."""
    for i, q in enumerate(items):
        for a, b in () if "fx" in q else NAMES.items():                                   # the names other speech services use
            if a in q and b not in q:
                q[b] = q.pop(a)
        if q.get("wav"):
            q.setdefault("say", "")
        if ("say" in q) == ("fx" in q):
            return f"item {i}: give either say or fx"
        try:
            if "say" in q:
                if set(q) - TALK:
                    raise ValueError(f"unknown word {', '.join(set(q) - TALK)}; speech words: {' '.join(sorted(TALK))}")
                if not q.get("who"):
                    raise ValueError("who is speaking?")
                if q.get("face") is not None:                        # the picture knows the feeling: the voice follows the face
                    from wagh import face
                    m_, f_ = face(q["face"])
                    q.setdefault("mood", m_), q.setdefault("force", f_)
                person(q["who"], people); feel(q.get("mood", "normal"))
            elif isinstance(q["fx"], str) and q["fx"] in world.names() and q["fx"] not in nature.known() and q["fx"] not in nature.seeds():
                pass
            else:
                nature.check(spec(q))
        except (ValueError, TypeError) as e:
            return f"item {i}: {e}"


def person(who, people):
    if isinstance(who, str) and who in people:
        return {"name": who, **people[who]}
    born(who)
    return who


def spec(q):
    """fx may be a name or a whole description; the other words of the item are laid on top of it."""
    top = {k: v for k, v in q.items() if k not in ("fx", "id", "at", "gain", "seed")}
    f = q["fx"]
    if isinstance(f, dict):
        return {**f, **top}
    return {"of": f, **top} if isinstance(f, str) else ({"layers": f, **top} if top else f)


def gesture(x, sr, k):
    """for the face and the body, 25 a second: brow (-1..1: how high the voice stands in this line) and push (0..1: how much of the body is in it)"""
    from throat import pitch_of
    l, on = pitch_of(np.asarray(x, float), sr)
    n = len(x) // k
    if on.sum() < 10:
        return dict(brow=[0.0] * n, push=[0.0] * n)
    at = np.arange(len(l)) * .005
    c = np.interp((np.arange(n) + .5) / 25, at[on], 12 * (l[on] - np.median(l[on])))
    c = np.convolve(np.pad(c, 3, "edge"), np.ones(7) / 7, "valid")
    e = np.sqrt((np.asarray(x, float)[: n * k].reshape(-1, k) ** 2).mean(1))
    e = np.convolve(np.pad(e, 3, "edge"), np.ones(7) / 7, "valid")
    return dict(brow=[round(float(v), 2) for v in np.clip(c / 6, -1, 1)], push=[round(float(v), 2) for v in np.clip(e / (e.max() + 1e-9), 0, 1)])


_one = []


def throat():
    """The one voice engine of this process: opened once, used by every call."""
    if not _one:
        from hangara import Hangara
        _one.append(Hangara())
    return _one[0]


def rehearse(script, cast=None):
    """Only the words: how every line will be pronounced, letter by letter, so that an AI can proofread it before anything is made."""
    cast = cast or throat()
    people = script.get("people", {})
    bad = check(script["items"], people)
    if bad:
        raise ValueError(bad)
    R = []
    for i, q in enumerate(q for q in script["items"] if "say" in q):
        me = person(q["who"], people)
        to = q.get("to") if q.get("to") in ("m", "f") else None
        R.append((q.get("id", f"#{i}"), cast.marked(me, q["say"], to, q.get("lang")), cast.sounds(me, q["say"], to, q.get("lang"))))
    return R


def render(script, out=None, cast=None):
    items = script["items"]
    people = script.get("people", {})
    for k, v in script.get("sounds", {}).items():
        nature.check(v); nature.learn(k, v)
    bad = check(items, people)
    if bad:
        raise ValueError(bad)
    prev, book, line, voice, noise = 0.0, {}, [], [], []
    talk = [str(q["who"]) for q in items if "say" in q]
    full_ = {str(q["who"]): person(q["who"], people) for q in items if "say" in q}
    lady = lambda w: "f" if is_woman(full_.get(w, w)) else "m"
    turn, lately = -1, {}
    for i, q in enumerate(items):
        q = dict(q)
        name, at = q.pop("id", f"#{i}"), when(q.pop("at", "+0.25"), prev, book)
        if "say" in q:
            if cast is None:
                cast = throat()
            turn += 1
            near = [w for w in talk[:turn][::-1] + talk[turn + 1:] if w != str(q["who"])]      # spoken to: whoever talked last, or answers next
            to = q.get("to") or called(q["say"]) or (lady(near[0]) if near else None)
            to = {"m": "m", "f": "f"}.get(to, lady(to) if to else None)
            more = {k: q[k] for k in ("bend", "pace", "force", *(() if q.get("wav") else ("take", "lang"))) if k in q}
            if not q.get("wav"):                                     # a sigh, a laugh, a gasp come only where they are asked for (human: the feeling may bring one itself, not in every line)
                w_ = str(q["who"])
                more["human"] = q.get("human", script.get("human", False) and turn - lately.get((w_, str(q.get("mood"))), -9) > 3 and "[" not in q["say"])
            x, sr, marks, rep = cast.wear(q["wav"], full_[str(q["who"])], q.get("mood", "normal"), **more) if q.get("wav") else cast.say(full_[str(q["who"])], q["say"], q.get("mood", "normal"), to, **more)
            if q.get("fit") and not q.get("wav") and abs(len(x) / sr / float(q["fit"]) - 1) > .03:             # the shot has its length: he speaks a little faster or slower, as far as a mouth can
                for _ in range(2):
                    more["pace"] = float(np.clip(more.get("pace", 1.0) * (len(x) / sr / float(q["fit"])), .78, 1.3))
                    x, sr, marks, rep = cast.say(full_[str(q["who"])], q["say"], q.get("mood", "normal"), to, **more)
            wrong = rep.get("unclear", 0.0)
            if rep.get("human"):
                lately[str(q["who"]), str(q.get("mood"))] = turn
            y = resample_poly(x, SR // 300, sr // 300)
            if q.get("through") or q.get("place"):               # on the phone, behind the wall, in a cave
                R = np.random.default_rng(i)
                for h in [q["through"]] if isinstance(q.get("through"), str) else q.get("through", []):
                    y = nature.through(R, y, h)
                if q.get("place"):
                    y = world.space(R, np.stack([y, y], 1), q["place"], q.get("wet"))
            k = sr // 25
            e = np.sqrt((x[: len(x) // k * k].reshape(-1, k) ** 2).mean(1))
            b = dict(id=name, who=born(full_[str(q["who"])])["name"], say=__import__("tags").TAG.sub(" ", q["say"]).replace("*", "").strip(), mood=q.get("mood", "normal"), start=at, end=at + len(x) / sr, syllables=[m[0] for m in marks],
                     mouth=[round(float(v), 2) for v in np.clip(e / (np.percentile(e, 92) + 1e-9), 0, 1)], unclear=round(wrong, 1), wrote=rep.get("wrote", ""), marked=cast.marked(full_[str(q["who"])], q["say"], to, q.get("lang")) if q["say"] and not q.get("wav") else "", said=rep.get("said", ""), force=q.get("force", 1.0), **gesture(x, sr, k), phones=rep.get("phones", []), human=rep.get("human", []))
            if rep.get("notes"):
                b["note"] = "; ".join(rep["notes"])
            if q.get("fit") and not q.get("wav") and abs(len(x) / sr / float(q["fit"]) - 1) > .08:          # no mouth can fill it or squeeze into it: say so, do not stretch the voice
                b["note"] = f"the shot is {float(q['fit']):.1f}s, this line takes {len(x) / sr:.1f}s at the {'slowest' if len(x) / sr < float(q['fit']) else 'fastest'} natural speech: {'add words or let the face be silent' if len(x) / sr < float(q['fit']) else 'cut words or lengthen the shot'}"
            prev = b["end"]
            voice.append(dict(at=at, voice=y, gain=q.get("gain", 1.0) * 1.45, path=q.get("path")))
        else:
            fx, g = q.pop("fx"), q.pop("gain", 0.7)
            s = q.pop("seed", i)
            if isinstance(fx, str) and fx not in nature.known() and fx not in nature.seeds() and fx in world.names():
                y = world.sound(fx, gain=g, seed=s, **q)         # the older drawn instruments, still there
            else:
                y = nature.sound(spec({"fx": fx, **q}), seed=s) * 0.85 * g
            b = dict(id=name, fx=fx if isinstance(fx, str) else name, start=at, end=at + len(y) / SR)
            noise.append((at, y))
        book[name] = b
        line.append(b)
    end = max(b["end"] for b in line) + 0.2
    n = int(end * SR)
    fx = np.zeros((n, 2))
    for at, y in noise:
        i = int(at * SR)
        fx[i: i + len(y)] += y[: n - i]
    V = world.mix(voice, loud=0.95) if voice else np.zeros((n, 2))
    V = np.pad(V, ((0, max(0, n - len(V))), (0, 0)))[:n]
    env = np.convolve((np.abs(V).max(1)[::64] > 0.03).astype(float), np.ones(200) / 200, "same").clip(0, 0.4) / 0.4
    duck = script.get("duck", 0.45)
    fx *= (1 - (1 - duck) * np.interp(np.arange(n), np.arange(len(env)) * 64, env))[:, None]
    wet = V
    if script.get("room"):                                      # the voices stand in the same place as the sounds; voice.wav stays dry
        wet = world.space(np.random.default_rng(1), V, script["room"], 0.025)[:n]
    full = world.mix([dict(at=0, voice=wet + fx)], loud=0.93)[:n]
    tl = dict(length=round(end, 3), items=[{k: round(v, 3) if isinstance(v, float) else v for k, v in b.items()} for b in line])
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for k, y in (("mix", full), ("voice", V), ("effects", np.clip(fx, -1, 1))):
            sf.write(out / f"{k}.wav", y.astype(np.float32), SR, subtype="PCM_16")
        (out / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False), encoding="utf-8")
    return full, tl


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _, t = render(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")), sys.argv[2])
    for b in t["items"]:
        print("%6.2f %6.2f  %s" % (b["start"], b["end"], b.get("fx") or f"{b['who']} ({b['mood']}, unclear {b['unclear']}%): {b['say']}"))
    print("length", t["length"])
