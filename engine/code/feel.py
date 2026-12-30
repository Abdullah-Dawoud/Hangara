"""Feelings as numbers. Any mix, any turn inside the line, or your own numbers."""

# move: semitones (start, end of the line); open: the real melody, wider or flatter; last: where the final syllable leans; rate, pause;
# tilt dB/octave, near dB at 3 kHz, vol dB, soft: breath let through, press: how hard the folds close (start, end); trem: gentle shake; hit: how hard the strong syllables are leaned on
# way: how the feeling walks through the line (manner.py): rush the small words hurry, drag the last strong vowel is stretched, hold a silence before the word that matters, lean, bounce,
# start, ends, gap; chop: the consonant before a strong vowel is held (anger); run: the phrase speeds up (+) or dies down (-); smile: the lips spread and the throat shortens.
# A feeling is not loudness and not a thicker voice: those two hardly move here (vol, tilt), time and tune do the work.
NONE = dict(move=(0, 0), open=1.0, last=0, rate=1.0, pause=1.0, tilt=(0, 0), near=0, vol=(0, 0), soft=(0, 0), press=(0, 0), trem=0, smile=0, hit=0, airy=0, bright=0, snap=0, way={}, key={})
# Weighed in an actress's 794 feelings against her own calm (emo1): sadness and awe open the folds (airy: the first tone +4..+7 dB), anger and excitement bring the upper tones forward
# (bright, +5..+7), hot blood turns the melody faster (snap), sadness waits. key: what happens to the one word the feeling sits on (nabr.py):
# long: its vowel is sung, jump: semitones, wait: seconds of breath before it, firm: its first letter is pressed.
FEEL = {
    "normal": {},
    "happy": dict(move=(2.0, 2.2), open=1.65, last=1.0, rate=0.96, near=.4, vol=(.3, .3), smile=0.05, hit=0.8, way=dict(rush=.2, drag=.4, bounce=1.5, ends=.9, gap=.9)),
    "excited": dict(move=(1.5, 2.3), open=1.55, last=.8, rate=0.93, pause=0.7, near=.4, vol=(.4, .6), smile=0.03, hit=1.0, way=dict(rush=.2, drag=.5, bounce=1.3, start=.6, ends=.8, gap=.7, run=.08)),
    "angry": dict(move=(.2, 1.2), open=1.25, last=-2.6, rate=0.95, pause=.95, tilt=(.2, .4), near=.6, vol=(.3, .7), press=(.4, .5), hit=1.7, way=dict(rush=.15, drag=.1, bounce=.6, lean=1.4, ends=-1.8, hold=.8, chop=.65)),
    "sad": dict(move=(-0.8, -1.8), open=0.5, last=-1.8, rate=1.14, pause=1.7, vol=(-.6, -1.0), press=(-0.2, -0.3), trem=0.12, hit=-0.2, way=dict(rush=-.1, drag=.6, lean=-.3, ends=-1.4, hold=.7, gap=1.3, run=-.12)),
    "scared": dict(move=(2.4, 3.2), open=0.75, last=1.0, rate=0.9, pause=1.2, vol=(-.6, -.3), press=(-0.1, 0.1), trem=0.2, hit=0.4, way=dict(rush=.5, hold=.5, ends=.8, gap=1.1)),
    "tender": dict(move=(-0.8, -1.2), open=0.85, last=-0.6, rate=1.1, pause=1.2, vol=(-.6, -.8), press=(-0.25, -0.3), smile=0.015, hit=0.1, way=dict(drag=.35, ends=-.4, gap=1.1)),
    "surprised": dict(move=(2.0, 3.0), open=1.6, last=2.6, rate=1.0, pause=1.3, near=.3, vol=(.2, .4), hit=1.1, way=dict(drag=.6, start=1.2, ends=1.8, hold=.3)),
    "sarcastic": dict(move=(-0.6, -0.4), open=1.5, last=-1.5, rate=1.1, pause=1.3, hit=1.2, way=dict(drag=.8, bounce=1.0, hold=.4, ends=-.8)),
    "serious": dict(move=(-0.3, -0.7), open=0.85, last=-1.4, rate=1.05, pause=1.35, near=.4, vol=(.2, .2), hit=0.5, way=dict(hold=.5, ends=-1.0)),
    "tired": dict(move=(-1.0, -2.2), open=0.55, last=-1.8, rate=1.2, pause=1.6, vol=(-.6, -1.2), press=(-0.3, -0.4), hit=-0.4, way=dict(rush=-.1, drag=.5, lean=-.4, ends=-1.2, gap=1.3, run=-.15)),
    "proud": dict(move=(0.3, 0.6), open=1.1, last=-1.0, rate=1.06, pause=1.3, near=.5, vol=(.2, .3), smile=.01, hit=0.7, way=dict(hold=.4, drag=.3, lean=.5)),
    "begging": dict(move=(1.8, 2.8), open=1.25, last=1.5, rate=1.08, pause=1.0, vol=(-.3, 0), press=(-0.2, -0.1), trem=0.12, hit=0.7, way=dict(drag=.8, ends=1.0, bounce=.5)),
    "shouting": dict(move=(3.0, 4.2), open=1.2, last=-1.0, rate=0.98, pause=0.8, tilt=(.6, .9), near=1.5, vol=(2, 2.5), press=(0.4, 0.5), hit=1.5, way=dict(drag=.5, lean=1.0, hold=.3)),
    "crying": dict(move=(1.5, 1.0), open=0.9, last=-1.0, rate=1.14, pause=1.5, vol=(-.4, -.6), trem=0.35, hit=0.2, way=dict(drag=.7, hold=.7, gap=1.2, ends=-.6)),
    "disgusted": dict(move=(-0.4, -1.0), open=1.1, last=-1.5, rate=1.1, pause=1.2, hit=1.0, way=dict(drag=.6, ends=-1.2, hold=.3)),
    "whisper": dict(move=(0, 0), open=0.8, rate=1.05, tilt=(0.3, 0.3), vol=(-5, -5), soft=(1.5, 1.5), press=(-1, -1)),
}

# What a word-by-word listener said of each piece (fb4): the folds and the snap cost no clearness at all; a sung vowel costs some, so it stays short; the wait belongs to slow feelings only.
KEY = {
    "happy": (dict(airy=2.0, bright=2.4, snap=.25), dict(long=.35, jump=2.6)),
    "excited": (dict(airy=2.0, bright=3.4, snap=.4, open=1.4), dict(long=.3, jump=3.2, firm=.12)),
    "angry": (dict(airy=2.5, bright=1.6, snap=.55, move=(1.8, 2.9), open=1.05, rate=.9), dict(long=.15, jump=3.0, firm=.4)),
    "sad": (dict(airy=6.5, bright=1.8, snap=.1, move=(.2, -.8), open=.45, rate=1.1), dict(long=.1, wait=.2)),
    "scared": (dict(airy=6.5, bright=1.6, snap=.4, trem=0, move=(2.2, 3.2), rate=.82, vol=(-1.8, -1.2)), dict(long=.05, jump=3.0, wait=.1, firm=.15)),
    "tender": (dict(airy=4.0, bright=1.2), dict(long=.35, jump=.8)),
    "surprised": (dict(airy=5.0, bright=2.6, snap=.4, open=1.45), dict(long=.35, jump=3.6)),
    "sarcastic": (dict(airy=.5, bright=2.4, snap=.2), dict(long=.65, jump=2.4, wait=.1, firm=.2)),
    "serious": (dict(bright=1.0, snap=.2), dict(long=.2, jump=1.2, wait=.14, firm=.2)),
    "tired": (dict(airy=4.5, bright=.8), dict(long=.1, wait=.16)),
    "proud": (dict(bright=1.4, snap=.2), dict(long=.35, jump=1.8, wait=.1, firm=.15)),
    "begging": (dict(airy=5.0, bright=1.0, snap=.2), dict(long=.6, jump=2.6)),
    "shouting": (dict(bright=2.4, snap=.5), dict(long=.3, jump=2.0, firm=.3)),
    "crying": (dict(airy=6.0, bright=1.8, rate=1.08, trem=.2), dict(long=.1, wait=.15)),
    "disgusted": (dict(airy=.8, bright=2.4, snap=.25), dict(long=.45, jump=-1.4, wait=.08, firm=.3)),
}
for _m, (_a, _k) in KEY.items():
    FEEL[_m].update({**_a, "airy": .5 * _a.get("airy", 0)}, key=_k)          # half of her breath: the whole of it blurred the words
FEEL["sad"]["way"].update(drag=.4, gap=1.8)
FEEL["crying"]["way"].update(drag=.45, gap=1.6)
FEEL["angry"]["way"].update(bounce=.4)
FEEL["scared"]["way"].update(rush=.6, ends=1.2)


def feel(mood):
    """'angry' | {"angry": .6, "sad": .4} | ["tender", "angry"] (turns inside the line) | your own numbers {"move": [0, 4], ...}"""
    if isinstance(mood, (list, tuple)):
        a, b = feel(mood[0]), feel(mood[-1])
        return {k: ((a[k][0], b[k][1]) if isinstance(NONE[k], tuple) else {w: (a[k].get(w, 0) + b[k].get(w, 0)) / 2 for w in {**a[k], **b[k]}} if k in ("way", "key") else (a[k] + b[k]) / 2) for k in NONE}
    if isinstance(mood, str):
        if mood not in FEEL:
            raise ValueError(f"mood must be one of {', '.join(FEEL)}, a mix like {{'angry':0.6,'sad':0.4}}, a turn like ['tender','angry'], or numbers for {', '.join(NONE)}")
        return {**NONE, **FEEL[mood]}
    out = {k: (list(v) if isinstance(v, tuple) else dict(v) if isinstance(v, dict) else v) for k, v in NONE.items()}
    for m, w in mood.items():
        if m in FEEL:
            f = {**NONE, **FEEL[m]}
            for k in NONE:
                if k in ("way", "key"):
                    out[k] = {x: out[k].get(x, 0) + w * f[k].get(x, 0) for x in {**out[k], **f[k]}}
                elif isinstance(NONE[k], tuple):
                    out[k] = [out[k][j] + w * f[k][j] for j in (0, 1)]
                else:
                    out[k] = out[k] + w * (f[k] - NONE[k])
        elif m in NONE:
            out[m] = w if not isinstance(NONE[m], tuple) or m in ("way", "key") else (list(w) if isinstance(w, (list, tuple)) else [w, w])
        else:
            raise ValueError(f"unknown feeling {m}; feelings: {', '.join(FEEL)}; numbers: {', '.join(NONE)}")
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in out.items()}
