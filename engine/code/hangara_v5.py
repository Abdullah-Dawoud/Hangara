"""The fifth throat. The voice itself is a neural one (KemeTone's Egyptian brain with a share of Kokoro's sound maker, Apache-2.0); what is
ours is everything around it: Egyptian spelling and sounds offline, people, feelings, and a body that costs no quality.

  feelings   are written into the melody, the timing and the strength BEFORE the sound exists, so nothing is ever bent afterwards
  body       a child or a giant is spoken lower/slower (or higher/faster) and played back at another speed: pure resampling, no buzz
  person     a mix of human timbres, a pitch, a body, a way of moving

    x, sr, marks, report = Hangara().say("nour", "انت فين؟", "happy", to="m")
"""
import io
import json
import re
import sys
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import fftconvolve, firwin2, resample

from masri import ROOT

SR = 24000
PACK = ROOT / "open" / "hangara.bin"
FRONT = ROOT / "open/tiny-voca-neural-egyptian-code-switching/code"
MEN = "am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck bm_daniel bm_fable bm_george em_alex im_nicola pm_alex hm_psi".split()
WOMEN = "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nova af_river af_sarah af_sky bf_alice bf_emma bf_isabella bf_lily ef_dora ff_siwis hf_alpha hf_beta if_sara pf_dora".split()
OLD = ["am_santa", "em_santa", "bm_lewis"]
VOICE = {"ziad": {"am_adam": .7, "am_fenrir": .3}, "karim": {"am_michael": .6, "am_onyx": .4}, "nour": {"af_heart": .6, "af_aoede": .4},
         "hakim": {"im_nicola": .6, "bm_daniel": .4}, "teta": {"af_river": .5, "bf_alice": .5}, "tota": {"af_nova": .5, "af_river": .5}}
BODY = {"ziad": (138, 1.03), "karim": (98, .97), "nour": (212, 1.0), "hakim": (106, .94), "teta": (180, .97), "tota": (285, 1.15)}      # usual pitch, size of the head
HOW_SEX = {"ziad": "m", "karim": "m", "hakim": "m", "nour": "f", "teta": "f", "tota": "f"}


# ── packing: every number in 8 bits, each row with its own scale ──
def pack(share=.35):
    import torch
    from big import load
    O = ROOT / "open"
    K, B = load(O / "kemetone/kemetone.pth"), load(O / "Kokoro-82M/kokoro-v1_0.pth")
    S, b = K.state_dict(), B.state_dict()
    for k in S:
        if k.startswith("decoder.") and S[k].is_floating_point():
            S[k] = (1 - share) * S[k] + share * b[k]
    V = {p.stem: torch.load(p, weights_only=True)[120, 0] for p in sorted((O / "Kokoro-82M/voices").glob("*.pt"))}
    V["keme"] = torch.load(O / "kemetone/voices/kemetone.pt", weights_only=True)[120, 0]
    head, blob = [], io.BytesIO()
    for k, t in [*S.items(), ("voices", torch.stack(list(V.values())))]:
        if k.endswith("position_ids"):
            continue
        a = t.float().numpy()
        if a.ndim < 2 or len(a) == 1 or k == "voices":
            a = a.astype(np.float32 if k == "voices" else np.float16)
            blob.write(a.tobytes())
            head.append([k, list(a.shape), str(a.dtype)])
            continue
        s = np.abs(a.reshape(len(a), -1)).max(1) / 127 + 1e-12
        blob.write(s.astype(np.float32).tobytes())
        blob.write(np.round(a / s.reshape(-1, *[1] * (a.ndim - 1))).astype(np.int8).tobytes())
        head.append([k, list(a.shape), "q"])
    h = json.dumps(dict(items=head, voices=list(V))).encode()
    PACK.write_bytes(len(h).to_bytes(4, "little") + h + zlib.compress(blob.getvalue(), 6))
    return PACK.stat().st_size / 1e6


def unpack():
    import warnings

    import torch
    from big import _quiet
    warnings.filterwarnings("ignore")
    b = PACK.read_bytes()
    n = int.from_bytes(b[:4], "little")
    h, d, at, S = json.loads(b[4:4 + n]), zlib.decompress(b[4 + n:]), 0, {}

    def take(dt, shape):
        nonlocal at
        a = np.frombuffer(d, dt, int(np.prod(shape)) if shape else 1, at).reshape(shape)
        at += a.nbytes
        return a
    for k, sh, dt in h["items"]:
        if dt == "q":
            s = take(np.float32, sh[:1])
            S[k] = torch.from_numpy(take(np.int8, sh).astype(np.float32) * s.reshape(-1, *[1] * (len(sh) - 1)))
        else:
            S[k] = torch.from_numpy(take(dt, sh).astype(np.float32))
    V = dict(zip(h["voices"], S.pop("voices")))
    _quiet()
    from kokoro.model import KModel
    real, torch.load = torch.load, lambda *a, **k: {}
    try:
        m = KModel("x", str(ROOT / "open/kemetone/config.json"), "x")
    finally:
        torch.load = real
    for q in m.modules():
        if hasattr(q, "weight_g"):
            torch.nn.utils.remove_weight_norm(q)
    r = m.load_state_dict(S, strict=False)
    assert not r.unexpected_keys and all(".norm." in k or "position_ids" in k for k in r.missing_keys), r
    return m.eval(), V


# ── spelling -> sounds ──
class Lips:
    """Egyptian text -> IPA, offline: the open Cairene front end (context, gender, numbers, English words) fed by our own reader lafz.py."""
    def __init__(self):
        sys.path.insert(0, str(FRONT))
        import lafz
        from arz_frontend import pipeline as P
        home = str(ROOT / "open/espeak-arz/build")
        P.resolve_espeak, P.verify_arz_voice, P.phonemize_words = lambda r=None: (home, ""), lambda r=None: None, lafz.phonemize_words
        self.g = P.EgyptianG2P(home)

    def __call__(self, text, to=None):
        """-> one IPA line with its stops kept"""
        bits = re.split("([؟?!…]+|[.،,؛;:\n]+)", re.sub("[\"«»“”()\\[\\]*]", " ", text))
        said, stops = [], []
        for i in range(0, len(bits), 2):
            after = bits[i + 1] if i + 1 < len(bits) else "."
            if bits[i].strip():
                said.append(bits[i].strip())
                stops.append(after)
            elif stops and i + 1 < len(bits):
                stops[-1] += after

        def mark(s):
            return "?" if re.search("[؟?]", s) else "!" if "!" in s else "…" if "…" in s or s.count(".") > 1 else "." if re.search("[.\n]", s) else ","
        R = [self.g(p, addressee=to) for p in said]
        return " ".join(r + mark(s) for r, s in zip(R, stops) if r)


GRID = [0, 100, 250, 500, 1000, 2000, 3200, 5000, 8000, 12000]


def tone(x, a, b=None):
    """A gentle equaliser that may travel from curve a to curve b (dB on GRID): linear, so it cannot buzz."""
    def go(c):
        return fftconvolve(x, firwin2(1025, GRID, 10 ** (np.asarray(c, float) / 20), fs=SR), "same")
    y = go(a)
    if b is not None and np.abs(np.subtract(a, b)).max() > .3:
        u = np.linspace(0, 1, len(x))
        y = y * (1 - u) + go(b) * u
    return y


def hue(me, k, force):
    """The colour of a person in a mood at the start and at the end of the line: two curves for tone()."""
    o, near = np.log2(np.maximum(GRID, 60) / np.float64(700)), np.array([0, 0, 0, 0, 0, .5, 1, .6, .2, 0])

    def at(j):
        slope = 1.1 * k["tilt"][j] * force + .5 * k["press"][j] * force - 1.2 * me.get("dark", 0)
        return np.clip(slope * np.clip(o, -1.5, 3), -7, 7) + near * (.35 * me.get("ring", 0) + .6 * k["near"] * force)
    return at(0), at(1)


class Hangara:
    def __init__(self, listen=False, threads=None):
        import torch
        self.t = torch
        if threads:
            torch.set_num_threads(threads)
        self.m, self.V = unpack()
        self.lips, self.said = None, ""

    # ── who ──
    def timbre(self, me):
        """-> (sound of the voice, usual pitch, body size)"""
        known = me["name"] in VOICE and me["sex"] == HOW_SEX[me["name"]] and "voice" not in me
        r = np.random.default_rng(me["seal"])
        w = VOICE[me["name"]] if known else me.get("voice")
        if isinstance(w, str):
            w = {w: 1}
        if not w:
            pool = WOMEN if me["reader"] == "f" else MEN + (OLD * 2 if me["age"] > 58 else [])
            w = {}
            for i, q in zip(r.choice(len(pool), 3, replace=False), r.dirichlet([2, 1.2, .5])):
                w[pool[i]] = w.get(pool[i], 0) + float(q)
        z = sum(w.values())
        s = sum(self.V[k] * (q / z) for k, q in w.items())
        if known:
            return (s, *BODY[me["name"]])
        size = float(np.clip(np.sqrt(me["throat"] * me["mouth"]), .7, 1.4))
        if me["age"] >= 13 and me.get("growl", 0) < .2:
            size = 1 + .6 * (size - 1)
        return s, me["hz"], size

    # ── the sound ──
    def sing(self, ipa, me, k, force=1.0, bend=None, pace=1.0):
        """One sentence. k: a feeling (cast.feel). -> wave, [(time, sound, stressed)]"""
        t, m = self.t, self.m
        tim, hz, size = self.timbre(me)
        q = [c for c in ipa if c in m.vocab]
        ids = t.tensor([[0, *[m.vocab[c] for c in q], 0]])
        n, mask = t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool)
        way = self.V["keme"][None, 128:]
        with t.no_grad():
            p = m.predictor
            d = p.text_encoder(m.bert_encoder(m.bert(ids, attention_mask=(~mask).int())).transpose(-1, -2), way, n, mask)
            du = t.sigmoid(p.duration_proj(p.lstm(d)[0])).sum(-1)[0].numpy()
            # time: the whole line moves together; a leaned-on vowel is a little longer; stops have their own measure
            strong = np.zeros(len(du))
            for i, c in enumerate(q):
                if c == "ˈ":
                    j = next((j for j in range(i + 1, len(q)) if q[j] in "aeiouɑ"), None)
                    if j is not None:
                        strong[j + 1] = 1
            last = int(np.flatnonzero(strong)[-1]) if strong.any() else 0
            speed = float(np.clip(np.clip(me["pace"], .85, 1.15) * pace / (1 + (k["rate"] - 1) * force), .7, 1.4))
            hit = k["hit"] * force
            du = du / speed * size * (1 + strong * np.clip(.12 * hit, -.05, .25))
            stop = np.array([0, *[c in ",.!?…;:" for c in q], 0], bool)
            du[stop] *= np.clip(me["pause"] ** .5 * (1 + (k["pause"] - 1) * force), .6, 1.8)
            if k["last"] and last:
                du[last] *= 1 + .07 * abs(k["last"]) * force
            c = np.r_[0, np.round(np.cumsum(np.maximum(du, .6)))].astype(int)
            N = np.maximum(np.diff(c), 1)
            T = int(N.sum())
            A = t.zeros(1, len(N), T)
            A[0, t.repeat_interleave(t.arange(len(N)), t.tensor(N)), t.arange(T)] = 1
            f, e = p.F0Ntrain(d.transpose(-1, -2) @ A, way)
            f, e = f[0].numpy().astype(float), e[0].numpy().astype(float)
            # melody
            M, on = len(f), f > 45
            U, start = np.linspace(0, 1, M), np.r_[0, np.cumsum(N)] * 2

            def line(c):
                return (c[0] + (c[1] - c[0]) * U) * force
            l = 12 * np.log2(np.maximum(f, 45))
            own = np.where(on, l - (np.median(l[on]) if on.any() else 0), 0)
            shape = own * np.clip(me["swing"], .8, 1.25) * (1 + (k["open"] - 1) * force)
            lean = np.zeros(M)
            for i in np.flatnonzero(strong):
                a, b = start[i], start[i + 1]
                lean = np.maximum(lean, np.exp(-.5 * ((np.arange(M) - (a + b) / 2) / max(4, .7 * (b - a))) ** 2) * (1.15 if i == last else .8))
            lean *= hit
            shape = shape + 1.4 * lean + line(k["move"])
            if k["last"] and last:
                z = np.clip((np.arange(M) - start[last]) / max(6, 1.2 * (start[last + 1] - start[last])), 0, 1)
                shape = shape + .9 * k["last"] * force * z * z * (3 - 2 * z)
            if bend:
                g = np.array(bend, float)
                shape = shape + smooth(np.interp(U, g[:, 0], g[:, 1]), 4)
            shake, w = .8 * (k["trem"] * force + me["waver"]), 0
            if shake:
                r = np.random.default_rng(zlib.crc32(ipa.encode()))
                w = np.sin(np.cumsum(2 * np.pi * .0125 / size * (5 + np.clip(4 * smooth(r.normal(size=M), 20), -.8, .8))))
                shape = shape + shake * w
            shape = shape * (np.clip(1 - .035 * 12 * np.log2(hz / size / 220), .55, 1) if hz / size > 220 else 1)       # a small child has less room above
            shape = np.where(shape > 7, 7 + 5 * np.tanh((shape - 7) / 5), np.where(shape < -6, -6 + 3 * np.tanh((shape + 6) / 3), shape))
            F = np.where(on, np.clip(2 ** ((12 * np.log2(hz / size) + shape) / 12), 52, 520), 0)
            vol = line(k["vol"]) + 1.6 * lean
            E = e + np.where(e > -2, .035 * vol, 0)                     # effort, felt by the voice itself and not only by the volume knob
            x = m.decoder(m.text_encoder(ids, n, mask) @ A, t.tensor(F[None], dtype=t.float32), t.tensor(E[None], dtype=t.float32), tim[None, :128]).squeeze().numpy().astype(float)
        if abs(size - 1) > .004:
            z = int(2400 / size)
            x = resample(np.pad(x, 2400), int(round((len(x) + 4800) / size)))[z:-z]
        x = tone(x, *hue(me, k, force))
        x = x * 10 ** (np.interp(np.linspace(0, 1, len(x)), U, smooth(.7 * vol + shake * .6 * w, 2)) / 20)
        at = start[:-1] * 300 / size / SR
        return x, [(float(at[i + 1]), ch, bool(strong[i + 1])) for i, ch in enumerate(q) if ch not in "ˈː"]

    def wear(self, wav, who, mood="normal", bend=None, pace=1.0, force=1.0):
        """Any recorded or generated voice (a file or (wave, rate)) put on: it keeps its words, and takes this person's pitch and body and this feeling."""
        import soundfile as sf
        from math import gcd

        from born import born
        from cast import play
        from feel import feel
        from keep import Wave
        me = born(who)
        x, sr = sf.read(wav) if isinstance(wav, (str, bytes)) or hasattr(wav, "suffix") else wav
        x = np.asarray(x, float)
        x = x.mean(1) if x.ndim > 1 else x
        if sr != SR:
            from scipy.signal import resample_poly
            x = resample_poly(x, SR // gcd(SR, sr), sr // gcd(SR, sr))
        _, hz, size = self.timbre(me)
        now = np.median(Wave(x, SR).l[Wave(x, SR).on])
        up = 12 * (np.log2(hz) - now)                                # how far this voice is from the person: the body goes half of the way, by pure resampling
        size = float(np.clip(2 ** (.42 * up / 12), .74, 1.3))
        x = resample(np.pad(x, 2400), int(round((len(x) + 4800) / size)))
        x, sr, marks = play(Wave(x, SR), {**me, "hz": hz, "throat": 1, "mouth": 1}, mood, force, bend, pace * float(np.clip(1 / size, .8, 1.25)), colour=lambda y: tone(y, *hue(me, feel(mood), force)))
        return x, sr, marks, dict(said="", wrote="", phones=[])

    def write(self, who, text, to=None):
        from born import is_woman
        from nutq import nutq
        from people import hers
        return nutq(hers(text) if is_woman(who) else text, to or "m")

    def sounds(self, who, text, to=None):
        """What will be said, in letters of sound: an AI may proofread it, or hand its own back between two slashes"""
        m = re.fullmatch(r"\s*/(.+)/\s*", text, re.S)
        if m:
            return m[1]
        from nutq import called
        self.lips = self.lips or Lips()
        to = to or called(text)
        return self.lips(self.write(who, text, to), to or "m")

    def say(self, who, text, mood="normal", to=None, good=4.0, bend=None, pace=1.0, force=1.0):
        from born import born
        from feel import feel
        from throat import level
        me, k = born(who), feel(mood)
        ipa = self.said = self.sounds(who, text, to)
        X, P, at = [], [], 0.0
        S = [s for s in re.findall("[^.!?…]+[.!?…]*", ipa) if s.strip()]
        for i, s in enumerate(S):
            u0, u1 = i / len(S), (i + 1) / len(S)
            kk = {a: ((b[0] + (b[1] - b[0]) * u0, b[0] + (b[1] - b[0]) * u1) if isinstance(b, tuple) else b) for a, b in k.items()}
            b = [[(p - u0) / (u1 - u0), v] for p, v in bend] if bend else None
            x, ph = self.sing(s.strip(), me, kk, force, b, pace)
            X.append(x)
            P += [(a + at, c, f) for a, c, f in ph]
            at += len(x) / SR
        x = np.concatenate(X)
        q = np.flatnonzero(np.abs(x) > .012 * np.abs(x).max())       # no dead air at the ends
        a, b = max(0, q[0] - 720), min(len(x), q[-1] + 2400)
        x = x[a:b]
        P = [(round(max(0, c - a / SR), 3), d, e) for c, d, e in P]
        low = max(min(k["soft"][0], 1.0) * force if k["soft"][0] > 1 else 0, me.get("whisper", 0))
        if low > .3:
            from keep import hush
            x = hush(x, SR)
        g, h = me.get("growl", 0), max(me.get("rough", 0), me.get("creak", 0)) - .35
        if g > .05 or h > .05:                                       # beasts and very hoarse people pass through the wave throat
            from keep import Wave, sing
            W = Wave(x, SR)
            x = sing(W, np.arange(W.n, dtype=float), W.l, 1.0, np.ones(W.n), rough=float(np.clip(h, 0, 1)), growl=float(g))
        f = int(.01 * SR)
        x[:f] *= np.linspace(0, 1, f)
        x[-f:] *= np.linspace(1, 0, f)
        x = level(x, SR, .1 * 10 ** (.45 * k["vol"][1] * force / 20)).astype(np.float32)
        V = [(a, 1.0 if s else .5) for a, c, s in P if c in "aeiouɑ"]
        return x, SR, V, dict(said=ipa, wrote=text if ipa in text else self.write(who, text, to), phones=[(a, c) for a, c, _ in P])


if __name__ == "__main__":
    print("%.1f MB" % pack())
