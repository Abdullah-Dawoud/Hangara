"""Teach the voice the Egyptian sounds it was never taught (the e of "eh", the o of "yom", the heavy a of "ragel"...): one small vector per sound, nothing
else in the voice moves. The teacher is the Egyptian ear (ear.py). Many voices at once, so what is learned belongs to the sound and not to a person.
python letters.py [minutes]   -> open/letters.npz (about 100 KB)"""
import csv
import sys
import time

import numpy as np

from masri import ROOT

OUT = ROOT / "open/letters.npz"


def index(ipa, vocab):
    """for every letter the voice reads: which Egyptian sound (ear.PH number) it belongs to, 0 = none"""
    from ear import ID
    out, i, n = [], 0, len(ipa)
    while i < n:
        c, j = ipa[i], i
        i += 1
        s = c
        if c in "aeiouɑ" and i < n and ipa[i] == "ː":
            s, i = c + "ː", i + 1
        elif c not in "aeiouɑ" and i < n and ipa[i] == "ː":
            i += 1
        k = ID.get(s, 0) if c not in ",.?!…" else 0
        out += [k for q in ipa[j:i] if q in vocab]
    return out


def main(minutes=12.0):
    import torch as t

    from born import born
    from clips4 import TEST
    from ear import ID, LAYER, PH, STEP, Ear
    from feel import FEEL, feel
    from hangara import MEN, WOMEN, Hangara, Lips
    t.set_num_threads(5)
    h, e, lips = Hangara(threads=5), Ear(), Lips()
    h.letters = None
    m = h.m
    for p in [*m.parameters(), *e.m.parameters()]:
        p.requires_grad_(False)
    W, b, mu, sd, prior = (t.tensor(np.float32(v)) for v in (e.W, e.b, e.mu, e.sd, e.prior))
    A = ROOT / "data/arzen"
    T = [r["text"] for d in ("train", "dev") for r in csv.DictReader(open(A / d / "metadata.csv", encoding="utf-8")) if r["n_latin"] == "0" and 1.2 < float(r["duration"]) < 3.2 and int(r["n_words"]) > 3 and r["text"] not in TEST]
    r = np.random.default_rng(8)
    r.shuffle(T)
    T = [lips(x, "mf"[i % 2]) for i, x in enumerate(T[:260])] + ["ʔˈeːh? ʔˈeːh dˈa?", "fˈeːn? fi lbˈeːt.", "ʔizzajjˈak ʕˈaːmil ʔˈeːh?", "lˈeːh kˈeda? mɑʃjˈiːn sawˈa.", "jˈoːm ʔilxamˈiːs.", "ʕalˈeːk nˈuːr, ʔˈeːh ilħalˈaːwa dˈi?", "ʔirrˈɑːɡil ʔˈɑːl lˈɑʔ.", "xˈeːr, wˈɑllɑ zˈeːn."] * 4
    n = len(PH)
    D, V = t.zeros(n, 512, requires_grad=True), t.zeros(n, 512, requires_grad=True)
    E = m.text_encoder.embedding.weight
    scale = float(E.std())
    o = t.optim.Adam([dict(params=[D], lr=.08 * scale), dict(params=[V], lr=.02)], betas=(.8, .98))
    te = m.text_encoder
    t0, step, log, hits = time.time(), 0, [], []
    while time.time() - t0 < minutes * 60:
        s = T[r.integers(len(T))]
        sex = "mf"[step % 2]
        pool = WOMEN if sex == "f" else MEN
        w = dict(zip(r.choice(pool, 2, replace=False), (.65, .35)))
        me = {**born("karim" if sex == "m" else "nour"), "pace": 1, "pause": 1, "voice": {str(k): v for k, v in w.items()}, "name": "x", "pitch": 0}
        try:
            h.sing(s, me, feel(str(r.choice(["normal", "normal", "happy", "sad", "excited"])) if "excited" in FEEL else "normal"))
        except Exception as x:
            print("skip", s[:30], repr(x)[:80]); step += 1; continue
        ids, Al, edge, F, En, tim = h.last
        k = t.tensor([0, *index(s, m.vocab), 0])
        real = E[ids[0]] + D[k]
        old = te.embedding.forward
        te.embedding.forward = lambda _: real[None]
        try:
            z = te(ids, t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool)) + V[k].T[None]
        finally:
            te.embedding.forward = old
        x = m.decoder(z @ Al, F, En, tim).squeeze()
        L = len(x) // 3 * 3
        X = t.fft.rfft(x[:L])
        y = t.fft.irfft(X[: L // 3 + 1] * (2 / 3), n=L * 2 // 3)
        y = t.nn.functional.pad((y - y.mean()) / (y.std() + 1e-6), (200, 200))
        f = e.m(y[None], output_hidden_states=True).hidden_states[LAYER][0]
        lp = (((f - mu) / sd) @ W.T + b) / 4                         # the ear is too sure of itself: a softer teacher
        loss, kk, i, seen = 0, k.tolist(), 1, 0
        q = [c for c in s if c in m.vocab]
        while i < len(kk) - 1:
            j = i + 1
            while j < len(kk) - 1 and kk[j] == kk[i] and (q[j - 1] == "ː" or q[i - 1] in "ˈ"):
                j += 1
            if kk[i]:
                a, c = edge[i] / 40, edge[j] / 40
                u = lp[int(a / STEP + .3 * (c - a) / STEP): max(int(a / STEP + .3 * (c - a) / STEP) + 1, int(np.ceil(a / STEP + .75 * (c - a) / STEP)))]
                if len(u):
                    vow = PH[kk[i]][0] in "aeiouɑ"
                    loss = loss + (1.5 if vow else .6) * t.nn.functional.cross_entropy(u.mean(0, keepdim=True) - .15 * prior, t.tensor([kk[i]]), label_smoothing=.1)
                    seen += 1
                    if vow:
                        g = int((u.mean(0) - .15 * prior)[1:].argmax()) + 1
                        hits.append(PH[g].rstrip('ː') == PH[kk[i]].rstrip('ː'))
            i = j
        loss = loss / max(seen, 1)
        (loss + .02 * (V ** 2).mean() * 100 + .02 * ((D / scale) ** 2).mean() * 100).backward()
        log.append(float(loss))
        step += 1
        if step % 2 == 0:
            t.nn.utils.clip_grad_norm_([D, V], 3.)
            o.step(); o.zero_grad()
        if step % 20 == 0:
            print(step, "steps %.0f s  miss %.3f vowels right %.0f%%  moved %.3f %.3f" % (time.time() - t0, np.mean(log[-20:]), 100 * np.mean(hits[-260:]), float(D.detach().norm(dim=1).mean()) / scale / 22.6, float(V.detach().norm(dim=1).mean())), flush=True)
            np.savez_compressed(OUT, D=D.detach().numpy().astype(np.float16), V=V.detach().numpy().astype(np.float16))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 12)
