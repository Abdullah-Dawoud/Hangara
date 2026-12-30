"""The throat learns what anger, joy and tears do to a VOICE (not to its melody: that is soul.py). Two lessons at once:
  1. her own lines, on her exact melody, clock and strength: sound the way she really sounded (EMNS corpus, Apache-2.0)
  2. everybody else, in Egyptian: when a calm line becomes an angry one, a listener's inner picture must move the way it moves between her calm and her angry lines
Guard: with no feeling, every voice must stay exactly what it was. Judges of feeling, cleanness and words are other models and never take part.
python teach_heart.py [minutes]  -> open/heart.pt"""
import csv
import pickle
import subprocess
import sys
import time

import numpy as np

from masri import ROOT

OUT = ROOT / "open/heart.pt"
MOODS = "neutral happy sad angry excited disgust sarcastic surprised".split()
ASK = {"happy": "happy", "excited": "excited", "angry": "angry", "crying": "sad", "surprised": "surprised", "sarcastic": "sarcastic", "disgusted": "disgust"}
LAYERS = (1, 3, 6, 10)


def heat():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    except Exception:
        return 0


def main(minutes=14.0):
    import torch as t
    from scipy.signal import resample_poly

    from acting import strength
    from big import load
    from born import born
    from clips4 import TEST
    from ear import Ear
    from feel import feel
    from hangara import MEN, WOMEN, Hangara
    t.set_num_threads(4)
    dev = "cuda"
    h, B = Hangara(threads=6), load(ROOT / "open/Kokoro-82M/kokoro-v1_0.pth")
    m, r = h.m, np.random.default_rng(8)
    ear = Ear().m.to(dev)
    ear.encoder.layers = ear.encoder.layers[:max(LAYERS)]
    for p in [*m.parameters(), *B.parameters(), *ear.parameters()]:
        p.requires_grad_(False)
    ln = lambda ids: (t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool))
    T = lambda a: t.tensor(np.asarray(a), dtype=t.float32)

    # ── her lines
    H = []
    for q in pickle.load(open(ROOT / "data/acting.pkl", "rb")):
        a, b = q["N"], q["en"]
        k = min(len(a), len(b))
        if k < 120 or np.corrcoef(a[6:k], b[:k - 6])[0, 1] < .42 or q["mood"] != "neutral" and q["level"] < 2:
            continue
        ids = t.tensor([[0, *[m.vocab[c] for c in q["q"]], 0]])
        e = q["edge"] + 1.8
        e[0] = 0
        n = int(np.ceil(q["edge"][-1]))
        g = np.arange(n)[None]
        A = np.clip(np.minimum(e[1:, None], g + 1) - np.maximum(e[:-1, None], g), 0, 1)
        A[-1] += 1 - A.sum(0)
        c, w, on = (np.arange(2 * n) + .5) * .0125, (np.arange(len(q["l"])) + .5) * q["step"], q["on"]
        f = np.where(np.interp(c, w, on.astype(float)) > .5, 2 ** np.interp(c, w[on], q["l"][on]), 0)
        y = np.pad(q["wav"], (0, max(0, n * 600 - len(q["wav"]))))[: n * 600]
        H.append((MOODS.index(q["mood"]), (B.text_encoder(ids, *ln(ids))[0] @ T(A)).half(), T(f), T(np.interp(np.arange(2 * n), np.arange(len(a)), strength(a))), T(y), q["level"]))
    print(len(H), "of her lines", np.bincount([x[0] for x in H]), flush=True)

    # ── what a listener's inner picture does between her calm and her feelings
    def norm(y):
        y = t.fft.irfft(t.fft.rfft(y[..., : y.shape[-1] // 3 * 3])[..., : y.shape[-1] // 3 + 1] * (2 / 3), n=y.shape[-1] // 3 * 2)
        return (y - y.mean(-1, keepdim=True)) / (y.std(-1, keepdim=True) + 1e-5)

    def see(y):
        S = ear(norm(y), output_hidden_states=True).hidden_states
        return [S[k] for k in LAYERS]
    with t.no_grad():
        P = []
        for x in H:
            f = see(x[4][None].to(dev))
            P.append([t.cat([a[0].mean(0), a[0].std(0)]) for a in f])
        sd = [t.stack([p[k] for p in P]).std(0) + 1e-4 for k in range(len(LAYERS))]
        lab = np.array([x[0] for x in H])
        lev = np.array([x[5] for x in H], float)
        D = {}
        for e in range(1, 8):
            i = np.flatnonzero(lab == e)
            i = i[lev[i] >= np.median(lev[i])]
            D[e] = [t.stack([P[j][k] for j in i]).mean(0) - t.stack([P[j][k] for j in np.flatnonzero(lab == 0)]).mean(0) for k in range(len(LAYERS))]
        print("how far a feeling moves the picture (in spreads):", {MOODS[e]: [round(float((d / s).pow(2).mean().sqrt()), 2) for d, s in zip(D[e], sd)] for e in D}, flush=True)

    # ── everybody else, in Egyptian: the same line calm and felt
    rows = [q["text"] for d in ("train", "dev") for q in csv.DictReader(open(ROOT / "data/arzen" / d / "metadata.csv", encoding="utf-8")) if q["n_latin"] == "0" and 1.6 < float(q["duration"]) < 3.6 and int(q["n_words"]) > 3 and q["text"] not in TEST]
    r.shuffle(rows)
    G, t0 = [], time.time()
    real = m.decoder.forward
    m.decoder.forward = lambda a, *z: (setattr(m, "tape", a), t.zeros(1, 1, a.shape[-1] * 600))[1]          # only what the throat is asked to sing is needed here
    for k, line in enumerate(rows[:260]):
        man = k % 2
        w = {str(a): float(b) for a, b in zip(r.choice(MEN if man else WOMEN, 2, replace=False), r.dirichlet([2, 1]))}
        me = {**born("karim" if man else "nour"), "voice": w, "name": "x", "hz": float((112 if man else 210) * 2 ** (r.normal() * 2 / 12)), "throat": 1, "mouth": 1}
        mood = list(ASK)[k % len(ASK)]
        try:
            ipa, z = h.sounds("karim", line, "m"), []
            for a in (None, (mood, int(r.integers(6)))):
                h.sing(ipa, me, feel("normal"), act=a)
                z += [m.tape[0].half(), h.last[3][0], h.last[4][0]]
            G.append((MOODS.index(ASK[mood]), *z, h.timbre(me)[0][:128]))
        except Exception as x:
            print("skip", repr(x)[:80])
    m.decoder.forward = real
    print(len(G), "Egyptian pairs in %.0f s" % (time.time() - t0), flush=True)

    import copy
    de = m.decoder.to(dev)
    de0 = copy.deepcopy(de)
    learn = [p for p in de.parameters()]
    for p in learn:
        p.requires_grad_(True)
    her = T(np.load(ROOT / "data/hue.npz")["me"]).to(dev).requires_grad_(True)
    col = t.zeros(8, 128, device=dev, requires_grad=True)
    o = t.optim.AdamW([dict(params=[her, col], base=6e-3), dict(params=list(de.decode.parameters()) + [p for n, p in de.named_parameters() if not n.startswith(("decode.", "generator."))], base=2.5e-5), dict(params=list(de.generator.parameters()), base=1.2e-5)], 1e-4, betas=(.8, .98), weight_decay=0)
    F_ = np.linspace(0, 12000, 513)
    z = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 12000 / 700), 82) / 2595) - 1)
    MEL = T(np.stack([np.clip(np.minimum((F_ - a) / (c - a), (d - F_) / (d - c)), 0, None) for a, c, d in zip(z, z[1:], z[2:])])).to(dev)
    win = t.hann_window(1024).to(dev)
    look = lambda x: (MEL @ t.stft(x, 1024, 300, window=win, return_complex=True).abs() + 5e-3).log()

    def cut(X, a, L):
        x, f, e = X
        x = x[:, a:a + L].float().to(dev)
        return x[None], f[2 * a:2 * a + 2 * L][None].to(dev), e[2 * a:2 * a + 2 * L][None].to(dev)
    by = [np.flatnonzero(lab == e) for e in range(8)]
    L_, t0, n, rest = 88, time.time(), 0, 0
    log = []
    while time.time() - t0 - rest < minutes * 60:
        u = (time.time() - t0 - rest) / minutes / 60
        for q in o.param_groups:
            q["lr"] = q["base"] * min(1, (n + 1) / 60) * (1 if u < .5 else .1 + .9 * (1 + np.cos(np.pi * (u - .5) * 2)) / 2)
        # 1. her own line
        e = int(r.integers(8))
        x = H[r.choice(by[e])]
        a = int(r.integers(0, max(1, x[1].shape[1] - L_)))
        X = cut(x[1:4], a, L_)
        y = x[4][a * 600:(a + X[0].shape[-1]) * 600].to(dev)
        s = her + (col[e] - col[0])
        g = de(*X, s[None]).squeeze()
        y = y * (g.detach().std() / (y.std() + 1e-5))
        A, C = look(g), look(y)
        ll = (A - C).abs().mean()
        with t.no_grad():
            S1 = see(y[None])
        S0 = see(g[None])
        l1 = sum(((p - q) / sd[k][: p.shape[-1]] / 6).abs().mean() for k, (p, q) in enumerate(zip(S0, S1))) / len(LAYERS)
        (.35 * ll + l1).backward()
        # 2. an Egyptian line, calm and felt
        q = G[int(r.integers(len(G)))]
        e = q[0]
        tim = q[7].to(dev)
        a0, a1 = (int(r.integers(0, max(1, q[k].shape[1] - L_))) for k in (1, 4))
        c = (col[e] - col[0])
        N, Fe = cut(q[1:4], a0, L_), cut(q[4:7], a1, L_)
        with t.no_grad():
            calm = de0(*N, tim[None]).squeeze()
            p0 = [t.cat([v[0].mean(0), v[0].std(0)]) for v in see(calm[None])]
        felt = de(*Fe, (tim + c)[None]).squeeze()
        p1 = [t.cat([v[0].mean(0), v[0].std(0)]) for v in see(felt[None])]
        l2 = sum((((b - a) - 1.15 * d) / s_).pow(2).mean() for a, b, d, s_ in zip(p0, p1, D[e], sd)) / len(LAYERS)
        with t.no_grad():
            was = look(de0(*Fe, tim[None]).squeeze())
        now = look(felt)
        fine = lambda v: v - t.nn.functional.avg_pool1d(v.mean(1)[None, None], 13, 1, 6)[0, 0][:, None]            # colour may change, the letters may not
        g2 = (fine(now) - fine(was)).abs().mean()
        (.30 * l2 + .30 * g2).backward()
        # 3. nobody changes when nothing is felt
        same = de(*N, tim[None]).squeeze()
        g3 = (look(same) - look(calm)).abs().mean()
        (1.2 * g3).backward()
        log.append([float(v) for v in (ll, l1, l2, g2, g3)])
        t.nn.utils.clip_grad_norm_(learn, 1.)
        t.nn.utils.clip_grad_norm_([her, col], 1.)
        o.step()
        o.zero_grad()
        n += 1
        if n % 100 == 0:
            w = heat()
            print(n, "%.0f s  her sound %.3f picture %.3f | Egyptians feel %.3f letters %.3f calm %.3f | colour %s | %d C" % (time.time() - t0 - rest, *np.mean(log[-100:], 0), np.round((col - col[0]).norm(dim=1).tolist(), 1), w), flush=True)
            while w > 78:                                            # let the laptop breathe
                time.sleep(15)
                rest += 15
                w = heat()
    t.save(dict(decoder={k: v.half().cpu() for k, v in de.state_dict().items()}, hue=(col - col[0]).detach().cpu(), her=her.detach().cpu()), OUT)
    z = dict(np.load(ROOT / "open/soul.npz"))
    z["hue"] = np.float16((col - col[0]).detach().cpu().numpy())
    np.savez_compressed(ROOT / "open/soul.npz", **z)
    print("done", n, "steps")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 14)
