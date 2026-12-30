"""The clean voice learns to PRONOUNCE from the old Egyptian reader. Both say the same line on the same clock, so every hundredth of a second of one has its
answer in the other; what is compared is what a multilingual listener understands (three depths of it), not the tone of voice. Only the part that turns letters
into mouth shapes learns (the letter reader and the first floor of the sound maker); a frozen copy of the voice as it was guards its cleanness. An independent listener (Whisper, never used for learning) keeps the best moment.
python teach.py [minutes]   -> open/mouth.pt"""
import csv
import sys
import time

import numpy as np

from masri import ROOT

OUT = ROOT / "open/mouth.pt"
SAY = ["إيه ده؟ إيه اللي حصل؟", "إنت فين؟ أنا في البيت.", "ليه كده؟ مش عيب عليك؟", "عامل إيه النهارده؟", "عايز إيه؟ قول بسرعة.", "الراجل راح فين؟", "كده أحسن بكتير.", "يوم الخميس الجاي هنتقابل.", "بص هنا، شايف إيه؟", "خير إن شاء الله.",
       "لأ، مش عايز.", "أيوه طبعاً، ليه لأ؟", "تعالى هنا يا ولد.", "ما فيش مشكلة خالص.", "معلش، حصل خير.", "طيب ماشي، خلاص.", "أنا مش فاهم حاجة.", "يلا بينا نروح.", "صباح الخير يا جماعة.", "الحمد لله، كله تمام.", "بتعمل إيه عندك؟", "مين اللي قال كده؟",
       "هو ده الكلام المظبوط.", "ضحكتني والله العظيم.", "الأوضة ضلمة، ولّع النور.", "طلعت الشمس على البلد.", "صاحبي مسافر بكرة الصبح.", "القطة نايمة تحت الترابيزة.", "اطلع برّه حالاً!", "ظبط الساعة على ستة.", "عندنا ضيوف على الغدا.", "الدكتور قال لي أرتاح يومين."]


def main(minutes=16.0):
    import torch as t
    from scipy.signal import resample_poly

    from born import born
    from clips4 import TEST
    from ear import LAYER, Ear
    from feel import feel
    from hangara import MEN, WOMEN, Hangara, Lips
    from tune import Listener, score
    t.set_num_threads(6)
    h, e, lips, judge = Hangara(threads=6), Ear(), Lips(), Listener()
    m, te, ma = h.m, h.m.text_encoder, h.maestro
    for p in [*m.parameters(), *e.m.parameters()]:
        p.requires_grad_(False)
    if not OUT.exists():
        for new, old in (("ɛ", "i"), ("ɔ", "u")):                         # long e and long o get letters of their own, born from the nearest known ones
            te.embedding.weight[m.vocab[new]] = te.embedding.weight[m.vocab[old]].clone()
    import copy
    te0, de0 = copy.deepcopy(te), copy.deepcopy(m.decoder)
    first = m.decoder.decode
    print("learning: %.1fM + %.1fM numbers" % (sum(p.numel() for p in te.parameters()) / 1e6, sum(p.numel() for p in first.parameters()) / 1e6), flush=True)
    for p in [*te.parameters(), *first.parameters()]:
        p.requires_grad_(True)
    from ear import PH
    W, b0, mu, sd = (t.tensor(np.float32(v)) for v in (e.W, e.b, e.mu, e.sd))
    win = t.hann_window(1024)
    F_ = np.linspace(0, 12000, 513)
    mel = np.linspace(0, 2595 * np.log10(1 + 12000 / 700), 82)
    mel = 700 * (10 ** (mel / 2595) - 1)
    MEL = t.tensor(np.stack([np.clip(np.minimum((F_ - a) / (c - a), (d - F_) / (d - c)), 0, None) for a, c, d in zip(mel, mel[1:], mel[2:])]), dtype=t.float32)

    def look(x):
        return (MEL @ t.stft(x, 1024, 300, window=win, return_complex=True).abs() + 1e-3).log()
    A = ROOT / "data/arzen"
    exam = [x for x in TEST if "سبعة" not in x and "اتنين" not in x] + ["خليك هنا، أنا هاجي بعد شوية.", "إيه ده؟ إنت بتعمل إيه هنا؟", "فين الأكل؟ أنا جعان أوي.", "إزيك عامل إيه؟ وحشتني والله.", "الراجل واقف قدام الباب من الصبح.", "هات الطبق ده وحطه على الترابيزة.", "بتحبي القهوة ولا الشاي؟"]
    T = [r["text"] for d in ("train", "dev") for r in csv.DictReader(open(A / d / "metadata.csv", encoding="utf-8")) if r["n_latin"] == "0" and 1.2 < float(r["duration"]) < 3.4 and int(r["n_words"]) > 3 and r["text"] not in TEST]
    r = np.random.default_rng(5)
    r.shuffle(T)
    T = [lips(x, "mf"[i % 2]) for i, x in enumerate(T[:330] + SAY * 3)]
    X = [lips(x, "m") for x in exam]
    DEEP = (6, 10, LAYER)

    def feats(y):
        y = t.nn.functional.pad((y - y.mean()) / (y.std() + 1e-6), (200, 200))
        H = e.m(y[None], output_hidden_states=True).hidden_states
        return [H[d][0] for d in DEEP] + [((H[LAYER][0] - mu) / sd @ W.T + b0) / 3]

    def norm(f):
        return (f - f.mean(0)) / (f.std(0) + 1e-4)

    def me_of(sex, w):
        return {**born("karim" if sex == "m" else "nour"), "pace": 1, "pause": 1, "voice": w, "name": "x", "pitch": 0}

    def test():
        s = []
        for sex, w in (("m", {"am_michael": .5, "am_onyx": .25, "keme": .25}), ("f", {"af_heart": .5, "af_aoede": .25, "keme": .25})):
            for a, p in zip(exam, X):
                y = h.sing(p, me_of(sex, w), feel("normal"))[0]
                s.append(score([a], [judge([resample_poly(y, 2, 3)])[0]])[0])
        n = len(exam)
        return np.mean(s[:n]), np.mean(s[n:])
    a, b = test()
    best = a + b
    print("before: letters wrong, men %.1f women %.1f" % (a, b), flush=True)
    o = t.optim.AdamW([dict(params=te.parameters(), base=2e-4), dict(params=first.parameters(), base=1.5e-5)], 1e-4, betas=(.85, .98), weight_decay=0)
    t0, step, log, mem = time.time(), 0, [], {}
    total = minutes * 60
    spent = 0
    while time.time() - t0 - spent < total:
        i = int(r.integers(len(T)))
        s, sex = T[i], "mf"[step % 2]
        w = {str(k): float(v) for k, v in zip(r.choice(WOMEN if sex == "f" else MEN, 2, replace=False), (.6, .3))}
        w["keme"] = float(r.uniform(.05, .5))
        try:
            with t.no_grad():
                h.sing(s, me_of(sex, w), feel("normal"))
                if (i, sex) not in mem:
                    _, _, _, c, _, y = ma.read(s, sex, audio=True)
                    y = y[int(max(0, c[1] - .06) * 24000): int((c[-2] + .09) * 24000)]
                    G = feats(t.tensor(resample_poly(y, 2, 3), dtype=t.float32))
                    mem[i, sex] = [norm(f).half() for f in G[:-1]] + [G[-1].softmax(-1)]
        except Exception as x:
            print("skip", repr(x)[:90]); step += 1; continue
        ids, Al, edge, F, En, tim = h.last
        with t.no_grad():
            was = look(de0(te0(ids, t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool)) @ Al, F, En, tim).squeeze())
        x = m.decoder(te(ids, t.tensor([ids.shape[1]]), t.zeros_like(ids, dtype=t.bool)) @ Al, F, En, tim).squeeze()
        L = len(x) // 3 * 3
        y = t.fft.irfft(t.fft.rfft(x[:L])[: L // 3 + 1] * (2 / 3), n=L * 2 // 3)
        loss = 0
        *D, say = feats(y)
        g = mem[i, sex][-1]
        n = min(len(say), len(g))
        said = t.nn.functional.kl_div(say[:n].log_softmax(-1), g[:n], reduction="batchmean")
        now = look(x)
        guard = (now - was).abs().mean() + 2 * (now.mean(1) - was.mean(1)).abs().mean()
        for f, g in zip(D, mem[i, sex]):
            f, g = norm(f), g.float()
            n = min(len(f), len(g))
            loss = loss + (1 - t.nn.functional.cosine_similarity(f[:n], g[:n], dim=1)).mean() / 3
        (loss + .12 * said + .12 * guard).backward()
        log.append((float(loss), float(said), float(guard)))
        step += 1
        if step % 3 == 0:
            u = (time.time() - t0 - spent) / total
            for q in o.param_groups:
                q["lr"] = q["base"] * min(1, step / 30) * (1 if u < .5 else .15 + .85 * (1 + np.cos(np.pi * (u - .5) * 2)) / 2)
            t.nn.utils.clip_grad_norm_([*te.parameters(), *first.parameters()], 1.)
            o.step(); o.zero_grad()
        if step % 150 == 0:
            q0 = time.time()
            with t.no_grad():
                a, b = test()
            spent += time.time() - q0                                     # the exam does not eat the lesson
            print("%d steps %.0f s  distance %.3f said %.3f guard %.3f  letters wrong: men %.1f women %.1f" % (step, time.time() - t0 - spent, *np.mean(log[-150:], 0), a, b), flush=True)
            if a + b < best:
                best = a + b
                t.save({**{"te." + k: v.half() for k, v in te.state_dict().items()}, **{"de." + k: v.half() for k, v in first.state_dict().items()}}, OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 16)
