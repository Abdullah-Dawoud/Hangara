"""The proof reader: hears speech sound by sound and says which sound came out wrong. Used while building only, never needed to speak.
The ear is wav2vec2-xlsr-53-espeak (Apache-2.0), an open listener that writes down phonemes and knows nothing about words, so it cannot
guess the right word from the context the way Whisper does."""
import json

import numpy as np

from masri import ROOT

EAR = ROOT / "open/ear-ipa"
VOW = ["a", "ɑ", "i", "e", "u", "o"]
SAME = {"ɡ": "ɡ", "ʔ": "ʔ"}


class Proof:
    def __init__(self):
        import torch
        import transformers
        transformers.logging.set_verbosity_error()
        self.t = torch
        self.m = transformers.Wav2Vec2ForCTC.from_pretrained(str(EAR)).eval()
        self.v = json.loads((EAR / "vocab.json").read_text(encoding="utf-8"))
        self.back = {i: s for s, i in self.v.items()}

    def hear(self, x, sr=24000):
        """-> log chance of every phoneme every 20 ms"""
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        y = resample_poly(np.asarray(x, float), 16000 // g, sr // g)
        y = (y - y.mean()) / (y.std() + 1e-7)
        with self.t.inference_mode():
            return self.m(self.t.tensor(y[None], dtype=self.t.float32)).logits[0].log_softmax(-1)

    def write(self, lp):
        i = lp.argmax(-1).tolist()
        return " ".join(self.back[a] for a, b in zip(i, [None] + i) if a != b and a > 3)

    def phones(self, ipa):
        """our letters -> the ear's letters, one string per sound"""
        out, i = [], 0
        while i < len(ipa):
            c = ipa[i]
            i += 1
            if c in "ˈˌˤ ,.?!…ː":
                continue
            if i < len(ipa) and ipa[i] == "ː" and c in "aeiouɑ":
                c += "ː"
                i += 1
            if out and out[-1] == c and c[0] not in "aeiouɑ":
                continue                                       # a doubled consonant is one sound to a listener that counts no length
            out.append(c)
        return out

    def score(self, lp, rows):
        """CTC log chance of each row of phonemes"""
        t = self.t
        n = t.tensor([len(r) for r in rows])
        return -t.nn.functional.ctc_loss(lp[:, None].expand(-1, len(rows), -1), t.tensor([k for r in rows for k in r]), t.full((len(rows),), len(lp)), n,
                                         blank=self.v["<pad>"], reduction="none").numpy()

    def vowels(self, x, ipa, sr=24000):
        """-> [(index, sound meant, sound heard, how sure)] for every vowel of ipa"""
        lp, P = self.hear(x, sr), self.phones(ipa)
        ids = [self.v.get(p, self.v["<unk>"]) for p in P]
        rows, tag = [], []
        for i, p in enumerate(P):
            if p[0] in VOW:
                for q in VOW:
                    for L in ("", "ː"):
                        if q + L in self.v:
                            rows.append(ids[:i] + [self.v[q + L]] + ids[i + 1:])
                            tag.append((i, q))
        s, out = self.score(lp, rows), []
        for i, p in enumerate(P):
            if p[0] in VOW:
                best = {}
                for (j, q), v in zip(tag, s):
                    if j == i:
                        best[q] = max(best.get(q, -1e9), v)
                h = max(best, key=best.get)
                out.append((i, p, h, float(best[h] - best[p[0]])))
        return out
