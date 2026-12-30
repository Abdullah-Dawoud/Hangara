"""The Egyptian conductor: WHEN every sound falls, how long it lasts, and how the melody travels.

A small network that learned from Egyptians, on our very alphabet of sounds (tiny-voca-neural-egyptian, Apache-2.0). Only its sense of time and
tune is used; its own sound is not heard. Twenty times lighter than the voice it conducts."""
import re
import sys

import numpy as np

from masri import ROOT

HOME = ROOT / "open/tiny-voca-neural-egyptian-code-switching"
HOP = 256 / 24000
ALIEN = {"A": "eɪ", "I": "aɪ", "O": "oʊ", "W": "aʊ", "Y": "ɔɪ", "ʧ": "tʃ", "ʤ": "dʒ", "ɜ": "ɜː", "ɒ": "ɔ", "ᵊ": "ə", "β": "b", "ʝ": "j", "y": "u", "ø": "eː", "œ": "ɛ", "ʁ": "ɣ", "ʎ": "l", "ɥ": "w", "ʦ": "s", "ʣ": "z", "̃": "n", "ʒ": "ʒ", "g": "ɡ"}

FOREIGN_VOWELS = "AIOWYæɑɒɐɔəɚɛɜɪʊʌᵻᵊyøœaeiou"


class Maestro:
    def __init__(self):
        sys.path.insert(0, str(HOME / "code"))
        import tiny_voca_neural as tvn
        import torch
        from tiny_voca.text import SYMBOL_TO_ID, tokenize_ipa
        self.t, self.id, self.cut = torch, SYMBOL_TO_ID, tokenize_ipa
        self.m = tvn.load(str(HOME / "tiny-voca-neural-egyptian-code-switching.pt"), check_frontend=False)

    def tokens(self, ipa, alien=None):
        """-> symbols, stress, and for every symbol the letters of ipa it owns"""
        s, st, own, mark = ["<bos>"], [0], [[]], []
        alien = alien or [False] * len(ipa)
        for m in re.finditer(r"[^\s,.?!…]+|[,.?!…]|\s+", ipa):
            w, at = m[0], m.start()
            if w.isspace():
                if len(s) > 1 and s[-1] not in ",.?!…" and m.end() < len(ipa):
                    s.append("<sp>"); st.append(0); own.append(list(range(at, m.end())))
                elif own[-1]:
                    own[-1] += range(at, m.end())
                continue
            if w in ",.?!…":
                s.append(w); st.append(0); own.append([at])
                continue
            k = at
            if alien[at]:                                            # a foreign word: letter by letter, each with the nearest sound the conductor knows
                a = 0
                while k < m.end():
                    if ipa[k] in "ˈˌ":
                        a = 1 if ipa[k] == "ˈ" else 2
                        mark.append(k)
                    elif ipa[k] == "ː":
                        own[-1].append(k)
                    else:
                        s.append(ALIEN.get(ipa[k], ipa[k])); own.append([*mark, k]); mark.clear()
                        v = ipa[k] in FOREIGN_VOWELS
                        st.append(a if v else 0)
                        a = 0 if v else a
                    k += 1
                continue
            for p, a, _ in self.cut(w.replace("ˤ", ""))[0]:
                mine = []
                while ipa[k] in "ˈˌ":
                    mine.append(k); k += 1
                mine.append(k); k += 1
                while k < m.end() and ipa[k] in "ːˤ":
                    mine.append(k); k += 1
                s.append(p); st.append(a); own.append(mine)
        return s + ["<eos>"], st + [0], own + [[]]

    def read(self, ipa, sex="m", seed=0, audio=False, alien=None):
        """-> spans [(first letter's index.., start s, end s)], tune (log2 Hz every HOP, voiced?, effort), wave or None"""
        t, m = self.t, self.m
        s, st, own = self.tokens(ipa, alien)
        n, who = t.tensor([len(s)]), t.tensor([0 if sex == "m" else 1])
        ids, stress = t.tensor([[self.id.get(x, self.id["<unk>"]) for x in s]]), t.tensor([st])
        with t.inference_mode():
            h, mask = m.encode(ids, stress, n, who)
            d = m.predict_durations(h, mask, ids)
            f, fm, _ = m.expand(h, d, mask, who)
            p = m.predict_prosody(f, fm)[1][0].numpy()
            x = m.synthesize(ids, stress, n, who, seed=seed)[0][0].numpy() if audio else None
        d = d[0].numpy()
        c = np.r_[0, np.cumsum(d)] * HOP
        hz = np.log2(200) + p[:, 0].astype(float) / np.log(2)
        vow = np.zeros(len(p), bool)
        for i, q in enumerate(s):
            if q[0] in "aeiouɑ" + FOREIGN_VOWELS:
                vow[int(c[i] / HOP + .5): int(c[i + 1] / HOP + .5)] = True
        return s, st, own, c, (hz, (p[:, 1] > 0) | vow, p[:, 2].astype(float)), x
