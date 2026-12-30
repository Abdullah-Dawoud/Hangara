"""Pick player settings on sentences written for this purpose, never on the test set.

python tune.py player_a.pt player_b.pt:SPEAKER ...
"""
import re
import sys

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, logging

from larynx import SR
from masri import ROOT, Voice

sys.stdout.reconfigure(encoding="utf-8")
logging.set_verbosity_error()
logging.disable_progress_bar()
LINES = """إنت ساكن فين دلوقتي؟
أنا رايح الشغل بكرة الصبح.
ممكن تقولي الساعة كام؟
أمي عملت أكل حلو قوي النهارده.
مش عارف أعمل إيه في الموضوع ده.
إحنا كنا في الجامعة مع بعض زمان.
يعني إنت مش عايز تيجي معانا؟
الفيلم ده عجبني جدا بصراحة.
كلمني لما توصل البيت.
أنا بحب أسمع مزيكا وأنا سايق.
أخويا الصغير بيلعب كورة كل يوم.
طيب خلاص، نتقابل بعد بكرة.
الناس هنا طيبين وبيساعدوا بعض.
كان نفسي أسافر وأشوف بلاد جديدة.
هو قالي إنه هيتأخر شوية.
لازم ننام بدري عشان نصحى بدري.
إنت اشتغلت في الشركة دي قد إيه؟
البنت دي شاطرة جدا في المدرسة.
الدنيا زحمة في الشارع النهارده.
ما تقلقش، كل حاجة هتبقى كويسة.
أنا مبسوط إني شفتك.
اشتريت كتاب جديد من المكتبة.
بابا بيشرب شاي كل يوم بعد الغدا.
مين اللي كان بيتكلم معاك؟
السنة اللي فاتت كانت صعبة علينا.
عندي سؤال ومحتاج إجابة.
الموضوع ده مهم جدا بالنسبة لي.
هنروح إسكندرية في الصيف إن شاء الله.
هي بتحب القراية أكتر من التلفزيون.
استنى شوية، أنا جاي حالا.""".splitlines()
SETTINGS = [dict(guide=g, calm=c, pace=p) for g, c, p in ((2.0, 0.25, 0.7), (3.0, 0.25, 0.7), (3.0, 0.4, 0.7), (4.0, 0.25, 0.7), (3.0, 0.25, 0.8), (3.0, 0.25, 0.9))]


def clean(t):
    t = re.sub("[\u064b-\u0652\u0670\u0640]", "", t.lower())
    for x, y in (("[أإآ]", "ا"), ("ى", "ي"), ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي")):
        t = re.sub(x, y, t)
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", t)).strip()


def edits(r, h):
    d = np.arange(len(h) + 1)
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return int(d[-1])


class Listener:
    def __init__(self, dev="cuda"):
        w = str(ROOT / "tools/whisper-turbo")
        self.dev, self.p = dev, WhisperProcessor.from_pretrained(w)
        self.m = WhisperForConditionalGeneration.from_pretrained(w, dtype=torch.float16).to(dev).eval()

    @torch.no_grad()
    def __call__(self, ys):
        out = []
        for i in range(0, len(ys), 8):
            f = self.p([y.astype(np.float32) for y in ys[i : i + 8]], sampling_rate=SR, return_tensors="pt").input_features
            out += self.p.batch_decode(self.m.generate(f.to(self.dev, torch.float16), language="ar", task="transcribe", num_beams=1, max_new_tokens=100), skip_special_tokens=True)
        return [clean(t) for t in out]


def score(refs, hyps):
    """Letters wrong %, each sentence capped at 100 so one runaway guess can not decide."""
    q = lambda t: clean(t).replace(" ", "")
    return np.array([min(1.0, edits(q(r), q(h)) / len(q(r))) * 100 for r, h in zip(refs, hyps)])


if __name__ == "__main__":
    ear = Listener()
    for name in sys.argv[1:]:
        file, _, who = name.partition(":")
        v = Voice("cuda", file, who or None)
        for kn in SETTINGS:
            v.pace, v.knobs = kn["pace"], {k: q for k, q in kn.items() if k != "pace"}
            ys = [v.render(t, seed=50 * r + i)[0] for r in range(3) for i, t in enumerate(LINES)]
            h = ear(ys)
            e = score(LINES * 3, h)
            print("%-20s %-42s letters wrong %.1f%% (+-%.1f)  length %.1fs" % (name, kn, e.mean(), e.std() / len(e) ** 0.5, np.mean([len(y) for y in ys]) / SR), flush=True)
        for t, x in list(zip(LINES, h))[:6]:
            print("   ", t, "->", x)
