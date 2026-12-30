"""Find a way to write the hard Egyptian g; also remake the harder clips with plain spelling."""
import json
import sys
import time
import urllib.request

from judge import load
from masri import ROOT
from tune import Listener

B = "https://arjunbroepic-supertonic-3-cpu.hf.space/gradio_api"
out = ROOT / "data" / "geem"
out.mkdir(exist_ok=True)
A, C = "الفيلم ده ع*بني *دا بصراحة.", "إحنا كنا في ال*امعة مع بعض زمان، والراجل كان *نبنا.".replace("الراجل", "الرا*ل")
CLIPS = {
    "video": ("M1", "أهلا بيكم في حلقة جديدة! النهارده هنحكي حكاية غريبة أوي، حصلت في شارع صغير في وسط البلد. ركزوا معايا، عشان النهاية هتفاجئكم."),
    "laugh": ("F1", "إنت بتتكلم بجد؟ <laugh> لأ بصراحة، دي أحلى حاجة سمعتها النهارده!"),
    "sigh": ("M3", "<sigh> أنا تعبت أوي النهارده، ومش عارف أعمل إيه."),
    "ad": ("F3", "عايز تبيع أكتر؟ جرب معانا أسبوع واحد، ولو معجبكش، فلوسك ترجعلك."),
    "deep": ("M2", "كان الليل ساكت، ومفيش صوت في الشارع غير خطواته. وفجأة، الباب اتفتح."),
}
if __name__ == "__main__":
    jobs = {**{f"{n}_{i}": ("M1", t.replace("*", g)) for n, g in (("jeem", "ج"), ("latin", "g"), ("ghain", "غ"), ("qaf", "ق")) for i, t in enumerate((A, C))}, **CLIPS}
    for k, (v, t) in jobs.items():
        p = out / f"{k}.wav"
        if p.exists():
            continue
        try:
            q = json.dumps({"data": [t, v, "Arabic"]}).encode()
            e = json.load(urllib.request.urlopen(urllib.request.Request(B + "/call/generate_speech", q, {"Content-Type": "application/json"}), timeout=60))["event_id"]
            s = urllib.request.urlopen(f"{B}/call/generate_speech/{e}", timeout=100).read().decode()
            u = next(x["url"] for x in json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0]) if isinstance(x, dict) and x.get("url"))
            assert u.startswith("https://arjunbroepic-supertonic-3-cpu.hf.space"), u
            p.write_bytes(urllib.request.urlopen(u, timeout=60).read())
            time.sleep(1)
        except Exception as x:
            print(k, "failed", str(x)[:200])
            break
    ear = Listener()
    for k in jobs:
        y = load(out / f"{k}.wav")
        print("%-8s %.1fs  %s" % (k, len(y) / 16000, ear([y])[0]))
