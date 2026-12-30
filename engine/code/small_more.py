"""A few harder clips: video narration, laugh, sigh, dialogue. Made on a public demo server."""
import json
import sys
import time
import urllib.request

from masri import ROOT

sys.stdout.reconfigure(encoding="utf-8")
out = ROOT / "data" / "small_more"
out.mkdir(parents=True, exist_ok=True)
CLIPS = {
    "video": ("M1", "أهلا بيكم في حلقة گديدة! النهارده هنحكي حكاية غريبة أوي، حصلت في شارع صغير في وسط البلد. ركزوا معايا، عشان النهاية هتفاگئكم."),
    "laugh": ("F1", "إنت بتتكلم بگد؟ <laugh> لأ بصراحة، دي أحلى حاگة سمعتها النهارده!"),
    "sigh": ("M3", "<sigh> أنا تعبت أوي النهارده، ومش عارف أعمل إيه."),
    "ad": ("F3", "عايز تبيع أكتر؟ گرب معانا أسبوع واحد، ولو معگبكش، فلوسك ترگعلك."),
    "deep": ("M2", "كان الليل ساكت، ومفيش صوت في الشارع غير خطواته. وفگأة، الباب اتفتح."),
}
for h in () if __name__ != '__main__' else ("renderlib-dev-supertonic-3-cpu", "arjunbroepic-supertonic-3-cpu"):
    B = f"https://{h}.hf.space/gradio_api"
    for k, (v, t) in CLIPS.items():
        p = out / f"{k}.wav"
        if p.exists():
            continue
        s, t0 = "", time.time()
        try:
            q = json.dumps({"data": [t, v, "Arabic"]}).encode()
            e = json.load(urllib.request.urlopen(urllib.request.Request(B + "/call/generate_speech", q, {"Content-Type": "application/json"}), timeout=60))["event_id"]
            s = urllib.request.urlopen(f"{B}/call/generate_speech/{e}", timeout=100).read().decode()
            d = json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0])
            u = next(x["url"] for x in d if isinstance(x, dict) and x.get("url"))
            assert u.startswith(f"https://{h}.hf.space"), u
            b = urllib.request.urlopen(u, timeout=60).read()
            assert b[:4] == b"RIFF", b[:12]
            p.write_bytes(b)
            print(h, k, len(b) // 1000, "KB %.0fs" % (time.time() - t0), flush=True)
        except Exception as x:
            print(h, k, "failed:", str(x)[:150], s[-200:], flush=True)
            break
