"""Ten different synthetic people read the same lines: we take only the shape of their mouths, not their accent."""
import json
import sys
import time
import urllib.request

from masri import ROOT

sys.stdout.reconfigure(encoding="utf-8")
HOST = "https://arjunbroepic-supertonic-3-cpu.hf.space"
OUT = ROOT / "data" / "mouths"
OUT.mkdir(exist_ok=True)
TEXT = """صباح الخير يا جماعة، عاملين إيه النهارده؟ وحشتوني أوي والله.
البحر كان هادي، والشمس نازلة ورا المراكب الصغيرة.
خد بالك من الطريق، فيه عربية جاية بسرعة من الناحية التانية!
طبخت محشي وفراخ وبطاطس، والريحة مالية البيت كله.
أصل الحكاية إن جدي كان عنده محل قديم في وسط البلد.
ضربت الجرس مرتين، وبعدين سمعت صوت خطوات على السلم.
هتصدقني لو قلت لك إن القطة دي بتفهم كل كلمة؟
الغريب إن الأوضة كانت مقفولة، والشباك مفتوح على آخره!
حط الشنطة هنا، وظبط الكرسي، وغطي الأكل قبل ما يبرد.
ثانية واحدة، أنا لسه بدور على المفتاح في الدرج.
فاضل خمس دقايق بس، يلا بسرعة قبل ما الباب يتقفل!
كل سنة وانت طيب، ربنا يخليك لينا ويفرح قلبك.
ذاكر كويس، ونام بدري، وبلاش تقلق من الامتحان خالص.
شوفت الصورة اللي على الحيطة؟ دي أحلى ذكرى في حياتي.""".splitlines()


def ask(text, voice):
    q = json.dumps({"data": [text, voice, "Arabic"]}).encode()
    r = urllib.request.Request(HOST + "/gradio_api/call/generate_speech", q, {"Content-Type": "application/json"})
    e = json.load(urllib.request.urlopen(r, timeout=60))["event_id"]
    s = urllib.request.urlopen(f"{HOST}/gradio_api/call/generate_speech/{e}", timeout=120).read().decode()
    u = next(x["url"] for x in json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0]) if isinstance(x, dict) and x.get("url"))
    assert u.startswith(HOST), u
    return urllib.request.urlopen(u, timeout=60).read()


if __name__ == "__main__":
    t0, bad = time.time(), 0
    for i, t in enumerate(TEXT):
        for v in ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"):
            p = OUT / f"{v}-{i:02d}.wav"
            if p.exists():
                continue
            try:
                p.write_bytes(ask(t, v)); bad = 0
            except Exception as x:
                bad += 1
                print(p.name, "failed", str(x)[:120], flush=True)
                if bad == 4:
                    sys.exit("stopped")
                time.sleep(4)
        print("line", i, "%.0fs" % (time.time() - t0), flush=True)
