"""Flat, clean readings of a few lines: the raw material the actor (body.py) performs on."""
import sys

from masri import ROOT
from rival import ask

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "flat"
OUT.mkdir(exist_ok=True)
SAME = "انت كنت فين كل ده؟ أنا مستنيك من الصبح."
LINES = {
    "angry": "انت ازاي تعمل كده من غير ما تقول لي؟ أنا زهقت منك بجد!",
    "sad": "أنا تعبت خالص، ومش عارف أعمل ايه من غيرك.",
    "happy": "أنا نجحت! مش مصدق نفسي، ده أحلى يوم في حياتي!",
    "scared": "في حد بره عند الباب، بالله عليك ما تفتحش!",
    "tender": "ما تخافش يا حبيبي، أنا جنبك ومش هسيبك أبدا.",
    "whisper": "وطي صوتك، حد يسمعنا، تعال ورايا بالراحة.",
    "surprised": "ايه ده! انت جيت امتى؟ مش معقول!",
    "sarcastic": "اه طبعا، انت أذكى واحد في الدنيا كلها.",
}

if __name__ == "__main__":
    for who in ("Male", "Female"):
        for k, t in {**LINES, "same": SAME}.items():
            p = OUT / f"{who[0].lower()}-{k}.wav"
            if not p.exists():
                p.write_bytes(ask(t, who)[0])
                print(p.name, p.stat().st_size, flush=True)
