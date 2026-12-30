"""Acted Egyptian lines from the official VoxCPM2 demo (Apache-2.0 model): the mood is described, the model performs it.

No real person's voice is used: every voice is designed from words.
Files: data/actor/<who>-<mood>.wav (own line per mood) and data/actor/same-<who>-<mood>.wav (one line, all moods).
"""
import sys
import time
import urllib.request

from masri import ROOT
from teacher_ask import ask

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "actor"
OUT.mkdir(parents=True, exist_ok=True)

WHO = {
    "man": "Egyptian man in his thirties from Cairo, native Cairene Egyptian Arabic accent, movie actor",
    "woman": "Young Egyptian woman from Cairo, native Cairene Egyptian Arabic accent, movie actress",
}
# mood: (how it is performed, a line that belongs to it)
MOODS = {
    "angry": ("furious, shouting with rage, harsh tense voice, fast", "انت ازاي تعمل كده من غير ما تقول لي؟ أنا زهقت منك بجد!"),
    "sad": ("heartbroken, crying, trembling weak voice, slow with sobbing", "أنا تعبت خالص، ومش عارف أعمل ايه من غيرك."),
    "happy": ("overjoyed, laughing while speaking, bright energetic voice", "أنا نجحت! مش مصدق نفسي، ده أحلى يوم في حياتي!"),
    "scared": ("terrified, panicking, shaky breathy voice, gasping", "في حد بره عند الباب، بالله عليك ما تفتحش!"),
    "tender": ("loving, gentle, soft warm intimate voice, slow", "ما تخافش يا حبيبي، أنا جنبك ومش هسيبك أبدا."),
    "whisper": ("whispering secretly, very quiet breathy whisper", "وطي صوتك، حد يسمعنا، تعال ورايا بالراحة."),
    "surprised": ("shocked and amazed, astonished high voice", "ايه ده! انت جيت امتى؟ مش معقول!"),
    "sarcastic": ("sarcastic, mocking, amused drawling voice", "اه طبعا، انت أذكى واحد في الدنيا كلها."),
}
SAME = "انت كنت فين كل ده؟ أنا مستنيك من الصبح."


def jobs():
    for who in WHO:
        for mood, (how, line) in MOODS.items():
            yield f"{who}-{mood}", line, f"{WHO[who]}, {how}"
    for mood, (how, _) in MOODS.items():
        yield f"same-man-{mood}", SAME, f"{WHO['man']}, {how}"


if __name__ == "__main__":
    want, bad = sys.argv[1:], 0
    for name, line, how in jobs():
        p, t = OUT / f"{name}.wav", time.time()
        if p.exists() or (want and not any(w in name for w in want)):
            continue
        try:
            p.write_bytes(urllib.request.urlopen(ask(line, how), timeout=60).read())
            print(name, round(p.stat().st_size / 1e3), "KB", "%.0fs" % (time.time() - t), flush=True)
            bad = 0
        except Exception as x:
            print(name, "failed:", str(x)[:200], flush=True)
            bad += 1
            if bad == 3:  # the server is busy or has had enough of us: stop, do not hammer it
                break
