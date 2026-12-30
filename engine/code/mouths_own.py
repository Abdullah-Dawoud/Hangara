"""The two Egyptian readers say the very lines the ten other mouths said: this is what the difference is measured against."""
from mouths import OUT, TEXT
from rival import ask

for i, t in enumerate(TEXT):
    for v, who in (("SM", "Male"), ("SF", "Female")):
        p = OUT / f"{v}-{i:02d}.wav"
        if not p.exists():
            p.write_bytes(ask(t, who)[0])
print("done", len(list(OUT.glob("S*.wav"))))
