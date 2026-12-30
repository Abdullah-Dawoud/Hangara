"""Ask the public ZONOS3-Mini demo (Apache-2.0 model) for an acted Egyptian line.

The model has learned emotion "directions" (angry, sad, scared ...), so the acting is
made while speaking, not bent afterwards. Voice = a clip we give it (our own synthetic one).
"""
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOST = "https://zyphra-zonos3-mini.hf.space"
DATA = Path(__file__).resolve().parent.parent / "data"


def ask(text, clip, controls=None, mode="embedding", seed=1, **more):
    body = {
        "text": text, "language": "ar", "stream": False, "format": "wav", "seed": seed,
        "speaker_mode": mode, "speaker_audio_name": Path(clip).name,
        "speaker_audio_base64": base64.b64encode(Path(clip).read_bytes()).decode(),
        "controls": controls or None, **more,
    }
    req = urllib.request.Request(HOST + "/v2/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=180).read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code}: {e.read()[:400].decode('utf-8', 'replace')}") from None


if __name__ == "__main__":
    out = DATA / "zonos"
    out.mkdir(exist_ok=True)
    clip = DATA / "rival" / "ad.wav"
    line = "انت بتعمل ايه هنا دلوقتي؟ أنا قلت لك ما تجيش!"
    for name, controls in [("normal", None), ("angry", {"emotions.angry": 4}), ("sad", {"emotions.sad": 4})]:
        t = time.time()
        try:
            wav = ask(line, clip, controls)
            (out / f"t-{name}.wav").write_bytes(wav)
            print(name, len(wav), f"{time.time() - t:.1f}s")
        except Exception as e:
            print(name, "ERR", e)
            sys.exit(0)
