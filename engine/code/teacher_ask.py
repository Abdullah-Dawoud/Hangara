"""One request to the official VoxCPM2 demo: text + a description of the voice and mood -> address of the sound."""
import json
import urllib.request

HOST = "https://openbmb-voxcpm-demo.hf.space/"


def ask(text, how, cfg=2.0):
    q = json.dumps({"data": [text, how, None, False, "", cfg, False, False]}).encode()
    r = urllib.request.Request(HOST + "gradio_api/call/generate", q, {"Content-Type": "application/json"})
    e = json.load(urllib.request.urlopen(r, timeout=60))["event_id"]
    s = urllib.request.urlopen(f"{HOST}gradio_api/call/generate/{e}", timeout=240).read().decode()
    if "event: complete" not in s:
        raise RuntimeError(s[-300:])
    u = json.loads(s.split("event: complete")[1].split("data:", 1)[1].strip().splitlines()[0])[0]["url"]
    if not u.startswith(HOST):
        raise RuntimeError("unexpected address " + u)
    return u
