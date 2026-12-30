"""Talk to the MCP server the way an agent does, then measure what came out."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")
here = Path(__file__).parent
s = subprocess.Popen([sys.executable, str(here / "masri_mcp.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
n = 0


def ask(method, **p):
    global n
    n += 1
    s.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": p}, ensure_ascii=False) + "\n")
    s.stdin.flush()
    r = json.loads(s.stdout.readline())
    assert r["id"] == n
    return r


print("init", ask("initialize", protocolVersion="2025-06-18")["result"]["serverInfo"])
s.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
tools = ask("tools/list")["result"]["tools"]
print("tools", [t["name"] for t in tools], "definition size", len(json.dumps(tools, ensure_ascii=False)), "characters")
print("unknown method:", ask("nope")["error"])
line = "طيب إنت بتحب تسمع أغاني إيه؟"
with tempfile.TemporaryDirectory() as d:
    for mood in ("normal", "happy", "angry", "sad", "whisper"):
        t = time.time()
        r = ask("tools/call", name="say", arguments={"text": f"[{mood}] {line}", "file": f"{d}/{mood}.wav"})["result"]
        dt = time.time() - t
        y, sr = sf.read(f"{d}/{mood}.wav")
        f0, _ = pw.dio(y, sr)
        v = f0[f0 > 0]
        print("%-8s %.1fs made in %.1fs | median pitch %s Hz | voiced %.0f%% | loudness %.0f dB" % (
            mood, len(y) / sr, dt, "%.0f" % np.median(v) if len(v) else "none", 100 * (f0 > 0).mean(), 20 * np.log10(np.sqrt((y ** 2).mean()))))
    r = ask("tools/call", name="say", arguments={"text": "[whisper] تعالى هنا [0.4] [happy p+1 s1.1] كسبنا! [laugh] [blah]", "file": f"{d}/mix"})["result"]
    print("mixed reply:", r["content"][0]["text"].replace(d, "..."))
    r = ask("tools/call", name="say", arguments={"text": "[0.5]x", "file": f"{d}/mix"})["result"]
    print("same name again:", r["content"][0]["text"].replace(d, "..."))
    print("empty text:", ask("tools/call", name="say", arguments={"text": "[happy]"})["result"])
s.stdin.close()
s.wait(10)
