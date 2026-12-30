"""Are the words still understood on top of the effects, and does the tool answer an agent properly?"""
import json
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from masri import ROOT

sys.stdout.reconfigure(encoding="utf-8")
O = ROOT / "film/out"
mix, sr = sf.read(O / "mix.wav")
v, _ = sf.read(O / "voice.wav")
e, _ = sf.read(O / "effects.wav")
L = json.loads((O / "timeline.json").read_text(encoding="utf-8"))["items"]
db = lambda x: 10 * np.log10((x ** 2).mean() + 1e-9)
from tune import Listener, score
S = [q for q in L if "say" in q]
cut = lambda y, q: y[int(q["start"] * sr): int(q["end"] * sr)]
E = Listener()
for n, y in (("voice alone", v), ("mix", mix)):
    print(n, score([q["say"] for q in S], E([resample_poly(np.pad(cut(y, q).mean(1), 9000), 160, 441) for q in S])).round(1))
h = E([resample_poly(np.pad(cut(mix, q).mean(1), 9000), 160, 441) for q in S])
for q, a, w in zip(S, h, score([q["say"] for q in S], h)):
    print("%-6s voice %.0f dB over effects %.0f dB  wrong in the mix %.1f%%  %s" % (q["who"], db(cut(v, q)), db(cut(e, q)), w, a if w else ""))
for q in L:
    if "fx" in q:
        print("%-10s mix there %.0f dB, peak %.2f" % (q["id"], db(mix[int(q["start"] * sr): int((q["start"] + 1) * sr)]), np.abs(cut(mix, q)).max()))
print("highest peak %.3f, samples at the ceiling %d" % (np.abs(mix).max(), (np.abs(mix) > 0.975).sum()))
ask = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
       {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "studio", "arguments": {"out": str(ROOT / "data/mcp"), "items": [
           {"id": "c", "fx": "engine", "at": 0, "dur": 2, "path": [[0, -20, 4], [2, 20, 4]]}, {"fx": {"of": "ting", "size": 2}, "at": "@c.end+0.2"}, {"who": "nour", "mood": "happy", "say": "أنا مبسوطة أوي النهارده! تعالوا بقى أحكي لكم اللي حصل.", "at": "@c+0.5"}]}}},
       {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "studio", "arguments": {"out": "x", "items": [{"fx": "explozion"}]}}}]
r = subprocess.run([sys.executable, str(ROOT / "code/studio_mcp.py")], input="\n".join(json.dumps(q) for q in ask), capture_output=True, text=True, encoding="utf-8")
R = [json.loads(s) for s in r.stdout.splitlines()]
print("tool text: %d letters" % len(json.dumps(R[1]["result"], ensure_ascii=False)))
print(R[2], R[3], r.stderr[-300:] if len(R) < 4 else "")
