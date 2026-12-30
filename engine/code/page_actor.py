"""Listening page for the acting body: old masks against it, lines of their own, a feeling that grows, one small scene,
and the word memory with no neural network at all. Usage: page_actor.py out.html [memory sentence numbers]"""
import base64
import io
import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import sfx
from base_lines import LINES, OUT as FLAT, SAME
from body import act
from mask import wear
from masri import ROOT
from rival import ask
from tune import LINES as TEST

sys.stdout.reconfigure(encoding="utf-8")
NAME = {"angry": "غضبان", "sad": "حزين وبيعيّط", "happy": "فرحان", "scared": "مرعوب", "tender": "حنين", "whisper": "بيهمس",
        "surprised": "متفاجئ", "sarcastic": "بيتريق"}
RISE = "أنا ساكت من بدري، وبقول معلش، بس انت زودتها خالص، وأنا مش هسكت تاني!"
SCENE = [("في حد بره عند الباب!", "scared"), ("وطي صوتك، حد يسمعنا.", "whisper")]


def flat(name, text, who="Male"):
    p = FLAT / f"{name}.wav"
    if not p.exists():
        p.write_bytes(ask(text, who)[0])
    return sf.read(p)


def ogg(y, sr):
    y = y / max(1, np.abs(y).max() / 0.97)
    b = io.BytesIO()
    with sf.SoundFile(b, "w", sr, 1 if y.ndim < 2 else 2, format="OGG", subtype="VORBIS") as o:
        for i in range(0, len(y), 4096):
            o.write(y[i: i + 4096])
    return base64.b64encode(b.getvalue()).decode()


def even(y):                                                     # same loudness for a fair comparison
    return y * 0.09 / np.sqrt((y ** 2).mean())


y, sr = flat("m-same", SAME)
same = [["same-flat", "من غير إحساس (الأصل)", [["", ogg(even(y), sr)]]]]
for k in NAME:
    new = act(y, sr, k)
    old = [["القديم", ogg(even(wear(y, sr, "man", k)), sr)]] if k in ("angry", "sad", "happy", "scared", "tender", "whisper") else []
    same.append([f"same-{k}", NAME[k], old + [["الجديد", ogg(even(new), sr)]]])
own = []
for i, k in enumerate(NAME):
    w = "mf"[i % 2]
    own.append([f"own-{k}", f"{NAME[k]}: {LINES[k]}", [["", ogg(act(*sf.read(FLAT / f"{w}-{k}.wav"), k), sr)]]])
y, sr = flat("m-rise", RISE)
grow = [["rise", RISE, [["", ogg(act(y, sr, "angry", start=0.0, end=1.35), sr)]]]]
a, b = (resample_poly(act(*flat(f"m-scene{i}", t), k), 147, 80) for i, (t, k) in enumerate(SCENE))
ev = [(0.0, "wind", dict(dur=11, gain=0.35)), (0.3, "heart", dict(dur=5, gain=0.7)), (0.8, "creak", dict(gain=0.45, far=0.5, pan=0.5)),
      (2.2, "knock", dict(gain=0.8, pan=0.5)), (3.0 + len(a) / 44100 + 0.4, "knock", dict(gain=1.0, pan=0.5, seed=2)),
      (4.6 + len(a) / 44100 + len(b) / 44100, "thunder", dict(gain=0.9))]
s = sfx.scene(ev, [(3.0, a * 1.5), (3.0 + len(a) / 44100 + 1.5, b * 1.5)])
play = [["scene", "مشهد كامل من طلب واحد: ريح، قلب، باب، خبط، رعد، وتمثيل", [["", ogg(s, 44100)]]]]
mem = []
if sys.argv[2:]:
    from memory import Memory
    M = Memory()
for q in sys.argv[2:]:                                           # "7" or "7:happy"
    i, _, k = q.partition(":")
    x, r = M.say(TEST[int(i)], k or "normal")
    mem.append([f"mem-{q}", (NAME[k] + ": " if k else "") + TEST[int(i)], [["", ogg(x, r)]]])
data = [
    ["نفس الجملة، كل المشاعر", f"«{SAME}» القديم هو اللي ما عجبكش، والجديد هو جسم الممثّل.", same],
    ["كل إحساس بجملته", "هنا الكلام نفسه لايق على الإحساس.", own],
    ["إحساس بيكبر جوه الجملة", "بيبدأ هادي ويخلص منفجر.", grow],
    ["صوت ومؤثرات مع بعض", "كله معادلات على كلام، من غير أي تسجيل مؤثرات.", play],
]
if mem:
    data.append(["من غير أي موديل خالص", "كلام متركّب من ذاكرة كلمات صغيرة. دي أول نسخة ولسه فيها غلط، اسمعها كاتجاه مش كنتيجة نهائية.", mem])
PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>جسم الممثّل</title>
<style>
body{font-family:"Segoe UI",Tahoma,sans-serif;font-size:17px;line-height:1.7;max-width:860px;margin:0 auto;padding:24px 24px 80px;color:#1d2329;background:#fff}
h1{font-size:28px;margin:0 0 6px}h2{font-size:22px;margin:34px 0 2px}
.r{border-top:1px solid #cfd6dc;padding:12px 0}
.h{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between}
.t{font-size:18px;font-weight:600;flex:1 1 300px}
.p{display:flex;flex-wrap:wrap;gap:8px 16px;margin-top:6px}.p label{flex:1 1 300px;min-width:0;color:#56616b;font-size:15px}
audio{width:100%;height:38px;display:block}
.b{display:flex;gap:4px}
.b button{font:inherit;font-size:16px;width:36px;height:36px;border:1px solid #98a3ad;border-radius:6px;background:#fff;color:inherit;cursor:pointer}
.b button.on{background:#1f5f8b;border-color:#1f5f8b;color:#fff}
#sum{position:fixed;inset:auto 0 0 0;background:#1d2329;color:#fff;padding:10px 24px;text-align:center}
small{color:#56616b}
</style></head><body>
<h1>جسم الممثّل: أول نتيجة</h1>
<p>قيّم الجديد: 1 يعني وحش و5 يعني ممتاز. اسمع بسماعة لو تقدر.</p>
<div id="a"></div>
<p><small>كل الأصوات متولدة بالكمبيوتر، ومفيش صوت شخص حقيقي. القراءة العادية قبل التمثيل من tiny-voca-neural-egyptian لأحمد وصفي، رخصة Apache 2.0. التمثيل والنفس والضحك والمؤثرات معادلات من شغلنا.</small></p>
<div id="sum"></div>
<script>
const D=/*DATA*/null;let pick={};try{pick=JSON.parse(localStorage.getItem('actor-1')||'{}')}catch(e){}
const N=D.reduce((n,s)=>n+s[2].length,0),sum=()=>{const v=Object.values(pick);document.getElementById('sum').textContent=v.length?`قيّمت ${v.length} من ${N}، والمتوسط ${(v.reduce((a,b)=>a+b,0)/v.length).toFixed(1)} من 5`:`لسه ما قيّمتش حاجة من ${N}`};
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x)e.textContent=x;return e};
D.forEach(([h,p,rows])=>{const s=el('section');s.append(el('h2','',h),el('p','',p));
  rows.forEach(([id,t,ws])=>{const r=el('div','r'),q=el('div','h'),b=el('div','b'),l=el('div','p');
    for(let i=1;i<=5;i++){const k=el('button',pick[id]===i?'on':'',String(i));k.setAttribute('aria-label',`${t}: ${i} من 5`);
      k.onclick=()=>{pick[id]=i;b.querySelectorAll('button').forEach(o=>o.classList.toggle('on',o===k));try{localStorage.setItem('actor-1',JSON.stringify(pick))}catch(e){}sum()};b.append(k)}
    q.append(el('div','t',t),b);
    ws.forEach(([n,w])=>{const u=el('audio'),g=el('label','',n);u.controls=true;u.src='data:audio/ogg;base64,'+w;u.setAttribute('aria-label',t+' '+n);
      u.onplay=()=>document.querySelectorAll('audio').forEach(o=>{if(o!==u)o.pause()});g.append(u);l.append(g)});
    r.append(q,l);s.append(r)});document.getElementById('a').append(s)});
sum();
</script></body></html>"""
import os
if os.environ.get("CHECK"):
    from tune import Listener
    d = lambda x, r: resample_poly(x, 16000, r)
    for n, h in zip(["rise", "scene"], Listener()([d(act(y, sr, "angry", start=0.0, end=1.35), sr), d(s.mean(1), 44100)])):
        print("heard in", n, "->", h)
html = PAGE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("written %.1f MB, %d rows" % (len(html) / 1e6, sum(len(q[2]) for q in data)), "scene %.1fs" % (len(s) / 44100))
