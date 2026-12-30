"""Rating page: the small Egyptian voice, its people and its moods, each with 1-5 buttons."""
import base64
import io
import json
import sys

import numpy as np
import soundfile as sf

from geem import CLIPS
from masri import ROOT
from tune import LINES
from try_masks import SAY

D = ROOT / "data"


def ogg(p):
    y, sr = sf.read(p)
    y = y if y.ndim < 2 else y.mean(1)
    y = y * min(0.95 / np.abs(y).max(), 0.09 / np.sqrt((y ** 2).mean())) if "whisper" not in p.stem else y * 0.045 / np.sqrt((y ** 2).mean())
    b = io.BytesIO()
    with sf.SoundFile(b, "w", sr, 1, format="OGG", subtype="VORBIS") as o:
        for i in range(0, len(y), 4096):
            o.write(y[i : i + 4096])
    return base64.b64encode(b.getvalue()).decode()


clean = lambda k: CLIPS[k][1].replace("<laugh> ", "").replace("<sigh> ", "")
WHO = {"man": "راجل", "woman": "ست", "deep": "تخين", "giant": "عملاق", "youth": "شاب", "old": "عجوز", "kid": "طفل"}
MOOD = {"normal": "عادي", "happy": "فرحان", "excited": "متحمس", "angry": "غضبان", "sad": "حزين", "scared": "خايف", "tender": "حنين", "whisper": "هامس"}
data = [
    ["نطق مصري", "ركّز على اللهجة: أي كلمة مش مصرية قلّل رقمها.", [[f"say-{k}", clean(k), ogg(D / f"rival/{k}.wav")] for k in ("video", "ad", "deep", "laugh")]
     + [[f"say-{n}", LINES[int(n[2:])], ogg(D / f"rival/{n}.wav")] for n in ("f-05", "m-06", "f-07")]],
    ["أصوات ناس", SAY["who"], [[f"who-{k}", v, ogg(D / f"masks/who-{k}.wav")] for k, v in WHO.items()]],
    ["مشاعر", SAY["mood"], [[f"mood-{k}", v, ogg(D / f"masks/mood-{k}.wav")] for k, v in MOOD.items()]],
]
PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>قيّم الصوت المصري</title>
<style>
body{font-family:"Segoe UI",Tahoma,sans-serif;font-size:17px;line-height:1.7;max-width:820px;margin:0 auto;padding:24px 24px 80px;color:#1d2329;background:#fff}
h1{font-size:28px;margin:0 0 6px}h2{font-size:22px;margin:34px 0 2px}
.r{border-top:1px solid #cfd6dc;padding:12px 0;display:grid;grid-template-columns:1fr auto;gap:6px 16px;align-items:center}
.t{grid-column:1/-1;font-size:18px;font-weight:600}
audio{width:100%;height:38px;min-width:0}
.b{display:flex;gap:4px}
.b button{font:inherit;font-size:16px;width:36px;height:36px;border:1px solid #98a3ad;border-radius:6px;background:#fff;color:inherit;cursor:pointer}
.b button.on{background:#1f5f8b;border-color:#1f5f8b;color:#fff}
#sum{position:fixed;inset:auto 0 0 0;background:#1d2329;color:#fff;padding:10px 24px;text-align:center}
small{color:#56616b}
@media(max-width:560px){.r{grid-template-columns:1fr}}
</style></head><body>
<h1>قيّم الصوت المصري</h1>
<p>1 يعني وحش و5 يعني ممتاز. أرقامك بتتحفظ في الصفحة لوحدها.</p>
<div id="a"></div>
<p><small>كل الأصوات متولدة بالذكاء الاصطناعي. الصوت الأساسي من tiny-voca-neural-egyptian لأحمد وصفي، رخصة Apache 2.0. تغيير الأصوات والمشاعر من شغلنا.</small></p>
<div id="sum"></div>
<script>
const D=/*DATA*/null;let pick={};try{pick=JSON.parse(localStorage.getItem('rate-1')||'{}')}catch(e){}
const N=D.reduce((n,s)=>n+s[2].length,0),sum=()=>{const v=Object.values(pick);document.getElementById('sum').textContent=v.length?`قيّمت ${v.length} من ${N}، والمتوسط ${(v.reduce((a,b)=>a+b,0)/v.length).toFixed(1)} من 5`:`لسه ما قيّمتش حاجة من ${N}`};
D.forEach(([h,p,rows])=>{const s=document.createElement('section'),a=document.createElement('h2'),q=document.createElement('p');a.textContent=h;q.textContent=p;s.append(a,q);
  rows.forEach(([id,t,w])=>{const r=document.createElement('div');r.className='r';const l=document.createElement('div');l.className='t';l.textContent=t;
    const u=document.createElement('audio');u.controls=true;u.src='data:audio/ogg;base64,'+w;u.onplay=()=>document.querySelectorAll('audio').forEach(o=>{if(o!==u)o.pause()});
    const b=document.createElement('div');b.className='b';for(let i=1;i<=5;i++){const k=document.createElement('button');k.textContent=i;k.setAttribute('aria-label',`${t}: ${i} من 5`);if(pick[id]===i)k.className='on';
      k.onclick=()=>{pick[id]=i;b.querySelectorAll('button').forEach(o=>o.classList.toggle('on',o===k));try{localStorage.setItem('rate-1',JSON.stringify(pick))}catch(e){}sum()};b.append(k)}
    r.append(l,u,b);s.append(r)});document.getElementById('a').append(s)});
sum();
</script></body></html>"""
html = PAGE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("written %.1f MB, %d clips" % (len(html) / 1e6, sum(len(s[2]) for s in data)))
