"""Blind listening page: two versions side by side, text hidden until asked, then the moods.

python compare.py out.html old.pt[:SPEAKER] new.pt[:SPEAKER]
"""
import base64
import io
import json
import random
import sys

import soundfile as sf

from larynx import SR
from masri import Voice

TEXTS = """صباح الخير، نمت كويس؟
أنا جعان، تيجي ناكل كشري؟
العربية عطلت مني في الطريق.
فين المفتاح؟ كان هنا من شوية.
خلي بالك من نفسك وانت ماشي.
الحلقة دي هتعجبكم جدا.
مش مصدق إن ده حصل بجد!
احكيلي عملت إيه في الشغل النهارده.
القهوة دي أحسن قهوة شربتها في حياتي.
هنبدأ دلوقتي، ركزوا معايا.""".splitlines()
MOODS = [("عادي", "عادي"), ("فرح", "فرح"), ("غضب", "غضب"), ("حزن", "حزن"), ("خوف", "خوف"), ("حنية", "حنية"), ("همس", "همس")]
VOICE_LINE = "الحلقة دي هتعجبكم جدا، ركزوا معايا."
MOOD_LINE = "أنا مش عارف أقولك إيه بصراحة."

PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>القديم والجديد</title>
<style>
body{font-family:"Segoe UI",Tahoma,sans-serif;font-size:17px;line-height:1.7;max-width:820px;margin:0 auto;padding:24px;color:#1d2329;background:#fff}
h1{font-size:28px;margin:0 0 6px}h2{font-size:22px;margin:36px 0 4px}
.s{border-top:1px solid #cfd6dc;padding:14px 0 8px}
.t{font-size:20px;font-weight:600;min-height:34px;margin:0 0 6px}
.r{display:grid;grid-template-columns:70px minmax(170px,1fr) auto;gap:10px;align-items:center;margin:8px 0}
audio{width:100%;height:38px}
button{font:inherit;font-size:15px;padding:4px 12px;border:1px solid #98a3ad;background:#fff;color:inherit;border-radius:4px;cursor:pointer}
button.on{background:#1f5f8b;border-color:#1f5f8b;color:#fff}
#sum{border-top:1px solid #cfd6dc;padding-top:14px;font-weight:600}
@media(max-width:620px){.r{grid-template-columns:1fr;gap:4px}}
</style></head><body>
<h1>القديم والجديد</h1>
<p>كل جملة ليها صوتين، واحد من النسخة القديمة وواحد من الجديدة، ومتلخبطين. اسمع الأول من غير ما تشوف الجملة، وقيّم كل صوت، وبعدين اكشفها.</p>
<div id="a"></div>
<h2>المشاعر</h2>
<p>نفس الجملة بكل المشاعر، من النسخة الجديدة: <b>MOODLINE</b></p>
<div id="m"></div>
<h2>الأصوات</h2>
<p>ناس مش موجودين، متولدين بتغيير النغمة وحجم الفم: <b>VOICELINE</b></p>
<div id="v"></div>
<p id="sum"></p>
<p>اتدرب على ArzEn Speech Corpus (Hamed, Vu, Abdennadher, LREC 2020)، رخصة CC BY-SA 4.0.</p>
<script>
const D=/*DATA*/null,V={'مفهوم':2,'نص نص':1,'مش مفهوم':0},W={'واصل':1,'مش واصل':0},pick={};
function row(name,src,opts,key){
  const r=document.createElement('div');r.className='r';
  const l=document.createElement('span');l.textContent=name;
  const a=document.createElement('audio');a.controls=true;a.src='data:audio/wav;base64,'+src;
  a.onplay=()=>document.querySelectorAll('audio').forEach(o=>{if(o!==a)o.pause()});
  const b=document.createElement('span');
  for(const v in opts){const k=document.createElement('button');k.textContent=v;
    k.onclick=()=>{b.querySelectorAll('button').forEach(o=>o.classList.toggle('on',o===k));pick[key]=opts[v];total()};b.append(k,' ')}
  r.append(l,a,b);return r}
function total(){
  const s={old:[],new:[],mood:[],voice:[]};
  for(const k in pick)s[k.split('-')[0]].push(pick[k]);
  const p=q=>q.length?Math.round(100*q.reduce((x,y)=>x+y,0)/q.length/2)+'%':'لسه';
  window.result={pick};
  const done=s.old.length+s.new.length;
  document.getElementById('sum').textContent=done<2*D.pairs.length?'قيّمت '+done+' من '+2*D.pairs.length
    :'وضوح القديم '+p(s.old)+'، ووضوح الجديد '+p(s.new)+(s.mood.length?'، والمشاعر الواصلة '+s.mood.filter(x=>x).length+' من '+s.mood.length:'')}
D.pairs.forEach((q,i)=>{
  const s=document.createElement('div');s.className='s';
  const t=document.createElement('div');t.className='t';
  const h=document.createElement('button');h.textContent='اكشف الجملة '+(i+1);h.onclick=()=>{t.textContent=q.text};
  t.append(h);s.append(t);
  q.clips.forEach((c,j)=>s.append(row('صوت '+(j+1),c.wav,V,c.who+'-'+i)));
  document.getElementById('a').append(s)});
D.moods.forEach((q,i)=>document.getElementById('m').append(row(q.name,q.wav,W,'mood-'+i)));
D.voices.forEach((q,i)=>document.getElementById('v').append(row(q.name,q.wav,{'عاجبني':1,'مش عاجبني':0},'voice-'+i)));
total();
</script></body></html>"""


def wav(y):
    b = io.BytesIO()
    sf.write(b, y, SR, format="WAV", subtype="PCM_16")
    return base64.b64encode(b.getvalue()).decode()


out, old, new = sys.argv[1:4]
KN = {"v1": dict(guide=3.0, calm=0.4, pace=0.8), "": dict(guide=3.0, calm=0.25, pace=0.7)}
load = lambda n: Voice("cpu", n.partition(":")[0], n.partition(":")[2] or None, **KN["v1" if "_v1" in n else ""])
a, b = load(old), load(new)
rng, data = random.Random(12), {"pairs": [], "moods": [], "voices": []}
for i, t in enumerate(TEXTS[:6]):
    q = [{"who": "old", "wav": wav(a.render(t, seed=i)[0])}, {"who": "new", "wav": wav(b.render(t, seed=i)[0])}]
    rng.shuffle(q)
    data["pairs"].append({"text": t, "clips": q})
for name, tag in MOODS:
    data["moods"].append({"name": name, "wav": wav(b.render(f"[{tag}] {MOOD_LINE}", seed=3)[0])})
for name in ("راجل", "تخين", "شاب", "ست", "عجوز"):
    data["voices"].append({"name": name, "wav": wav(b.render(f"[{name}] {VOICE_LINE}", seed=5)[0])})
html = PAGE.replace("MOODLINE", MOOD_LINE).replace("VOICELINE", VOICE_LINE).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(out, "w", encoding="utf-8").write(html)
print("written", round(len(html) / 1e6, 1), "MB")
