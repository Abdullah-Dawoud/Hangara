"""Listening page: our old engine beside the new road, video clips, and the g question."""
import base64
import io
import json
import sys

import soundfile as sf

from geem import CLIPS
from judge import load
from masri import ROOT, Voice
from tune import LINES

D = ROOT / "data"
raw = lambda p: base64.b64encode(p.read_bytes()).decode()


def wav(y, sr):
    b = io.BytesIO()
    sf.write(b, y, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(b.getvalue()).decode()


old = Voice()
pairs = [{"t": LINES[i], "c": [["القديم", wav(old.render(LINES[i], seed=i)[0], 16000)], ["الجديد", raw(D / f"spell12/plain-{i:02d}.wav")]]} for i in (0, 1, 4, 9)]
names = {"video": "بداية فيديو", "ad": "إعلان", "deep": "حكاية بصوت تخين", "laugh": "ضحكة في النص", "sigh": "تنهيدة في الأول"}
clips = [{"t": CLIPS[k][1].replace("<laugh>", "(ضحكة)").replace("<sigh>", "(تنهيدة)"), "c": [[n, raw(D / f"geem/{k}.wav")]]} for k, n in names.items()]
geem = [{"t": t, "c": [["طريقة 1", raw(D / f"geem/jeem_{i}.wav")], ["طريقة 2", raw(D / f"geem/latin_{i}.wav")]]} for i, t in enumerate(("الفيلم ده عجبني جدا بصراحة.", "إحنا كنا في الجامعة مع بعض زمان، والراجل كان جنبنا."))]
PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>الصوت الجديد</title>
<style>
body{font-family:"Segoe UI",Tahoma,sans-serif;font-size:17px;line-height:1.7;max-width:760px;margin:0 auto;padding:24px;color:#1d2329;background:#fff}
h1{font-size:28px;margin:0 0 6px}h2{font-size:22px;margin:36px 0 4px}
.s{border-top:1px solid #cfd6dc;padding:12px 0}
.t{font-size:19px;font-weight:600;margin:0 0 6px}
.r{display:grid;grid-template-columns:130px 1fr;gap:12px;align-items:center;margin:8px 0}
audio{width:100%;height:38px}
small{color:#56616b}
@media(max-width:560px){.r{grid-template-columns:1fr;gap:2px}}
</style></head><body>
<h1>الصوت الجديد</h1>
<p>ابدأ بأول قسم. القديم هو محركي اللي رفضته، والجديد هو الطريق اللي عايز أكمل فيه.</p>
<h2>القديم والجديد</h2><div id="pairs"></div>
<h2>كلام فيديوهات</h2><div id="clips"></div>
<h2>الجيم المصرية</h2><p>أنهي طريقة الجيم فيها مصرية أكتر؟</p><div id="geem"></div>
<p><small>كل الأصوات هنا متولدة بالذكاء الاصطناعي. الجديد من نموذج Supertonic 3 برخصة OpenRAIL-M. القديم اتدرب على ArzEn (CC BY-SA 4.0).</small></p>
<script>
const D=/*DATA*/null;
for(const k in D)D[k].forEach(q=>{
  const s=document.createElement('div');s.className='s';
  const t=document.createElement('div');t.className='t';t.textContent=q.t;s.append(t);
  q.c.forEach(([n,w])=>{const r=document.createElement('div');r.className='r';const l=document.createElement('span');l.textContent=n;
    const a=document.createElement('audio');a.controls=true;a.src='data:audio/wav;base64,'+w;
    a.onplay=()=>document.querySelectorAll('audio').forEach(o=>{if(o!==a)o.pause()});r.append(l,a);s.append(r)});
  document.getElementById(k).append(s)});
</script></body></html>"""
html = PAGE.replace("/*DATA*/null", json.dumps({"pairs": pairs, "clips": clips, "geem": geem}, ensure_ascii=False))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("written", round(len(html) / 1e6, 1), "MB")
