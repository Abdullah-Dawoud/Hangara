"""One list of events draws the picture and makes the sound. Then every effect alone."""
import base64
import io
import json
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from mask import wear
from masri import ROOT
from sfx import FX, SR, make, scene

y, sr = sf.read(ROOT / "data/rival/deep.wav")
y = resample_poly(wear(y if y.ndim < 2 else y.mean(1), sr, "deep"), SR // 300, sr // 300)          # the small Egyptian voice wearing the deep mask
y = (y if y.ndim < 2 else y.mean(1)) / np.abs(y).max() * 0.75
cut = lambda a, b: y[int(a * SR) : int(b * SR)] * np.minimum(1, np.minimum(np.arange(int(b * SR) - int(a * SR)), np.arange(int(b * SR) - int(a * SR))[::-1]) / 400)
voice = [(1.5, cut(0, 1.0)), (2.9, cut(1.38, 3.6)), (9.2, cut(3.9, 4.65)), (10.9, cut(4.93, 6.1))]
walk = [(4.6 + 0.56 * i, "steps", dict(dur=0.65, pan=-0.8 + 0.14 * i, gain=0.5 + 0.03 * i, far=max(0, 0.3 - 0.05 * i), seed=i)) for i in range(8)]
events = [(0, "rain", dict(dur=15.5, gain=0.3)), (0, "wind", dict(dur=15, gain=0.3)), *walk,
          (10.0, "thunder", dict(dur=5, gain=0.95)), (12.1, "creak", dict(dur=1.7, gain=0.6, pan=0.4, size=1.2)), (14.1, "boom", dict(gain=0.8, size=1.3))]
t = time.time()
mix = scene(events, voice)
made = time.time() - t


def wav(x):
    b = io.BytesIO()
    with sf.SoundFile(b, "w", SR, 2, format="OGG", subtype="VORBIS") as o:      # in pieces: one long write crashes the encoder
        for i in range(0, len(x), 4096):
            o.write(x[i : i + 4096])
    return base64.b64encode(b.getvalue()).decode()


NAMES = dict(whoosh="هوا سريع", boom="انفجار سينما", riser="تصاعد توتر", glass="إزاز بيتكسر", metal="خبطة معدن", knock="خبط على باب", creak="باب بيزيّق", steps="خطوات", rain="مطر", wind="هوا", sea="بحر",
             fire="نار", thunder="رعد", heart="دقات قلب", pop="بوب", coin="عملة", sparkle="لمعة سحر", laser="ليزر", typing="كتابة كيبورد", engine="موتور عربية", bird="عصفور")
data = {"mix": wav(mix), "dur": len(mix) / SR, "ev": [[a, n, k.get("pan", 0)] for a, n, k in events], "fx": [[NAMES[k], wav(make(k))] for k in FX]}
PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>مشهد من المعادلات</title>
<style>
body{font-family:"Segoe UI",Tahoma,sans-serif;font-size:17px;line-height:1.7;max-width:820px;margin:0 auto;padding:24px;color:#1d2329;background:#fff}
h1{font-size:28px;margin:0 0 6px}h2{font-size:22px;margin:32px 0 8px}
canvas{width:100%;display:block;background:#0b1220;border-radius:6px}
#play{font:inherit;font-weight:600;padding:8px 22px;margin:12px 0;border:0;border-radius:6px;background:#1f5f8b;color:#fff;cursor:pointer}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px}
#g button{font:inherit;font-size:16px;padding:10px 6px;border:1px solid #98a3ad;border-radius:6px;background:#fff;color:inherit;cursor:pointer}
#g button.on{background:#1f5f8b;border-color:#1f5f8b;color:#fff}
small{color:#56616b}
</style></head><body>
<h1>مشهد من المعادلات</h1>
<p>قايمة أحداث واحدة بترسم الصورة وبتعمل الصوت، فالرعد بيضرب مع البرق بالظبط. المؤثرات كلها معادلات، من غير ولا ملف صوت.</p>
<canvas id="c" width="1280" height="640"></canvas>
<button id="play">شغّل المشهد</button>
<h2>كل مؤثر لوحده</h2><div id="g"></div>
<p><small>المؤثرات وصوت الراوي متولدين بالكمبيوتر. صوت الراوي من tiny-voca-neural-egyptian برخصة Apache 2.0.</small></p>
<script>
const D=/*DATA*/null,c=document.getElementById('c'),x=c.getContext('2d'),W=1280,H=640;
const mk=b=>{const a=new Audio('data:audio/ogg;base64,'+b);return a},mix=mk(D.mix),btn=document.getElementById('play');
const at=n=>D.ev.filter(e=>e[1]===n).map(e=>e[0]),st=at('steps'),th=at('thunder')[0],cr=at('creak')[0],bo=at('boom')[0];
const drops=[...Array(260)].map((_,i)=>[(i*733)%W,(i*379)%H,.6+(i%7)/10]),ease=v=>{v=Math.max(0,Math.min(1,v));return v*v*(3-2*v)};
let all=[];
function draw(t){
  const fl=t>=th?Math.exp(-(t-th)*3)*(Math.sin((t-th)*55)>-.3?1:.35):0,open=ease((t-cr)/1.5);
  const sky=x.createLinearGradient(0,0,0,H);sky.addColorStop(0,`rgb(${11+190*fl},${18+195*fl},${32+205*fl})`);sky.addColorStop(1,`rgb(${28+120*fl},${38+125*fl},${58+130*fl})`);
  x.fillStyle=sky;x.fillRect(0,0,W,H);
  if(fl>.25){x.strokeStyle='#fff';x.lineWidth=5;x.beginPath();x.moveTo(330,0);[[300,70],[345,120],[295,200],[335,250],[290,330]].forEach(p=>x.lineTo(...p));x.stroke()}
  [[0,170,210],[190,110,170],[380,210,190],[590,140,150]].forEach(([a,h,w],i)=>{x.fillStyle=`rgb(${16+45*fl},${23+48*fl},${37+52*fl})`;x.fillRect(a,H-120-h-140,w,h+140);
    for(let k=0;k<6;k++)if((k*5+i*3)%7<2){x.fillStyle='rgba(255,205,110,.75)';x.fillRect(a+24+(k%3)*52,H-230-h+Math.floor(k/3)*70+20,22,30)}});
  x.fillStyle=`rgb(${22+50*fl},${29+52*fl},${43+55*fl})`;x.fillRect(840,110,440,H-230);
  x.fillStyle=`rgb(${35+45*fl},${42+45*fl},${55+45*fl})`;x.fillRect(0,H-120,W,120);
  if(open>0){const g=x.createLinearGradient(1000,H-120,700,H);g.addColorStop(0,`rgba(255,200,110,${.7*open})`);g.addColorStop(1,'rgba(255,200,110,0)');x.fillStyle=g;x.beginPath();x.moveTo(980,H-120);x.lineTo(1100,H-120);x.lineTo(1000,H);x.lineTo(620,H);x.fill()}
  x.fillStyle=open>0?'#ffce7a':'#0c1019';x.fillRect(980,270,120,H-390);
  x.fillStyle='#5a3823';x.beginPath();const dw=120*(1-.82*open);x.moveTo(1100,270);x.lineTo(1100-dw,270-18*open);x.lineTo(1100-dw,H-120+22*open);x.lineTo(1100,H-120);x.fill();
  x.fillStyle='#d9b26a';x.beginPath();x.arc(1100-dw*.85,400,6,0,7);x.fill();
  let n=st.filter(s=>s<=t).length,p=n?Math.min(1,(t-st[n-1])/.5):0,px=130+(n?((n-1)+ease(p))*88:0),sw=n&&n<=st.length?Math.sin(Math.PI*p)*(n%2?1:-1)*30:0,by=H-88;
  x.strokeStyle=x.fillStyle=fl>.3?'#10151f':'#05080e';x.lineCap='round';x.lineWidth=17;
  x.beginPath();x.moveTo(px,by-95);x.lineTo(px-sw,by);x.moveTo(px,by-95);x.lineTo(px+sw,by);x.stroke();
  x.beginPath();x.moveTo(px-20,by-195);x.lineTo(px+20,by-195);x.lineTo(px+30,by-70);x.lineTo(px-30,by-70);x.fill();x.beginPath();x.arc(px,by-216,20,0,7);x.fill();
  x.lineWidth=6;x.beginPath();x.moveTo(px+14,by-165);x.lineTo(px+22,by-285);x.stroke();x.beginPath();x.arc(px+22,by-275,75,Math.PI,0);x.fill();
  st.forEach((s,i)=>{const a=t-s;if(a>0&&a<.5){x.strokeStyle=`rgba(190,215,240,${.8*(1-a*2)})`;x.lineWidth=3;x.beginPath();x.ellipse(130+(i+1)*88-20,by+6,20+80*a,5+18*a,0,0,7);x.stroke()}});
  x.strokeStyle='rgba(175,200,225,.4)';x.lineWidth=2;x.beginPath();drops.forEach(([a,b,v])=>{const y=(b+t*900*v)%(H+40)-20,z=(a-t*120*v%W+W)%W;x.moveTo(z,y);x.lineTo(z-4,y+22*v)});x.stroke();
  if(t>=bo){const a=ease((t-bo)/.08);x.fillStyle=`rgba(0,0,0,${.88*a})`;x.fillRect(0,0,W,H);x.fillStyle='#fff';x.font='700 92px "Segoe UI",Tahoma';x.textAlign='center';x.save();x.translate(W/2,H/2+30);const z=1+.25*Math.exp(-(t-bo)*6);x.scale(z,z);x.fillText('الباب',0,0);x.restore()}
}
function loop(){draw(mix.currentTime);if(!mix.paused&&!mix.ended)requestAnimationFrame(loop)}
const stop=()=>{all.forEach(([a,b])=>{a.pause();b.classList.remove('on')});mix.pause()};
btn.onclick=()=>{const p=mix.paused;stop();if(p){if(mix.currentTime>D.dur-1)mix.currentTime=0;mix.play()}};
mix.onplay=()=>{btn.textContent='وقّف';loop()};mix.onpause=mix.onended=()=>{btn.textContent='شغّل المشهد'};
D.fx.forEach(([n,w])=>{const b=document.createElement('button'),a=mk(w);b.textContent=n;a.onended=()=>b.classList.remove('on');
  b.onclick=()=>{const p=a.paused;stop();if(p){a.currentTime=0;a.play();b.classList.add('on')}};all.push([a,b]);document.getElementById('g').append(b)});
draw(0);
</script></body></html>"""
html = PAGE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
open(sys.argv[1], "w", encoding="utf-8").write(html)
print("scene %.1fs made in %.1fs, peak %.2f, page %.1f MB" % (len(mix) / SR, made, np.abs(mix).max(), len(html) / 1e6))
for a, b in ((0, 1.4), (1.5, 5.4), (5.5, 9), (10, 10.8), (10.9, 12), (12.2, 13.8), (14.1, 15)):
    print(a, b, "%.1f dB" % (20 * np.log10(np.sqrt((mix[int(a * SR) : int(b * SR)] ** 2).mean()))))
