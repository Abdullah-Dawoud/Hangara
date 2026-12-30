import glob, os, numpy as np, soundfile as sf
def m(x):
    T=len(x)//160; fr=np.sqrt((x[:T*160].reshape(T,160)**2).mean(1)+1e-12); db=20*np.log10(fr)
    return np.percentile(db,90)-np.percentile(db,5)
def hi(x):
    n=len(x)//1024*1024; s=(np.abs(np.fft.rfft(x[:n].reshape(-1,1024)*np.hanning(1024)))**2).mean(0); f=np.arange(513)*16000/1024
    return 10*np.log10(s[(f>5000)&(f<7500)].mean()/s[(f>200)&(f<4000)].mean())
for p in sorted(glob.glob(r'C:\Users\Domain\egy-larynx\data\salamacast\*.wav')+glob.glob(r'C:\Users\Domain\egy-larynx\data\alaan\*.wav')):
    x,sr=sf.read(p); w=[x[i:i+96000] for i in range(0,len(x)-96000,96000)]
    print(os.path.basename(p), 'min %.1f'%(len(x)/sr/60), 'speech-to-background dB median %.1f worst10 %.1f'%(np.median([m(a) for a in w]),np.percentile([m(a) for a in w],10)), 'high band %.1f dB'%hi(x))
c=sorted(glob.glob(r'C:\Users\Domain\egy-larynx\data\arzen\clips\*.flac'))[::8]; X=[sf.read(p)[0] for p in c]
print('ArzEn I01', 'speech-to-background dB median %.1f worst10 %.1f'%(np.median([m(a) for a in X]),np.percentile([m(a) for a in X],10)), 'high band %.1f dB'%np.median([hi(a) for a in X if len(a)>2048]))