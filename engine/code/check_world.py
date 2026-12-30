"""Every thing in the world makes a sound, the same one each time, and movement is heard as physics says."""
import sys
import time

import numpy as np

from world import SR, W, mix, names, place, sound

sys.stdout.reconfigure(encoding="utf-8")
CASES = [(n, {}) for n in W] + [("hit", dict(mat=m)) for m in ("metal", "glass", "bell", "body", "drum")] + [
    ("walk", dict(ground=g)) for g in ("gravel", "snow", "wood", "water", "grass")] + [("door", dict(how="slam")), ("door", dict(how="knock")),
    ("water", dict(how="drip")), ("water", dict(how="splash")), ("rain", dict(on="umbrella")), ("sword", dict(clash=False)),
    ([dict(kind="noise", f=[[0, 300], [1, 4000]], amp=[[0, 0], [.8, 1], [1, 0]], dur=1), dict(kind="hit", mat="bell", at=0.8, dur=1.5)], {})]
bad = 0
for n, k in CASES:
    t = time.time()
    y = sound(n, **k)
    t = time.time() - t
    ok = np.isfinite(y).all() and y.shape[1] == 2 and 0.3 < np.abs(y).max() <= 1 and np.allclose(y, sound(n, **k))
    bad += not ok
    X = np.abs(np.fft.rfft(y.mean(1))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    c = np.cumsum(X) / X.sum()
    j = np.abs(np.diff(y.mean(1))).max()
    print("%-34s %4.1fs in %.2fs  energy %5.0f..%5.0f Hz  sides %.2f  end %.4f %s" % (
        (n if isinstance(n, str) else "layers") + " " + str(k or ""), len(y) / SR, t, f[np.searchsorted(c, .1)], f[np.searchsorted(c, .9)],
        np.corrcoef(y[:, 0], y[:, 1])[0, 1], np.abs(y[-50:]).max(), "ok" if ok else "BAD"))
# a 1000 Hz tone passing at 30 m/s must fall from 1096 to 920 Hz and cross from the left ear to the right
x = np.sin(2 * np.pi * 1000 * np.arange(6 * SR) / SR)
y = place(x, [[0, -90, 3], [6, 90, 3]])
hz = lambda s: np.fft.rfftfreq(SR // 2, 1 / SR)[np.abs(np.fft.rfft(s * np.hanning(len(s)))).argmax()]
a, b = hz(y[SR: SR + SR // 2, 0]), hz(y[int(4.8 * SR): int(4.8 * SR) + SR // 2, 0])
e = lambda s: (s ** 2).mean(0)
l, r = e(y[int(2.6 * SR): int(2.9 * SR)]), e(y[int(3.1 * SR): int(3.4 * SR)])
print("doppler %.0f -> %.0f Hz (law: 1096 -> 920); left/right before %.1f after %.1f" % (a, b, l[0] / l[1], r[0] / r[1]))
bad += not (abs(a - 1096) < 8 and abs(b - 920) < 8 and l[0] > l[1] and r[1] > r[0])
print(len(names()), "things.", "ALL OK" if not bad else f"{bad} BAD")
