"""Sound to a small OGG inside a page."""
import base64
import io

import numpy as np
import soundfile as sf


def ogg(y, sr, squeeze=0.2):
    y = y / max(1, np.abs(y).max() / 0.97)
    b = io.BytesIO()
    with sf.SoundFile(b, "w", sr, 1 if y.ndim < 2 else 2, format="OGG", subtype="VORBIS", compression_level=squeeze) as o:
        for i in range(0, len(y), 4096):
            o.write(y[i: i + 4096])
    return base64.b64encode(b.getvalue()).decode()
