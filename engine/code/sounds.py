"""The Cairene ear for stress, and a reader that is given sounds, never spelling."""
import json, re, sys, types
import numpy as np
from masri import ROOT
OPEN = ROOT / "open"
V = "aeiouɑ"

def stress(w):
    """Cairene stress: a very heavy last syllable takes it; else a heavy one before the last; else count in twos from the last heavy."""
    m = re.fullmatch(r"([^\w]*)(.*?)([^\w]*)", w)
    a, core, z = m[1], m[2], m[3]
    nuc = [i for i, c in enumerate(core) if c in V]
    if not nuc:
        return w
    syl = []
    for j, i in enumerate(nuc):
        long = core[i + 1: i + 2] == "ː"
        e = i + 1 + long
        nx = nuc[j + 1] if j + 1 < len(nuc) else len(core)
        k = nx - e if j + 1 < len(nuc) else nx - e
        coda = max(0, k - 1) if j + 1 < len(nuc) else k
        syl.append((i, long, coda))
    n = len(syl)
    heavy = lambda s: s[1] or s[2] >= 1
    if n == 1 or (syl[-1][1] and syl[-1][2] >= 1) or syl[-1][2] >= 2:
        k = n - 1
    elif n == 2 or heavy(syl[-2]):
        k = n - 2
    else:
        h = max([j for j in range(n - 2) if heavy(syl[j])], default=-1)
        k = n - 2 if (n - 2 - h) % 2 == 1 else n - 3
    i = syl[k][0]
    return a + core[:i] + "ˈ" + core[i:] + z
