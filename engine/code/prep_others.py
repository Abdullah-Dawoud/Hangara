"""Level and measure pitch for the other speakers, same recipe as prep.py."""
import json
from concurrent.futures import ProcessPoolExecutor

from prep import ROOT, one


def safe(u):
    try:
        return u if (ROOT / "npz" / f"{u}.npz").exists() or one(u) else None
    except Exception as e:
        print(u, e)


if __name__ == "__main__":
    ids = [r["utt"] for r in json.load(open(ROOT / "others.json", encoding="utf-8"))]
    with ProcessPoolExecutor(5) as ex:
        ok = [u for u in ex.map(safe, ids, chunksize=16) if u]
    print("ready", len(ok), "of", len(ids))
