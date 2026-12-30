"""Fetch the other ArzEn speakers (train and dev), for learning text to movement.

Same CC BY-SA 4.0 corpus as before. The official test split is not touched, and
the I01 recordings already held out for our own test stay held out.
"""
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(r"C:\Users\Domain\egy-larynx\data\arzen")
BASE = "https://huggingface.co/datasets/marioraafat10/arzen-clean/resolve/main"
OUT = ROOT / "clips"
found = {}


def get(job):
    split, r = job
    dst = OUT / (r["utt_id"] + ".flac")
    if dst.exists() and dst.stat().st_size > 1000:
        return True
    options = [found[split]] if split in found else [f"arzen/{split}/", f"{split}/"]
    for pre in options:
        url = f"{BASE}/{pre}{urllib.parse.quote(r['file_name'])}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "egy-larynx-research/0.1"})
                data = urllib.request.urlopen(req, timeout=60).read()
                if data[:4] != b"fLaC":
                    raise ValueError("not a FLAC file")
                dst.write_bytes(data)
                found[split] = pre
                return True
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                time.sleep(5 * (attempt + 1))
            except Exception:
                time.sleep(2 * (attempt + 1))
    return False


jobs = []
for split in ("train", "dev"):
    for r in csv.DictReader(open(ROOT / split / "metadata.csv", encoding="utf-8-sig")):
        if r["speaker"] != "I01" and 1.0 <= float(r["duration"]) <= 15.0:
            jobs.append((split, r))
for split in ("train", "dev"):
    first = next(j for j in jobs if j[0] == split)
    if not get(first):
        raise SystemExit(f"first {split} clip failed, stopping")
with ThreadPoolExecutor(4) as ex:
    ok = list(ex.map(get, jobs))
rows = [{"utt": r["utt_id"], "speaker": r["speaker"], "text": r["text_raw"], "sec": float(r["duration"])}
        for (s, r), o in zip(jobs, ok) if o]
(ROOT / "others.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print("clips", len(rows), "failed", len(jobs) - len(rows), "speakers", len({r["speaker"] for r in rows}),
      "minutes %.1f" % (sum(r["sec"] for r in rows) / 60))
