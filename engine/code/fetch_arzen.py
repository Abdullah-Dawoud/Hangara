"""Download one ArzEn speaker's clips and make a leak-free train/test split.

Whole recordings are held out for the test, never single clips, so no test
conversation is ever seen in training.
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(r"C:\Users\Domain\egy-larynx\data\arzen")
BASE = "https://huggingface.co/datasets/marioraafat10/arzen-clean/resolve/main"
SPEAKER = "I01"
N_TEST_RECORDINGS = 6


def main():
    rows = list(csv.DictReader(open(ROOT / "train/metadata.csv", encoding="utf-8-sig")))
    rows = [r for r in rows if r["speaker"] == SPEAKER]
    recs = sorted({r["recording"] for r in rows})
    # Evenly spread held-out recordings
    step = len(recs) / N_TEST_RECORDINGS
    test_recs = {recs[int(i * step + step / 2)] for i in range(N_TEST_RECORDINGS)}
    keep = [r for r in rows if 1.0 <= float(r["duration"]) <= 15.0]

    out = ROOT / "clips"
    out.mkdir(exist_ok=True)
    prefix = {"value": None}

    def get(r):
        dst = out / (r["utt_id"] + ".flac")
        if dst.exists() and dst.stat().st_size > 1000:
            return True
        candidates = [prefix["value"]] if prefix["value"] is not None else ["train/", "arzen/train/"]
        for pre in candidates:
            url = f"{BASE}/{pre}{urllib.parse.quote(r['file_name'])}"
            for attempt in range(4):
                try:
                    data = urllib.request.urlopen(
                        urllib.request.Request(url, headers={"User-Agent": "egy-larynx-research/0.1"}), timeout=60
                    ).read()
                    if data[:4] != b"fLaC":
                        raise ValueError("not a FLAC file")
                    dst.write_bytes(data)
                    prefix["value"] = pre
                    return True
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        break
                    time.sleep(5 * (attempt + 1))
                except Exception:
                    time.sleep(2 * (attempt + 1))
        return False

    if not get(keep[0]):
        sys.exit("first clip failed, stopping")
    with ThreadPoolExecutor(4) as ex:
        ok = list(ex.map(get, keep))

    got = [r for r, o in zip(keep, ok) if o]
    split = {
        "speaker": SPEAKER,
        "test_recordings": sorted(test_recs),
        "train": [r["utt_id"] for r in got if r["recording"] not in test_recs],
        "test": [r["utt_id"] for r in got if r["recording"] in test_recs],
        "text": {r["utt_id"]: r["text_raw"] for r in got},
    }
    (ROOT / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    dur = {r["utt_id"]: float(r["duration"]) for r in got}
    print("downloaded", len(got), "failed", len(keep) - len(got))
    for k in ("train", "test"):
        print(k, len(split[k]), "clips", round(sum(dur[u] for u in split[k]) / 60, 1), "min")
    print("test recordings", split["test_recordings"])


main()
