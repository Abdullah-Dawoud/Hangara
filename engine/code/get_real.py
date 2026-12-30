"""Fetch the free (CC0 / public domain) recordings the effects learn from, and write down where each came from."""
import json
import re
import sys
import time
import urllib.parse
import urllib.request

from masri import ROOT

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "data" / "real_fx"
OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "egy-larynx-research/1.0 (personal sound project)"}
NAMES = """Explosion 10.ogg|Explosion-LS100155.ogg|Explosions-LS100155.ogg|Explosions-LS100152.ogg|Explosions-LS100150.ogg|Gunshots 8.ogg|Rain thunder steps.ogg|Rain and thunder (1).ogg|Rain and thunder.ogg|Thunder and rain on a v.ogg|Rain on a veranda and t.ogg|Lightning over the Tatras.ogg|Rain (1).ogg|Squeaky door hinge.ogg|Squeaky door.ogg|Door handle creaking.ogg|Closing an old door.ogg|Springlocked cellar door.ogg|Metal cabinet door jarring.ogg|Knock on door.wav|Knocking on wood or door.ogg|Creaky wooden casket.ogg|Walking-on-gravel-38827.ogg|Church people walking steps with reverb.ogg|Forest track 3.ogg|Dull thud.ogg|Hitting wooden pole.ogg|Ting.ogg|Hitting a wire cage.ogg|Coins dropped on wooden floor.ogg|Coins dropped in metallic moneybox.ogg|Shaking coins in palm.ogg|Cutlery on table.ogg|Wood and cutlery.ogg|Clonk debris falling off table.ogg|Car Horn.wav|Car on cobblestone.ogg|Starting a car and driving.ogg|Cars passing over bridge.ogg|1997AccordSE enginestart.ogg|Motorbike 1.ogg|Motorbike 2.ogg|Motorbike 3.ogg|Motorbike 4.ogg|Helicopter over a lake.ogg|Helicopter-helicopter-parakofer-parakofer.ogg|Clapping hurray.ogg|277021 sandermotions applause-2.wav|Applause ii.ogg|Fire Crackle.wav|Dry grass burning in open fireplace.ogg|Howling wind.ogg|On a pebble beach.ogg|Shallow small river with stony riverbed.ogg|Bathtub water splashes.ogg|Pouring water in mug in sink.ogg|Boiling water being poured into a mug for tea.ogg|Water bubbles chortling.ogg|Drip coffee maker dripping.ogg|Meow of a Siamese cat - freemaster2.wav|Meow of a pleading cat.oga|Medium rooster crowing.ogg|Small rooster crowing.ogg|Herd of goats bleating.ogg|Sheep bleating.ogg|Six Horses Galloping By.ogg|Lion raring-sound1TamilNadu178.ogg|Monster growls.ogg|Typing - Model M 1986.ogg|Clock ticking.ogg|Fireworks piece.ogg|Purring cat.oga|Book paper pages assorted.ogg|Sawing or winding something.ogg|Frying fries going in and out of oil.ogg|Telephone.ogg|Motorsirene - Feuerwehralarm.ogg|Elevator door closing.ogg|Garage door closing.ogg|Cartoon Punch Slowed.ogg|Voice Test Error.wav|George vuf 1996.ogg""".split("|")


def get(u):
    for i in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
        except Exception as x:
            err = x
            time.sleep(240 * (i + 1))
    raise err


S = OUT / "sources.json"
have = json.loads(S.read_text(encoding="utf-8")) if S.exists() else {}
tot = 0
for i in range(0, len(NAMES), 40):
    q = urllib.parse.urlencode(dict(action="query", format="json", prop="imageinfo", iiprop="url|size|extmetadata", iiextmetadatafilter="LicenseShortName|Artist", titles="|".join("File:" + n for n in NAMES[i: i + 40])))
    for p in json.loads(get("https://commons.wikimedia.org/w/api.php?" + q))["query"]["pages"].values():
        n = p["title"][5:]
        if "imageinfo" not in p:
            print("missing", n); continue
        f = p["imageinfo"][0]
        m = f.get("extmetadata", {})
        lic = m.get("LicenseShortName", {}).get("value", "?")
        if not re.search("CC0|Public domain", lic):              # nothing with strings attached
            print("skipped", n, lic); continue
        out = OUT / re.sub(r"[^\w.\-]+", "_", n)
        if not out.exists():
            out.write_bytes(get(f["url"]))
            time.sleep(25)
        have[out.name] = dict(title=n, page=f["descriptionurl"], licence=lic, by=re.sub("<[^>]*>", "", m.get("Artist", {}).get("value", "")).strip()[:80])
        tot += out.stat().st_size
    S.write_text(json.dumps(have, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(have), "files, %.1f MB" % (tot / 1e6))
