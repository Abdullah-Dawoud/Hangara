"""Which spelling makes a Fusha-trained voice speak Egyptian? plain, letters swapped, or fully marked by hand."""
import json
import sys

from masri import ROOT
from tune import LINES

MARKED = """إِنْتَ سَاكِن فِين دِلْوَأْتِي؟
أَنَا رَايِح الشُّغْل بُكْرَة الصُّبْح.
مُمْكِن تِئُولِّي السَّاعَة كَام؟
أُمِّي عَمَلِت أَكْل حِلْو أَوِي النَّهَارْدَه.
مِش عَارِف أَعْمِل إِيه فِي المَوْضُوع دَه.
إِحْنَا كُنَّا فِي الگَامْعَة مَعَ بَعْض زَمَان.
يَعْنِي إِنْتَ مِش عَايِز تِيگِي مَعَانَا؟
الفِيلْم دَه عَگَبْنِي گِدًّا بِصَرَاحَة.
كَلِّمْنِي لَمَّا تِوْصَل البِيت.
أَنَا بَحِبّ أَسْمَع مَزِّيكَا وَأَنَا سَايِء.
أَخُويَا الصُّغَيَّر بِيِلْعَب كُورَة كُلّ يُوم.
طَيِّب خَلَاص، نِتْئَابِل بَعْد بُكْرَة.""".splitlines()

swap = lambda t: t.replace("ج", "گ").replace("دلوقتي", "دلوأتي").replace("قوي", "أوي").replace("تقولي", "تئولي").replace("سايق", "سايئ").replace("نتقابل", "نتئابل")
jobs = []
for i in range(12):
    for kind, t in (("plain", LINES[i]), ("swap", swap(LINES[i])), ("marked", MARKED[i])):
        jobs.append({"id": f"{kind}-{i:02d}", "text": t, "voice": ["M1", "F1"][i % 2], "slow": 1.0})
p = ROOT / "data" / "jobs_spell.json"
p.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
print(len(jobs), p)
