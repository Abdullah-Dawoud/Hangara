"""Quick check that old and new players load and speak."""
from masri import ROOT, Voice

print(Voice().say("إزيك عامل إيه؟", ROOT / "voices/check_old"))
v = Voice("cpu", "player_smoke_best.pt", "SALAMA", turn=(1.0, 1.0, 0.0))
print(v.say("[همس] إزيك", ROOT / "voices/check_new"), "speaker number", v.who)
