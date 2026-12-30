"""Directions inside the line, in square brackets, English or Egyptian, the way every AI already writes them for ElevenLabs v3:

    [sad] كان نفسي أشوفه. [pause 0.6] [crying hard] بس مالحقتش. [sigh] [normal] خلاص، يلا نمشي.

A feeling lasts until the next feeling or [normal]. A sound ([laugh] [sigh] [sob] ...) happens there and changes nothing. [pause], [slow], [fast], [whisper], and strength words
(slightly, very, hard, شوية, جدا) or a number ([sad 0.6]) go with any of them, several in one bracket: [angry, fast]. A direction nobody understands is never read aloud: it comes back as a note.

    python tags.py    its own test"""
import re

import nafas

MOOD = {
    "normal": "normal|neutral|calm|calmly|deadpan|flatly|matter of fact|reset|/|عادي|عادية|هادي|هادية|بهدوء|طبيعي",
    "happy": "happy|happily|cheerful|cheerfully|joyful|joyfully|glad|playful|playfully|مبسوط|مبسوطة|فرحان|فرحانة|بفرحة|سعيد|سعيدة",
    "excited": "excited|excitedly|thrilled|enthusiastic|enthusiastically|متحمس|متحمسة|بحماس",
    "sad": "sad|sadly|sorrowful|sorrowfully|melancholic|heartbroken|disappointed|regretful|حزين|حزينة|زعلان|زعلانة|بحزن|مكسور|مكسورة",
    "crying": "crying|cries|tearful|tearfully|weeping|sobbing|voice breaking|on the verge of tears|بيعيط|بتعيط|يعيط|وهو بيعيط|وهي بتعيط|باكي|باكية|بدموع|مخنوق|مخنوقة",
    "angry": "angry|angrily|furious|furiously|mad|annoyed|frustrated|irritated|متعصب|متعصبة|غضبان|غضبانة|بغضب|متضايق|متضايقة|متنرفز|متنرفزة",
    "shouting": "shouting|shouts|shout|yelling|yells|screaming|بيزعق|بتزعق|بزعيق|بصوت عالي",
    "scared": "scared|afraid|fearful|fearfully|terrified|nervous|nervously|anxious|worried|panicked|خايف|خايفة|مرعوب|مرعوبة|بخوف|قلقان|قلقانة|متوتر|متوترة",
    "surprised": "surprised|shocked|amazed|astonished|curious|curiously|confused|in disbelief|مستغرب|مستغربة|متفاجئ|متفاجئة|مصدوم|مصدومة|باستغراب|مندهش|مندهشة",
    "sarcastic": "sarcastic|sarcastically|mocking|mockingly|mischievous|mischievously|teasing|ironic|بسخرية|بيتريق|بتتريق|متريق|ساخر|ساخرة|بتريقة",
    "tender": "tender|tenderly|warm|warmly|gentle|gently|loving|lovingly|softly|reassuring|soothing|بحنان|حنين|حنينة|بحب|بحنية|بيطمن|بتطمن",
    "serious": "serious|seriously|firm|firmly|dramatic|dramatically|narrator|جد|بجد|بجدية|جاد|جادة|حازم|حازمة",
    "tired": "tired|exhausted|sleepy|weary|weakly|تعبان|تعبانة|مرهق|مرهقة|نعسان|نعسانة",
    "proud": "proud|proudly|confident|confidently|فخور|فخورة|بفخر|واثق|واثقة|بثقة",
    "begging": "begging|pleading|desperate|desperately|imploring|بيترجى|بتترجى|بترجي|متوسل|متوسلة",
    "disgusted": "disgusted|disgustedly|قرفان|قرفانة|بقرف",
    "whisper": "whisper|whispers|whispering|whispered|hushed|quietly|quiet|بيهمس|بتهمس|همس|هامس|هامسة|بيوشوش|بتوشوش|بصوت واطي",
}
DO = {"laugh": "laugh|laughs|laughing|laughter|laughs harder|starts laughing|bursts out laughing|ضحكة|يضحك|تضحك|بيضحك|بتضحك|ضحك|ضحكة عالية", "chuckle": "chuckle|chuckles|chuckling|giggle|giggles|giggling|snorts|ضحكة خفيفة|ضحكة صغيرة|كركرة", "sigh": "sigh|sighs|sighing|exhales|exhale|exhales sharply|deep breath|breathes|تنهيدة|يتنهد|تتنهد|بيتنهد|بتتنهد|تنهد|نفس عميق",
      "gasp": "gasp|gasps|gasping|inhales sharply|inhales|شهقة|يشهق|تشهق|بيشهق|بتشهق", "sob": "sob|sobs|cry|عياط|شهقة عياط|نحيب", "sniff": "sniff|sniffs|sniffles|sniffling|نشقة|شم|يشم مناخيره", "throat": "throat|clears throat|clear throat|cough|coughs|نحنحة|كحة|يتنحنح|يكح"}
PACE = {1.18: "fast|quickly|rushed|hurried|in a hurry|speeds up|بسرعة|سريع|سريعة|مستعجل|مستعجلة", .84: "slow|slowly|drawn out|slows down|ببطء|بالراحة|على مهله|على مهلها|بطيء", 1.0: "normal speed|سرعة عادية"}
REST = {.45: "pause|pauses|beat|silence|سكتة|وقفة|يسكت|تسكت|سكوت", .22: "short pause|brief pause|سكتة صغيرة|وقفة صغيرة", 1.0: "long pause|dramatic pause|سكتة طويلة|وقفة طويلة"}
MORE = {.6: "slightly|a little|a bit|somewhat|mildly|شوية|سنة|حبة|خفيف|خفيفة", 1.3: "very|really|extremely|so|hard|harder|loudly|intensely|uncontrollably|جدا|جداً|أوي|اوي|قوي|بشدة|خالص|بحرقة"}
flat = lambda d: {w: k for k, v in d.items() for w in v.split("|")}
M_, D_, P_, R_, S_ = flat(MOOD), flat(DO), flat(PACE), flat(REST), flat(MORE)
TAG = re.compile(r"\[([^\[\]]{1,80})\]")
SAY = re.compile(r"[^\s.,!?؟،…*]")


def one(t):
    """a single direction -> {mood, force, do, pace, rest} or None"""
    t = re.sub(r"\s+", " ", t.strip().lower()).strip(" .!")
    t = re.sub(r"[\u064b-\u0652]", "", t)
    n = re.search(r"(?<![\w.])(\d*\.?\d+)\s*(s|sec|seconds?|ث|ثانية|%)?$", t)
    v = float(n[1]) / (100 if n[2] == "%" else 1) if n else None
    if n:
        t = t[:n.start()].strip(" :=")
    for W, k in ((D_, "do"), (R_, "rest"), (P_, "pace"), (M_, "mood")):
        if t in W:
            break
    else:                                                            # a strength word around it
        w, s = t.split(" "), None
        for L in (3, 2, 1):
            for i in range(len(w) - L + 1):
                if s is None and " ".join(w[i:i + L]) in S_ and len(w) > L:
                    s = S_[" ".join(w[i:i + L])]
                    w = w[:i] + w[i + L:]
                    break
        if s is None:
            for i in range(len(w)):                                  # "in a sad voice", "with a sad tone", "بصوت حزين"
                if len(w) > 1 and w[i] in M_ and M_[w[i]] != "normal" and re.search("voice|tone|بصوت|نبرة|بنبرة|says|speaking|بيتكلم", t):
                    return {"mood": M_[w[i]], "force": v or 1.0}
            return None
        z = one(" ".join(w))
        if z and "mood" in z:
            z["force"] = v or s
            if z["mood"] == "crying" and s > 1:
                z["also"] = "sob"
        return z
    if k == "rest":
        return {"rest": min(4.0, v if v is not None else R_[t])}
    if k == "pace":
        return {"pace": P_[t]}
    if k == "do":
        return {"do": D_[t]}
    return {"mood": M_[t], "force": min(1.5, v) if v else 1.0}


def parse(text, mood="normal", force=1.0, pace=1.0):
    """-> [dict(say, mood, force, pace) | dict(do) | dict(rest)], [notes]"""
    out, notes, p, now = [], [], 0, dict(mood=mood, force=force, pace=pace)

    def put(t):
        t = t.strip()
        if SAY.search(t):
            out.append(dict(say=t, **now))
        elif re.search("…|\\.\\.", t):
            out.append(dict(rest=.45))
    text = re.sub(r"\((\s*(?:" + "|".join(sorted(map(re.escape, [*D_, *M_]), key=len, reverse=True)) + r")\s*)\)", r"[\1]", text)
    for m in TAG.finditer(text):
        put(text[p:m.start()])
        p = m.end()
        for t in re.split(r"[,،+&]| and | و(?=ب)", m[1]):
            z = one(t)
            if z is None:
                try:                                                 # what the face does is a direction too: [clenched teeth]
                    from wagh import face
                    a, b = face(t)
                    z = {"mood": a, "force": b}
                except ValueError:
                    notes.append(f"[{t.strip()}] is not known and was skipped; use a feeling, a sound, a pause or a speed")
                    continue
            if "do" in z or "rest" in z:
                out.append(z)
            if "pace" in z:
                now["pace"] = pace * z["pace"]
            if "mood" in z:
                now.update(mood=z["mood"], force=force * z["force"])
                if now["mood"] == "normal":
                    now["pace"] = pace
                if z.get("also"):
                    out.append({"do": z["also"]})
    put(text[p:])
    return out, notes


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ok = 0
    T = [("[sad] كان نفسي. [crying hard] مالحقتش. [sigh] [normal] خلاص.", "sad:1.0 sob crying:1.3 sigh normal:1.0"), ("أنا كويس [pause 0.6] بجد", "normal:1.0 rest0.6 normal:1.0"), ("[متعصب جدا، بسرعة] اسكت!", "angry:1.3"), ("[laughs] تعالى", "laugh normal:1.0"),
         ("[بيعيط] سيبني", "crying:1.0"), ("[sad 0.5] ماشي", "sad:0.5"), ("[whispers] هس", "whisper:1.0"), ("[clenched teeth] ليه", "angry:1.0"), ("[blue banana] أهلا", "normal:1.0"), ("[slightly nervous] مين", "scared:0.6"), ("[حزين شوية] ماشي", "sad:0.6"), ("[بصوت حزين] ماشي", "sad:1.0"), ("[شهقة] إيه؟", "gasp normal:1.0"), ("[excited, laughs] يلا", "laugh excited:1.0")]
    for t, w in T:
        z, n = parse(t)
        g = " ".join(q["do"] if "do" in q else "rest%s" % q["rest"] if "rest" in q else "%s:%s" % (q["mood"], round(q["force"], 2)) for q in z)
        ok += g == w
        print("ok " if g == w else "BAD", t, "->", g, n or "")
    print(ok, "of", len(T))
