"""Write a line the way a Cairene says it, so the reader has nothing left to guess.

    nutq("أنا قلت لك ما تلمسش حاجتي", to="m")  ->  "أنا قلتلكَ ماتلمسش حاجتي"

Every rule here was checked against the reader's own phonemes (audit_words.py): people do not say "ult lak", they say "ultilak".
to: who is being spoken to, m or f: -ak or -ik.
"""
import re

L = r"\u0621-\u064a"
# word + لك / لي / لها ... is one word in the mouth
VERB_L = re.compile(rf"(?<![{L}\u064b-\u0652])([{L}]{{2,}}) (لي|لك|له|لها|لنا|لكم|لهم)(?![{L}])")
NOT_L = set("مش بس ده دي كل اللي أنا انا انت إنت هو هي احنا إحنا كان كانت يا من في على وده ودي ما لا لأ حاجة حد مفيش مافيش فيه ايه إيه الحمد شكرا".split())
NEG = re.compile(rf"(?<![{L}])(و?)ما (?!ما)([{L}]{{2,}}ش)(?![{L}])")
THERE = re.compile(rf"(?<![{L}])(و?)في (?=(?:ايه|إيه|عندي|عندك|عندنا)(?![{L}]))")
ROOT_K = set("ملك الملك شباك الشباك بنك البنك سمك السمك شك ضحك الضحك شوك ديك الديك فك شبك سلك السلك هناك كذلك ذلك مبارك ترك اترك مسك امسك محك حرك اتحرك كعك الكعك شريك بيضحك هيضحك اضحك تضحك بتضحك يضحك "
             "يترك يمسك بيمسك تمسك يتحرك بيتحرك لايك تيك فيسبوك".split())
# whole words the reader gets wrong or stiff -> the spelling that makes it say them right
WORDS = {"جدعان": "جِدعان", "الجدعان": "الجِدعان", "هتكسر": "هتكسّر", "بيكسر": "بيكسّر", "بتكسر": "بتكسّر", "كسر": "كسّر", "تفضل": "اتفضل", "قولت": "قلت", "لاكن": "لكن", "اذكى": "أذكى"}


def _join(m):
    a, b = m[1], m[2]
    if a in NOT_L or a[-1] in "ىءئؤ":
        return m[0]
    if a.endswith("ة"):
        a = a[:-1] + "ا"
    if re.fullmatch(r"[أاهبنتي]*قول", a) and b == "لك":          # a'ul + lak -> a'ullak
        return a + "ك"
    if a.endswith("ل") and b == "لي":
        return a + "لي"
    if a.endswith("وا"):
        a = a[:-1]
    return a + b


# ------------------------------------------------ numbers and counted things: the spelling never changes in writing, the sound does
HUND = {"مية": 100, "ميه": 100, "ميت": 100, "مئة": 100, "مائة": 100, "ميتين": 200, "تلتمية": 300, "تلتميه": 300, "ربعمية": 400, "ربعميه": 400, "خمسمية": 500, "خمسميه": 500, "ستمية": 600, "ستميه": 600,
        "سبعمية": 700, "سبعميه": 700, "تمنمية": 800, "تمنميه": 800, "تسعمية": 900, "تسعميه": 900}
# nobody ends a line on a hundred without counting; after these words مية is water (mayya), never a hundred (miyya)
WATER_BEFORE = set("شرب اشرب يشرب بيشرب هيشرب بتشرب بشرب نشرب تشرب اشربي شربت كوباية كباية كوبايه ازازة إزازة ازازه حنفية نقطة بق شوية حبة عايز عاوز عايزة عاوزة هات هاتي هاتلي هاتيلي جيب مفيش مافيش في فى من بال غرقان كلها حمام طبق برميل خزان".split())
WATER_AFTER = set("ساقعة ساقعه سخنة سخنه مغلية معدنية غازية نضيفة وسخة مالحة حلوة كتير البحر النيل الشرب الحنفية المطر بتغلي نازلة سايبة مقطوعة وصابون وملح وسكر".split())
NOT_COUNTED = set("من في فى على عن مع و يا ولا او أو بس يعني لو لكن مش بقى كمان كده دي ده دول اللي كان هو هي انا أنا انت احنا تقريبا دلوقتي امبارح النهارده بكرة ليه ايه فين مية ميه في المية تانية تانيه تاني تانيين واحدة واحد غيرها غيرهم زيها زيهم".split())
NOT_COUNTED |= set("تلاتة تلاته اربعة أربعة أربعه خمسة خمسه ستة سته سبعة سبعه تمانية تمانيه تسعة تسعه عشرة عشره اتنين حداشر اتناشر تلتاشر".split())   # nineteen hundred (and) three
SMALL = {"تلاتة": "تلات", "تلاته": "تلات", "اربعة": "أربع", "أربعة": "أربع", "أربعه": "أربع", "خمسة": "خمس", "خمسه": "خمس", "ستة": "ست", "سته": "ست", "سبعة": "سبع", "سبعه": "سبع", "تمانية": "تمن", "تمانيه": "تمن",
         "تسعة": "تسع", "تسعه": "تسع", "عشرة": "عشر", "عشره": "عشر", "3": "تلات", "4": "أربع", "5": "خمس", "6": "ست", "7": "سبع", "8": "تمن", "9": "تسع", "10": "عشر"}
PLURALS = set("كتب شهور ايام أيام سنين بيوت رجالة ستات بنات ولاد عيال مرات ساعات دقايق ثواني اسابيع أسابيع تلاف آلاف الاف حاجات عربيات صحاب اخوات إخوات كلمات جمل افلام أفلام صور ناس دقائق مشاهد حلقات ملايين قرون ليالي خطوات اسئلة أسئلة طلاب شبان بلاد أدوار ادوار شقق محلات قطط كلاب".split())
# written one way, said another (each checked in the reader's phonemes)
MEN = set("""زياد كريم حكيم حسين أحمد احمد محمد محمود مصطفى علي عمر خالد يوسف إبراهيم ابراهيم سيد عبده مجدي فتحي حنفي وائل حمادة ميدو منصور طارق هشام شريف تامر عمرو وليد أشرف سامي رامي مينا جرجس بيتر آدم ياسين حمزة سعيد أسامة أسامه طه عطية خليفة
 عم ابني إبني واد ولد راجل باشا بيه أستاذ استاذ دكتور أسطى اسطى معلم حاج صاحبي حبيبي بابا جدو عمو خالو أخويا اخويا نجم ريس كابتن فندم شيخ معلمي قلبي روحي""".split()) - {"قلبي", "روحي", "فندم"}
WOMEN = set("""نور تيتة تيته توتة توتا ليلى سوسن مريم سارة منى هدى هند زينب سعاد نجلاء شيماء دعاء إسراء اسراء آية اية ياسمين نهى رحاب هبة سلمى فرح ملك جنى
 ماما بنتي بت بنت ست مدام آنسة انسة أستاذة دكتورة حاجة حبيبتي صاحبتي أختي اختي خالتي عمتي طنط أبلة ابلة ستي مرات أم ام""".split())


def called(text):
    """Who is being spoken to, when the line itself says it: 'm', 'f' or None."""
    for w in re.findall(r"(?:^|[^\u0621-\u064a])يا\s+([\u0621-\u0652]+)", text):
        w = re.sub("[\u064b-\u0652]", "", w)
        if w in MEN or w in WOMEN:
            return "m" if w in MEN else "f"
    if re.search(r"(?:^|[^\u0621-\u064a])(?:و|طب |طيب )?(?:تعالي|شوفي|هاتي|خدي|روحي|اسمعي|إسمعي|اقعدي|قومي|بصي|استني|ادخلي|خليكي|سيبيني|قوليلي|قوليلى|إنتي|انتي|يا حبيبتي|يا بنتي|[إا]نت (?:مش |ليه |لسه )?(?:.ا..ة|زعلانة|تعبانة|فرحانة|عيانة|مبسوطة|متأكدة))(?![\u0621-\u0652])", text):
        return "f"


SAID = {"اقعد": None, "اتفضل": "إتفضّل", "اتفضلي": "إتفضّلي", "كتب": None, "كداب": "كدّاب", "كدابة": "كدّابة", "كدابين": "كدّابين", "نضارة": "نضّارة", "نضارات": "نضّارات", "ضابط": "ظابط", "الضابط": "الظابط", "مروح": "مروّح", "مروحة": None, "مروحين": "مروّحين", "بنزين": "بَنزين", "البنزين": "البَنزين",
        "مرات": None, "كشري": "كُشَري", "الكشري": "الكُشَري", "قفل": None, "قومي": "قُومي", "تلاجة": "تلّاجة", "التلاجة": "التلّاجة", "ازازة": "إِزازة", "إزازة": "إِزازة", "الازازة": "الإِزازة", "الإزازة": "الإِزازة", "وريني": "ورّيني", "وراني": "ورّاني",
        "بيخبط": "بيخبّط", "خبط": "خبّط", "بتخبط": "بتخبّط", "هيكسر": "هيكسّر", "بنكسر": "بنكسّر", "نكسر": "نكسّر", "بيكسروا": "بيكسّروا", "معلش": "معلش", "كام": "كام", "ضرب": "ضَرَب", "اضرب": "اضرب"}
# found by asking the reader for 1500 everyday words and proofreading its phonemes
SAID |= {"وحطه": "وحُطُّه", "وحطها": "وحُطّها", "وحطهم": "وحُطّهم", "حطه": "حُطُّه", "حطها": "حُطّها", "اقف": "أُقَف", "اقفي": "اُقفي", "تلاجة": "تَلّاجة", "التلاجة": "التَلّاجة", "فاكهة": "فَكْهة", "الفاكهة": "الفَكْهة", "مكرونة": "مكرَونة", "المكرونة": "المكرَونة", "سودا": "سَودا", "السودا": "السَودا", "ادتني": "إدَّتني",
         "سحر": "سِحْر", "السحر": "السِحر", "التلات": "التَلات", "قصر": "قَصْر", "القصر": "القَصْر", "حلم": "حِلْم", "الحلم": "الحِلْم", "جيه": "جه", "شغالة": "شغّالة", "الشغالة": "الشغّالة", "فصل": "فَصَل", "احمر": "أحمر", "ازرق": "أزرق",
         "اخضر": "أخضر", "اصفر": "أصفر", "ابيض": "أبيض", "اسود": "أسود", "اخر": "آخر", "ماذاكرتش": "ماذاكِرتش", "ذاكرتش": "ذاكِرتش", "الوحش": "الوَحْش"}
# "his leg broke": the leg is a she; "I am the one who broke it": still I
BODY_F = re.compile(rf"(?<![{L}])(?!ساعتها )((?:و|ب)?(?:رجل|إيد|ايد|عين|ودن|راس|دماغ|بطن|عربيت|شنطت|مرات|بنت|أم|اخت|أخت|ساعت|نفسيت|حيات)(?:ه|ها|ي|ك|نا|هم|كم) (?:ما)?[{L}]{{2,}}ت)(?![{L}\u064b-\u0652])")
ME_WHO = re.compile(rf"(?<![{L}])((?:أنا|انا) اللي (?:ما)?[{L}]{{2,}}ت)(?![{L}\u064b-\u0652])")
RODE = re.compile(rf"(^|[.!،؟:]\s*|(?:أنا|انا) )(و?ركبت)(?= ال[{L}]+ من محطة مصر)")
KIN = "أبويا|ابويا|أخويا|اخويا|أخوك|اخوك|أخوه|اخوه|أبوك|ابوك|أبوه|ابوه|خالي|عمي|صاحبي|ابني|كريم|زياد|محمد|أحمد|احمد|علي|المدير|الراجل"


def _numbers(t):
    w = re.split(rf"([^{L}\u064b-\u06520-9]+)", t)               # words and what stands between them, in turn
    for i in range(0, len(w), 2):
        a, gap = w[i], w[i + 1] if i + 1 < len(w) else ""
        nxt = w[i + 2] if i + 2 < len(w) else ""
        bef = w[i - 2] if i >= 2 and w[i - 1].strip(" ") == "" else ""
        near = gap.strip(" \u0640") == "" and nxt
        m = re.fullmatch(r"(و|ب|ل)?(.+)", a)
        if not m:
            continue
        p, core = m[1] or "", m[2]
        if a in HUND:
            p, core = "", a
        if core in ("مية", "ميه", "المية", "الميه") and (bef in WATER_BEFORE and nxt not in ("سنة", "سنه", "مرة", "مره", "جنيه", "يوم", "واحد", "ألف", "الف", "راجل", "حاجة") or nxt in WATER_AFTER or not nxt and bef and not core.startswith("ال") and bef not in ("جبت", "جاب", "جابت", "لحد", "لغاية", "نمرة", "رقم", "درجة", "درجته", "في", "على", "من", "بقى", "بقوا", "يبقى", "كام", "عد", "عديت", "سنة") and not re.search(r"\d|ين$|مية$", bef) or core.startswith("ال") and bef not in ("في", "فى")):
            w[i] = p + core.replace("مية", "ميه")
            continue
        if core in HUND and near and nxt not in NOT_COUNTED and not nxt.startswith("و") and re.match(rf"[{L}]", nxt):
            v = HUND[core]
            if p == "و":                                         # the reader drops a digit after wa: spell it as it sounds
                w[i] = {100: "وميت", 200: "وميتين", 300: "وتلتميت"}.get(v, "و" + core[:-1] + ("ت" if core[-1] in "ةه" else core[-1]))
            else:
                w[i] = (p and p) + str(v)
        elif (p + core if core not in SMALL else core) in SMALL and near and nxt.strip("ال") in PLURALS | {"أيام", "ايام"}:
            w[i] = p + SMALL[core]
            if nxt == "كتب":
                w[i + 2] = "كُتُب"
    return "".join(w)


# she went out, or I went out? Written alike (خرجت), said apart (xáragit, xarágt). The rest of the line tells who it was.
SHE = set("جوجل فيسبوك أبل مايكروسوفت تسلا ناسا سامسونج نتفليكس أمي امي مراتي مراته جدتي ستي حماتي البت هي كانت قالت شافت خافت راحت جت جات جابت سابت نامت قامت ماتت عاشت طارت بصت مدت حطت حبت ردت فضلت بقت لقت جريت مشيت بنتها أمها امها جدتها أختها اختها مرات الشمس الناس العصافير الأرض الارض الدنيا الحرب الريح النار العربيات السنين الشركات البيوت الستات البنات الحكومة الشرطة مصر".split()) | (WOMEN - {"فرح", "ملك", "آية", "اية", "هند"}) | {"ال" + w for w in ("بنت", "ست", "أم", "ام")}
ME = set("أنت أنتي أنتى إنتى انتى أنا انا كنت قلت شفت رحت جيت خفت نمت حسيت لقيت حبيت عايز عاوز إنت انت إنتي انتي كنتي قلتي معايا عندي نفسي عليا ليا فيا بيا حد مني عني إني اني لو يا".split())


NOT_HER = set("دقيقة ثانية ساعة سنة مرة حاجة شوية لحظة فترة مدة ليلة بسرعة بصراحة خلاصة النهاردة جمعة الجمعة صدفة فجأة عادة حقيقة الحقيقة كفاية جماعة".split())        # wait a minute, I forgot: the minute did not forget
HE_SAID = dict(x.split(" ") for x in "فضي fidˤi|زهق zihiʔ|سقف saʔʔaf|عرض ʕɑrɑdˤ|رسم rasam|دور dawwar|لحق liħiʔ|بطل bɑtˤtˤɑl|حدد ħaddid|ضمن dˤɑman|قلب ʔalab|عقل ʕaʔal|قري ʔara|سافر saːfir|عجب ʕaɡab|لفت lafat|خلص xilisˤ|غرق ɣiriʔ|جري ɡiri|نسي nisi|مشي miʃi|سكت sikit|فتح fataħ|لبس libis|نزل nizil|صحي sˤiħi|شرب ʃirib|كتب katab|قفل ʔafal|لقي laʔa|بكي baka|حكي ħaka|رمي rama|عدي ʕadda|غني ɣanna|صرخ sˤɑrɑx|هرب hirib|قرر qarrar|فكر fakkar|شكر ʃakar|طلب tˤɑlɑb|بعت baʕat|مسك misik|سمع simiʕ|رجع riɡiʕ|وصل wisˤil|طلع tˤiliʕ|كبر kibir|تعب tiʕib|زعل ziʕil|فرح firiħ|ضحك dˤiħik|ركب rikib|وقع wiʔiʕ|وقف wiʔif|عرف ʕirif|سهر sihir|حلم ħilim|ندم nidim|كره kirih|فهم fihim|عمل ʕamal|خرج xaraɡ|دخل daxal|قعد ʔaʕad|سأل saʔal|ظهر zˤɑhɑr|كسر kasar|ضرب dˤɑrɑb|سرق saraʔ|قتل ʔatal|حفر ħafar|رفض rɑfɑdˤ|حصل ħɑsˤɑl|فشل fiʃil|نجح niɡiħ|كسب kisib|خسر xisir|بدأ badaʔ|قرأ ʔara".split("|"))
GOES = set("بدأ حصل خلص وصل رجع وقف وقع طلع نزل خرج دخل انتهي ظهر اختفي هرب عطل فشل نجح كبر".split())       # verbs that take nobody: the noun after them did it


def _verb(w):
    """خرجت -> its he-form as the book says it, if this is a verb that hides I and she"""
    from lafz import look, sounds
    if len(w) < 4 or w[-1] != "ت" or w[-2] in "اوةإأ" or w[:2] == "ال":
        return None
    s = w[:-1]
    if s in HE_SAID:
        return HE_SAID[s]
    if s[-1] == "ي":                                                 # جري نسي مشي  /  عدى غنى
        z = (s, s[:-1] + "ى")
        y = next((x for x in z[::-1] if look(x)), None) if any(look(p + x) for x in z for p in ("ي", "بي")) else None
    else:
        y = s if any(look(p + s) for p in ("ي", "بي", "ه", "هي")) and look(s) else None
    r = sounds(y) if y else None
    return r if r and not re.search("[^aeiouɑːˤ]ˤ?[^aeiouɑːˤ]ˤ?$", r) and not re.search("([^aeiouɑː])\\1i$", r) and re.match("(?:ʔ?i)?[^aeiouɑ]", r) and not re.search("[aeiouɑ]ː[^aeiouɑ]ˤ?$", r) else None


def she(r):
    """he -> she: xarag xaragit, sikit siktit, nisi nisjit, ʕadda ʕaddit"""
    c = "[^aeiouɑːˤ]ˤ?"
    if r[-1] == "i":
        return r[:-1] + "jit" if re.fullmatch(f"{c}[ieɑa]{c}i", r) else r + "it"
    if r[-1] in "aɑ":
        return r[:-1] + "it"
    if m := re.fullmatch(f"(.*{c}[aeiouɑ])ː({c})[ie]({c})", r):      # saafir safrit, saaʕid saʕdit
        return m[1] + m[2] + m[3] + "it"
    m = re.fullmatch(f"({c}[ieou]{c})[ieou]({c})", r)
    return (m[1] + m[2] if m else r) + "it"


def me(r, obj=""):
    """he -> I / you, with the one it was done to: saddaʔ saddaʔt saddaʔtini. Three consonants never meet in Cairo: a small vowel comes after the ta, and its colour
    is that of the pronoun behind it (-tini, -taha, -tuhum). Whoever says saddaʔitni says that SHE believed me. (Heard in 27 people.)"""
    if r[-1] in "aɑ":
        return r[:-1] + ("eː" if not obj or obj in "uak" else "e") + "t" + obj
    if r[-1] == "i":
        return r + ("ː" if not obj or obj in "uak" else "") + "t" + obj
    long = re.search("ː(?=[^aeiouɑ]ˤ?[ie][^aeiouɑ]ˤ?$)", r)             # saaʕid -> saʕidt: the long vowel is long no more
    if long:
        r = r[: long.start()] + r[long.end():]
    return r + "t" + {"ni": "ini", "ha": "aha", "na": "ina", "hum": "uhum"}.get(obj, obj)


OBJ = {"ه": "u", "ها": "ha", "هم": "hum", "ني": "ni", "ك": "ak", "نا": "na"}
SHE_SAID = {}                                                        # filled while a line is read: lafz looks here first


def _core(w):
    """without the wa / fa before it"""
    if w[:1] in "وف" and len(w) > 4 and (_verb(w) or _with(w)):         # فكرت: this f is its own
        return w
    return w[1:] if w[:1] in "وف" and (len(w) > 4 or w[1:] in SHE | ME) and w not in SHE | ME else w


# he laughed is dˤiħik, but he who does it TO somebody made him laugh: dˤɑħħɑk
MADE = dict(x.split(" ") for x in "ضحك dˤɑħħɑk|زعل zaʕʕal|علم ʕallim|فرح farraħ|طلع tˤɑllaʕ|نزل nazzil|وقف waʔʔaf|خلص xɑllɑsˤ|سكت sakkit|تعب taʕab|كبر kabbar|رجع raɡɡaʕ|وصل wɑsˤsˤɑl|دخل daxxal|خرج xɑrrɑɡ|وقع waʔʔaʕ|قعد ʔaʕʕad|هرب harrab|غرق ɣɑrrɑʔ|سهر sahhar|جنن ɡannin|فاجئ faːɡiʔ|فاجأ faːɡiʔ|حير ħajjar|تعب taʕab|وحش waħaʃ|طمن tˤɑmmin|رعب raʕab|فكر fakkar".split("|"))
ENDS = re.compile("ال(?:حلقة|حكاية|قصة|بطارية|فلوس|سنة|مية|حرب|حفلة|لعبة|مكالمة|فترة|باقة|كهربا|أغنية|رواية|مباراة|جلسة|رحلة)$")


def _with(core):
    """صدقتني -> (saddaʔ, ni): a verb in ta and the one it was done to"""
    m = re.fullmatch(rf"([{L}]{{3,}}ت)(ه|ها|هم|ني|نا)", core)
    r = m and (MADE.get(m[1][:-1]) if m[2] in ("ني", "نا") or m[1][:-1] not in ("دخل", "وصل") else None) or m and _verb(m[1])
    return (r, OBJ[m[2]]) if r else None


TOLD_HIM = {"له": "lu", "لها": "laha", "لي": "li", "لك": "lak", "لهم": "luhum", "لنا": "lina", "لكم": "lukum", "لكو": "luku"}


def _tell(core, to):
    """كتبتلها -> (katab, l-form): a verb in ta and the one it was done for. I / you: katabtilha, ħaketlaha; she: katabitlaha"""
    m = re.fullmatch(rf"([{L}]{{3,}}ت)(لها|لهم|لنا|لكم|لكو|لك|له|لي)", core)
    r = m and _verb(m[1])
    if not r:
        m = re.fullmatch(rf"([{L}]{{2,}}[^{'اويىةءئؤ'}])(لها|لهم|لنا|لكم|لك|له|لي)", core)               # he clapped for him: saʔʔaflu
        r = m and _verb(m[1] + "ت")
        return (r + TOLD_HIM[m[2]],) * 2 if r and r[-1] not in "aɑi" else None
    o = "lik" if m[2] == "لك" and to == "f" else TOLD_HIM[m[2]]
    mine = me(r, "x")[:-1]
    if r[-1] in "aɑi":
        return re.sub("ː(?=t$)", "", me(r)) + o, she(r) + o
    return mine + "i" + {"laha": "lha", "luhum": "lhum", "lina": "lna", "lukum": "lkum", "luku": "lku"}.get(o, o), she(r) + o


SHE_VERBS = set("كانت قالت شافت خافت راحت جت جات جابت سابت نامت قامت ماتت عاشت طارت بصت مدت حطت حبت ردت بقت سكتت بكت مشت".split())


HERS_SURE = re.compile("(?:شال|جاب|شاف|ساب|قال|باع|زار|باس|ساق|لام|داق|صان)ت(?:ها|هم|ني|نا|ه|لها|لهم|له|لي)")            # the long a stays only when she did it: ʃalitha, but I ʃiltaha


# things in the plural are a she in Egyptian: my clothes got wet is hudu:mi ghirʔit, never ghiriʔt (that is me drowning)
_MINE = "(?:ي|ك|ه|ها|نا|كم|كو|هم)"
THINGS = re.compile(rf"كلها|(?:ال)?(?:هدوم|جزم|شنط|كتب|صور|ورق|عيون|دموع|ضلوع|عضلات|حاجات|فلوس|أعصاب|اعصاب|أسنان|اسنان|سنان|شعور|أحلام|احلام|أيام|ايام|مشاكل|أسعار|اسعار|أحوال|احوال|عربيات|محلات|شبابيك|أبواب|ابواب|بيوت|شوارع|لمبات|أوض|كراسي|مواعيد|درجات|نتايج){_MINE}?|(?:عيني|إيدي|ايدي|رجلي|وداني)(?:ا|ك|ه|ها|نا)")


def who_did(t, to=None):
    parts, now = re.split(rf"([^{L}\u064b-\u0652]+)", t), None
    W = parts[0::2]

    def mark(i, core, said):
        SHE_SAID[core + "\u0652"] = said
        parts[2 * i] = W[i] + "\u0652"
    clear = [i for i, w in enumerate(W) if _core(w) in SHE_VERBS or HERS_SURE.fullmatch(_core(w))]
    if clear and not any(_core(w) in ME or w in SHE or re.search("[^ا]ني$", w) and len(w) > 4 and not _with(_core(w)) for w in W[: clear[0]]) and any(_verb(_core(w)) for w in W[: clear[0]]):
        now = "f"                                                    # قعدت جنب الشباك وبصت: the second verb can only be hers, so the first is hers too
    for i, w in enumerate(W):
        core = _core(w)
        k = i + 1
        nxt = W[k] if k < len(W) else ""
        if THINGS.fullmatch(core) and nxt and _verb(_core(nxt)) and (parts[2 * i + 1].strip() == "" if 2 * i + 1 < len(parts) else False) and not (now == "i" and core == "كلها" and i and not THINGS.fullmatch(_core(W[i - 1]))):
            now = "f"
            continue
        r = _verb(core) if core not in SHE - {"جريت", "مشيت", "فضلت"} and core not in ME else None
        two = None if r or core in ME else _with(core)
        told = None if r or two or core in ME else _tell(core, to)
        if core in ("لقيت", "نسيت"):                                 # never "you, woman": that is written with a ya
            mark(i, core, {"لقيت": "laʔeːt", "نسيت": "nisiːt"}[core])
            now = "i"
            continue
        if told:
            mark(i, core, told[1] if now == "f" or now != "i" and (nxt in SHE or re.fullmatch(rf"ال[{L}]{{2,}}ة", nxt)) else told[0])
            continue
        if core in ("بدأت", "ابتديت") and (nxt[:1] == "أ" or now == "i"):
            mark(i, core, "badaʔt" if core == "بدأت" else "ʔibtadeːt")
        elif core in ("وصلتني", "وصلتك", "وصلته", "وصلتها") and now != "i" and (nxt.endswith("ة") or now == "f"):       # a letter reached me
            mark(i, core, "wisˤlit" + {"ني": "ni", "ك": "ak", "ه": "u", "ها": "ha"}[core[4:]])
        elif core == "خلصت" and nxt and not ENDS.match(nxt) and re.fullmatch(rf"ال[{L}]+|شغلي|دراستي|مذاكرتي|جامعة|مدرسة|تالتة|كلية|كل|كلامي|كلامك|شغلك|أكلي|الأكل", nxt):      # she / I finished it, not "it ended"
            r = MADE["خلص"]
            mark(i, core, she(r) if now == "f" else me(r))
        elif r:
            near = now == "f" or (core[:-1] in GOES or core[:2] in ("ات", "ان")) and nxt.endswith("ة") and not (core[:-1] in ("دخل", "خرج", "وصل", "رجع", "طلع", "نزل") and nxt[:2] == "ال") or nxt in ("لوحدها", "بنفسها", "نفسها", "إيدها", "ايدها", "راسها", "عينيها") or nxt in SHE - {"كانت", "قالت"}
            if near and now != "i":
                mark(i, core, she(r))
                now = "f"
            elif now != "f" and (core[:-1] not in GOES or core[:-1] in ("دخل", "خرج", "رجع", "طلع", "نزل") or nxt[:1] == "أ" and len(nxt) > 3 or now == "i"):             # nobody else is there: it is I, or you
                mark(i, core, me(r))
        elif two:
            if now == "f" or now != "i" and (core[:4] in ("عجبت", "كفتن", "نفعت", "وجعت") or nxt in SHE or re.fullmatch(rf"ال[{L}]{{2,}}ة", nxt)):                      # she wore it; life taught me
                s = re.sub("ː(?=[^aeiouɑ]ˤ?it$)", "", she(two[0]))
                mark(i, core, s + two[1])
                now = "f"
            else:
                mark(i, core, me(*two))
        elif core in ME or re.search("[^ا]ني$", core) and len(core) > 4:
            now = "i"
        elif now != "i" and re.fullmatch(rf"[{L}]{{3,}}ت(?:ها|ه|ي|ك|هم|نا|كم)", core) and not _verb(core) and core not in ("حتتي", "وقتها", "وقتي", "وقته", "بيتي", "بيته", "بيتها", "بيتك", "صوتي", "صوته", "صوتها", "صوتك", "موته", "موتها") and _verb(_core(nxt)) and _core(nxt)[:-1] in GOES | {"فضي", "كسر", "سخن"}:
            now = "f"
            mark(k, _core(nxt), she(_verb(_core(nxt))))
        elif core in SHE or re.fullmatch("(?:قالت|جابت|راحت|حطت|بصت|ردت|سابت)(?:ل[ء-ي]{1,2}|ه|ها|هم|ني)", core) or core not in NOT_HER and re.fullmatch(rf"ال[{L}]{{2,}}ة", core) and _with(_core(nxt)) or now != "i" and core not in NOT_HER and re.fullmatch(rf"(?:ال)?[{L}]{{2,}}ة", core) and any(_verb(_core(x)) or _with(_core(x)) for x in W[k:k + 2]):
            now = "f"
    return "".join(parts)


# A verb that ends in l swallows the l of "to you": يوصلكم is yiwsal + lukum, "it reaches you", not yiwassalkum, "he drives you there". Who drives says where to.
REACH = {"وصل": ("wisˤil", "iwsˤɑl"), "حصل": ("ħɑsˤɑl", "eħsˤɑl"), "نزل": ("nizil", "inzil"), "فضل": ("fidˤil", "ifdˤɑl")}
TO = {"ك": "ak", "كم": "ukum", "كو": "uku", "ه": "u", "ها": "aha", "هم": "uhum", "نا": "ina", "ي": "i"}
WHERE = re.compile(r"\s+(?:لل|لحد|لغاية|البيت|بيت|المطار|المحطة|الشغل|المدرسة|الجامعة|بالعربية|معا|على سكت|ل(?!ي|و|ما|حد|ازم|س)[ء-ي]{3})")
DRIVES = set("السواق سواق بابا ماما هو هي حد ابني أخويا اخويا كريم زياد نور أحمد احمد محمد الأوبر أوبر التاكسي".split())
REACHES = re.compile(rf"(?<![{L}\u064b-\u0652])([وف]?)(ه|ب|)(ي|ت|)(وصل|حصل|نزل|فضل)(ل?)(كم|كو|ك|ها|هم|ه|نا|ني|ي)(?![{L}\u064b-\u0652])")


def reaches(t, to):
    def one(m):
        a, f, p, v, l, o = m[1], m[2], m[3], m[4], m[5], m[6]
        before = re.findall(rf"[{L}]+", t[: m.start()])[-1:]
        if f and not p or v in ("نزل", "فضل") and not l or v == "وصل" and not l and (WHERE.match(t[m.end():]) or p and before and before[0] in DRIVES):
            return m[0]
        past, now = REACH[v]
        s = (past if not p else {"ه": "ha" if p == "ي" else "ha", "ب": "bi", "": ""}[f] + {"ي": "j", "ت": "t"}[p] + now)
        if o == "ني":
            s += "ni"
        else:
            s += "l" + (("ik" if to == "f" else "ak") if o == "ك" else TO[o])
        s = {"و": "wi", "ف": "fa", "": ""}[a] + s
        k = m[0] + "\u0652"
        SHE_SAID[k] = s
        return k
    return REACHES.sub(one, t)


# "I want to do", "I love to work": the verb after these is I, though it is written like an order (اعمل). Found by hearing 27 Cairenes say it.
WISH = set("""عايز عاوز عايزة عاوزة عايزه عاوزه لازم ممكن نفسي بحب محتاج محتاجة ناوي ناوية قادر قادرة هقدر اقدر أقدر بقدر مقدرش ماقدرش هحاول بحاول حاولت احاول أحاول هفضل بفضل فضلت كنت هبدأ بدأت ابتديت ابتدت رايح رايحة خليني سيبني سيبيني يخليني يخلليني هخش هروح اروح أروح جاي جاية مضطر مضطرة
 المفروض عشان علشان عشانك مستعد مستعدة اتعودت بكره بخاف خايف خايفة خفت قبل بعد غير بدل بعرف اعرف أعرف عارف عارفة هعرف عرفت مكسوف زهقت تعبت جيت نزلت رحت قعدت قمت نسيت أنا انا إني اني كأني زي لما بضطر هضطر اضطريت اضطر بقيت وانا وأنا ازاي إزاي أزاي ساعات بكون هبقى ببقى ماعرفتش معرفتش مابعرفش عمري بتمنى اتمنى أتمنى نفسى مستني مستنية قررت بفكر هتعلم اتعلمت بتعلم""".split())
BETWEEN = set("إني اني أنا انا ما كمان بس برضه دايما دايمًا ساعات أروح اروح أقعد اقعد أفضل افضل".split())
ORDER_BEFORE = set("قبل بعد غير بدل زي".split())                      # these need a ma: قبل ما اعمل


# a line that opens with one of these and goes on with a thing is an order (cut the onions!), not a story (he cut)
ORDER = {"قطع": "قَطَّع", "قلب": "قَلِّب", "سجل": "سَجِّل", "قشر": "قَشَّر", "سخن": "سَخَّن", "حمر": "حَمَّر", "جهز": "جَهِّز", "حضر": "حَضَّر", "نضف": "نَضَّف", "رتب": "رَتِّب", "صور": "صَوَّر", "شغل": "شَغَّل", "جرب": "جَرَّب", "غير": "غَيَّر", "كمل": "كَمِّل", "علق": "عَلَّق", "ركز": "رَكِّز", "وطي": "وَطِّي", "طفي": "طَفِّي", "غطي": "غَطِّي", "صفي": "صَفِّي", "ظبط": "ظَبَّط", "رجع": "رَجَّع", "حمل": "حَمِّل", "فضي": "فَضِّي", "صلح": "صَلَّح", "قسم": "قَسِّم", "كرر": "كَرَّر", "لون": "لَوِّن", "زود": "زَوِّد", "نزل": "نَزِّل", "طلع": "طَلَّع", "دخل": "دَخَّل"}
_thing = rf"(?= (?:ال|حساب|حتت|كل|لي |شوية|لحد|صوت|إيد|ايد|نفس|نسخة|على ال|في ال|معا|كده|تاني|مرة))"
DO = re.compile(rf"((?:^|[.!؟?،:])\s*|(?<![{L}])(?:يلا|طب|قوم|روح|بص|اسمع) |(?<![{L}])على النت )(و?)(" + "|".join(k for k in ORDER if k not in ("نزل", "طلع", "دخل")) + r"|(?:نزل|طلع|دخل)(?= (?:البرنامج|التطبيق|الفيديو|اللعبة|الملف|نسخة|ايدك|إيدك|صوتك|الأكل|الاكل|الحاجة|الشنط|الفلوس|الموبايل|لسانك|راسك))" + rf")(ي|وا|)(?![{L}\u064b-\u0652])" + _thing)
CONTEXT = [(r"خصم (?=من|لي|له|عليا|عليه)", "خَصَم "), (r"((?:الحكم|الحارس|السواق|الراجل|الواد|الولد|هو) )صفر(?=[ .،!])", r"\1صَفَّر"), (r"تنزل (?=شوية|السعر|لي شوية)", "تِنَزِّل "), (r"شد (?=حيل|ايد|إيد)", "شِدّ "), (r"خلي بال", "خَلّي بال"),
           (r"حافة (?=[ء-ي])", "حافِت "), (r"بطل (?=سكر|سجاير|سج|كلام|لعب|كدب|عياط|هزار|زعيق|صياح|رغي|شكوى|تفكير|نوم|دلع|تهريج|غباء|ت[ء-ي]|ا(?!ل)[ء-ي]|ال(?:تدخين|سجاير|كلام|هزار|لعب|عياط|كدب|زعيق|شغل|دلع|سكر|قهوة))", "بَطَّل "),
           (r"كلمته (?=ال[ء-ي]+ة)", "كِلْمِته "), (r"((?:مين|ايه|إيه|اللي|حد|محدش|كده) )(م?)زعلك(?=[ .،!؟]|$)", r"\1\2زَعَّلَك"), (r"خلفت (?=وعد|بوعد|معاد|ميعاد)", "خَلَفت "), (r"((?:خلفت|خَلَفت|خلف|نفذ|نفذت|فين|على|ده|نسيت|صدقت|كان) )وعد(ك|ه|ي|ها|هم|كم)(?=[ .،!؟]|$)", r"\1وَعْد\2"), (r"دور (?=في (?:جيب|الجيب|الدرج|الشنطة|شنطت|الدولاب|كل حتة|جوجل)|على )", "دَوَّر "), (r"(و?)سلم (?=نفسك|على|لي على)", r"\1سَلِّم "), (r"دفن (?=[أا]?[ء-ي]{2,})", "دَفَن "), (r"حكم (?=علي)", "حَكَم "), (r"نفسي (?:[أا]تقطع)(?![ء-ي])", "نَفَسي اتْقَطَع"), (r"نفسي (?=انقطع|بيتقطع|ضاق|راح)", "نَفَسي "), (r"وقع (?=على (?:ال)?(?:عقد|ورق|شيك|وصل|أوتوجراف|اوتوجراف))", "وَقَّع "),
           (r"غير (?=أقواله|اقواله|رأيه|رأيها|رأيي|رأيك|هدومه|كلامه|حياته|حياتي|اسمه|مكانه)", "غَيَّر "), (r"(بي|بت|هي|هت|ي|ت)خلص(?= (?:بسرعة|يوم|بدري|في|قبل|بعد|خالص|من غير|النهارده|بكرة)|[.!؟?،]|$)", r"\1ِخْلَص")]


_e = r"(?=[ .،,!؟?:]|$)"
SAY = [(r"((?:مين فيكم|مين|اللي|محدش|حد|هو|الواد|الولد|الكلب|الراجل|الأسد) )(أكل)(?= )", "ʔakal"), (r"((?:لحد ما|لما|وشه|وشها|بدأ|لونه|لونها|وشي) )(يصفر)" + _e, "jisˤfɑrr"), (r"((?:لحد ما|لما|وشه|وشها|بدأ|لونه|لونها|وشي) )(يحمر)" + _e, "jiħmarr"), (r"((?:وشه|لونه|وشي) )(اصفر|أصفر)" + _e, "ʔisˤfɑrr"),
       (r"()(حملت)(?= (?:البرنامج|التطبيق|الفيديو|اللعبة|الملف|نسخة|فيديو|لعبة|تطبيق|برنامج|أغنية|فيلم|الفيلم|الصورة|الصور))", "ħammilt"), (r"()(ورشة)(?= (?:ملح|فلفل|كمون|قرفة|سكر|بهارات|شطة|كزبرة|زعتر))", "wirɑʃʃit"), (r"()(رشة)(?= (?:ملح|فلفل|كمون|قرفة|سكر|بهارات|شطة|كزبرة|زعتر))", "rɑʃʃit"), (r"((?:مين|ايه|إيه|اللي|حد|محدش|كده) )(زعلك)" + _e, lambda to: "zaʕʕalak" if to != "f" else "zaʕʕalik"), (r"()(خلفت)(?= (?:وعد|بوعد|معاد|ميعاد|كلام))", "xalaft"),
       (r"((?:خلفت|خلف|نفذ|نفذت|فين|على|ده|نسيت|صدقت|كان|فاكر)\u0652? )(وعدك)" + _e, lambda to: "waʕdak" if to != "f" else "waʕdik"), (r"((?:خلفت|خلف|نفذ|نفذت|فين|على|ده|نسيت|صدقت|كان|فاكر)\u0652? )(وعدي)" + _e, "waʕdi"), (r"((?:خلف|نفذ|على|ده|نسي|كان) )(وعده)" + _e, "waʕdu"),
       (r"()(كلمته)(?= ال[ء-ي]+ة)", "kilmitu"), (r"((?:كاتم|كتمت|يكتم|اكتم|أكتم|خد|خدت|ياخد|آخد|أخد|قطع|ضيق|اتقطع) )(نفسي)" + _e, "nafasi"), (r"((?:كاتم|كتمت|يكتم|اكتم|أكتم|خد|خدت|ياخد|تاخد) )(نفسك)" + _e, lambda to: "nafasak" if to != "f" else "nafasik"), (r"((?:كتم|خد|أخد|اخد|ياخد|قطع) )(نفسه)" + _e, "nafasu"),
       (r"((?:فيه|لقيت|شفت|سم|لدغه|عضه|زي|كان فيه|جلد|راس) )(تعبان)(?= (?:كبير|طويل|سام|ضخم|كوبرا|صغير|اسود|أسود|في|ورا|تحت|جوه|لف)|[.،!؟]|$)", "tiʕbaːn"), (r"()(تعبان)(?= (?:كبير|طويل|سام|ضخم|كوبرا|بيزحف))", "tiʕbaːn"), (r"((?:بني) )(آدم|ادم)", "ʔaːdam"), (r"()(بني)(?= [آا]دم)", "bani"),
       (r"()(نزل)(?= (?:فيديو|الفيديو|حلقة|الحلقة|صورة|الصورة|صور|أغنية|اغنية|فيلم|بوست|البوست|ألبوم|لعبة|تطبيق|الفلوس|الشنط|السعر|الأسعار|سعر|خبر|الخبر))", "nazzil"), (r"()(طلع)(?= (?:الموبايل|موبايله|الفلوس|فلوس|المحفظة|محفظته|سكينة|السكينة|مسدس|المسدس|ورقة|الورقة|المفتاح|البطاقة|لسانه|كتاب|صورة|إشاعة))", "tˤɑllaʕ"), (r"()(رجع)(?= (?:الفلوس|فلوسي|فلوسه|الكتاب|الموبايل|الحاجة|كلامه))", "raɡɡaʕ"),
       (r"()(تسلم)(?= (?:إيد|ايد|لي|يا|عين)|[.،!؟]|$)", "tislam"), (r"()(يسلم)(?= (?:إيد|ايد|لسان|بقك|فمك))", "jislam"), (r"((?:الأكل|الاكل|الشاي|القهوة|الجو|الدم|الموضوع) )(برد)" + _e, "birid"), (r"(على )(بعد)(?= (?:[ء-ي]*متر|كيلو|خطوة|خطوات|ألف|مية|عشر|\\d))", "buʕd"),
       (r"()(بطل)(?= (?:بقى|بقا|كلام|عياط|زعيق|هزار|لعب|تدخين|ضحك|رغي|كدب|غباء|دلع|لف|يا|ت[ء-ي]+|ال[ء-ي]+ ده)|!|$)", "bɑtˤtˤɑl"), (r"()(بتطلع)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "bitˤtˤɑllaʕ"), (r"()(بيطلع)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "bijtˤɑllaʕ"), (r"()(هيطلع)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "hajtˤɑllaʕ"), (r"()(هتطلع)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "hatˤtˤɑllaʕ"), (r"()(يطلع)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "jitˤɑllaʕ"), (r"()(تطلع)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "titˤɑllaʕ"), (r"()(بيطلعوا)(?= (?:صوت|أصوات|ريحة|دخان|نار|فلوس|لسان|عينيه|كهربا|مية|حاجات|إشاعات|فيديوهات|فيديو|أغنية|حلقة))", "bijtˤɑllaʕu"), (r"()(طرد)(?= (?:ال[ء-ي]+|ابن|مرات|واحد|من ال))", "tˤɑrɑd"), (r"((?:إنت|انت|إنتي|انتي) )(خضتني)", "xɑdˤdˤetni"), (r"()(حكاية)(?= ما)", "ħekaːja"), (r"()(كلمة)(?= (?:شكرا|بحبك|آسف|اسف|سر|السر|حق|مرور|واحدة منك))", lambda to: "kilmit"),
       (r"()(غرق)(?= (?:الشوارع|البيت|الشقة|الدنيا|هدوم|المركب|البلد|نفسه|الأرض))", "ɣɑrrɑʔ"), (r"((?:في )(?:ال)?)()$^", ""), (r"((?:^|[،.,؟!] ?|صوتك |الصوت |وقال ))(علي)(?= (?:شوية|الصوت|صوتك|كمان|التليفزيون|الأغنية))", "ʕalli"), (r"((?:يوم|شهر|مرة|تعالى|يلا|روح) )(حط)(?= (?:[ء-ي]+ة?|\\d+)(?: |$))", "ħutˤtˤ"),
       (r"((?:عشرة|عشرين|تلاتين|أربعين|خمسين|ستين|سبعين|تمانين|تسعين|مية|خمسة|واحد|اتنين|تلاتة|\\d|\\d\\d) في )(المية|المئة|المائة)" + _e, "lmijja"), (r"()(مية)(?= في المية)", "mijja"), (r"((?:آبار|بير|بحر|خزانات|حلة|شوال|جردل|كباية|نقطة|رشة|شوية|لتر|لترين) )(مية)" + _e, "majja")]


def decided(t, to):
    for i, (a, s) in enumerate(SAY):
        def one(m):
            k = m[2] + "\u0652"
            SHE_SAID[k] = s(to) if callable(s) else s
            return m[1] + k
        if s:
            t = re.sub(rf"(?<![{L}])((?:و|ف)?)" + a, lambda m: m[1] + one([None, m[2], m[3]]), t)
    return t


def first(t):
    """عايز اعمل -> عايز أعمل"""
    from lafz import look
    t = re.sub(rf"(?<![{L}])((?:{'|'.join(sorted(WISH - ORDER_BEFORE - {'لما', 'كنت', 'عشان', 'علشان', 'نسيت', 'رحت', 'جيت', 'نزلت', 'المفروض'}))}|ما) )[أا](خد|كل)(ها|ه|هم|ك|لك|لي)?(?![{L}])", lambda m: m[1] + "آ" + m[2] + (m[3] or ""), t)
    t = re.sub(rf"(?<![{L}])((?!يلا |طب |و )[{L}]+ )ابق[ىي](?= )(?! (?:ا|قول|خد|هات|سلم|كلم|عد|تعال|فكر|خل|روح|بص|شوف))", r"\1أبقى", t)
    parts = re.split(rf"([^{L}\u064b-\u0652]+)", t)
    W = parts[0::2]
    for i, w in enumerate(W):
        if i and re.fullmatch(rf"ا[{L}]{{2,}}", w) and w[:2] != "ال" and parts[2 * i - 1].strip(" ") == "":
            c = w
            a = W[i - 1]
            b = W[i - 2] if i > 1 and parts[2 * i - 3].strip(" ") == "" else ""
            if (a in WISH - ORDER_BEFORE or a in ("يوم", "مرة", "ليلة") and b == "كل" or a in BETWEEN and b in WISH or a == "ما" and (b in WISH or b in ("كل", "أول", "اول", "وقت", "لحد", "لغاية", "ساعة", "طول"))) and (look("ي" + c[1:]) or look("بي" + c[1:]) or look("هي" + c[1:]) or c in ("استنى", "استني")):
                parts[2 * i] = w[: len(w) - len(c)] + "أ" + c[1:]
                W[i] = parts[2 * i]
    return "".join(parts)


ON = re.compile(rf"(?<![{L}])(و?)علي (?!قال|راح|جه|كان|هي|بي|ه[يت]|مش|ما|طلع|دخل|رجع|عمل|عايز|عاوز|زعل|وال?|و |ده |حسن|محمد|أحمد|احمد|سافر|نزل|عرف|شاف|اتجوز|صاحب|أخو|اخو|ابن|بابا|معلم|يا )(?=[{L}A-Za-z0-9])")
NAMED = re.compile(rf"(?:^|[.!؟?،]\s*|(?<![{L}])(?:يا|أستاذ|استاذ|عم|مع|قال|محمد|أحمد|اسمه|إسمه|و) ?)$")


def on(t):
    """علي البيت is on the house, not Ali: many people write both alike"""
    return ON.sub(lambda m: m[0] if NAMED.search(t[: m.start()]) and not re.match("علي (?:فكرة|طول|فين|كل|الأقل|حسب|مهل)", m[0] + t[m.end(): m.end() + 6]) else m[1] + "على ", t)


# One spelling, two verbs: the tea gets hot by itself (yisxan), somebody heats the tea (yisaxxan). What comes after it tells: a thing it is done to, or nothing.
ALONE = {q[0]: (q[1], q[2]) for q in (x.split(" ") for x in """خلص xlɑsˤ xɑllɑsˤ|صغر sˤɣɑr sˤɑɣɣɑr|سخن sxan saxxan|كبر kbar kabbar|نشف nʃaf naʃʃif|وسع wsaʕ wassaʕ|كتر ktar kattar|برد brad barrad|تقل tʔal taʔʔal|قصر ʔsˤɑr ʔɑsˤsˤɑr|رخص rxɑsˤ rɑxxɑsˤ|فضي fdˤɑ fɑdˤdˤi|سهر shar sahhar|تخن txan taxxan|بعد bʕid baʕʕad|ضيق dˤiːʔ dˤɑjjɑʔ|وقع ʔaʕ waʔʔaʕ""".split("|"))}
ALONE = {k: v for k, v in ALONE.items() if k not in ("ضيق", "وقع")}
WHO = {"ي": "ji", "ت": "ti", "ن": "ni", "بي": "biji", "بت": "biti", "بن": "bini", "هي": "haji", "هت": "hati", "هن": "hani", "ه": "ha", "ب": "ba", "أ": "ʔa"}
WHO2 = {"ي": "ji", "ت": "ti", "ن": "ni", "بي": "bij", "بت": "bit", "بن": "bin", "هي": "haj", "هت": "hat", "هن": "han", "ه": "ha", "ب": "ba", "أ": "ʔa"}
ITSELF = re.compile(rf"(?<![{L}\u064b-\u0652])([وف]?)(ي|ت|ن|بي|بت|بن|هي|هت|هن|ه|ب|أ)({'|'.join(ALONE)})(وا|)(?![{L}\u064b-\u0652])( [{L}]+)?")
WHEN = re.compile("ال(?:نهارده|نهاردة|سنة|شهر|صبح|ليل|ضهر|فجر|عصر|مغرب|ساعة|أسبوع|اسبوع|يوم|يومين|مرة|جاي|جاية|دنيا|جو|وقت|فيلم|ماتش|مسلسل|درس|كلام|عمر|حر)$")
DONE_TO = re.compile("(?:ال[ء-ي]+|كل|نص|شغل[ء-ي]*|مذاكرت[ء-ي]+|كلام(?:ه|ي|ك|ها)|نفس(?:ه|ها|ي|ك)|حجم[ء-ي]*|صوت[ء-ي]*|صورت[ء-ي]*|عقل(?:ه|ها|ك|ي)|دماغ(?:ه|ها|ك|ي)|شعر(?:ه|ها|ك|ي)|مكان|المكان|شوية|حبة|فلوس[ء-ي]+|لنا|لي|لك|له|لها|هدوم[ء-ي]*|مية|ميه)$")


THING = r"(?= (?:ال(?!واد|ولد|عيل|بنت|راجل|ناس|شاب|طفل|ابن|موضوع|حب|خوف|أمل|جو|دنيا)[ء-ي]{2,}|لي|لنا|حجم|صوت[ء-ي]?|كل ))"
KNEE = {"ه": "u", "ها": "ha", "ي": "i", "ك": "ak"}


def more_pairs(t):
    """an order to a man (make the letters bigger), what I did to a thing (I emptied the bag), a knee that is not a ride, eyes that grew weak"""
    def say(w, s):
        """a mark of its own, so that nothing after this decides again"""
        import lafz
        c = next((c for c, v in lafz.CODES.items() if v == s), None)
        if not c:
            SHE_SAID["ءءء\u0652"] = s
            c = lafz.code("ءءء\u0652")
        lafz.WAS[c] = w
        return c
    B, E = rf"(?<![{L}\u064b-\u0652])", rf"(?![{L}\u064b-\u0652])"
    t = re.sub(rf"(^\s*|[.!؟?،]\s*|يلا |طب |طيب |ممكن |لو سمحت )(و?)(كبر|صغر|وسع|قصر|نشف|برد|كتر|تقل|فضي)" + E + THING, lambda m: m[1] + m[2] + say(m[3], ALONE[m[3]][1]), t)
    t = re.sub(B + r"(و?)فضيت" + E + r"(?= (?:ال(?!دنيا|شوارع|بيت|شقة|بطارية)[ء-ي]{2,}|شنطت|جيوب|دولاب|مكان|لك|نفسي))", lambda m: m[1] + say("فضيت", "fɑdˤdˤeːt"), t)
    t = re.sub(B + r"((?:في |على |من )|(?:رجل|رجلي|رجله|رجلها|إيده|ايده|دراعه|ضهره)،? ?)(و?)ركبت(ه|ها|ي|ك)" + E, lambda m: m[1] + m[2] + say("ركبت" + m[3], "rukbit" + KNEE[m[3]]), t)
    t = re.sub(B + r"(و?)ركبت(ه|ها|ي|ك)" + E + r"(?= (?:ورم|وجع|بتوجع|واجع|اتكسر|مكسور|اتجرح|مجروح|وارم|اتخبط))", lambda m: m[1] + say("ركبت" + m[2], "rukbit" + KNEE[m[2]]), t)
    t = re.sub(B + rf"([{L}]+(?:ة|تي|ته|تها|تك)(?: [{L}]+)? )(و?)فضيت" + E, lambda m: m[1] + m[2] + say("فضيت", "fidˤjit"), t)
    t = re.sub(B + rf"(ال[{L}]+ )(و?)برد" + E + r"(?=\s*(?:$|[.!؟?،]|خالص|أوي|خلاص|من |وأنا|قبل))(?<!الجو برد)(?<!الدنيا برد)", lambda m: m[1] + m[2] + say("برد", "birid"), t)
    t = re.sub(r"(^\s*|[.!؟?،]\s*)وسع" + E + "(?= (?:كده|شوية|لي|من)|[.!؟?،]|$)", lambda m: m[1] + say("وسع", "wassaʕ"), t)
    t = re.sub(B + rf"((?:ده|هو|بابا|أخويا|اخويا|صاحبي|كريم|زياد|أحمد|احمد|محمد|الواد|الولد|الراجل|العامل|الطالب) )خلص" + E + r"(?= (?:ال(?!فيلم|يوم|وقت|كلام|درس|ماتش)[ء-ي]{2,}|كل |شغل|مذاكرت|أكل|واجب))", lambda m: m[1] + say("خلص", "xɑllɑsˤ"), t)      # he finished it, it is not over
    t = re.sub(B + "(و?)ورمت" + E, lambda m: m[1] + say("ورمت", "wirmit"), t)
    return re.sub(B + r"((?:نظر|سمع|جسم|صوت|قلب|عقل|بصر)(?:ي|ه|ها|ك)|النظر|الصوت|النور) ضعف" + E, lambda m: m[1] + " " + say("ضعف", "dˤeʕef"), t)


def itself(t):
    seen, t = {}, more_pairs(t)

    def one(m):
        p, w, z, after = m[2], m[3], m[4], (m[5] or "").strip()
        if p == "أ" and w not in ("خلص", "فضي", "سهر"):                     # أكتر أكبر أصغر: more, bigger, smaller
            return m[0]
        done = DONE_TO.match(after) and not WHEN.match(after) and not ENDS.match(after)
        quiet, loud = ALONE[w]
        if done:
            s = WHO2[p] + loud
        else:
            s = WHO[p] + quiet
        if z:
            s = (s[:-1] if s[-1] in "aiɑ" else s) + "u"
        k = m[2] + m[3] + m[4] + "\u0652"
        s = "ɑ".join(s.split("a")) if "ˤ" in s else s
        if seen.setdefault(k, s) != s:                                     # the same spelling twice in one line, said in two ways: this one gets a mark of its own
            import lafz
            c = next((c for c, v in lafz.CODES.items() if v == s), None)
            if not c:
                SHE_SAID["ءءء\u0652"] = s
                c = lafz.code("ءءء\u0652")
            lafz.WAS[c] = k[:-1]
            return m[1] + c + (m[5] or "")
        SHE_SAID[k] = s
        return m[1] + k + (m[5] or "")
    return ITSELF.sub(one, t)


def nutq(text, to=None):
    text = itself(first(on(decided(text, to))))
    text = re.sub(rf"(?<![{L}])((?:سمعت|سمع|سامع|سامعة|صوت|سمعنا|في) )خبط(?![{L}])", r"\1خَبْط", text)                         # a knocking, not "he knocked"
    text = DO.sub(lambda m: m[1] + m[2] + (re.sub('\u0650(?=.$)', '\u0650', ORDER[m[3]]) if not m[4] or ORDER[m[3]][-1] != 'ي' else ORDER[m[3]][:-1]) + m[4], text)
    for a, b in CONTEXT:
        text = re.sub(rf"(?<![{L}]){a}", b, text)
    text = re.sub(rf"((?:^|[.!؟?،])\s*|(?<![{L}])(?:ده|كلمة|على|ادتك|اديتك|كلام) )وعد(?=\s*(?:$|[.!؟?،]|مني|عليا|شرف))", r"\1وَعْد", text)
    text = re.sub(rf"(?<![{L}])أ(حكي|ستن|سمع|عمل|قرأ|كتب|شرب|فتح|قفل)(ي?لي|ي?لنا|وني|يني)(?![{L}])", r"ا\1\2", text)          # tell me!, not "I tell me"
    t = re.sub(rf"(?<![{L}])(الدنيا|الجو|النهارده|النهاردة|كان|في|عز ال)( ?)حر(?![{L}])", r"\1\2حَرّ", text)           # hot, not free
    t = re.sub(rf"(^|[.!،؟:]\s*|يلا |طب )(و?)حط (?=ال|لي|ده|دي)", r"\1\2حُطّ ", t)                    # put it!, not "he put"
    t = re.sub(rf"(?<![{L}])وحش (كبير|ضخم|مرعب|جاي|بيجري|طلع|هجم|غريب)", r"وَحْش \1", t)             # a monster, not "bad"
    t = re.sub(rf"(?<![{L}])(و|ب|ه|بي|هي|ن|بن|هن|ي|)دور(?= (?:على|عليه|عليها|عليك|عليا|لي|كويس|في كل))", r"\1دَوّر", t)      # looked for, not "a floor"
    t = re.sub(rf"(?<![{L}])(الدنيا|الجو|النهارده|النهاردة|كان|كانت|من ال|في ال|ال)( ?)برد(?![{L}])", r"\1\2بَرْد", t)           # cold weather, not "he caught a cold"
    t = re.sub(rf"(?<![{L}])هل تعلم(?![{L}])", "هل تَعْلَم", t)
    for a, b in {**WORDS, **{k: v for k, v in SAID.items() if v}}.items():
        t = re.sub(rf"(?<![{L}\u064b-\u0652]){a}(?![{L}\u064b-\u0652])", b, t)
    t = RODE.sub("\\1\\2\u064f", ME_WHO.sub("\\1\u064f", BODY_F.sub("\\1\u0652", t)))
    t = re.sub(rf"(?<![{L}])(و?)تلت (?=(?:{'|'.join(sorted(PLURALS))})(?![{L}]))", r"\1تلات ", t)
    t = who_did(reaches(NEG.sub(r"\1ما\2", VERB_L.sub(_join, _numbers(t))), to), to)
    t = re.sub(rf"(?<![{L}])(رفع|رفعوا|رفعنا|بنرفع|نرفع|تحية|يرفرف|لون|ألوان) (ال|)علم(?![{L}])", r"\1 \2عَلَم", t)
    t = re.sub(rf"(?<![{L}])(و?)أمر (?=ي|بـ|ال[{L}]+ ي)", r"\1أَمَر ", t)
    t = re.sub(rf"(?<![{L}])(كل ال|ال|بال|في ال)كتب(?![{L}])", r"\1كُتُب", t)
    t = re.sub(rf"(?<![{L}])(و?)مرات (?={KIN}(?![{L}]))", r"\1مِرات ", t)            # his wife, not "times"
    t = re.sub(rf"(?<![{L}])(حكا|روا|هوا|نها|بدا)ية (?=[{L}]{{2,3}}(?![{L}]))(?!دي|ده|قبل|بعد|عند|زي|كان|في|من|على|مع|أو|او|مش|بس|يا|عن|هي|هو|كل|لو|أي|اي|جت|حلو|زي)", r"\1يت ", t)       # hikayt hobb
    t = NEG.sub(r"\1ما\2", t)
    t = VERB_L.sub(_join, t)
    t = THERE.sub(r"\1فيه ", t)
    if to:
        h = "\u064e" if to == "m" else "\u0650"

        def side(m):
            w = m[0]
            return w if w in ROOT_K or len(w) < 3 else w + h
        t = re.sub(rf"(?<![{L}\u064b-\u0652])[{L}\u064b-\u0652]+ك(?![{L}\u064b-\u0652])", side, t)
    return t

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    assert nutq("أنا قلت لك ما تلمسش حاجتي", "m") == "أنا قلتلكَ ماتلمسش حاجتي"
    assert nutq("في ايه في البيت") == "فيه ايه في البيت"
    assert nutq("هقول لك ايه") == "هقولك ايه"
    assert nutq("قلتلك مية مرة") == "قلتلك 100 مرة"
    assert nutq("عاوز كوباية مية ساقعة") == "عاوز كوباية ميه ساقعة"
    assert nutq("قالوا لي") == "قالولي"
    assert nutq("مية وخمسين جنيه") == "مية وخمسين جنيه"
    print("rules ok")
    from rival import ask
    B = ["قلتلك مية مرة.", "معايا تلتمية جنيه.", "بمية جنيه بس.", "معايا ألف وتلتمية جنيه.", "اشرب مية ساقعة.", "المية مقطوعة.", "مية في المية.", "قريت خمسة كتب.", "قعدت تلاتة أيام.", "حكاية حب.", "مرات أخويا كدابة.", "إن شاء الله نروح.",
         "قالوا لي استنى.", "شفت الضابط اللي كسر الباب؟", "قومي يا بنتي اعملي كشري.", "الشقة بخمسمية ألف جنيه.", "ليها ميت حكاية.", "عندي مية سبب."]
    A = [nutq(b) for b in B]
    for q in (B, A):
        ph = [w.strip() for w in ask(" ".join(q), "Male")[1][-1].replace(" ", "").replace("<sp>", " ").split("\n") if w.strip()]
        print("\n".join(f"  {x}   {y}" for x, y in zip(q, ph)) if len(ph) == len(q) else ph, "\n")
