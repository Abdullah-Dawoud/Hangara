"""tasrif: the Cairene verb and noun, grown from their stems.

A verb is given by three things: its letters, how he said it (past) and how he says it (present, without the ji-). Everything else follows by rule: who does it, when, and to whom.
Written by hand from the grammar of Cairo; an open dictionary was only used to find out which words the old reader got wrong.
"""
import re

V = "aeiouɑ"


def tone(s):
    """i, u beside ħ and ʕ open to e, o; a beside a heavy letter is dark"""
    s = re.sub("(?<=[ħʕ])[iu](?=[^ː]|$)|[iu](?=[ħʕ])", lambda q: {"i": "e", "u": "o"}[q[0]], s)
    if "ˤ" in s:
        s = re.sub("(?<=ˤ)i(?=[^ː])|i(?=[stdz]ˤ)", "e", s).replace("a", "ɑ")
    return s


# letters past present. Three plain letters
PLAIN = """خرج xaraɡ xruɡ|دخل daxal dxul|قعد ʔaʕad ʔʕud|طلب tˤalab tˤlub|كتب katab ktib|سكن sikin skun|صرخ sˤarax sˤrux|شكر ʃakar ʃkur|رقص raʔasˤ rʔusˤ|قرص ʔarasˤ ʔrusˤ|قرش ʔaraʃ ʔruʃ|نفخ nafax nfux|ضرب dˤarab dˤrab|هرب hirib hrab|شرب ʃirib ʃrab|
سمع simiʕ smaʕ|عرف ʕirif ʕraf|فهم fihim fham|لعب liʕib lʕab|ركب rikib rkab|لبس libis lbis|مسك misik msik|نزل nizil nzil|كسب kisib ksab|تعب tiʕib tʕab|زعل ziʕil zʕal|غلط ɣilitˤ ɣlatˤ|كبر kibir kbar|صغر sˤiɣir sˤɣar|سهر sihir shar|ضحك dˤiħik dˤħak|سكت sikit skut|قدر ʔidir ʔdar|
حفظ ħifizˤ ħfazˤ|حضر ħidˤir ħdˤar|خسر xisir xsar|غضب ɣidˤib ɣdˤab|فضل fidˤil fdˤal|كره kirih krah|نجح niɡiħ nɡaħ|ندم nidim ndam|رجع riɡiʕ rɡaʕ|طلع tˤiliʕ tˤlaʕ|زهق zihiʔ zhaʔ|غرق ɣiriʔ ɣraʔ|عطش ʕitˤiʃ ʕtˤaʃ|عطس ʕitˤis ʕtˤas|فرح firiħ fraħ|
فتح fataħ ftaħ|قفل ʔafal ʔfil|عمل ʕamal ʕmil|حلم ħilim ħlam|سأل saʔal sʔal|بعت baʕat bʕat|لمس lamas lmis|كسر kasar ksar|رفع rafaʕ rfaʕ|دفع dafaʕ dfaʕ|قطع ʔatˤaʕ ʔtˤaʕ|منع manaʕ mnaʕ|جمع ɡamaʕ ɡmaʕ|زرع zaraʕ zraʕ|خلع xalaʕ xlaʕ|مسح masaħ msaħ|
سرق saraʔ sraʔ|حرق ħaraʔ ħraʔ|قلب ʔalab ʔlib|غسل ɣasal ɣsil|كشف kaʃaf kʃif|كدب kidib kdib|صرف sˤaraf sˤrif|حلف ħilif ħlif|حبس ħabas ħbis|عزم ʕazam ʕzim|ظلم zˤalam zˤlim|خطف xatˤaf xtˤaf|شهق ʃahaʔ ʃhaʔ|همس hamas hmis|خبط xabatˤ xbatˤ|ربط rabatˤ rbutˤ|ظبط zˤabatˤ zˤbutˤ|
شغل ʃaɣal ʃɣil|وعد waʕad wʕid|كشر kaʃʃar kaʃʃar|قتل ʔatal ʔtil|دبح dabaħ dbaħ|لحق liħiʔ lħaʔ|شخر ʃaxxar ʃaxxar|رسم rasam rsim|درس daras dris|نقل naʔal nʔil|هجم haɡam hɡim|لحم laħam lħum|كنس kanas knus|فرش faraʃ frʃ|طبخ tˤabax tˤbux|حكم ħakam ħkum|نشر naʃar nʃur|
رفض rafadˤ rfudˤ|حصل ħasˤal ħsˤal|بصم basˤam bsˤum|فصل fasˤal fsˤil|لزم lizim lzam|حسب ħasab ħsib|حسد ħasad ħsid|شتم ʃatam ʃtim|هدم hadam hdim|خدم xadam xdim|كتم katam ktim|قسم ʔasam ʔsim|سند sanad snid|حضن ħadˤan ħdˤun|خنق xanaʔ xnuʔ"""

# the middle letter doubled (or four letters): the stem stays the same in the past and the present
DOUBLE = """بلغ ballaɣ|رقم raqqam|وقت waqqat|سهل sahhil|جوز ɡawwiz|بين bajjin|متع mattaʕ|شيش ʃajjiʃ|بيض bajjadˤ|مجد maɡɡid|حذر ħazzar|فكر fakkar|لون lawwin|جدد ɡaddid|حدد ħaddid|خزن xazzin|صمم sˤammim|غير ɣajjar|رتب rattib|قدم ʔaddim|نظم nazˤzˤam|وضح wadˤdˤaħ|وفر waffar|
زين zajjin|صور sˤawwar|أجل ʔaɡɡil|أكد ʔakkid|حلل ħallil|ركز rakkiz|شجع ʃaɡɡaʕ|هدد haddid|حمل ħammil|كلم kallim|فتش fattiʃ|وزع wazzaʕ|نفذ naffiz|مثل massil|لمع lammaʕ|دلع dallaʕ|زوق zawwaʔ|هزر hazzar|قشر ʔaʃʃar|عور ʕawwar|جهز ɡahhiz|جرب ɡarrab|كمل kammil|صدق sˤaddaʔ|
سجل saɡɡil|علق ʕallaʔ|علم ʕallim|سلم sallim|قرر qarrar|كرر karrar|برر barrar|طبق tˤabbaʔ|طلق tˤallaʔ|عبر ʕabbar|عوض ʕawwadˤ|قلد ʔallid|قيم qajjim|كسل kassil|نقط naʔʔatˤ|نور nawwar|ورط warratˤ|يأس jaʔʔas|دخن daxxan|رحب raħħab|شرف ʃarraf|صلح sˤallaħ|
عيط ʕajjatˤ|فسح fassaħ|فطر_ fatˤtˤar|لحن laħħan|هرج harraɡ|خرف xarraf|زود zawwid|كبر_ kabbar|لخبط laxbatˤ|نرفز narfiz|ترجم tarɡim|برمج barmiɡ|فرفش farfiʃ|شقلب ʃaʔlib|دردش dardiʃ|زغرط zaɣratˤ|هلوس halwis|بهدل bahdil|فبرك fabrik|عصلج ʕasˤlaɡ|تهته tahtih|شخبط ʃaxbatˤ|كركب karkib|بعتر baʕtar|طبطب tˤabtˤab|كلبش kalbiʃ|بحلق baħlaʔ|خربش xarbiʃ|دحرج daħraɡ|زحلق zaħlaʔ|رفرف rafraf|لغوص laɣwasˤ|فنش finniʃ"""

# the last letter doubled
TWIN = """حس ħass ħiss|حب ħabb ħibb|حط ħatˤtˤ ħutˤtˤ|رد radd rudd|شد ʃadd ʃidd|عد ʕadd ʕidd|لم lamm limm|لف laff liff|فك fakk fukk|شك ʃakk ʃukk|بص basˤsˤ busˤsˤ|خف xaff xiff|خش xaʃʃ xuʃʃ|دق daʔʔ duʔʔ|رن rann rinn|زق zaʔʔ zuʔʔ|سد sadd sidd|شم ʃamm ʃimm|صب sˤabb sˤubb|ضم dˤamm dˤumm|غش ɣaʃʃ ɣiʃʃ|
كح kaħħ kuħħ|هد hadd hidd|هز hazz hizz|حل ħall ħill|دل dall dill|ذل zall zill|مد madd midd|مص masˤsˤ musˤsˤ|جر ɡarr ɡurr|حك ħakk ħukk|عض ʕadˤdˤ ʕudˤdˤ|قص ʔasˤsˤ ʔusˤsˤ|ظن zˤann zˤunn|حج ħaɡɡ ħiɡɡ|أصر ʔasˤarr sˤirr|فش faʃʃ fiʃʃ|تف taff tiff|لخ laxx luxx|غم ɣamm ɣimm"""

# (letters, past, present) that end in a vowel. The past ends in a or i, the present in i or a
OPEN = """مشي miʃi mʃi|نسي nisi nsa|رمي rama rmi|بكي baka bki|جري ɡiri ɡri|حكي ħaka ħki|قري ʔara ʔra|بني bana bni|شوي ʃawa ʃwi|كوي kawa kwi|غني ɣanna ɣanni|غطي ɣatˤtˤa ɣatˤtˤi|خبي xabba xabbi|ربي rabba rabbi|سمي samma sammi|وري warra warri|عدي ʕadda ʕaddi|صلي sˤalla sˤalli|سلي salla salli|خلي xalla xalli|
حلي ħalla ħalli|هني hanna hanni|نقي naʔʔa naʔʔi|زكي zakka zakki|لبي labba labbi|عبي ʕabba ʕabbi|صفي sˤaffa sˤaffi|قوي ʔawwa ʔawwi|ضحي dˤaħħa dˤaħħi|رضي ridˤi rdˤa|صحي sˤiħi sˤħa|غلي ɣili ɣla|هدي hidi hda|وصي wasˤsˤa wasˤsˤi|سوي sawwa sawwi|فضي fidˤi fdˤa"""

SKIP = set("حشيش حزين بنت حربي حلبي حجري هرمي حسلي حرمي بندق قوت كويت كويتي بنور بلون بفضل بغضب تصرف تجمع تحكمي أشرف أمجد أشجع أطلق ألمع أبيض أمثل أعور بشرف بعوض مشت خشوا شدوا حطوا لموا ردوا سدوا هزوا لفوا فكوا زقوا دقوا صبوا غشوا كحوا حلوا شكيتي شكيتوا شكيت شكينا تشكي تشكوا بيشكوا بتشكي بتشكوا هيشكوا هتشكي هتشكوا يشكوا تخفي أسمي أوفر بنجر هلم تسلمي سلمتي حدود حددت بحري بحار سمت سلت قوت نفخت دفعتي بصوا خلينا ورينا وريت سمينا هدينا بيعدي هواك نحلها فصلنا فصلنه حصلي نفضل شغلت شغلنا سهلت مثلت قلدت بلغت رتبنا جدعان عيطي وقتها جربي كملي ركزي جهزي رقصنا صدقنا صدقت جوزت جوزتي نزلنا وقتت لونتي مثلتي مثلنا تمن تمثل تقدم تكون تحمل تعلم تكلم تغير تحرك تصور تجوز تأكد تأجل تهدد تحدد تجدد تطور تركز تشرف تلون تجهز تخزن تسجل تسلم تصدق تعلق تقرر تكرر بيني بينا بينك بينها بينهم بينه بيننا عدي حلي علي نورت نورنا صورنا صورتي صوري صورة صورتك صورته صورك صوره كلمتي كلمنا كلمت كلمة قدم قدمي قدمك قدمه قدمنا علم علمي علمنا علمك علمت سلم سلمي حملت حملي فكرت فكرتي فكرنا فكري فكرة شغلي شغلك شغله شغلنا شغلها شغل طلبي طلبك طلبه لعبي لعبك لعبتي "
           "لعبنا كتبي كتبك كتبه كتبها كتبت كتب حسابي ضربتي حضني حضنك حضنه حضنها حضنت حضن فرح فرحي فرحك فرحت فرحتي فرحنا تعبي تعبك تعبه تعبنا حلمي حلمك حلمه حلمت حلمنا حلمتي عمل عملك عمله عملي خدمتي خدمة قسمي قسمك قسمه قسم درسي درس درسك درسه حكمي حكمك حكمه حكم حقي حبي حبك حبه حبها حبنا حبهم حبيت حب شكي شك ردي ردك رده رد "
           "ردها حلك حله حلها حل حلنا حلي عدد لون لوني لونك لونه لونها لونت وقت وقتي وقتك وقته وقتها وقتنا وقتهم سهل سهلي مثل مثلك مثلي مثله مثلها بين صور نور نوري نورك نوره دلع دلعي جوز جوزي جوزك جوزها جوزنا بيض بيضك بيضه بيضتي رقم رقمي رقمك رقمه رقمها رقمنا وضح طور دخن كسل عبر عبرت خرف فرج فرش هرج جهاز شمي شم دمي هم "
           "كبر كبري كبرت صغر صغرت سهري سهر رقص رقصي رقصتي رقصك ضحك ضحكي ضحكك ضحكتي ضحكته ضحكتها ضحكتك نفس نفسي ظلم ظلمي غضب غضبي غضبك ندم ندمي ركبتي ركبي ركبت شهر حضر دبح طبخ طبخي طبخك هدم صرف كشف كسب كدب كدبي حرق فصل فصلي فصلك عدل لزم حسب خنق سند سرق وعد وعدك وعدي وعده غلط غلطي غلطتي غلطك غلطت زعل زعلك زعلي زعله "
           "مص قص قصي عض صب مد هد جر غم سد مل بني بنيت شوي شوية قوي خلي هدي نقي زكي صفي صلي غني ربي عبي سمي وري رمي فضي رضي صحي حلي حلو تف لخ قلب قلبي قلبك قلبه قلبها قلبنا قلبهم قلبت حمل حملك عدنا عدت حطت كنس بصم بصمتي لحم لحمي لحمك فطر فطرت هز هزت مجد بلغ رتب رتبت رتبتي خبط همس همستي شد شدة عد عدة حد حدي نقل نقلك نقلت "
           "خفت خفنا شمت دقت دقنا مرت عدوا عدت رنت كحت زقت لمت لمتي أسهل أوضح أجدد أقدم أحلى أحلي أغلى أغلي أقوى أقوي أهدى أهدي أكبر أصغر أبين أمتع أكسل أبلغ أفضل أحضر أفرح أتعب أندم أصور أنور أجمع أكره أكرم أطور منع دفع جمع جمعت زرع سكن سكنك سكني عزم قطع قطعت قطعة قطعتي قطعنا قطعك رفع كسر كسرت كسرة غسل فتح فتحت فتحة حبس قتل قتلت شرب شربت شربة قعد خسر سمعت مسك مسكت لمس لمست لمستي لمستك كره خطف لبس لبسي لبسك لبسه لبسها لبسنا نشر رسم رسمي رسمتي رسمك رسمت نزل نزلت طلع طلعت رجع رجعت وصل وصلت شتم".split())       # these are also other words, or somebody else already decides them


def past(P):
    """how he said it -> every one of them who said it"""
    if P[-1] in "ai":
        e, b = ("iː" if P[-1] == "i" else "eː"), P[:-1]
        she = b + ("jit" if P[-1] == "i" and len(b) < 5 else "it")
        they = b + ("ju" if P[-1] == "i" and len(b) < 5 else "u")
        return {"يت": b + e + "t", "يتي": b + e + "ti", "يتوا": b + e + "tu", "ينا": b + e + "na", "ت": she, "وا": they}
    if re.search(r"([^aeiou]ˤ?)\1$", P):
        return {"يت": P + "eːt", "يتي": P + "eːti", "يتوا": P + "eːtu", "ينا": P + "eːna", "ت": P + "it", "وا": P + "u"}
    m = re.match("^([^aeiou]ˤ?i[^aeiou]ˤ?)i([^aeiou]ˤ?)$", P)
    b = m[1] + m[2] if m else P
    return {"ت": P + "t", "تي": P + "ti", "توا": P + "tu", "نا": P + "na", "وا": b + "u"}


def now(N):
    """how he says it -> every one of them who says it, will say it, may say it"""
    two = N[1:2] not in tuple(V) and not re.match(f"[^{V}]ˤ[{V}]", N)       # two letters stand together at the head: they need a vowel before them
    u = "i"                                                                  # yidxul and yudxul are both Cairo; the real recordings lean, a little, to the first
    if not two:
        F = {"ي": "ji", "ت": "ti", "ن": "ni", "بي": "bij" if N[1] in V or N[2] in V else "biji", "بت": "bit", "بن": "bin", "هي": "haj", "هت": "hat", "هن": "han", "حي": "ħaj", "حت": "ħat", "حن": "ħan"}
    else:
        F = {"ي": "j" + u, "ت": "t" + u, "ن": "n" + u, "بي": "bij" + u, "بت": "bit" + u, "بن": "bin" + u, "هي": "haj" + u, "هت": "hat" + u, "هن": "han" + u, "حي": "ħaj" + u, "حت": "ħat" + u, "حن": "ħan" + u}
    F.update({"أ": "ʔa", "ب": "ba", "ه": "ha", "ح": "ħa"})
    b = N[:-1] if N[-1] in "ai" else N
    out = {}
    for p, q in F.items():
        out[p, ""] = q + N
        if p in ("ت", "بت", "هت", "حت"):
            out[p, "ي"] = q + b + "i"
        if p in ("ت", "بت", "هت", "ي", "بي", "هي", "حت", "حي"):
            out[p, "وا"] = q + b + "u"
    return out


SHORT = set("نحس نحب نحط نبص نشد نلم نلف بحب بحس بحط بشد بلف بشك نشك تحب تحس تحط ترد تشد تلف تبص تشك يحب يحس يحط يرد يشد يلم يلف يبص يشك هحب هحس هحط هرد هشد هلم هلف هبص بخش نخش تخش هخش يخش يزق يهز يسد يدق يرن يعض يعد يغش يحك يضم أحب أحس أرد أحط أبص أشك أخش أعد".split())       # of the three-letter forms only these are safe: بعد, بعض, نحل, برد are other words
SELF = set("كلم علم جوز غير حرك صدق سلم قدم نور جمع طور حدد جدد شرف لخبط كسر وضح حمل بين أجل أكد خرف ورط صور".split())     # بتكلم: "I talk" (batkallim) as often as "you talk to" (bitkallim): left to who_did and the book
MOVE = set("خرج دخل قعد نزل طلع رجع هرب فرح زعل ضحك غرق سهر كبر سكت صغر وقف حضر نجح شرب لبس ركب فهم لعب تعب ندم غلط زهق عطش خسر فضل رقص صرخ غضب عطس حلم".split())     # nobody is there to have it done to him; with a suffix it is the doubled sister, or a noun
TO_TWIN = {"ه": "u", "ها": "aha", "هم": "uhum", "ني": "ini", "ك": "ak", "كم": "ukum", "كو": "uku", "نا": "ina"}      # no three consonants in a row: yiħibbaha, yiħibbina
TO_OPEN = {"ه": "h", "ها": "ha", "هم": "hum", "ني": "ni", "ك": "k", "كم": "kum", "كو": "ku", "نا": "na"}
TO = {"ه": "u", "ها": "ha", "هم": "hum", "ني": "ni", "ك": "ak", "كم": "kum", "كو": "ku", "نا": "na"}


def verbs():
    B = {}
    def put(w, s, over=False):
        if w not in SKIP and len(w) > 2 and (over or w not in B):
            B[w] = tone(s)
    for kind, T in (("plain", PLAIN), ("double", DOUBLE), ("open", OPEN), ("twin", TWIN)):
        for e in T.replace("\n", "").split("|"):
            w, P, *N = e.split(" ")
            N = N[0] if N else P
            only_to, w = w.endswith("_"), w.rstrip("_")                      # its quiet sister is more common: only when somebody is there to have it done to him
            if N == "frʃ":
                N = "friʃ"
            r = w[:-1] if kind == "open" else w
            if not only_to:
                for e2, s in past(P).items():
                    if e2 == "ت" and kind != "open" and kind != "twin":
                        continue                                             # "katabt" or "katabit": who_did decides
                    put(r + e2, s)
            for (p, e2), s in now(N).items():
                if p == "بت" and w in SELF and not e2:
                    continue
                if kind == "twin" and len(p + w + e2) < 4 and p + w not in SHORT:
                    continue
                last = "" if e2 else w[-1] if kind == "open" else ""
                if kind == "open" and N[-1] == "a" and not e2:
                    last = "ى"
                if not only_to:
                    put(p + r + last + e2, s)
                if e2 == "" and kind in ("plain", "double", "twin") and p != "ب" or e2 == "" and kind == "double":
                    for o, z in (TO_TWIN if kind == "twin" else {} if w in MOVE and w not in ("شرب", "لبس", "ركب", "فهم") else TO).items():
                        put(p + w + o, s + z)
                if e2 == "" and kind == "open" and (w in "نسي رمي حكي قري لقي بني شوي كوي" or len(set(P)) and re.search(r"([^aeiou]ˤ?)\1", P)):
                    for o, z in TO_OPEN.items():
                        put(p + r + ("ا" if N[-1] == "a" else "ي") + o, s + "ː" + z)
    return B


# letters sound. Nouns and other words that the old reader said wrongly; the article and the small words before them come by rule
NAMES = """حمار ħumaːr|حمارة ħumaːra|حصان ħusˤaːn|صندوق sˤanduːʔ|صناديق sˤanadiːʔ|ديسمبر disimbir|نسر nisr|كحل kuħl|برنيطة burneːtˤa|برنيتة burneːtˤa|وزة wizza|سقوف suʔuːf|سطوح sutˤuːħ|سطح satˤħ|رخيص rixiːsˤ|رخيصة rixiːsˤa|رخاص ruxaːsˤ|حيطان ħitˤaːn|حطان ħitˤaːn|أوض ʔuwadˤ|اوض ʔuwadˤ|دولاب dulaːb|دلاب dulaːb|دواليب dawaliːb|
نحاس niħaːs|دخان duxxaːn|مزة muzza|جناح ɡinaːħ|سوتيان sutjaːn|فخدة faxda|كبريت kabriːt|شبت ʃabatt|رصاص rusˤaːsˤ|رصاصة rusˤaːsˤa|كيس kiːs|اكياس ʔakjaːs|أكياس ʔakjaːs|سقالة siʔaːla|بطريق batˤriːq|رمادي rumaːdi|كتان kittaːn|بنج binɡ|تملي tamalli|سميط simiːtˤ|كاوتش kawitʃ|كويتش kawitʃ|بوصلة bosˤla|ابجورة ʔabaʒoːra|أبجورة ʔabaʒoːra|بوية boːja|
طربيزة tˤarabeːza|ترابيزة tarabeːza|ترابيزات tarabizaːt|زهري zahri|كشك kuʃk|أكشاك ʔakʃaːk|ازازة ʔizaːza|إزازة ʔizaːza|أزازة ʔizaːza|قزازة ʔizaːza|ازايز ʔazaːjiz|قزاز ʔizaːz|بلياردو biljardu|كوتشينة kutʃeːna|فيلا villa|كمترى kummitra|كمترة kummitra|يادوب jadoːb|كباريه kabareːh|قنا ʔina|باسبور basboːr|بسبور basboːr|البحيرة ʔilbeħeːra|شاليموه ʃalimoːh|شليموه ʃalimoːh|
كريز kireːz|كازوزة kazuːza|كازوزه kazuːza|اشطة ʔiʃtˤa|قشطة ʔiʃtˤa|اشطا ʔiʃtˤa|بمبة bamba|بمبا bamba|بيبرونة bibroːna|ببرونة bibroːna|بسكلتة baskiletta|بسكلته baskiletta|كلاكس kalaks|لموني lamuːni|ليموني lamuːni|لمون lamuːn|ليمون lamuːn|عضام ʕidˤaːm|شداد ʃudaːd|سنن sunan|خرم xurm|رز ruzz|عيش ʕeːʃ|عيشة ʕiːʃa|بصل basˤal|توم toːm|فلفل filfil|بامية bamja|ملوخية muluxijja|
محشي maħʃi|طعمية tˤaʕmijja|فلافل falaːfil|بسبوسة basbuːsa|كنافة kunaːfa|قطايف ʔatˤaːjif|جمبري ɡambari|فسيخ fisiːx|رنجة rinɡa|عيال ʕijaːl|رجالة riɡɡaːla|ستات sittaːt|بنات banaːt|ولاد wilaːd|عريس ʕariːs|عروسة ʕaruːsa|جزمة ɡazma|جزم ɡizam|شراب ʃaraːb|شنطة ʃantˤa|شنط ʃunatˤ|بنطلون bantˤaloːn|قميص ʔamiːsˤ|قمصان ʔumsˤaːn|فستان fustaːn|فساتين fasatiːn|نضارة nadˤdˤaːra|
عربية ʕarabijja|عربيات ʕarabijjaːt|اتوبيس ʔutubiːs|أتوبيس ʔutubiːs|ميكروباص mikrubaːsˤ|توكتوك tuktuk|موتوسيكل mutusikl|عجلة ʕaɡala|طيارة tˤajjaːra|مطار matˤaːr|كوبري kubri|شارع ʃaːriʕ|شوارع ʃawaːriʕ|حارة ħaːra|عمارة ʕimaːra|شقة ʃaʔʔa|شقق ʃuʔaʔ|سلالم salaːlim|اسانسير ʔasanseːr|أسانسير ʔasanseːr|بلكونة balakoːna|مطبخ matˤbax|حمام ħammaːm|تلاجة tallaːɡa|غسالة ɣassaːla|بوتاجاز butaɡaːz|
مكنسة maknasa|مروحة marwaħa|تكييف takjiːf|تليفزيون tilivizjoːn|تلفزيون tilivizjoːn|تليفون tilifoːn|موبايل mubajl|لابتوب labtob|فيديو vidju|فيديوهات vidjuhaːt|دكتور duktoːr|دكتورة duktoːra|دكاترة dakatra|مستشفى mustaʃfa|مستشفي mustaʃfa|صيدلية sˤajdalijja|برشام birʃaːm|حقنة ħuʔna|صداع sˤudaːʕ|سخونية suxunijja|كحة kuħħa|وجع waɡaʕ|"""
OTHERS = """حيلة ħiːla|كسلان kaslaːn|تعبان taʕbaːn|عيان ʕajjaːn|بردان bardaːn|حران ħarraːn|عطشان ʕatˤʃaːn|زعلان zaʕlaːn|فرحان farħaːn|غضبان ɣadˤbaːn|سهران sahraːn|سرحان sarħaːn|غرقان ɣarʔaːn|زهقان zahʔaːn|قرفان ʔarfaːn|خسران xasraːn|كسبان kasbaːn|ندمان nadmaːn|مبسوط mabsuːtˤ|مخنوق maxnuːʔ|مكسوف maksuːf|مشغول maʃɣuːl|معقول maʕʔuːl|مجنون maɡnuːn|مرعوب marʕuːb|مظبوط mazˤbuːtˤ|مزبوط mazˤbuːtˤ|
خصوصا xusˤuːsˤan|بصراحة bisˤaraːħa|بسرعة bisurʕa|بشويش biʃweːʃ|بالراحة birraːħa|بالظبط bizˤzˤabtˤ|على طول ʕalatˤuːl|قرض qardˤ|اقتصاد ʔiqtisˤaːd|مؤتمر muʔtamar|مسلسل musalsal|مسلسلات musalsalaːt|مسرحية masraħijja|أغنية ʔuɣnijja|اغنية ʔuɣnijja|اغاني ʔaɣaːni|أغاني ʔaɣaːni|فرقة firʔa|ملعب malʕab|مدرب mudarrib|لاعب laːʕib|لعيبة liʕʕiːba|حكم ħakam|
هدية hidijja|هدايا hadaːja|عيد ʕiːd|أعياد ʔaʕjaːd|عزومة ʕuzuːma|خناقة xinaːʔa|خناقات xinaʔaːt|مصيبة musˤiːba|مصايب masˤaːjib|بهدلة bahdala|دوشة dawʃa|زحمة zaħma|ضلمة dˤalma|نكتة nukta|نكت nukat|سجارة siɡaːra|سجاير saɡaːjir|دباديب dabadiːb|عفريت ʕafriːt|عفاريت ʕafariːt|حرامي ħaraːmi|حرامية ħaramijja|ظابط zˤaːbitˤ|ظباط zˤubbaːtˤ|عسكري ʕaskari|عساكر ʕasaːkir|محامي muħaːmi|محامية muħamijja|
قاضي ʔaːdˤi|جاسوس ɡasuːs|بطل batˤal|أبطال ʔabtˤaːl|ابطال ʔabtˤaːl|بواب bawwaːb|جزار ɡazzaːr|نجار naɡɡaːr|سباك sabbaːk|كهربائي kahrabaʔi|كهربا kahraba|مقاول muʔaːwil|تاجر taːɡir|تجار tuɡɡaːr|زبون zibuːn|زباين zabaːjin|مرتب murattab|فلوس filuːs|جنيه ɡineːh|قرش ʔirʃ|قروش ʔuruːʃ|ميدان midaːn|تمثال timsaːl|هرم haram|أهرامات ʔahramaːt|متحف matħaf|نيل niːl|فرعون farʕoːn|فراعنة faraʕna|"""


def names():
    B = {}
    sun = dict(zip("تدزرسشصضطظنث", "t d z r s ʃ sˤ dˤ tˤ zˤ n s".split()))
    for T in (NAMES, OTHERS):
        for e in filter(None, T.replace("\n", "").split("|")):
            *w, s = e.split(" ")
            w, s = " ".join(w), tone(s)
            if " " in w:
                continue
            if w.startswith("ال"):
                w, s = w[2:], s[3:]
            al = "ʔi" + sun[w[0]] + s if w[0] in sun else "ʔil" + s
            for p, q in (("", s), ("و", "wi" + s), ("ف", "fa" + s), ("ب", "bi" + s), ("ل", "li" + s), ("ال", al), ("وال", "w" + al[1:]), ("بال", "b" + al[1:]), ("فال", "f" + al[1:]), ("لل", "l" + al[1:]), ("ولل", "wil" + al[1:]), ("وبال", "wib" + al[1:]), ("هال", "ha" + al[2:])):
                if p == "و" and s.startswith("ʔi"):
                    q = "wi" + s
                B.setdefault(p + w, q)
    return B


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    B = verbs()
    print(len(B), len(names()))
    for w in sys.argv[1:]:
        print(w, B.get(w) or names().get(w))
