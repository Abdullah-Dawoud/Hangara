"""The face decides the voice (الوش). The picture already knows what the character feels; the AI hands over the face and gets the feeling of the voice, so the two never disagree.

    face("wide eyes, open mouth, raised brows")            -> "surprised", 1.0        plain words, English or Egyptian
    face({"browDown": .8, "eyeSquint": .5, "jawForward": .3}) -> "angry", .9          the numbers of an animated face (ARKit names, 0..1)
    face("AU1+AU4+AU15")                                   -> "sad", 1.0              the muscles of the face (FACS)
The pairs of muscle and feeling are Ekman's (EMFACS); the words are ours."""
import re

AU = {1: "brow_in", 2: "brow_up", 4: "brow_down", 5: "eye_wide", 6: "cheek", 7: "eye_tight", 9: "nose", 10: "nose", 12: "smile", 14: "smirk", 15: "corner_down", 17: "chin", 20: "stretch", 23: "press", 24: "press", 25: "lips", 26: "jaw", 27: "jaw", 43: "eye_shut", 45: "eye_shut"}
RIG = [("browInnerUp", "brow_in"), ("browOuterUp", "brow_up"), ("browDown", "brow_down"), ("eyeWide", "eye_wide"), ("eyeSquint", "eye_tight"), ("cheekSquint", "cheek"), ("noseSneer", "nose"), ("mouthUpperUp", "nose"), ("mouthSmile", "smile"), ("mouthDimple", "smirk"),
       ("mouthFrown", "corner_down"), ("mouthShrug", "chin"), ("mouthStretch", "stretch"), ("mouthPress", "press"), ("jawForward", "press"), ("jawOpen", "jaw"), ("eyeBlink", "eye_shut"), ("tears", "tears"), ("tear", "tears")]
WORDS = [("tears|crying|weeping|دموع|بيعيط|بتعيط|عياط", "tears"), ("inner brows? (?:up|raised)|worried brows?|حواجب? قلقان\\w*", "brow_in"), ("(?:raised|high|lifted) (?:eye)?brows?|(?:eye)?brows? (?:up|raised|high)|حواجب\\w* (?:مرفوع\\w*|فوق)", "brow_up"),
         ("frown(?:ing|ed)? brows?|(?:eye)?brows? (?:down|low|lowered|knit|together)|knitted (?:eye)?brows?|scowl\\w*|glar\\w+|حواجب\\w* (?:معقود\\w*|نازل\\w*|تحت)|مكشر\\w*", "brow_down"), ("wide(?:ned)? eyes|eyes (?:wide|popping)|staring|عين\\w* (?:واسع\\w*|مفتوح\\w*|مبرق\\w*)|مبرق\\w*", "eye_wide"),
         ("narrow(?:ed)? eyes|squint\\w*|eyes (?:narrow|narrowed|tight)|عين\\w* ضيق\\w*", "eye_tight"), ("one brow|raised one|side eye|smirk\\w*|half smile|eye ?roll\\w*|نص ضحكة|ابتسامة صفرا|بيتريق", "smirk"), ("laugh\\w*|big smile|grin\\w*|بيضحك|ضحكة كبيرة", "grin"), ("smil\\w+|مبتسم\\w*|بيبتسم|ابتسامة", "smile"),
         ("(?:mouth|lips?) (?:corners? )?(?:down|turned down|droop\\w*)|sad mouth|بوز|بق\\w* مقلوب", "corner_down"), ("trembl\\w+|quiver\\w*|shak\\w+|بيترعش|مرعوش", "stretch"), ("open mouth|mouth (?:wide )?open|jaw (?:drop\\w*|open)|gap\\w+|بق\\w* مفتوح|فاتح بق\\w*", "jaw"),
         ("clenched|teeth|tight lips|pressed lips|lips (?:tight|pressed)|جازز|سنان", "press"), ("wrinkled nose|nose (?:wrinkled|up)|قرفان", "nose"), ("eyes (?:half )?(?:closed|shut)|half.closed eyes|عين\\w* مقفول\\w*|نعسان", "eye_shut"), ("soft eyes|gentle|warm look|نظرة حنينة|حنين", "soft")]
FEELS = {"happy": dict(smile=1, cheek=.8, grin=.4), "excited": dict(grin=1, smile=.4, eye_wide=.6, brow_up=.5, jaw=.5), "sad": dict(brow_in=1, corner_down=1, eye_shut=.2, chin=.6, brow_down=.2), "crying": dict(tears=2, brow_in=.7, corner_down=.6, stretch=.4),
         "angry": dict(brow_down=1.1, press=1, eye_tight=.6, nose=.3), "scared": dict(eye_wide=.9, brow_in=.8, stretch=1.1, brow_up=.4, brow_down=.3, jaw=.2), "surprised": dict(brow_up=1, eye_wide=.8, jaw=.9), "sarcastic": dict(smirk=1.5, eye_tight=.3), "disgusted": dict(nose=1.4, corner_down=.4),
         "tender": dict(soft=1.4, smile=.4), "tired": dict(eye_shut=1.2), "serious": dict(press=.4, brow_down=.4)}
AGAINST = {"happy": ("tears", "brow_down", "press", "corner_down"), "excited": ("tears", "brow_down", "corner_down"), "surprised": ("brow_down", "stretch", "brow_in", "smile", "grin"), "sad": ("smile", "grin", "eye_wide", "press"), "angry": ("smile", "brow_up", "tears", "brow_in"), "scared": ("smile", "grin", "press"), "tired": ("eye_wide", "grin", "tears", "brow_in"), "serious": ("smile", "grin", "nose", "tears", "eye_wide", "eye_tight"), "tender": ("press", "brow_down", "jaw")}
NAMES = {b for _, b in RIG} | set(AU.values()) | {"soft", "grin"}


def muscles(f):
    M = {}

    def put(k, v):
        M[k] = max(M.get(k, 0), float(v))
    if isinstance(f, dict):
        for k, v in f.items():
            n = next((b for a, b in RIG if str(k).lower().startswith(a.lower())), k if k in NAMES else None)
            if m := re.fullmatch(r"(?i)au(\d+)", str(k)):
                n = AU.get(int(m[1]))
            if n:
                put(n, v if v <= 1 else v / 5 if v <= 5 else v / 100)
        return M
    for a in re.findall(r"(?i)au ?(\d+)", f):
        if int(a) in AU:
            put(AU[int(a)], 1)
    t = f.lower()
    k = .6 if re.search("slight|a little|a bit|شوية|خفيف", t) else 1
    for p, n in WORDS:
        if re.search(p, t):
            put(n, k)
            t = re.sub(p, " ", t)
    return M


def face(f):
    """-> (feeling, how strongly .4-1.25); a list of faces -> the turn inside the line"""
    if isinstance(f, (list, tuple)):
        z = [face(q[1] if isinstance(q, (list, tuple)) else q) for q in f]
        m = [a for i, (a, _) in enumerate(z) if not i or a != z[i - 1][0]]
        return (m if len(m) > 1 else m[0]), max(b for _, b in z)
    from feel import FEEL
    if isinstance(f, str) and f.strip() in FEEL:
        return f.strip(), 1.0
    M = muscles(f)
    if not M:
        if isinstance(f, dict) or re.search("calm|neutral|relaxed|هادي|عادي", str(f).lower()):
            return "normal", 1.0
        raise ValueError("face: say what the brows, eyes and mouth do (e.g. 'brows down, clenched teeth'), or give ARKit numbers {browDown:.8}, or AU codes")
    S = {m: sum(w * M.get(k, 0) for k, w in d.items()) - sum(.7 * M.get(k, 0) for k in AGAINST.get(m, ())) for m, d in FEELS.items()}
    m = max(S, key=S.get)
    if S[m] < .25:
        return "normal", 1.0
    return m, round(min(1.25, .4 + .6 * max(M.values()) + .1 * (len(M) - 1)), 2)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for f, w in (("raised brows, wide eyes, open mouth", "surprised"), ("brows down, clenched teeth", "angry"), ("tears, trembling lips", "crying"), ("AU1+AU4+AU15", "sad"), ("AU1+AU2+AU4+AU5+AU20", "scared"), ("smiling", "happy"), ("big smile, wide eyes", "excited"), ("smirk, narrowed eyes", "sarcastic"),
                 ("حواجب معقودة وجازز على سنانه", "angry"), ("مبتسم", "happy"), ("عينيه مبرقة وبيترعش", "scared"), ({"browDownLeft": .8, "browDownRight": .8, "eyeSquintLeft": .5, "mouthPressLeft": .6}, "angry"), ({"mouthSmileLeft": .7, "cheekSquintLeft": .5}, "happy"), ({"browInnerUp": .8, "mouthFrownLeft": .7}, "sad"),
                 ({"eyeWideLeft": .9, "browOuterUpLeft": .8, "jawOpen": .6}, "surprised"), ({"jawOpen": .02}, "normal"), ("calm face", "normal"), ("wrinkled nose", "disgusted"), ("half-closed eyes", "tired"), ("glaring", "angry")):
        r = face(f)
        print("ok " if r[0] == w else "BAD", r, f)
