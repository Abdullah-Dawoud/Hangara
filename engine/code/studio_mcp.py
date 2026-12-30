"""The studio as one tool for any AI agent (MCP over stdio). The description below is all the agent ever has to read."""
import json
import sys

TOOL = {
    "name": "studio",
    "description": (
        "Film sound: Egyptian speech + any sound effect, all invented by you. items = list, any order.\n"
        "SPEECH {who,say,mood,at,to}. who = any person: a name (ziad karim nour hakim teta tota ready; any new name gives a new person, same name same voice) or numbers, all optional: @KNOBS@. {like:'nour',nose:.7} changes someone. Describe once in people:{name:{..}}.\n"
        "say: Egyptian Arabic as spoken; harakat only where a word reads two ways. Stars put the weight of the line on a word: أنا قلت لك *ميت* مرة (*word*; without them the feeling finds its word itself). Any person also says English words inside it (write them in English letters) and whole lines in English, French, Spanish, Italian, in the same voice (found by itself; lang: en fr es it to force). Call first with rehearse:true: you get back how each line is pronounced (IPA) in a second or two; if a word is wrong, add harakat to it, spell it as it sounds, or give the corrected IPA itself between two slashes as say. Or {who,wav,mood}: any recorded or generated voice file puts this person and feeling on. to: listener m/f/name. "
        "mood: @MOODS@; or a mix {angry:.6,sad:.4}, a turn inside the line [tender,angry], numbers {move:[0,4],rate:1.2,soft:[.3,.3]}. Making a picture? Give face instead of mood and the voice follows it: words ('brows down, clenched teeth'), ARKit numbers {browDown:.8}, AU codes, or a list of faces through the line; fit: seconds the shot lasts, the line is spoken to that length as far as natural speech allows, and you are told when the words do not fit. Feelings are lived from whole performances: take:1, 2, ... is another performance of the same feeling, force .3-1.4 how strong. Direct the voice inside say, with square brackets, English or Egyptian, as for ElevenLabs v3: '[sad] كان نفسي أشوفه. [pause 0.6] [crying hard] بس مالحقتش. [sigh] [normal] خلاص.' A feeling lasts until the next one or [normal]; strength: [slightly angry] [very sad] [sad 0.5]; also [whisper] [shouting] [slow] [fast] [pause 1]; sounds happen on the spot: [laugh] [chuckle] [sigh] [gasp] [sob] [sniff] [throat]. An unknown direction is never read aloud, you get a note. No brackets, no feeling: a plain natural voice. Also pace, bend [[0..1,semitones]], through, place, path.\n"
        "EFFECT {fx,at,gain,dur}. fx = the sound in plain words, English or Egyptian ('door slam', 'كلب بيهوهو', 'توك توك'): the closest of @N@ real recordings and ready scenes is taken, and if none is close you are told what is near. Or a description {of:'knock',size:3,times:[0,.4]}, or a list of them (layers; the item's other words then act on the whole). Whole places: cafe, cairo street, market, village, nile, forest night, morning, kitchen, school, beach day, station, storm, traffic jam. For your own mixtures: any of those names, short single hits (knock thud wood metal clang ting coin gravel leaves clap debris latch key tick), tone, noise, talk (Egyptian chatter). Ask {find:'words'} for names.\n"
        "Words: size .1-10, force 0-1.5, speed, pitch, bend, amp [[0..1,x]], dur, skip, cut, times [s], every+loose, many+over+fall 0/1 (gravity)+spread+vary, skin (body of another sound), back, low, high Hz, drive, shake [Hz,depth], ring Hz, flutter Hz, at, gain, pan, path [[sec,m right,m ahead]] (doppler), "
        "place room hall street open cave + wet, through wall phone radio megaphone underwater mask far. sounds:{name:description} teaches a new one for ever. Steps in the picture: {of:'gravel',times:[..]}.\n"
        "at: seconds, '+0.3' after the previous line, '-0.2' overlap, '@id+0.5', '@id.end+0.5'. room: where all stand.\n"
        "Writes mix.wav voice.wav effects.wav timeline.json (times, syllables, phones = every sound with its moment, mouth, brow and push 25/s for the face) to out."),
    "inputSchema": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object"}}, "out": {"type": "string"}, "people": {"type": "object"}, "sounds": {"type": "object"}, "room": {"type": "string"}, "rehearse": {"type": "boolean"}, "find": {"type": "string"}}},
}

def handle(q):
    m, p = q.get("method"), q.get("params") or {}
    if m == "initialize":
        return {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "studio", "version": "0.1"}}
    if m == "ping":
        return {}
    if m == "tools/list":
        import nature
        from born import KNOBS
        from feel import FEEL
        d = TOOL["description"]
        for k, v in (("@KNOBS@", "; ".join(f"{a} {b}" for a, b in KNOBS.items())), ("@MOODS@", " ".join(FEEL)), ("@N@", str(len(nature.seeds()) + len(nature.known())))):
            d = d.replace(k, v)
        return {"tools": [{**TOOL, "description": d}]}
    if m == "tools/call":
        if p.get("name") != "studio":
            raise LookupError("unknown tool")
        a = p.get("arguments") or {}
        try:
            if a.get("find"):
                import nature
                return {"content": [{"type": "text", "text": ", ".join(f"{k} ({v})" for k, v in nature.find(a["find"], 8) if v > .2) or "nothing near"}]}
            if not a.get("items"):
                raise ValueError("give items")
            from studio import rehearse, render
            if a.get("rehearse"):
                return {"content": [{"type": "text", "text": "\n".join(f"{i}: {t} = {p}" for i, t, p in rehearse(a))}]}
            if not a.get("out"):
                raise ValueError("give out: the folder for the files")
            _, t = render(a, a["out"])
            return {"content": [{"type": "text", "text": f"{t['length']}s " + " ".join(f"{b['id']}:{b['start']}-{b['end']}" for b in t["items"]) + "".join(f"\n{b['id']}: {b['note']}" for b in t["items"] if b.get("note"))}]}
        except Exception as e:
            return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
    raise NotImplementedError(m)


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    out = sys.stdout
    out.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout = sys.stderr
    for s in sys.stdin:
        try:
            q = json.loads(s)
        except ValueError:
            continue
        if "id" not in q:
            continue
        r = {"jsonrpc": "2.0", "id": q["id"]}
        try:
            r["result"] = handle(q)
        except NotImplementedError:
            r["error"] = {"code": -32601, "message": "method not found"}
        except Exception as e:
            r["error"] = {"code": -32602, "message": str(e)}
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()


main()
