"""MCP server over stdio with a single tool, so agents spend few tokens on it."""
import json
import sys

TOOL = {
    "name": "say",
    "description": (
        "Speak Egyptian Arabic to a WAV file. Put [tags] in the text; a tag lasts until the next one. "
        "Voices: man deep youth woman old. "
        "Moods: normal happy excited angry sad tired scared surprised sarcastic tender whisper. "
        "Sounds: laugh hum uh. Pause: [0.5]. Fine tune: p pitch, v volume, b breath (+/-), s speed, r melody (x). "
        "Ex: [woman whisper] تعالى هنا [0.4] [deep happy s1.1] كسبنا! [laugh]"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"text": {"type": "string"}, "file": {"type": "string"}, "seed": {"type": "integer"}},
        "required": ["text"],
    },
}
voice = None


def handle(q):
    global voice
    m, p = q.get("method"), q.get("params") or {}
    if m == "initialize":
        return {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "masri", "version": "0.1"}}
    if m == "ping":
        return {}
    if m == "tools/list":
        return {"tools": [TOOL]}
    if m == "tools/call":
        if p.get("name") != "say":
            raise LookupError("unknown tool")
        a = p.get("arguments") or {}
        try:
            if voice is None:
                from masri import Voice      # loaded on first use, then kept
                voice = Voice()
            r = voice.say(str(a["text"]), a.get("file"), int(a.get("seed", 0)))
            return {"content": [{"type": "text", "text": r}]}
        except Exception as e:
            return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
    raise NotImplementedError(m)


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    out = sys.stdout
    out.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout = sys.stderr                  # stray prints must not break the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            q = json.loads(line)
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
