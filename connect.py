import json, os
b = os.path.dirname(os.path.abspath(__file__)); t = json.dumps({"mcpServers": {"studio": {"command": os.path.join(b, "python", "python.exe"), "args": ["-W", "ignore", os.path.join(b, "engine", "code", "studio_mcp.py")]}}}, indent=2)
open(os.path.join(b, "mcp.json"), "w", encoding="utf-8").write(t); print(t)
