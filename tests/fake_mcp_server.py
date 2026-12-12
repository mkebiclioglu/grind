"""A stand-in MCP server over stdio for the tests. Usage: fake_mcp_server.py modern|legacy|silent-legacy"""
import json
import sys

era = sys.argv[1]
META = "io.modelcontextprotocol/"
TOOLS = [
    {"name": "echo", "description": "Say it back.", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "structured.only", "description": "No text block.", "inputSchema": {"type": "object"}},
]
print("fake server starting (a banner some servers wrongly print on stdout)", flush=True)
ready = era == "modern"


def send(msg):
    print(json.dumps({"jsonrpc": "2.0", **msg}), flush=True)


for line in sys.stdin:
    m = json.loads(line)
    method, mid, params = m.get("method"), m.get("id"), m.get("params") or {}
    if mid is None or method is None:
        if method == "notifications/initialized":
            ready = True
        continue  # a notification, or the client answering our ping
    if era == "modern":
        meta = params.get("_meta") or {}
        if method == "initialize":
            send({"id": mid, "error": {"code": -32601, "message": "Method not found; this server speaks 2026-07-28"}})
        elif meta.get(META + "protocolVersion") != "2026-07-28" or META + "clientCapabilities" not in meta:
            send({"id": mid, "error": {"code": -32602, "message": "missing _meta"}})
        elif method == "server/discover":
            send({"id": mid, "result": {"resultType": "complete", "supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}})
        elif method == "tools/list":
            cursor = params.get("cursor")  # two pages, to exercise pagination
            page = TOOLS[:2] if not cursor else TOOLS[2:]
            send({"id": mid, "result": {"resultType": "complete", "tools": page, **({} if cursor else {"nextCursor": "p2"})}})
        elif method == "tools/call":
            pass
        else:
            send({"id": mid, "error": {"code": -32601, "message": "Method not found"}})
    else:
        if method == "initialize":
            send({"id": mid, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}})
        elif not ready:
            if era != "silent-legacy":
                send({"id": mid, "error": {"code": -32602, "message": "Received request before initialization was complete"}})
        elif method == "tools/list":
            send({"id": mid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            send({"id": "srv-1", "method": "ping"})  # legacy servers may ask the client things mid-call
        else:
            send({"id": mid, "error": {"code": -32601, "message": "Method not found"}})
    if method == "tools/call" and (ready or era == "modern"):
        name, args = params.get("name"), params.get("arguments") or {}
        extra = {"resultType": "complete"} if era == "modern" else {}
        if name == "echo":
            send({"id": mid, "result": {**extra, "content": [{"type": "text", "text": "you said: " + args["text"]}, {"type": "image", "data": "AAAA", "mimeType": "image/png"}]}})
        elif name == "fail":
            send({"id": mid, "result": {**extra, "content": [{"type": "text", "text": "disk on fire"}], "isError": True}})
        elif name == "structured.only":
            send({"id": mid, "result": {**extra, "content": [], "structuredContent": {"n": 3}}})
        else:
            send({"id": mid, "error": {"code": -32602, "message": f"Unknown tool: {name}"}})
