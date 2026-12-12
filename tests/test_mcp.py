import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

from grind import agent as agent_mod
from grind import config, mcp
from test_agent import FakeUI, Scripted, call

FAKE = str(Path(__file__).with_name("fake_mcp_server.py"))


@pytest.fixture(autouse=True)
def private_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")


def hub(specs):
    warnings = []
    h = mcp.Hub(specs, warn=warnings.append)
    return h, warnings


@pytest.mark.parametrize("era,modern", [("modern", True), ("legacy", False)])
def test_stdio_server_of_either_era(era, modern):
    h, warnings = hub({"fake": {"command": sys.executable, "args": [FAKE, era]}})
    try:
        assert not warnings and h.servers["fake"].modern is modern
        assert list(h.tools) == ["mcp__fake__echo", "mcp__fake__fail", "mcp__fake__structured_only"]  # both pages; name made safe
        fn = h.schemas[0]["function"]
        assert fn["name"] == "mcp__fake__echo" and fn["parameters"]["required"] == ["text"]
        assert h.call("mcp__fake__echo", {"text": "hi"}) == "you said: hi\n[image content omitted: image/png]"
        assert json.loads(h.call("mcp__fake__structured_only", {})) == {"n": 3}
        with pytest.raises(mcp.McpError, match="disk on fire"):
            h.call("mcp__fake__fail", {})
        assert h.call("mcp__fake__echo", {"text": "again"}).startswith("you said: again")  # still in step after an error
    finally:
        h.close()


def test_legacy_server_that_ignores_the_probe():
    h, warnings = hub({"quiet": {"command": sys.executable, "args": [FAKE, "silent-legacy"], "startup_timeout": 1.5}})
    try:
        assert not warnings and h.servers["quiet"].modern is False and len(h.tools) == 3
    finally:
        h.close()


def test_a_broken_server_is_reported_and_the_rest_still_load():
    h, warnings = hub({"nope": {"command": "/no/such/program"},
                       "off": {"command": "/also/missing", "enabled": False},
                       "ok": {"command": sys.executable, "args": [FAKE, "modern"], "tools": ["echo"]}})
    try:
        assert list(h.tools) == ["mcp__ok__echo"]  # the allowlist keeps the prompt small
        assert len(warnings) == 1 and "nope" in warnings[0] and "off" not in h.failed
        text = "\n".join(h.describe())
        assert "ok: 1 of 3 tools" in text and "nope: did not start" in text
    finally:
        h.close()


def test_server_that_dies_gives_an_error_not_a_hang():
    h, _ = hub({"fake": {"command": sys.executable, "args": [FAKE, "modern"]}})
    h.servers["fake"].t.proc.kill()
    h.servers["fake"].t.proc.wait()
    with pytest.raises(mcp.McpError, match="exited"):
        h.call("mcp__fake__echo", {"text": "hi"})


def test_agent_offers_and_runs_mcp_tools_and_asks_first(tmp_path):
    h, _ = hub({"fake": {"command": sys.executable, "args": [FAKE, "legacy"]}})
    try:
        cfg = config._merge(config.DEFAULTS, {})
        a = agent_mod.Agent(cfg, "qwen", tmp_path, FakeUI(), approval="edits", mcp=h)
        a.provider = Scripted([("", [call("mcp__fake__echo", text="hello")]), ("", [call("mcp__fake__fail")]), ("done", None)])
        assert "mcp__fake__echo" in [t["function"]["name"] for t in a.tool_schemas(False)]
        assert a._needs_approval("mcp__fake__echo", {}) and not a._needs_approval("read_file", {"path": "x"})
        a.chat("use the tool")
        tools = [m for m in a.messages if m["role"] == "tool"]
        assert tools[0]["content"].startswith("you said: hello") and "_is_error" not in tools[0]
        assert tools[1]["content"] == "disk on fire" and tools[1]["_is_error"]
        assert [name for name, _ in a.ui.log].count("approve") == 2
        a.approval = "auto"
        assert not a._needs_approval("mcp__fake__echo", {})
    finally:
        h.close()


class FakeHttp(http.server.BaseHTTPRequestHandler):
    """One endpoint; `era` decides which protocol it accepts. Records what the client sent."""
    era, seen = "modern", []

    def log_message(self, *a):
        pass

    def _answer(self, status, body=None, sse=False, headers=()):
        self.send_response(status)
        payload = b""
        if body is not None:
            text = json.dumps({"jsonrpc": "2.0", **body})
            payload = (f"event: message\ndata: {text}\n\n" if sse else text).encode()
            self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_DELETE(self):
        type(self).seen.append(("DELETE", dict(self.headers)))
        self._answer(200)

    def do_POST(self):
        m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        h = {k.lower(): v for k, v in self.headers.items()}
        type(self).seen.append((m.get("method"), h))
        mid, method, params = m.get("id"), m.get("method"), m.get("params") or {}
        tool = {"name": "query", "description": "Run a query.", "inputSchema": {"type": "object", "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"}, "sql": {"type": "string"}}}}
        bad = {"name": "broken", "inputSchema": {"type": "object", "properties": {"n": {"type": "number", "x-mcp-header": "N"}}}}
        if self.era == "modern":
            if h.get("mcp-protocol-version") != "2026-07-28" or h.get("mcp-method") != method:
                return self._answer(400, {"id": mid, "error": {"code": -32020, "message": "Header mismatch"}})
            if method == "server/discover":
                return self._answer(200, {"id": mid, "result": {"resultType": "complete", "supportedVersions": ["2026-07-28"], "capabilities": {}}})
            if method == "tools/list":
                return self._answer(200, {"id": mid, "result": {"resultType": "complete", "tools": [tool, bad]}})
            if method == "tools/call":
                args = params["arguments"]
                text = f"name={h.get('mcp-name')} region={h.get('mcp-param-region')} sql={args.get('sql')}"
                return self._answer(200, {"id": mid, "result": {"resultType": "complete", "content": [{"type": "text", "text": text}]}}, sse=True)
            return self._answer(404, {"id": mid, "error": {"code": -32601, "message": "Method not found"}})
        if method == "initialize":
            return self._answer(200, {"id": mid, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}, headers=[("Mcp-Session-Id", "sess-1")])
        if h.get("mcp-session-id") != "sess-1":
            return self._answer(400)  # what a legacy server says to a request outside a session
        if mid is None:
            return self._answer(202)
        if method == "tools/list":
            return self._answer(200, {"id": mid, "result": {"tools": [tool]}}, sse=True)
        if method == "tools/call":
            return self._answer(200, {"id": mid, "result": {"content": [{"type": "text", "text": "version " + h.get("mcp-protocol-version", "?")}]}})
        return self._answer(200, {"id": mid, "error": {"code": -32601, "message": "Method not found"}})


@pytest.fixture
def http_server():
    FakeHttp.seen = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHttp)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/mcp"
    srv.shutdown()


def test_http_server_on_the_current_protocol(http_server, monkeypatch):
    FakeHttp.era = "modern"
    monkeypatch.setenv("FAKE_TOKEN", "s3cret")
    h, warnings = hub({"db": {"url": http_server, "headers": {"Authorization": "Bearer $FAKE_TOKEN"}}})
    assert not warnings and h.servers["db"].modern
    assert list(h.tools) == ["mcp__db__query"]  # the tool with an invalid header marking is left out, per the spec
    out = h.call("mcp__db__query", {"region": "us-west1", "sql": "select 1"})
    assert out == "name=query region=us-west1 sql=select 1"  # tool name and marked argument mirrored into headers
    assert h.call("mcp__db__query", {"region": "Zürich", "sql": "x"}).split()[1] == "region==?base64?WsO8cmljaA==?="
    methods = [m for m, _ in FakeHttp.seen]
    assert methods == ["server/discover", "tools/list", "tools/call", "tools/call"]  # no handshake
    assert all(hd["authorization"] == "Bearer s3cret" and "text/event-stream" in hd["accept"] for _, hd in FakeHttp.seen)


def test_http_server_that_needs_the_legacy_handshake(http_server):
    FakeHttp.era = "legacy"
    h, warnings = hub({"old": {"url": http_server}})
    assert not warnings and h.servers["old"].modern is False
    assert h.call("mcp__old__query", {"sql": "x"}) == "version 2025-06-18"  # the version the server chose, sent back as a header
    methods = [m for m, _ in FakeHttp.seen]
    assert methods == ["server/discover", "initialize", "notifications/initialized", "tools/list", "tools/call"]
    assert all(hd.get("mcp-session-id") == "sess-1" for m, hd in FakeHttp.seen[2:])
    h.close()
    assert FakeHttp.seen[-1][0] == "DELETE"  # the session is ended


def test_http_server_wanting_a_login_says_so(http_server, monkeypatch):
    monkeypatch.setattr(FakeHttp, "do_POST", lambda self: self._answer(401))
    h, warnings = hub({"private": {"url": http_server}})
    assert not h.tools and "authorization" in warnings[0]
