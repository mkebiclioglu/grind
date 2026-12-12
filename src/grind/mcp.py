"""A small MCP client: tools only, over stdio or Streamable HTTP.

Configured in config.toml, one table per server:

    [mcp.files]                          # a local server, started as a child process
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "~/Projects"]
    env = { TOKEN = "$MY_TOKEN" }        # optional; $NAME is read from the environment

    [mcp.docs]                           # a remote server
    url = "https://example.com/mcp"
    headers = { Authorization = "Bearer $DOCS_TOKEN" }
    tools = ["search"]                   # optional: offer only these tools to the model

It speaks the current protocol (2026-07-28: no handshake, every request carries its version) and falls back to
the `initialize` handshake of earlier revisions, which most servers in the wild still need. Not supported:
OAuth sign-in (only the headers you configure are sent), resources, prompts, and requests from server to client.
"""

import atexit
import base64
import itertools
import json
import os
import queue
import re
import signal
import subprocess
import threading

import httpx

from . import __version__, config
from .tools import _trunc

MODERN, LEGACY = "2026-07-28", "2025-11-25"
META = "io.modelcontextprotocol/"
INFO = {"name": "grind", "version": __version__}
MODERN_ERRORS = (-32020, -32021, -32022)  # codes only a 2026-07-28 server sends
TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")  # an HTTP header name


class McpError(Exception):
    def __init__(self, message, code=None, data=None):
        super().__init__(message)
        self.code, self.data = code, data


def _expand(value):
    return os.path.expanduser(os.path.expandvars(str(value)))


def _header_value(value):
    """A value as an HTTP header, base64-wrapped when it is not plain visible ASCII (the spec's sentinel form)."""
    s = str(value).lower() if isinstance(value, bool) else str(value)
    plain = all(0x20 <= ord(c) <= 0x7E for c in s) and s == s.strip() and not (s.startswith("=?base64?") and s.endswith("?="))
    return s if plain else "=?base64?" + base64.b64encode(s.encode()).decode() + "?="


def _header_params(schema, path=()):
    """{header name: path into the arguments} for properties marked `x-mcp-header`, which a 2026-07-28 HTTP
    server wants mirrored into `Mcp-Param-*` headers. Raises ValueError for a marking the spec forbids."""
    found = {}
    for key, prop in (schema.get("properties") or {}).items():
        if not isinstance(prop, dict):
            continue
        name = prop.get("x-mcp-header")
        if name is not None:
            if not (isinstance(name, str) and TOKEN.fullmatch(name)) or prop.get("type") not in ("string", "integer", "boolean"):
                raise ValueError(f"bad x-mcp-header on {key!r}")
            if name.lower() in {n.lower() for n in found}:
                raise ValueError(f"x-mcp-header {name!r} is used twice")
            found[name] = (*path, key)
        found.update(_header_params(prop, (*path, key)))
    return found


class _Stdio:
    """A server run as a child process: one JSON message per line on its stdin and stdout."""

    def __init__(self, name, spec):
        log = config.DATA / "mcp" / f"{name}.log"  # the server's stderr, for when it won't start
        log.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        env = {**os.environ, **{k: _expand(v) for k, v in (spec.get("env") or {}).items()}}
        try:
            # its own session, so a Ctrl-C meant for the agent doesn't kill the server too
            self.proc = subprocess.Popen(
                [_expand(spec["command"]), *(_expand(a) for a in spec.get("args", []))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "ab"), env=env,
                cwd=_expand(spec["cwd"]) if spec.get("cwd") else None, start_new_session=True)
        except OSError as e:
            raise McpError(f"could not start {spec['command']!r}: {e}") from None
        self.log, self.inbox = log, queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue  # some servers print a banner on stdout
            if isinstance(msg, dict):
                self.inbox.put(msg)
        self.inbox.put(None)

    def _send(self, msg):
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            self.proc.stdin.flush()
        except OSError:
            raise McpError(f"the server has exited (see {self.log})") from None

    def notify(self, msg, headers=None):
        self._send(msg)

    def request(self, msg, headers, timeout):
        self._send(msg)
        while True:
            try:
                got = self.inbox.get(timeout=timeout)
            except queue.Empty:
                raise McpError(f"no answer within {timeout:.0f}s") from None
            if got is None:
                self.inbox.put(None)
                raise McpError(f"the server has exited (see {self.log})")
            if got.get("id") == msg["id"] and "method" not in got:
                return got
            if "method" in got and "id" in got:  # a legacy server asking us something; only ping has an answer
                reply = {"result": {}} if got["method"] == "ping" else {"error": {"code": -32601, "message": "Method not found"}}
                self._send({"jsonrpc": "2.0", "id": got["id"], **reply})
            # anything else is a notification or the late answer to a request we gave up on

    def close(self):
        try:
            self.proc.stdin.close()  # the polite way to ask a stdio server to leave
            os.killpg(self.proc.pid, signal.SIGTERM)
        except (OSError, ValueError):
            pass


class _Http:
    """A remote server: every message is its own POST, answered with JSON or a short event stream."""

    def __init__(self, name, spec):
        headers = {k: _expand(v) for k, v in (spec.get("headers") or {}).items()}
        self.url = _expand(spec["url"])
        self.client = httpx.Client(headers={**headers, "Accept": "application/json, text/event-stream"}, follow_redirects=True)
        self.legacy = {}  # session id and version headers, once a legacy handshake has set them

    def _post(self, msg, headers, timeout):
        return self.client.stream("POST", self.url, json=msg, headers={**self.legacy, **(headers or {})}, timeout=timeout)

    def notify(self, msg, headers=None):
        try:
            with self._post(msg, headers, 30) as r:
                r.read()
        except httpx.HTTPError:
            pass

    def request(self, msg, headers, timeout):
        try:
            with self._post(msg, headers, timeout) as r:
                if r.headers.get("mcp-session-id"):
                    self.legacy["Mcp-Session-Id"] = r.headers["mcp-session-id"]
                if "text/event-stream" in r.headers.get("content-type", ""):
                    data = []
                    for line in itertools.chain(r.iter_lines(), [""]):  # a blank line ends an event; so does the stream
                        if line.startswith("data:"):
                            data.append(line[5:].removeprefix(" "))
                        elif not line and data:
                            got, data = self._parse("\n".join(data)), []
                            if got and got.get("id") == msg["id"] and "method" not in got:
                                return got
                    raise McpError("the server closed the stream without answering")
                got = self._parse(r.read().decode("utf-8", "replace"))
                if got and ("result" in got or "error" in got):
                    return got
                if r.status_code in (401, 403):
                    raise McpError(f"HTTP {r.status_code}: the server wants authorization; grind sends only the "
                                   "headers set for it in config.toml", code=r.status_code)
                raise McpError(f"HTTP {r.status_code} without a JSON-RPC answer", code=r.status_code)
        except httpx.HTTPError as e:
            raise McpError(f"{type(e).__name__}: {e}") from None

    @staticmethod
    def _parse(text):
        try:
            got = json.loads(text)
        except ValueError:
            return None
        return got if isinstance(got, dict) else None

    def close(self):
        try:
            if self.legacy.get("Mcp-Session-Id"):
                self.client.delete(self.url, headers=self.legacy, timeout=5)
            self.client.close()
        except httpx.HTTPError:
            pass


def _render(result):
    """A tool result as text for the model."""
    parts = []
    for block in result.get("content") or []:
        kind = block.get("type")
        if kind == "text":
            parts.append(block.get("text", ""))
        elif kind == "resource" and isinstance(block.get("resource"), dict) and "text" in block["resource"]:
            parts.append(block["resource"]["text"])
        elif kind == "resource_link":
            parts.append(f"[{block.get('name') or 'resource'}: {block.get('uri')}]")
        else:
            parts.append(f"[{kind} content omitted: {block.get('mimeType', 'no text form')}]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], indent=1))
    return _trunc("\n".join(parts)) or "(no output)"


class Server:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        self.timeout = float(spec.get("timeout", 120))
        self.ids = itertools.count(1)
        self.t = _Http(name, spec) if spec.get("url") else _Stdio(name, spec)
        try:
            self.modern = self._detect(float(spec.get("startup_timeout", 60)))
            self.tools = self._list_tools()
        except BaseException:
            self.t.close()
            raise

    def _rpc(self, method, params, modern, timeout=None):
        msg = {"jsonrpc": "2.0", "id": next(self.ids), "method": method, "params": dict(params)}
        headers = {}
        if modern:  # no session: every request says who is asking and in which version
            msg["params"]["_meta"] = {META + "protocolVersion": MODERN, META + "clientInfo": INFO, META + "clientCapabilities": {}}
            headers = {"MCP-Protocol-Version": MODERN, "Mcp-Method": method}
            if method == "tools/call":
                headers["Mcp-Name"] = _header_value(params["name"])
                for header, path in self.header_params.get(params["name"], {}).items():
                    value = params.get("arguments")
                    for key in path:
                        value = value.get(key) if isinstance(value, dict) else None
                    if value is not None:
                        headers["Mcp-Param-" + header] = _header_value(value)
        got = self.t.request(msg, headers, timeout or self.timeout)
        if "error" in got:
            err = got["error"] if isinstance(got["error"], dict) else {"message": str(got["error"])}
            raise McpError(err.get("message") or "error", err.get("code"), err.get("data"))
        result = got.get("result") or {}
        if result.get("resultType", "complete") != "complete":
            raise McpError(f"the server asked for more input ({result.get('resultType')}), which grind does not provide")
        return result

    def _detect(self, startup):
        """True for a server on the current protocol; otherwise do the legacy handshake and return False."""
        for last_try in (False, True):
            silent = False
            try:
                found = self._rpc("server/discover", {}, modern=True, timeout=min(startup, 20))
                if MODERN in found.get("supportedVersions", [MODERN]):
                    return True
            except McpError as e:
                supported = (e.data or {}).get("supported", []) if isinstance(e.data, dict) else []
                if e.code in MODERN_ERRORS and not any(v < MODERN for v in supported):
                    raise McpError(f"the server speaks {', '.join(supported) or 'another version'}; "
                                   f"grind speaks {MODERN} and {LEGACY}") from None
                if e.code in (401, 403):
                    raise
                silent = e.code is None
                # anything else, silence included, is how a server from before 2026-07-28 reacts: shake hands instead
            try:
                init = self._rpc("initialize", {"protocolVersion": LEGACY, "capabilities": {}, "clientInfo": INFO},
                                 modern=False, timeout=startup)
                break
            except McpError:
                if last_try or not silent:
                    raise
                # no answer to the probe, then a refused handshake: a current-protocol server that was still
                # starting (a first `npx` run downloads the package). It is up now, so ask again.
        if isinstance(self.t, _Http):
            self.t.legacy["MCP-Protocol-Version"] = init.get("protocolVersion", LEGACY)
        self.t.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return False

    def _list_tools(self):
        tools, cursor = [], None
        self.header_params = {}
        while True:
            page = self._rpc("tools/list", {"cursor": cursor} if cursor else {}, self.modern)
            tools += [t for t in page.get("tools") or [] if isinstance(t, dict) and t.get("name")]
            cursor = page.get("nextCursor")
            if not cursor:
                break
        if self.modern and isinstance(self.t, _Http):
            for t in list(tools):
                try:
                    self.header_params[t["name"]] = _header_params(t.get("inputSchema") or {})
                except ValueError:
                    tools.remove(t)  # the spec: a tool with a malformed header marking is not offered
        return tools

    def call(self, tool, args):
        result = self._rpc("tools/call", {"name": tool, "arguments": args}, self.modern)
        text = _render(result)
        if result.get("isError"):
            raise McpError(text)
        return text


def _schema(name, tool):
    """An MCP tool as an OpenAI function schema."""
    params = tool.get("inputSchema") if isinstance(tool.get("inputSchema"), dict) else {"type": "object", "properties": {}}
    return {"type": "function", "function": {"name": name, "description": (tool.get("description") or tool.get("title") or tool["name"])[:2000],
                                             "parameters": params}}


class Hub:
    """Every configured MCP server and the tools they offer, named mcp__<server>__<tool>."""

    def __init__(self, specs, warn=print):
        self.servers, self.failed, self.tools = {}, {}, {}
        for name, spec in specs.items():
            if spec.get("enabled") is False:
                continue
            try:
                server = Server(name, spec)
            except Exception as e:  # noqa: BLE001 - one broken server must not stop grind from starting
                self.failed[name] = f"{e}" if isinstance(e, McpError) else f"{type(e).__name__}: {e}"
                warn(f"MCP server {name!r} did not start: {self.failed[name]}")
                continue
            self.servers[name] = server
            for tool in server.tools:
                if spec.get("tools") is None or tool["name"] in spec["tools"]:
                    full = re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp__{name}__{tool['name']}")[:64]
                    self.tools[full] = (server, tool["name"], _schema(full, tool))
        atexit.register(self.close)

    @property
    def schemas(self):
        return [schema for _, _, schema in self.tools.values()]

    def call(self, name, args):
        server, tool, _ = self.tools[name]
        return server.call(tool, args)

    def close(self):
        for server in self.servers.values():
            server.t.close()
        self.servers = {}

    def describe(self):
        """Lines for `grind mcp` and /mcp."""
        lines = []
        for name, server in self.servers.items():
            mine = [(full, s) for full, (srv, _, s) in self.tools.items() if srv is server]
            size = sum(len(json.dumps(s)) for _, s in mine)
            lines.append(f"{name}: {len(mine)} of {len(server.tools)} tools, protocol {MODERN if server.modern else 'legacy'}, "
                         f"about {size // 4:,} tokens of every prompt")
            lines += [f"  {full}  {(s['function']['description'].splitlines() or [''])[0][:90]}" for full, s in mine]
        lines += [f"{name}: did not start: {why}" for name, why in self.failed.items()]
        return lines or ["No MCP servers configured. Add [mcp.<name>] tables to config.toml."]
