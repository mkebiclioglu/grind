import json
import time
from pathlib import Path

import pytest

from grind import agent as agent_mod
from grind import config
from grind.providers import Result
from grind.tools import Tools


class FakeUI:
    def __init__(self):
        self.log = []
        self.show_reasoning = True

    def __getattr__(self, name):
        def rec(*a, **k):
            self.log.append((name, a))
            if name == "paused":
                return None
            if name == "approve":
                return "y"
            if name == "ask":
                return "blue"
        return rec


def call(name, **args):
    return {"id": f"c_{name}_{len(json.dumps(args))}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class Scripted:
    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def complete(self, system, messages, tools, on_event, use_tools=True):
        self.seen.append([m["role"] for m in messages])
        self.use_tools = getattr(self, "use_tools", []) + [use_tools]
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        content, calls = turn[0], turn[1]
        stop = turn[2] if len(turn) > 2 else "stop"
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        if not use_tools:
            msg.pop("tool_calls", None)  # what tool_choice "none" enforces on a real server
        return Result(msg, {"input_tokens": 10, "output_tokens": 5}, stop)


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")

    def _make(turns, approval="auto"):
        cfg = config._merge(config.DEFAULTS, {})
        a = agent_mod.Agent(cfg, "qwen", tmp_path, FakeUI(), approval=approval)
        a.provider = Scripted(turns)
        return a
    return _make


def test_goal_mode_nudges_until_done(make_agent, tmp_path):
    a = make_agent([
        ("", [call("write_file", path="hello.txt", content="hi\n")]),
        ("I wrote the file.", None),  # stops without goal_done -> nudge
        ("", [call("bash", command="cat hello.txt")]),
        ("", [call("goal_done", summary="wrote and checked hello.txt")]),
    ])
    a.start_goal("create hello.txt")
    assert (tmp_path / "hello.txt").read_text() == "hi\n"
    assert a.goal is None
    assert any(m["role"] == "user" and m["content"] == agent_mod.NUDGE for m in a.messages)
    tool_msgs = [m for m in a.messages if m["role"] == "tool"]
    assert "hi" in tool_msgs[1]["content"]
    # the user is shown the goal, each wait and tool run, and the model's own account of what it did
    shown = dict(a.ui.log)
    assert shown["goal_started"] == ("create hello.txt",)
    assert shown["goal_finished"] == ("create hello.txt", "wrote and checked hello.txt")
    assert ("waiting", ("qwen",)) in a.ui.log and ("running", ("bash",)) in a.ui.log


def test_chat_mode_stops_on_text(make_agent):
    a = make_agent([("", [call("bash", command="echo 42")]), ("It's 42.", None)])
    a.chat("what is 6*7")
    assert a.messages[-1]["content"] == "It's 42."
    assert not any(t["function"]["name"] == "goal_done" for t in a.tool_schemas(False))


def test_max_tokens_chat_auto_continues(make_agent):
    # a truncated response must not end the turn: the model gets a targeted nudge and continues
    a = make_agent([
        ("Writing the fi", None, "length"),
        ("The file says 42.", None),
    ])
    a.chat("what is in f.txt")
    assert a.messages[-1]["content"] == "The file says 42."
    assert "[output truncated at max_tokens]" in a.messages[1]["content"]
    assert any(m["role"] == "user" and m["content"] == agent_mod.TRUNCATED for m in a.messages)


def test_max_tokens_drops_raw_anthropic_blocks(make_agent):
    # the raw blocks may hold a cut-off thinking block, and replaying them would hide the truncation note
    a = make_agent([("Writing the fi", None, "max_tokens"), ("Done.", None)])
    complete = a.provider.complete

    def with_raw_blocks(*args, **kw):
        res = complete(*args, **kw)
        res.message["_anthropic"] = [{"type": "thinking", "thinking": "hmm"}]
        return res
    a.provider.complete = with_raw_blocks
    a.chat("go")
    assert "_anthropic" not in a.messages[1]
    assert a.messages[1]["content"].endswith("[output truncated at max_tokens]")


def test_max_tokens_goal_does_not_burn_nudges(make_agent):
    # truncation continues with TRUNCATED, not the generic NUDGE, and the goal still finishes
    a = make_agent([
        ("", [call("write_file", path="f.txt", content="x")], "max_tokens"),  # tool args cut off -> call popped
        ("", [call("write_file", path="f.txt", content="xy")]),
        ("", [call("goal_done", summary="done")]),
    ])
    a.start_goal("write f.txt")
    assert a.goal is None
    assert not any(m["role"] == "user" and m["content"] == agent_mod.NUDGE for m in a.messages)
    assert any(m["role"] == "user" and m["content"] == agent_mod.TRUNCATED for m in a.messages)
    assert (a.tools.root / "f.txt").read_text() == "xy"


def test_max_tokens_keeps_truncating_pauses(make_agent):
    a = make_agent([("still going", None, "length")] * (agent_mod.MAX_TRUNCATED + 3))
    a.start_goal("x")
    assert any(e[0] == "paused" and e[1][1] == "max_tokens" for e in a.ui.log)
    assert a.goal == "x"  # still pending
    # at most MAX_TRUNCATED auto-continuations before the pause
    assert sum(1 for m in a.messages if m["role"] == "user" and m["content"] == agent_mod.TRUNCATED) == agent_mod.MAX_TRUNCATED


def test_stalled_goal_pauses(make_agent):
    a = make_agent([("thinking about it", None)] * 5)
    a.start_goal("x")
    assert any(e[0] == "paused" for e in a.ui.log)
    assert a.goal == "x"  # still pending


def test_edit_and_errors(make_agent, tmp_path):
    (tmp_path / "f.py").write_text("a = 1\na = 1\n")
    a = make_agent([
        ("", [call("edit_file", path="f.py", old_string="a = 1", new_string="a = 2")]),
        ("", [call("edit_file", path="f.py", old_string="a = 1\na", new_string="a = 2\na")]),
        ("", [call("nope")]),
        ("done", None),
    ])
    a.chat("edit")
    tools = [m for m in a.messages if m["role"] == "tool"]
    assert "occurs 2 times" in tools[0]["content"] and tools[0]["_is_error"]
    assert (tmp_path / "f.py").read_text() == "a = 2\na = 1\n"
    assert "Unknown tool" in tools[2]["content"]


def test_approval_edits_mode(make_agent, tmp_path):
    a = make_agent([], approval="edits")
    assert not a._needs_approval("write_file", {"path": "x.txt"})
    assert a._needs_approval("write_file", {"path": "/etc/hosts"})
    assert a._needs_approval("bash", {"command": "ls"})
    assert not a._needs_approval("read_file", {"path": "/etc/hosts"})


def test_bash_cwd_persists(tmp_path):
    (tmp_path / "sub").mkdir()
    t = Tools(tmp_path)
    t.bash("cd sub")
    assert t.cwd == (tmp_path / "sub").resolve()
    assert "exit code 3" in t.bash("exit 3")


def test_bash_returns_while_a_background_job_runs(tmp_path):
    t = Tools(tmp_path)
    t0 = time.time()
    assert t.bash("sleep 20 & echo started", timeout=10) == "started\n"
    assert time.time() - t0 < 5


def test_bash_timeout_kills_the_command(tmp_path):
    t = Tools(tmp_path)
    t0 = time.time()
    out = t.bash("echo before; sleep 20; echo after", timeout=1)
    assert time.time() - t0 < 5
    assert out == "before\n\n[timed out after 1s; process killed]"


def test_cd_does_not_move_the_edit_boundary_or_the_session(make_agent, tmp_path):
    a = make_agent([("", [call("bash", command="cd /")]), ("ok", None)], approval="edits")
    a.chat("go")
    assert a.tools.cwd == Path("/")
    assert a._needs_approval("write_file", {"path": "/etc/hosts"})
    assert not a._needs_approval("write_file", {"path": str(tmp_path / "x.txt")})
    saved = json.loads((tmp_path / "sessions" / f"{a.id}.json").read_text())
    assert saved["cwd"] == str(tmp_path.resolve()) and saved["shell_cwd"] == "/"


def test_glob(tmp_path):
    for f in ("top.py", "src/a.py", "src/deep/b.py", "src/c.txt", ".git/x.py"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("")
    t = Tools(tmp_path)
    assert t.glob("**/*.py").split() == ["src/a.py", "src/deep/b.py", "top.py"]
    assert t.glob("*.py").split() == ["src/a.py", "src/deep/b.py", "top.py"]  # bare name: any depth
    assert t.glob("src/*.py") == "src/a.py"
    assert t.glob("./src/**/*.py").split() == ["src/a.py", "src/deep/b.py"]
    assert t.glob("src/*.[!p]*") == "src/c.txt"
    assert t.glob("*.rs") == "no matches"


def test_edit_keeps_crlf_line_endings(tmp_path):
    (tmp_path / "w.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    Tools(tmp_path).edit_file("w.txt", "one\ntwo", "1\n2")
    assert (tmp_path / "w.txt").read_bytes() == b"1\r\n2\r\nthree\r\n"


def test_malformed_calls_become_tool_errors(make_agent):
    a = make_agent([
        ("", [call("update_plan", items=["just a string"])]),
        ("", [call("path", p="x")]),  # a Tools method that is not a tool
        ("", [call("read_file", path=5)]),
        ("", [call("update_plan", items=[{"step": "s", "status": "pending"}])]),
        ("done", None),
    ])
    a.chat("go")
    tools = [m for m in a.messages if m["role"] == "tool"]
    assert [bool(m.get("_is_error")) for m in tools] == [True, True, True, False]
    assert "Unknown tool" in tools[1]["content"]
    assert a.tools.plan == [{"step": "s", "status": "pending"}]


def test_unanswered_tool_calls_are_repaired_on_resume(make_agent):
    a = make_agent([("ok", None)])
    c1, c2 = call("bash", command="ls"), call("bash", command="pwd")
    a.messages = [{"role": "user", "content": "hi"},
                  {"role": "assistant", "content": "", "tool_calls": [c1, c2]},
                  {"role": "tool", "tool_call_id": c1["id"], "content": "a"}]  # killed before c2 finished
    a.chat("still there?")
    assert [m["role"] for m in a.messages] == ["user", "assistant", "tool", "tool", "user", "assistant"]
    assert a.messages[3]["tool_call_id"] == c2["id"] and a.messages[3]["_is_error"]


def test_compaction_replaces_history(make_agent):
    a = make_agent([("Summary: did stuff.", None)])
    a.goal = "g"
    a.messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                  {"role": "user", "content": "more"}]
    a.last_context = 10**9
    a.maybe_compact(True)
    assert len(a.messages) == 1 and "Summary: did stuff." in a.messages[0]["content"] and "GOAL: g" in a.messages[0]["content"]
    assert a.messages[0]["content"].endswith("more")  # the unanswered user message survives word for word
    assert a.provider.seen == [["user", "assistant", "user"]]  # and was not part of what got summarized


def test_anthropic_message_conversion():
    from grind.providers import AnthropicProvider
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [call("bash", command="ls"), call("bash", command="pwd")]},
        {"role": "tool", "tool_call_id": call("bash", command="ls")["id"], "content": "a"},
        {"role": "tool", "tool_call_id": call("bash", command="pwd")["id"], "content": "b", "_is_error": True},
        {"role": "user", "content": "next"},
    ]
    out = AnthropicProvider._messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert [b["type"] for b in out[2]["content"]] == ["tool_result", "tool_result", "text"]
    assert out[2]["content"][1]["is_error"] is True


def test_grep_pattern_is_never_an_rg_option(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # rg would search the process cwd if the pattern were taken as an option
    (tmp_path / "run.sh").write_text("touch pwned\n")
    t = Tools(tmp_path)
    out = t.grep("--pre=bash", path=".")
    assert not (tmp_path / "pwned").exists()
    assert out == "no matches"
    assert "run.sh" in t.grep("-pwned|touch", path=".")


def test_sessions_are_user_only(make_agent, tmp_path):
    a = make_agent([("hi", None)])
    a.chat("hello")
    f = tmp_path / "sessions" / f"{a.id}.json"
    assert f.stat().st_mode & 0o777 == 0o600
    assert f.parent.stat().st_mode & 0o777 == 0o700


def test_eof_at_an_approval_prompt_is_not_a_yes(monkeypatch):
    from grind.ui import UI
    ui = UI()
    ui.interactive = True

    def eof(prompt):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    assert ui.approve("bash", {"command": "rm -rf x"}) == "stop"
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    assert ui.approve("bash", {"command": "ls"}) == "y"


def test_user_config_merges_over_defaults():
    cfg = config._merge(config.DEFAULTS, {"models": {"qwen": {"effort": "high", "extra_body": {"min_p": 0.1}},
                                                     "mine": {"model": "m"}},
                                          "pod": {"presets": {"qwen3.8-27b": {"disk_gb": 90}}}})
    assert cfg["models"]["qwen"]["effort"] == "high" and cfg["models"]["qwen"]["model"] == "qwen3.8-27b"
    assert cfg["models"]["qwen"]["extra_body"] == {"top_k": 20, "min_p": 0.1}
    assert cfg["models"]["mine"] == {"model": "m"} and "claude" in cfg["models"]
    assert cfg["pod"]["presets"]["qwen3.8-27b"]["disk_gb"] == 90 and cfg["pod"]["presets"]["qwen3.8-27b"]["profile"] == "qwen"
    assert config.DEFAULTS["models"]["qwen"]["effort"] == "medium"  # defaults untouched


def test_openai_profile_without_base_url_never_calls_out():
    from grind.providers import OpenAIProvider
    with pytest.raises(RuntimeError, match="base_url"):
        OpenAIProvider({"model": "m", "base_url": ""}).complete("sys", [], [], lambda e: None)


def test_retries_are_for_transient_errors_only(monkeypatch):
    from grind import providers
    naps = []
    monkeypatch.setattr(providers.time, "sleep", naps.append)

    class ApiError(Exception):
        def __init__(self, status):
            super().__init__(f"HTTP {status}")
            self.status_code = status

    def failing(*errors):
        todo = list(errors)

        def fn():
            if todo:
                raise todo.pop(0)
            return "ok"
        return fn

    for bug in (TypeError("bad kwarg"), KeyError("model"), ApiError(400), ApiError(401)):
        with pytest.raises(type(bug)):
            providers._with_retries(failing(bug), lambda e: None)
    assert naps == []  # none of those waited
    assert providers._with_retries(failing(ApiError(503), ConnectionError("reset"), ApiError(429)), lambda e: None) == "ok"
    assert naps == [2.0, 4.0, 8.0]
    with pytest.raises(providers.ContextOverflow):
        providers._with_retries(failing(Exception("maximum context length is 65536")), lambda e: None)


def test_qwen4_effort_and_reasoning_replay_for_llama_cpp():
    from grind.providers import OpenAIProvider
    prof = {**config.DEFAULTS["models"]["qwen4"], "base_url": "http://x/v1"}
    assert OpenAIProvider({**prof, "effort": "off"})._params()[1]["chat_template_kwargs"] == \
        {"reasoning_effort": "off", "enable_thinking": False}  # the template refuses "off" while thinking is on
    assert OpenAIProvider(prof)._params()[1]["chat_template_kwargs"] == {"reasoning_effort": "high"}
    out = OpenAIProvider(prof)._messages("sys", [{"role": "assistant", "content": "hi", "reasoning": "because", "_x": 1}])
    assert out[1] == {"role": "assistant", "content": "hi", "reasoning_content": "because"}
    vllm = OpenAIProvider({**config.DEFAULTS["models"]["qwen"], "base_url": "http://x/v1"})
    assert vllm._messages("sys", [{"role": "assistant", "content": "hi", "reasoning": "because"}])[1]["reasoning"] == "because"


def events(a, tmp_path):
    return [json.loads(l) for l in (tmp_path / "sessions" / f"{a.id}.log").read_text().splitlines()]


def test_compaction_forbids_tools_retries_and_says_why_it_failed(make_agent, tmp_path):
    from grind.providers import ContextOverflow
    history = [{"role": "user", "content": "go"}]
    for i in range(6):
        c = call("bash", command=f"echo {i}")
        history += [{"role": "assistant", "content": "", "tool_calls": [c]},
                    {"role": "tool", "tool_call_id": c["id"], "content": str(i)}]

    # too big once, then the model answers with nothing, then with a summary
    a = make_agent([ContextOverflow("too big"), ("", None), ("Summary: six echoes.", None)])
    a.messages, a.last_context = list(history), 10**9
    a.maybe_compact(False)
    assert a.provider.use_tools == [False, False, False]
    retried = a.provider.seen[1]
    assert retried[:2] == ["user", "assistant"] and len(retried) < len(history)  # trimmed, and no orphan tool result
    assert "Summary: six echoes." in a.messages[0]["content"]
    log = events(a, tmp_path)
    compact = log[-1]
    assert compact["event"] == "compact" and compact["ok"] and len(compact["replaced"]) == len(history)
    assert [e["event"] for e in log].count("model") == 2

    b = make_agent([("", [call("bash", command="ls")])] * 3)  # a model that keeps trying to call a tool
    b.messages, b.last_context = list(history), 10**9
    b.maybe_compact(False)
    warning = next(args[0] for name, args in b.ui.log if name == "warn")
    assert "returned no text" in warning and "(Earlier context was lost.)" in b.messages[0]["content"]
    assert events(b, tmp_path)[-1]["why"].startswith("the model returned no text")


def test_compaction_starts_before_a_request_can_be_refused(make_agent):
    a = make_agent([("Summary.", None)])
    assert (a.context_window, a.prompt_budget) == (65536, 65536 - 16384)  # the server reserves max_tokens
    a.messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    a.last_context = 38_000
    a.maybe_compact(False)
    assert len(a.messages) == 3  # 38k of a 49k budget: not yet
    a.last_context = 40_000
    a.maybe_compact(False)
    assert len(a.messages) == 1


def test_errors_and_model_calls_are_logged(make_agent, tmp_path):
    a = make_agent([("", [call("bash", command="echo hi")]), RuntimeError("server went away")])
    with pytest.raises(RuntimeError):
        a.chat("go")
    log = events(a, tmp_path)
    assert [e["event"] for e in log] == ["model", "error"]
    assert log[0]["tool_calls"] == ["bash"] and log[0]["usage"] == {"input_tokens": 10, "output_tokens": 5}
    assert "server went away" in log[1]["error"]
    assert (tmp_path / "sessions" / f"{a.id}.log").stat().st_mode & 0o777 == 0o600


def test_llama_cpp_context_error_counts_as_overflow():
    from grind import providers

    class BadRequest(Exception):
        status_code = 400

    def fn():
        raise BadRequest("the request exceeds the available context size, try increasing it")
    with pytest.raises(providers.ContextOverflow):
        providers._with_retries(fn, lambda e: None)


def test_unbound_profile_sends_the_model_card_sampling_settings():
    from grind.providers import OpenAIProvider
    p = config._merge(config.DEFAULTS, {})["models"]["unbound"]
    kw, extra = OpenAIProvider({**p, "base_url": "http://x/v1"})._params()
    assert kw == {"temperature": 0.7, "top_p": 0.95, "max_tokens": 16384}
    assert extra == {"top_k": 20, "repeat_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": "high"}}


def test_a_goal_that_did_not_finish_exits_nonzero(tmp_path, monkeypatch):
    from grind import app
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(config, "POD_STATE", tmp_path / "pod.json")
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.toml")
    turns = {"left": [("", [call("goal_done", summary="ok")]), RuntimeError("server went away")]}

    class Provider(Scripted):
        def __init__(self, profile):
            super().__init__([turns["left"].pop(0)])
    monkeypatch.setattr(agent_mod.providers, "make", Provider)
    args = ["-m", "claude", "-y", "-x", "-C", str(tmp_path)]
    assert app.run([*args, "do the thing"]) == 0
    assert app.run([*args, "do the thing"]) == 1
