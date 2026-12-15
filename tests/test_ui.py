import io

import pytest
from rich.console import Console

from grind import app
from grind.providers import Event
from grind.ui import UI, split_blocks


def make_ui(terminal=True, **kw):
    console = Console(file=io.StringIO(), force_terminal=terminal, width=80, color_system=None, highlight=False)
    ui = UI(interactive=False, console=console, **kw)
    return ui, lambda: console.file.getvalue()


def stream(ui, kind, text, n=5):
    for i in range(0, len(text), n):
        ui.on_event(Event(kind, text[i:i + n]))


def test_blocks_end_at_blank_lines_but_not_inside_fences_or_list_items():
    assert split_blocks("one\n\ntwo\n\nthr") == (["one\n\n", "two\n\n"], "thr")
    assert split_blocks("one\n\n") == ([], "one\n\n")  # the next line decides: it may be an indented continuation
    assert split_blocks("- item\n\n    more of the item\n\nnext") == (["- item\n\n    more of the item\n\n"], "next")
    fenced = "```py\na = 1\n\nb = 2\n```\n\n"
    assert split_blocks(fenced + "after") == ([fenced], "after")
    assert split_blocks("```py\na = 1\n\nb = 2\n") == ([], "```py\na = 1\n\nb = 2\n")  # still open


def test_a_reply_is_rendered_as_markdown_block_by_block():
    ui, out = make_ui()
    ui._busy = lambda status: None  # no live region: only what is printed for good
    stream(ui, "reasoning", "Check the parser first.\n")
    stream(ui, "text", "## Fix\n\nUse `split`:\n\n```python\nx = 1\n\ny = 2\n")
    assert "Use split:" in out() and "x = 1" not in out()  # the open code block is not printed yet
    stream(ui, "text", "```\n\n- done\n")
    ui.end_stream()
    lines = [l.rstrip() for l in out().splitlines()]
    # rich renders the markup away, and blocks are one blank line apart
    assert lines == ["", "✻ Thinking", "  Check the parser first.", "", "Fix", "", "Use split:", "",
                     "  x = 1", "", "  y = 2", "", " • done"]


def test_the_status_line_lives_only_while_the_agent_is_busy():
    ui, out = make_ui()
    ui.waiting("qwen4")
    assert ui._live is not None and ui._status == "waiting for qwen4"
    stream(ui, "text", "Hello")
    assert ui._status == "writing"
    ui.end_stream()
    assert ui._live is None and "Hello" in out()
    ui.tool_call("bash", {"command": "sleep 1"})
    ui.running("bash")
    assert ui._live is not None and ui._status == "running bash"
    ui.tool_result("", False)
    assert ui._live is None
    ui.running("update_plan")  # has its own display, no spinner
    assert ui._live is None


def test_hidden_reasoning_leaves_one_line():
    ui, out = make_ui(show_reasoning=False)
    stream(ui, "reasoning", "a long private train of thought\n")
    stream(ui, "text", "Answer.")
    ui.end_stream()
    assert "✻ Thought for" in out() and "Answer." in out()
    assert "private train" not in out()


def test_piped_output_is_plain_text():
    ui, out = make_ui(terminal=False)
    ui.waiting("m")
    stream(ui, "text", "## Title\n\n`code` and **bold**\n")
    ui.end_stream()
    ui.tool_call("bash", {"command": "ls"})
    ui.running("bash")
    ui.tool_result("a\nb", False)
    assert ui._live is None  # nothing animated when nobody is watching
    assert "\x1b" not in out() and "## Title\n\n`code` and **bold**\n" in out()


def test_markdown_can_be_turned_off():
    ui, out = make_ui(markdown=False)
    stream(ui, "text", "## Title\n\n`code`\n")
    ui.end_stream()
    assert "## Title" in out() and "`code`" in out()


def test_tool_blocks():
    ui, out = make_ui()
    ui.tool_call("edit_file", {"path": "a.py", "old_string": "x = 1\ny = 2\n", "new_string": "x = 1\ny = 3\n"})
    ui.tool_result("Edited a.py (1 replacement)", False)
    ui.tool_call("read_file", {"path": "a.py"})
    ui.tool_result("     1\tx = 1\n     2\ty = 3", False)
    ui.tool_call("bash", {"command": "make test"})
    ui.tool_result("\n".join(f"line {i}" for i in range(40)) + "\n[exit code 2]", False)
    ui.tool_call("mcp__files__read", {"path": "x"})
    ui.tool_result("boom", True)
    seen = out()
    assert "● edit a.py" in seen and "- y = 2" in seen and "+ y = 3" in seen and "Edited a.py" not in seen
    assert "● read a.py" in seen and "│ 2 lines" in seen
    assert "● bash $ make test" in seen and "line 0" in seen and "line 39" in seen and "line 20" not in seen
    assert "… 34 more lines" in seen and "[exit code 2]" in seen
    assert "● files › read" in seen and "│ boom" in seen


def test_goal_summary_is_shown():
    ui, out = make_ui()
    ui.goal_finished("the goal", "Fixed it.\n\n- tests pass")
    assert "Goal complete" in out() and "Fixed it." in out() and "tests pass" in out()


class Stub:
    def __init__(self, profile):
        self.profile, self.profile_name, self.said = profile, "qwen4", []
        self.approval, self.last_context, self.context_window, self.goal = "edits", 16384, 65536, None

    def warn(self, msg):
        self.said.append(("warn", msg))

    def info(self, msg):
        self.said.append(("info", msg))


def test_effort_is_checked_against_what_the_model_takes():
    a = Stub({"provider": "openai", "effort_style": "qwen4", "effort": "high", "efforts": ["xhigh", "high", "low", "off"]})
    app._set_effort(a, a, "medium")
    assert a.profile["effort"] == "high" and a.said[-1] == ("warn", "qwen4 takes effort xhigh | high | low | off.")
    app._set_effort(a, a, "low")
    assert a.profile["effort"] == "low" and a.said[-1][0] == "info"
    plain = Stub({"provider": "openai"})
    app._set_effort(plain, plain, "high")
    assert "no effort_style" in plain.said[-1][1]


def test_toolbar_shows_model_effort_approval_and_context():
    a = Stub({"provider": "openai", "model": "qwen4-35b-unbound", "effort_style": "qwen4", "effort": "high"})
    assert app._toolbar(a) == " qwen4 (qwen4-35b-unbound) · effort high · approval edits · context 25%"


def test_models_listing_points_at_the_preset_of_a_profile_that_is_not_running(capsys, monkeypatch):
    from grind import config
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app.show_models(config._merge(config.DEFAULTS, {}))
    out = capsys.readouterr().out
    assert "unbound" in out and "not running: `grind pod up -m qwen4-35b-unbound`" in out
    assert "no key: set $ANTHROPIC_API_KEY" in out
