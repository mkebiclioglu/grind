"""What the user sees. On a terminal: replies rendered as markdown block by block while they stream, reasoning
set apart, one status line at the bottom for as long as the agent is busy, and a compact block per tool call.
Piped (`grind -p ... > file`): plain text, no escape codes, nothing animated.
"""

import difflib
import json
import sys
import time

from rich.console import Console
from rich.live import Live
from rich.markdown import CodeBlock, Heading, Markdown
from rich.markup import escape
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment, Segments
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.text import Text
from rich.theme import Theme

from . import config

LABELS = {"read_file": "read", "write_file": "write", "edit_file": "edit", "fetch_url": "fetch"}
QUIET = ("update_plan", "goal_done", "ask_user")  # tools with their own display


# rich's defaults put a background behind inline code and center or recolor headings
THEME = Theme({"markdown.code": "cyan", "markdown.h1": "bold underline", "markdown.h2": "bold cyan",
               "markdown.h3": "bold", "markdown.h4": "bold dim", "markdown.h5": "dim", "markdown.h6": "dim",
               "markdown.link_url": "blue underline"})


class _Heading(Heading):
    LEVEL_ALIGN = {**Heading.LEVEL_ALIGN, "h1": "left"}  # rich centers h1, which reads oddly in a transcript


class _CodeBlock(CodeBlock):
    def __rich_console__(self, console, options):
        yield Syntax(str(self.text).rstrip(), self.lexer_name, theme=self.theme, word_wrap=True, padding=(0, 2),
                     background_color="default")


class _Markdown(Markdown):
    elements = {**Markdown.elements, "heading_open": _Heading, "fence": _CodeBlock, "code_block": _CodeBlock}


def split_blocks(buf):
    """Cut streamed markdown into (finished blocks, unfinished rest). A block ends at a blank line outside a code
    fence, once the line after it has begun and is not indented (an indented line continues a list item)."""
    done, start, pos, fence, cut = [], 0, 0, None, None
    for line in buf.splitlines(keepends=True):
        s = line.strip()
        if cut is not None and s:
            if not line[0].isspace():
                done.append(buf[start:cut])
                start = cut
            cut = None
        if not line.endswith("\n"):
            break
        pos += len(line)
        if fence:
            if s.startswith(fence) and not s.strip(fence[0]):
                fence = None
        elif s.startswith(("```", "~~~")):
            fence = s[:3]
        elif not s and buf[start:pos].strip():
            cut = pos
    return done, buf[start:]


def _elapsed(seconds):
    s = int(seconds)
    return f"{s}s" if s < 60 else f"{s // 60}m{s % 60:02d}s"


class _Busy:
    """The live region: the unfinished tail of what is streaming, and a status line under it."""

    def __init__(self, ui):
        self.ui = ui
        self.spinner = Spinner("dots", style="cyan")

    def __rich_console__(self, console, options):
        ui = self.ui
        pending = ui._buf.rstrip()
        if pending and (ui._mode == "text" or ui.show_reasoning):
            body = Text(pending) if ui._mode == "text" else Padding(Text(pending, style="dim italic"), (0, 0, 0, 2))
            lines = console.render_lines(body, options, pad=False)
            for line in lines[-max(3, console.size.height - 4):]:  # the tail: a taller live region can't redraw
                yield from line
                yield Segment.line()
        label = ui._status
        if ui._mode == "reasoning" and not ui.show_reasoning:
            label += f" · {ui._thought_words:,} words"
        self.spinner.update(text=Text(f"{label} · {_elapsed(time.time() - ui._since)}", style="dim"))
        yield self.spinner


class UI:
    def __init__(self, interactive=True, show_reasoning=True, markdown=True, code_theme="ansi_dark", console=None):
        self.console = console or Console(highlight=False)
        self.console.push_theme(THEME)
        self.interactive = interactive and sys.stdin.isatty()
        self.show_reasoning = show_reasoning
        self.markdown = markdown
        self.code_theme = code_theme
        # live regions and rendered markdown only on a real terminal
        self.fancy = self.console.is_terminal and not self.console.is_dumb_terminal
        self._mode = None  # None | "text" | "reasoning"
        self._buf = ""  # streamed text not yet printed for good
        self._printed_block = False  # a block of this reply is already on screen
        self._after_reply = False  # the last thing printed was reply text: a one-line message needs a gap first
        self._live = None
        self._status, self._since = "", time.time()
        self._thought_words = 0
        self._tool, self._tool_t0 = None, 0.0
        self._session = None

    # -- the status line ------------------------------------------------------

    def _busy(self, status):
        """Show `status` with a spinner and a running clock until the next _busy() or _idle()."""
        self._status, self._since = status, time.time()
        if self.fancy and self._live is None:
            self._live = Live(_Busy(self), console=self.console, transient=True, refresh_per_second=10)
            self._live.start()

    def _idle(self):
        if self._live is not None:
            self._live.stop()
            self._live = None

    def waiting(self, what):
        """The agent is waiting on a model call."""
        self.end_stream()
        self._busy(f"waiting for {what}")

    def running(self, name):
        """A tool call was approved and is executing."""
        if name not in QUIET:
            self._busy(f"running {self._label(name)}")

    # -- streaming ------------------------------------------------------------

    def on_event(self, ev):
        if ev.kind == "retry":
            self._flush(final=True)
            self.console.print(f"[yellow]⟳ {escape(ev.text)}[/]")
            return
        if ev.kind not in ("text", "reasoning"):
            return
        if self._mode != ev.kind:
            text = ev.text.lstrip() if ev.kind == "text" else ev.text
            if not text:
                return
            self._enter(ev.kind)
            self._buf = text
        else:
            self._buf += ev.text
        if ev.kind == "reasoning":
            self._thought_words += len(ev.text.split())
        self._flush()

    def _enter(self, mode):
        self._flush(final=True)
        self._after_reply = False
        if mode == "reasoning":
            self._thought_words = 0
            if self.fancy and self.show_reasoning:
                self.console.print("\n[dim]✻ Thinking[/]")
        elif self.fancy:
            self.console.print()
        self._mode = mode
        if self.fancy:
            self._busy("thinking" if mode == "reasoning" else "writing")

    def _flush(self, final=False):
        """Print what is finished in the buffer; with final=True, all of it, and leave the current mode."""
        if self._mode is None:
            return
        if not self.fancy:
            self._flush_plain(final)
        elif self._mode == "reasoning":
            self._flush_reasoning(final)
        else:
            done, rest = split_blocks(self._buf) if self.markdown else self._lines()
            if final and rest.strip():
                done, rest = [*done, rest], ""
            for block in done:
                self._print_block(block)
            self._buf = rest
        if final:
            self._mode, self._buf = None, ""

    def _lines(self):
        head, sep, rest = self._buf.rpartition("\n")
        return ([head] if sep else []), rest

    def _print_block(self, block):
        if not self.markdown:
            self.console.print(Text(block.rstrip("\n")))
            return
        # Lists, tables and code blocks bring blank lines of their own; keep exactly one between blocks.
        lines = self.console.render_lines(_Markdown(block.strip("\n"), code_theme=self.code_theme), pad=False)
        blank = [not "".join(seg.text for seg in line).strip() for line in lines]
        if False not in blank:
            return
        first, last = blank.index(False), len(blank) - blank[::-1].index(False)
        if self._printed_block:
            self.console.print()
        self.console.print(Segments([seg for line in lines[first:last] for seg in (*line, Segment.line())]), end="")
        self._printed_block = True

    def _flush_reasoning(self, final):
        done, rest = self._lines()
        if final:
            done, rest = [self._buf], ""
        if self.show_reasoning:
            for chunk in done:
                if chunk.strip() or not final:
                    self.console.print(Padding(Text(chunk.rstrip(), style="dim italic"), (0, 0, 0, 2)))
        elif final:
            self.console.print(f"\n[dim]✻ Thought for {_elapsed(time.time() - self._since)}[/]")
        self._buf = rest

    def _flush_plain(self, final):
        out = self.console.file
        if self._mode == "text" or self.show_reasoning:
            out.write(self._buf)
        self._buf = ""
        if final:
            out.write("\n\n" if self._mode == "reasoning" and self.show_reasoning else "\n")
        out.flush()

    def end_stream(self):
        if self._mode is not None and self.fancy:
            self._after_reply = True
        self._flush(final=True)
        self._printed_block = False
        self._idle()

    def _gap(self):
        """End the stream and leave a blank line: what every block (a tool call, the plan, a panel) starts with."""
        self.end_stream()
        self._after_reply = False
        self.console.print()

    def _say(self, markup):
        """A one-line message, set off from a reply it follows."""
        self.end_stream()
        if self._after_reply:
            self.console.print()
        self._after_reply = False
        self.console.print(markup)

    # -- tools ------------------------------------------------------------------

    @staticmethod
    def _label(name):
        if name.startswith("mcp__"):
            return " › ".join(name.split("__")[1:])
        return LABELS.get(name, name)

    def tool_call(self, name, args):
        self.end_stream()
        self._tool, self._tool_t0 = name, time.time()
        if name in QUIET:
            return
        self._after_reply = False
        extra = []
        if name == "bash":
            first, *rest = (args.get("command") or "").strip().splitlines() or [""]
            detail = f"[cyan]$[/] {escape(first[:300])}"
            extra = [f"    {escape(l[:300])}" for l in rest[:5]]
            if len(rest) > 5:
                extra.append(f"    [dim]… {len(rest) - 5} more lines[/]")
        elif name in ("read_file", "write_file", "edit_file"):
            detail = escape(str(args.get("path", "")))
            if name == "read_file" and args.get("offset"):
                detail += f" [dim]from line {args['offset']}[/]"
            elif name == "write_file":
                detail += f" [dim]({len(str(args.get('content', '')).splitlines())} lines)[/]"
            elif name == "edit_file":
                extra = self._diff(str(args.get("old_string", "")), str(args.get("new_string", "")))
        elif name in ("glob", "grep"):
            detail = escape(str(args.get("pattern", ""))) + (f" [dim]in {escape(str(args['path']))}[/]" if args.get("path") else "")
        elif name == "fetch_url":
            detail = escape(str(args.get("url", "")))
        else:
            detail = escape(json.dumps(args)[:200])
        self.console.print(f"\n[bold cyan]●[/] [bold]{escape(self._label(name))}[/] {detail}")
        for line in extra:
            self.console.print(line)

    @staticmethod
    def _diff(old, new, limit=16):
        """An edit as colored -/+ lines."""
        rows = []
        for line in list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=1))[2:]:
            if line.startswith("@@"):
                continue
            style = {"-": "red", "+": "green"}.get(line[0], "dim")
            rows.append(f"    [{style}]{escape(line[0] + ' ' + line[1:])[:300]}[/]")
        if len(rows) > limit:
            rows = rows[:limit] + [f"    [dim]… {len(rows) - limit} more changed lines[/]"]
        return rows

    def tool_result(self, text, is_error):
        self._idle()
        name, took = self._tool, time.time() - self._tool_t0
        lines = (text or "").splitlines()
        style = "red" if is_error else "dim"
        if is_error:
            shown, hidden = lines[:8], len(lines) - 8
        elif name in ("edit_file", "write_file"):
            shown, hidden = [], 0  # the call already showed the change
        elif name == "read_file":
            shown, hidden = [f"{len(lines)} line{'s' * (len(lines) != 1)}"], 0
        elif name in ("glob", "grep") and len(lines) > 3:
            shown, hidden = lines[:3], len(lines) - 3
        elif name == "fetch_url":
            shown, hidden = [f"{lines[0] if lines else ''} · {len(text or ''):,} chars"], 0
        elif len(lines) > 8:  # the end of a build or test run says more than its start
            shown, hidden = [*lines[:2], None, *lines[-5:]], len(lines) - 7
        else:
            shown, hidden = lines, 0
        room = max(20, self.console.width - 5)  # one row per line, so the gutter stays unbroken
        for l in shown:
            if l is None:
                self.console.print(f"  [dim]│ … {hidden} more lines[/]")
            else:
                flagged = l.startswith(("[exit code", "[timed out"))
                l = l.expandtabs(4)
                l = l if len(l) <= room else l[:room - 1] + "…"
                self.console.print(f"  [{'yellow' if flagged else style}]│ {escape(l)}[/]", overflow="ignore", no_wrap=True)
        if hidden > 0 and None not in shown:
            self.console.print(f"  [dim]│ … {hidden} more[/]")
        if took >= 2 and name not in QUIET:
            self.console.print(f"  [dim]└ {_elapsed(took)}[/]")

    def plan(self, items):
        self._gap()
        mark = {"done": "[green]✔[/]", "in_progress": "[yellow]▸[/]", "pending": "[dim]○[/]"}
        done = sum(1 for i in items if i.get("status") == "done")
        self.console.print(f"[bold]Plan[/] [dim]{done}/{len(items)} done[/]")
        for i in items:
            status = i.get("status")
            step = escape(str(i.get("step")))
            step = f"[dim]{step}[/]" if status == "done" else f"[bold]{step}[/]" if status == "in_progress" else step
            self.console.print(f"  {mark.get(status, '[dim]○[/]')} {step}")

    # -- messages -------------------------------------------------------------

    def info(self, msg):
        self._say(f"[dim]{escape(msg)}[/]")

    def warn(self, msg):
        self._say(f"[yellow]! {escape(msg)}[/]")

    def error(self, msg):
        self._say(f"[red]✖ {escape(msg)}[/]")

    def goal_started(self, goal):
        self.end_stream()
        if self.fancy:
            self._gap()
            self.console.print(Panel(Text(goal), title="[bold]Goal[/]", title_align="left", border_style="cyan",
                                     subtitle="[dim]Ctrl-C pauses so you can redirect[/]", subtitle_align="right"))

    def goal_finished(self, goal, summary=""):
        self.end_stream()
        if summary and self.fancy:
            body = _Markdown(summary, code_theme=self.code_theme) if self.markdown else Text(summary)
            self._gap()
            self.console.print(Panel(body, title="[bold green]✔ Goal complete[/]", title_align="left", border_style="green"))
            return
        self.console.print("[bold green]✔ Goal complete.[/]")
        if summary:
            self.console.print(Text(summary))

    # -- input ------------------------------------------------------------------

    def _input(self, prompt):
        self._idle()
        if not self.interactive:
            return None
        try:
            return input(prompt)
        except EOFError:
            return None

    def approve(self, name, args):
        if not self.interactive:
            return "n: no user available to approve; approval mode is not auto"
        command = (args.get("command") or "") if name == "bash" else ""
        if len(command.strip().splitlines()) > 6:  # tool_call showed only its first lines
            self.console.print(Panel(Syntax(command.strip(), "bash", theme=self.code_theme, word_wrap=True,
                                            background_color="default"), title="full command", title_align="left",
                                     border_style="yellow"))
        try:
            a = self._input(f"  Allow {self._label(name)}? [y]es / [n]o / [a]lways / or type feedback: ")
        except KeyboardInterrupt:
            a = None
        if a is None:  # Ctrl-C or Ctrl-D: a closed prompt is not a yes
            return "stop"
        a = a.strip()
        return {"y": "y", "yes": "y", "": "y", "a": "a", "always": "a", "n": "n", "no": "n"}.get(a.lower(), a)

    def ask(self, question):
        self._gap()
        self.console.print(f"[bold magenta]?[/] {escape(question)}")
        try:
            return (self._input("> ") or "").strip()
        except KeyboardInterrupt:
            return ""

    def paused(self, goal_mode, reason):
        """None = stop, "" = resume, text = new instructions."""
        self.end_stream()
        if not self.interactive:
            return None
        self._gap()
        if goal_mode:
            self.console.print(f"[bold yellow]⏸ Paused ({reason}).[/] Type new instructions, Enter to resume, "
                               "or /stop to end the goal.")
        else:
            self.console.print(f"[yellow]⏸ {reason}.[/] Type instructions to continue, or Enter to drop back to the prompt.")
        try:
            t = self._input("» ")
        except KeyboardInterrupt:
            return None
        if t is None or t.strip() in ("/stop", "/exit"):
            return None
        return t.strip()

    def prompt(self, label, toolbar=None):
        """Read one line from the user. `toolbar` is a callable giving the status text shown under the prompt."""
        self.end_stream()
        if not sys.stdin.isatty():
            line = sys.stdin.readline()
            return line.rstrip("\n") if line else None
        if self._session is None:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.history import FileHistory
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.styles import Style

            kb = KeyBindings()

            @kb.add("escape", "enter")
            def _(event):
                event.current_buffer.insert_text("\n")

            config.DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
            history = config.DATA / "history"
            history.touch(mode=0o600)
            style = Style.from_dict({"prompt": "bold ansicyan", "bottom-toolbar": "noreverse ansibrightblack"})
            self._session = PromptSession(history=FileHistory(str(history)), key_bindings=kb, style=style)
        self._gap()
        try:
            return self._session.prompt([("class:prompt", label)], bottom_toolbar=toolbar)
        except EOFError:
            return None
