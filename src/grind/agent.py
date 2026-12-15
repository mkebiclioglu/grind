import json
import platform
import time
import uuid
from datetime import date
from pathlib import Path

from . import config, providers
from .mcp import McpError
from .tools import GOAL_DONE, MUTATING, NAMES, SCHEMAS, Tools

SYSTEM = """You are grind, an agent working in the user's terminal on {os}.
Working directory: {cwd}
Today's date: {date}

You act through tools: run shell commands, read/write/edit files, search, and fetch URLs.

How to work:
- Investigate before changing things. Work in small steps and check each one (run the code, the tests, the command).
- For multi-step work, keep a checklist with update_plan and update it as steps finish.
- Keep messages short. The user sees your tool calls; don't narrate them.
- Read a file before editing it. Use edit_file for changes to existing files.
- Do not do destructive or irreversible things (deleting data you didn't create, force-pushing, spending money,
  messaging other people) unless the user asked for exactly that.
- Stay inside the working directory unless the task requires otherwise.
- If a tool fails, read the error and adapt; don't repeat the same failing call.
{project}"""

GOAL_KICKOFF = """GOAL: {goal}

You are in autonomous goal mode. Keep working, step after step, until the goal is fully achieved and verified.
Then call goal_done with a summary of what you did and how you verified it.
- Make reasonable decisions yourself. Use ask_user only if you are blocked on something only the user can provide.
- The user may interrupt with new instructions; the latest instructions win.
- Don't stop to report progress or ask for permission to continue; just continue."""

NUDGE = ("You ended your turn without calling goal_done. If the goal is fully achieved and verified, call goal_done "
         "now. Otherwise continue with the next concrete step (use a tool).")

TRUNCATED = ("Your previous response was cut off at the max_tokens limit. Continue exactly where you left off. "
             "If you were about to write a long file or emit a long output, break it into smaller pieces "
             "(several tool calls) so each response fits.")

MAX_TRUNCATED = 20  # cut-off replies in a row before pausing to ask the user

COMPACT = """The conversation is about to be compacted to save context. Write a handoff summary that lets you continue
seamlessly without the earlier messages. Include: the goal and any user instructions/preferences given along the way;
what has been done so far; the current state (files created/changed with paths, commands that work, test status);
open problems and what was tried; the exact next steps. Be specific and complete but concise. Do not call tools."""

PROJECT_FILES = ("AGENTS.md", "CLAUDE.md", "GRIND.md")


def _project_instructions(cwd):
    for name in PROJECT_FILES:
        p = Path(cwd) / name
        if p.is_file():
            return f"\nProject instructions from {name}:\n{p.read_text()[:20000]}\n"
    return ""


def _drop_oldest(history):
    """The newest two thirds of a history that did not fit, cut where no tool result loses its call."""
    cut = max(1, len(history) // 3)
    while cut < len(history) and history[cut]["role"] == "tool":
        cut += 1
    return [{"role": "user", "content": "[Earlier messages were dropped to fit the context window.]"}] + history[cut:]


class ToolError(Exception):
    """A tool call that can't run; the message goes back to the model as is."""


class Agent:
    def __init__(self, cfg, profile_name, cwd, ui, approval=None, session=None, max_steps=0, mcp=None):
        self.cfg = cfg
        self.ui = ui
        self.mcp = mcp  # an mcp.Hub, or None
        self.tools = Tools(cwd)
        self.approval = approval or cfg.get("approval", "edits")
        self.max_steps = max_steps
        self.set_profile(profile_name)
        self.messages = []
        self.goal = None
        self.goal_summary = ""  # what the model reported with goal_done
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.last_context = 0
        self.id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        if session:
            self._load(session)
        self.system = SYSTEM.format(os=f"{platform.system()} {platform.machine()}", cwd=self.tools.root,
                                    date=date.today().isoformat(), project=_project_instructions(self.tools.root))

    # -- setup / persistence ----------------------------------------------

    def set_profile(self, name):
        models = self.cfg["models"]
        if name not in models:
            raise KeyError(f"no model profile {name!r}; have: {', '.join(models)}")
        self.profile_name = name
        self.profile = models[name]
        self.provider = providers.make(self.profile)

    @property
    def context_window(self):
        return int(self.profile.get("context_window", 65536))

    @property
    def prompt_budget(self):
        """Tokens a prompt may use: servers refuse a request whose prompt plus max_tokens exceeds the window."""
        return max(self.context_window - int(self.profile.get("max_tokens") or 0), self.context_window // 2)

    def log(self, event, **fields):
        """Append to the session's event log (sessions/<id>.log, one JSON object per line). The transcript only
        holds the current state; this keeps what happened: every model call, error, retry and compaction."""
        line = json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **fields}, default=str)
        config.append_private(config.SESSIONS / f"{self.id}.log", line + "\n")

    def _load(self, data):
        self.id = data["id"]
        self.messages = data["messages"]
        self.goal = data.get("goal")
        self.tools.plan = data.get("plan", [])
        self.usage = data.get("usage", self.usage)
        shell_cwd = Path(data.get("shell_cwd") or self.tools.root)
        if shell_cwd.is_dir():
            self.tools.cwd = shell_cwd

    def save(self):
        # "cwd" is where the session was started (what `grind -r` matches on), not wherever the shell has cd'd to
        data = {"id": self.id, "cwd": str(self.tools.root), "shell_cwd": str(self.tools.cwd),
                "profile": self.profile_name, "goal": self.goal, "plan": self.tools.plan, "usage": self.usage,
                "updated": time.time(), "messages": self.messages}
        # transcripts hold command output and file contents: keep them user-only
        config.write_private(config.SESSIONS / f"{self.id}.json", json.dumps(data))

    def add(self, msg):
        self.messages.append(msg)
        self.save()

    # -- public entry points ----------------------------------------------

    def chat(self, text):
        self.add({"role": "user", "content": text})
        self._run(goal_mode=False)

    def start_goal(self, goal):
        self.goal = goal
        self.goal_summary = ""
        self.ui.goal_started(goal)
        self.add({"role": "user", "content": GOAL_KICKOFF.format(goal=goal)})
        self._run(goal_mode=True)

    def resume_goal(self):
        self.add({"role": "user", "content": "Resuming after a break. Continue working on the goal."})
        self._run(goal_mode=True)

    # -- the loop ------------------------------------------------------------

    def _run(self, goal_mode):
        steps = nudges = truncated = 0
        while True:
            if goal_mode and self.max_steps and steps >= self.max_steps:
                self.ui.warn(f"Reached --max-steps {self.max_steps}.")
                if not self._pause(goal_mode, reason="step limit"):
                    return
                steps = 0
            try:
                outcome = self._step(goal_mode)
            except KeyboardInterrupt:
                self._repair()
                self.ui.end_stream()
                if not self._pause(goal_mode):
                    return
                continue
            except Exception as e:
                self.log("error", error=f"{type(e).__name__}: {e}")
                raise
            steps += 1
            if outcome == "done":
                self.ui.goal_finished(self.goal, self.goal_summary)
                self.goal = None
                self.save()
                return
            if outcome == "tools":
                nudges = truncated = 0
                continue
            if outcome == "truncated":
                # A cut-off response is not a stall: keep going with a targeted nudge. But a model that
                # truncates every turn would loop forever, so pause after several in a row.
                truncated += 1
                if truncated > MAX_TRUNCATED:
                    self.ui.warn("The model keeps hitting max_tokens.")
                    if not self._pause(goal_mode, reason="max_tokens"):
                        return
                    truncated = 0
                    continue
                self.add({"role": "user", "content": TRUNCATED})
                continue
            if not goal_mode:
                return
            nudges += 1
            if nudges > 3:
                self.ui.warn("The model keeps stopping without finishing.")
                if not self._pause(goal_mode, reason="stalled"):
                    return
                nudges = 0
                continue
            self.add({"role": "user", "content": NUDGE})

    def _pause(self, goal_mode, reason="interrupted"):
        """Ask the user what to do. Returns False to stop the loop."""
        text = self.ui.paused(goal_mode, reason)
        if text is None:
            if goal_mode:
                self.ui.info("Goal paused. /continue resumes it, /goal sets a new one.")
                self.save()
            return False
        if text == "":
            if not goal_mode:
                return False
            self.add({"role": "user", "content": "Continue."})
            return True
        self.add({"role": "user", "content": f"[The user interrupted with new instructions]\n{text}"})
        return True

    def _repair(self):
        """Give every tool call of the last assistant message a result. An interrupt, or a session that was
        killed mid-tool and resumed, leaves calls unanswered, and providers reject such a history."""
        last = max((i for i, m in enumerate(self.messages) if m["role"] == "assistant"), default=None)
        if last is None:
            return
        end = last + 1  # results go right after the call, ahead of any user message that came later
        while end < len(self.messages) and self.messages[end]["role"] == "tool":
            end += 1
        answered = {m["tool_call_id"] for m in self.messages[last + 1:end]}
        missing = [{"role": "tool", "tool_call_id": c["id"], "content": "Interrupted before this finished.", "_is_error": True}
                   for c in self.messages[last].get("tool_calls") or [] if c["id"] not in answered]
        if missing:
            self.messages[end:end] = missing
            self.save()

    def tool_schemas(self, goal_mode):
        return SCHEMAS + (self.mcp.schemas if self.mcp else []) + ([GOAL_DONE] if goal_mode or self.goal else [])

    def _call_model(self, messages, goal_mode, quiet=False, use_tools=True):
        def on_event(ev):
            if ev.kind == "retry":
                self.log("retry", error=ev.text)
            if not quiet:
                self.ui.on_event(ev)

        t0 = time.time()
        self.ui.waiting(self.profile_name)
        res = self.provider.complete(self.system, messages, self.tool_schemas(goal_mode), on_event, use_tools=use_tools)
        self.ui.end_stream()
        u = res.usage or {}
        self.log("model", seconds=round(time.time() - t0, 1), usage=u, stop=res.stop, summary_call=not use_tools,
                 tool_calls=[c["function"]["name"] for c in res.message.get("tool_calls") or []])
        self.usage["input_tokens"] += u.get("input_tokens") or 0
        self.usage["output_tokens"] += u.get("output_tokens") or 0
        self.last_context = (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)
        return res

    def _step(self, goal_mode):
        self._repair()
        self.maybe_compact(goal_mode)
        try:
            res = self._call_model(self.messages, goal_mode)
        except providers.ContextOverflow:
            self.ui.warn("Context overflow; compacting and retrying.")
            self.maybe_compact(goal_mode, force=True)
            res = self._call_model(self.messages, goal_mode)
        msg = res.message
        truncated = res.stop in ("length", "max_tokens")
        if truncated:
            self.ui.warn("Response hit max_tokens.")
            msg.pop("tool_calls", None)  # args are probably cut off
            # Rebuild from text rather than replay raw blocks: a cut-off thinking or tool_use block can be rejected,
            # and the replay would hide the annotation below from the model.
            msg.pop("_anthropic", None)
            msg["content"] = (msg.get("content") or "") + "\n[output truncated at max_tokens]"
        self.add(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return "truncated" if truncated else "text"
        done = False
        for c in calls:
            result, is_error = self._exec(c)
            m = {"role": "tool", "tool_call_id": c["id"], "content": result}
            if is_error:
                m["_is_error"] = True
            self.add(m)
            if c["function"]["name"] == "goal_done" and not is_error:
                done = True
        return "done" if done else "tools"

    def _is_mcp(self, name):
        return bool(self.mcp) and name in self.mcp.tools

    def _needs_approval(self, name, args):
        if self.approval == "auto":
            return False
        if self._is_mcp(name):
            return True  # an MCP tool can do anything, whatever it says about itself
        if name not in MUTATING:
            return False
        if self.approval == "ask":
            return True
        if name in ("write_file", "edit_file"):
            return not self.tools.inside_root(args.get("path", ""))
        return True  # bash, fetch_url in "edits" mode

    def _exec(self, call):
        """Run one tool call and return (result, is_error). Whatever goes wrong becomes an error result for the
        model, so a malformed call can't crash the loop or leave the call without a result."""
        try:
            return self._call_tool(call["function"]["name"], call["function"]["arguments"]), False
        except (ToolError, McpError) as e:
            msg = str(e)
        except Exception as e:  # noqa: BLE001 - tool errors go back to the model
            msg = f"{type(e).__name__}: {e}"
        self.ui.tool_result(msg, True)
        return msg, True

    def _call_tool(self, name, raw_args):
        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:  # JSONDecodeError is a ValueError
            self.ui.tool_call(name, {})
            raise ToolError(f"Invalid JSON arguments ({e}). Call the tool again with valid JSON.") from None
        self.ui.tool_call(name, args)
        if name not in NAMES and not self._is_mcp(name):
            raise ToolError(f"Unknown tool {name!r}.")
        if name == "goal_done":
            self.goal_summary = str(args.get("summary") or "")
            return "Goal marked complete."
        if name == "ask_user":
            return self.ui.ask(args.get("question", "")) or "(no answer; use your best judgment)"

        if self._needs_approval(name, args):
            verdict = self.ui.approve(name, args)
            if verdict == "a":
                self.approval = "auto"
                self.ui.info("Approval mode is now auto for this session.")
            elif verdict == "stop":
                raise KeyboardInterrupt
            elif verdict != "y":
                note = f": {verdict}" if verdict not in ("n", "") else ""
                raise ToolError(f"The user denied this {name} call{note}")

        self.ui.running(name)
        out = self.mcp.call(name, args) if self._is_mcp(name) else getattr(self.tools, name)(**args)
        if name == "update_plan":
            self.ui.plan(self.tools.plan)
        else:
            self.ui.tool_result(out, False)
        return out

    # -- context management -------------------------------------------------

    def maybe_compact(self, goal_mode, force=False):
        budget = self.prompt_budget
        if not force and self.last_context < budget * 0.8:
            return
        if len(self.messages) < 3:
            return
        self.ui.info(f"Compacting context ({self.last_context:,} tokens; a prompt has room for {budget:,})...")
        # A user message the model hasn't answered yet is carried over word for word, not summarized.
        tail = self.messages[-1]["content"] if self.messages[-1]["role"] == "user" else None
        history = self.messages[:-1] if tail else self.messages
        summary = why = ""
        for _ in range(3):
            try:
                # use_tools=False: mid-task, a model asked for a summary tends to call the next tool instead
                res = self._call_model(history + [{"role": "user", "content": COMPACT}], goal_mode, quiet=True, use_tools=False)
            except providers.ContextOverflow:
                history, why = _drop_oldest(history), "the summary request did not fit the context window"
                continue
            # some models write the whole summary inside their reasoning and leave the answer empty
            summary = (res.message.get("content") or res.message.get("reasoning") or "").strip()
            if summary:
                break
            why = f"the model returned no text (stop reason {res.stop!r})"
        self.log("compact", tokens=self.last_context, budget=budget, forced=force, ok=bool(summary),
                 why="" if summary else why, summary_chars=len(summary), replaced=self.messages)
        if not summary:
            self.ui.warn(f"Compaction failed: {why}. Earlier context was dropped.")
            summary = "(Earlier context was lost.)"
        kickoff = GOAL_KICKOFF.format(goal=self.goal) if self.goal else None
        parts = [kickoff] if kickoff and kickoff != tail else []
        parts.append("## Summary of earlier work (context was compacted)\n" + summary)
        if self.tools.plan:
            parts.append("## Current plan\n" + self.tools.plan_text())
        parts.append(tail or "Continue from here.")
        self.messages = [{"role": "user", "content": "\n\n".join(parts)}]
        self.last_context = 0
        self.save()
        self.ui.info("Compacted.")


def list_sessions(cwd=None):
    if not config.SESSIONS.exists():
        return []
    out = []
    for p in config.SESSIONS.glob("*.json"):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if cwd is None or d.get("cwd") == str(cwd):
            out.append(d)
    return sorted(out, key=lambda d: d.get("updated", 0), reverse=True)
