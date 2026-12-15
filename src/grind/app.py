import argparse
import sys
from pathlib import Path

from rich.markup import escape

from . import __version__, config, mcp
from .agent import Agent, list_sessions
from .ui import UI

HELP = """[bold]Commands[/]
  /goal <text>     work autonomously until the goal is done (Ctrl-C to interrupt and redirect)
  /continue        resume a paused goal
  /stop            drop the current goal
  /model [name]    show or switch the model profile (history is kept)
  /models          list model profiles
  /approval MODE   ask | edits | auto   (edits = file edits in cwd run freely, shell asks)
  /effort [LEVEL]  show or set the reasoning effort of the current model
  /thinking        toggle showing the model's reasoning
  /plan            show the current plan
  /mcp             list MCP servers and their tools
  /compact         summarize the conversation to free context
  /clear           start a new session
  /usage           token usage for this session
  /exit            quit (Ctrl-D also works)
Anything else is sent as a chat message. Esc+Enter inserts a newline."""


def build_parser():
    ap = argparse.ArgumentParser(
        prog="grind", description="Terminal agent for any chat model. `grind \"<goal>\"` works until the goal is done.",
        epilog="Subcommands: `grind pod presets|up|down|status|logs|wait` (RunPod model server), `grind models`, `grind sessions`, "
               "`grind mcp` (check the MCP servers in config.toml).")
    ap.add_argument("goal", nargs="*", help="a goal to work on autonomously")
    ap.add_argument("-m", "--model", help="model profile name (see `grind models`)")
    ap.add_argument("-p", "--print", dest="prompt", help="one-shot: answer this prompt (with tools) and exit")
    ap.add_argument("-y", "--yolo", action="store_true", help="approval mode auto: never ask before running tools")
    ap.add_argument("--approval", choices=["ask", "edits", "auto"])
    ap.add_argument("-r", "--resume", nargs="?", const="latest", help="resume the latest session here, or a session id")
    ap.add_argument("-C", "--cwd", default=".", help="working directory")
    ap.add_argument("--max-steps", type=int, default=0, help="pause a goal after this many model calls (0 = no limit)")
    ap.add_argument("-x", "--exit", action="store_true",
                    help="exit when the goal finishes instead of opening the prompt (status 1 if it did not finish)")
    ap.add_argument("--hide-thinking", action="store_true")
    ap.add_argument("-V", "--version", action="version", version=f"grind {__version__}")
    return ap


def _preset_for(cfg, profile):
    """The pod preset that serves a profile, if any."""
    return next((k for k, pr in cfg["pod"].get("presets", {}).items() if pr.get("profile") == profile), None)


def show_models(cfg, current=None):
    wide = max(len(n) for n in cfg["models"])
    for name, p in cfg["models"].items():
        mark = "*" if name == (current or cfg.get("default_model")) else " "
        preset = _preset_for(cfg, name)
        if p.get("base_url"):
            where = f"{p['base_url']}  [{'key ok' if config.api_key(p) else 'no key'}]"
        elif p.get("provider") == "anthropic":
            where = f"api.anthropic.com  [{'key ok' if config.api_key(p) else 'no key: set $' + p.get('api_key_env', 'ANTHROPIC_API_KEY')}]"
        else:
            where = f"not running: `grind pod up -m {preset}`" if preset else "(base_url not set)"
        print(f"{mark} {name:<{wide}}  {p.get('provider', 'openai'):<10} {p.get('model', ''):<24} {where}")


def run(argv):
    cfg = config.load()
    if argv[:1] == ["models"]:
        return show_models(cfg)
    if argv[:1] == ["mcp"]:
        print("\n".join(mcp.Hub(cfg["mcp"]).describe()))
        return
    if argv[:1] == ["sessions"]:
        found = list_sessions()[:20]
        for s in found:
            print(f"{s['id']}  {s.get('profile', ''):<10} {s['cwd']}  {(s.get('goal') or '')[:60]}")
        if not found:
            print("No sessions yet.")
        return

    a = build_parser().parse_args(argv)
    cwd = str(Path(a.cwd).expanduser().resolve())  # resolved, like the cwd stored in sessions (/tmp is a symlink on macOS)
    approval = "auto" if a.yolo else a.approval
    ui = UI(interactive=a.prompt is None, show_reasoning=not a.hide_thinking,
            markdown=cfg["ui"].get("markdown", True), code_theme=cfg["ui"].get("code_theme", "ansi_dark"))

    session = None
    if a.resume:
        found = list_sessions(None if a.resume != "latest" else cwd)
        if a.resume != "latest":
            found = [s for s in found if s["id"].startswith(a.resume)]
        if not found:
            sys.exit("No session to resume.")
        session = found[0]
        cwd = session["cwd"]

    profile = a.model or (session or {}).get("profile") or cfg.get("default_model")
    hub = mcp.Hub(cfg["mcp"], warn=ui.warn) if cfg["mcp"] else None
    try:
        agent = Agent(cfg, profile, cwd, ui, approval=approval, session=session, max_steps=a.max_steps, mcp=hub)
    except KeyError as e:
        sys.exit(e.args[0])
    _check_profile(agent, ui)

    if a.prompt is not None:
        try:
            agent.chat(a.prompt)
        except Exception as e:  # noqa: BLE001 - a one-shot reports API/config errors without a traceback
            sys.exit(f"{type(e).__name__}: {e}")
        return

    home = str(Path.home())
    ui.console.print(f"[bold]grind[/] {__version__} · model [bold]{agent.profile_name}[/] "
                     f"({escape(agent.profile.get('model', ''))}) · approval {agent.approval}"
                     + (f" · {len(hub.tools)} MCP tools" if hub else ""))
    ui.console.print(f"[dim]{escape('~' + cwd[len(home):] if cwd.startswith(home) else cwd)}[/]", soft_wrap=True)
    if session:
        ui.console.print(f"[dim]Resumed session {session['id']} ({len(agent.messages)} messages).[/]")
        if agent.goal:
            ui.console.print(f"[dim]Unfinished goal: {escape(agent.goal[:200])}. /continue to resume it.[/]")
    elif not a.goal:
        ui.console.print("[dim]/help for commands. Ctrl-C interrupts the agent so you can redirect it.[/]")

    if a.goal:
        _guard(lambda: agent.start_goal(" ".join(a.goal)), ui)
        if a.exit or not sys.stdin.isatty():
            return 1 if agent.goal else 0  # the goal is cleared only by goal_done
    repl(agent, cfg, ui)


def _check_profile(agent, ui):
    p, name = agent.profile, agent.profile_name
    if p.get("provider", "openai") == "openai" and not p.get("base_url"):
        preset = _preset_for(agent.cfg, name)
        ui.warn(f"Profile {name!r} has no base_url."
                + (f" Run `grind pod up -m {preset}` to start its RunPod server." if preset else ""))
    elif not config.api_key(p) and p.get("api_key_env"):
        ui.warn(f"Profile {name!r}: ${p['api_key_env']} is not set.")
    st = config.pod_state()
    if st and st.get("profile") == name:
        # Pods delete themselves when idle, and the record of one outlives it; say so now rather than after
        # a minute of connection retries.
        from . import pod
        if pod._watchdog_status(st, timeout=4) is None:
            ui.warn(f"Pod {st['id']} is not answering: it is still starting, or it deleted itself (idle or past its "
                    "runtime cap). `grind pod status` tells which; `grind pod up` starts a new one.")


def _set_effort(agent, ui, level):
    p = agent.profile
    known = p.get("efforts")
    if level and known and level not in known:
        return ui.warn(f"{agent.profile_name} takes effort {' | '.join(known)}.")
    if level:
        p["effort"] = level  # providers read the profile on every call
    if p.get("provider", "openai") == "openai" and not p.get("effort_style"):
        return ui.info("This profile has no effort_style, so no effort setting is sent to its server.")
    ui.info(f"Effort: {p.get('effort', '(model default)')}" + (f"  (one of {' | '.join(known)})" if known else ""))


def _toolbar(agent):
    """The status text under the prompt."""
    p = agent.profile
    parts = [f"{agent.profile_name} ({p.get('model', '')})"]
    if p.get("effort") and (p.get("effort_style") or p.get("provider") == "anthropic"):
        parts.append(f"effort {p['effort']}")
    parts.append(f"approval {agent.approval}")
    if agent.last_context:
        parts.append(f"context {min(100, agent.last_context * 100 // agent.context_window)}%")
    if agent.goal:
        parts.append("goal paused, /continue resumes")
    return " " + " · ".join(parts)


def _guard(fn, ui):
    try:
        fn()
    except KeyboardInterrupt:
        ui.end_stream()
        ui.info("Interrupted.")
    except Exception as e:  # noqa: BLE001 - keep the REPL alive on API errors
        ui.error(f"{type(e).__name__}: {e}")


def repl(agent, cfg, ui):
    while True:
        try:
            line = ui.prompt(f"{agent.profile_name}{' [goal]' if agent.goal else ''} › ", toolbar=lambda: _toolbar(agent))
        except KeyboardInterrupt:
            continue
        if line is None or line.strip() in ("/exit", "/quit"):
            return
        line = line.strip()
        if not line:
            continue
        if not line.startswith("/"):
            _guard(lambda: agent.chat(line), ui)
            continue
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        if cmd == "/help":
            ui.console.print(HELP)
        elif cmd == "/goal":
            if not arg:
                ui.console.print(f"Current goal: {escape(agent.goal or '(none)')}")
            else:
                _guard(lambda: agent.start_goal(arg), ui)
        elif cmd == "/continue":
            if agent.goal:
                _guard(agent.resume_goal, ui)
            else:
                ui.info("No goal to continue.")
        elif cmd == "/stop":
            agent.goal = None
            agent.save()
            ui.info("Goal cleared.")
        elif cmd == "/models":
            show_models(cfg, agent.profile_name)
        elif cmd == "/model":
            if not arg:
                ui.info(f"{agent.profile_name}: {agent.profile.get('model')}")
            else:
                try:
                    agent.set_profile(arg)
                    _check_profile(agent, ui)
                    ui.info(f"Switched to {arg} ({agent.profile.get('model')}).")
                except KeyError as e:
                    ui.error(e.args[0])
        elif cmd == "/approval":
            if arg in ("ask", "edits", "auto"):
                agent.approval = arg
            ui.info(f"Approval mode: {agent.approval}")
        elif cmd == "/effort":
            _set_effort(agent, ui, arg)
        elif cmd == "/thinking":
            ui.show_reasoning = not ui.show_reasoning
            ui.info(f"Show reasoning: {ui.show_reasoning}")
        elif cmd == "/plan":
            ui.plan(agent.tools.plan) if agent.tools.plan else ui.info("No plan.")
        elif cmd == "/mcp":
            ui.console.print(escape("\n".join(agent.mcp.describe() if agent.mcp else mcp.Hub({}).describe())))
        elif cmd == "/compact":
            _guard(lambda: agent.maybe_compact(bool(agent.goal), force=True), ui)
        elif cmd == "/clear":
            agent = Agent(cfg, agent.profile_name, agent.tools.root, ui, approval=agent.approval, max_steps=agent.max_steps,
                          mcp=agent.mcp)
            ui.info("New session.")
        elif cmd == "/usage":
            u = agent.usage
            ui.info(f"input {u['input_tokens']:,} · output {u['output_tokens']:,} · last context {agent.last_context:,} "
                    f"of {agent.context_window:,}")
        else:
            ui.warn(f"Unknown command {cmd}. /help lists commands.")
