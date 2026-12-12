# grind

A small terminal agent that works with any chat model. Give it a goal and it keeps working (shell, files, search,
web) until the goal is done and verified, or until you stop it.

It can also start an open model such as [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) on a rented RunPod
GPU with one command, and deletes the pod when you stop using it.

```
grind "make the test suite pass"          # work on a goal, then stay in the prompt
grind                                     # interactive chat with tools
grind -m claude -p "summarize README.md"  # one-shot
grind pod up                              # start Qwen3.8-27B on RunPod
```

grind is about 2,000 lines of Python, runs its own loop and never touches your Claude Code setup. The pod serves the OpenAI
API, so other agents (OpenCode, Qwen Code, Codex, ...) can use it too.

## Install

```bash
uv tool install --editable ~/Projects/grind     # puts `grind` on PATH
```

Config: `~/.config/grind/config.toml`. Sessions: `~/.local/share/grind/sessions`. Each session also has an event
log, `<id>.log`: model calls, retries, errors and compactions (with the reason when one fails).

## Goal mode

Run `grind "<goal>"`, or `/goal <goal>` inside the prompt. The model works in a loop and only stops when it calls
`goal_done` with a summary of what it did and how it checked it. If it stops early, grind tells it to continue,
and hands control back to you after 3 stalls in a row.

- **Ctrl-C** pauses. Type new instructions to redirect, press Enter to resume, or `/stop` to end the goal.
- `grind -r` resumes the latest session in this directory; `/continue` resumes its goal.
- When the prompt nears what the server will accept, grind has the model write a handoff summary and carries on
  from it.

## Approvals

| mode | edits in cwd | edits outside cwd | shell / fetch |
|---|---|---|---|
| `ask` | ask | ask | ask |
| `edits` (default) | run | ask | ask |
| `auto` (`-y`) | run | run | run |

At a prompt, `a` switches to `auto`; anything else you type denies the call and goes to the model as feedback.

## Models

Each profile in `config.toml` is one endpoint: `provider = "openai"` for any OpenAI-compatible server,
`provider = "anthropic"` for the Anthropic API. Built in:

- `qwen`, `heretic`, `qwen4`: the RunPod presets
- `claude`: Claude Opus 5.5 (needs `ANTHROPIC_API_KEY`)

Add your own:

```toml
default_model = "qwen"
env_files = ["~/Desktop/.env"]     # KEY=VALUE files loaded at startup

[models.gpt]
provider = "openai"
base_url = "https://api.openai.com/v1"
model = "gpt-5.5"
api_key_env = "OPENAI_API_KEY"
effort_style = "openai"
effort = "medium"
context_window = 400000

[models.local]
provider = "openai"
base_url = "http://localhost:11434/v1"   # Ollama, LM Studio, llama.cpp, ...
model = "qwen3:8b"
context_window = 32768
```

Other fields: `api_key`, `max_tokens`, `temperature`, `top_p`, `extra_body`, `preserve_reasoning` and
`reasoning_field`. Switch models mid-session with `/model <name>`.

## MCP servers

grind can use tools from [MCP](https://modelcontextprotocol.io) servers. Add one table per server to `config.toml`:

```toml
[mcp.files]                          # a local server, started as a child process
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "~/Projects"]
env = { TOKEN = "$MY_TOKEN" }        # optional; $NAME is read from the environment or an env_files entry

[mcp.deepwiki]                       # a remote server
url = "https://mcp.deepwiki.com/mcp"
headers = { Authorization = "Bearer $SOME_TOKEN" }   # optional
tools = ["ask_wiki_question"]        # optional: offer only these tools to the model
```

`grind mcp` starts every server and lists its tools; `/mcp` does the same inside the prompt. The model sees them
as `mcp__<server>__<tool>`. Every MCP call asks for approval unless the mode is `auto`.

- Tool definitions are sent with every request. `grind mcp` shows how many tokens each server adds; with a 64K
  model, use `tools = [...]` to keep only what you need.
- Works with servers on the current protocol (2026-07-28) and with older ones that need the `initialize` handshake,
  over stdio and Streamable HTTP.
- Not supported: OAuth sign-in (only the headers you set are sent), resources, prompts, and the old HTTP+SSE transport.
- A local server's stderr goes to `~/.local/share/grind/mcp/<name>.log`.

## RunPod

```bash
grind pod presets               # list models
grind pod up [-m heretic-9b]    # start one and make it the default model
grind pod status                # balance, cost, idle timer
grind pod logs                  # server log
grind pod down                  # delete it now (the server log is saved to ~/.local/share/grind/pod-logs)
```

| preset | model | notes |
|---|---|---|
| `qwen3.8-27b` (default) | [Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | best at code; vLLM, ~15 min to ready |
| `heretic-9b` | [DeepSeek-V4-Pro-Qwen3.5-9B-heretic](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic) | faster, weaker at code, refusals removed |
| `qwen4-35b-abliterated` | [Qwen4-35B-A3B-abliterated GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | llama.cpp, ~4 min to ready, ~130 tok/s, refusals removed |

`up` picks the cheapest 48 GB GPU in stock (~$0.35–0.80/hr) and gives the server a random API key. A watchdog in
the pod deletes it after 30 min idle (`--idle`) or 3 h total (`--max-hours`), and if the server crashes or never
starts. Your RunPod key stays on your machine. There's no network volume, so a deleted pod costs nothing, but
weights are re-downloaded on each `up`.

The RunPod key comes from `RUNPOD_API_KEY`. Community-cloud pods run on third-party hosts, so don't send secrets
through them.

To add a preset:

```toml
[pod.presets.my-model]
hf_model = "org/model"
served_name = "my-model"
gpus = ["NVIDIA A40", "NVIDIA L40S"]
profile = "my-model"
tool_parser = "hermes"

[models.my-model]
provider = "openai"
model = "my-model"
context_window = 32768
```

For a GGUF model, set `engine = "llama.cpp"` and `hf_files`; see the `qwen4-35b-abliterated` preset in `config.py`.

## Layout

```
src/grind/
  agent.py      loop, goal mode, approvals, compaction, sessions
  providers.py  OpenAI-compatible and Anthropic adapters
  tools.py      bash, read/write/edit, glob, grep, fetch_url, update_plan, ask_user, goal_done
  ui.py         terminal rendering and input
  app.py        CLI and REPL
  mcp.py        MCP client: stdio and HTTP servers, their tools
  pod.py        RunPod lifecycle
  watchdog.py   runs in the pod: status/logs endpoint and self-delete
```

`uv run pytest` runs the offline tests.
