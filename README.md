# grind

[![tests](https://github.com/mkebiclioglu/grind/actions/workflows/tests.yml/badge.svg)](https://github.com/mkebiclioglu/grind/actions/workflows/tests.yml)

grind is a terminal coding agent for Anthropic and OpenAI-compatible models. Ask a question, give it a task to work through, or resume a session in the same directory. It can read and edit files, run shell commands and call MCP tools.

## Try it in a repository

Install with [uv](https://docs.astral.sh/uv/), Git and Python 3.11 or later.

```bash
uv tool install git+https://github.com/mkebiclioglu/grind.git
grind --version
grind models
```

Choose a configured model before starting. The built-in `claude` profile reads `ANTHROPIC_API_KEY` from your environment. If you already have that key set, run the following command from a repository with a README.

```bash
grind -m claude --approval ask -p "Read README.md and summarize how to run the tests."
```

You should get one answer and return to your shell. This sends the prompt and any retrieved content to the selected model provider. For a local endpoint, use the [configuration example](#use-a-local-model) below. RunPod is optional.

## Use a local model

Create `~/.config/grind/config.toml` and add a profile for an existing OpenAI-compatible server. Replace the model name and context size with the ones your server supports.

```toml
default_model = "local"
approval = "ask"

[models.local]
provider = "openai"
base_url = "http://localhost:11434/v1"
model = "qwen3:8b"
context_window = 32768
```

Run `grind models` to check the profile, then `grind -m local` to open a session. If the connection fails, check that the server is running and the profile uses its exact model ID. For file edits and shell commands, choose a model and endpoint that support tool calls.

| Task | Command |
| --- | --- |
| Ask one question | `grind -p "What does this project do?"` |
| Start an interactive session | `grind` |
| Work toward a goal | `grind --approval ask --max-steps 10 "Fix the failing test and run it again"` |
| Resume the most recent session here | `grind -r` |
| List previous sessions | `grind sessions` |
| Change models inside a session | `/model local` |

## Goal mode

A positional prompt starts a goal. Inside a session, use `/goal` followed by the task. The model can call tools until it reports completion with `goal_done`. Review its summary and test output yourself. If the model repeatedly stops without finishing, grind pauses for input.

- Press Ctrl-C to pause, then type a correction, press Enter to resume or use `/stop`.
- After `grind -r`, use `/continue` to resume the goal.
- Set `--max-steps` to pause after a fixed number of model calls. The default is unlimited. Add `-x` to exit after the goal finishes; the exit status is 1 if it stopped without finishing.
- When the context fills, grind asks the model for a handoff summary. Sessions and event logs live in `~/.local/share/grind/sessions`.

## Reading a session

Replies are rendered as markdown while they stream. The model's reasoning is indented and dimmed above the reply; `/thinking` or `--hide-thinking` collapses it to one line. A status line at the bottom shows what grind is waiting on and for how long. Each tool call is one block: the command or a diff of the edit, then the end of its output. The line under the prompt shows the model, effort, approval mode and how full the context is.

Piped output (`grind -p "..." > answer.md`) is plain text. To turn rendering off in the terminal as well, or change the code colors:

```toml
[ui]
markdown = false
code_theme = "ansi_light"   # any Pygments theme
```

## Approvals

| Mode | Edits inside working directory | Edits elsewhere | Shell, web fetch and MCP calls |
| --- | --- | --- | --- |
| `ask` | Ask | Ask | Ask |
| `edits` (default) | Allow | Ask | Ask |
| `auto` (`-y`) | Allow | Allow | Allow |

File reads can run without a prompt. At an approval prompt, `a` switches the session to automatic approval. Use `--approval ask` when reviewing a new workflow.

## More model profiles

Use `provider = "anthropic"` for Anthropic or `provider = "openai"` for an OpenAI-compatible API. Use `api_key_env` to name an environment variable. grind also reads `~/.config/grind/.env` by default. Keep credentials outside your repository.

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

Run `grind mcp` to start the configured servers and list their tools. Use `/mcp` inside a session. The model sees them
as `mcp__<server>__<tool>`. Every MCP call asks for approval unless the mode is `auto`.

- Tool definitions are sent with every request. `grind mcp` shows how many tokens each server adds; with a 64K
  model, use `tools = [...]` to keep only what you need.
- Works with servers on the current protocol (2026-07-28) and with older ones that need the `initialize` handshake,
  over stdio and Streamable HTTP.
- Not supported: OAuth sign-in (only the headers you set are sent), resources, prompts, and the old HTTP+SSE transport.
- A local server's stderr goes to `~/.local/share/grind/mcp/<name>.log`.

## Optional RunPod server

`grind pod up` rents a GPU, starts a model server and makes it the default profile while the pod is active. It requires `RUNPOD_API_KEY` and incurs charges. Check the available presets and pricing before starting a pod.

```bash
grind pod presets
grind pod up
grind pod status
grind pod logs
grind pod down
```

Weights are downloaded on every start (about 4 minutes for the 37 GB GGUF presets on a good day). Some RunPod datacenters are far slower; `grind pod status` shows where a pod landed, and `grind pod up --datacenter EU-SE-1` places the next one somewhere else.

Run `grind pod down` when finished and verify the pod is gone in RunPod. Closing the terminal alone can leave it running. The watchdog defaults to 30 minutes idle or three hours total. Use `--idle` and `--max-hours` on startup to change those limits. Avoid sending secrets to third-party hosts.

| Preset (`grind pod up -m`) | Model | Server | Profile |
| --- | --- | --- | --- |
| `qwen3.8-27b` (default) | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | vLLM | `qwen` |
| `heretic-9b` | [xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic) | vLLM | `heretic` |
| `qwen4-35b-abliterated` | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF), Q4_K_M | llama.cpp | `qwen4` |
| `qwen4-35b-unbound` | [nokeepai/Qwen4-35B-A3B-Unbound-GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) v1.4, Q4_K_M | llama.cpp | `unbound` |

The last three are uncensored builds: they answer requests the original models refuse, so read what they propose before approving it.

### Pinned versions

Each preset names the exact commit of the model repository it serves (`hf_revision`) and a fixed build of the server image, so a pod started next month runs the same weights and server as the one that was tested. `grind pod presets` lists the pins. `grind pod presets --check` asks Hugging Face whether the files a preset serves have changed since its pin.

```bash
grind pod up -m qwen4-35b-unbound --revision main   # try what upstream serves now, once
```

To move a pin for good, or to add a model, override the preset in `config.toml`. A preset of your own needs `hf_model`, `served_name`, `gpus` and `profile`, plus `hf_files` and `engine = "llama.cpp"` for a GGUF; everything else falls back to the shared `[pod]` settings.

```toml
[pod.presets.qwen4-35b-unbound]
hf_revision = "5602bf05badf05ff423cefbda65ce652deeab713"
```

`grind pod logs --all` prints the server log from startup, and `grind pod down` saves it under `~/.local/share/grind/pod-logs`.

See [config.py](src/grind/config.py) for the built-in profiles, model options and GPU presets. The [pod manager](src/grind/pod.py) handles startup and teardown.

## Development

```bash
git clone https://github.com/mkebiclioglu/grind.git
cd grind
uv run pytest
```

The tests run offline. Start with [app.py](src/grind/app.py) for CLI arguments, [agent.py](src/grind/agent.py) for the goal loop and approvals, and [tools.py](src/grind/tools.py) for file and shell operations.
