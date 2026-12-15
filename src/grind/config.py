"""Config lives in ~/.config/grind/config.toml (override with GRIND_HOME). grind only reads that file;
what `grind pod up` learns about a running pod is kept in pod.json next to it and layered on top.

A *profile* is one model endpoint. Any OpenAI-compatible server (vLLM,
OpenAI, OpenRouter, Ollama, Gemini, Groq, ...) uses provider = "openai";
Anthropic's API uses provider = "anthropic".
"""

import copy
import json
import os
import tomllib
from pathlib import Path

HOME = Path(os.environ.get("GRIND_HOME", "~/.config/grind")).expanduser()
CONFIG_PATH = HOME / "config.toml"
POD_STATE = HOME / "pod.json"
DATA = Path(os.environ.get("GRIND_DATA", "~/.local/share/grind")).expanduser()
SESSIONS = DATA / "sessions"

# Qwen4-35B-A3B as a GGUF served by llama.cpp. Shard 2 of these files is a per-layer embedding table that is only
# read sparsely; the model cards keep it out of VRAM. Shard 1 (~23 GB at Q4_K_M) plus a 64K context needs ~37 GB.
_QWEN4_GGUF = {
    "engine": "llama.cpp",
    "image": "ghcr.io/ggml-org/llama.cpp:server-cuda-b13258",
    "gpus": ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40"],
    "cuda_versions": [],
    "min_cuda": "12.8",  # the image is built on CUDA 12.8
    "disk_gb": 60,
    "extra_args": ["-ngl", "all", "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                   "-ot", "per_layer_token_embd=CPU"],
    "pre_serve": [],
}

DEFAULTS = {
    "default_model": "qwen",
    "approval": "edits",  # ask | edits | auto
    "env_files": [str(HOME / ".env")],
    "ui": {"markdown": True, "code_theme": "ansi_dark"},  # render replies as markdown; any Pygments theme
    "mcp": {},  # MCP servers, one table each; see mcp.py
    "models": {
        "qwen": {
            "provider": "openai",
            "base_url": "",  # filled in by `grind pod up`
            "model": "qwen3.8-27b",
            "api_key_env": "GRIND_POD_KEY",
            "context_window": 65536,
            "max_tokens": 16384,
            "temperature": 1.0,
            "top_p": 0.95,
            "extra_body": {"top_k": 20},
            "effort_style": "qwen",
            "effort": "medium",
            "preserve_reasoning": True,
        },
        "heretic": {
            "provider": "openai",
            "base_url": "",  # filled in by `grind pod up -m heretic-9b`
            "model": "heretic-9b",
            "context_window": 65536,
            "max_tokens": 16384,
            "temperature": 0.6,
            "top_p": 0.95,
            "extra_body": {"top_k": 20},
            "preserve_reasoning": True,
        },
        "qwen4": {
            "provider": "openai",
            "base_url": "",  # filled in by `grind pod up -m qwen4-35b-abliterated`
            "model": "qwen4-35b-abliterated",
            "context_window": 65536,
            "max_tokens": 16384,
            "effort_style": "qwen4",
            "effort": "high",
            "efforts": ["xhigh", "high", "low", "off"],  # all the chat template accepts
            "preserve_reasoning": True,
            "reasoning_field": "reasoning_content",  # llama.cpp's name for it
        },
        "unbound": {
            "provider": "openai",
            "base_url": "",  # filled in by `grind pod up -m qwen4-35b-unbound`
            "model": "qwen4-35b-unbound",
            "context_window": 65536,
            "max_tokens": 16384,
            "temperature": 0.7,  # the model card's sampling settings
            "top_p": 0.95,
            "extra_body": {"top_k": 20, "repeat_penalty": 1.0},
            "effort_style": "qwen4",
            "effort": "high",
            "efforts": ["xhigh", "high", "low", "off"],
            "preserve_reasoning": True,
            "reasoning_field": "reasoning_content",
        },
        "claude": {
            "provider": "anthropic",
            "model": "claude-opus-5-5",
            "effort": "high",
            "api_key_env": "ANTHROPIC_API_KEY",
            "context_window": 200000,
            "max_tokens": 64000,
        },
    },
    # Settings shared by every pod; each preset below can override any of them.
    "pod": {
        "default_preset": "qwen3.8-27b",
        "image": "vllm/vllm-openai:v0.32.0-cu129",
        "cuda_versions": ["12.9", "13.0"],
        "cloud": ["COMMUNITY", "SECURE"],
        "disk_gb": 70,
        "max_model_len": 65536,
        "idle_minutes": 30,
        "max_hours": 3,
        "mtp": True,
        "tool_parser": "qwen3_coder",
        "reasoning_parser": "qwen3",
        "extra_args": ["--language-model-only", "--gpu-memory-utilization", "0.92", "--max-num-seqs", "16"],
        # Shell lines run before `vllm serve`. The cu129 image ships a torchcodec built for CUDA 13
        # that crashes vLLM at import; it's only needed for video input, so drop it.
        "pre_serve": ["pip uninstall -y -q torchcodec >/dev/null 2>&1 || true"],
        # Every preset pins what it serves: `hf_revision` is a commit of the model repo, and the images above and
        # below are fixed builds, so a pod started next month runs what was tested, not whatever was pushed since.
        # `grind pod presets --check` shows which pins upstream has moved past.
        "presets": {
            "qwen3.8-27b": {
                "hf_model": "Qwen/Qwen3.8-27B-FP8",
                "hf_revision": "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
                "served_name": "qwen3.8-27b",
                "gpus": ["NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40"],
                "profile": "qwen",
            },
            "heretic-9b": {
                "hf_model": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
                "hf_revision": "fbccdc6adf70a1981e8f40e91a8370e428e4f998",
                "served_name": "heretic-9b",
                "gpus": ["NVIDIA A40", "NVIDIA RTX PRO 4500 Blackwell", "NVIDIA GeForce RTX 5090",
                         "NVIDIA RTX A6000", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40S", "NVIDIA L40"],
                "disk_gb": 50,
                "profile": "heretic",
            },
            "qwen4-35b-abliterated": {
                **_QWEN4_GGUF,
                "hf_model": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                "hf_revision": "4d8ae58fb4b3d26bba0f1e28ba948d7f6b3f8ff3",
                "hf_files": ["UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf",
                             "UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf"],
                "served_name": "qwen4-35b-abliterated",
                "profile": "qwen4",
            },
            "qwen4-35b-unbound": {
                **_QWEN4_GGUF,
                "hf_model": "nokeepai/Qwen4-35B-A3B-Unbound-GGUF",
                "hf_revision": "74e548b96fc84abbbfeedec9e169d47c23498d01",  # the repo's v1.4 tag
                "hf_files": ["Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf",
                             "Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf"],
                "served_name": "qwen4-35b-unbound",
                "profile": "unbound",
            },
        },
    },
}


def pod_settings(cfg, preset=None):
    """Shared pod settings merged with one preset. Returns (name, settings)."""
    pod = cfg["pod"]
    name = preset or pod.get("default_preset")
    presets = pod.get("presets", {})
    if name not in presets:
        raise KeyError(f"no pod preset {name!r}; have: {', '.join(presets)}")
    shared = {k: v for k, v in pod.items() if k not in ("presets", "default_preset")}
    return name, {**shared, **presets[name]}


def _merge(base, over):
    """Deep-merge `over` onto a copy of `base`: tables merge key by key, everything else is replaced."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def pod_state():
    """What `grind pod up` recorded about the pod it started, or None."""
    return json.loads(POD_STATE.read_text()) if POD_STATE.exists() else None


def load():
    cfg = _merge(DEFAULTS, load_user())
    pod = pod_state()
    if pod:  # while a pod is up, its profile points at it and is the default model
        cfg = _merge(cfg, {"default_model": pod["profile"], "models": {pod["profile"]: pod.get("model", {})}})
    for f in cfg.get("env_files", []):
        load_env_file(Path(f).expanduser())
    return cfg


def load_user():
    return tomllib.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}


def write_private(path, text):
    """Write a file only the user can read (keys, transcripts); never world-readable, even briefly."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)  # the mode above only applies to a new file; a leftover .tmp keeps its own
    with os.fdopen(fd, "w") as f:
        f.write(text)
    tmp.replace(path)


def append_private(path, text):
    """Append to a file only the user can read."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as f:
        f.write(text)


def load_env_file(path):
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def api_key(profile):
    if profile.get("api_key"):
        return profile["api_key"]
    env = profile.get("api_key_env")
    return os.environ.get(env, "") if env else ""
