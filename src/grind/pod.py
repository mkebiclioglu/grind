"""`grind pod up|down|status|logs`: a model server on a RunPod GPU.

The pod runs a stock server image (vLLM, or llama.cpp for GGUF models) with a
tiny watchdog (watchdog.py) that deletes the pod when idle, crashed, or past a
hard runtime cap. No network volume is used, so a deleted pod costs nothing;
the trade-off is that each `up` re-downloads the weights (a few minutes on
RunPod's network).
"""

import base64
import json
import os
import secrets
import shlex
import sys
import time
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import PurePosixPath

import httpx
from rich.console import Console
from rich.markup import escape

from . import config

REST = "https://api.runpod.io/v2"
console = Console()
_state = config.pod_state


def _key():
    for name in ("RUNPOD_API_KEY", "RUN_POD_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    sys.exit("No RunPod key: set RUNPOD_API_KEY (or list an env file under env_files in config.toml).")


def _client():
    return httpx.Client(headers={"Authorization": f"Bearer {_key()}"}, timeout=30)


def _save_state(s):
    """Record the pod, or with None forget it; its profile then has no base_url and fails fast."""
    if s is None:
        config.POD_STATE.unlink(missing_ok=True)
        return
    config.write_private(config.POD_STATE, json.dumps(s, indent=2))


def _problem(r):
    """The human-readable part of a RunPod error response."""
    try:
        d = r.json()
        return " ".join([d.get("detail") or d.get("title") or "", *d.get("errors", [])]).strip() or r.text[:200]
    except (ValueError, AttributeError):
        return r.text[:200]


def _gone(r):
    """Whether a GET of a pod says it no longer exists. Anything else (an API hiccup) must not make grind
    forget a pod that may still be running."""
    return r.status_code == 404 or (r.status_code == 200 and r.json().get("status") == "TERMINATED")


def balance():
    with _client() as c:
        r = c.get(f"{REST}/billing/balance")
    if r.status_code != 200:
        sys.exit(f"RunPod refused the request: HTTP {r.status_code} {_problem(r)}")
    return r.json()["balanceAmount"]


def _serve_command(p):
    if p.get("engine", "vllm") == "llama.cpp":
        args = [
            "/app/llama-server", "-m", "/models/" + PurePosixPath(p["hf_files"][0]).name,
            "--host", "0.0.0.0", "--port", "8000",
            "--alias", p["served_name"],
            "-c", str(p["max_model_len"]),
            "--metrics",
            *p.get("extra_args", []),
        ]
        if p.get("mtp"):
            args += ["--spec-type", "draft-mtp"]
        return args
    args = [
        "vllm", "serve", p["hf_model"],
        "--host", "0.0.0.0", "--port", "8000",
        "--served-model-name", p["served_name"],
        "--max-model-len", str(p["max_model_len"]),
        *p.get("extra_args", []),
    ]
    if p.get("hf_revision"):  # weights and tokenizer are pinned separately
        args += ["--revision", p["hf_revision"], "--tokenizer-revision", p["hf_revision"]]
    if p.get("tool_parser"):
        args += ["--enable-auto-tool-choice", "--tool-call-parser", p["tool_parser"]]
    if p.get("reasoning_parser"):
        args += ["--reasoning-parser", p["reasoning_parser"]]
    if p.get("mtp"):
        args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3})]
    return args


def _download(p):
    """Shell lines that fetch `hf_files` into /models (vLLM downloads its own weights; llama.cpp is given files)."""
    files = p.get("hf_files") or []
    if not files:
        return ""
    lines = [
        "mkdir -p /models",
        # A connection that stalls (under 1 MB/s for a minute) is dropped, and every new attempt resumes the file
        # where the last one stopped, which curl's own --retry does not promise.
        "fetch() {",
        "  local n=0",
        '  until curl -fL -C - --speed-limit 1000000 --speed-time 60 -sS -o "$1" "$2" >> /tmp/vllm.log 2>&1; do',
        "    n=$((n+1)); [ $n -ge 20 ] && return 1",
        '    echo "[grind] download of $(basename "$1") interrupted; resuming (attempt $((n+1)))" >> /tmp/vllm.log',
        "    sleep 3",
        "  done",
        "}",
        # bytes written, not disk blocks allocated: the block count lags behind and can even shrink mid-download
        '( while sleep 20; do echo "[grind] downloaded $( (du -sh --apparent-size /models 2>/dev/null || du -sh /models) '
        '| cut -f1)"; done ) >> /tmp/vllm.log &',
        "progress=$!; pids=",
    ]
    for f in files:
        url = f"https://huggingface.co/{p['hf_model']}/resolve/{p.get('hf_revision') or 'main'}/{f}"
        out = "/models/" + PurePosixPath(f).name
        lines.append(f"fetch {shlex.quote(out)} {shlex.quote(url)} & pids=\"$pids $!\"")
    lines += ["for pid in $pids; do wait $pid || download_ok=0; done", "kill $progress; wait $progress 2>/dev/null"]
    return "".join(f"{line}\n" for line in lines)


def _start_script(p, key_env="GRIND_VLLM_KEY"):
    serve = " ".join(shlex.quote(a) for a in _serve_command(p)) + f' --api-key "${key_env}"'
    return (
        "rm -f /tmp/vllm.exited /tmp/grind.quit\n"
        # the watchdog is plain python; the llama.cpp image ships without one
        "command -v python3 >/dev/null || (apt-get update -qq && apt-get install -y -qq python3 >/dev/null 2>&1)\n"
        'echo "$GRIND_WATCHDOG_B64" | base64 -d > /tmp/grind_watchdog.py\n'
        "python3 /tmp/grind_watchdog.py &\n"
        + "".join(f"{line}\n" for line in p.get("pre_serve", []))
        + "download_ok=1\n"
        + _download(p)
        + 'if [ "$download_ok" = 1 ]; then\n'
        f"  {serve} >> /tmp/vllm.log 2>&1 &\n"
        "  server=$!\n"
        "else\n"  # without this the server would start on a partial file and die with an unrelated error
        '  echo "[grind] weight download failed (see the curl error above); not starting the server" >> /tmp/vllm.log\n'
        "  touch /tmp/vllm.exited; server=\n"
        "fi\n"
        # Stay up after the server dies so its log can be read, and leave when the watchdog says so: the pod is
        # created with restarts.terminateOnExit, so this script returning is what deletes the pod.
        "until [ -e /tmp/grind.quit ]; do\n"
        '  if [ -n "$server" ] && ! kill -0 "$server" 2>/dev/null; then\n'
        '    wait "$server"; echo "[grind] server exited with code $?" >> /tmp/vllm.log\n'
        "    touch /tmp/vllm.exited; server=\n"  # how the watchdog knows the server is gone
        "  fi\n"
        "  sleep 5\n"
        "done\n"
    )


def _files(repo, rev):
    """{path: content hash} for the files of a model repo at a revision, or None when Hugging Face can't be asked."""
    url, found = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true", {}
    try:
        while url:
            r = httpx.get(url, timeout=20, follow_redirects=True)
            if r.status_code != 200:
                return None
            found.update({f["path"]: (f.get("lfs") or {}).get("oid") or f.get("oid") for f in r.json() if f.get("type") == "file"})
            url = (r.links.get("next") or {}).get("url")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return found


def _drift(p):
    """Files this preset serves that differ between its pinned revision and upstream main; None if unknown.
    Compares content, not commits: model repos get README commits daily, and a release tag is not on main."""
    pinned, head = _files(p["hf_model"], p["hf_revision"]), _files(p["hf_model"], "main")
    if pinned is None or head is None:
        return None
    docs = (".md", ".gitattributes", "LICENSE", "NOTICE", ".png", ".jpg", ".svg")
    served = p.get("hf_files") or sorted(f for f in {*pinned, *head} if not f.endswith(docs))  # vLLM reads the repo
    return [f for f in served if pinned.get(f) != head.get(f)]


def presets(check=False):
    cfg = config.load()
    default = cfg["pod"].get("default_preset")
    for name in cfg["pod"].get("presets", {}):
        _, p = config.pod_settings(cfg, name)
        rev = p.get("hf_revision")
        mark = "*" if name == default else " "
        console.print(f"{mark} [bold]{name}[/]  → profile [bold]{p.get('profile')}[/]", highlight=False)
        console.print(f"    {p.get('hf_model')} @ {rev[:10] if rev else '[yellow]main (not pinned)[/]'}"
                      + (f"  ({PurePosixPath(p['hf_files'][0]).parent})" if p.get("hf_files") else ""), highlight=False)
        console.print(f"    [dim]{p.get('engine', 'vllm')} · {escape(str(p.get('image')))}[/]", highlight=False)
        if check and p.get("hf_model") and rev:
            changed = _drift(p)
            if changed is None:
                console.print("    [yellow]could not compare with Hugging Face[/]")
            elif not changed:
                console.print("    [green]upstream main serves the same files[/]")
            else:
                console.print(f"    [yellow]upstream main has changed {len(changed)} of its files[/] "
                              f"(e.g. {escape(changed[0])})", highlight=False, soft_wrap=True)
                console.print(f"    [dim]try it: grind pod up -m {name} --revision main[/]", highlight=False, soft_wrap=True)
    if not check:
        console.print("[dim]* default. `grind pod presets --check` compares each pin with what upstream serves now.[/]")


REQUIRED = ("image", "hf_model", "served_name", "profile", "gpus", "cloud", "disk_gb", "max_model_len",
            "idle_minutes", "max_hours")


def _check_preset(name, p):
    """Refuse a preset that can't work before a pod is rented for it: a key missing after the pod exists would
    leave it running with nothing recorded locally."""
    missing = [k for k in REQUIRED if p.get(k) in (None, "", [])]
    if p.get("engine", "vllm") == "llama.cpp" and not p.get("hf_files"):
        missing.append("hf_files")
    if p.get("engine", "vllm") not in ("vllm", "llama.cpp"):
        sys.exit(f"Preset {name!r}: engine must be \"vllm\" or \"llama.cpp\", not {p['engine']!r}.")
    if not p.get("min_cuda") and not p.get("cuda_versions"):
        missing.append("cuda_versions (or min_cuda)")
    if missing:
        sys.exit(f"Preset {name!r} is missing: {', '.join(missing)}. See the built-in presets in config.py.")


def _candidates(c, p, gpus):
    """(price per hour, cloud, gpu) for each listed GPU type RunPod says has stock right now, cheapest first."""
    cuda = {"minCudaVersion": p["min_cuda"]} if p.get("min_cuda") else {"cudaVersions": ",".join(p["cuda_versions"])}
    found = []
    for cloud in p["cloud"]:
        r = c.get(f"{REST}/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD", "cloud": cloud, **cuda})
        if r.status_code != 200:
            sys.exit(f"RunPod refused the GPU catalog request: HTTP {r.status_code} {_problem(r)}")
        wanted = set(p.get("data_centers") or [])
        for g in r.json()["gpus"]:
            here = {d["id"]: d.get("availability", "NONE") for d in g.get("dataCenters") or []}
            stocked = any(here.get(d, "NONE") != "NONE" for d in wanted) if wanted else g.get("availability", "NONE") != "NONE"
            if g["id"] in gpus and stocked:
                found.append((g["price"][cloud.lower()], cloud, g["id"]))
    return sorted(found)


def _create(c, body, p, gpus):
    """Place the pod on the cheapest listed GPU that has capacity. v2 places exactly one GPU type per request
    and reports "no capacity" as a plain 400, so ask the catalog what is in stock and walk that."""
    cuda = {"minCudaVersion": p["min_cuda"]} if p.get("min_cuda") else {"allowedCudaVersions": p["cuda_versions"]}
    reasons = []
    for attempt in range(4):  # RunPod stock flickers; a retry seconds later often succeeds
        for price, cloud, gpu in _candidates(c, p, gpus):
            r = c.post(f"{REST}/pods", json={**body, "cloud": cloud, "gpu": {"id": gpu, "count": 1, **cuda}})
            if r.status_code == 201:
                return r.json()
            if r.status_code != 400:  # auth, quota, validation: trying other GPUs won't help
                sys.exit(f"RunPod refused the pod: HTTP {r.status_code} {_problem(r)}")
            reasons.append(f"{gpu} ({cloud}): {_problem(r)}")
        if attempt < 3:
            console.print(f"[dim]No GPU free from {', '.join(gpus)}; retrying ({attempt + 1}/3)...[/]")
            time.sleep(15)
    for line in dict.fromkeys(reasons):
        console.print(f"[dim]{escape(line)}[/]")
    sys.exit("No matching GPU available right now. Try again later, or pass --gpu"
             + (" or another --datacenter." if p.get("data_centers") else "."))


def up(preset=None, idle=None, max_hours=None, gpu=None, mtp=None, wait=True, revision=None, datacenters=None):
    cfg = config.load()
    try:
        preset, p = config.pod_settings(cfg, preset)
    except KeyError as e:
        sys.exit(e.args[0])
    if revision:
        p["hf_revision"] = revision
    if datacenters:
        p["data_centers"] = datacenters
    if idle is not None:
        p["idle_minutes"] = idle
    if max_hours is not None:
        p["max_hours"] = max_hours
    if mtp is not None:
        p["mtp"] = mtp
    _check_preset(preset, p)
    gpus = [gpu] if gpu else p["gpus"]

    st = _state()
    if st:
        with _client() as c:
            r = c.get(f"{REST}/pods/{st['id']}")
        if not _gone(r):
            what = r.json().get("status", "?") if r.status_code == 200 else f"RunPod returned HTTP {r.status_code}"
            console.print(f"Pod {st['id']} ({st.get('preset', '?')}) still exists ({what}). "
                          "`grind pod down` first; one pod at a time keeps the bill small.")
            return
        _save_state(None)

    console.print(f"RunPod balance: [bold]${balance():.2f}[/]")
    vkey = secrets.token_urlsafe(32)
    watchdog = resources.files("grind").joinpath("watchdog.py").read_bytes()
    stop_at = datetime.now(timezone.utc) + timedelta(hours=float(p["max_hours"]), minutes=15)
    body = {
        "name": f"grind-{preset}",
        "image": p["image"],
        "entrypoint": ["bash", "-c"],
        "cmd": [_start_script(p)],
        "disk": p["disk_gb"],
        "ports": ["8000/http", "8001/http"],
        "env": {
            "GRIND_VLLM_KEY": vkey,
            "GRIND_WATCHDOG_B64": base64.b64encode(watchdog).decode(),
            "GRIND_IDLE_MIN": str(p["idle_minutes"]),
            "GRIND_MAX_HOURS": str(p["max_hours"]),
        },
        # Two nets under the watchdog: the pod is deleted when its start script returns, and RunPod itself
        # stops it shortly after the runtime cap even if nothing inside the pod works.
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if p.get("data_centers"):  # download speed differs a lot between datacenters; this is how to avoid a slow one
        body["dataCenterIds"] = list(p["data_centers"])
    with _client() as c:
        pod = _create(c, body, p, gpus)

    gpu_name = (pod.get("gpu") or {}).get("id") or "?"
    st = {
        "id": pod["id"],
        "preset": preset,
        "revision": p.get("hf_revision") or "main",
        "profile": p["profile"],
        "key": vkey,
        "created": time.time(),
        "gpu": gpu_name,
        "datacenter": pod.get("dataCenterId"),
        "cost_per_hr": pod.get("cost"),
        "url": f"https://{pod['id']}-8000.proxy.runpod.net/v1",
        "watchdog": f"https://{pod['id']}-8001.proxy.runpod.net",
    }
    # config.load() lays these over the profile for as long as this state file exists
    st["model"] = {"base_url": st["url"], "api_key": vkey, "model": p["served_name"], "context_window": p["max_model_len"]}
    _save_state(st)
    rev = p.get("hf_revision")
    console.print(f"[bold]{preset}[/] ({p['hf_model']} @ {rev[:10] if rev else 'main, not pinned'})", highlight=False)
    console.print(f"Pod [bold]{pod['id']}[/] on {gpu_name}{' in ' + pod['dataCenterId'] if pod.get('dataCenterId') else ''} "
                  f"at ${pod.get('cost')}/hr "
                  f"(auto-deletes after {p['idle_minutes']} min idle or {p['max_hours']}h).")
    console.print(f"Profile [bold]{p['profile']}[/] (the default model while the pod is up) points at {st['url']}")
    if wait:
        wait_ready(st)


def _watchdog_status(st, timeout=10):
    try:
        r = httpx.get(st["watchdog"] + "/status", headers={"Authorization": f"Bearer {st['key']}"}, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except (httpx.HTTPError, ValueError):
        pass
    return None


def wait_ready(st=None, timeout_min=45):
    st = st or _state()
    if not st:
        sys.exit("No pod. Run `grind pod up`.")
    console.print("Waiting for the model server (image pull, weight download, load). Ctrl-C stops waiting; the pod keeps going.")
    t0 = time.time()
    last = None
    try:
        while time.time() - t0 < timeout_min * 60:
            s = _watchdog_status(st)
            el = int(time.time() - t0)
            if s is None:
                line = "container starting (pulling image)..."
            elif s["phase"] == "ready":
                console.print(f"[green]Ready[/] after {el//60}m{el%60:02d}s. Run `grind` (profile {st.get('profile', 'qwen')}).")
                return True
            elif s["phase"] == "crashed":
                console.print("[red]The model server crashed.[/] Last log lines:")
                for l in s.get("last_log", []):
                    console.print("  " + l, markup=False)
                console.print("See `grind pod logs`. The watchdog deletes the pod in 10 min; `grind pod down` deletes it now.")
                return False
            else:
                line = (s.get("last_log") or ["starting..."])[-1][:150]
            if line != last:
                console.print(f"[dim]{el//60:>2}m{el%60:02d}s[/] {escape(line)}", highlight=False)
                last = line
            time.sleep(10)
    except KeyboardInterrupt:
        console.print("Stopped waiting. `grind pod status` to check again.")
        return False
    console.print("[yellow]Still not ready.[/] Check `grind pod logs`.")
    return False


def status():
    st = _state()
    console.print(f"Balance ${balance():.2f}")
    if not st:
        console.print("No grind pod.")
        return
    with _client() as c:
        r = c.get(f"{REST}/pods/{st['id']}")
    if _gone(r):
        console.print(f"Pod {st['id']} is gone (watchdog or manual delete).")
        _save_state(None)
        return
    if r.status_code != 200:
        console.print(f"[red]Could not check pod {st['id']}[/]: RunPod returned HTTP {r.status_code}. It may still be running.")
        return
    pod = r.json()
    up_min = (time.time() - st["created"]) / 60
    rev = f" @ {st['revision'][:10]}" if st.get("revision") else ""
    where = f" in {pod['dataCenterId']}" if pod.get("dataCenterId") else ""
    console.print(f"Pod {st['id']} [bold]{st.get('preset', '')}[/]{rev} {pod.get('status')} on {st['gpu']}{where} at ${pod.get('cost')}/hr, "
                  f"up {up_min:.0f} min (~${up_min/60*float(pod.get('cost') or 0):.2f})")
    s = _watchdog_status(st)
    if s:
        idle = f", idle {s['idle_s']//60} of {int(s['idle_limit_s']//60)} min" if s["phase"] == "ready" else ""
        console.print(f"Server: {s['phase']}{idle}")
        if s["phase"] != "ready":
            for l in s.get("last_log", []):
                console.print("  " + l, markup=False, highlight=False)
    else:
        console.print("Watchdog not reachable yet (container still starting).")


def _fetch_log(st, everything=False):
    """The server log from the pod's watchdog, or None when the watchdog does not answer."""
    try:
        r = httpx.get(st["watchdog"] + "/logs" + ("?all=1" if everything else ""),
                      headers={"Authorization": f"Bearer {st['key']}"}, timeout=30)
    except httpx.HTTPError:
        return None
    return r.text if r.status_code == 200 else None


def logs(everything=False):
    st = _state()
    if not st:
        sys.exit("No pod. Logs of earlier pods are in " + str(config.DATA / "pod-logs") + ".")
    text = _fetch_log(st, everything)
    if text is None:
        sys.exit(f"Pod {st['id']} is not answering: its container is still starting, or the pod is gone "
                 "(`grind pod status` tells which).")
    print(text)


def _keep_log(st):
    """Save the whole server log locally: it dies with the pod."""
    text = _fetch_log(st, everything=True)
    if text is not None:
        path = config.DATA / "pod-logs" / f"{time.strftime('%Y%m%d-%H%M')}-{st['id']}.log"
        config.write_private(path, text)
        console.print(f"Server log saved to {path}")


def down():
    st = _state()
    if not st:
        console.print("No grind pod recorded.")
        return
    _keep_log(st)
    with _client() as c:
        r = c.delete(f"{REST}/pods/{st['id']}")
    if r.status_code in (200, 204, 404):
        console.print(f"Pod {st['id']} deleted.")
        _save_state(None)
    else:
        console.print(f"[red]Delete failed[/] {r.status_code} {escape(_problem(r))}")
