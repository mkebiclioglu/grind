import json

import pytest

from grind import config, pod, watchdog


class FakeClient:
    """Answers every request with `status`/`body`, or with the next entry of `script` when one is given."""

    def __init__(self, status, body=None, script=None):
        self.status, self.body, self.script, self.calls = status, body or {}, list(script or []), []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def _resp(self, method, url, json=None):
        self.calls.append((method, url, json))
        status, body = self.script.pop(0) if self.script else (self.status, self.body)
        return type("R", (), {"status_code": status, "text": str(body), "json": lambda s: body})()

    def get(self, url, **k):
        return self._resp("GET", url)

    def delete(self, url, **k):
        return self._resp("DELETE", url)

    def post(self, url, json=None, **k):
        return self._resp("POST", url, json)


@pytest.fixture
def recorded_pod(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(config, "POD_STATE", tmp_path / "pod.json")
    monkeypatch.setattr(pod, "balance", lambda: 5.0)
    monkeypatch.setattr(pod, "_watchdog_status", lambda st: None)
    monkeypatch.setattr(pod.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(pod.httpx, "get", lambda url, **k: type("R", (), {"status_code": 200, "text": "log line\n"})())
    pod._save_state({"id": "abc123", "preset": "qwen3.8-27b", "profile": "qwen", "key": "k", "created": 0,
                     "gpu": "A40", "url": "u", "watchdog": "w", "model": {"base_url": "https://abc123/v1", "api_key": "k"}})

    def use(status, body=None, script=None):
        client = FakeClient(status, body, script)
        monkeypatch.setattr(pod, "_client", lambda: client)
        return client
    return use


def posts(client):
    return [c for c in client.calls if c[0] == "POST"]


@pytest.mark.parametrize("status", [500, 429, 401])
def test_api_errors_do_not_make_grind_forget_a_pod(recorded_pod, status):
    client = recorded_pod(status)
    pod.status()
    pod.up()
    assert pod._state()["id"] == "abc123"
    assert config.load()["models"]["qwen"]["base_url"] == "https://abc123/v1"
    assert not posts(client)  # and `up` did not start a second pod


def test_a_stopped_pod_is_not_silently_replaced(recorded_pod):
    client = recorded_pod(200, {"status": "EXITED"})
    pod.up()
    assert pod._state()["id"] == "abc123" and not posts(client)


@pytest.mark.parametrize("status,body", [(404, {}), (200, {"status": "TERMINATED"})])
def test_a_deleted_pod_is_forgotten(recorded_pod, status, body):
    recorded_pod(status, body)
    pod.status()
    assert pod._state() is None
    assert config.load()["models"]["qwen"]["base_url"] == ""


def test_pod_up_and_down_never_rewrite_config_toml(recorded_pod, tmp_path):
    mine = '# my notes\ndefault_model = "claude"  # day to day\n\n[models.qwen]\neffort = "high"\n'
    (tmp_path / "config.toml").write_text(mine)
    recorded_pod(404)
    pod.status()  # the recorded pod is gone
    assert config.load()["default_model"] == "claude"

    client = recorded_pod(204, script=[catalog("community", a40=(0.35, "LOW")), catalog("secure"),
                                       (201, {"id": "new456", "cost": 0.35, "gpu": {"id": "NVIDIA A40"}})])
    pod.up(preset="heretic-9b", wait=False)
    cfg = config.load()
    assert cfg["default_model"] == "heretic"  # the pod's profile is the default while it is up
    assert cfg["models"]["heretic"]["base_url"] == "https://new456-8000.proxy.runpod.net/v1"
    assert cfg["models"]["heretic"]["api_key"] == pod._state()["key"]
    assert cfg["models"]["qwen"]["effort"] == "high"

    pod.down()
    assert client.calls[-1][:2] == ("DELETE", "https://api.runpod.io/v2/pods/new456")
    saved = list((tmp_path / "data" / "pod-logs").glob("*-new456.log"))  # the server log outlives the pod
    assert len(saved) == 1 and saved[0].read_text() == "log line\n"
    assert config.load()["default_model"] == "claude" and not config.load()["models"]["heretic"]["base_url"]
    assert (tmp_path / "config.toml").read_text() == mine


def catalog(cloud, **stock):
    """A GPU catalog answer: stock maps a short name to (price, availability)."""
    names = {"a40": "NVIDIA A40", "a6000": "NVIDIA RTX A6000", "l40": "NVIDIA L40", "other": "NVIDIA H100"}
    return 200, {"gpus": [{"id": names[k], "price": {cloud: price}, "availability": avail} for k, (price, avail) in stock.items()]}


def test_up_takes_the_cheapest_gpu_in_stock_and_sends_a_v2_body(recorded_pod):
    recorded_pod(404)
    pod.status()
    full = (400, {"title": "Bad Request", "status": 400, "detail": "no capacity"})
    client = recorded_pod(0, script=[
        catalog("community", a40=(0.35, "NONE"), l40=(0.69, "LOW"), other=(0.10, "HIGH")),
        catalog("secure", a40=(0.59, "HIGH"), a6000=(0.69, "LOW")),
        full,  # secure A40 went away between the catalog and the create
        (201, {"id": "p1", "cost": 0.69, "gpu": {"id": "NVIDIA L40"}}),
    ])
    pod.up(preset="qwen4-35b-abliterated", max_hours=1, wait=False)
    bodies = [c[2] for c in posts(client)]
    assert [(b["gpu"]["id"], b["cloud"]) for b in bodies] == [("NVIDIA A40", "SECURE"), ("NVIDIA L40", "COMMUNITY")]
    b = bodies[-1]
    assert b["gpu"] == {"id": "NVIDIA L40", "count": 1, "minCudaVersion": "12.8"}
    assert b["entrypoint"] == ["bash", "-c"] and b["image"].startswith("ghcr.io/ggml-org/llama.cpp")
    assert b["restarts"] == {"policy": "NEVER", "terminateOnExit": True} and b["stopAt"].endswith("Z")
    assert pod._state()["gpu"] == "NVIDIA L40" and pod._state()["cost_per_hr"] == 0.69
    assert config.load()["default_model"] == "qwen4"


def test_up_can_be_kept_to_a_datacenter(recorded_pod):
    recorded_pod(404)
    pod.status()
    a40 = {"id": "NVIDIA A40", "price": {"secure": 0.59}, "availability": "HIGH",
           "dataCenters": [{"id": "CA-MTL-1", "availability": "LOW"}, {"id": "EU-SE-1", "availability": "NONE"}]}
    a6000 = {"id": "NVIDIA RTX A6000", "price": {"secure": 0.69}, "availability": "LOW",
             "dataCenters": [{"id": "EU-SE-1", "availability": "LOW"}]}
    client = recorded_pod(0, script=[(200, {"gpus": []}), (200, {"gpus": [a40, a6000]}),
                                     (201, {"id": "p2", "cost": 0.69, "gpu": {"id": "NVIDIA RTX A6000"}, "dataCenterId": "EU-SE-1"})])
    pod.up(preset="qwen4-35b-unbound", datacenters=["EU-SE-1"], wait=False)
    (body,) = [c[2] for c in posts(client)]
    # the cheaper A40 has stock, but not in the datacenter asked for
    assert body["gpu"]["id"] == "NVIDIA RTX A6000" and body["dataCenterIds"] == ["EU-SE-1"]
    assert pod._state()["datacenter"] == "EU-SE-1"


def test_up_stops_at_once_when_runpod_refuses_for_another_reason(recorded_pod):
    recorded_pod(404)
    pod.status()
    refused = (403, {"title": "Forbidden", "status": 403, "detail": "key lacks pods:write"})
    client = recorded_pod(0, script=[catalog("community", a40=(0.35, "LOW")), catalog("secure"), refused])
    with pytest.raises(SystemExit, match="pods:write"):
        pod.up(wait=False)
    assert len(posts(client)) == 1 and pod._state() is None


@pytest.mark.parametrize("preset,expect", [
    ("qwen3.8-27b", ["vllm serve Qwen/Qwen3.8-27B-FP8", "--speculative-config", "--tool-call-parser qwen3_coder",
                     "--revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
                     "--tokenizer-revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81"]),
    ("qwen4-35b-abliterated", ["/app/llama-server -m /models/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf",
                               "--spec-type draft-mtp", "-np 1", "--metrics", "apt-get install -y -qq python3",
                               "resolve/4d8ae58fb4b3d26bba0f1e28ba948d7f6b3f8ff3/UD-Q4_K_M/"
                               "Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf"]),
    ("qwen4-35b-unbound", ["/app/llama-server -m /models/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf",
                           "--alias qwen4-35b-unbound", "-ot per_layer_token_embd=CPU",
                           "huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/"
                           "74e548b96fc84abbbfeedec9e169d47c23498d01/Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf"]),
])
def test_start_script(preset, expect, tmp_path):
    import subprocess
    _, p = config.pod_settings(config._merge(config.DEFAULTS, {}), preset)
    script = pod._start_script(p)
    for part in expect:
        assert part in script
    assert ("torchcodec" in script) == (preset == "qwen3.8-27b")  # vLLM-image fixes stay out of other engines
    assert script.index("grind_watchdog.py &") < script.index(expect[0])  # the watchdog is up before the server
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0


def test_every_built_in_preset_is_pinned_and_complete():
    cfg = config._merge(config.DEFAULTS, {})
    for name in cfg["pod"]["presets"]:
        _, p = config.pod_settings(cfg, name)
        pod._check_preset(name, p)  # exits on a missing setting
        assert len(p["hf_revision"]) == 40 and p["profile"] in cfg["models"]
        assert p["image"].rsplit(":", 1)[1] not in ("latest", "server-cuda")  # a fixed build, not a moving tag
        assert "/resolve/main/" not in pod._start_script(p)


def test_revision_override_reaches_the_download_and_vllm(recorded_pod):
    cfg = config._merge(config.DEFAULTS, {})
    _, gguf = config.pod_settings(cfg, "qwen4-35b-unbound")
    assert "/resolve/v1.5/Q4_K_M/" in pod._start_script({**gguf, "hf_revision": "v1.5"})
    _, vllm = config.pod_settings(cfg, "qwen3.8-27b")
    assert "--revision" not in pod._start_script({**vllm, "hf_revision": ""})  # an unpinned preset serves main


def test_a_preset_missing_a_setting_is_refused_before_a_pod_is_rented(recorded_pod, tmp_path):
    (tmp_path / "config.toml").write_text(
        '[pod.presets.mine]\nhf_model = "me/model"\nserved_name = "mine"\ngpus = ["NVIDIA A40"]\n')
    recorded_pod(404)
    pod.status()  # forget the recorded pod
    client = recorded_pod(0, script=[catalog("community", a40=(0.35, "LOW")), catalog("secure"),
                                     (201, {"id": "orphan", "cost": 0.35, "gpu": {"id": "NVIDIA A40"}})])
    with pytest.raises(SystemExit, match="missing: profile"):
        pod.up(preset="mine", wait=False)
    assert not client.calls and pod._state() is None


def run_start_script(tmp_path, curl):
    """Run a llama.cpp preset's start script for real, with its paths moved under tmp_path and stand-ins for
    curl and the server. Returns (server log, whether the script flagged the server as gone)."""
    import os
    import subprocess
    import time
    _, p = config.pod_settings(config._merge(config.DEFAULTS, {}), "qwen4-35b-unbound")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"curl": curl, "llama-server": 'echo "serving $2"; sleep 30', "python3": "exit 0"}.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    script = (pod._start_script(p).replace("/tmp/", f"{tmp_path}/").replace("/models", f"{tmp_path}/models")
              .replace("/app/llama-server", "llama-server").replace("sleep 5", "sleep 0.1").replace("sleep 20", "sleep 0.1").replace("sleep 3", "sleep 0.01"))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "GRIND_VLLM_KEY": "k", "GRIND_WATCHDOG_B64": ""}
    proc = subprocess.Popen(["bash", "-c", script], env=env, start_new_session=True)
    try:
        log = tmp_path / "vllm.log"
        deadline = time.time() + 10
        # done when the server is up, or when the script has flagged it as gone (the last thing a failure does)
        while time.time() < deadline and not ((log.exists() and "serving" in log.read_text()) or (tmp_path / "vllm.exited").exists()):
            time.sleep(0.05)
        text, exited = log.read_text(), (tmp_path / "vllm.exited").exists()
        (tmp_path / "grind.quit").touch()  # what the watchdog does to end the container
        proc.wait(timeout=10)
        return text, exited
    finally:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass


def test_start_script_serves_the_downloaded_files(tmp_path):
    log, exited = run_start_script(tmp_path, 'while [ "$1" != -o ]; do shift; done; echo weights > "$2"')
    assert f"serving {tmp_path}/models/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf" in log and not exited
    assert sorted(f.name for f in (tmp_path / "models").iterdir()) == [
        "Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf", "Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf"]


def test_download_drops_a_stalled_connection_and_resumes_where_it_stopped(tmp_path):
    """The real curl against a server that sends part of a file and then hangs, once."""
    import http.server
    import shutil
    import subprocess
    import threading
    if not shutil.which("curl"):
        pytest.skip("needs curl")
    payload, served = bytes(range(256)) * 4000, []  # ~1 MB

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-").removeprefix("bytes=").split("-")[0])
            served.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(payload) - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
            self.end_headers()
            if len(served) == 1:  # first connection: a third of the file, then silence
                self.wfile.write(payload[:len(payload) // 3])
                self.wfile.flush()
                threading.Event().wait(8)
                return
            self.wfile.write(payload[start:])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    p = {"hf_model": "x/y", "hf_revision": "abc", "hf_files": ["Q4/model.gguf"]}
    script = (pod._download(p).replace("https://huggingface.co/x/y/resolve/abc/Q4", f"http://127.0.0.1:{server.server_port}")
              .replace("/tmp/", f"{tmp_path}/").replace("/models", f"{tmp_path}/models")
              .replace("--speed-time 60", "--speed-time 2").replace("sleep 3", "sleep 0.1"))
    done = subprocess.run(["bash", "-c", "download_ok=1\n" + script + 'exit $((1 - download_ok))'], timeout=60)
    server.shutdown()
    assert done.returncode == 0 and (tmp_path / "models" / "model.gguf").read_bytes() == payload
    assert served == [0, len(payload) // 3]  # the second request asked only for what was missing
    assert "interrupted; resuming (attempt 2)" in (tmp_path / "vllm.log").read_text()


def test_start_script_reports_a_failed_download_instead_of_starting_the_server(tmp_path):
    log, exited = run_start_script(tmp_path, 'echo "curl: (22) The requested URL returned error: 404" >&2; exit 22')
    assert "weight download failed" in log and "curl: (22)" in log and "serving" not in log
    assert "resuming (attempt 20)" in log and "attempt 21" not in log  # it gave the download a fair chance first
    assert exited  # the watchdog reads this as a crash: `grind pod up` shows the log and the pod is deleted


def test_presets_check_compares_the_served_files_not_the_commits(recorded_pod, monkeypatch, capsys):
    def files(repo, rev):
        if "heretic" in repo:
            return None  # Hugging Face not reachable
        tree = {"README.md": rev, "config.json": "c1", "model.safetensors": "w1",
                "Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf": "g1",
                "Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00002-of-00002.gguf": "g2"}
        if "Unbound" in repo:
            tree["Q8_0/other.gguf"] = rev  # a quant this preset does not serve was rebuilt
        if "3.8" in repo and rev == "main":
            tree["model.safetensors"] = "w2"  # new weights upstream
        return tree
    monkeypatch.setattr(pod, "_files", files)
    monkeypatch.setattr(pod, "console", pod.Console(width=200))
    pod.presets(check=True)
    by_name, name = {}, None
    for line in capsys.readouterr().out.splitlines():
        if not line.startswith("    "):  # a preset's heading; its details are indented under it
            name = line.lstrip("* ").split()[0]
        by_name[name] = by_name.get(name, "") + line + "\n"
    assert "has changed 1 of its files (e.g. model.safetensors)" in by_name["qwen3.8-27b"]
    assert "--revision main" in by_name["qwen3.8-27b"]
    assert "could not compare" in by_name["heretic-9b"]
    # a new README and another quant upstream are not a change to what this preset serves
    assert "serves the same files" in by_name["qwen4-35b-unbound"]


def test_logs_explain_a_pod_that_does_not_answer(recorded_pod, monkeypatch):
    def refuse(url, **k):
        raise pod.httpx.ConnectError("no route")
    monkeypatch.setattr(pod.httpx, "get", refuse)
    with pytest.raises(SystemExit, match="not answering"):
        pod.logs()


@pytest.fixture
def dog(tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(watchdog, "EXITED", str(tmp_path / "vllm.exited"))
    monkeypatch.setattr(watchdog, "QUIT", str(tmp_path / "grind.quit"))
    monkeypatch.setattr(watchdog, "LOG", str(tmp_path / "vllm.log"))
    monkeypatch.setattr(watchdog, "START", 0.0)
    monkeypatch.setattr(watchdog, "terminate", killed.append)
    monkeypatch.setattr(watchdog, "state", {**watchdog.state, "phase": "starting", "last_activity": 0.0})
    monkeypatch.setattr(watchdog, "metrics", lambda: (100.0, 0))
    health = {"ok": False}
    monkeypatch.setattr(watchdog, "healthy", lambda: health["ok"])
    return health, killed, tmp_path / "vllm.exited"


def test_watchdog_waits_through_startup_then_times_out(dog):
    health, killed, _ = dog
    watchdog.tick(60.0, None)  # vLLM not up yet (pre_serve, weight download): still starting, not "crashed"
    assert watchdog.state["phase"] == "starting" and not killed
    watchdog.tick(watchdog.STARTUP_S + 1, None)
    assert killed and "not ready" in killed[0]


def test_watchdog_sees_a_crash_and_deletes_after_the_grace_period(dog):
    health, killed, exited = dog
    health["ok"] = True
    last = watchdog.tick(100.0, None)
    assert watchdog.state["phase"] == "ready"
    health["ok"] = False
    exited.touch()  # what the start script does when `vllm serve` returns
    watchdog.tick(120.0, last)
    assert watchdog.state["phase"] == "crashed" and not killed
    watchdog.tick(120.0 + watchdog.CRASH_GRACE_S + 1, last)
    assert killed == ["server crashed"]


def test_watchdog_idles_out_even_if_vllm_hangs(dog):
    health, killed, _ = dog
    health["ok"] = True
    last = watchdog.tick(100.0, None)
    last = watchdog.tick(100.0 + watchdog.IDLE_S - 1, last)  # same token count: no activity
    assert not killed
    health["ok"] = False  # process alive but not answering
    watchdog.tick(100.0 + watchdog.IDLE_S + 1, last)
    assert killed and "idle" in killed[0]


def test_watchdog_terminate_ends_the_container_even_without_an_api_key(dog, tmp_path, monkeypatch):
    monkeypatch.undo()  # the real terminate()
    monkeypatch.setattr(watchdog, "QUIT", str(tmp_path / "grind.quit"))
    monkeypatch.setattr(watchdog, "LOG", str(tmp_path / "vllm.log"))
    monkeypatch.setattr(watchdog, "state", {**watchdog.state, "terminating": None})
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    watchdog.terminate("idle for 30 min")
    assert (tmp_path / "grind.quit").exists() and "idle for 30 min" in (tmp_path / "vllm.log").read_text()


def test_watchdog_counts_llama_cpp_metrics(monkeypatch):
    body = "# HELP x\nllamacpp:prompt_tokens_total 120\nllamacpp:tokens_predicted_total 30\nllamacpp:requests_processing 1\n"
    monkeypatch.setattr(watchdog, "get", lambda url: (200, body))
    assert watchdog.metrics() == (150.0, 1.0)


def test_watchdog_serves_the_whole_log_on_request(tmp_path, monkeypatch):
    monkeypatch.setattr(watchdog, "LOG", str(tmp_path / "vllm.log"))
    (tmp_path / "vllm.log").write_text("".join(f"line {i}\n" for i in range(1000)))
    assert watchdog.tail(400)[0] == "line 600" and len(watchdog.tail(None, 5_000_000)) == 1000
