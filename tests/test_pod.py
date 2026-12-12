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


def test_up_stops_at_once_when_runpod_refuses_for_another_reason(recorded_pod):
    recorded_pod(404)
    pod.status()
    refused = (403, {"title": "Forbidden", "status": 403, "detail": "key lacks pods:write"})
    client = recorded_pod(0, script=[catalog("community", a40=(0.35, "LOW")), catalog("secure"), refused])
    with pytest.raises(SystemExit, match="pods:write"):
        pod.up(wait=False)
    assert len(posts(client)) == 1 and pod._state() is None


@pytest.mark.parametrize("preset,expect", [
    ("qwen3.8-27b", ["vllm serve Qwen/Qwen3.8-27B-FP8", "--speculative-config", "--tool-call-parser qwen3_coder"]),
    ("qwen4-35b-abliterated", ["/app/llama-server -m /models/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf",
                               "--spec-type draft-mtp", "-np 1", "--metrics", "apt-get install -y -qq python3",
                               "resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf"]),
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
