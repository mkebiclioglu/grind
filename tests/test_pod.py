import json

import pytest

from grind import config, pod, watchdog


class FakeClient:
    def __init__(self, status, body=None):
        self.status, self.body, self.calls = status, body or {}, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def _resp(self, method, url):
        self.calls.append((method, url))
        return type("R", (), {"status_code": self.status, "text": "", "json": lambda s: self.body})()

    def get(self, url, **k):
        return self._resp("GET", url)

    def post(self, url, **k):
        return self._resp("POST", url)


@pytest.fixture
def recorded_pod(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(config, "POD_STATE", tmp_path / "pod.json")
    monkeypatch.setattr(pod, "balance", lambda: (5.0, 0.4))
    monkeypatch.setattr(pod, "_watchdog_status", lambda st: None)
    pod._save_state({"id": "abc123", "preset": "qwen3.8-27b", "profile": "qwen", "key": "k", "created": 0,
                     "gpu": "A40", "url": "u", "watchdog": "w", "model": {"base_url": "https://abc123/v1", "api_key": "k"}})

    def use(status, body=None):
        client = FakeClient(status, body)
        monkeypatch.setattr(pod, "_client", lambda: client)
        return client
    return use


@pytest.mark.parametrize("status", [500, 429, 401])
def test_api_errors_do_not_make_grind_forget_a_pod(recorded_pod, status):
    client = recorded_pod(status)
    pod.status()
    pod.up()
    assert pod._state()["id"] == "abc123"
    assert config.load()["models"]["qwen"]["base_url"] == "https://abc123/v1"
    assert not [c for c in client.calls if c[0] == "POST"]  # and `up` did not start a second pod


def test_a_stopped_pod_is_not_silently_replaced(recorded_pod):
    client = recorded_pod(200, {"desiredStatus": "EXITED"})
    pod.up()
    assert pod._state()["id"] == "abc123" and not [c for c in client.calls if c[0] == "POST"]


def test_a_deleted_pod_is_forgotten(recorded_pod):
    recorded_pod(404)
    pod.status()
    assert pod._state() is None
    assert config.load()["models"]["qwen"]["base_url"] == ""


def test_pod_up_and_down_never_rewrite_config_toml(recorded_pod, tmp_path):
    mine = '# my notes\ndefault_model = "claude"  # day to day\n\n[models.qwen]\neffort = "high"\n'
    (tmp_path / "config.toml").write_text(mine)
    recorded_pod(404)
    pod.status()  # the recorded pod is gone
    assert config.load()["default_model"] == "claude"

    client = recorded_pod(200, {"id": "new456", "costPerHr": 0.4})
    pod.up(preset="heretic-9b", wait=False)
    cfg = config.load()
    assert cfg["default_model"] == "heretic"  # the pod's profile is the default while it is up
    assert cfg["models"]["heretic"]["base_url"] == "https://new456-8000.proxy.runpod.net/v1"
    assert cfg["models"]["heretic"]["api_key"] == pod._state()["key"]
    assert cfg["models"]["qwen"]["effort"] == "high"

    client.status = 204
    client.delete = client.get
    pod.down()
    assert config.load()["default_model"] == "claude" and not config.load()["models"]["heretic"]["base_url"]
    assert (tmp_path / "config.toml").read_text() == mine


def test_start_script_marks_vllm_exit():
    _, p = config.pod_settings(config._merge(config.DEFAULTS, {}))
    lines = pod._start_script(p).splitlines()
    serve = next(i for i, l in enumerate(lines) if l.startswith("vllm serve"))
    assert lines[0] == "rm -f /tmp/vllm.exited" and lines.index("touch /tmp/vllm.exited") > serve
    assert json.loads(lines[serve].split("--speculative-config ")[1].split(" --api-key")[0].strip("\'"))["method"] == "mtp"


@pytest.fixture
def dog(tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(watchdog, "EXITED", str(tmp_path / "vllm.exited"))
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
    assert killed == ["vLLM crashed"]


def test_watchdog_idles_out_even_if_vllm_hangs(dog):
    health, killed, _ = dog
    health["ok"] = True
    last = watchdog.tick(100.0, None)
    last = watchdog.tick(100.0 + watchdog.IDLE_S - 1, last)  # same token count: no activity
    assert not killed
    health["ok"] = False  # process alive but not answering
    watchdog.tick(100.0 + watchdog.IDLE_S + 1, last)
    assert killed and "idle" in killed[0]
