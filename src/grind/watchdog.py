"""Runs *inside* the RunPod pod, next to the model server (vLLM or llama.cpp). Python stdlib only.

Jobs:
  * serve /status and /logs on port 8001 (bearer-auth with the server's key) so the
    local CLI can show startup progress;
  * delete the pod when it has been idle, crashed, failed to start, or hit the
    hard runtime cap, so a forgotten pod can't drain the account.

It deletes the pod with the pod-scoped RUNPOD_API_KEY that RunPod injects into
every pod, and by ending the container; the user's own API key never leaves the laptop.
"""

import hmac
import http.server
import json
import os
import threading
import time
import urllib.request

KEY = os.environ.get("GRIND_VLLM_KEY", "")
IDLE_S = float(os.environ.get("GRIND_IDLE_MIN", "30")) * 60
MAX_S = float(os.environ.get("GRIND_MAX_HOURS", "3")) * 3600
STARTUP_S = float(os.environ.get("GRIND_STARTUP_MIN", "40")) * 60
CRASH_GRACE_S = 600
LOG = "/tmp/vllm.log"
EXITED = "/tmp/vllm.exited"  # touched by the start script when the model server returns
QUIT = "/tmp/grind.quit"  # touched here to make the start script return, which ends the container
MARK = "/root/.grind_started"

try:
    START = float(open(MARK).read().strip())
except (OSError, ValueError):
    START = time.time()
    try:
        with open(MARK, "w") as f:
            f.write(str(START))
    except OSError:
        pass  # can't persist it: after a container restart the hard cap counts from the restart

state = {
    "phase": "starting",
    "ready_at": None,
    "last_activity": time.time(),
    "crashed_at": None,
    "terminating": None,
    "tokens": 0,
}


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"[grind-watchdog] {msg}\n")


def tail(n=60, max_bytes=200_000):
    """The last n lines of the server log (n=None: every line that fits in max_bytes)."""
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return lines if n is None else lines[-n:]
    except FileNotFoundError:
        return []


def get(url, timeout=5):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {KEY}"})  # llama.cpp guards /metrics
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


def healthy():
    try:
        return get("http://127.0.0.1:8000/health")[0] == 200
    except Exception:
        return False


def metrics():
    """Return (total tokens processed, requests in flight)."""
    try:
        _, body = get("http://127.0.0.1:8000/metrics")
    except Exception:
        return None, 0
    tokens = inflight = 0.0
    for line in body.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except Exception:
            continue
        if name in ("vllm:prompt_tokens_total", "vllm:generation_tokens_total",
                    "llamacpp:prompt_tokens_total", "llamacpp:tokens_predicted_total"):
            tokens += val
        elif name in ("vllm:num_requests_running", "vllm:num_requests_waiting",
                      "llamacpp:requests_processing", "llamacpp:requests_deferred"):
            inflight += val
    return tokens, inflight


def terminate(reason):
    """Delete this pod: ask the API with the pod's own key, then end the container, which RunPod also treats
    as a delete (the pod is created with restarts.terminateOnExit). Either one is enough."""
    if state["terminating"]:
        return
    state["terminating"] = reason
    log(f"deleting pod: {reason}")
    pod = os.environ.get("RUNPOD_POD_ID")
    key = os.environ.get("RUNPOD_API_KEY")
    if pod and key:
        try:
            req = urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod}", method="DELETE",
                                         headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=20) as r:
                log(f"API delete answered {r.status}")
        except Exception as e:
            log(f"API delete failed: {e}")
    open(QUIT, "w").close()  # the start script sees this and returns


def tick(now, last_tokens):
    """One pass of the watchdog. Returns the token count to compare against on the next pass."""
    if now - START > MAX_S:
        terminate(f"hard cap of {MAX_S/3600:.1f}h reached")
    if healthy():
        if state["phase"] != "ready":
            state.update(phase="ready", ready_at=now, last_activity=now, crashed_at=None)
            log("server is ready")
        tokens, inflight = metrics()
        if tokens is not None:
            state["tokens"] = tokens
            if tokens != last_tokens or inflight > 0:
                state["last_activity"] = now
            last_tokens = tokens
    elif os.path.exists(EXITED):
        if state["phase"] != "crashed":
            state.update(phase="crashed", crashed_at=now)
            log(f"server process is gone; deleting pod in {CRASH_GRACE_S//60} min")
        if now - state["crashed_at"] > CRASH_GRACE_S:
            terminate("server crashed")
    # A server that was ready and then hung (alive, not healthy) records no activity, so it idles out too.
    if state["phase"] == "ready" and now - state["last_activity"] > IDLE_S:
        terminate(f"idle for {IDLE_S/60:.0f} min")
    elif state["phase"] == "starting" and now - START > STARTUP_S:
        terminate(f"not ready after {STARTUP_S/60:.0f} min")
    return last_tokens


def loop():
    last_tokens = None
    while True:
        try:
            last_tokens = tick(time.time(), last_tokens)
        except Exception:  # this thread is the only thing that deletes a forgotten pod: never let it die
            pass
        time.sleep(20)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if not KEY or not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {KEY}".encode()):
            self.send_response(401)
            self.end_headers()
            return
        now = time.time()
        if self.path.startswith("/logs"):
            # ?all=1: the whole log (the startup lines say which build and model loaded), capped at 5 MB
            body = "\n".join(tail(None, 5_000_000) if "all=1" in self.path else tail(400)).encode()
            ctype = "text/plain"
        else:
            payload = dict(state)
            payload.update(
                uptime_s=round(now - START),
                idle_s=round(now - state["last_activity"]) if state["phase"] == "ready" else 0,
                idle_limit_s=IDLE_S,
                max_s=MAX_S,
                last_log=[l for l in tail(15) if l.strip()][-3:],
            )
            body = json.dumps(payload).encode()
            ctype = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    log(f"watchdog up: idle={IDLE_S/60:.0f}m cap={MAX_S/3600:.1f}h "
        f"pod key={'yes' if os.environ.get('RUNPOD_API_KEY') else 'no'}")
    threading.Thread(target=loop, daemon=True).start()
    http.server.ThreadingHTTPServer(("0.0.0.0", 8001), Handler).serve_forever()
