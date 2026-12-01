"""Every way a launch can fail ends in one LaunchFailure — code, title, plain
message, next steps — and the CLI and the app render exactly those fields.

Cases (one class each):
  1. Docker not installed / not running / socket refuses this user
  2. Engine image not pulled yet: pulled on first launch, with progress
  3. Port already in use: by what, and the next free port
  4. GPU busy or missing
  5. Engine exits while loading: last log lines, reliable causes only
  6. Load outlives the wait: how long, how long it usually takes, what to do

No GPU, Docker or network is needed: `docker` is a script on PATH in a temp
dir, engine logs are files, ports are loopback sockets this module binds,
/proc is a fake directory, and preflight results are injected. Nothing here
reads the real /sys, so the module passes on any machine.

Run:  cd b70-launcher && python3 -m unittest discover -s tests -v
"""
import argparse
import contextlib
import http.server
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

from b70launcher import catalog, hardware, http_api, launch_errors as le, runtime
import cli

TMP = support_env.TMPROOT
LauncherStateCase = support_env.LauncherStateCase

IMAGE = ("openvino/model_server:2026.4.1-gpu@sha256:"
         "a928903fe429f1e3e27107cc45932d30d95febfd2d1159dc50869c3eac76fc58")

# The Docker client, as far as the launcher is concerned: it records every
# call and answers `image`, `info`, `pull`, `stop`, `rm` and `run` from env.
FAKE_DOCKER = r'''#!{python}
import http.server, os, sys, time
args = sys.argv[1:]
with open(os.environ["FAKE_CALLS"], "a") as log:
    log.write(" ".join(args[:2]) + "\n")
cmd = args[0]
if cmd == "info":
    sys.exit(1)
if cmd == "image":
    sys.exit(0 if os.environ.get("FAKE_IMAGE") == "1" else 1)
if cmd == "stop" or cmd == "rm":
    sys.exit(0)
if cmd == "pull":
    mode = os.environ.get("FAKE_PULL", "ok")
    say = lambda text: (sys.stdout.write(text), sys.stdout.flush())
    if mode == "permission":
        say("docker: permission denied while trying to connect to the Docker daemon socket at "
            "unix:///run/le-test/docker.sock: dial unix /run/le-test/docker.sock: connect: permission denied\n")
        sys.exit(1)
    if mode == "disk":
        say("failed to register layer: write /var/lib/docker/tmp/GetImageBlob1: no space left on device\n")
        sys.exit(1)
    if mode == "hang":
        open(os.environ["FAKE_PID"], "w").write(str(os.getpid()))
        time.sleep(60)
        sys.exit(1)
    say(args[1].split(":")[0].split("/")[-1] + ": Pulling from " + "/".join(args[1].split(":")[0].split("/")[:-1]) + "\n")
    say("aaa111bbb222: Pulling fs layer\nccc333ddd444: Pulling fs layer\n")
    for mb in (100, 200, 300):
        say("aaa111bbb222: Downloading [=====>     ] %dMB/300MB\r" % mb)
        time.sleep(0.3)
    say("aaa111bbb222: Pull complete\n")
    time.sleep(0.3)
    say("ccc333ddd444: Pull complete\n")
    say("Status: Downloaded newer image for " + args[1] + "\n")
    sys.exit(0)
if cmd == "run":
    say = lambda text: (sys.stdout.write(text), sys.stdout.flush())
    mode = os.environ.get("FAKE_RUN", "exit")
    if mode == "oom":
        say("INFO Starting OVMS\nTraceback (most recent call last):\n  File \"/src/main.py\", line 3, in <module>\n"
            "    raise\nRuntimeError: [GPU] out of memory: allocating 4.1 GiB for weights\nLoading model failed\n")
        sys.exit(1)
    if mode == "badflag":
        say("usage: ovms --port N\novms: error: unrecognized arguments: --no-such-flag\n")
        sys.exit(2)
    say("ENGINE STARTED\n")
    sys.exit(7)
sys.exit(1)
'''


def _wait(predicate, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    return None


def _entry(rid, status, port, **extra):
    """A tracked session in the shape runtime.servers_snapshot expects."""
    log = TMP / f"le-{rid}.log"
    log.write_text("")
    entry = {"id": rid, "status": status, "model": "Qwen", "model_id": "qwen36-35b", "model_name": "Qwen",
             "served_name": "qwen", "engine": "openvino", "kind": "ovms", "ctx": 65536,
             "cfg": {"no_test": True}, "test": {"state": "passed"}, "cname": "", "native": True,
             "proc": None, "log": str(log), "endpoint": f"http://127.0.0.1:{port}/v1", "port": port,
             "started": "s", "launch_ts": time.time() - 30, "ready_at": None, "phase": "loading weights",
             "cmd": "docker run --rm x", "gpus": [0], "tokens_in": 0, "tokens_out": 0, "requests": 0}
    entry.update(extra)
    return entry


def _built(rid, port, gpus=(0,), native=False, image=IMAGE, hint=""):
    tokens = (["/opt/llama-server", "-m", "x.gguf"] if native else ["docker", "run", "--rm", image])
    return {"rid": rid, "model_name": "Qwen3.6-35B-A3B", "served_name": "qwen", "engine": "openvino",
            "kind": "ovms", "gpus": list(gpus), "ctx": 65536, "quant": "int4", "native": native,
            "cname": "" if native else f"b70-{rid}", "docker_sock": "", "effective_binary": image,
            "detected": True,
            "image_hint": hint, "cmd": " ".join(tokens), "tokens": tokens,
            "endpoint": f"http://127.0.0.1:{port}/v1"}


def _cfg(rid, port, gpus=(0,)):
    return {"model_id": "qwen36-35b", "engine": "openvino", "port": port, "gpus": list(gpus),
            "ctx": 65536, "no_test": True}


class _Docker:
    """A fake `docker` on PATH in a fresh temp dir; `.calls` lists its calls."""

    def __init__(self, **env):
        self.dir = TMP / f"docker-{time.time_ns()}"
        self.dir.mkdir()
        self.calls = self.dir / "calls.txt"
        self.pid_file = self.dir / "pull.pid"
        script = self.dir / "docker"
        script.write_text(FAKE_DOCKER.format(python=sys.executable))
        script.chmod(0o755)
        self.env = {"PATH": str(self.dir), "FAKE_CALLS": str(self.calls), "FAKE_PID": str(self.pid_file)}
        self.env.update({k: v for k, v in env.items() if v is not None})

    def __enter__(self):
        self._patch = mock.patch.dict(os.environ, self.env)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []


# ============================================================ 1. Docker

class TestDockerProblems(LauncherStateCase):
    def _sock(self, mode=0o660):
        path = TMP / f"docker-{time.time_ns()}.sock"
        server = socket.socket(socket.AF_UNIX)
        server.bind(str(path))
        server.close()
        os.chmod(path, mode)
        return str(path)

    def test_docker_not_installed(self):
        problems = le.docker_problems(env={}, which=lambda name: None, sock=self._sock())
        self.assertEqual([p.code for p in problems], ["docker_missing"])
        failure = problems[0]
        self.assertEqual(failure.title, "Docker is not installed")
        self.assertIn("`docker` command is not on this computer", failure.message)
        self.assertTrue(any("docs.docker.com/engine/install" in s for s in failure.next_step))
        self.assertTrue(any("systemctl enable --now docker" in s for s in failure.next_step))

    def test_docker_not_running(self):
        missing = str(TMP / "nowhere" / "docker.sock")
        problems = le.docker_problems(env={}, which=lambda name: "/usr/bin/docker", sock=missing)
        self.assertEqual([p.code for p in problems], ["docker_daemon_down"])
        self.assertIn(missing, problems[0].message)
        self.assertEqual(problems[0].next_step[0], "Start Docker: `sudo systemctl start docker`")

    def test_socket_refuses_a_user_outside_the_group(self):
        failure = le.docker_permission(sock="/run/docker.sock", group="docker", state="no", user="alice")
        self.assertEqual(failure.code, "docker_permission")
        self.assertIn("alice is not allowed to use it", failure.message)
        self.assertIn("group `docker`", failure.message)
        self.assertEqual(failure.next_step[0], "Add your user to the group: `sudo usermod -aG docker $USER`")
        self.assertTrue(failure.next_step[1].startswith("Log out and back in."))
        self.assertEqual(failure.as_dict()["error"], failure.message)  # the API carries the same text

    def test_group_added_but_not_logged_in_again(self):
        failure = le.docker_permission(sock="/run/docker.sock", group="docker", state="pending", user="alice")
        self.assertIn("only takes effect at the next login", failure.message)
        self.assertFalse(any("usermod" in s for s in failure.next_step))
        self.assertTrue(any("Log out and back in" in s for s in failure.next_step))

    def test_group_unknown_still_gives_a_way_forward(self):
        failure = le.docker_permission(sock="/run/docker.sock", group=None, state="unknown", user="alice")
        self.assertIn("refuses this user", failure.message)
        self.assertTrue(any("administrator" in s for s in failure.next_step))

    def test_socket_the_user_cannot_open_is_reported_by_the_preflight(self):
        sock = self._sock(mode=0o000)
        if os.access(sock, os.R_OK | os.W_OK):  # running as root ignores the mode bits
            self.skipTest("needs a non-root user")
        problems = le.docker_problems(env={}, which=lambda name: "/usr/bin/docker", sock=sock)
        self.assertEqual([p.code for p in problems], ["docker_permission"])
        self.assertIn(sock, problems[0].message)

    def test_remote_docker_context(self):
        problems = le.docker_problems(env={"DOCKER_HOST": "ssh://other-box"}, which=lambda n: "/bin/docker",
                                      sock=self._sock())
        self.assertEqual([p.code for p in problems], ["docker_remote"])
        self.assertIn("DOCKER_HOST", problems[0].message)
        self.assertIn("ssh://other-box", problems[0].message)

    def test_healthy_docker_has_no_problems(self):
        self.assertEqual(le.docker_problems(env={}, which=lambda n: "/bin/docker", sock=self._sock()), [])

    def test_default_socket_prefers_the_rootless_one(self):
        with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(TMP)}), \
                mock.patch.object(le.os.path, "exists", return_value=True):
            self.assertEqual(le.default_docker_sock(os.environ), os.path.join(str(TMP), "docker.sock"))
            self.assertEqual(le.default_docker_sock({"XDG_RUNTIME_DIR": ""}),
                             f"/run/user/{os.getuid()}/docker.sock")

    def test_classify_docker_output(self):
        cases = {
            "docker: permission denied while trying to connect to the Docker daemon socket at "
            "unix:///var/run/docker.sock: dial unix /var/run/docker.sock: connect: permission denied":
                ("docker_permission", "/var/run/docker.sock"),
            "Cannot connect to the Docker daemon at unix:///run/user/1000/docker.sock. "
            "Is the docker daemon running?": ("docker_daemon_down", "/run/user/1000/docker.sock"),
        }
        for text, (code, sock) in cases.items():
            failure = le.classify_docker(text)
            self.assertEqual(failure.code, code, text)
            self.assertEqual(failure.details["socket"], sock)
        self.assertEqual(le.classify_docker("Error response from daemon: manifest unknown").code,
                         "image_not_found")
        self.assertEqual(le.classify_docker("toomanyrequests: You have reached your pull rate limit").code,
                         "image_rate_limited")
        self.assertEqual(le.classify_docker("unauthorized: authentication required").code, "image_auth")
        self.assertEqual(le.classify_docker("Get https://registry-1.docker.io/v2/: dial tcp: no such host").code,
                         "network")
        self.assertEqual(le.classify_docker("write /var/lib/docker/tmp/x: no space left on device").code,
                         "disk_full")
        self.assertIsNone(le.classify_docker("something else entirely"))
        self.assertIsNone(le.classify_docker(""))

    def test_image_messages_name_the_image_shortly_and_the_full_one_stays_in_details(self):
        failure = le.classify_docker("Error response from daemon: manifest unknown", image=IMAGE)
        self.assertNotIn(IMAGE, failure.message)
        self.assertIn("openvino/model_server:2026.4.1-gpu@sha256:a928903fe429…", failure.message)
        self.assertEqual(failure.details["image"], IMAGE)
        self.assertEqual(le.classify_docker("manifest unknown", image="ghcr.io/a/b:1@sha256:" + "f" * 64)
                         .details["image"], "ghcr.io/a/b:1@sha256:" + "f" * 64)


class TestPreflightBlockers(LauncherStateCase):
    """The preflight hands out the same LaunchFailure objects it used to flatten
    into strings: `blockers` and `blockers_by_kind` keep their text, and
    `blocker_info` adds code, title and fix for each."""

    def _preflight(self, root):
        try:
            import test_hardware_detect
        except ImportError:
            from tests import test_hardware_detect
        sysfs = test_hardware_detect.fake_sysfs_drm(root)
        with mock.patch("os.access", return_value=True), \
                mock.patch.object(hardware, "_docker_blockers", return_value=[
                    le.docker_permission(sock="/run/docker.sock", group="docker", state="no", user="alice")]):
            return hardware.hardware_preflight(sysfs_root=str(sysfs))

    def test_blocker_info_mirrors_the_blocker_strings(self):
        out = self._preflight(TMP / "le-sys-b70")
        self.assertEqual(out["blockers_by_kind"]["docker"], out["blockers"])
        info = out["blocker_info"]
        self.assertEqual([f["error_code"] for f in info["docker"]], ["docker_permission"])
        self.assertEqual(info["docker"], info["all"])
        self.assertEqual(info["native"], [])
        self.assertEqual(out["blockers"], [f["error"] for f in info["all"]])
        self.assertIn("sudo usermod -aG docker $USER", info["docker"][0]["error_next"][0])

    def test_one_gpu_blocker_at_most(self):
        none = le.gpu_blockers([])[0]
        self.assertEqual(none.code, "gpu_none")
        other = le.gpu_blockers([{"b70": False, "label": "AMD Hawk Point (rev ba) · 64:00.0", "accessible": True}])
        self.assertEqual([f.code for f in other], ["gpu_not_b70"])
        self.assertIn("8086:e223", other[0].message)
        self.assertIn("AMD Hawk Point (rev ba)", other[0].message)
        locked = le.gpu_blockers([{"b70": True, "accessible": False, "render": "/dev/dri/renderD128"}])
        self.assertEqual([f.code for f in locked], ["gpu_no_access"])
        self.assertIn("sudo usermod -aG render,video $USER", locked[0].next_step[0])
        self.assertEqual(le.gpu_blockers([{"b70": True, "accessible": True}]), [])

    def test_blockers_by_kind_keeps_the_split(self):
        gpu, cli, sock = le.gpu_missing(3, 1), le.docker_missing(), le.docker_daemon_down("/x")
        self.assertEqual(hardware.blockers_by_kind([gpu], [cli, sock]),
                         {"native": [gpu], "docker": [gpu, cli, sock], "exl3": [gpu, cli]})
        # plain strings from an older caller still sort by their old prefixes
        legacy = hardware.blockers_by_kind(["No GPU"], ["Docker CLI missing; install Docker.",
                                                  "Local Docker socket unavailable or inaccessible."])
        self.assertEqual(legacy["native"], ["No GPU"])
        self.assertEqual(len(legacy["docker"]), 3)
        self.assertEqual(len(legacy["exl3"]), 2)


# ============================================================ 2. image pull

class TestImagePull(LauncherStateCase):
    def tearDown(self):
        # never leave a launch thread (or its fake docker) running into the next test
        for rid, entry in list(runtime.RUNNING.items()):
            if entry.get("status") in runtime.LIVE_STATES:
                runtime.stop_server(rid)
        for rid, entry in list(runtime.RUNNING.items()):
            _wait(lambda e=entry: "_pull" not in e, 5)
            proc = entry.get("proc")
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
        self.doCleanups()
        super().tearDown()

    def _launch(self, docker_env=None, pull=True, **built_kw):
        port = support_env.free_port()
        cfg = dict(_cfg("le-pull", port), pull=pull)  # the user said yes (--pull / the app's button)
        built = _built("le-pull", port, **built_kw)
        docker = _Docker(**(docker_env or {}))
        docker.__enter__()
        self.addCleanup(docker.__exit__, None, None, None)
        rid = runtime.launch(cfg, built)
        self.addCleanup(lambda: runtime.RUNNING.pop(rid, None))
        return rid, docker

    def _entry(self, rid):
        return runtime.RUNNING[rid]

    def _wait_exited(self, rid):
        """Poll the way the daemon does: only a snapshot turns a dead process into 'exited'."""
        return _wait(lambda: next((e for e in runtime.servers_snapshot()
                                   if e["id"] == rid and e["status"] == "exited"), None), 15)

    def test_missing_image_is_never_pulled_without_consent(self):
        rid, docker = self._launch(pull=False)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid), 10)
        self.assertIsNotNone(entry, "the launch never stopped")
        self.assertEqual(entry["error_code"], "image_not_pulled")
        self.assertIn("Nothing was downloaded", entry["error"])
        self.assertIn("--pull", entry["error_next"][0])
        self.assertFalse([c for c in docker.called() if c.startswith("pull")])

    def test_missing_image_is_pulled_with_visible_progress_then_run(self):
        rid, docker = self._launch()
        entry = self._entry(rid)
        seen = _wait(lambda: (entry.get("pull") or {}).get("finished") and entry, 10)
        self.assertIsNotNone(seen, "the pull never finished")
        pull = entry["pull"]
        self.assertEqual(pull["pct"], 100)
        self.assertEqual((pull["layers_done"], pull["layers_total"]), (2, 2))
        self.assertEqual(pull["label"], "openvino/model_server:2026.4.1-gpu@sha256:a928903fe429…")
        self.assertIn("first launch of a recipe downloads its engine image", pull["note"])
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        launched = [c for c in docker.called() if not c.startswith("inspect")]  # status polls aside
        self.assertEqual([c.split(" ")[0] for c in launched], ["image", "info", "pull", "run"])
        self.assertEqual(docker.called()[2], f"pull {IMAGE}")
        self.assertIn("ENGINE STARTED", entry["log_tail"])  # the pull lines are in the log, the run came after
        log = open(entry["log"]).read()
        self.assertLess(log.index("Pulling engine image"), log.index("aaa111bbb222: Pull complete"))
        self.assertLess(log.index("aaa111bbb222: Pull complete"), log.index("ENGINE STARTED"))
        self.assertTrue(log.startswith("docker run --rm"))  # the command leads, then what happened

    def test_pull_progress_is_published_while_downloading(self):
        rid, docker = self._launch()
        entry = self._entry(rid)
        self.assertIsNotNone(_wait(lambda: entry.get("pull")), "the pull never started")
        # the published state while the pull runs: the phase and the progress
        self.assertIsNone(_wait(lambda: entry["pull"]["finished"], 0.6), "the fake pull was too fast to observe")
        public = next(e for e in runtime.servers_snapshot() if e["id"] == rid)
        self.assertEqual((public["status"], public["phase"]), ("starting", "pulling image"))
        self.assertIn("layers", public["pull"]["detail"])
        self.assertIsNotNone(self._wait_exited(rid))

    def test_present_image_is_not_pulled(self):
        rid, docker = self._launch({"FAKE_IMAGE": "1"})
        self.assertIsNotNone(self._wait_exited(rid))
        launched = [c for c in docker.called() if not c.startswith("inspect")]  # status polls aside
        self.assertEqual([c.split(" ")[0] for c in launched], ["image", "run"])
        self.assertNotIn("pull", self._entry(rid))

    def test_locally_built_image_is_refused_with_its_build_hint(self):
        rid, docker = self._launch(hint="Build it here: docker build -t x .")
        self.assertTrue(_wait(lambda: self._entry(rid)["status"] == "exited", 10))
        entry = self._entry(rid)
        self.assertEqual(entry["error_code"], "image_missing")
        self.assertEqual(entry["error"], f"Engine image is not on this machine: {IMAGE}. Build it here: docker build -t x .")
        self.assertEqual(entry["error_next"], ["Build it here: docker build -t x ."])
        self.assertEqual([c.split(" ")[0] for c in docker.called()], ["image"])  # never pulled, never run

    def test_pull_refused_by_docker_permissions(self):
        rid, docker = self._launch({"FAKE_PULL": "permission"})
        self.assertTrue(_wait(lambda: self._entry(rid)["status"] == "exited", 10))
        entry = self._entry(rid)
        self.assertEqual(entry["error_code"], "docker_permission")
        self.assertEqual(entry["error_title"], "Docker does not allow this user")
        self.assertEqual(entry["socket"], "/run/le-test/docker.sock")
        self.assertEqual([c.split(" ")[0] for c in docker.called()][:4], ["image", "info", "pull"])
        self.assertIn("/run/le-test/docker.sock", entry["error"])

    def test_pull_runs_out_of_disk(self):
        rid, docker = self._launch({"FAKE_PULL": "disk"})
        self.assertTrue(_wait(lambda: self._entry(rid)["status"] == "exited", 10))
        entry = self._entry(rid)
        self.assertEqual(entry["error_code"], "disk_full")
        self.assertIn("The disk filled up", entry["error"])
        self.assertTrue(any("b70 storage" in s for s in entry["error_next"]))

    def test_stop_during_the_pull_cancels_the_download(self):
        rid, docker = self._launch({"FAKE_PULL": "hang"})
        entry = self._entry(rid)
        self.assertIsNotNone(_wait(lambda: docker.pid_file.exists(), 10), "the pull never started")
        pid = int(docker.pid_file.read_text())
        self.assertTrue(runtime.stop_server(rid))
        self.assertEqual(entry["status"], "stopped")
        self.assertTrue(_wait(lambda: not runtime._pid_alive(pid), 10), "the pull client was not killed")
        time.sleep(0.3)
        self.assertNotIn("run --rm", docker.called())

    def test_docker_missing_when_the_launch_starts(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-nodocker", port), _built("le-nodocker", port)
        with mock.patch.dict(os.environ, {"PATH": str(support_env.EMPTY_BIN)}):
            rid = runtime.launch(cfg, built)
            self.assertTrue(_wait(lambda: runtime.RUNNING[rid]["status"] == "exited", 10))
            self.assertEqual(runtime.RUNNING[rid]["error_code"], "docker_missing")
        self.assertFalse(runtime.RUNNING[rid].get("pull"))

    def test_pull_progress_parser(self):
        progress = le.PullProgress("x:1")
        self.assertEqual(progress.as_dict()["detail"], "asking Docker for the image")
        A, B = "aaa111bbb222", "ccc333ddd444"
        progress.feed(f"1: Pulling from vllm/vllm-openai-xpu\n{A}: Pulling fs layer\n{B}: Pulling fs layer\n")
        self.assertEqual((len(progress.layers), progress.pct), (2, None))
        self.assertEqual(progress.detail, "0 of 2 layers complete")
        # a terminal redraws one line with carriage returns: only the last frame counts
        progress.feed(f"{A}: Downloading [=>] 100MB/300MB\r")
        self.assertIsNone(progress.pct)  # one layer's size is still unknown
        progress.feed(f"{A}: Downloading [=====>] 250MB/300MB\r\n{B}: Downloading [===>] 400MB/500MB\r\n")
        self.assertEqual(progress.pct, round(650 / 800 * 100))
        self.assertIn("downloaded", progress.detail)
        progress.feed(f"{A}: Pull complete\n{B}: Pull complete\nStatus: Downloaded newer image for x:1\n")
        self.assertEqual(progress.pct, 100)
        self.assertEqual(progress.as_dict()["detail"], "Downloaded newer image for x:1")
        # without byte totals: layers complete, or nothing at all
        plain = le.PullProgress("y")
        plain.feed(f"{A}: Pulling fs layer\n{B}: Pulling fs layer\n{A}: Download complete\n")
        self.assertIsNone(plain.pct)
        self.assertEqual(plain.detail, "0 of 2 layers complete")
        plain.feed(f"{A}: Pull complete\n")
        self.assertEqual(plain.pct, 50)
        self.assertEqual(plain.detail, "1 of 2 layers complete")


# ============================================================ 3. ports

class TestPortInUse(LauncherStateCase):
    def tearDown(self):
        self.doCleanups()
        super().tearDown()

    def _listen(self):
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        self.addCleanup(server.close)
        return server, server.getsockname()[1]

    def test_port_owner_names_the_listening_process(self):
        _server, port = self._listen()
        owner = le.port_owner(port)
        self.assertEqual(owner["pid"], os.getpid())
        self.assertIn("python", owner["name"].lower())

    def test_free_port_has_no_owner(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.assertIsNone(le.port_owner(port))

    def test_listening_inodes_from_a_fake_proc(self):
        root = TMP / "le-proc"
        (root / "net").mkdir(parents=True, exist_ok=True)
        (root / "net" / "tcp").write_text(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
            "   0: 0100007F:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 4242 1 x\n"
            "   1: 0100007F:1F41 00000000:0000 01 00000000:00000000 00:00000000 00000000  1000        0 4243 1 x\n")
        self.assertEqual(le.listening_inodes(8000, str(root)), {"4242"})  # 0A = LISTEN; 01 is not
        self.assertEqual(le.listening_inodes(8001, str(root)), set())

    def test_port_owner_from_a_fake_proc(self):
        root = TMP / "le-proc-owner"
        (root / "net").mkdir(parents=True, exist_ok=True)
        (root / "net" / "tcp").write_text(
            "header\n   0: 0100007F:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 777\n")
        for pid, target in ((1, "socket:[999]"), (42, "socket:[777]"), (43, "socket:[777]")):
            (root / str(pid) / "fd").mkdir(parents=True)
            (root / str(pid) / "fd" / "3").symlink_to(target)
            (root / str(pid) / "comm").write_text(f"proc{pid}\n")
            (root / str(pid) / "cmdline").write_bytes(f"proc{pid}\0--flag\0".encode())
        (root / "43" / "comm").unlink()  # unreadable: still the owner, with a generic name
        self.assertEqual(le.port_owner(8000, str(root)), {"pid": 42, "name": "proc42", "cmd": "proc42 --flag"})
        (root / "42" / "fd" / "3").unlink()
        self.assertEqual(le.port_owner(8000, str(root)), {"pid": 43, "name": "a process", "cmd": "proc43 --flag"})

    def test_next_free_port_skips_taken_and_bound_ports(self):
        _server, bound = self._listen()
        nxt = le.next_free_port(bound - 1, runtime.port_free)
        self.assertNotEqual(nxt, bound)  # bound by this test: skipped
        self.assertGreater(nxt, bound)
        self.assertTrue(runtime.port_free(nxt))
        self.assertEqual(le.next_free_port(bound - 1, runtime.port_free, taken=range(bound, bound + 50)), None)
        self.assertEqual(le.next_free_port(65535, runtime.port_free), None)
        self.assertEqual(le.next_free_port(8000, lambda p: False), None)

    def test_message_for_a_foreign_process(self):
        failure = le.port_failure(8000, owner={"pid": 42, "name": "ollama"}, suggested=8001,
                                  model_id="qwen36-35b", engine="openvino")
        self.assertEqual(failure.code, "port_in_use")
        self.assertEqual(failure.message, "Port 8000 is in use by `ollama` (PID 42).")
        self.assertEqual(failure.next_step[-1], "Or launch on the next free port: `b70 launch qwen36-35b -e openvino --port 8001`.")
        self.assertEqual((failure.details["port"], failure.details["suggested_port"]), (8000, 8001))

    def test_message_for_a_launcher_server_and_a_loading_launch(self):
        holder = {"id": "qwen36-35b-openvino-8000", "model": "Qwen3.6-35B-A3B"}
        failure = le.port_failure(8000, holder=holder, suggested=8001, model_id="m", engine="openvino")
        self.assertEqual(failure.message, "Port 8000 is in use by an engine this launcher started (Qwen3.6-35B-A3B).")
        self.assertEqual(failure.next_step[:2], ["Open it instead: `b70 open 8000`.",
                                                 "Or stop it first: `b70 stop qwen36-35b-openvino-8000`."])
        loading = le.port_failure(8000, loading={"id": "m-openvino-8000"})
        self.assertEqual(loading.message, "Port 8000 is in use by m-openvino-8000, another launch that is still loading.")
        self.assertIn("`b70 logs m-openvino-8000 -f`", loading.next_step[0])

    def test_message_when_the_owner_cannot_be_found(self):
        failure = le.port_failure(8000, suggested=None)
        self.assertIn("could not be identified", failure.message)
        self.assertEqual(failure.next_step[-1], "No free port was found right after this one; pick one with `--port`.")
        custom = le.port_failure(8000, suggested=8001, model_id="__custom__", engine="llamacpp", path="/m/a.gguf")
        self.assertEqual(custom.next_step[-1], "Or launch on the next free port: `b70 launch /m/a.gguf -e llamacpp --port 8001`.")

    def test_launch_refuses_a_bound_port_and_names_this_process(self):
        _server, port = self._listen()
        cfg, built = _cfg("le-port", port), _built("le-port", port)
        with self.assertRaises(le.LaunchFailure) as caught:
            runtime.launch(cfg, built)
        failure = caught.exception
        self.assertEqual(failure.code, "port_in_use")
        self.assertEqual(failure.details["owner"]["pid"], os.getpid())
        self.assertNotEqual(failure.details["suggested_port"], port)
        self.assertIn(f"--port {failure.details['suggested_port']}", " ".join(failure.next_step))
        self.assertNotIn("le-port", runtime.RUNNING)
        self.assertIsInstance(failure, ValueError)  # the API's existing refusal path still catches it

    def test_launch_refuses_a_port_a_loading_entry_holds(self):
        port = support_env.free_port()
        runtime.RUNNING["holder"] = _entry("holder", "starting", port)
        cfg, built = _cfg("le-port2", port), _built("le-port2", port)
        with self.assertRaises(le.LaunchFailure) as caught:
            runtime.launch(cfg, built)
        self.assertEqual(caught.exception.code, "port_in_use")
        self.assertIn("still loading", caught.exception.message)
        self.assertTrue(any("`b70 logs holder -f`" in s for s in caught.exception.next_step))
        self.assertEqual(runtime.RUNNING["holder"]["status"], "starting")

    def test_launching_the_same_recipe_twice_says_it_is_already_running(self):
        port = support_env.free_port()
        runtime.RUNNING["le-dup"] = _entry("le-dup", "running", port)
        cfg, built = _cfg("le-dup", port), _built("le-dup", port)
        with self.assertRaises(le.LaunchFailure) as caught:
            runtime.launch(cfg, built)
        self.assertEqual(caught.exception.code, "already_running")
        self.assertIn("already running on port", caught.exception.message)
        self.assertEqual(caught.exception.next_step[0], f"Open it: `b70 open {port}`.")

    def test_dry_run_warns_with_the_next_free_port(self):
        _server, port = self._listen()
        cfg, built = _cfg("le-dry", port), _built("le-dry", port)
        cfg["dry_run"] = True
        runtime.launch(cfg, built)
        warning = " ".join(built["warnings"])
        self.assertIn(f"Port {port} is in use by `", warning)
        self.assertRegex(warning, r"The next free port is \d+\.")


# ============================================================ 4. GPUs

class TestGpuProblems(LauncherStateCase):
    DEVS = [{"render": "/dev/dri/renderD128", "b70": True, "accessible": True, "busy": True,
             "busy_by": "vllm (PID 4321)", "label": "Arc Pro B70 · 0b:00.0"},
            {"render": "/dev/dri/renderD129", "b70": True, "accessible": True, "busy": False,
             "busy_by": "", "label": "Arc Pro B70 · 0f:00.0"}]

    def _check(self, devices=None, foreign=()):
        return {"devices": devices if devices is not None else self.DEVS, "foreign": list(foreign),
                "blockers_by_kind": {"native": [], "docker": [], "exl3": []}, "blocker_info": {}}

    def _launch(self, cfg, built, check):
        with mock.patch.object(http_api.builders, "build", return_value=built), \
                mock.patch.object(http_api.runtime, "preflight", return_value=check), \
                mock.patch.object(http_api.harness, "harness_line", return_value=""), \
                mock.patch.object(http_api.hardware, "CLIENT_CACHE", {"ts": 0}), \
                mock.patch.object(http_api.hardware, "PREFLIGHT_CACHE", {"ts": 0}):
            return http_api._launch(cfg)

    def test_a_missing_image_is_asked_about_before_anything_starts(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-img", port, gpus=(1,)), _built("le-img", port, gpus=(1,))  # card 1 is free
        with mock.patch.object(http_api.runtime, "image_present", return_value=False), \
                mock.patch.object(http_api.runtime, "launch") as launch:
            body, status = self._launch(cfg, built, self._check())
            self.assertEqual((status, body["error_code"]), (409, "image_not_pulled"))
            self.assertEqual(body["error_next"][0],
                             "Download it and launch: `b70 launch qwen36-35b -e openvino --pull`")
            launch.assert_not_called()
            launch.return_value = "le-img"
            body, status = self._launch(dict(cfg, pull=True), built, self._check())
        self.assertEqual(status, 200, body)
        launch.assert_called_once()

    def test_busy_gpu_names_the_workload_and_a_free_card(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-gpu", port, gpus=(0,)), _built("le-gpu", port, gpus=(0,))
        check = self._check(foreign=[{"id": "pid:4321", "gpus": [0], "kind": "process"}])
        body, status = self._launch(cfg, built, check)
        self.assertEqual(status, 409)
        self.assertEqual(body["error_code"], "gpu_busy")
        self.assertEqual(body["error"], "GPU 0 is in use by vllm (PID 4321).")
        self.assertEqual(body["error_next"], ["Stop it first: `b70 stop pid:4321`. "
                                              "Or use a free card: `b70 launch qwen36-35b -e openvino --gpus 1`."])
        self.assertEqual(body["id"], "le-gpu")
        self.assertEqual(body["failures"][0]["error_title"], "That GPU is already in use")

    def test_busy_gpu_held_by_a_launcher_server(self):
        port = support_env.free_port()
        runtime.RUNNING["other"] = _entry("other", "running", support_env.free_port(), gpus=[0], native=False)
        cfg, built = _cfg("le-gpu2", port, gpus=(0,)), _built("le-gpu2", port, gpus=(0,))
        body, status = self._launch(cfg, built, self._check())
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "GPU 0 is in use by other, an engine this launcher started.")
        self.assertEqual(body["error_next"], ["Stop it first: `b70 stop other`. "
                                              "Or use a free card: `b70 launch qwen36-35b -e openvino --gpus 1`."])

    def test_busy_with_no_free_card_says_so(self):
        devs = [dict(d, busy=True, busy_by="x (PID 1)") for d in self.DEVS]
        port = support_env.free_port()
        cfg, built = _cfg("le-gpu3", port), _built("le-gpu3", port)
        body, _status = self._launch(cfg, built, self._check(devs))
        self.assertTrue(body["error_next"][0].endswith("No other Arc Pro B70 is free right now."))

    def test_missing_not_b70_and_locked_cards(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-gpu4", port, gpus=(5,)), _built("le-gpu4", port, gpus=(5,))
        body, status = self._launch(cfg, built, self._check())
        self.assertEqual((status, body["error_code"]), (409, "gpu_missing"))
        self.assertIn("GPU 5 does not exist. This computer has 2 GPUs (numbered 0 to 1).", body["error"])
        other = [dict(self.DEVS[0], b70=False, busy=False, label="Intel Graphics")]
        body, _ = self._launch(*self._port("le-gpu5", 0), self._check(other))
        self.assertEqual(body["error_code"], "gpu_not_b70")
        self.assertEqual(body["error"], "GPU 0 (Intel Graphics) is not an Arc Pro B70. Only a B70 can launch.")
        locked = [dict(self.DEVS[0], accessible=False, busy=False)]
        body, _ = self._launch(*self._port("le-gpu6", 0), self._check(locked))
        self.assertEqual(body["error_code"], "gpu_no_access")
        self.assertTrue(any("render,video" in s for s in body["error_next"]))

    def _port(self, rid, gpu):
        port = support_env.free_port()
        return _cfg(rid, port, gpus=(gpu,)), _built(rid, port, gpus=(gpu,))

    def test_preflight_blockers_come_back_as_failures(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-blocked", port), _built("le-blocked", port)
        docker = le.docker_permission(sock="/run/docker.sock", group="docker", state="no", user="alice")
        gpu = le.gpu_not_b70(0, "Intel Graphics")
        check = {"devices": [], "blockers_by_kind": {"native": [str(gpu)], "docker": [str(gpu), str(docker)], "exl3": []},
                "blocker_info": {"native": [gpu.as_dict()], "docker": [gpu.as_dict(), docker.as_dict()],
                                 "exl3": [gpu.as_dict()], "all": [gpu.as_dict(), docker.as_dict()]}}
        body, status = self._launch(cfg, built, check)
        self.assertEqual(status, 409)
        self.assertEqual((body["error_code"], body["error_title"]), ("blocked", "Launch blocked"))
        self.assertEqual([f["error_code"] for f in body["failures"]], ["gpu_not_b70", "docker_permission"])
        self.assertTrue(any("sudo usermod -aG docker $USER" in s for s in body["error_next"]))
        # exactly one blocker: its fields are at the top level
        check["blocker_info"]["docker"] = [docker.as_dict()]
        check["blockers_by_kind"]["docker"] = [str(docker)]
        body, _ = self._launch(cfg, built, check)
        self.assertEqual(body["error_code"], "docker_permission")

    def test_model_not_downloaded(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-model", port), dict(_built("le-model", port), detected=False)
        body, status = self._launch(cfg, built, self._check([dict(self.DEVS[1])]))
        self.assertEqual(status, 409)
        self.assertEqual(body["error_code"], "model_missing")
        self.assertEqual(body["error_next"][0], "Download it: `b70 download qwen36-35b -e openvino`.")
        self.assertTrue(body["error_next"][1].startswith("Or point a model folder"))

    def test_runtime_refusal_keeps_its_fields_in_the_answer(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-refused", port), _built("le-refused", port)
        with mock.patch.object(http_api.runtime, "launch", side_effect=le.gpu_busy(0, owner="other", model_id="qwen36-35b", engine="openvino")):
            body, status = self._launch(cfg, built, self._check())
        self.assertEqual((status, body["error_code"], body["id"]), (409, "gpu_busy", "le-refused"))

    def test_launch_refuses_a_card_another_tracked_server_holds(self):
        port = support_env.free_port()
        runtime.RUNNING["holder"] = _entry("holder", "starting", support_env.free_port(), gpus=[0, 1])
        cfg, built = _cfg("le-held", port, gpus=(1,)), _built("le-held", port, gpus=(1,))
        with self.assertRaises(le.LaunchFailure) as caught:
            runtime.launch(cfg, built)
        self.assertEqual(caught.exception.code, "gpu_busy")
        self.assertEqual(caught.exception.message, "GPU 1 is in use by holder, an engine this launcher started.")
        self.assertEqual(caught.exception.next_step, ["Stop it first: `b70 stop holder`. "
                                                      "Or pick another card with `--gpus`; `b70 status` lists the cards."])

    def test_build_error_dict_becomes_the_failure(self):
        failure = runtime.built_failure({"error": "GPU 9 does not exist.", "error_code": "gpu_missing",
                                         "error_title": "That GPU does not exist", "error_next": ["Pick one."]})
        self.assertEqual((failure.code, failure.message, failure.next_step), ("gpu_missing", "GPU 9 does not exist.", ["Pick one."]))
        plain = runtime.built_failure({"error": "plain old build error"})
        self.assertIsInstance(plain, ValueError)
        self.assertNotIsInstance(plain, le.LaunchFailure)
        self.assertEqual(str(plain), "plain old build error")


# ============================================================ 5. engine exits

class TestEngineStopped(LauncherStateCase):
    def tearDown(self):
        self.doCleanups()
        super().tearDown()

    def _classify(self, log, exitcode=1, **kw):
        args = dict(model_id="qwen36-35b", engine="openvino", ctx=65536, port=8000, downloadable=True,
                    rid="qwen36-35b-openvino-8000")
        args.update(kw)
        return le.classify_exit(exitcode, log, **args)

    def test_out_of_gpu_memory(self):
        log = ("docker run --rm x\nINFO Starting\nTraceback (most recent call last):\n  File \"/src/main.py\", line 3, in <module>\n"
               "    raise\nRuntimeError: [GPU] out of memory: allocating 4.1 GiB for weights\nLoading model failed\n")
        failure = self._classify(log, skip=len("docker run --rm x") + 1)
        self.assertEqual((failure.code, failure.title), ("oom", "The engine ran out of memory"))
        self.assertEqual(failure.message, "The engine ran out of memory while loading. It could not get enough GPU memory.")
        self.assertEqual(failure.next_step[0], "Launch with a smaller context: `b70 launch qwen36-35b -e openvino --ctx 32768 --port 8000`.")
        self.assertEqual(failure.details["memory"], "gpu")
        self.assertEqual(failure.details["exitcode"], 1)
        # not the command line, not the traceback: the lines that say what happened
        self.assertEqual(failure.details["log_tail"], ["INFO Starting",
                                                       "RuntimeError: [GPU] out of memory: allocating 4.1 GiB for weights",
                                                       "Loading model failed"])

    def test_out_of_system_memory_and_kill(self):
        failure = self._classify("ggml_backend_sycl_host_buffer_type_alloc_buffer: failed to allocate host buffer\n")
        self.assertEqual(failure.details["memory"], "system")
        killed = self._classify("", 137)
        self.assertEqual(killed.code, "engine_killed")
        self.assertIn("ran out of RAM, not of GPU memory", killed.message)
        self.assertTrue(any("journalctl -k" in s for s in killed.next_step))
        self.assertEqual(self._classify("", -9).code, "engine_killed")

    def test_bad_flag_names_the_option(self):
        failure = self._classify("usage: vllm serve ...\nvllm serve: error: unrecognized arguments: --no-such-flag\n", 2)
        self.assertEqual((failure.code, failure.title), ("bad_flag", "The engine rejected an option"))
        self.assertEqual(failure.message, "The engine did not accept option `--no-such-flag` and stopped while loading.")
        self.assertTrue(any("--extra" in s for s in failure.next_step))
        self.assertEqual(self._classify("llama-server: error: unknown argument: --ctx-size\n").details["cause"],
                         "llama-server: error: unknown argument: --ctx-size")
        self.assertEqual(self._classify("ValueError: EngineCore failed to start\n").code, "engine_exited")

    def test_missing_model_file_points_at_the_download(self):
        failure = self._classify("FileNotFoundError: [Errno 2] No such file or directory: '/models/model/config.json'\n")
        self.assertEqual(failure.code, "file_missing")
        self.assertEqual(failure.message, "A model file is missing: /models/model/config.json.")
        self.assertEqual(failure.next_step[0], "Download it: `b70 download qwen36-35b -e openvino`.")
        self.assertIn("failed to load model from: /models/Qwen.gguf", self._classify(
            "llama_model_loader: failed to load model from: /models/Qwen.gguf\n").details["log_tail"][0])
        other = self._classify("No such file or directory: '/opt/engine/libx.so'\n")
        self.assertEqual(other.message, "A file the engine needs is missing: /opt/engine/libx.so.")
        self.assertFalse(any("b70 download" in s for s in other.next_step))

    def test_gpu_not_visible_port_taken_and_permission(self):
        gpu = self._classify("RuntimeError: Native API failed. Call returned 'PI_ERROR_DEVICE_NOT_FOUND'\n")
        self.assertEqual(gpu.code, "gpu_unavailable")
        self.assertEqual(gpu.message, "The engine could not see the GPU from inside its container while loading.")
        port = self._classify("ERROR: [Errno 98] error while attempting to bind on address ('0.0.0.0', 8000): address already in use\n")
        self.assertEqual(port.code, "port_in_use")
        self.assertEqual(port.details["port"], 8000)
        perm = self._classify("llama_model_load: failed to open /models/a.gguf: Permission denied\n")
        self.assertEqual(perm.code, "file_permission")
        device = self._classify("open: /dev/dri/renderD129: No such file or directory\n")
        self.assertEqual(device.code, "gpu_unavailable")

    def test_crash_by_signal_or_assertion(self):
        crash = self._classify("INFO loading\n", 139)
        self.assertEqual(self._classify("INFO loading\n", -11).code, "engine_crash")
        self.assertEqual((crash.code, crash.message), ("engine_crash", "The engine crashed while loading (segmentation fault)."))
        self.assertEqual(self._classify("GGML_ASSERT(offs <= 0x01000000) failed\n").code, "engine_crash")
        what = self._classify("terminate called after throwing an instance of 'std::runtime_error'\n  what():  bad model\n")
        self.assertEqual(what.code, "engine_crash")
        self.assertIn("It reported: bad model", what.message)
        self.assertEqual(what.details["what"], "bad model")

    def test_docker_daemon_errors(self):
        port = self._classify("docker: Error response from daemon: driver failed programming external connectivity on endpoint x "
                              "(abc): Bind for 127.0.0.1:8000 failed: port is already allocated\n", 125)
        self.assertEqual(port.code, "port_in_use")
        runtime_problem = self._classify("docker: Error response from daemon: could not select device driver \"\" with capabilities: [[gpu]]\n", 125)
        self.assertEqual(runtime_problem.code, "docker_gpu_runtime")
        self.assertIn("GPU container runtime", runtime_problem.message)
        daemon = self._classify("docker: Error response from daemon: OCI runtime create failed: no such file or directory\n", 125)
        self.assertEqual(daemon.code, "docker_error")
        self.assertEqual(daemon.message, "Docker could not start the engine. Docker said: OCI runtime create failed: no such file or directory")
        command = self._classify("", 127)
        self.assertEqual((command.code, command.message), ("docker_error", "The engine image could not run its command while loading (exit code 127)."))
        self.assertEqual(self._classify("docker: permission denied while trying to connect to the Docker daemon socket at "
                                        "unix:///var/run/docker.sock: dial unix /var/run/docker.sock: connect: permission denied\n", 125).code,
                         "docker_permission")

    def test_unknown_cause_shows_the_tail_and_says_so(self):
        failure = self._classify("docker run x\nINFO a\nINFO b\nsomething odd happened\n", skip=len("docker run x") + 1)
        self.assertEqual(failure.code, "engine_exited")
        self.assertIn("cannot tell why from its log", failure.message)
        self.assertEqual(failure.next_step, ["Read the full log: `b70 logs qwen36-35b-openvino-8000`."])
        self.assertEqual(failure.details["log_tail"], ["INFO a", "INFO b", "something odd happened"])
        after = self._classify("INFO serving\nKilled by something else\n", 1, while_loading=False)
        self.assertEqual((after.code, after.title), ("engine_stopped", "The engine stopped"))
        self.assertNotIn("while loading", after.message)
        self.assertIn("The engine stopped with exit code 1 and the launcher cannot tell why", after.message)

    def test_log_tail_rules(self):
        text = "docker run \\\n    --rm x\n" + "\n".join(f"line {i}" for i in range(20)) + "\n"
        tail = le.log_tail(text, skip=len("docker run \\\n    --rm x") + 1)
        self.assertEqual(tail, [f"line {i}" for i in range(12, 20)])  # the last 8, never the command
        # carriage-return redraws keep only the last frame; tqdm bars and traceback headers go
        redraw = "aaa: Downloading [=>       ]  10.5MB/100MB\raaa: Downloading [=========> ]  80.0MB/100MB\r\n"
        self.assertEqual(le.log_tail(redraw), ["aaa: Downloading [=========> ]  80.0MB/100MB"])
        self.assertEqual(le.log_tail(" 45%|████      | 9/20 [00:12<00:15, 1.3s/it]\nTraceback (most recent call last):\n"), [])
        long = "x" * 1000 + "\nend\n"
        self.assertEqual(len(le.log_tail(long)[0]), le.LOG_TAIL_WIDTH)
        # the cause line is kept even when 8 later lines would push it out
        cause, later = "the cause line", "\n".join(f"later {i}" for i in range(8))
        self.assertEqual(le.log_tail(cause + "\n" + later + "\n", cause)[0], "the cause line")
        self.assertEqual(le.log_tail(cause + "\n" + later + "\n", cause)[-1], "later 6")
        self.assertEqual(le.log_tail("\x1b[31mred\x1b[0m text\n"), ["red text"])

    def _stopped_entry(self, log_text, returncode=None, container=None):
        rid = "le-stopped"
        entry = _entry(rid, "starting", support_env.free_port(), native=True, cmd="docker run --rm x", image="")
        entry["log"] = str(TMP / "le-stopped.log")
        open(entry["log"], "w").write(log_text)
        if returncode is not None:
            child = subprocess.Popen([sys.executable, "-c", f"raise SystemExit({returncode})"])
            child.wait(timeout=10)
            entry["proc"] = child
            entry["native"] = False
        runtime.RUNNING[rid] = entry
        self.addCleanup(runtime.RUNNING.pop, rid, None)
        patcher = mock.patch("b70launcher.telemetry.record_usage")
        patcher.start()
        self.addCleanup(patcher.stop)
        return entry

    def test_snapshot_classifies_a_container_that_died_while_loading(self):
        log = "docker run --rm x\nINFO Starting\nRuntimeError: [GPU] out of memory: allocating 4.1 GiB\nLoading model failed\n"
        entry = self._stopped_entry(log, returncode=1)
        public = _wait(lambda: next((e for e in runtime.servers_snapshot() if e["id"] == "le-stopped" and e["status"] == "exited"), None))
        self.assertIsNotNone(public)
        self.assertEqual((public["error_code"], public["exitcode"]), ("oom", 1))
        self.assertEqual(public["error_title"], "The engine ran out of memory")
        self.assertEqual(public["log_tail"], ["INFO Starting", "RuntimeError: [GPU] out of memory: allocating 4.1 GiB", "Loading model failed"])
        self.assertTrue(any("b70 logs le-stopped" in s for s in public["error_next"]))
        self.assertFalse(public["ready"])
        # classified once: later ticks do not re-read or change it
        public2 = next(e for e in runtime.servers_snapshot() if e["id"] == "le-stopped")
        self.assertEqual(public2["log_tail"], public["log_tail"])

    def test_snapshot_reports_a_container_exit_code(self):
        entry = self._stopped_entry("docker run --rm x\nINFO loading\n")
        entry.update(cname="b70-le-stopped", native=False)
        with mock.patch.object(runtime, "docker_containers_status",
                               return_value={"b70-le-stopped": {"running": False, "status": "exited", "exitcode": 137, "object": {}}}):
            public = _wait(lambda: next((e for e in runtime.servers_snapshot() if e["id"] == "le-stopped" and e["status"] == "exited"), None))
        self.assertEqual(public["error_code"], "engine_killed")
        self.assertEqual(entry["exitcode"], 137)

    def test_container_oom_at_launch_time_end_to_end(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-oom", port), _built("le-oom", port)
        with _Docker(FAKE_IMAGE="1", FAKE_RUN="oom") as docker:
            rid = runtime.launch(cfg, built)
            public = _wait(lambda: next((e for e in runtime.servers_snapshot() if e["id"] == rid and e["status"] == "exited"), None))
        self.assertEqual(public["error_code"], "oom")
        self.assertIn("RuntimeError: [GPU] out of memory: allocating 4.1 GiB for weights", public["log_tail"])
        launched = [c for c in docker.called() if not c.startswith("inspect")]  # status polls aside
        self.assertEqual([c.split(" ")[0] for c in launched], ["image", "run"])

    def test_container_rejecting_a_flag_at_launch_time_end_to_end(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-flag", port), _built("le-flag", port)
        with _Docker(FAKE_IMAGE="1", FAKE_RUN="badflag") as docker:
            rid = runtime.launch(cfg, built)
            public = _wait(lambda: next((e for e in runtime.servers_snapshot() if e["id"] == rid and e["status"] == "exited"), None))
        self.assertEqual(public["error_code"], "bad_flag")
        self.assertEqual(public["exitcode"], 2)
        self.assertIn("`--no-such-flag`", public["error"])

    def test_spawn_failure_for_a_missing_binary(self):
        port = support_env.free_port()
        cfg, built = _cfg("le-bin", port), _built("le-bin", port, native=True, image="/nowhere/llama-server")
        with mock.patch.dict(os.environ, {"PATH": str(support_env.EMPTY_BIN)}):
            rid = runtime.launch(cfg, built)
            public = _wait(lambda: next((e for e in runtime.servers_snapshot() if e["id"] == rid and e["status"] == "exited"), None))
        self.assertEqual(public["error_code"], "file_missing")
        self.assertIn("/opt/llama-server", public["error"])
        self.assertIn("llama_bin", public["error_next"][0])

    def test_exl3_stack_failures(self):
        sudo = runtime._exl3_failure(RuntimeError("sudo: a password is required"))
        self.assertEqual(sudo.code, "sudo_required")
        self.assertTrue(any("sudo -n true" in s for s in sudo.next_step))
        other = runtime._exl3_failure(RuntimeError("EXL3 Docker startup timed out; inspect exl3-stack.log. State was retained."))
        self.assertEqual(other.code, "exl3_stack")
        self.assertEqual(other.message, "EXL3 Docker startup timed out; inspect exl3-stack.log. State was retained.")
        self.assertTrue(any("exl3-stack.log" in s for s in other.next_step))


# ============================================================ 6. load timeout

class TestLoadTimeout(LauncherStateCase):
    def test_timeout_with_a_measured_load(self):
        entry = {"id": "qwen36-35b-openvino-8000", "model_id": "qwen36-35b", "engine": "openvino", "kind": "ovms",
                 "load_expected_s": 250.0, "load_last_s": 240.0, "status": "starting"}
        failure = le.load_timeout(entry, waited=900)
        self.assertEqual(failure.code, "load_timeout")
        self.assertEqual(failure.title, "The model is still loading")
        self.assertEqual(failure.message, "The engine is still loading the model after 15m 0s. "
                                          "On this computer this recipe usually loads in about 4m 10s (last time 4m 0s).")
        self.assertEqual(failure.next_step[0], "Keep waiting: `b70 launch qwen36-35b -e openvino --attach` "
                                               "(add `--timeout 1800` to wait longer).")
        self.assertIn("`b70 logs qwen36-35b-openvino-8000 -f`", failure.next_step[1])
        self.assertEqual(failure.next_step[2], "Or stop it: `b70 stop qwen36-35b-openvino-8000`.")
        self.assertEqual(failure.details["elapsed_s"], 900)

    def test_timeout_without_a_measured_load_during_a_pull_and_for_a_custom_artifact(self):
        entry = {"id": "x", "model_id": "x", "engine": "vllm", "kind": "vllm-tp2", "status": "starting"}
        failure = le.load_timeout(entry, waited=900)
        self.assertIn("no measured load time", failure.message)
        self.assertIn("First load compiles kernels", failure.message)
        self.assertTrue(failure.next_step[0].startswith("Keep waiting: `b70 launch x -e vllm --attach`"))
        entry["pull"] = {"image": "a/b:1", "label": "a/b:1", "finished": None, "detail": "3 of 12 layers complete"}
        self.assertEqual(le.load_timeout(entry, waited=300).message,
                         "The engine is still downloading the engine image a/b:1 (3 of 12 layers complete) after 5m 0s. "
                         "The launcher has no measured load time for this recipe on this computer yet. "
                         "First load compiles kernels: usually several minutes; later loads are faster.")
        self.assertEqual(le.load_timeout(entry, waited=1).next_step[-1], "Or stop it: `b70 stop x`.")
        self.assertEqual(le.load_timeout({"id": "", "status": "starting"}, waited=5).next_step, [])

    def test_slow_load_thresholds(self):
        now = time.time()
        entry = _entry("le-slow", "starting", support_env.free_port(), launch_ts=now - 200, ready_at=None)
        self.assertIsNone(le.slow_load(entry, now))  # no history: 200s is within the default wait
        self.assertEqual(le.slow_load(dict(entry, load_expected_s=40.0), now).code, "load_slow")
        self.assertIsNone(le.slow_load(dict(entry, load_expected_s=400.0), now))
        self.assertIsNone(le.slow_load(dict(entry, status="running"), now + 10_000))
        self.assertIsNone(le.slow_load({}, now))
        slow = le.slow_load(dict(entry, load_expected_s=40.0), now)
        self.assertEqual(slow.message, "This load has taken 3m 20s. On this computer this recipe usually loads in about 40s.")
        self.assertEqual(slow.next_step[1], "Or stop it: `b70 stop le-slow`.")

    def test_public_entry_carries_the_slow_note_and_first_load_note(self):
        now = time.time()
        entry = _entry("le-public", "starting", support_env.free_port(), launch_ts=now - 2000, load_expected_s=60.0)
        runtime.RUNNING["le-public"] = entry
        public = runtime._public(entry)
        self.assertEqual(public["slow_load"]["error_code"], "load_slow")
        self.assertEqual(public["first_load_note"], le.first_load_note("ovms"))
        entry["pull"] = {"image": "a/b:1", "finished": None}
        self.assertEqual(runtime._public(entry)["phase"], "pulling image")
        entry["pull"]["finished"] = now
        self.assertEqual(runtime._public(entry)["phase"], "loading weights")
        self.assertNotIn("slow_load", runtime._public(_entry("le-fast", "starting", support_env.free_port())))


# ============================================================ CLI

class FakeClient:
    """What `b70 launch` needs from the daemon: scripted state answers and a
    launch POST it can refuse with the daemon's failure body."""

    def __init__(self, running, bodies=None, refuse=None):
        self.running = running if isinstance(running, list) and running and isinstance(running[0], list) else [running]
        self.bodies = list(bodies or [])
        self.refuse = refuse
        self.posts = []
        self.gets = 0

    def get(self, path, timeout=None):
        if path == "/api/state":
            self.gets += 1
            running = self.running[min(self.gets - 1, len(self.running) - 1)]
            return {"recipes": catalog.RECIPES, "running": running,
                    "preflight": {"devices": [], "default": {"gpus": [0]}}}
        if path == "/api/scan":
            return {"matches": {}}
        return {}

    def post(self, path, obj=None, timeout=None):
        self.posts.append((path, obj))
        if self.refuse:
            error = cli.CliError(self.refuse["error"])
            error.body = self.refuse
            raise error
        return self.bodies.pop(0) if self.bodies else {"id": "qwen36-35b-llamacpp-8000", "status": "starting"}


def _args(*extra):
    return cli.build_parser().parse_args(["launch", "qwen36-35b", "-e", "llamacpp", "--port", "8000", *extra])


def _global(**kw):
    base = dict(api="http://127.0.0.1:7570", token="t", json=False, quiet=True, no_autostart=True)
    base.update(kw)
    return argparse.Namespace(**base)


class TestCliRendersFailures(LauncherStateCase):
    def _run(self, client, *extra, json_mode=False):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "daemon_client", return_value=client), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(cli, "_JSON", json_mode):
            rc = cli.cmd_launch(_global(json=json_mode), _args(*extra))
        return rc, out.getvalue(), err.getvalue()

    def test_refused_launch_prints_title_message_and_steps(self):
        body = le.error_body(le.docker_permission(sock="/run/docker.sock", group="docker", state="no", user="alice"),
                             id="qwen36-35b-llamacpp-8000")
        rc, out, err = self._run(FakeClient([], refuse=body))
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("✗ Docker does not allow this user", err)
        self.assertIn("alice is not allowed to use it. /run/docker.sock belongs to the group `docker`", err)
        self.assertIn("→ Add your user to the group: `sudo usermod -aG docker $USER`", err)
        self.assertIn("→ Log out and back in.", err)
        self.assertIn("→ Check with `docker info`, then `b70 doctor`.", err)

    def test_several_blockers_are_printed_one_after_the_other_and_as_json(self):
        body = le.error_body([le.gpu_not_b70(0, "AMD Hawk"), le.docker_daemon_down("/run/docker.sock")], id="x")
        rc, _out, err = self._run(FakeClient([], refuse=body))
        self.assertEqual(rc, 1)
        self.assertEqual(err.count("✗ "), 2)
        self.assertIn("✗ No Arc Pro B70 was found", err)
        self.assertIn("✗ Docker is not running", err)
        rc, out, _err = self._run(FakeClient([], refuse=body), "--json", json_mode=True)
        doc = json.loads(out)
        self.assertEqual((rc, doc["ok"], doc["error_code"]), (1, False, "blocked"))
        self.assertEqual([f["error_code"] for f in doc["failures"]], ["gpu_not_b70", "docker_daemon_down"])
        self.assertEqual(doc["id"], "x")

    def test_engine_that_stopped_while_loading(self):
        failure = le.classify_exit(1, "docker run x\nINFO a\nRuntimeError: [GPU] out of memory: allocating 4 GiB\nboom\n",
                                   rid="qwen36-35b-llamacpp-8000", skip=len("docker run x") + 1)
        entry = {"id": "qwen36-35b-llamacpp-8000", "status": "exited", "exitcode": 1, **failure.as_dict()}
        rc, _out, err = self._run(FakeClient([entry]), "--no-test")
        self.assertEqual(rc, 1)
        self.assertIn("✗ The engine ran out of memory", err)
        self.assertIn("→ Free the card: `b70 status`", err)
        self.assertNotIn("--ctx", err)  # no context was sent, so none is suggested
        self.assertIn("── last log lines ──", err)
        self.assertIn("RuntimeError: [GPU] out of memory: allocating 4 GiB", err)
        self.assertNotIn("INFO a\n✗", err)
        rc, out, _err = self._run(FakeClient([entry]), "--no-test", "--json", json_mode=True)
        doc = json.loads(out)
        self.assertEqual((doc["ok"], doc["error_code"], doc["id"]), (False, "oom", "qwen36-35b-llamacpp-8000"))
        self.assertIn("RuntimeError: [GPU] out of memory: allocating 4 GiB", doc["log_tail"])
        self.assertNotIn("code", doc)  # `code` stays the numeric exit code elsewhere; the cause is error_code

    def test_timeout_says_how_long_how_long_usually_and_what_to_do(self):
        entry = {"id": "qwen36-35b-llamacpp-8000", "status": "starting", "model_id": "qwen36-35b", "engine": "llamacpp",
                 "kind": "gguf", "phase": "loading weights", "load_expected_s": 250.0, "launch_ts": time.time() - 900}
        rc, _out, err = self._run(FakeClient([[], [entry]]), "--timeout", "0", "--no-test")
        self.assertEqual(rc, 1)
        self.assertIn("✗ The model is still loading", err)
        self.assertIn("still loading the model after 0s. On this computer this recipe usually loads in about 4m 10s", err)
        self.assertIn("→ Keep waiting: `b70 launch qwen36-35b -e llamacpp --attach` (add `--timeout 1800` to wait longer).", err)
        self.assertIn("→ Or stop it: `b70 stop qwen36-35b-llamacpp-8000`.", err)

    def test_stopped_and_lost_entries(self):
        stopped = {"id": "qwen36-35b-llamacpp-8000", "status": "stopped"}
        rc, _out, err = self._run(FakeClient([stopped]), "--no-test")
        self.assertEqual(rc, 1)
        self.assertIn("✗ The launch was stopped", err)
        rc, _out, err = self._run(FakeClient([[]]), "--no-test", "--timeout", "0")
        self.assertEqual(rc, 1)
        self.assertIn("✗ The model is still loading", err)  # never seen: still a timeout, not a crash

    def test_attach_waits_for_an_engine_that_is_already_loading(self):
        entry = {"id": "qwen36-35b-llamacpp-8000", "status": "starting", "model_id": "qwen36-35b", "engine": "llamacpp",
                 "kind": "gguf", "phase": "loading weights", "launch_ts": time.time() - 5, "test": {"state": "passed"}}
        ready = dict(entry, status="running", endpoint="http://127.0.0.1:8000/v1", served_name="q", load_s=12.5)
        client = FakeClient([[entry], [entry], [ready]])
        rc, out, err = self._run(client, "--attach", "--json", json_mode=True)
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual((doc["ok"], doc["endpoint"], doc["load_s"]), (True, "http://127.0.0.1:8000/v1", 12.5))
        self.assertEqual(client.posts, [])  # waited for the existing launch, never posted a second one
        rc, out, _err = self._run(FakeClient([[entry]]), "--json", json_mode=True)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["already_running"], True)  # without --attach: the old short-circuit

    def test_wait_ready_surfaces_the_daemon_fields_unchanged(self):
        entry = {"id": "r", "status": "exited", "exitcode": 139, "error_code": "engine_crash",
                 "error_title": "The engine crashed", "error": "The engine crashed while loading (segmentation fault).",
                 "error_next": ["Launch again.", "Read the full log: `b70 logs r`."], "log_tail": ["boom"]}
        with self.assertRaises(cli.LaunchFailed) as caught:
            cli._wait_ready(FakeClient([entry]), "r", 5)
        self.assertEqual(caught.exception.failure, entry)
        self.assertEqual(str(caught.exception), entry["error"])
        with self.assertRaises(cli.LaunchFailed) as caught:
            cli._wait_ready(FakeClient([dict(entry, status="starting", error_code=None)]), "r", 0)
        self.assertEqual(caught.exception.failure["error_code"], "load_timeout")

    def test_load_note_and_status_word(self):
        pulling = {"status": "starting", "phase": "pulling image", "pull": {"label": "a/b:1", "pct": 42, "finished": None, "detail": "5 of 12 layers complete"}}
        self.assertEqual(cli._load_note(pulling), "pulling image a/b:1 42% · 5 of 12 layers complete")
        self.assertEqual(cli._load_note({"status": "starting", "phase": "loading weights"}), "loading weights")
        self.assertEqual(cli._load_note({"status": "starting", "phase": "loading weights", "slow_load": {"error": "x"}}), "loading weights · slower than usual")
        self.assertEqual(cli._status_word(pulling), "starting · pulling image 42%")
        self.assertEqual(cli._status_word({"status": "exited", "error_title": "The engine ran out of memory", "exitcode": 1}),
                         "exited · The engine ran out of memory")
        self.assertEqual(cli._status_word({"status": "running"}), "running")

    def test_doctor_prints_each_blocker_with_its_fix(self):
        st = {"version": "1", "api": "http://127.0.0.1:7598", "preflight": {"profile": {"cards": []}, "blockers": ["x"],
              "blocker_info": {"all": [{"error_code": "docker_daemon_down", "error_title": "Docker is not running",
                                        "error": "Nothing is listening at /run/docker.sock.",
                                        "error_next": ["Start Docker: `sudo systemctl start docker`."]}]}}, "scan": {}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with mock.patch.object(cli, "daemon_client", return_value=mock.Mock(api="http://127.0.0.1:7598", port=7598, get=lambda *a, **k: st)):
                rc = cli.cmd_doctor(_global(api="http://127.0.0.1:7598"), argparse.Namespace())
        self.assertEqual(rc, 0)
        self.assertIn(str(cli.token_file(7598)), out.getvalue())
        self.assertIn("✗ Docker is not running", out.getvalue())
        self.assertIn("→ Start Docker: `sudo systemctl start docker`.", out.getvalue())


if __name__ == "__main__":
    unittest.main()


class TestReviewFindings(unittest.TestCase):
    """Adversarial review of PR #34 (all reproduced before the fix)."""

    def test_engine_log_lines_are_never_read_as_an_image_download(self):
        for line in ("RuntimeError: [Errno 111] Connection refused while contacting 10.0.0.5:6379",
                     "OSError: [Errno 28] No space left on device",
                     "httpx.ConnectError: dial tcp 10.0.0.9:443: i/o timeout"):
            with self.subTest(line=line):
                log = "Status: Downloaded newer image for ghcr.io/x/y@sha256:abc\nloading weights\n" + line + "\n"
                failure = le.classify_exit(1, log, model_id="qwen36-35b", engine="openvino", image=IMAGE)
                self.assertNotIn(failure.code, ("network", "disk_full", "image_rate_limited",
                                                "image_not_found", "image_auth"))
                self.assertNotIn("download", failure.message.lower())

    def test_the_docker_client_line_still_names_docker(self):
        log = ("docker: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. "
               "Is the docker daemon running?\n")
        self.assertEqual(le.classify_exit(125, log, image=IMAGE).code, "docker_daemon_down")

    def test_commands_for_a_custom_file_use_its_quoted_path(self):
        path = "/home/al/my models/tiny.gguf"
        self.assertEqual(le.launch_cmd("__custom__", "llamacpp", "--port", 8001, path=path),
                         "`b70 launch '/home/al/my models/tiny.gguf' -e llamacpp --port 8001`")
        step = le.image_not_pulled(IMAGE, "__custom__", "llamacpp", path=path).next_step[0]
        self.assertIn("b70 launch '/home/al/my models/tiny.gguf' -e llamacpp --pull", step)
        self.assertNotIn("__custom__", step)
        entry = {"id": "x", "model_id": "__custom__", "engine": "llamacpp", "cfg": {"custom_path": path},
                 "launch_ts": time.time() - 30}
        steps = le.load_timeout(entry, waited=30).next_step
        self.assertTrue(any("--attach" in s and "'/home/al/my models/tiny.gguf'" in s for s in steps), steps)

    def test_no_docker_cli_is_one_problem_not_two_that_disagree(self):
        found = le.docker_problems(env={}, which=lambda name: None, sock="/run/no-docker-here.sock")
        self.assertEqual([f.code for f in found], ["docker_missing"])
