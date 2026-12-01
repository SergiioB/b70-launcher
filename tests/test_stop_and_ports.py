"""Stopping an engine, and what a stopped or half-stopped entry may still block.

Real-run defects these pin down (2x Arc Pro B70, v0.6.36):
- F7: a vLLM container took 15.2 s to exit; `b70 stop` said it failed although
  the container was gone (docker command bound of 15 s, and a 15 s CLI timeout);
- F8: the entry marked `stop_failed` kept its port and card, refused launches as
  "another launch that is still loading", and `b70 status` gave no way to clear it;
- F11: after a port was reused, `b70 test <id>` answered for the old, stopped
  entry on that port.

No Docker, GPU or network: `docker` is a stateful script on PATH in a temp dir
(a container is a file; `stop` sleeps, fails or removes it), pids are children
this module starts and reaps, and servers are loopback sockets.

Run:  cd b70-launcher && python3 -m unittest discover -s tests -v
"""
import argparse
import contextlib
import http.server
import io
import json
import os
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

from b70launcher import launch_errors, runtime
import cli

TMP = support_env.TMPROOT
LauncherStateCase = support_env.LauncherStateCase

# `inspect` answers from the state dir (a file per running container, like
# `docker inspect` of a live one; a missing file is "No such object"); `stop`
# follows FAKE_STOP: "slow" sleeps FAKE_SLEEP s then removes the container and
# exits 0, "gone-error" removes it but exits 1, "stuck" exits 1 and leaves it
# running. `rm` of a removed container is "No such container".
FAKE_DOCKER = r'''#!{python}
import json, os, subprocess, sys, time
args = sys.argv[1:]
state = os.environ["FAKE_STATE"]
mode = os.environ.get("FAKE_STOP", "slow")
if args and args[0] == "-H":
    args = args[2:]
cmd = args[0]
names = [a for a in args[1:] if not a.startswith("-") and not a.startswith("{{") and a not in ("5", "10")]
path = lambda n: os.path.join(state, n)
if cmd == "inspect":
    out = [n for n in names if os.path.exists(path(n))]
    for n in out:
        print(json.dumps({{"Name": "/" + n, "State": {{"Running": True, "Status": "running", "ExitCode": 0}}}}))
    if len(out) < len(names):
        sys.stderr.write("Error: No such object: " + names[-1] + "\n")
        sys.exit(1)
    sys.exit(0)
if cmd == "stop":
    name = names[-1]
    if mode == "stuck":
        sys.stderr.write("Error response from daemon: cannot stop container: " + name + ": device busy\n")
        sys.exit(1)
    # the "daemon": removes the container after FAKE_SLEEP s even if this client is killed
    wait = float(os.environ.get("FAKE_SLEEP", "0"))
    subprocess.Popen([sys.executable, "-c", "import os, sys, time\ntime.sleep(float(sys.argv[1]))\n"
                      "p = sys.argv[2]\nos.path.exists(p) and os.remove(p)", str(wait), path(name)],
                     start_new_session=True)
    time.sleep(wait)
    if mode == "gone-error":
        sys.stderr.write("Error response from daemon: container " + name + " exited while being stopped\n")
        sys.exit(1)
    sys.exit(0)
if cmd == "rm":
    name = names[-1]
    if os.path.exists(path(name)):
        sys.stderr.write("Error response from daemon: cannot remove a running container\n")
        sys.exit(1)
    sys.stderr.write("Error response from daemon: No such container: " + name + "\n")
    sys.exit(1)
sys.exit(1)
'''


class _Docker:
    def __init__(self, **env):
        self.dir = TMP / f"stopdocker-{time.time_ns()}"
        (self.dir / "state").mkdir(parents=True)
        script = self.dir / "docker"
        script.write_text(FAKE_DOCKER.format(python=sys.executable))
        script.chmod(0o755)
        self.env = {"PATH": f"{self.dir}{os.pathsep}{os.environ.get('PATH', '')}",
                    "FAKE_STATE": str(self.dir / "state")}
        self.env.update(env)

    def run(self, cname):
        (self.dir / "state" / cname).write_text("")

    def exists(self, cname):
        return (self.dir / "state" / cname).exists()

    def __enter__(self):
        self._patch = mock.patch.dict(os.environ, self.env)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


def _entry(rid, status, port, gpus=(1,), **extra):
    log = TMP / f"sp-{rid}.log"
    log.write_text("")
    entry = {"id": rid, "status": status, "model": "Nemotron", "model_id": "nemotron-35",
             "model_name": "Nemotron", "served_name": "nemotron", "engine": "vllm-dflash", "kind": "vllm",
             "cfg": {"no_test": True}, "test": {"state": "passed"}, "cname": "", "docker_sock": "",
             "native": False, "proc": None, "log": str(log), "endpoint": f"http://127.0.0.1:{port}/v1",
             "port": port, "started": "s", "launch_ts": time.time() - 30, "ready_at": None,
             "phase": "ready", "cmd": "docker run x", "gpus": list(gpus), "ctx": 8192,
             "tokens_in": 0, "tokens_out": 0, "requests": 0}
    entry.update(extra)
    return entry


def _built(rid, port, gpus=(1,)):
    return {"rid": rid, "model_name": "Other", "served_name": "other", "engine": "vllm-dflash",
            "kind": "vllm", "gpus": list(gpus), "ctx": 8192, "native": False, "cname": f"b70-{rid}",
            "docker_sock": "", "effective_binary": "img", "detected": True, "image_hint": "",
            "cmd": "docker run img", "tokens": ["docker", "run", "img"],
            "endpoint": f"http://127.0.0.1:{port}/v1"}


def _cfg(port, gpus=(1,)):
    return {"model_id": "other-model", "engine": "vllm-dflash", "port": port, "gpus": list(gpus), "no_test": True}


class _StopCase(LauncherStateCase):
    def setUp(self):
        super().setUp()
        for patcher in (mock.patch("b70launcher.telemetry.record_usage"),
                        mock.patch.object(runtime, "STOP_RECHECK_S", 0.5, create=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def container(self, docker, rid, status, port=None, **extra):
        port = port or support_env.free_port()
        cname = f"b70-{rid}"
        docker.run(cname)
        entry = _entry(rid, status, port, cname=cname, **extra)
        runtime.RUNNING[rid] = entry
        return entry

    def launch_other(self, port, gpus=(1,)):
        """runtime.launch up to the point where a thread would start the engine."""
        with mock.patch.object(runtime, "_start"):
            return runtime.launch(_cfg(port, gpus), _built("other-rid", port, gpus))


class TestStopWaitsForTheRealState(_StopCase):
    def test_slow_but_successful_stop_reports_stopped(self):
        # F7: the container needs 16 s to exit, longer than the old 15 s bound
        with _Docker(FAKE_STOP="slow", FAKE_SLEEP="16") as docker:
            entry = self.container(docker, "nemotron-35-vllm-8200", "running")
            started = time.monotonic()
            self.assertTrue(runtime.stop_server("nemotron-35-vllm-8200"))
            self.assertGreaterEqual(time.monotonic() - started, 16)
            self.assertEqual(entry["status"], "stopped")
            self.assertFalse(docker.exists(entry["cname"]))

    def test_stop_that_exits_nonzero_but_removed_the_container_is_stopped(self):
        with _Docker(FAKE_STOP="gone-error") as docker:
            entry = self.container(docker, "nemotron-35-vllm-8201", "running")
            self.assertTrue(runtime.stop_server(entry["id"]))
            self.assertEqual(entry["status"], "stopped")

    def test_stop_that_times_out_but_the_container_exits_is_stopped(self):
        with _Docker(FAKE_STOP="slow", FAKE_SLEEP="1.5") as docker:
            entry = self.container(docker, "nemotron-35-vllm-8202", "running")
            with mock.patch.object(runtime, "DOCKER_STOP_S", 1, create=True), \
                    mock.patch.object(runtime, "STOP_RECHECK_S", 5, create=True):
                self.assertTrue(runtime.stop_server(entry["id"]))
            self.assertEqual(entry["status"], "stopped")

    def test_container_that_really_still_runs_is_stop_failed_with_the_reason(self):
        with _Docker(FAKE_STOP="stuck") as docker:
            entry = self.container(docker, "nemotron-35-vllm-8203", "running")
            with self.assertRaises(ValueError) as caught:
                runtime.stop_server(entry["id"])
            self.assertEqual(entry["status"], "stop_failed")
            self.assertIn("device busy", str(caught.exception))
            self.assertIn("still running", str(caught.exception))
            self.assertTrue(docker.exists(entry["cname"]))

    def test_stop_sets_a_phase_that_matches_the_state(self):
        with _Docker(FAKE_STOP="slow") as docker:
            entry = self.container(docker, "nemotron-35-vllm-8205", "running")
            runtime.stop_server(entry["id"])
        self.assertEqual((entry["status"], entry["phase"]), ("stopped", "stopped"))

    def test_cli_waits_longer_than_the_api_default_and_asks_the_daemon_after_a_timeout(self):
        # the daemon is still stopping when the client gives up: report what is
        # true afterwards, not that the wait ended
        posts = []
        states = [{"running": [{"id": "nemotron-35-vllm-8200", "status": "stopping", "port": 8200}],
                   "preflight": {"foreign": []}},
                  {"running": [], "preflight": {"foreign": []}}]

        class Daemon:
            def get(self, path, timeout=None):
                return states.pop(0)

            def post(self, path, obj=None, timeout=None):
                posts.append(timeout)
                raise cli.DaemonDown("launcher daemon timed out")

        args = argparse.Namespace(rids=["nemotron-35-vllm-8200"], all=False)
        out = io.StringIO()
        with mock.patch.object(cli, "daemon_client", return_value=Daemon()), contextlib.redirect_stdout(out):
            code = cli.cmd_stop(argparse.Namespace(json=True), args)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), {"stopped": ["nemotron-35-vllm-8200"], "failed": []})
        self.assertGreater(posts[0] or cli.API_TIMEOUT, 60)


class TestStaleEntriesDoNotBlock(_StopCase):
    def test_stop_failed_entry_whose_container_is_gone_does_not_block_the_port_or_the_gpu(self):
        # F8: nothing runs, the entry says stop_failed
        with _Docker():
            stale = _entry("nemotron-35-vllm-8200", "stop_failed", support_env.free_port(),
                           cname="b70-nemotron-35-vllm-8200", error="Stop failed: timed out")
            runtime.RUNNING[stale["id"]] = stale
            self.assertEqual(self.launch_other(stale["port"]), "other-rid")
            self.assertEqual(stale["status"], "stopped")
            runtime.RUNNING.pop("other-rid")
            # the same card, on another port
            stale2 = _entry("nemotron-35-vllm-8210", "stopping", support_env.free_port(),
                            cname="b70-nemotron-35-vllm-8210")
            runtime.RUNNING[stale2["id"]] = stale2
            self.assertEqual(self.launch_other(support_env.free_port()), "other-rid")
            self.assertEqual(stale2["status"], "stopped")

    def test_entry_with_a_dead_native_pid_does_not_block(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait(timeout=10)
        port = support_env.free_port()
        entry = _entry("native-gone", "stop_failed", port, native=True, pid=child.pid)
        runtime.RUNNING["native-gone"] = entry
        self.assertEqual(self.launch_other(port), "other-rid")
        self.assertEqual(entry["status"], "stopped")

    def test_snapshot_clears_a_stale_entry_without_a_launch(self):
        with _Docker():
            entry = _entry("nemotron-35-vllm-8204", "stop_failed", support_env.free_port(),
                           cname="b70-nemotron-35-vllm-8204")
            runtime.RUNNING[entry["id"]] = entry
            self.assertNotIn(entry["id"], [e["id"] for e in runtime.servers_snapshot()])
            self.assertEqual(entry["status"], "stopped")

    def test_entry_whose_process_still_runs_keeps_blocking(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        port = support_env.free_port()
        entry = _entry("native-alive", "stop_failed", port, native=True, pid=child.pid)
        runtime.RUNNING["native-alive"] = entry
        with self.assertRaises(launch_errors.LaunchFailure) as caught:
            self.launch_other(port)
        self.assertEqual(caught.exception.code, "port_in_use")
        self.assertEqual(entry["status"], "stop_failed")


class TestBlockerWording(_StopCase):
    def _refusals(self, docker, status):
        entry = self.container(docker, "nemotron-35-vllm-8200", status, gpus=(1,))
        with self.assertRaises(launch_errors.LaunchFailure) as port:
            self.launch_other(entry["port"])
        with self.assertRaises(launch_errors.LaunchFailure) as gpu:
            self.launch_other(support_env.free_port())
        return entry, port.exception, gpu.exception

    def test_stuck_container_is_named_for_what_it_is(self):
        with _Docker() as docker:
            entry, port, gpu = self._refusals(docker, "stop_failed")
        self.assertEqual((port.code, gpu.code), ("port_in_use", "gpu_busy"))
        for failure in (port, gpu):
            text = failure.message + " ".join(failure.next_step)
            self.assertNotIn("loading", text)
            self.assertIn("could not", text)
            self.assertIn("still running", text)
            self.assertIn(f"b70 stop {entry['id']}", text)

    def test_stopping_container_is_not_called_loading(self):
        with _Docker() as docker:
            entry, port, gpu = self._refusals(docker, "stopping")
        for failure in (port, gpu):
            text = failure.message + " ".join(failure.next_step)
            self.assertNotIn("loading", text)
            self.assertIn("stopp", text)
        self.assertIn("has not exited yet", port.message)

    def test_loading_launch_is_still_called_loading(self):
        with _Docker() as docker:
            entry = self.container(docker, "nemotron-35-vllm-8200", "starting")
            with self.assertRaises(launch_errors.LaunchFailure) as port:
                self.launch_other(entry["port"])
        self.assertIn("still loading", port.exception.message)


class TestBlockersAreVisible(_StopCase):
    def test_status_lists_a_stuck_entry_with_what_it_blocks_and_the_command(self):
        with _Docker() as docker:
            entry = self.container(docker, "nemotron-35-vllm-8200", "stop_failed", gpus=(1,))
            snapshot = runtime.servers_snapshot()
        payload = {"state": {"version": "t", "running": snapshot, "recipes": {}, "preflight": {}},
                   "metrics": {}, "downloads": {}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli._print_status(payload)
        text = out.getvalue()
        item = next(e for e in snapshot if e["id"] == entry["id"])
        self.assertEqual(item["status"], "stop_failed")
        self.assertEqual(item["clear_cmd"], f"b70 stop {entry['id']}")
        self.assertIn(entry["id"], text)
        self.assertIn("stop_failed", text)
        self.assertIn(f"port {entry['port']}", text)
        self.assertIn("GPU 1", text)
        self.assertIn(f"b70 stop {entry['id']}", text)
        self.assertNotIn("stop_failed · stop_failed", text)

    def test_stop_without_a_name_targets_the_stuck_entry(self):
        calls = []

        class Daemon:
            def get(self, path, timeout=None):
                return {"running": [{"id": "stuck-one", "status": "stop_failed", "port": 8200}],
                        "preflight": {"foreign": []}}

            def post(self, path, obj=None, timeout=None):
                calls.append(obj)
                return {"ok": True}

        with mock.patch.object(cli, "daemon_client", return_value=Daemon()):
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_stop(argparse.Namespace(json=True), argparse.Namespace(rids=[], all=False))
        self.assertEqual(calls, [{"id": "stuck-one"}])


class TestPortReuse(_StopCase):
    """F11: a stopped entry must not answer for a port a new server now owns."""

    def _server(self):
        hits = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                hits.append(("GET", self.path))
                self._send({"data": [{"id": "new-model"}]})

            def do_POST(self):
                hits.append(("POST", self.path))
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self._send({"choices": [{"message": {"content": "B70-OK"}, "finish_reason": "stop"}],
                            "usage": {"completion_tokens": 3}})

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port, hits

    def _two_entries(self, port):
        # the old one was inserted first, as in the real run
        runtime.RUNNING["caveling-2-mini-vllm-8400"] = _entry(
            "caveling-2-mini-vllm-8400", "stopped", port, native=True, phase="ready")
        runtime.RUNNING["inkling2-mini-vllm-8400"] = _entry(
            "inkling2-mini-vllm-8400", "running", port, native=True, phase="ready")

    def test_test_prompt_by_port_reaches_the_running_server(self):
        port, hits = self._server()
        self._two_entries(port)
        out = runtime.test_prompt({"port": port})
        self.assertTrue(out["ok"], out)
        self.assertTrue(any(method == "POST" for method, _ in hits))

    def test_test_prompt_by_id_reaches_the_running_server(self):
        port, hits = self._server()
        self._two_entries(port)
        out = runtime.test_prompt({"id": "inkling2-mini-vllm-8400", "port": port})
        self.assertTrue(out["ok"], out)

    def test_only_a_live_entry_owns_a_port(self):
        port = support_env.free_port()
        for status in ("stopped", "exited"):
            runtime.RUNNING["old"] = _entry("old", status, port, native=True)
            self.assertIsNone(runtime.entry_for_port(port), status)
        runtime.RUNNING["old"] = _entry("old", "stop_failed", port, native=True)
        self.assertEqual(runtime.entry_for_port(port)["id"], "old")  # holds the port: gated, not dialed

    def test_stopped_phase_never_reads_ready(self):
        runtime.RUNNING["old"] = _entry("old", "stopped", support_env.free_port(), native=True, phase="ready")
        out = runtime.test_prompt({"id": "old"})
        self.assertFalse(out["ok"])
        self.assertIn("is stopped;", out["error"])
        self.assertNotIn("ready)", out["error"])

    def test_cli_test_sends_the_id_it_resolved(self):
        posted = []

        class Daemon:
            def get(self, path, timeout=None):
                return {"running": [
                    {"id": "caveling-2-mini-vllm-8400", "status": "stopped", "port": 8400},
                    {"id": "inkling2-mini-vllm-8400", "status": "running", "port": 8400}]}

            def post(self, path, obj=None, timeout=None):
                posted.append(obj)
                return {"ok": True, "answer": "B70-OK", "id": obj.get("id")}

        with mock.patch.object(cli, "daemon_client", return_value=Daemon()):
            with contextlib.redirect_stdout(io.StringIO()):
                cli.cmd_test(argparse.Namespace(json=True, quiet=True),
                             argparse.Namespace(rid="inkling2-mini-vllm-8400", prompt=None))
        self.assertEqual([p.get("id") for p in posted], ["inkling2-mini-vllm-8400"])


if __name__ == "__main__":
    unittest.main()
