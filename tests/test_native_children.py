"""F14: a host-native engine's child processes are the engine, not an external workload.

``vllm`` (the pid the launcher records) forks ``VLLM::EngineCore``, and the
child is the process that holds the render node. The scan sees the child, so a
check that only knows the recorded pid listed it as an "external process" and
offered it to ``b70 stop``. Everything here runs on a fake /proc tree with a
real parent chain (launcher -> vllm -> EngineCore): no GPU, no engine, no
signal sent to a real process.
"""
import os
import signal
import tempfile
import subprocess
import sys
import time
import unittest
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

import cli  # noqa: E402
from b70launcher import hardware, runtime  # noqa: E402

fake_host = support_env.fake_host
GIB_KIB = 1024 * 1024

LAUNCHER, VLLM, ENGINE_CORE, STRANGER = 1995210, 2000024, 2000286, 3100100
RID = "caveling-2-mini"


def native_entry(pid=VLLM, gpus=(1,), rid=RID):
    return {"id": rid, "native": True, "status": "running", "phase": "ready", "pid": pid,
            "gpus": list(gpus), "port": 8123, "log": os.devnull}


class NativeChildrenCase(support_env.LauncherStateCase):
    def setUp(self):
        super().setUp()
        self.root = support_env.TMPROOT / f"proc-native-{self.id().rsplit('.', 1)[-1]}"
        self.root.mkdir()
        # the live tree: launcher -> vllm -> EngineCore (the child holds card 1)
        fake_host.add_process(self.root, LAUNCHER, "python3")
        fake_host.add_process(self.root, VLLM, "vllm", ppid=LAUNCHER)
        fake_host.add_process(self.root, ENGINE_CORE, "python3.14", ppid=VLLM, pgid=VLLM,
                              fds=[fake_host.render_fd("7", node="renderD129",
                                                       vram_total_kib=20 * GIB_KIB)])
        # two B70s whatever host the suite runs as (B70_TEST_HOST=empty has none)
        sysfs = fake_host.build_sysfs(self.root.parent / f"{self.root.name}-sys")
        real_preflight = hardware.hardware_preflight
        patch = mock.patch.object(
            hardware, "hardware_preflight",
            lambda *a, **kw: real_preflight(*a, **{**kw, "sysfs_root": str(sysfs)}))
        patch.start()
        self.addCleanup(patch.stop)
        runtime.RUNNING.clear()
        runtime.RUNNING[RID] = native_entry()
        self.addCleanup(hardware.CLIENT_CACHE.update, ts=0.0, data=[])

    def preflight(self):
        with fake_host.proc_tree(self.root):
            return runtime.preflight()


class TestChildHoldsTheCard(NativeChildrenCase):
    def test_child_of_the_recorded_pid_is_the_engine_not_a_foreign_workload(self):
        pf = self.preflight()
        self.assertEqual(pf["foreign"], [])
        card = pf["devices"][1]
        self.assertTrue(card["busy"])
        self.assertEqual(card["busy_by"], "Launcher server")
        self.assertEqual(pf["devices"][0]["busy"], False)

    def test_the_child_is_not_a_stop_candidate(self):
        st = {"running": [{"id": RID, "status": "running"}], "preflight": self.preflight()}
        self.assertEqual(cli._stop_pool(st, everything=False), [RID])
        self.assertEqual(cli._stop_pool(st, everything=True), [RID])

    def test_a_stranger_on_the_same_card_is_still_foreign(self):
        fake_host.add_process(self.root, STRANGER, "quant-worker", ppid=LAUNCHER,
                              fds=[fake_host.render_fd("9", node="renderD129",
                                                       vram_total_kib=8 * GIB_KIB)])
        foreign = self.preflight()["foreign"]
        self.assertEqual([f["id"] for f in foreign], [f"pid:{STRANGER}"])

    def test_a_process_that_is_not_descended_is_foreign(self):
        # the launcher is the entry's parent, not a descendant: sharing an ancestor is not ownership
        fake_host.add_process(self.root, STRANGER, "quant-worker", ppid=1,
                              fds=[fake_host.render_fd("9", node="renderD128",
                                                       vram_total_kib=8 * GIB_KIB)])
        pf = self.preflight()
        self.assertEqual([f["id"] for f in pf["foreign"]], [f"pid:{STRANGER}"])
        self.assertEqual(pf["foreign"][0]["gpus"], [0])

    def test_a_child_that_left_the_process_group_is_still_the_engine(self):
        # setsid() in a worker changes its group and session, never its parent
        proc = self.root / str(ENGINE_CORE) / "stat"
        proc.write_text(proc.read_text().replace(f" S {VLLM} {VLLM} {ENGINE_CORE} 0 ", f" S {VLLM} 777 777 0 ", 1))
        self.assertEqual(self.preflight()["foreign"], [])

    def test_a_grandchild_is_the_engine(self):
        fake_host.add_process(self.root, 4000001, "python3", ppid=ENGINE_CORE,
                              fds=[fake_host.render_fd("11", node="renderD129",
                                                       vram_total_kib=4 * GIB_KIB)])
        self.assertEqual(self.preflight()["foreign"], [])

    def test_a_parent_loop_in_proc_ends_the_walk(self):
        # a corrupt or racing /proc must not hang the scan
        fake_host.add_process(self.root, 5000001, "loop-a", ppid=5000002,
                              fds=[fake_host.render_fd("12", node="renderD128",
                                                       vram_total_kib=8 * GIB_KIB)])
        fake_host.add_process(self.root, 5000002, "loop-b", ppid=5000001)
        with fake_host.proc_tree(self.root):
            rows = hardware.gpu_clients()
        loop = next(r for r in rows if r["pid"] == 5000001)
        self.assertLessEqual(len(loop["ancestors"]), 64)
        self.assertEqual([f["id"] for f in self.preflight()["foreign"]], ["pid:5000001"])

    def test_a_stopped_entry_owns_nothing(self):
        runtime.RUNNING[RID]["status"] = "stopped"
        self.assertEqual([f["id"] for f in self.preflight()["foreign"]], [f"pid:{ENGINE_CORE}"])


class TestStopGpuClientOwnership(NativeChildrenCase):
    real_stat = staticmethod(os.stat)

    def own_stat(self, path, *a, **kw):
        """Every fake pid belongs to the current user; everything else is real."""
        if str(path) == f"/proc/{STRANGER}":
            return mock.Mock(st_uid=os.getuid())
        return self.real_stat(path, *a, **kw)

    def test_the_engines_child_is_refused_as_launcher_owned(self):
        with fake_host.proc_tree(self.root), \
             mock.patch.object(os, "kill") as kill:
            resp, status = runtime.stop_gpu_client({"pid": ENGINE_CORE})
        self.assertEqual(status, 409)
        self.assertIn("launcher-managed", resp["error"])
        kill.assert_not_called()

    def test_a_stranger_is_still_stoppable(self):
        fake_host.add_process(self.root, STRANGER, "quant-worker", ppid=1,
                              fds=[fake_host.render_fd("9", node="renderD129",
                                                       vram_total_kib=8 * GIB_KIB)])
        with fake_host.proc_tree(self.root), \
             mock.patch.object(runtime, "_pid_alive", return_value=True), \
             mock.patch.object(os, "stat", side_effect=self.own_stat), \
             mock.patch.object(os, "kill") as kill:
            resp, status = runtime.stop_gpu_client({"pid": STRANGER})
        self.assertEqual(status, 200)
        kill.assert_called_once_with(STRANGER, signal.SIGTERM)


class TestClientsAfterStartAndStop(NativeChildrenCase):
    """gpu_clients() caches the real /proc for 10 s. The launcher knows when an
    engine starts or ends, so the next read must not serve the old answer."""

    def scan_counter(self):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            return mock.Mock(returncode=0, stdout="[]", stderr="")

        real = fake_host._ORIGINAL["gpu_clients"]
        patches = [mock.patch.object(hardware, "PROC_ROOT", "/proc"),
                   mock.patch.object(hardware.subprocess, "run", side_effect=run),
                   mock.patch.object(hardware.shutil, "which", side_effect=lambda n: f"/usr/bin/{n}")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        hardware.CLIENT_CACHE.update(ts=0.0, data=[])
        return calls, real

    def test_stop_server_drops_the_cached_client_list(self):
        calls, scan = self.scan_counter()
        scan()
        scan()
        self.assertEqual(len(calls), 1, "second read inside 10 s must come from the cache")
        with mock.patch.object(runtime, "persist_state"), \
             mock.patch.object(runtime, "_pid_alive", return_value=False):
            self.assertTrue(runtime.stop_server(RID))
        scan()
        self.assertEqual(len(calls), 2, "the first read after a stop must look at /proc again")

    def test_a_change_during_a_scan_voids_that_scan(self):
        # review of #44: a scan begun before a stop wrote its pre-stop rows back
        # after the invalidation, and they were served for another 10 s
        calls, scan = self.scan_counter()

        def changed_mid_scan(cmd, **kw):
            calls.append(cmd)
            hardware.invalidate_clients()   # a stop lands while /proc is read
            return mock.Mock(returncode=0, stdout="[]", stderr="")

        with mock.patch.object(hardware.subprocess, "run", side_effect=changed_mid_scan):
            scan()
        scan()
        self.assertEqual(len(calls), 2, "rows read before the change were served after it")

    def test_starting_an_engine_drops_the_cached_client_list(self):
        calls, scan = self.scan_counter()
        scan()
        entry = {"id": "fresh", "status": "starting", "log": os.devnull, "phase": "x"}
        built = {"kind": "llama", "native": True, "cmd": "true", "tokens": ["true"], "env": {}}
        with mock.patch.object(runtime, "persist_state"):
            runtime._start(entry, built)
        self.assertIn("pid", entry)
        entry["proc"].wait(timeout=5)
        scan()
        self.assertEqual(len(calls), 2, "the first read after a start must look at /proc again")


class TestStopTakesTheWholeGroup(NativeChildrenCase):
    """The recorded pid is the leader of its process group. A child that outlives the
    leader keeps the card (and would show up as an external process), so a stop
    ends when the group is gone, and escalates to SIGKILL for a child that
    ignores SIGTERM."""

    def test_a_child_that_ignores_sigterm_is_killed_with_the_group(self):
        script = ("import os,signal,sys,time\n"
                  "pid=os.fork()\n"
                  "if pid==0:\n"
                  "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                  "    time.sleep(60)\n"
                  "else:\n"
                  "    print(pid, flush=True)\n"
                  "    time.sleep(60)\n")
        proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                                text=True, start_new_session=True)
        child = int(proc.stdout.readline())
        self.addCleanup(proc.stdout.close)
        self.addCleanup(lambda: [self._kill(p) for p in (child, proc.pid)])
        runtime.RUNNING[RID].update(pid=proc.pid, proc=proc)
        with mock.patch.object(runtime, "persist_state"), \
             mock.patch.object(runtime, "STOP_GROUP_S", 0.5):
            self.assertTrue(runtime.stop_server(RID))
        deadline = time.monotonic() + 3
        while self._alive(child) and time.monotonic() < deadline:
            time.sleep(.05)
        self.assertFalse(self._alive(child), "the engine's child outlived `b70 stop`")

    def test_the_group_gets_its_grace_before_any_kill(self):
        # review of #44: the wait was untested; a child that cleans up on SIGTERM
        # must finish its cleanup, not be SIGKILLed at once
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        marker = os.path.join(tmp.name, "cleaned")
        script = ("import os,signal,sys,time\n"
                  "pid=os.fork()\n"
                  "if pid==0:\n"
                  "    def bye(*_):\n"
                  "        time.sleep(0.3)\n"
                  f"        open({str(marker)!r},'w').close()\n"
                  "        os._exit(0)\n"
                  "    signal.signal(signal.SIGTERM, bye)\n"
                  "    time.sleep(60)\n"
                  "else:\n"
                  "    print(pid, flush=True)\n"
                  "    time.sleep(60)\n")
        child = self._start(script)
        with mock.patch.object(runtime, "persist_state"), mock.patch.object(runtime, "STOP_GROUP_S", 5):
            self.assertTrue(runtime.stop_server(RID))
        self.assertTrue(os.path.exists(marker), "the child was killed before it could clean up")
        self.assertFalse(self._alive(child))

    def test_a_leader_that_died_on_its_own_still_has_its_child_stopped(self):
        # review of #44: with the leader already reaped, stop said "stopped" and
        # the child kept the card
        script = ("import os,sys,time\n"
                  "pid=os.fork()\n"
                  "if pid==0:\n"
                  "    time.sleep(60)\n"
                  "else:\n"
                  "    print(pid, flush=True)\n"
                  "    os._exit(1)\n")
        child = self._start(script)
        runtime.RUNNING[RID]["proc"].wait(5)   # the status loop reaps a dead leader
        with mock.patch.object(runtime, "persist_state"), mock.patch.object(runtime, "STOP_GROUP_S", 1):
            self.assertTrue(runtime.stop_server(RID))
        deadline = time.monotonic() + 3
        while self._alive(child) and time.monotonic() < deadline:
            time.sleep(.05)
        self.assertFalse(self._alive(child), "the dead leader's child outlived `b70 stop`")

    def test_a_number_a_new_process_holds_is_never_signalled(self):
        # re-check of #44: the leader is gone and its number is in use again
        # (/proc/<pid> exists): nothing may be signalled
        proc = mock.Mock(pid=424242)
        proc.poll.return_value = 1
        runtime.RUNNING[RID].update(pid=proc.pid, proc=proc, native=True)
        real_exists = os.path.exists
        with mock.patch.object(runtime, "persist_state"), \
                mock.patch.object(runtime, "_pid_alive", return_value=True), \
                mock.patch.object(runtime.os.path, "exists",
                                  side_effect=lambda p: True if p == "/proc/424242" else real_exists(p)), \
                mock.patch.object(runtime.os, "kill") as kill, \
                mock.patch.object(runtime.os, "killpg") as killpg:
            runtime.stop_server(RID)
        self.assertEqual((kill.call_args_list, killpg.call_args_list), ([], []))

    def _start(self, script):
        proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                                text=True, start_new_session=True)
        child = int(proc.stdout.readline())
        self.addCleanup(proc.stdout.close)
        self.addCleanup(lambda: [self._kill(p) for p in (child, proc.pid)])
        runtime.RUNNING[RID].update(pid=proc.pid, proc=proc)
        return child

    @staticmethod
    def _alive(pid):
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        try:   # a zombie is gone for this purpose
            with open(f"/proc/{pid}/stat") as stream:
                return stream.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    @staticmethod
    def _kill(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()
