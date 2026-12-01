"""Tests for cli.py — the `b70` headless client.

Two layers, same isolation rules as the rest of the suite:

  * unit tests import cli and cover pure helpers (model/engine/gpu
    resolution, formatting, rid matching) with a stubbed client;
  * TestCliE2E runs the real cli.py subprocess against a real launcher.py
    subprocess on an ephemeral port, with HOME/XDG_STATE_HOME/PATH masked —
    no GPU, docker, sudo, or network is ever touched.

Run:  cd b70-launcher && python3 -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import unittest
from unittest import mock
from pathlib import Path

try:
    import support_env
except ImportError:
    from tests import support_env

ROOT = support_env.ROOT
TMP = support_env.TMPROOT
free_port = support_env.free_port

sys.path.insert(0, str(ROOT))
import cli  # noqa: E402


class TestGpus(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(cli.parse_gpus(None))
        self.assertEqual(cli.parse_gpus("0"), [0])
        self.assertEqual(cli.parse_gpus("1"), [1])
        self.assertEqual(cli.parse_gpus("0,1"), [0, 1])
        self.assertEqual(cli.parse_gpus("both"), [0, 1])
        self.assertEqual(cli.parse_gpus("dual"), [0, 1])
        self.assertEqual(cli.parse_gpus("2,3"), [2, 3])  # four-card hosts

    def test_parse_rejects(self):
        for bad in ("8", "0,0", "", "x", "-1", "1,1,2"):
            with self.assertRaises(SystemExit):
                cli.parse_gpus(bad)

    def test_default_from_recipe(self):
        self.assertEqual(cli.default_gpus({}), [0])
        self.assertEqual(cli.default_gpus({"kind": "vllm-tp2"}), [0, 1])
        self.assertEqual(cli.default_gpus({"tp": 2}), [0, 1])
        self.assertEqual(cli.default_gpus({"gpus": [0, 1]}), [0, 1])
        # single-device recipes never get a phantom second card
        self.assertEqual(cli.default_gpus({"gpus": [1]}), [1])
        self.assertEqual(cli.default_gpus({"gpus": [0], "tensor_split": "49,51"}), [0])


class TestPickModel(unittest.TestCase):
    RECIPES = {"models": [
        {"id": "qwen38-27b", "name": "Qwen3.8-27B",
         "recommended_engine": "exl3",
         "recipes": {"exl3": {}, "vllm": {}, "openvino": {}, "llamacpp": {}}},
        {"id": "qwen36-35b", "name": "Qwen3.6-35B-A3B",
         "recommended_engine": "openvino",
         "recipes": {"openvino": {}, "vllm": {}, "llamacpp": {}}},
        {"id": "ornith-35b-gguf", "name": "Ornith 35B",
         "recipes": {"llamacpp": {}}},
    ]}

    def test_exact_and_prefix(self):
        m, _ = cli.pick_model(self.RECIPES, "qwen38-27b")
        self.assertEqual(m["id"], "qwen38-27b")
        m, _ = cli.pick_model(self.RECIPES, "ornith")
        self.assertEqual(m["id"], "ornith-35b-gguf")

    def test_name_substring(self):
        m, _ = cli.pick_model(self.RECIPES, "35B-A3B")
        self.assertEqual(m["id"], "qwen36-35b")

    def test_ambiguous_returns_candidates(self):
        m, cands = cli.pick_model(self.RECIPES, "qwen")
        self.assertIsNone(m)
        self.assertTrue(len(cands) >= 2)

    def test_unknown_suggests(self):
        m, cands = cli.pick_model(self.RECIPES, "qwne38")
        self.assertIsNone(m)
        self.assertEqual([c["id"] for c in cands][0], "qwen38-27b")


class TestPickEngine(unittest.TestCase):
    MODEL = {"id": "m", "recommended_engine": "exl3",
             "recipes": {"vllm": {}, "exl3": {}}}

    def test_explicit(self):
        self.assertEqual(cli.pick_engine(self.MODEL, "vllm"), "vllm")

    def test_recommended(self):
        self.assertEqual(cli.pick_engine(self.MODEL, None), "exl3")

    def test_invalid_exits(self):
        with self.assertRaises(SystemExit):
            cli.pick_engine(self.MODEL, "ovms")


class TestFmt(unittest.TestCase):
    def test_units(self):
        self.assertEqual(cli.human_ctx(131072), "128K")
        self.assertEqual(cli.human_ctx(98392), "98,392")
        self.assertEqual(cli.human_gb(32768), "32.0 GiB")
        self.assertEqual(cli.fmt_dur(45), "45s")
        self.assertEqual(cli.fmt_dur(125), "2m05s")

    def test_table_strips_ansi(self):
        t = cli.table([[cli.green("ok"), "1"]], ["A", "B"])
        self.assertIn("ok", cli._strip(t))
        self.assertIn("A", t)

    def test_table_drops_columns_to_fit_narrow_terminal(self):
        rows = [["qwen38-27b", "Qwen3.8-27B long display name", "exl3", "128K"]]
        heads = ["MODEL", "NAME", "ENGINE", "CTX"]
        with mock.patch.dict(os.environ, {"COLUMNS": "40"}):
            narrow = cli.table(rows, heads, drop=(1,))
        with mock.patch.dict(os.environ, {"COLUMNS": "200"}):
            wide = cli.table(rows, heads, drop=(1,))
        self.assertNotIn("NAME", narrow)
        self.assertIn("128K", narrow)
        self.assertTrue(all(len(line) <= 40 for line in narrow.splitlines()))
        self.assertIn("NAME", wide)


class _StubClient:
    def __init__(self, running=None):
        self._state = {"running": running or []}

    def get(self, path, timeout=None):
        return self._state


class TestParser(unittest.TestCase):
    """Global flags must work before AND after the subcommand."""

    def setUp(self):
        self.p = cli.build_parser()

    def test_json_before_and_after(self):
        self.assertTrue(self.p.parse_args(["--json", "list"]).json)
        self.assertTrue(self.p.parse_args(["list", "--json"]).json)
        self.assertFalse(self.p.parse_args(["list"]).json)

    def test_api_and_token_survive_subcommand(self):
        a = self.p.parse_args(["--api", "http://x:1", "--token", "t", "status"])
        self.assertEqual((a.api, a.token), ("http://x:1", "t"))
        a = self.p.parse_args(["status", "--api", "http://y:2"])
        self.assertEqual(a.api, "http://y:2")

    def test_no_autostart_before_subcommand(self):
        # regression: subparser defaults used to clobber top-level flags
        a = self.p.parse_args(["--no-autostart", "status"])
        self.assertTrue(a.no_autostart)

    def test_quiet_and_no_color(self):
        a = self.p.parse_args(["-q", "--no-color", "status"])
        self.assertTrue(a.quiet and a.no_color)


class TestTokenFile(unittest.TestCase):
    """The token file belongs to the daemon port, never to the default one."""

    def setUp(self):
        self._env = mock.patch.dict(os.environ, {"XDG_STATE_HOME": str(TMP / "cli-token-state")})
        self._env.start()
        self.addCleanup(self._env.stop)
        for name in ("B70_API", "B70_TOKEN_FILE"):
            self.addCleanup(os.environ.pop, name, None)
            os.environ.pop(name, None)

    def test_explicit_port_wins_over_the_environment_default(self):
        self.assertEqual(cli.token_file(7599).name, "token-7599")
        self.assertEqual(cli.token_file(7599).parent.name, "b70-launcher")

    def test_no_port_falls_back_to_the_api_environment(self):
        self.assertEqual(cli.token_file().name, "token-7570")  # no B70_API set
        os.environ["B70_API"] = "http://127.0.0.1:7599"
        self.assertEqual(cli.token_file().name, "token-7599")

    def test_override_path_is_used_as_is(self):
        os.environ["B70_TOKEN_FILE"] = str(TMP / "token-override")
        self.assertEqual(cli.token_file(7599), TMP / "token-override")


class TestResolveRid(unittest.TestCase):
    RUNNING = [
        {"id": "qwen38-27b-vllm-8000", "status": "running", "port": 8000,
         "model": "Qwen3.8-27B", "model_id": "qwen38-27b"},
        {"id": "ornith-35b-gguf-llamacpp-8001", "status": "starting",
         "port": 8001, "model": "Ornith", "model_id": "ornith-35b-gguf"},
        {"id": "old-x-8002", "status": "stopped", "port": 8002},
        {"id": "crash-x-8003", "status": "exited", "port": 8003, "exitcode": 7},
    ]

    def setUp(self):
        self.c = _StubClient(self.RUNNING)

    def test_exact_and_port(self):
        e, _ = cli.resolve_rid(self.c, "qwen38-27b-vllm-8000")
        self.assertEqual(e["port"], 8000)
        e, _ = cli.resolve_rid(self.c, "8001")
        self.assertEqual(e["id"], "ornith-35b-gguf-llamacpp-8001")

    def test_stopped_invisible_but_exited_resolvable(self):
        e, _ = cli.resolve_rid(self.c, "8002")
        self.assertIsNone(e)
        # an exited server keeps its logs reachable by id
        e, _ = cli.resolve_rid(self.c, "crash-x-8003")
        self.assertEqual(e["exitcode"], 7)

    def test_single_default(self):
        c = _StubClient([self.RUNNING[0]])
        e, _ = cli.resolve_rid(c, None)
        self.assertEqual(e["id"], "qwen38-27b-vllm-8000")

    def test_ambiguous_returns_list(self):
        e, _ = cli.resolve_rid(self.c, "8")
        self.assertIsInstance(e, list)
        self.assertEqual(len(e), 3)


# ── end to end against a real daemon ──────────────────────────────────────


class TestCliE2E(unittest.TestCase):
    """cli.py subprocess vs. launcher.py subprocess on an ephemeral port."""

    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.home = TMP / "cli-home"
        cls.state = TMP / "cli-state"
        cls.home.mkdir(exist_ok=True)
        cls.state.mkdir(exist_ok=True)
        cls.logf = open(TMP / "cli-server.log", "wb")
        env = support_env.server_env(cls.home, cls.state)
        cls.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "launcher.py"),
             "--no-open", "--port", str(cls.port)],
            stdout=cls.logf, stderr=subprocess.STDOUT,
            cwd=str(ROOT), env=env)
        cls._wait_ready()
        cls.token = cls._token()
        cls.artdir = TMP / "cli-artifacts"
        support_env.write_file(
            cls.artdir / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "proc", None) is not None and cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
        if getattr(cls, "logf", None) is not None:
            cls.logf.close()

    @classmethod
    def _wait_ready(cls):
        import urllib.request
        import urllib.error
        deadline = __import__("time").time() + 15
        while __import__("time").time() < deadline:
            if cls.proc.poll() is not None:
                cls.logf.close()
                raise RuntimeError("daemon exited:\n"
                                   + (TMP / "cli-server.log").read_text(errors="replace"))
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{cls.port}/api/state", timeout=1).close()
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 403:
                    return
            except Exception:
                pass
            __import__("time").sleep(0.15)
        raise RuntimeError("daemon not ready in 15s")

    @classmethod
    def _token(cls):
        tok_file = cls.state / "b70-launcher" / f"token-{cls.port}"
        deadline = __import__("time").time() + 10
        while __import__("time").time() < deadline:
            if tok_file.is_file():
                t = tok_file.read_text().strip()
                if t:
                    return t
            __import__("time").sleep(0.1)
        raise RuntimeError("no token file written")

    def _cli_env(self, extra_env=None):
        env = support_env.child_env({
            "HOME": str(self.home),
            "XDG_STATE_HOME": str(self.state),
            "B70_API": f"http://127.0.0.1:{self.port}",
            "B70_TOKEN": self.token,
        })
        if extra_env:
            env.update(extra_env)
        return env

    def b70(self, *argv, extra_env=None):
        """Run the CLI against the test daemon; return (rc, stdout, stderr)."""
        r = subprocess.run([sys.executable, str(ROOT / "cli.py"), *argv],
                           capture_output=True, text=True, timeout=60,
                           env=self._cli_env(extra_env))
        return r.returncode, r.stdout, r.stderr

    def b70_tty(self, *argv, answers):
        """Run the CLI with a terminal on stdin and type `answers` (one per line)."""
        import pty
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen([sys.executable, str(ROOT / "cli.py"), *argv],
                                    stdin=slave, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True,
                                    env=self._cli_env())
            os.close(slave)
            os.write(master, "".join(a + "\n" for a in answers).encode())
            try:
                out, err = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate()
                self.fail(f"picker waited for more input than the test typed:\n{out}")
        finally:
            os.close(master)
        return proc.returncode, out, err

    def test_help(self):
        rc, out, _ = self.b70("--help")
        self.assertEqual(rc, 0)
        self.assertIn("launch", out)
        self.assertIn("quick start", out)

    def test_version_json(self):
        rc, out, _ = self.b70("--json", "version")
        self.assertEqual(rc, 0)
        body = json.loads(out)
        self.assertEqual(body["cli"], cli.CLI_VERSION)
        self.assertTrue(body["daemon"])

    def test_list_json(self):
        rc, out, _ = self.b70("--json", "list")
        self.assertEqual(rc, 0)
        body = json.loads(out)
        ids = {m["id"] for m in body["models"]}
        self.assertIn("qwen36-35b", ids)
        self.assertIn("qwen38-27b", ids)

    def test_list_pretty(self):
        rc, out, _ = self.b70("list")
        self.assertEqual(rc, 0)
        self.assertIn("qwen38-27b", out)
        self.assertIn("exl3", out)

    def test_list_ctx_is_the_validated_context(self):
        """CTX must match what the UI preselects: ctx_safe, else ctx."""
        _, out, _ = self.b70("--json", "list")
        models = json.loads(out)["models"]
        rc, pretty, _ = self.b70("list", "-e", "exl3")
        self.assertEqual(rc, 0)
        checked = 0
        for m in models:
            rec = m["recipes"].get("exl3")
            if not rec:
                continue
            line = next(ln for ln in pretty.splitlines() if f" {m['id']} " in ln)
            want = cli.human_ctx(rec.get("ctx_safe") or rec.get("ctx"))
            self.assertIn(f"  {want}  ", line, f"{m['id']}: {line}")
            checked += rec.get("ctx_safe") is not None
        self.assertTrue(checked, "no exl3 recipe with ctx_safe to check")

    def test_launch_without_ctx_uses_validated_context(self):
        rc, out, err = self.b70("--json", "launch", "qwen38-27b", "-e", "llamacpp",
                                "--port", str(free_port()), "--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["ctx"], 131072)

    def test_show(self):
        rc, out, _ = self.b70("show", "qwen38-27b")
        self.assertEqual(rc, 0)
        self.assertIn("Qwen3.8-27B", out)
        self.assertIn("b70 launch qwen38-27b -e exl3", out)

    def test_show_unknown_suggests(self):
        rc, _, err = self.b70("show", "qwne")
        self.assertEqual(rc, 1)
        self.assertIn("qwen", err)

    def test_launch_dry_run_gguf(self):
        rc, out, _ = self.b70("--json", "launch", "qwen36-35b", "-e", "llamacpp",
                              "--ctx", "8192", "--port", str(free_port()),
                              "--dry-run")
        self.assertEqual(rc, 0)
        body = json.loads(out)
        self.assertIn("--cache-type-k", body["cmd"])
        self.assertIn("8192", body["cmd"])

    def test_launch_dry_run_all_engines(self):
        """Every recipe kind resolves through the same launch path."""
        for model, eng in (("qwen36-35b", "openvino"), ("qwen36-35b", "vllm"),
                           ("qwen36-35b", "llamacpp"),
                           ("qwen38-27b-fp8-tp2", "vllm")):
            rc, out, err = self.b70(
                "--json", "launch", model, "-e", eng,
                "--port", str(free_port()), "--dry-run")
            body = json.loads(out) if out.strip() else {}
            self.assertEqual(rc, 0, f"{model}:{eng} → {err or body.get('error')}")
            self.assertTrue(body.get("cmd"), f"{model}:{eng} produced no plan")


    def test_launch_dry_run_pretty(self):
        rc, out, _ = self.b70("launch", "qwen38-27b", "-e", "llamacpp",
                              "--port", str(free_port()), "--dry-run")
        self.assertEqual(rc, 0)
        self.assertIn("launch plan", out)
        self.assertIn("llama", out)

    def test_launch_prefill_fp16_exl3(self):
        rc, out, err = self.b70("--json", "launch", "qwen38-27b-sc5", "-e", "exl3",
                                "--prefill", "fp16", "--port", str(free_port()),
                                "--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertIn('EXL3_INT8_PREFILL="0"', json.loads(out)["cmd"])

    def test_launch_prefill_default_no_set(self):
        rc, out, err = self.b70("--json", "launch", "qwen38-27b-sc5", "-e", "exl3",
                                "--port", str(free_port()), "--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("EXL3_INT8_PREFILL", json.loads(out)["cmd"])

    def test_launch_prefill_bad_choice(self):
        rc, _, _ = self.b70("launch", "qwen38-27b-sc5", "-e", "exl3",
                            "--prefill", "fp32", "--dry-run")
        self.assertEqual(rc, 2)

    def test_launch_unknown_model(self):
        rc, _, err = self.b70("launch", "no-such-model")
        self.assertEqual(rc, 1)
        self.assertIn("unknown model", err)
        self.assertIn("try:", err)

    def test_launch_bad_engine(self):
        rc, _, err = self.b70("launch", "ornith-35b-gguf", "-e", "vllm")
        self.assertEqual(rc, 1)
        self.assertIn("llamacpp", err)

    def test_launch_real_blocked_preflight(self):
        # no dry-run: daemon preflight fails (PATH masked → no docker) — the
        # CLI must surface the error, not hang
        rc, _, err = self.b70("launch", "qwen36-35b", "-e", "llamacpp",
                              "--port", str(free_port()), "--no-wait")
        self.assertEqual(rc, 1)
        self.assertTrue(err.strip())

    def test_stop_nothing_running(self):
        for argv in (("stop", "--all"), ("stop",)):
            rc, out, _ = self.b70(*argv)
            self.assertEqual(rc, 0, argv)
            self.assertIn("nothing", out)

    def test_agent_without_server_points_at_launch(self):
        rc, out, err = self.b70("agent", "pi")
        self.assertEqual(rc, 1)
        self.assertIn("b70 launch", err)
        self.assertEqual(len(err.strip().splitlines()), 1)

    def test_usage_without_traffic(self):
        rc, out, _ = self.b70("usage")
        self.assertEqual(rc, 0)
        self.assertIn("No agent traffic recorded yet.", out)
        rc, out, _ = self.b70("tokens", "--json")
        self.assertEqual(rc, 0)
        self.assertIn("totals", json.loads(out))

    def test_recipes_update_engine_needs_model(self):
        rc, _, err = self.b70("recipes-update", "-e", "exl3")
        self.assertEqual(rc, 2)
        self.assertIn("needs a model", err)

    def test_status_json(self):
        rc, out, _ = self.b70("--json", "status")
        self.assertEqual(rc, 0)
        body = json.loads(out)
        self.assertIn("running", body)
        self.assertIn("metrics", body)

    def test_doctor(self):
        rc, out, _ = self.b70("doctor")
        self.assertEqual(rc, 0)
        self.assertIn("doctor", out)
        self.assertIn("Docker", out)  # masked PATH → docker blocker shown

    def test_doctor_names_the_token_file_of_the_daemon_it_talks_to(self):
        """`b70 doctor --api http://127.0.0.1:<other port>` printed the 7570
        token file, which does not exist for that daemon."""
        rc, out, err = self.b70("doctor", "--api", f"http://127.0.0.1:{self.port}",
                                extra_env={"B70_API": ""})
        self.assertEqual(rc, 0, err or out)
        self.assertIn(str(self.state / "b70-launcher" / f"token-{self.port}"), out)
        self.assertNotIn("token-7570", out)

    def test_doctor_json_names_the_token_file_of_the_daemon_it_talks_to(self):
        rc, out, err = self.b70("--json", "doctor", "--api", f"http://127.0.0.1:{self.port}",
                                extra_env={"B70_API": ""})
        self.assertEqual(rc, 0, err or out)
        self.assertEqual(json.loads(out)["token_file"],
                         str(self.state / "b70-launcher" / f"token-{self.port}"))

    def test_serve_json_names_the_token_file_of_the_port_it_started(self):
        rc, out, err = self.b70("--json", "serve", "--api", f"http://127.0.0.1:{self.port}",
                                extra_env={"B70_API": ""})
        self.assertEqual(rc, 0, err or out)
        body = json.loads(out)
        self.assertTrue(body.get("already_running"), body)
        self.assertEqual(body["token_file"],
                         str(self.state / "b70-launcher" / f"token-{self.port}"))

    def test_scan_and_settings(self):
        rc, out, _ = self.b70("scan", "--roots", str(self.artdir))
        self.assertEqual(rc, 0)
        self.assertIn("qwen3.6-35b-a3b-ud-q4_k_xl.gguf", out.lower())

    def test_open_print(self):
        rc, out, _ = self.b70("open", "--print")
        self.assertEqual(rc, 0)

    def test_env_requires_server(self):
        rc, _, err = self.b70("env")
        self.assertEqual(rc, 1)
        self.assertIn("no engines running", err)

    def test_daemon_down_no_autostart(self):
        rc, _, err = self.b70("--no-autostart", "--api",
                              f"http://127.0.0.1:{free_port()}", "status")
        self.assertEqual(rc, 3)
        self.assertIn("not running", err)

    def test_completion(self):
        rc, out, _ = self.b70("completion", "bash")
        self.assertEqual(rc, 0)
        self.assertIn("_b70", out)

    def test_completion_covers_the_new_commands_and_flags(self):
        rc, out, _ = self.b70("completion", "bash")
        self.assertEqual(rc, 0)
        for word in ("storage", "disk", "rm", "storage-rm"):
            self.assertIn(word, out, word)
        for flag in ("--trash", "--permanent", "--suggested", "--sort"):
            self.assertIn(flag, out, flag)
        self.assertIn("xestrata", out)  # engine list kept current

    def test_storage_json_shape_is_stable(self):
        rc, out, _ = self.b70("--json", "storage")
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        for key in ("volumes", "items", "daemons", "summary", "roots", "scan_state", "ts"):
            self.assertIn(key, doc, key)
        for key in ("models_bytes", "images_bytes", "partial_bytes",
                    "suggested_bytes", "suggested_count"):
            self.assertIn(key, doc["summary"], key)
        self.assertTrue(all("trash_ok" in i for i in doc["items"]))

    def test_rm_dry_run_reports_and_deletes_nothing(self):
        rc, out, err = self.b70("rm", "--dry-run", "-y", "definitely-not-an-item")
        self.assertEqual(rc, 1)
        self.assertIn("no storage item matches", err)

    def test_storage_rows_sort_and_query(self):
        doc = {"items": [
            {"id": "model:a", "kind": "model", "name": "zeta", "path": "/x/zeta", "size_bytes": 10,
             "used_by": [{"model_id": "m1", "engine": "exl3"}]},
            {"id": "model:b", "kind": "model", "name": "alpha", "path": "/x/alpha", "size_bytes": 30,
             "used_by": []},
            {"id": "partial:c", "kind": "partial", "name": "mid.part", "path": "/x/mid.part", "size_bytes": 5,
             "used_by": []},
        ]}
        names = lambda rows: [r["name"] for r in rows]
        self.assertEqual(names(cli._storage_rows(doc, "size")), ["alpha", "zeta", "mid.part"])
        self.assertEqual(names(cli._storage_rows(doc, "name")), ["alpha", "mid.part", "zeta"])
        self.assertEqual(names(cli._storage_rows(doc, "kind"))[0], "alpha")  # model before partial
        self.assertEqual(names(cli._storage_rows(doc, "size", "zeta")), ["zeta"])
        self.assertEqual(names(cli._storage_rows(doc, "size", "m1")), ["zeta"])  # used_by match

    def test_list_marks_setup_needed(self):
        rc, out, _ = self.b70("list", "-e", "xestrata")
        self.assertEqual(rc, 0)
        self.assertIn("setup needed", out)

    def test_show_lists_missing_settings(self):
        rc, out, _ = self.b70("show", "qwen38-flashnext-iq3s", "-e", "xestrata")
        self.assertEqual(rc, 0)
        self.assertIn("setup needed", out)
        self.assertIn("xestrata_root", out)

    def test_list_groups_by_family_with_status_and_why(self):
        rc, out, _ = self.b70("list", extra_env={"COLUMNS": "80"})
        self.assertEqual(rc, 0)
        self.assertNotIn("\x1b", out)
        self.assertLessEqual(max(len(ln) for ln in out.splitlines()), 80)
        lines = out.splitlines()
        # one header per family, models under it, the recommended engine's why below
        fam = lines.index("  Qwen3.8-27B")
        block = "\n".join(lines[fam:fam + 8])
        self.assertIn("qwen38-27b-sc5", block)
        self.assertIn("exl3 · llamacpp · openvino", block)  # recommended engine first
        self.assertIn("The reviewed first pick: fast, long context, one card", block)
        self.assertEqual(sum(ln == "  Qwen3.8-27B" for ln in lines), 1)
        self.assertRegex(out, r"qwen38-27b-fp8-tp2\s+on hold")
        self.assertRegex(out, r"qwen38-flashnext\s+setup needed")

    def test_list_engine_filter_keeps_only_that_engine(self):
        rc, out, _ = self.b70("list", "-e", "exl3")
        self.assertEqual(rc, 0)
        self.assertIn("qwen38-27b-sc5", out)
        self.assertNotIn("qwen36-35b", out)

    def test_list_json_keeps_its_shape_and_adds_status(self):
        rc, out, _ = self.b70("--json", "list")
        body = json.loads(out)
        for key in ("catalog_ver", "models", "detected", "running"):
            self.assertIn(key, body)
        model = next(m for m in body["models"] if m["id"] == "qwen38-27b")
        self.assertEqual(model["family"], "Qwen3.8-27B")
        self.assertTrue(model["recipes"]["exl3"]["why"])
        states = {s["state"] for per in body["status"].values() for s in per.values()}
        self.assertLessEqual(states, {"ready", "download", "setup", "need", "none", "hold"})
        self.assertEqual(body["status"]["qwen38-27b-fp8-tp2"]["vllm"]["state"], "hold")

    def test_launch_without_a_model_off_a_terminal_still_errors(self):
        rc, _, err = self.b70("launch")
        self.assertEqual(rc, 1)
        self.assertIn("needs a model id", err)

    def test_launch_flags_still_set_ctx_and_port(self):
        port = free_port()
        rc, out, err = self.b70("--json", "launch", "qwen38-27b", "-e", "llamacpp", "-g", "0",
                                "--ctx", "64K", "-p", str(port), "--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["ctx"], 65536)
        self.assertIn(f"127.0.0.1:{port}", out)

    def test_picker_shows_one_summary_and_launches_on_enter(self):
        rc, out, err = self.b70_tty("launch", "-g", "0", "--dry-run", answers=["qwen36-35b", "llamacpp", ""])
        self.assertEqual(rc, 0, err)
        self.assertRegex(out, r"Launch Qwen3\.6-35B-A3B · llama\.cpp · GPU 0 · 64K context · port \d+\?")
        self.assertIn("Enter = launch, o = options, q = quit", out)
        self.assertIn("launch plan (dry run", out)
        self.assertNotIn("context (", out)  # no context/port questions on the Enter path

    def test_picker_q_at_the_summary_launches_nothing(self):
        rc, out, _ = self.b70_tty("launch", "-g", "0", "--dry-run", answers=["qwen36-35b", "llamacpp", "q"])
        self.assertEqual(rc, 0)
        self.assertIn("Launch Qwen3.6-35B-A3B", out)
        self.assertNotIn("launch plan", out)

    def test_picker_o_opens_the_context_and_port_questions(self):
        port = free_port()
        rc, out, err = self.b70_tty("launch", "-g", "0", "--dry-run",
                                    answers=["qwen36-35b", "llamacpp", "o", "32K", str(port)])
        self.assertEqual(rc, 0, err)
        self.assertIn("context (", out)
        self.assertIn(f"127.0.0.1:{port}", out)
        self.assertRegex(out, r"ctx\s+32,768")

    def test_picker_lists_models_by_family_and_hides_held_ones(self):
        rc, out, _ = self.b70_tty("launch", answers=["q"])
        self.assertEqual(rc, 0)
        self.assertIn("Qwen3.8-27B\n", out)
        self.assertIn("The reviewed first pick: fast, long context, one card", out)
        self.assertNotIn("qwen38-27b-fp8-tp2", out)
        self.assertNotIn("★", out)

    def test_status_prints_external_gpu_workload(self):
        import io
        payload = {
            "state": {
                "version": "0.6.17",
                "recipes": {"catalog_ver": "2026-10-15.2"},
                "running": [],
                "preflight": {
                    "foreign": [{
                        "id": "bolt-vllm-tp2",
                        "kind": "container",
                        "cname": "bolt-vllm-tp2",
                        "image": "vllm/vllm-openai-xpu:v0.31.0",
                        "gpus": [0, 1],
                        "pids": [1001, 1002],
                    }]
                }
            },
            "metrics": {"power": []},
            "downloads": {},
        }
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            cli._print_status(payload)
        out = buf.getvalue()
        self.assertIn("bolt-vllm-tp2", out)
        self.assertIn("b70 stop bolt-vllm-tp2", out)
        self.assertNotIn("no engines running", out)

    def test_default_gpus_and_interactive_launch_opts(self):
        import argparse
        import io
        # Single-card recipe auto-selects free GPU 1 when GPU 0 is busy in preflight
        pf = {
            "default": {"gpus": [1]},
            "devices": [
                {"label": "Arc Pro B70 · 0b:00.0", "pci": "0000:0b:00.0", "b70": True,
                 "accessible": True, "busy": True, "busy_by": "forge-g5-roworder (PID 1003510)"},
                {"label": "Arc Pro B70 · 0f:00.0", "pci": "0000:0f:00.0", "b70": True,
                 "accessible": True, "busy": False, "busy_by": ""},
            ],
            "foreign": [{"id": "forge-g5-roworder", "kind": "container", "gpus": [0], "pids": [1003510]}],
        }
        self.assertEqual(cli.default_gpus({"kind": "exl3"}, pf), [1])
        self.assertEqual(cli.default_gpus({"kind": "vllm-tp2"}, pf), [0, 1])
        self.assertEqual(cli.parse_ctx("64K"), 65536)
        self.assertEqual(cli.parse_ctx("128k"), 131072)

        # Pressing Enter on GPU/ctx/port selects free GPU 1, validated ctx 131072, and free port
        state = {"running": [], "preflight": pf}
        model = {"id": "qwen38-27b-sc5", "name": "Qwen3.8-27B SC5"}
        recipe = {"kind": "exl3", "ctx": 131072, "ctx_safe": 131072, "ctx_max": 131072}
        a = argparse.Namespace(gpus=None, ctx=None, port=None)
        buf = io.StringIO()
        with mock.patch("builtins.input", side_effect=["", "64K", "8015"]), \
             mock.patch("sys.stdout", buf):
            cli._interactive_launch_opts(state, model, "exl3", recipe, a)
        self.assertEqual(a.gpus, "1")
        self.assertEqual(a.ctx, 65536)
        self.assertEqual(a.port, 8015)
        self.assertIn("busy (forge-g5-roworder", buf.getvalue())
        self.assertIn("GPU 1", buf.getvalue())



# ── the picker, on a small catalog we control ─────────────────────────────


def _catalog():
    def rec(**kw):
        return dict({"kind": "gguf", "ctx": 32768, "ctx_safe": 16384,
                     "download": {"repo": "o/r"}, "why": "plain reason"}, **kw)
    models = [
        {"id": "alpha", "name": "Alpha-7B", "family": "Alpha-7B", "recommended_engine": "exl3",
         "recipes": {"llamacpp": rec(why="slower but simple"),
                     "exl3": rec(kind="exl3", ctx_safe=131072, why="the fast one")}},
        {"id": "alpha-big", "name": "Alpha-7B Big", "family": "Alpha-7B",
         "recipes": {"llamacpp": rec(gpus=[0, 1], why="two cards")}},
        {"id": "beta", "name": "Beta", "family": "Beta",
         "recipes": {"llamacpp": rec(why="needs a checkout")}},
        {"id": "held", "name": "Held", "family": "Held",
         "recipes": {"llamacpp": rec(operator_hold="paused")}},
    ]
    matches = {"alpha": {"llamacpp": {"detected": True}, "exl3": {"detected": False}},
               "alpha-big": {"llamacpp": {"detected": True}},
               "beta": {"llamacpp": {"detected": False,
                                     "needs": [{"setting": "beta_root", "hint": "the checkout"}]}}}
    state = {"recipes": {"models": models, "engines": []}, "running": [],
             "preflight": {"devices": [{"index": 0, "label": "Arc Pro B70", "b70": True,
                                        "accessible": True, "busy": False}], "foreign": []}}
    return state, matches, {m["id"]: m for m in models}


def _run(func, answers, *args, **kw):
    """Call func with typed answers; return (result or SystemExit code, stdout)."""
    import io
    buf = io.StringIO()
    with mock.patch("builtins.input", side_effect=list(answers)), mock.patch("sys.stdout", buf):
        try:
            result = func(*args, **kw)
        except SystemExit as exc:
            result = exc.code
    return result, buf.getvalue()


class TestModelPicker(unittest.TestCase):
    def setUp(self):
        self.state, self.matches, self.models = _catalog()

    def test_status_says_what_blocks_each_model(self):
        rows = {r["model"]["id"]: (r["key"], r["label"], r["engine"], r["why"])
                for r in cli._model_rows(self.state, self.matches)}
        self.assertEqual(rows["alpha"], ("download", "download", "exl3", "the fast one"))
        self.assertEqual(rows["alpha-big"][:2], ("need", "needs 2 GPUs"))
        self.assertEqual(rows["beta"][:2], ("setup", "setup needed"))
        self.assertNotIn("held", rows)  # on hold: hidden from the picker
        self.assertEqual(cli._model_rows(self.state, self.matches, show_held=True)[-1]["key"], "hold")

    def test_a_ready_model_reads_ready(self):
        self.matches["alpha"]["exl3"]["detected"] = True
        row = next(r for r in cli._model_rows(self.state, self.matches) if r["model"]["id"] == "alpha")
        self.assertEqual((row["key"], row["label"]), ("ready", "ready"))

    def test_a_running_model_reads_running(self):
        self.state["running"] = [{"id": "alpha-exl3-8000", "status": "running"}]
        row = next(r for r in cli._model_rows(self.state, self.matches) if r["model"]["id"] == "alpha")
        self.assertEqual(row["label"], "running")

    def test_models_are_grouped_by_family_one_header_each(self):
        (mid, eng), out = _run(cli._interactive_pick, ["1", ""], self.state, self.matches)
        self.assertEqual((mid, eng), ("alpha", "exl3"))  # Enter keeps the recommended engine
        self.assertEqual(out.count("Alpha-7B\n"), 1)
        self.assertIn("Big", out)  # the variant drops the family prefix
        self.assertIn("two cards", out)
        self.assertIn("the fast one", out)
        self.assertNotIn("Held", out)

    def test_engine_step_lists_each_engine_with_its_why(self):
        (mid, eng), out = _run(cli._interactive_pick, ["alpha", "2"], self.state, self.matches)
        self.assertEqual((mid, eng), ("alpha", "llamacpp"))
        engine_screen = out[out.index("Pick an engine"):]
        self.assertLess(engine_screen.index("the fast one"), engine_screen.index("slower but simple"))
        self.assertIn("recommended", engine_screen)

    def test_one_engine_means_no_engine_question(self):
        (mid, eng), _ = _run(cli._interactive_pick, ["beta"], self.state, self.matches)
        self.assertEqual((mid, eng), ("beta", "llamacpp"))

    def test_engine_step_accepts_the_name_it_shows(self):
        for typed in ("llama.cpp", "LLAMACPP"):
            (mid, eng), _ = _run(cli._interactive_pick, ["alpha", typed], self.state, self.matches)
            self.assertEqual((mid, eng), ("alpha", "llamacpp"), typed)

    def test_list_cells_mark_disk_and_hold_in_words_and_fit_the_width(self):
        row = {"engines": ["exl3", "llamacpp"], "held": ["vllm"]}
        with mock.patch.object(cli, "_NO_COLOR", True), mock.patch.dict(os.environ, {"COLUMNS": "200"}):
            self.assertEqual(cli._engine_cells({"llamacpp": {"detected": True}}, row, 40),
                             "exl3 · llamacpp ✓ · vllm (held)")
        with mock.patch.object(cli, "_NO_COLOR", True), mock.patch.dict(os.environ, {"COLUMNS": "60"}):
            cut = cli._engine_cells({}, row, 40)
        self.assertTrue(cut.endswith("…"), cut)
        self.assertLessEqual(40 + len(cut), 60)

    def test_q_quits_and_an_unknown_name_is_refused(self):
        code, _ = _run(cli._interactive_pick, ["q"], self.state, self.matches)
        self.assertEqual(code, 0)
        code, _ = _run(cli._interactive_pick, ["nope"], self.state, self.matches)
        self.assertEqual(code, 1)


class TestLaunchSummary(unittest.TestCase):
    def setUp(self):
        import argparse
        self.state, self.matches, self.models = _catalog()
        self.model = self.models["alpha"]
        self.recipe = self.model["recipes"]["llamacpp"]
        self.a = argparse.Namespace(gpus=None, ctx=None, port=None, dry_run=False)
        patcher = mock.patch.object(cli, "_free_engine_port", return_value=8000)
        patcher.start()
        self.addCleanup(patcher.stop)

    def confirm(self, answers, engine="llamacpp", model=None, c=None):
        model = model or self.model
        return _run(lambda: cli._interactive_confirm(
            None, c, self.state, self.matches, model, engine, model["recipes"][engine], self.a), answers)

    def test_enter_launches_with_safe_defaults_after_one_summary(self):
        res, out = self.confirm([""])
        self.assertIs(res, self.state)
        self.assertIn("Launch Alpha-7B · llama.cpp · GPU 0 · 16K context · port 8000?", out)
        self.assertEqual((self.a.gpus, self.a.port, self.a.ctx), ("0", 8000, None))
        self.assertEqual(out.count("Launch Alpha-7B"), 1)

    def test_flags_given_on_the_command_line_win(self):
        self.a.gpus, self.a.ctx, self.a.port = "0", 65536, 9100
        _, out = self.confirm([""])
        self.assertIn("GPU 0 · 64K context · port 9100?", out)
        self.assertEqual((self.a.gpus, self.a.ctx, self.a.port), ("0", 65536, 9100))

    def test_dual_card_recipe_says_gpus(self):
        self.state["preflight"]["devices"].append(
            {"index": 1, "label": "Arc Pro B70", "b70": True, "accessible": True, "busy": False})
        _, out = self.confirm([""], model=self.models["alpha-big"])
        self.assertIn("GPUs 0,1", out)

    def test_q_launches_nothing(self):
        code, out = self.confirm(["q"])
        self.assertEqual(code, 0)
        self.assertIsNone(self.a.gpus)

    def test_o_asks_gpu_context_and_port(self):
        res, out = self.confirm(["o", "", "64K", "8015"])
        self.assertIs(res, self.state)
        self.assertEqual((self.a.gpus, self.a.ctx, self.a.port), ("0", 65536, 8015))

    def test_an_unknown_answer_asks_again(self):
        res, out = self.confirm(["what", ""])
        self.assertIs(res, self.state)
        self.assertIn("Press Enter to launch", out)

    def test_busy_card_is_named_before_the_question(self):
        self.state["preflight"]["devices"][0].update(busy=True, busy_by="forge-job")
        _, out = self.confirm([""])
        self.assertIn("In use by forge-job", out)
        self.assertIn("Press o to pick another GPU", out)
        self.a.gpus = "0"  # -g given: o no longer asks for a card, so do not offer it
        _, out = self.confirm([""])
        self.assertIn("Pick another card with -g, or stop it: b70 stop", out)
        self.assertNotIn("Press o", out)

    def test_the_summary_port_is_the_port_that_launches(self):
        with mock.patch.object(cli, "_free_engine_port", return_value=8123):
            res, out = self.confirm([""])
        self.assertIn("· port 8123?", out)
        self.assertEqual(self.a.port, 8123)

    def test_end_of_input_and_ctrl_c_exit_130(self):
        for err in (EOFError, KeyboardInterrupt):
            code, _ = self.confirm([err()])
            self.assertEqual(code, 130, err)

    def test_setup_needed_stops_with_the_missing_settings(self):
        code, out = self.confirm([], model=self.models["beta"])
        self.assertEqual(code, 1)
        self.assertIn("beta_root", out)

    def test_not_enough_cards_stops(self):
        code, out = self.confirm([], model=self.models["alpha-big"])
        self.assertEqual(code, 1)
        self.assertIn("needs 2 GPUs", out)

    def test_missing_files_offer_the_download_then_continue(self):
        class Client:
            def get(self, path, timeout=None):
                return {"alpha-exl3": {"state": "done"}} if path == "/api/downloads" else outer.state

            def post(self, path, obj=None, timeout=None):  # the dry plan: nothing to warn about
                return {"warnings": []}
        outer = self
        with mock.patch.object(cli, "cmd_download", return_value=0) as dl, \
             mock.patch.object(cli, "_detect_map",
                               return_value={"alpha": {"exl3": {"detected": True}}}):
            res, out = self.confirm([""], engine="exl3", c=Client())
        self.assertIs(res, self.state)
        ns = dl.call_args[0][1]
        self.assertEqual((ns.model, ns.engine, ns.yes, ns.dry_run), ("alpha", "exl3", False, False))
        self.assertIn("is not on disk yet", out)
        self.assertIn("Launch Alpha-7B · EXL3 · GPU 0 · 128K context", out)

    def test_a_declined_download_launches_nothing(self):
        class Client:  # nothing was downloaded, so there is nothing to wait for
            def get(self, path, timeout=None):
                return {}
        with mock.patch.object(cli, "cmd_download", return_value=0), \
             mock.patch.object(cli, "_detect_map", return_value={}), \
             mock.patch.object(cli.time, "sleep", side_effect=AssertionError("waited")):
            code, out = self.confirm([], engine="exl3", c=Client())
        self.assertEqual(code, 0)
        self.assertNotIn("Launch Alpha-7B", out)

    def test_a_dry_run_never_offers_a_download(self):
        self.a.dry_run = True
        with mock.patch.object(cli, "cmd_download") as dl:
            res, _ = self.confirm([""], engine="exl3")
        dl.assert_not_called()
        self.assertIs(res, self.state)



if __name__ == "__main__":
    unittest.main()


