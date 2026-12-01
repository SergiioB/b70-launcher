"""Engine images: the numbers a pull commits to, where an image already is,
and what a recorded load time covers.

Four defects from a real end-to-end run on a 2x B70 desktop, one class each:

  1. a configured ``llama_bin`` that is gone warned about nothing and quietly
     became a container launch;
  2. an isolated daemon (EXL3) called an image "not on this computer" while the
     main Docker store held the same pinned digest — it is copied, not pulled;
  3. the download question said "several GB" and never looked at the disk that
     receives it: the compressed size now comes from the registry manifest, the
     unpacked size is a stated estimate, the free space is read from that store,
     and a pull that would leave it under 10 GiB / 10% free is refused unless
     the user passes ``--pull-anyway``;
  4. ``load-history.json`` recorded the image download as load time
     (``muse-glimmer:llamacpp`` 376.6 s vs ``ornith-35b-gguf:llamacpp`` 122.4 s
     for the same image and card).

No real Docker, no real registry, no GPU: ``docker`` is a Python script on PATH
in a temp dir that answers `info`, `image`, `save`, `load`, `pull` and `run` and
records every call; the registry is a ThreadingHTTPServer on 127.0.0.1 that
demands a bearer token exactly like ghcr.io; disk usage is mocked.

Run:  cd b70-launcher && python3 -m unittest discover -s tests -v
"""
import json
import os
import signal
import sys
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

from b70launcher import builders, catalog, images, launch_errors as le, runtime

TMP = support_env.TMPROOT
LauncherStateCase = support_env.LauncherStateCase
GIB = 1024 ** 3

# A registry like ghcr.io: anonymous token, OCI index, linux/amd64 manifest.
AMAD64_DIGEST = "sha256:" + "b" * 64
ARM64_DIGEST = "sha256:" + "c" * 64
LAYER_SIZES = (2 * GIB, GIB, GIB)          # 4.0 GiB compressed


class _RegistryHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, status, doc, headers=()):
        body = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        srv = self.server
        srv.requests.append((self.path, self.headers.get("Authorization")))
        if self.path.startswith("/token"):
            self._json(200, {"token": "anon-token"})
            return
        if not self.path.startswith("/v2/"):
            self.send_error(404)
            return
        if not self.headers.get("Authorization"):
            self.send_response(401)
            self.send_header("WWW-Authenticate",
                             f'Bearer realm="http://127.0.0.1:{srv.server_port}/token",'
                             f'service="fake-registry",scope="repository:{srv.repo}:pull"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if srv.index and not srv.index_served:
            srv.index_served = True
            self._json(200, {"mediaType": "application/vnd.oci.image.index.v1+json",
                             "manifests": [
                                 {"digest": ARM64_DIGEST,
                                  "platform": {"os": "linux", "architecture": "arm64"}},
                                 {"digest": AMAD64_DIGEST,
                                  "platform": {"os": "linux", "architecture": "amd64"}}]})
            return
        if not urllib.parse.unquote(self.path).endswith(AMAD64_DIGEST) and srv.index:
            self.send_error(404)
            return
        self._json(200, {"mediaType": "application/vnd.oci.image.manifest.v1+json",
                         "layers": [{"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
                                     "size": size} for size in srv.layers]})


class Registry(ThreadingHTTPServer):
    """The fake registry, on 127.0.0.1 only."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _RegistryHandler)
        self.repo = "team/engine"
        self.layers = list(LAYER_SIZES)
        self.index = True
        self.index_served = False
        self.requests = []

    def start(self):
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self.shutdown()
        self.server_close()
        self._thread.join(5)


# The Docker client as far as the launcher is concerned. Every call is
# recorded as "<socket|main> <command> …"; the answers come from the env.
FAKE_DOCKER = r'''#!{python}
import os, sys
args = sys.argv[1:]
sock = ""
if args[:1] == ["-H"]:
    sock, args = args[1].replace("unix://", "", 1), args[2:]
cmd = args[0] if args else ""
with open(os.environ["FAKE_CALLS"], "a") as log:
    log.write((sock or "main") + " " + " ".join(args) + "\n")
def say(text):
    sys.stdout.write(text); sys.stdout.flush()
if cmd == "info":
    root = os.environ.get("FAKE_ROOT")
    if sock or not root:
        sys.exit(1)
    print(root); sys.exit(0)
if cmd == "image":
    present = os.environ.get("FAKE_ISOLATED_IMAGE" if sock else "FAKE_IMAGE") == "1"
    if not present:
        sys.stderr.write("Error response from daemon: No such image\n"); sys.exit(1)
    print(os.environ.get("FAKE_ID", "sha256:" + "a" * 64), os.environ.get("FAKE_SIZE", "1024")); sys.exit(0)
if cmd == "save":
    if os.environ.get("FAKE_SAVE_RC"):
        sys.stderr.write("Error response from daemon: layer does not exist\n")
        sys.exit(int(os.environ["FAKE_SAVE_RC"]))
    sys.stdout.buffer.write(b"x" * int(os.environ.get("FAKE_SAVE_BYTES", "4096")))
    sys.stdout.flush(); sys.exit(0)
if cmd == "load":
    sys.stdin.buffer.read()
    say("Loaded image: " + os.environ.get("FAKE_NAME", "engine") + "\n"); sys.exit(0)
if cmd == "pull":
    say("aaa111bbb222: Pull complete\nStatus: Downloaded newer image\n"); sys.exit(0)
if cmd == "run":
    say("ENGINE STARTED\n"); sys.exit(7)
sys.exit(0)
'''


class _Docker:
    """A fake `docker` on PATH in a fresh temp dir; `.calls` lists every call."""

    def __init__(self, **env):
        self.dir = TMP / f"img-docker-{time.time_ns()}"
        self.dir.mkdir()
        self.calls = self.dir / "calls.txt"
        script = self.dir / "docker"
        script.write_text(FAKE_DOCKER.format(python=sys.executable))
        script.chmod(0o755)
        self.env = {"PATH": str(self.dir), "FAKE_CALLS": str(self.calls)}
        self.env.update({k: v for k, v in env.items() if v is not None})

    def __enter__(self):
        self._patch = mock.patch.dict(os.environ, self.env)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def commands(self):
        return [line.split(" ")[1] for line in self.called()]

    def on(self, sock):
        return [line for line in self.called() if line.startswith((sock or "main") + " ")]


def _wait(predicate, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    return None


class TestReferenceParsing(unittest.TestCase):
    """The registry, repository and pinned reference an image implies."""

    def test_ghcr_reference_keeps_the_pinned_digest(self):
        image = ("ghcr.io/sergiiob/exl3xpu-mixedk:20261014@sha256:" + "9" * 64)
        self.assertEqual(images.split_reference(image),
                         ("ghcr.io", "sergiiob/exl3xpu-mixedk", "20261014@sha256:" + "9" * 64))
        self.assertEqual(images.scheme("ghcr.io"), "https")
        self.assertEqual(images.registry_label(image), "ghcr.io")

    def test_docker_hub_is_implied_and_named(self):
        self.assertEqual(images.split_reference("vllm/vllm-openai-xpu:v0.31.0@sha256:" + "a" * 64),
                         ("registry-1.docker.io", "vllm/vllm-openai-xpu",
                          "v0.31.0@sha256:" + "a" * 64))
        self.assertEqual(images.split_reference("ubuntu"),
                         ("registry-1.docker.io", "library/ubuntu", "latest"))
        self.assertEqual(images.registry_label("openvino/model_server:2026.4.1"), "Docker Hub")

    def test_a_loopback_registry_is_plain_http(self):
        self.assertEqual(images.split_reference("127.0.0.1:5000/team/engine:1"),
                         ("127.0.0.1:5000", "team/engine", "1"))
        self.assertEqual(images.scheme("127.0.0.1:5000"), "http")
        self.assertEqual(images.scheme("localhost:5000"), "http")

    def test_an_empty_or_unusable_reference_is_an_error(self):
        for bad in ("", "   ", None):
            with self.assertRaises(ValueError):
                images.split_reference(bad)

    def test_verdict_keeps_the_larger_of_ten_gib_and_a_tenth(self):
        small = images.verdict(4 * GIB, total=50 * GIB, free=30 * GIB)
        self.assertEqual(small["floor_bytes"], 10 * GIB)      # 10% of 50 GiB < 10 GiB
        self.assertTrue(small["ok"])
        large = images.verdict(4 * GIB, total=400 * GIB, free=30 * GIB)
        self.assertEqual(large["floor_bytes"], 40 * GIB)     # 10% of 400 GiB > 10 GiB
        self.assertFalse(large["ok"])
        self.assertFalse(images.verdict(4 * GIB, total=None, free=None)["known"])


class ImageCase(LauncherStateCase):
    def setUp(self):
        super().setUp()
        self.registry = Registry()
        self.registry.start()
        self.addCleanup(self.registry.stop)
        self.image = (f"127.0.0.1:{self.registry.server_port}/{self.registry.repo}"
                      f":1@sha256:{'b' * 64}")
        with images._LOCK:      # each test starts from a cold cache
            images._SIZE_CACHE.clear()
            images._PENDING.clear()

    def _probe(self, wait=8.0):
        """Let `images` reach this test's own registry for the whole test."""
        patch = mock.patch.object(images, "PROBE_WAIT_S", wait)
        patch.start()
        self.addCleanup(patch.stop)

    def _disk(self, total, free):
        """A small fake disk: mocked shutil.disk_usage for every caller."""
        patch = mock.patch.object(images.shutil, "disk_usage",
                                  return_value=mock.Mock(total=total, free=free, used=total - free))
        patch.start()
        self.addCleanup(patch.stop)

    def _built(self, rid, port, sock=""):
        tokens = ["docker"] + (["-H", f"unix://{sock}"] if sock else []) + ["run", "--rm", self.image]
        return {"rid": rid, "model_name": "Qwen", "served_name": "qwen", "engine": "vllm",
                "kind": "vllm", "gpus": [0], "ctx": 32768, "native": False,
                "cname": f"b70-{rid}", "docker_sock": sock, "effective_binary": self.image,
                "detected": True, "image_hint": "", "cmd": " ".join(tokens), "tokens": tokens,
                "endpoint": f"http://127.0.0.1:{port}/v1"}

    def _cfg(self, port, **extra):
        cfg = {"model_id": "img-test", "engine": "vllm", "port": port, "gpus": [0],
               "ctx": 32768, "no_test": True}
        cfg.update(extra)
        return cfg

    def _launch(self, docker_env=None, sock="", **cfg_extra):
        port = support_env.free_port()
        cfg = self._cfg(port, **cfg_extra)
        built = self._built("img-test-vllm", port, sock=sock)
        docker = _Docker(**(docker_env or {}))
        docker.__enter__()
        self.addCleanup(docker.__exit__, None, None, None)
        rid = runtime.launch(cfg, built)
        self.addCleanup(lambda: runtime.RUNNING.pop(rid, None))
        return rid, docker

    def _entry(self, rid):
        return runtime.RUNNING[rid]

    def _wait_exited(self, rid):
        return _wait(lambda: next((e for e in runtime.servers_snapshot()
                                   if e["id"] == rid and e["status"] == "exited"), None), 15)

    def tearDown(self):
        for rid, entry in list(runtime.RUNNING.items()):
            if entry.get("status") in runtime.LIVE_STATES:
                runtime.stop_server(rid)
        for _rid, entry in list(runtime.RUNNING.items()):
            proc = entry.get("proc")
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
        self.doCleanups()
        super().tearDown()


# ============================================================ F1: llama_bin

class TestConfiguredNativeBinary(ImageCase):
    """A `llama_bin` that is set but unusable is named in the plan instead of
    silently turning the launch into a container."""

    def _plan(self, path):
        catalog.SETTINGS["llama_bin"] = str(path)
        return builders.build({"model_id": "qwen36-35b", "engine": "llamacpp",
                              "gpus": [0], "ctx": 32768, "dry_run": True})

    def test_missing_binary_warns_with_its_path_and_the_container_it_uses(self):
        missing = TMP / "gone-llama-bin" / "llama-server"
        plan = self._plan(missing)
        self.assertFalse(plan["native"])
        self.assertEqual(plan["tokens"][0], "docker")
        warning = next((w for w in plan["warnings"] if "llama_bin" in w), "")
        self.assertIn(str(missing), warning)
        self.assertIn("does not exist", warning)
        self.assertIn("runs the engine in a container", warning)
        self.assertIn("Fix the setting", warning)

    def test_binary_that_is_not_executable_warns_too(self):
        target = TMP / "not-exec" / "llama-server"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\0" * 64)          # a file, but not runnable
        plan = self._plan(target)
        self.assertFalse(plan["native"])
        warning = next((w for w in plan["warnings"] if "llama_bin" in w), "")
        self.assertIn("is not executable", warning)
        self.assertIn(str(target), warning)

    def test_a_usable_binary_still_runs_natively_without_the_warning(self):
        target = TMP / "good-bin" / "llama-server"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\0" * 64)
        target.chmod(0o755)
        plan = self._plan(target)
        self.assertTrue(plan["native"])
        self.assertEqual(plan["tokens"][0], str(target))
        self.assertFalse([w for w in plan["warnings"] if "runs the engine in a container" in w])


# ================================== F2/F3: what an image costs and where it is

class TestImageFacts(ImageCase):
    """The numbers a yes commits to, measured — never "several GB"."""

    def test_registry_size_comes_from_the_amd64_manifest_behind_a_token(self):
        self._probe()
        found = images.compressed_bytes(self.image)
        self.assertEqual(found, sum(LAYER_SIZES))
        # an anonymous pull token, exactly like ghcr.io: 401, then the manifest
        self.assertEqual(self.registry.requests[0][1], None)
        self.assertTrue(any(auth == "Bearer anon-token" for _path, auth in self.registry.requests))
        self.assertTrue(any(path.startswith("/token") for path, _auth in self.registry.requests))

    def test_size_is_cached_per_image(self):
        self._probe()
        self.assertEqual(images.size(self.image)["compressed_bytes"], sum(LAYER_SIZES))
        asked = len(self.registry.requests)
        self.assertEqual(images.size(self.image)["compressed_bytes"], sum(LAYER_SIZES))
        self.assertEqual(len(self.registry.requests), asked, "the second answer came from the cache")

    def test_unaskable_registry_says_unknown_and_never_raises(self):
        images.PROBE_WAIT_S = 8.0
        try:
            unknown = images.compressed_bytes("127.0.0.1:1/none/none:1@sha256:" + "d" * 64)
        finally:
            images.PROBE_WAIT_S = 0.0
        self.assertIsNone(unknown)
        self.assertIsNone(images.size("127.0.0.1:1/none/none:1", wait=0))

    def test_estimate_is_four_times_compressed_and_says_it_is_one(self):
        self.assertEqual(images.unpacked_estimate(4 * GIB), 16 * GIB)
        facts = {"compressed_bytes": 4 * GIB, "unpacked_bytes": 16 * GIB,
                 "registry": "127.0.0.1", "free_bytes": 100 * GIB, "after_bytes": 84 * GIB,
                 "need_bytes": 16 * GIB, "store": "/data/sata2"}
        sentence = " ".join(le.pull_cost(facts))
        self.assertIn("4.0 GiB", sentence)
        self.assertIn("16.0 GiB", sentence)
        self.assertIn("estimate", sentence)
        self.assertIn("/data/sata2", sentence)
        self.assertIn("84.0 GiB", sentence)

    def test_free_space_is_read_from_the_store_that_receives_the_image(self):
        self._disk(total=200 * GIB, free=50 * GIB)
        with _Docker(FAKE_ROOT=str(TMP / "docker-root")):
            root, total, free = images.store("")
        self.assertEqual(root, str(TMP / "docker-root"))
        self.assertEqual((total, free), (200 * GIB, 50 * GIB))

    def test_isolated_socket_falls_back_to_its_own_store(self):
        # the EXL3 dockerd is not up before a launch: settings name its store
        with _Docker():
            root, _total, _free = images.store("/run/le-images-exl3.sock",
                                               fallback_root="/big/b70-exl3-docker")
        self.assertEqual(root, "/big/b70-exl3-docker")

    def test_the_download_question_carries_the_sizes_and_the_free_space(self):
        self._probe()
        self._disk(total=200 * GIB, free=100 * GIB)
        rid, docker = self._launch({"FAKE_ROOT": str(TMP / "docker-root"), "FAKE_IMAGE": "0"})
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_not_pulled")
        message = entry["error"]
        self.assertIn("4.0 GiB", message)          # the registry's own size
        self.assertIn("16.0 GiB", message)         # the estimate unpacked
        self.assertIn("100.0 GiB", message)        # free where it lands
        self.assertIn("estimate", message)
        self.assertIn("Nothing was downloaded", message)
        self.assertEqual(entry["compressed_bytes"], 4 * GIB)
        self.assertEqual(entry["free_bytes"], 100 * GIB)
        self.assertEqual(entry["store"], str(TMP / "docker-root"))
        self.assertFalse([cmd for cmd in docker.commands() if cmd == "pull"])

    def test_a_pull_that_would_fill_the_disk_is_refused_with_the_numbers(self):
        self._probe()
        # 4 GiB compressed -> about 16 GiB unpacked; 12 GiB free on a 100 GiB disk
        self._disk(total=100 * GIB, free=12 * GIB)
        rid, docker = self._launch({"FAKE_ROOT": str(TMP / "docker-root"), "FAKE_IMAGE": "0",
                                    "FAKE_PULL": "1"}, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "disk_low")
        self.assertEqual(entry["error_title"], "Not enough free disk for the engine image")
        self.assertIn("16.0 GiB", entry["error"])
        self.assertIn("12.0 GiB", entry["error"])
        self.assertIn("short", entry["error"])
        self.assertIn("--pull-anyway", entry["error_next"][-1])
        self.assertEqual(entry["need_bytes"], 16 * GIB)
        self.assertEqual(entry["floor_bytes"], 10 * GIB)   # max(10 GiB, 10% of 100 GiB)
        self.assertFalse([cmd for cmd in docker.commands() if cmd == "pull"],
                         "the refused pull must not have started")

    def test_pull_anyway_overrides_the_disk_check(self):
        self._probe()
        self._disk(total=100 * GIB, free=12 * GIB)
        rid, docker = self._launch({"FAKE_ROOT": str(TMP / "docker-root"), "FAKE_IMAGE": "0",
                                    "FAKE_PULL": "1"}, pull=True, pull_anyway=True)
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        self.assertIn("pull", docker.commands())
        self.assertNotEqual(self._entry(rid).get("error_code"), "disk_low")

    def test_a_comfortable_disk_pulls_without_asking_again(self):
        self._probe()
        self._disk(total=1000 * GIB, free=500 * GIB)
        rid, docker = self._launch({"FAKE_ROOT": str(TMP / "docker-root"), "FAKE_IMAGE": "0",
                                    "FAKE_PULL": "1"}, pull=True)
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        self.assertIn("pull", docker.commands())


# ================================== F2: the image is on this computer already

class TestLocalCopy(ImageCase):
    """An isolated daemon has its own store: an image in the main Docker store
    is copied — never called "not on this computer", never downloaded again."""

    SOCK = "/run/le-images-exl3.sock"

    def setUp(self):
        super().setUp()
        # the copy lands on the disk that holds the isolated daemon's store
        self._disk(total=1000 * GIB, free=900 * GIB)

    def test_isolated_daemon_says_where_the_image_is_instead_of_denying_it(self):
        rid, docker = self._launch({"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0"}, sock=self.SOCK)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_not_pulled")
        self.assertIn("on this computer, in your main Docker store", entry["error"])
        self.assertNotIn("is not on this computer", entry["error"])
        self.assertEqual(entry["copy_from"], "")
        self.assertTrue(any("docker save" in step for step in entry["error_next"]))
        self.assertFalse([cmd for cmd in docker.commands() if cmd == "pull"])

    def test_consent_copies_from_the_main_store_and_downloads_nothing(self):
        rid, docker = self._launch({"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0",
                                    "FAKE_SIZE": str(2 * GIB)}, sock=self.SOCK, pull=True)
        entry = self._entry(rid)
        pull = _wait(lambda: entry.get("pull") if entry.get("pull", {}).get("finished") else None)
        self.assertIsNotNone(pull, "the copy never finished")
        self.assertEqual(pull["mode"], "copy")
        self.assertEqual(pull["pct"], 0)          # 4 KiB streamed of a 2 GiB image
        self.assertIn("main Docker store", pull["note"])
        self.assertEqual(pull["source"], "")
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        main = self._calls(docker, "")
        isolated = self._calls(docker, self.SOCK)
        self.assertIn("save " + self.image, main)
        self.assertIn("load", [call.split(" ")[0] for call in isolated])
        self.assertNotIn("pull", [call.split(" ")[0] for call in main])
        self.assertEqual([cmd for cmd in docker.commands() if cmd == "pull"], [],
                         "a local copy is never a download")
        log = self._log(entry)
        self.assertIn("Copying engine image", log)
        self.assertIn("no download", log)

    def test_a_main_store_that_cannot_export_falls_back_to_a_download(self):
        rid, docker = self._launch({"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0",
                                    "FAKE_SAVE_RC": "1"}, sock=self.SOCK, pull=True)
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        self.assertIn("pull", self._commands(docker, self.SOCK))
        log = self._log(self._entry(rid))
        self.assertIn("could not export the image", log)
        self.assertIn("downloading it instead", log)

    def _log(self, entry):
        with open(entry["log"], encoding="utf-8") as stream:
            return stream.read()

    def _calls(self, docker, sock):
        """`<command> <args>` for the calls made on one socket."""
        prefix = (sock or "main") + " "
        return [line[len(prefix):] for line in docker.called() if line.startswith(prefix)]

    def _commands(self, docker, sock):
        return [call.split(" ")[0] for call in self._calls(docker, sock)]


# ================================================ F9: what a load time covers

class TestLoadTime(ImageCase):
    """`load_s` is the engine's load, not the download that came before it."""

    def _entry(self, rid, **extra):
        log = TMP / f"img-{rid}.log"
        log.write_text("ENGINE STARTED\n")
        now = time.time()
        entry = {"id": rid, "status": "starting", "model": "Muse", "model_id": "muse-glimmer",
                 "model_name": "Muse", "served_name": "muse", "engine": "llamacpp", "kind": "gguf",
                 "cfg": {"no_test": True}, "test": {"state": "passed"}, "cname": "", "native": True,
                 "proc": None, "pid": None, "log": str(log), "port": support_env.free_port(),
                 "endpoint": "http://127.0.0.1:1/v1", "started": "s", "started_at": now - 400,
                 "launch_ts": now - 400, "engine_started_at": now - 20, "ready_at": None,
                 "phase": "loading weights", "cmd": "/opt/llama-server -m x.gguf", "gpus": [0],
                 "tokens_in": 0, "tokens_out": 0, "requests": 0, "_metrics_ts": now,
                 "pull": {"finished": now - 30, "pct": 100}}
        entry.update(extra)
        runtime.RUNNING[rid] = entry
        self.addCleanup(lambda: runtime.RUNNING.pop(rid, None))
        return entry

    def test_load_time_starts_when_the_engine_starts_not_at_launch_accept(self):
        entry = self._entry("muse-glimmer-llamacpp-8101")
        with mock.patch.object(runtime, "engine_models", return_value=["muse"]):
            ready = _wait(lambda: next((e for e in runtime.servers_snapshot()
                                        if e["id"] == entry["id"] and e["status"] == "running"), None))
        self.assertIsNotNone(ready, "the entry never became ready")
        self.assertLess(entry["load_s"], 60, "the image download was counted as load time")
        self.assertGreater(entry["load_s"], 5)
        history = json.loads(runtime.LOAD_HISTORY_PATH.read_text())
        self.assertLess(history["muse-glimmer:llamacpp"][-1], 60)
        self.assertEqual(ready["engine_started_at"], entry["engine_started_at"])

    def test_a_download_in_progress_is_not_reported_as_a_slow_load(self):
        entry = self._entry("muse-glimmer-llamacpp-8102", engine_started_at=None,
                            launch_ts=time.time() - 2000,
                            pull={"finished": None, "pct": 12})
        self.assertFalse(le.slow_load(entry), "a download is not a slow load")
        entry["pull"] = {"finished": time.time(), "pct": 100}
        entry["engine_started_at"] = None
        entry["launch_ts"] = time.time() - 5000
        note = le.slow_load(entry)
        self.assertIsNotNone(note)
        self.assertIn("This load has taken", note.message)

    def test_elapsed_prefers_the_engine_start(self):
        now = time.time()
        entry = {"launch_ts": now - 400, "engine_started_at": now - 20}
        self.assertAlmostEqual(le.elapsed_s(entry, now), 20, delta=1)
        self.assertAlmostEqual(le.elapsed_s({"launch_ts": now - 400}, now), 400, delta=1)


if __name__ == "__main__":
    unittest.main()
