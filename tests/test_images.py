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
import argparse
import contextlib
import io
import json
import os
import signal
import socket
import socketserver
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

import cli
from b70launcher import builders, catalog, http_api, images, launch_errors as le, paths, runtime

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
        if srv.hang:
            time.sleep(srv.hang)
        if self.path.startswith("/token"):
            self._json(200, {"token": "anon-token"})
            return
        if not self.path.startswith("/v2/"):
            self.send_error(404)
            return
        # The distribution API serves a manifest by tag OR by digest, never by
        # both: `tag@sha256:…` is not a route (it encodes to `tag%40sha256:…`).
        # A real registry answers 404 for it, so this one does too.
        if "@" in self.path or "%40" in self.path.lower():
            srv.grammar_violations.append(self.path)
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
        self.hang = 0.0
        self.requests = []
        self.grammar_violations = []

    def start(self):
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self.shutdown()
        self.server_close()
        self._thread.join(5)


class _ApiHandler(BaseHTTPRequestHandler):
    """The Engine API's image document, `?manifests=1` included."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        srv = self.server
        srv.requests.append(self.path)
        if srv.status != 200:
            self.send_response(srv.status)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.dumps({"Id": srv.image_id, "Size": srv.content,
                           "Manifests": srv.manifests}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if srv.drip:
            # a listener that is not really Docker, or a daemon at the end of its
            # patience: one byte per interval, never a read timeout. The caller
            # hangs up when its own budget is spent, which is the point.
            for byte in body:
                try:
                    self.wfile.write(bytes((byte,)))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                time.sleep(srv.drip)
            return
        self.wfile.write(body)


class _UnixHTTPServer(ThreadingHTTPServer):
    """An HTTP server on an AF_UNIX socket: exactly how the Docker Engine API
    is reached on a local daemon (DOCKER_HOST=unix://…, /var/run/docker.sock)."""

    daemon_threads = True
    address_family = socket.AF_UNIX

    def server_bind(self):
        # no host/port to canonicalise: the address is a path
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "unix", 0


class EngineApi:
    """A fake Docker Engine API on a unix socket in a temp dir.

    It answers `GET /images/<ref>/json?manifests=1` with the document a real
    Docker 29 daemon on the containerd store sends: `Size` is the *compressed*
    content, and `Manifests[].ImageData.Size.Unpacked` is the unpacked snapshot
    size — the number `docker image inspect` never carries.
    """

    def __init__(self, unpacked=None, content=1024, available=True, status=200,
                 image_id=None, name=None, drip=0.0):
        self.dir = TMP / f"engine-api-{time.time_ns()}"
        self.dir.mkdir()
        self.path = str(self.dir / (name or "docker.sock"))
        self.image_id = image_id or "sha256:" + "0" * 64
        self.server = _UnixHTTPServer(self.path, _ApiHandler)
        self.server.requests = []
        self.server.status = status
        self.server.drip = drip
        self.server.content = content
        self.server.image_id = self.image_id
        manifest = {"ID": self.image_id, "Kind": "image", "Available": available,
                    "Size": {"Content": content,
                             "Total": content + (unpacked if available and unpacked else 0)}}
        if available and unpacked:
            manifest["ImageData"] = {"Platform": {"os": "linux", "architecture": "amd64"},
                                     "Size": {"Unpacked": unpacked}}
        self.server.manifests = [manifest]

    @property
    def host(self):
        """The DOCKER_HOST that points a plain `docker` at this socket."""
        return "unix://" + self.path

    @property
    def requests(self):
        return self.server.requests

    def start(self):
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(5)
        try:
            os.unlink(self.path)
        except OSError:
            pass


# The Docker client as far as the launcher is concerned. Every call is
# recorded as "<socket|main> <command> …"; the answers come from the env.
FAKE_DOCKER = r"""#!{python}
# The Docker client as far as the launcher is concerned. Every call is recorded
# as "<socket|main> <command> …" and each daemon keeps its own little image
# store in a JSON file, so "the same image is in the main store but not in the
# isolated one" is a state, not a mock knob.
import json, os, sys, time

args = sys.argv[1:]
sock = ""
if args[:1] == ["-H"]:
    sock, args = args[1].replace("unix://", "", 1), args[2:]
cmd = args[0] if args else ""
with open(os.environ["FAKE_CALLS"], "a") as log:
    log.write((sock or "main") + " " + " ".join(args) + "\n")

DOWN = [part.strip() for part in os.environ.get("FAKE_DOWN_SOCKS", "").split(",") if part.strip()]
if sock and sock in DOWN:
    # the isolated dockerd is not up (it only runs during a launch)
    sys.stderr.write("Cannot connect to the Docker daemon at unix://" + sock
                     + ". Is the docker daemon running?\n")
    sys.exit(1)

STATE = os.environ["FAKE_STATE"]
try:
    with open(STATE) as stream:
        state = json.load(stream)
except Exception:
    state = {}
# a call writes the state back only if it changed it: a read-only call (an
# inspect from a state poll) that started before the test changed the store
# must not put the old store back when it exits
AS_READ = json.dumps(state, sort_keys=True)
dae = state.setdefault(sock or "main", {})

# The content identity: what both daemons must agree on after a copy. The ids
# they show never agree: a containerd-store image reports the manifest digest
# as its id, a classic-store copy reports its config digest.
LAYERS = os.environ.get("FAKE_LAYERS") and json.loads(os.environ["FAKE_LAYERS"]) or [
    "sha256:" + "1" * 64, "sha256:" + "2" * 64]
CONFIG = os.environ.get("FAKE_CONFIG") and json.loads(os.environ["FAKE_CONFIG"]) or {
    "Env": ["PATH=/usr/local/bin"], "Cmd": ["/srv/engine", "--serve"], "WorkingDir": "/srv"}
MAIN_ID = os.environ.get("FAKE_ID", "sha256:" + "0" * 64)
LOADED_ID = os.environ.get("FAKE_LOADED_ID", "sha256:" + "f" * 64)
REF = os.environ.get("FAKE_REF", "")
SIZE = int(os.environ.get("FAKE_SIZE", "1024"))
CLASSIC_DRIVER_STATUS = os.environ.get(
    "FAKE_CLASSIC_STATUS", '[["Backing Filesystem","extfs"],["Supports d_type","true"]]')
TAG_PREFIX = "b70-local/"


def env(name, default=""):
    return os.environ.get(name, default)


if not dae.get("seeded"):
    dae.update(seeded=True, images={}, tags={}, removed=[])
    present = env("FAKE_ISOLATED_IMAGE" if sock else "FAKE_IMAGE") == "1"
    if present:
        dae["images"][MAIN_ID] = {"layers": list(LAYERS), "config": dict(CONFIG), "size": SIZE}
        if REF:
            dae["tags"][REF] = MAIN_ID
    if sock and env("FAKE_LOCAL_TAG") == "1":
        # what a verified copy left behind: the launcher-local tag, no digest.
        # FAKE_LOCAL_TAG_LAYERS makes it a hand-made tag instead: a name anyone
        # can create, over bytes nobody proved.
        layers = (json.loads(env("FAKE_LOCAL_TAG_LAYERS")) if env("FAKE_LOCAL_TAG_LAYERS")
                  else list(LAYERS))
        dae["images"][LOADED_ID] = {"layers": layers, "config": dict(CONFIG), "size": SIZE}
        if env("FAKE_LOCAL_TAG_NAME") and REF:
            dae["tags"][env("FAKE_LOCAL_TAG_NAME")] = LOADED_ID


def resolve(ref):
    if ref in dae["tags"]:
        return dae["tags"][ref]
    if ref in dae["images"]:
        return ref
    return None


def finish(rc=0):
    if json.dumps(state, sort_keys=True) != AS_READ:
        with open(STATE + ".tmp" + str(os.getpid()), "w") as stream:
            json.dump(state, stream)
        os.replace(STATE + ".tmp" + str(os.getpid()), STATE)   # never seen half-written
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(rc)


def say(text):
    sys.stdout.write(text)
    sys.stdout.flush()


def fail(text, rc=1):
    sys.stderr.write(text + "\n")
    finish(rc)


if cmd == "info":
    fmt = args[args.index("--format") + 1] if "--format" in args else ""
    if "DriverStatus" in fmt:
        # Which store that daemon keeps images in: Docker 29's containerd store
        # reports ["driver-type","io.containerd.snapshotter.v1"], a legacy
        # graphdriver reports its own pairs and no driver-type. The isolated
        # EXL3 daemon is on classic overlay2, the main one is FAKE_DRIVER_STATUS.
        say(env("FAKE_ISOLATED_DRIVER_STATUS" if sock else "FAKE_DRIVER_STATUS",
                CLASSIC_DRIVER_STATUS) + "\n")
        finish(0)
    root = env("FAKE_ROOT")
    if sock or not root:
        finish(1)
    say(root + "\n")
    finish(0)

if cmd == "context":
    # `docker context inspect --format '{{.Endpoints.docker.Host}}'`: the CLI's
    # current context (DOCKER_CONTEXT, else config.json's currentContext) is
    # what "the default daemon" means — rootless and Docker Desktop for Linux
    # both live there, on a socket that is not /var/run/docker.sock
    endpoint = env("FAKE_CONTEXT_ENDPOINT", "unix:///var/run/docker.sock")
    if endpoint == "fail":
        fail('error during connect: context "' + env("DOCKER_CONTEXT", "default")
             + '" does not exist', 1)
    say(endpoint + "\n")
    finish(0)

if cmd == "image":
    sub = args[1] if len(args) > 1 else ""
    if sub == "inspect":
        rest = args[2:]
        fmt = "{{.Id}}"
        if rest[:1] == ["--format"]:
            fmt, rest = rest[1], rest[2:]
        ref = rest[0] if rest else ""
        found = resolve(ref)
        if found is None:
            fail("Error: No such image: " + ref)
        if "json" in fmt and env("FAKE_IDENTITY_RC"):
            # the daemon cannot describe the image (a corrupt manifest, an
            # unfinished unpack): its content cannot be read, so it cannot be
            # proved either
            fail("Error response from daemon: " + env("FAKE_IDENTITY_ERR", "unexpected EOF"),
                 int(env("FAKE_IDENTITY_RC")))
        ident = dae["images"][found]
        if "json" in fmt:
            # exactly what the real CLI prints: no "Manifests" — `docker image
            # inspect` has no --manifests flag, so the unpacked snapshot size is
            # not in this document whatever the store is (see the fake Engine
            # API below, which is where Docker does answer it).
            say(json.dumps({"Id": found,
                            "RepoTags": [n for n, i in dae["tags"].items() if i == found],
                            "Size": ident["size"],
                            "RootFS": {"Type": "layers", "Layers": ident["layers"]},
                            "Config": ident["config"]}) + "\n")
        elif "{{.Size}}" in fmt:
            say(found + " " + str(ident["size"]) + "\n")
        else:
            say(found + "\n")
        finish(0)
    if sub == "rm":
        ref = args[2] if len(args) > 2 else ""
        found = resolve(ref)
        if found is None:
            fail("Error: No such image: " + ref)
        dae["removed"].append(found)
        dae["images"].pop(found, None)
        for name in [n for n, i in dae["tags"].items() if i == found]:
            dae["tags"].pop(name)
        say("Untagged: " + ref + "\n")
        finish(0)
    finish(0)

if cmd == "tag":
    src, name = (args[1], args[2]) if len(args) > 2 else ("", "")
    if env("FAKE_TAG_RC"):
        fail("Error response from daemon: " + env("FAKE_TAG_ERR", "no such image"), int(env("FAKE_TAG_RC")))
    found = resolve(src)
    if found is None:
        fail("Error response from daemon: No such image: " + src)
    dae["tags"][name] = found
    finish(0)

if cmd == "save":
    ref = args[1] if len(args) > 1 else ""
    if env("FAKE_SAVE_RC"):
        fail(env("FAKE_SAVE_ERR", "Error response from daemon: layer does not exist"), int(env("FAKE_SAVE_RC")))
    if resolve(ref) is None:
        fail("Error response from daemon: No such image: " + ref)
    if env("FAKE_SAVE_WARN"):
        sys.stderr.write(env("FAKE_SAVE_WARN") + "\n")
        sys.stderr.flush()
    chunks = int(env("FAKE_SAVE_CHUNKS", "0"))
    pause = float(env("FAKE_SAVE_SLEEP", "0"))
    if chunks:
        for _ in range(chunks):
            sys.stdout.buffer.write(b"x" * int(env("FAKE_SAVE_CHUNK_BYTES", str(1 << 20))))
            sys.stdout.buffer.flush()
            time.sleep(pause)
    else:
        sys.stdout.buffer.write(b"x" * int(env("FAKE_SAVE_BYTES", "4096")))
        sys.stdout.buffer.flush()
    finish(0)

if cmd == "load":
    if env("FAKE_LOAD_RC"):
        # a full disk: load exits early, which is what the save side sees as a
        # broken pipe — the cause is only in load's own words
        try:
            sys.stdin.buffer.read1(256)
        except Exception:
            pass
        fail(env("FAKE_LOAD_ERR", "Error response from daemon: write /data/sata2/docker/x: no space left on device"),
             int(env("FAKE_LOAD_RC")))
    sys.stdin.buffer.read()
    layers = json.loads(env("FAKE_LOAD_LAYERS")) if env("FAKE_LOAD_LAYERS") else list(LAYERS)
    config = json.loads(env("FAKE_LOAD_CONFIG")) if env("FAKE_LOAD_CONFIG") else dict(CONFIG)
    dae["images"][LOADED_ID] = {"layers": layers, "config": config, "size": SIZE}
    # nothing else: `save | load` keeps no digest and no repository tag, so the
    # pinned reference the main store knew is NOT in this daemon afterwards
    if env("FAKE_LOAD_SILENT") != "1":
        say("Loaded image ID: " + LOADED_ID + "\n")
    finish(0)

if cmd == "pull":
    if env("FAKE_PULL_RC"):
        fail("Error response from daemon: " + env("FAKE_PULL_ERR", "unknown"), int(env("FAKE_PULL_RC")))
    say("aaa111bbb222: Pull complete\nStatus: Downloaded newer image\n")
    finish(0)

if cmd == "run":
    say("ENGINE STARTED\n")
    finish(7)

finish(0)
"""


class _Docker:
    """A fake `docker` on PATH in a fresh temp dir; `.calls` lists every call."""

    def __init__(self, ref="", **env):
        self.dir = TMP / f"img-docker-{time.time_ns()}"
        self.dir.mkdir()
        self.calls = self.dir / "calls.txt"
        self.state = self.dir / "state.json"
        script = self.dir / "docker"
        script.write_text(FAKE_DOCKER.replace("{python}", sys.executable))
        script.chmod(0o755)
        self.env = {"PATH": str(self.dir), "FAKE_CALLS": str(self.calls),
                    "FAKE_STATE": str(self.state), "FAKE_REF": ref}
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

    def store(self, sock=""):
        """That daemon's little image store, as the fake docker left it."""
        try:
            return json.loads(self.state.read_text()).get(sock or "main") or {}
        except (OSError, ValueError):
            return {}

    def forget(self, sock=""):
        """Empty that daemon's store, as `docker image rm` or a prune would."""
        try:
            state = json.loads(self.state.read_text())
        except (OSError, ValueError):
            return
        daemon = state.setdefault(sock or "main", {})
        daemon["images"], daemon["tags"] = {}, {}
        tmp = self.state.with_name(self.state.name + ".forget")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.state)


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
        # a manifest reference is a tag OR a digest: the digest wins, alone
        self.assertEqual(images.split_reference(image),
                         ("ghcr.io", "sergiiob/exl3xpu-mixedk", "sha256:" + "9" * 64))
        self.assertEqual(images.scheme("ghcr.io"), "https")
        self.assertEqual(images.registry_label(image), "ghcr.io")

    def test_docker_hub_is_implied_and_named(self):
        self.assertEqual(images.split_reference("vllm/vllm-openai-xpu:v0.31.0@sha256:" + "a" * 64),
                         ("registry-1.docker.io", "vllm/vllm-openai-xpu",
                          "sha256:" + "a" * 64))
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

    def test_a_verified_copy_gets_a_local_tag_made_from_the_digest(self):
        # Docker cannot tag by digest, and a copy keeps no digest: the name is
        # derived from it instead, under the launcher's own namespace
        self.assertEqual(images.local_tag("ghcr.io/sergiiob/exl3xpu-mixedk:20261014@sha256:" + "9" * 64),
                         "b70-local/exl3xpu-mixedk:" + "9" * images.LOCAL_TAG_HEX)
        self.assertEqual(images.local_tag("vllm/vllm-openai-xpu:v0.31.0@sha256:" + "a" * 64),
                         "b70-local/vllm-openai-xpu:" + "a" * images.LOCAL_TAG_HEX)
        self.assertIsNone(images.local_tag("ubuntu:24.04"))    # no digest, nothing to derive
        self.assertIsNone(images.local_tag(""))

    def test_load_reports_the_id_it_created(self):
        self.assertEqual(images.loaded_reference("Loaded image ID: sha256:" + "f" * 64),
                         "sha256:" + "f" * 64)
        self.assertEqual(images.loaded_reference("Loaded image: engine:latest"), "engine:latest")
        self.assertIsNone(images.loaded_reference(""))

    def test_verdict_keeps_the_larger_of_ten_gib_and_a_tenth(self):
        small = images.verdict(4 * GIB, total=50 * GIB, free=30 * GIB)
        self.assertEqual(small["floor_bytes"], 10 * GIB)      # 10% of 50 GiB < 10 GiB
        self.assertTrue(small["ok"])
        large = images.verdict(4 * GIB, total=400 * GIB, free=30 * GIB)
        self.assertEqual(large["floor_bytes"], 40 * GIB)     # 10% of 400 GiB > 10 GiB
        self.assertFalse(large["ok"])
        self.assertFalse(images.verdict(4 * GIB, total=None, free=None)["known"])


def _cold_image_caches():
    """Every per-image cache back to empty: a size probed by an earlier test, a
    probe still in flight, and the store type `docker info` reported. Asked by
    name because they are private — a cache that is not there yet is simply
    cold, and a renamed one is found again by the tests that need it."""
    with images._LOCK:
        for name in ("_SIZE_CACHE", "_PENDING", "_STORE_CACHE"):
            getattr(images, name, {}).clear()


class ImageCase(LauncherStateCase):
    def setUp(self):
        super().setUp()
        self.registry = Registry()
        self.registry.start()
        self.addCleanup(self.registry.stop)
        self.image = (f"127.0.0.1:{self.registry.server_port}/{self.registry.repo}"
                      f":1@sha256:{'b' * 64}")
        _cold_image_caches()    # each test starts from a cold cache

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

    def _built(self, rid, port, sock="", image=None):
        image = image or self.image
        # the head every builder emits: docker_cmd + `docker run --pull=never
        # --rm --name …` (common.run_head), then the image
        tokens = (["docker"] + (["-H", f"unix://{sock}"] if sock else [])
                  + ["run", "--pull=never", "--rm", "--name", f"b70-{rid}", image])
        return {"rid": rid, "model_name": "Qwen", "served_name": "qwen", "engine": "vllm",
                "kind": "vllm", "gpus": [0], "ctx": 32768, "native": False,
                "cname": f"b70-{rid}", "docker_sock": sock, "effective_binary": image,
                "detected": True, "image_hint": "", "cmd": " ".join(tokens), "tokens": tokens,
                "endpoint": f"http://127.0.0.1:{port}/v1"}

    def _cfg(self, port, **extra):
        cfg = {"model_id": "img-test", "engine": "vllm", "port": port, "gpus": [0],
               "ctx": 32768, "no_test": True}
        cfg.update(extra)
        return cfg

    def _fake_docker(self, ref=None, **env):
        """One fake Docker for the whole test: its state file is what makes \"the
        copy the first launch made\" a fact the second launch can see."""
        docker = _Docker(self.image if ref is None else ref, **env)
        docker.__enter__()
        self.addCleanup(docker.__exit__, None, None, None)
        return docker

    def _launch_again(self, docker, sock="", image=None, **cfg_extra):
        """Another launch against a fake Docker that is already up."""
        port = support_env.free_port()
        cfg = self._cfg(port, **cfg_extra)
        built = self._built("img-test-vllm", port, sock=sock, image=image)
        rid = runtime.launch(cfg, built)
        self.addCleanup(lambda: runtime.RUNNING.pop(rid, None))
        return rid

    def _the_run(self, docker):
        """The `run` call on the isolated daemon, once it has been made.

        The fake Docker records a call when it starts, and an entry is "exited"
        a moment later: reading the list straight after the exit races that
        write, so the call is waited for."""
        return _wait(lambda: next((call for call in self._calls(docker, self.SOCK)
                                   if call.startswith("run ")), None))

    def _launch(self, docker_env=None, sock="", **cfg_extra):
        docker = self._fake_docker(**(docker_env or {}))
        return self._launch_again(docker, sock, **cfg_extra), docker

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

    def test_the_registry_is_asked_by_digest_alone(self):
        """A manifest reference is a tag OR a digest. `tag@sha256:…` is not a
        route on any registry (it encodes to `tag%40sha256:…`), and this fake
        registry answers 404 for it exactly like the real ones."""
        self._probe()
        self.assertEqual(images.compressed_bytes(self.image), sum(LAYER_SIZES))
        paths = [path for path, _auth in self.registry.requests]
        self.assertEqual(self.registry.grammar_violations, [], "a tag and a digest were sent together")
        self.assertTrue(any(path.endswith("/manifests/sha256:" + "b" * 64) for path in paths), paths)
        self.assertFalse([path for path in paths if "@" in path])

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

    def test_a_registry_that_cannot_be_asked_never_says_several_gb(self):
        unknown = le.image_not_pulled(self.image, "qwen38-27b", "exl3", facts=None)
        self.assertIn("unknown size", unknown.message)
        self.assertNotIn("several GB", unknown.message)
        sized = le.image_not_pulled(self.image, "qwen38-27b", "exl3",
                                    facts={"compressed_bytes": 4 * GIB, "unpacked_bytes": 16 * GIB})
        self.assertIn("4.0 GiB download", sized.message)
        self.assertIn("16.0 GiB", sized.message)

    def test_a_hung_registry_is_waited_on_once_not_by_every_request(self):
        """3.5 s on every request would make the whole app feel broken; the
        failure is remembered like the size is."""
        self.registry.hang = 0.6
        started = time.monotonic()
        self.assertIsNone(images.size(self.image, wait=0.2))
        first = time.monotonic() - started
        started = time.monotonic()
        self.assertIsNone(images.size(self.image, wait=0.2))
        second = time.monotonic() - started
        self.assertLess(first, 0.5, "the first request did not wait for its own budget")
        self.assertLess(second, 0.1, "a hung probe was waited on a second time")
        with images._LOCK:
            pending = images._PENDING.get(self.image)
        if pending:
            pending[0].join(15)      # let the hanging probe finish before the server stops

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
    is copied — never called "not on this computer", never downloaded again —
    and the copy is proved before anything runs under it."""

    SOCK = "/run/le-images-exl3.sock"
    COPY = {"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0"}
    LOCAL_TAG = "b70-local/engine:" + "b" * 16          # from the pinned digest of `self.image`

    def setUp(self):
        super().setUp()
        # the copy lands on the disk that holds the isolated daemon's store
        self._disk(total=1000 * GIB, free=900 * GIB)

    def test_isolated_daemon_says_where_the_image_is_instead_of_denying_it(self):
        rid, docker = self._launch(self.COPY, sock=self.SOCK)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_not_pulled")
        self.assertIn("on this computer, in your main Docker store", entry["error"])
        self.assertNotIn("is not on this computer", entry["error"])
        self.assertEqual(entry["copy_from"], "")
        self.assertTrue(any("docker save" in step for step in entry["error_next"]))
        self.assertFalse([cmd for cmd in docker.commands() if cmd == "pull"])

    def test_consent_copies_from_the_main_store_and_downloads_nothing(self):
        rid, docker = self._launch(dict(self.COPY, FAKE_SIZE=str(2 * GIB)),
                                   sock=self.SOCK, pull=True)
        entry = self._entry(rid)
        pull = _wait(lambda: entry.get("pull") if entry.get("pull", {}).get("finished") else None)
        self.assertIsNotNone(pull, "the copy never finished")
        self.assertEqual(pull["mode"], "copy")
        self.assertEqual(pull["pct"], 0)          # 4 KiB streamed of a 2 GiB image
        self.assertIn("main Docker store", pull["note"])
        self.assertEqual(pull["source"], "")
        self.assertEqual(pull["detail"], "image copied")
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        self.assertIn("save " + self.image, self._calls(docker, ""))
        isolated = [call.split(" ")[0] for call in self._calls(docker, self.SOCK)]
        self.assertIn("load", isolated)
        self.assertEqual([cmd for cmd in docker.commands() if cmd == "pull"], [],
                         "a local copy is never a download")
        log = self._log(entry)
        self.assertIn("Copying engine image", log)
        self.assertIn("no download", log)

    def test_the_copy_is_proved_by_content_and_tagged_for_this_daemon(self):
        """`save | load` keeps no digest and the two stores report different
        image ids, so content is the only proof — and the copy needs a name
        this daemon can run."""
        rid, docker = self._launch(self.COPY, sock=self.SOCK, pull=True)
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        entry = self._entry(rid)
        # the fake engine exits 7 the moment it starts, so this entry always ends in
        # a classified exit; anything else means the copy stopped the launch
        self.assertIn(entry.get("error_code"), (None, "engine_exited"), entry.get("error"))
        isolated = self._calls(docker, self.SOCK)
        loaded = "sha256:" + "f" * 64                    # load's own id, not the manifest digest
        self.assertIn("image inspect --format {{json .}} " + loaded, isolated,
                      "the copy was not read back to prove what it is")
        self.assertIn("image inspect --format {{json .}} " + self.image, self._calls(docker, ""),
                      "the main store's own view of the image was not read")
        self.assertIn("tag " + loaded + " " + self.LOCAL_TAG, isolated)
        run = self._the_run(docker)
        self.assertIsNotNone(run, f"the engine was never run: {isolated}")
        self.assertIn(self.LOCAL_TAG, run,
                      f"the run did not use the verified copy: {isolated}")
        self.assertNotIn(self.image, run,
                         "a digest this store does not have would make Docker download it")
        self.assertEqual(docker.store(self.SOCK)["removed"], [])
        log = self._log(self._entry(rid))
        self.assertIn("same diff IDs and the same config", log)
        self.assertIn(self.LOCAL_TAG, log)

    def test_a_copy_that_is_not_the_same_image_is_removed_and_the_launch_stops(self):
        """The image ids of the two stores never match, so a copy is proved by
        its layers and config. One that does not match must not run — and it is
        taken back out, not left for a later launch to pick up."""
        rid, docker = self._launch(dict(self.COPY, FAKE_LOAD_LAYERS='["sha256:' + "9" * 64 + '"]'),
                                   sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_copy_failed")
        self.assertIn("is not the pinned image", entry["error"])
        self.assertIn("removed", entry["error"])
        self.assertIn("nothing was downloaded", entry["error"].lower())
        self.assertTrue(any("--pull" in step for step in entry["error_next"]))
        loaded = "sha256:" + "f" * 64
        self.assertIn("image rm " + loaded, self._calls(docker, self.SOCK))
        self.assertEqual(docker.store(self.SOCK)["removed"], [loaded])
        self.assertFalse([call for call in self._calls(docker, self.SOCK) if call.startswith("run ")])

    def test_a_copy_that_cannot_be_tagged_is_not_run(self):
        rid, docker = self._launch(dict(self.COPY, FAKE_TAG_RC="1"), sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_copy_failed")
        self.assertFalse([call for call in self._calls(docker, self.SOCK) if call.startswith("run ")])

    def test_a_main_store_that_cannot_export_stops_and_offers_a_download(self):
        """A yes to a copy is not a yes to a download: no fallback, ever."""
        rid, docker = self._launch(dict(self.COPY, FAKE_SAVE_RC="1"), sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_copy_failed")
        self.assertIn("could not be copied out of your main Docker store", entry["error"])
        self.assertIn("Nothing was downloaded", entry["error"])
        self.assertIn("layer does not exist", entry["error"])
        self.assertTrue(any("--pull" in step and "Download it instead" in step
                            for step in entry["error_next"]), entry["error_next"])
        self.assertEqual([cmd for cmd in docker.commands() if cmd == "pull"], [],
                         "a failed copy must never become a download")
        self.assertFalse([call for call in self._calls(docker, self.SOCK) if call.startswith("run ")])

    def test_a_local_tag_that_is_not_the_pinned_image_is_not_run(self):
        """A tag is only a name: `docker tag anything b70-local/<repo>:<hex>`
        creates one, and a launch that trusted it by name would run layers
        nobody ever proved. The copy's content is compared with the pinned image
        in the main store first."""
        rid, docker = self._launch({"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0",
                                    "FAKE_LOCAL_TAG": "1",
                                    "FAKE_LOCAL_TAG_NAME": self.LOCAL_TAG,
                                    "FAKE_LOCAL_TAG_LAYERS": '["sha256:' + "9" * 64 + '"]'},
                                   sock=self.SOCK)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_not_pulled")
        self.assertNotIn("is not on this computer", entry["error"])
        self.assertFalse([call for call in self._calls(docker, self.SOCK) if call.startswith("run ")],
                         "a hand-made tag was run")

    def test_the_copy_is_still_usable_when_the_main_store_drops_the_image(self):
        """The proof is not always repeatable: `docker image rm`, a prune or a
        rebuilt containerd store leaves the copy as the only bytes on this
        computer. What the launcher recorded when it made and proved the copy is
        then what the tag is checked against."""
        docker = self._fake_docker(**self.COPY)
        first = self._launch_again(docker, self.SOCK, pull=True)
        self.assertIsNotNone(self._wait_exited(first), "the copy never ran")
        docker.forget("")                       # the main store loses the image
        second = self._launch_again(docker, self.SOCK)
        self.assertIsNotNone(self._wait_exited(second), "the copy was not run")
        self.assertEqual([call for call in self._calls(docker, "") if call.startswith("save ")],
                         ["save " + self.image], "the copy was streamed a second time")
        run = self._the_run(docker)
        self.assertIsNotNone(run, f"the copy was not run: {self._calls(docker, self.SOCK)}")
        self.assertIn(self.LOCAL_TAG, run)

    def test_a_tag_with_no_record_and_no_main_store_image_is_not_run(self):
        """Neither the pinned image nor a record of having proved this tag: the
        name proves nothing, so it is not run."""
        docker = self._fake_docker(**self.COPY)
        first = self._launch_again(docker, self.SOCK, pull=True)
        self.assertIsNotNone(self._wait_exited(first), "the copy never ran")
        docker.forget("")
        (paths.DATA / "image-copies.json").unlink(missing_ok=True)   # nothing recorded it
        before = self._the_run(docker)
        self.assertIsNotNone(before, "the copy was never run")
        second = self._launch_again(docker, self.SOCK)
        entry = _wait(lambda: self._entry(second).get("error_code") and self._entry(second))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_not_pulled")
        self.assertIsNone(entry.get("copy_from"))
        self.assertEqual([call for call in self._calls(docker, self.SOCK)
                          if call.startswith("run ")], [before],
                         "the unproved tag was run")

    def test_a_copy_needs_a_pinned_digest(self):
        """`save | load` keeps no digest, so a copy is named by a tag derived
        from the pinned digest. Without one there is no name to run it under and
        nothing to prove it against: refused before anything is streamed, not
        copied and then run by a reference that store does not have."""
        plain = f"127.0.0.1:{self.registry.server_port}/team/engine:1"
        for pull in (False, True):
            with self.subTest(pull=pull):
                docker = self._fake_docker(ref=plain, FAKE_IMAGE="1")
                rid = self._launch_again(docker, self.SOCK, image=plain, pull=pull)
                entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
                self.assertIsNotNone(entry, "the launch never answered")
                self.assertEqual(entry["error_code"], "image_copy_failed")
                self.assertIn("pins no digest", entry["error"])
                self.assertIn("Nothing was copied", entry["error"])
                self.assertEqual([cmd for cmd in docker.commands() if cmd in ("save", "load")], [],
                                 "an uncopyable image was streamed anyway")
                self.assertFalse([call for call in self._calls(docker, self.SOCK)
                                  if call.startswith("run ")])

    def test_a_source_the_main_store_cannot_describe_is_not_streamed(self):
        """The copy is proved against the identity the main store reports; an
        unreadable source cannot be proved, so 32 GB of it are not streamed
        first only to be thrown away."""
        rid, docker = self._launch({"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0",
                                    "FAKE_IDENTITY_RC": "1"},
                                   sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_copy_failed")
        self.assertEqual([cmd for cmd in docker.commands() if cmd in ("save", "load")], [])

    def test_a_save_that_fails_on_its_own_is_not_reported_as_a_network_error(self):
        """save failing and load failing too: load only ever saw the short stream
        that followed, so its \"unexpected EOF\" is not the cause. save's own
        words are, and the way out is still the download the user has to agree
        to (`--pull`), never a silent one."""
        rid, docker = self._launch(dict(self.COPY, FAKE_SAVE_RC="1",
                                        FAKE_SAVE_ERR="Error response from daemon: "
                                                      "layer does not exist",
                                        FAKE_LOAD_RC="1",
                                        FAKE_LOAD_ERR="Error response from daemon: unexpected EOF"),
                                   sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "image_copy_failed")
        self.assertIn("layer does not exist", entry["error"])
        self.assertTrue(any("--pull" in step for step in entry["error_next"]))
        self.assertFalse([call for call in self._calls(docker, self.SOCK) if call.startswith("run ")])

    def test_a_second_launch_runs_the_verified_copy_without_copying_again(self):
        """The tag a verified copy left behind is what a later launch uses: the
        digest is absent, so `docker run tag@digest` would download 30 GB."""
        rid, docker = self._launch({"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0",
                                    "FAKE_LOCAL_TAG": "1",
                                    "FAKE_LOCAL_TAG_NAME": self.LOCAL_TAG}, sock=self.SOCK)
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")
        self.assertEqual([cmd for cmd in docker.commands() if cmd in ("save", "load", "pull")], [])
        run = self._the_run(docker)
        self.assertIsNotNone(run, f"the engine was never run: {self._calls(docker, self.SOCK)}")
        self.assertIn(self.LOCAL_TAG, run)

    def test_a_copy_that_fills_the_disk_reports_the_disk_not_a_broken_pipe(self):
        """`load` exits first and the copy loop only sees a broken pipe: the
        cause is in load's words."""
        rid, docker = self._launch(dict(self.COPY, FAKE_LOAD_RC="1"), sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "disk_full")
        self.assertIn("disk filled up", entry["error"])
        self.assertNotIn("Broken pipe", entry["error"])
        self.assertNotEqual(entry["error_code"], "start_failed")

    def test_a_copy_that_fills_the_disk_ends_even_when_save_has_gigabytes_left(self):
        """Review of #42: once `load` is gone nothing reads `save`'s stream, and a
        real image is far bigger than a pipe: `save` blocked on its write and the
        launch sat in "pulling image" until someone stopped it."""
        rid, docker = self._launch(dict(self.COPY, FAKE_LOAD_RC="1", FAKE_SAVE_BYTES=str(8 << 20)),
                                   sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, f"the copy never ended: {self._entry(rid).get('pull')}")
        self.assertEqual(entry["error_code"], "disk_full")

    def test_a_save_that_warned_and_was_stopped_by_the_launcher_still_reports_the_disk(self):
        """Re-check of #42: the launcher kills `save` once `load` is gone; that
        exit code is the launcher's, not save's. A warning save printed first
        (Docker prints them for a bad config file) made it read as "Docker would
        not export it", with "download it instead" as advice for a full disk."""
        rid, docker = self._launch(dict(self.COPY, FAKE_LOAD_RC="1", FAKE_SAVE_BYTES=str(8 << 20),
                                        FAKE_SAVE_WARN="WARNING: Error loading config file: "
                                                       "/home/u/.docker/config.json: permission denied"),
                                   sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the copy never ended")
        self.assertEqual(entry["error_code"], "disk_full", entry.get("error"))

    def test_a_cancelled_copy_does_not_say_the_image_was_copied(self):
        rid, docker = self._launch(dict(self.COPY, FAKE_SAVE_CHUNKS="60",
                                        FAKE_SAVE_CHUNK_BYTES=str(1 << 20),
                                        FAKE_SAVE_SLEEP="0.05"), sock=self.SOCK, pull=True)
        entry = self._entry(rid)
        self.assertIsNotNone(_wait(lambda: (entry.get("pull") or {}).get("mode") == "copy"), "the copy never began")
        runtime.stop_server(rid)
        self.assertIsNotNone(_wait(lambda: entry["status"] in ("stopped", "exited")), "the launch never stopped")
        # the copy reports its own end when it has cleaned up, a moment after the
        # entry is stopped: wait for the sentence, do not race it
        self.assertIsNotNone(_wait(lambda: (entry.get("pull") or {}).get("detail") == "copy stopped"),
                             f"the copy was not reported as stopped: {entry.get('pull')}")
        self.assertEqual([cmd for cmd in docker.commands() if cmd == "pull"], [])

    def _log(self, entry):
        with open(entry["log"], encoding="utf-8") as stream:
            return stream.read()

    def _calls(self, docker, sock):
        """`<command> <args>` for the calls made on one socket."""
        prefix = (sock or "main") + " "
        return [line[len(prefix):] for line in docker.called() if line.startswith(prefix)]

    def _commands(self, docker, sock):
        return [call.split(" ")[0] for call in self._calls(docker, sock)]


# ===== what a copy writes: the unpacked layers, never the source's compressed size

class TestTheCopyWritesUnpackedBytes(ImageCase):
    """A copy's disk cost is the unpacked size, and only the Engine API says it.

    Verified live on the B70 desktop (Docker 29.1.3, client and server API 1.52,
    main store = containerd image store, the isolated EXL3 dockerd on classic
    overlay2), for ghcr.io/sergiiob/exl3xpu-mixedk@sha256:933eda54…:

      ``docker image inspect --format '{{.Size}}'``              7782324675  compressed
      ``docker image inspect --format '{{json .Manifests}}'``           null  the CLI has
                                                                             no --manifests
      ``docker image ls --tree``                          31.8GB  7.78GB  humanised only
      ``GET /v1.52/images/<ref>/json?manifests=1``   Size 7782324675,
                             Manifests[0].ImageData.Size.Unpacked 23985549312  (22.3 GiB)
      ``GET /v1.52/images/json?manifests=1``         list Size 31767873987  content+snapshots
      ``docker info --format '{{json .DriverStatus}}'``
                        [["driver-type","io.containerd.snapshotter.v1"]]

    So the copy needs 22.3 GiB of a 34.5 GiB store, leaves 12.1 GiB, and the
    floor (max(10 GiB, 10% of a 214 GB disk) = 21.4 GB) says no. The launcher
    printed the 7.2 GiB compressed size as the cost and said yes."""

    SOCK = "/run/le-images-exl3.sock"
    COPY = {"FAKE_IMAGE": "1", "FAKE_ISOLATED_IMAGE": "0"}
    CONTENT = 7782324675                  # inspect Size on a containerd store
    UNPACKED = 23985549312                # the API's Manifests[0].ImageData.Size.Unpacked
    LIST_SIZE = 31767873987               # the API's image list Size: content + unpacked
    DISK_TOTAL = 214_000_000_000          # the EXL3 store's disk
    DISK_FREE = int(34.5 * GIB)           # …with 34.5 GiB free
    FLOOR = 21_400_000_000                # 10% of it: more than 10 GiB

    CONTAINERD = '[["driver-type","io.containerd.snapshotter.v1"]]'
    CLASSIC = '[["Backing Filesystem","extfs"],["Supports d_type","true"]]'

    def _api(self, **kwargs):
        """A fake Engine API on a unix socket, and DOCKER_HOST pointing at it."""
        api = EngineApi(**kwargs).start()
        self.addCleanup(api.stop)
        self._env(DOCKER_HOST=api.host)
        return api

    def _env(self, **env):
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)

    def _copy(self, driver_status=None, **env):
        """The copy source, read out of a fake Docker whose main store is the
        one the bug was measured on. Its `docker info` names the store type; its
        `docker image inspect` is the real CLI's document, with no Manifests."""
        self._fake_docker(**dict(self.COPY, FAKE_DRIVER_STATUS=driver_status or self.CONTAINERD,
                                 **env))
        return images.copy_source(self.image, self.SOCK)

    def _facts(self, copy, free=None):
        self._disk(total=self.DISK_TOTAL, free=self.DISK_FREE if free is None else free)
        return images.plan(self.image, self.SOCK, copy=copy,
                           fallback_root=str(TMP / "exl3-docker"))

    def test_a_containerd_store_source_costs_its_unpacked_layers(self):
        # the fixture is the measurement: the list's Size is content + unpacked
        self.assertEqual(self.CONTENT + self.UNPACKED, self.LIST_SIZE)
        api = self._api(unpacked=self.UNPACKED, content=self.CONTENT)
        copy = self._copy(FAKE_SIZE=str(self.CONTENT))
        self.assertEqual(images.store_kind(""), "containerd",
                         "the store type was not read from `docker info`")
        self.assertEqual(copy["unpacked_bytes"], self.UNPACKED)
        self.assertTrue(copy["exact"], "the API reported the snapshots: that is a measurement")
        self.assertEqual(copy["size_bytes"], self.CONTENT, "the compressed content is still reported")
        self.assertEqual(api.requests,
                         [f"/images/{self.image}/json?manifests=1"],
                         "the API was not asked for the manifests over the daemon's socket")
        facts = self._facts(copy)
        self.assertEqual(facts["need_bytes"], self.UNPACKED)
        self.assertFalse(facts["estimate"])
        self.assertEqual(facts["floor_bytes"], self.FLOOR)
        self.assertEqual(facts["after_bytes"], self.DISK_FREE - self.UNPACKED)
        self.assertFalse(facts["ok"], "22.3 GiB of a 34.5 GiB store leaves under the floor")
        message = le.image_not_pulled(self.image, "qwen38-27b", "exl3", facts=facts,
                                      target_sock=self.SOCK).message
        self.assertIn("writes about " + le.human_bytes(self.UNPACKED) + " unpacked", message)
        self.assertIn("under the", message)          # the floor it would cross
        self.assertNotIn("Docker's own size", message)
        self.assertNotIn(le.human_bytes(self.CONTENT), message,
                         "the compressed content was shown as the disk cost")

    def test_a_copy_that_would_cross_the_floor_is_refused_with_the_live_numbers(self):
        self._api(unpacked=self.UNPACKED, content=self.CONTENT)
        self._disk(total=self.DISK_TOTAL, free=self.DISK_FREE)
        rid, docker = self._launch(dict(self.COPY, FAKE_SIZE=str(self.CONTENT),
                                        FAKE_DRIVER_STATUS=self.CONTAINERD),
                                   sock=self.SOCK, pull=True)
        entry = _wait(lambda: self._entry(rid).get("error_code") and self._entry(rid))
        self.assertIsNotNone(entry, "the launch never answered")
        self.assertEqual(entry["error_code"], "disk_low", entry.get("error"))
        self.assertEqual(entry["need_bytes"], self.UNPACKED)
        self.assertFalse(entry["ok"])
        for word in (le.human_bytes(self.UNPACKED), le.human_bytes(self.DISK_FREE),
                     le.human_bytes(entry["floor_bytes"])):
            self.assertIn(word, entry["error"])
        self.assertNotIn("Docker's own size", entry["error"])
        self.assertFalse([cmd for cmd in docker.commands() if cmd in ("save", "load", "pull")],
                         "a refused copy must not stream a byte")

    def test_a_classic_store_source_is_unchanged(self):
        """overlay2's ``Size`` *is* the unpacked layers, so a classic source is
        measured exactly and never touches the API: the number stays exact and
        nothing says "estimate"."""
        copy = self._copy(driver_status=self.CLASSIC, FAKE_SIZE=str(24 * GIB))
        self.assertEqual(images.store_kind(""), "classic",
                         "the store type was not read from `docker info`")
        self.assertEqual(copy["unpacked_bytes"], 24 * GIB)
        self.assertTrue(copy["exact"])
        facts = self._facts(copy, free=60 * GIB)
        self.assertEqual(facts["need_bytes"], 24 * GIB)
        self.assertFalse(facts["estimate"])
        self.assertTrue(facts["ok"])
        message = le.image_not_pulled(self.image, "qwen38-27b", "exl3", facts=facts,
                                      target_sock=self.SOCK).message
        self.assertIn("writes about 24.0 GiB unpacked", message)
        self.assertNotIn("estimate", message)

    def test_a_containerd_store_without_a_socket_falls_back_to_the_estimate(self):
        """No socket to ask (an isolated daemon reached some other way, a rootless
        socket the launcher cannot see): the number is the documented
        four-times-compressed estimate — said out loud, never the compressed
        content passed off as the disk cost."""
        self._env(DOCKER_HOST="unix://" + str(TMP / "no-such-docker.sock"))
        copy = self._copy(FAKE_SIZE=str(4 * GIB))
        self.assertEqual(copy["unpacked_bytes"], 16 * GIB)
        self.assertFalse(copy["exact"])
        facts = self._facts(copy, free=100 * GIB)
        self.assertTrue(facts["estimate"])
        self.assertEqual(facts["need_bytes"], 16 * GIB)
        self.assertEqual(facts["compressed_bytes"], 4 * GIB)
        message = le.image_not_pulled(self.image, "qwen38-27b", "exl3", facts=facts,
                                      target_sock=self.SOCK).message
        self.assertIn("about 16.0 GiB", message)
        self.assertIn("estimate", message)
        self.assertIn("four times the 4.0 GiB", message)
        self.assertNotIn("Docker's own size", message)

    def test_a_containerd_store_whose_snapshots_are_gone_says_it_is_an_estimate(self):
        """The API answers, but this image is not unpacked here (`Available:
        false`, no `ImageData`): there is no figure to read, so it is estimated
        and labelled."""
        self._api(unpacked=None, available=False, content=4 * GIB)
        copy = self._copy(FAKE_SIZE=str(4 * GIB))
        self.assertEqual(copy["unpacked_bytes"], 16 * GIB)
        self.assertFalse(copy["exact"])
        message = le.image_not_pulled(self.image, "qwen38-27b", "exl3",
                                      facts=self._facts(copy, free=100 * GIB),
                                      target_sock=self.SOCK).message
        self.assertIn("about 16.0 GiB", message)
        self.assertIn("estimate", message)

    def test_a_remote_docker_host_is_never_reached_over_a_local_socket(self):
        """`DOCKER_HOST=tcp://…` means the daemon is on another computer: there
        is no socket to open, so the copy is estimated — a 7.2 GiB compressed
        size is never reported as 7.2 GiB of disk."""
        self._env(DOCKER_HOST="tcp://127.0.0.1:1", DOCKER_CONTEXT="")
        self.assertIsNone(images.engine_socket(""), "a remote daemon was reached locally")
        copy = self._copy(FAKE_SIZE=str(self.CONTENT))
        self.assertFalse(copy["exact"], "the copy was called exact without a measurement")
        self.assertGreater(copy["unpacked_bytes"], self.CONTENT * 2,
                           "the compressed size was used as the disk cost")

    def test_the_engine_api_socket_is_the_daemon_the_launcher_talks_to(self):
        """The socket the API is read from: the isolated daemon's own socket, or
        DOCKER_HOST's unix path, or /var/run/docker.sock — never a remote one."""
        self.assertEqual(images.engine_socket("/run/le-images-exl3.sock"),
                         "/run/le-images-exl3.sock")
        self.assertEqual(images.engine_socket("unix:///run/other.sock"), "/run/other.sock")
        self.assertEqual(images.engine_socket("", {}), "/var/run/docker.sock")
        self.assertEqual(images.engine_socket("", {"DOCKER_HOST": "unix:///run/d.sock"}),
                         "/run/d.sock")
        self.assertIsNone(images.engine_socket("", {"DOCKER_HOST": "tcp://10.0.0.2:2375"}))
        self.assertIsNone(images.engine_socket("", {"DOCKER_HOST": "ssh://lab"}))
        self.assertIsNone(images.engine_socket("", {"DOCKER_CONTEXT": "remote-lab"}))
        self.assertEqual(images.engine_socket("", {"DOCKER_CONTEXT": "default"}), "/var/run/docker.sock")
        self.assertIsNone(images.engine_socket("tcp://10.0.0.2:2375"))

    def test_a_copy_that_does_not_fit_never_leads_with_a_refused_command(self):
        """Seen live: the question said 12.1 GiB left, under the 21.3 GiB floor,
        and offered `--pull` first — which the launch then refused as
        `disk_low`. When it does not fit, the next steps make room, and the only
        command offered is the explicit override."""
        api = self._api(unpacked=self.UNPACKED, content=self.CONTENT)  # noqa: F841 — the store
        copy = self._copy(FAKE_SIZE=str(self.CONTENT))
        facts = self._facts(copy)                      # 34.5 GiB free, floor 21.4 GB
        self.assertFalse(facts["ok"])
        failure = le.image_not_pulled(self.image, "qwen38-27b", "exl3", facts=facts,
                                      target_sock=self.SOCK)
        self.assertIn("writes about " + le.human_bytes(self.UNPACKED), failure.message)
        self.assertEqual(len(failure.next_step), 3)
        self.assertIn("Free space on", failure.next_step[0])
        self.assertIn("exl3_data_root", failure.next_step[1])
        self.assertIn("--pull-anyway", failure.next_step[-1])
        for step in failure.next_step:
            if "--pull" in step:
                self.assertIn("--pull-anyway", step,
                              f"a step offers the command the launch refuses: {step}")
        # and a copy that fits still leads with the copy
        roomy = self._facts(copy, free=80 * GIB)
        self.assertTrue(roomy["ok"])
        steps = le.image_not_pulled(self.image, "qwen38-27b", "exl3", facts=roomy,
                                    target_sock=self.SOCK).next_step
        self.assertIn("Copy it there and launch", steps[0])
        self.assertIn("--pull`", steps[0])

    def test_the_current_context_is_the_daemon_the_cli_would_use(self):
        """`docker context use rootless` and Docker Desktop for Linux make the
        current context the daemon the CLI talks to — on a socket that is not
        /var/run/docker.sock. Reading the store type from one daemon and the
        unpacked size from another would label another image's size exact."""
        api = self._api(unpacked=self.UNPACKED, content=self.CONTENT)
        self._env(DOCKER_HOST="")           # nothing in the environment: the context decides
        copy = self._copy(FAKE_SIZE=str(self.CONTENT), FAKE_CONTEXT_ENDPOINT=api.host)
        self.assertEqual(images.engine_socket(""), api.path)
        self.assertEqual(copy["unpacked_bytes"], self.UNPACKED)
        self.assertTrue(copy["exact"])
        self.assertEqual(api.requests, [f"/images/{self.image}/json?manifests=1"])

    def test_docker_host_wins_over_the_current_context(self):
        """The CLI gives DOCKER_HOST priority over the current context, so the
        size is read from the daemon the image commands went to — and from only
        that one."""
        api = self._api(unpacked=self.UNPACKED, content=self.CONTENT)
        other = self._api(unpacked=self.UNPACKED, content=self.CONTENT, name="other.sock")
        self._env(DOCKER_HOST=api.host)
        self._fake_docker(**dict(self.COPY, FAKE_SIZE=str(self.CONTENT),
                                 FAKE_DRIVER_STATUS=self.CONTAINERD,
                                 FAKE_CONTEXT_ENDPOINT=other.host))
        record = images.daemon_info("")
        self.assertEqual(record, {"socket": api.path, "kind": "containerd"})
        copy = images.copy_source(self.image, self.SOCK)
        self.assertEqual(copy["unpacked_bytes"], self.UNPACKED)
        self.assertEqual(len(api.requests), 1, "the DOCKER_HOST daemon was not the one asked")
        self.assertEqual(other.requests, [], "the current context's daemon was read too")

    def test_a_remote_current_context_is_not_read_locally(self):
        """A context that names another computer (`tcp://…`) has no socket here:
        the copy is estimated, never read from /var/run/docker.sock instead."""
        self._env(DOCKER_HOST="", DOCKER_CONTEXT="")
        self._fake_docker(**dict(self.COPY, FAKE_SIZE=str(self.CONTENT),
                                 FAKE_DRIVER_STATUS=self.CONTAINERD,
                                 FAKE_CONTEXT_ENDPOINT="tcp://10.0.0.2:2375"))
        self.assertIsNone(images.engine_socket(""),
                          "a remote context was read from the local default socket")
        copy = images.copy_source(self.image, self.SOCK)
        self.assertFalse(copy["exact"])
        self.assertGreater(copy["unpacked_bytes"], self.CONTENT * 2,
                           "the compressed size was used as the disk cost")

    def test_a_socket_that_drips_bytes_cannot_stall_the_launch(self):
        """A socket timeout is per read, not per call: one byte at a time would
        hold /api/launch and /api/state for minutes. The whole read is bounded."""
        drip = EngineApi(unpacked=self.UNPACKED, content=self.CONTENT, drip=0.05).start()
        self.addCleanup(drip.stop)
        started = time.monotonic()
        self.assertIsNone(images.api_unpacked(self.image, sock=drip.path, timeout=0.2))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0, f"the read overran its budget by {elapsed:.1f} s")
        # round 3: the abandoned read must end too, not keep a thread and an fd
        left = _wait(lambda: not [t for t in threading.enumerate() if t.name.startswith("image-api-")], 2)
        self.assertTrue(left, "the abandoned API read is still running")

    def test_a_context_switch_is_another_daemon(self):
        """Round 3: the main daemon's record was cached by socket name alone, so
        after `DOCKER_HOST` (or `docker context use`) changed, the size came from
        the old daemon for up to five minutes."""
        first = self._api(unpacked=self.UNPACKED, content=self.CONTENT)
        second = self._api(unpacked=self.UNPACKED, content=self.CONTENT, name="second.sock")
        self._env(DOCKER_HOST=first.host)
        self._fake_docker(**dict(self.COPY, FAKE_SIZE=str(self.CONTENT), FAKE_DRIVER_STATUS=self.CONTAINERD))
        self.assertEqual(images.daemon_info("")["socket"], first.path)
        self._env(DOCKER_HOST=second.host)
        self.assertEqual(images.daemon_info("")["socket"], second.path)

    def test_the_copy_progress_counts_the_stream_not_the_unpacked_size(self):
        """Two different quantities, one copy: the stream is what `save` exports
        (the compressed blobs on a containerd store), the disk cost is what
        `load` unpacks. A percentage against the snapshots would never reach
        100%."""
        self._api(unpacked=self.UNPACKED, content=self.CONTENT)
        self._disk(total=self.DISK_TOTAL, free=60 * GIB)
        copy = self._copy(FAKE_SIZE=str(self.CONTENT))
        # the disk side of the same fixture: what the copy writes is the snapshots
        self.assertEqual(images.plan(self.image, self.SOCK, copy=copy)["need_bytes"], self.UNPACKED)
        streamed = 40 << 20                   # 40 MiB of a 7.2 GiB export
        rid, _docker = self._launch(dict(self.COPY, FAKE_SIZE=str(self.CONTENT),
                                         FAKE_DRIVER_STATUS=self.CONTAINERD,
                                         FAKE_SAVE_CHUNKS="40",
                                         FAKE_SAVE_CHUNK_BYTES=str(1 << 20)),
                                    sock=self.SOCK, pull=True)
        entry = self._entry(rid)
        pull = _wait(lambda: entry.get("pull") if entry.get("pull", {}).get("finished") else None)
        self.assertIsNotNone(pull, "the copy never finished")
        self.assertEqual(pull["pct"], round(streamed / self.CONTENT * 100),
                         "the percentage was counted against the unpacked size")
        self.assertNotEqual(pull["pct"], round(streamed / self.UNPACKED * 100))
        self.assertIsNotNone(self._wait_exited(rid), "the engine never ran")


# ================================ the consent question, from the CLI and the API

class _CliClient:
    """What `b70 launch` needs from the daemon: scripted state answers, a dry
    build that carries the plan's warnings, and the launch POST."""

    def __init__(self, states, warnings=None, running_id="img-test-vllm"):
        self.states = states
        self.warnings = list(warnings or [])
        self.running_id = running_id
        self.posts = []
        self.gets = 0

    def get(self, path, timeout=None):
        if path == "/api/state":
            self.gets += 1
            running = self.states[min(self.gets - 1, len(self.states) - 1)]
            return {"recipes": catalog.RECIPES, "running": running,
                    "preflight": {"devices": [], "default": {"gpus": [0]}}}
        if path == "/api/scan":
            return {"matches": {}}
        return {}

    def post(self, path, obj=None, timeout=None):
        self.posts.append((path, dict(obj or {})))     # a copy: the caller mutates cfg
        if path == "/api/build":
            return {"warnings": self.warnings}
        return {"id": self.running_id, "status": "starting"}


def _cli_args(*extra):
    return cli.build_parser().parse_args(["launch", "qwen36-35b", "-e", "llamacpp",
                                          "--port", "8000", *extra])


class TestConsentQuestion(ImageCase):
    """A missing engine image is asked about before anything is downloaded —
    from the plan, from the API's pre-check, or from an entry that stopped for
    it (the isolated EXL3 daemon is only up during a launch)."""

    SOCK = "/run/le-images-exl3.sock"

    def _run(self, client, *extra, json_mode=False, answer="y"):
        """`b70 launch` against a scripted daemon; ``self.asked`` collects every
        question the CLI put to the user."""
        out, err = io.StringIO(), io.StringIO()
        asked = []
        stdin = mock.Mock(isatty=lambda: True)

        def answer_with(prompt=""):
            asked.append(prompt)
            return answer

        with mock.patch.object(cli, "daemon_client", return_value=client), \
                mock.patch.object(cli, "_TTY", True), \
                mock.patch.object(cli.sys, "stdin", stdin), \
                mock.patch("builtins.input", answer_with), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(cli, "_JSON", json_mode):
            rc = cli.cmd_launch(argparse.Namespace(api="http://127.0.0.1:7570", token="t",
                                                   json=json_mode, quiet=True, no_autostart=True),
                                _cli_args(*extra))
        self.asked = asked
        return rc, out.getvalue(), err.getvalue()

    def test_b70_launch_says_a_configured_llama_bin_will_not_be_used(self):
        """The plan warning was only in `--dry-run`; the launch itself said
        nothing while it ran the engine in a container."""
        planned = builders.common.native_path_warning("/opt/llama/llama-server", self.image)
        other = "This recipe is the fastest one on this card."
        entry = {"id": "img-test-vllm", "status": "running", "endpoint": "http://127.0.0.1:8000/v1"}
        client = _CliClient([[entry]], warnings=[planned, other])
        rc, out, err = self._run(client, "--no-test")
        self.assertEqual(rc, 0, err)
        self.assertIn("llama_bin /opt/llama/llama-server does not exist", out)
        self.assertIn("runs the engine in a container", out)
        self.assertNotIn(other, out)

    def test_an_entry_that_stopped_for_a_missing_image_asks_and_relaunches_with_pull(self):
        stopped = {"id": "img-test-vllm", "status": "exited",
                   "error_code": "image_not_pulled", "error_title": "The engine image is not downloaded yet",
                   "error": "engine:1 is not on this computer.", "error_next": ["Run it with --pull."],
                   "compressed_bytes": 4 * GIB, "unpacked_bytes": 16 * GIB}
        running = {"id": "img-test-vllm", "status": "running", "endpoint": "http://127.0.0.1:8000/v1"}
        client = _CliClient([[], [stopped], [running]])
        rc, _out, err = self._run(client, "--no-test")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self.asked), 1, "the launch never asked before downloading")
        self.assertIn("Download 4.0 GiB", self.asked[0])        # the question, with the size
        launches = [obj for path, obj in client.posts if path == "/api/launch"]
        self.assertEqual(len(launches), 2, "the question was answered but nothing was relaunched")
        self.assertFalse(launches[0].get("pull"))
        self.assertTrue(launches[1].get("pull"))

    def test_a_copy_that_does_not_fit_is_not_offered_as_a_question(self):
        """The yes relaunches with `--pull`, which the daemon answers with
        `disk_low` when the copy does not fit: asking is offering a command the
        launcher refuses. The failure's own steps say what to free or move."""
        stopped = {"id": "img-test-vllm", "status": "exited",
                   "error_code": "image_not_pulled",
                   "error_title": "The engine image is not downloaded yet",
                   "error": "engine:1 is in your main Docker store, but not in this one.",
                   "error_next": ["Free space on /data/nvme/docker/exl3-docker: ...",
                                  "Or set \"exl3_data_root\" ...",
                                  "Or go ahead anyway: `b70 launch img-test -e vllm --pull "
                                  "--pull-anyway`"],
                   "copy_from": "", "disk_ok": False, "need_bytes": 24 * GIB,
                   "free_bytes": 34 * GIB, "unpacked_bytes": 24 * GIB}
        client = _CliClient([[], [stopped]])
        rc, out, err = self._run(client, "--no-test")
        self.assertEqual(rc, 1)
        self.assertEqual(self.asked, [], "a copy that does not fit was offered anyway")
        self.assertIn("Free space on", err)
        self.assertEqual(len([path for path, _o in client.posts if path == "/api/launch"]), 1,
                         "the refused launch was retried")

    def test_a_no_to_the_question_starts_nothing(self):
        stopped = {"id": "img-test-vllm", "status": "exited", "error_code": "image_not_pulled",
                   "error_title": "The engine image is not downloaded yet",
                   "error": "engine:1 is not on this computer.", "error_next": []}
        client = _CliClient([[], [stopped]], warnings=[])
        rc, _out, err = self._run(client, "--no-test", answer="n")
        self.assertEqual(rc, 1)
        self.assertEqual(len(self.asked), 1)
        self.assertIn("✗ The engine image is not downloaded yet", err)
        self.assertEqual(len([1 for path, _o in client.posts if path == "/api/launch"]), 1)

    def test_the_api_asks_before_launching_on_the_isolated_daemon(self):
        """The pre-check used to skip every launch with a docker_sock, so the
        app's confirm never appeared and the entry stopped later with
        image_not_pulled."""
        built = self._built("img-test-vllm", support_env.free_port(), sock=self.SOCK)
        check = {"devices": [{"render": "/dev/dri/renderD128", "b70": True, "accessible": True,
                              "busy": False, "busy_by": "", "label": "Arc Pro B70 · 0b:00.0"}],
                 "foreign": [], "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
                 "blocker_info": {}}
        cfg = self._cfg(support_env.free_port())
        with _Docker(self.image, FAKE_IMAGE="1", FAKE_ISOLATED_IMAGE="0"):
            body, code = self._api_launch(cfg, built, check)
        self.assertEqual(code, 409)
        self.assertEqual(body["error_code"], "image_not_pulled")
        self.assertIn("main Docker store", body["error"])
        self.assertIn("Nothing was downloaded", body["error"])
        self.assertTrue(body["error_next"][0].endswith("--pull`") or "--pull" in body["error_next"][0])

    def test_a_daemon_that_is_not_up_yet_does_not_block_the_launch(self):
        """Before its first launch the isolated dockerd is not running: the
        question then comes from the entry, never a false "not on this
        computer"."""
        built = self._built("img-test-vllm", support_env.free_port(), sock=self.SOCK)
        check = {"devices": [{"render": "/dev/dri/renderD128", "b70": True, "accessible": True,
                              "busy": False, "busy_by": "", "label": "Arc Pro B70 · 0b:00.0"}],
                 "foreign": [], "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
                 "blocker_info": {}}
        cfg = self._cfg(support_env.free_port())
        with _Docker(self.image, FAKE_IMAGE="0", FAKE_DOWN_SOCKS=self.SOCK):
            body, code = self._api_launch(cfg, built, check)
            self.assertEqual(code, 200, body)
            # the launch itself then reports the daemon that would not start
            entry = _wait(lambda: next((e for e in runtime.servers_snapshot()
                                        if e["id"] == body["id"] and e["status"] != "starting"), None), 15)
            self.assertIsNotNone(entry, "the launch never answered")
            self.assertEqual(entry["error_code"], "docker_daemon_down")
            runtime.RUNNING.pop(body["id"], None)

    def _api_launch(self, cfg, built, check):
        with mock.patch.object(http_api.builders, "build", return_value=built), \
                mock.patch.object(http_api.runtime, "preflight", return_value=check), \
                mock.patch.object(http_api.harness, "harness_line", return_value=""), \
                mock.patch.object(http_api.hardware, "CLIENT_CACHE", {"ts": 0}), \
                mock.patch.object(http_api.hardware, "PREFLIGHT_CACHE", {"ts": 0}):
            return http_api._launch(cfg)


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


# ================================ the app's ask for a missing image (WEB)

WEB = paths.HERE / "web" / "index.html"


class TestTheMissingImageAsk(unittest.TestCase):
    """The app's ask for a missing engine image, read from `web/index.html`
    (the page has no JS test runner: this is the source invariant, next to the
    dialog-escaping ones).

    The defect: the ask was captured at launch time (`{rid, cfg}`) and left set
    whenever the entry exited for *another* error — the guard for that case
    returned before clearing it. The next entry that exited for a missing image
    under the same id (a retry after the user changed the model, engine or port)
    then relaunched the recipe with the settings captured at the old launch, not
    the ones on screen. It is now cleared on every terminal outcome, and the
    relaunch re-reads the settings the app shows."""

    START = "async function askForMissingImage"
    END = "/* ---------- primary action flow ---------- */"

    def body(self):
        text = WEB.read_text(encoding="utf-8")
        start = text.find(self.START)
        self.assertGreaterEqual(start, 0, self.START)
        end = text.find(self.END, start)
        self.assertGreater(end, 0, self.END)
        return text[start:end]

    def test_the_ask_is_cleared_before_any_terminal_outcome_can_return(self):
        guard = self.body().split("const verb=", 1)[0]
        # one clear, on the one condition that is not terminal (still starting):
        # a clear inside a branch that also returns leaves the other branches set
        self.assertEqual(guard.count("S.pullAsk=null"), 1,
                         "the ask must be cleared once, before any branch can return")
        self.assertIn("status!=='starting'", guard)

    def test_the_relaunch_uses_the_settings_the_app_shows(self):
        body = self.body()
        self.assertNotIn("ask.cfg", body, "the ask relaunched with the settings captured at launch")
        self.assertIn("{...cfg(),pull:true}", body)

    def test_a_yes_relaunches_only_the_recipe_it_was_asked_for(self):
        # review of #42: the selection changed while an EXL3 launch waited for
        # its daemon; the question named A's image and the yes launched B with
        # pull:true. The relaunch sends cfg(), so it must be A that is selected.
        body = self.body()
        guard = body.split("confirm(", 1)[0]
        self.assertIn("entry.model_id!==S.model||entry.engine!==S.engine", guard)

    def test_a_copy_that_does_not_fit_is_not_relaunched_from_the_app(self):
        """The app's confirm relaunches with `pull: true` too. When the entry
        says the copy does not fit (`disk_ok: false`), neither question may
        offer it: the failure carries the ways to make room."""
        body = self.body()
        guard = body.split("confirm(", 1)[0]
        self.assertIn("disk_ok===false", guard,
                      "the app asked to copy an image the launcher will refuse")
        # round 3: the failure with its steps (free space, move the store, the
        # explicit override), not the bare message
        self.assertIn("if(entry.disk_ok===false){showFailure('action-error',entry);return;}", guard)
        text = WEB.read_text(encoding="utf-8")
        # the pre-launch question has the same rule
        self.assertIn("if(d.disk_ok===false)throw err;", text)
        self.assertEqual(text.count("disk_ok===false"), 2)

    def test_the_ask_holds_no_settings_of_its_own(self):
        # only the entry id: settings stored here are exactly what goes stale
        text = WEB.read_text(encoding="utf-8")
        self.assertIn("S.pullAsk={rid:result.id}", text)


if __name__ == "__main__":
    unittest.main()
