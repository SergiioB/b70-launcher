"""Engine images: how big a pull is, where it lands, and whether a copy of it
is already on this computer.

The numbers are measured, not assumed:

* the compressed size comes from the registry's own manifest, asked with an
  anonymous token (ghcr.io and Docker Hub hand one out) and summed over the
  linux/amd64 layers;
* the space it takes unpacked is an estimate — Docker unpacks every layer, and
  on these engine images that costs about 3.5-4.5x the compressed bytes
  (measured on a 2x B70 desktop: vllm-xpu 4.6 -> 15.3 GB, llama.cpp 4.0 ->
  16.1 GB, exl3 7.2 -> 31.8 GB), so 4x is used and every sentence that shows
  the number says it is one;
* the free space is read from the store that will receive the image, named by
  `docker info --format {{.DockerRootDir}}` on that socket — the isolated EXL3
  daemon has a store of its own, which is why a pull can fill a different disk
  than the user expects;
* a copy is offered when the same digest already sits in the main Docker
  store: an image `docker images` lists there is invisible to the isolated
  daemon, and saying "it is not on this computer" would be false;
* what a copy *writes* is the unpacked size, which is not the size the source
  daemon advertises, and the two stores disagree about what ``Size`` means. On
  the legacy graphdrivers ``docker image inspect``'s ``Size`` is the unpacked
  layers. With the containerd image store (the default since Docker 29) the
  same field is only the compressed content, so the unpacked snapshots have to
  come from somewhere else: the Engine API's
  ``GET /images/<ref>/json?manifests=1`` over the daemon's unix socket, where
  ``Manifests[].ImageData.Size.Unpacked`` is Docker's own figure. The CLI
  cannot answer this — `docker image inspect` never prints ``Manifests``, and
  there is no ``--manifests`` flag — so the store type is read from
  ``docker info``'s ``DriverStatus`` (``io.containerd.snapshotter.v1``), never
  inferred from a missing field. The copy streams compressed blobs (so its
  progress counts those) but ``docker load`` unpacks them (so the disk check
  counts the snapshots) — reading one as the other is how a 22.3 GiB copy gets
  described as 7.2 GiB. When the unpacked figure cannot be read (no socket, a
  remote ``DOCKER_HOST``, an API that will not answer) the plan falls back to
  the estimate above and every sentence says it is one: a containerd store's
  ``Size`` is never passed off as the space a copy takes.

Nothing here raises for a missing network or a Docker that will not answer: a
caller that only wants a number gets ``None`` and says "unknown". The registry
is asked in a background thread and only waited for ``PROBE_WAIT_S`` seconds,
so a request thread is never parked on the internet; results are cached per
image for ``SIZE_TTL_S``.
"""
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# what a registry may answer with: an index/list, or a manifest
ACCEPT = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))
INDEX_TYPES = ("application/vnd.oci.image.index.v1+json",
               "application/vnd.docker.distribution.manifest.list.v2+json")
PLATFORM = ("linux", "amd64")

UNPACK_FACTOR = 4.0          # compressed -> unpacked, the honest middle of 3.5-4.5x
MIN_FREE_BYTES = 10 * 1073741824   # never leave less than 10 GiB …
MIN_FREE_FRACTION = 0.10           # … or less than 10% of the disk
PROBE_WAIT_S = 3.5           # how long a caller waits for the registry (tests set 0)
HTTP_TIMEOUT_S = 6
SIZE_TTL_S = 6 * 3600        # a digest's size never changes
FAIL_TTL_S = 300             # ask again in five minutes after a failed probe
USER_AGENT = "b70-launcher"
DEFAULT_SOCKET = "/var/run/docker.sock"   # what a `docker` with no -H talks to
CONTAINERD_MARKER = "io.containerd.snapshotter"   # in `docker info` DriverStatus
STORE_TTL_S = 300            # a daemon's store type does not change under it
STORE_UNKNOWN_TTL_S = 60     # … but a daemon that would not say is asked again

_SIZE_CACHE = {}             # image reference -> (epoch, {"compressed_bytes", …} | None, ttl)
_PENDING = {}                # image reference -> (the probe thread, when it started)
_STORE_CACHE = {}            # socket -> (epoch, {"socket", "kind"}, ttl)
_LOCK = threading.Lock()


# ---------------------------------------------------------------- references

def split_reference(image):
    """``host/repo:tag@sha256:…`` -> ``(host, repo, reference)``.

    Docker Hub's implied host is registry-1.docker.io and its single-name
    repositories live under ``library/``. The reference is the digest when the
    image pins one — the registry serves the same manifest for it and a digest
    can never be re-pointed at a different build.

    A manifest reference is a tag *or* a digest, never both: the distribution
    API has no route for ``tag@sha256:…`` (it encodes to ``tag%40sha256:…``),
    so a pinned image is asked for by its digest alone."""
    text = str(image or "").strip()
    if not text:
        raise ValueError("empty image reference")
    name, _, digest = text.partition("@")
    head, sep, tag = name.rpartition(":")
    if not head or "/" in tag:      # no tag, or a registry port that is not one
        head, tag = name, ""
    parts = head.split("/")
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        host, repo = parts[0], "/".join(parts[1:])
    else:
        host, repo = "registry-1.docker.io", head
        if "/" not in repo:
            repo = "library/" + repo
    if not repo:
        raise ValueError(f"not an image reference: {image!r}")
    return host, repo, (digest or tag or "latest")


def scheme(host):
    """Loopback registries are plain HTTP (a test server, a mirror); the rest
    of the world is HTTPS."""
    host = str(host or "").split(":")[0]
    return "http" if host in ("127.0.0.1", "localhost", "::1") else "https"


def registry_label(image):
    """The registry a user recognises: 'Docker Hub' for the implied one."""
    try:
        host, _repo, _ref = split_reference(image)
    except ValueError:
        return "Docker Hub"
    return "Docker Hub" if host == "registry-1.docker.io" else host


# ---------------------------------------------------------------- registry

class _Unauthorized(Exception):
    """A 401 with the challenge that says how to get a token."""

    def __init__(self, challenge):
        self.challenge = challenge or ""
        super().__init__(challenge or "unauthorized")


def _json(url, timeout, token=None):
    headers = {"Accept": ACCEPT, "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read(4 << 20))


def _token(challenge, timeout):
    """An anonymous pull token from a ``WWW-Authenticate: Bearer …`` challenge."""
    kind, _, rest = str(challenge or "").partition(" ")
    if kind.lower() != "bearer":
        return None
    params = dict(re.findall(r'(\w+)="([^"]*)"', rest))
    realm = params.get("realm")
    if not realm:
        return None
    query = {k: params[k] for k in ("service", "scope") if params.get(k)}
    url = realm + ("?" + urllib.parse.urlencode(query) if query else "")
    try:
        doc = _json(url, timeout)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return doc.get("token") or doc.get("access_token")


def _manifest(base, repo, reference, timeout):
    """The manifest document for exactly this reference (token retry on 401)."""
    url = f"{base}/v2/{repo}/manifests/{urllib.parse.quote(str(reference), safe=':')}"
    try:
        return _json(url, timeout)
    except urllib.error.HTTPError as exc:
        challenge = (exc.headers or {}).get("WWW-Authenticate") if exc.headers else None
        exc.close()
        if exc.code != 401:
            raise
        token = _token(challenge, timeout)
        if not token:
            raise
        return _json(url, timeout, token=token)


def _pick_platform(doc):
    """The linux/amd64 descriptor of an index/list, or None."""
    for entry in doc.get("manifests") or []:
        platform = entry.get("platform") or {}
        if (platform.get("os"), platform.get("architecture")) == PLATFORM:
            return entry
    return None


def compressed_bytes(image, timeout=None):
    """Sum of the linux/amd64 layer sizes from the registry's manifest, or
    None when the registry cannot be asked (offline, private, rate-limited).
    Never raises: a size is a convenience, not a requirement."""
    timeout = HTTP_TIMEOUT_S if timeout is None else timeout
    try:
        host, repo, reference = split_reference(image)
        base = f"{scheme(host)}://{host}"
        doc = _manifest(base, repo, reference, timeout)
        if doc.get("mediaType") in INDEX_TYPES or "manifests" in doc:
            picked = _pick_platform(doc)
            if not picked:
                return None
            doc = _manifest(base, repo, picked.get("digest") or "", timeout)
        layers = [layer for layer in (doc.get("layers") or []) if isinstance(layer, dict)]
        if not layers:
            return None
        total = sum(int(layer.get("size") or 0) for layer in layers)
        return total or None
    except Exception:  # noqa: BLE001 — see the docstring
        return None


def _probe(key):
    """Ask the registry once, in a thread, and cache either the number or the
    fact that it could not be had."""
    value = None
    try:
        found = compressed_bytes(key)
        if found:
            value = {"compressed_bytes": found, "registry": registry_label(key)}
    except Exception:  # noqa: BLE001 — an unaskable registry is not an error here
        value = None
    ttl = SIZE_TTL_S if value else FAIL_TTL_S
    with _LOCK:
        _SIZE_CACHE[key] = (time.time(), value, ttl)
        _PENDING.pop(key, None)


def size(image, wait=None):
    """``{"compressed_bytes", "registry"}`` for an image, or None while unknown.

    The registry is asked in a background thread; the caller waits at most
    ``wait`` seconds (``PROBE_WAIT_S`` by default, 0 disables the network and
    answers from the cache only)."""
    key = str(image or "")
    if not key:
        return None
    wait = PROBE_WAIT_S if wait is None else max(0.0, float(wait))
    thread = None
    with _LOCK:
        hit = _SIZE_CACHE.get(key)
        if hit and time.time() - hit[0] < hit[2]:
            return dict(hit[1]) if hit[1] else None
        if hit:  # expired: probe again, still answer from what we have
            stale = dict(hit[1]) if hit[1] else None
        else:
            stale = None
        pending = _PENDING.get(key)
        if pending is None:
            if wait > 0:
                thread = threading.Thread(target=_probe, args=(key,), daemon=True,
                                          name=f"image-size-{key[:24]}")
                _PENDING[key] = (thread, time.time())
                thread.start()
        else:
            running, started = pending
            # A probe that is still hanging has already had its budget: waiting
            # on it again parks every later request for the same 3.5 s.
            if time.time() - started < wait:
                thread = running
    if thread is not None:
        thread.join(wait)
        if thread.is_alive():
            # a registry that hangs is a failure too: do not make the next
            # requests pay for the same wait, and let a late answer win
            with _LOCK:
                if key not in _SIZE_CACHE or not _SIZE_CACHE[key][1]:
                    _SIZE_CACHE[key] = (time.time(), None, FAIL_TTL_S)
            return stale
    with _LOCK:
        hit = _SIZE_CACHE.get(key)
    if hit and hit[1]:
        return dict(hit[1])
    return stale


def unpacked_estimate(compressed):
    """What an image of ``compressed`` bytes plausibly takes unpacked."""
    try:
        return int(round(float(compressed or 0) * UNPACK_FACTOR))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- disk

def _docker_cmd(sock=""):
    sock = str(sock or "")
    if sock.startswith("unix://"):
        return ["docker", "-H", sock]
    return ["docker"] + (["-H", f"unix://{sock}"] if sock else [])


def docker_root(sock="", timeout=8):
    """Docker's image store folder on that socket, or None when it will not say."""
    try:
        result = subprocess.run(_docker_cmd(sock) + ["info", "--format", "{{.DockerRootDir}}"],
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    root = result.stdout.strip()
    return root if result.returncode == 0 and root else None


def usage(root):
    """``(total, free)`` bytes of the filesystem holding ``root``, walking up to
    the first existing parent; ``(None, None)`` when no path is reachable."""
    if not root:
        return None, None
    path = Path(str(root)).expanduser()
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        found = shutil.disk_usage(str(path))
    except OSError:
        return None, None
    return found.total, found.free


def store(sock="", fallback_root=None):
    """``(root, total, free)`` of the disk that will receive an image pulled on
    ``sock``. ``fallback_root`` names the store of a daemon that is not up yet
    (the isolated EXL3 dockerd only runs during a launch)."""
    root = docker_root(sock) or fallback_root
    if not root:
        return None, None, None
    total, free = usage(root)
    return str(root), total, free


def floor_bytes(total):
    """How much free space must be left after a pull: the larger of 10 GiB and
    10% of the disk, so neither a small fast disk nor a large one is filled."""
    return max(MIN_FREE_BYTES, int(round((total or 0) * MIN_FREE_FRACTION)))


def verdict(need_bytes, total, free):
    """Would ``need_bytes`` on this disk leave room to keep working?"""
    out = {"need_bytes": need_bytes, "total_bytes": total, "free_bytes": free,
           "after_bytes": None, "floor_bytes": None, "ok": None, "known": False}
    if not need_bytes or total is None or free is None:
        return out
    floor = floor_bytes(total)
    after = free - need_bytes
    out.update(after_bytes=after, floor_bytes=floor, ok=after >= floor, known=True)
    return out


# ---------------------------------------------------------------- local copies

def _int(value):
    """A JSON number as an int, or None (bools and strings are not sizes)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _inspect_doc(image, sock="", timeout=20):
    """The whole `docker image inspect` document for exactly this reference, or
    None when that daemon does not answer or does not hold it.

    One call serves every question about an image's size: which build it is
    (see :func:`identity`), how much space it takes (`Size`, `Manifests`) and
    how large the copy of it into another store will be (:func:`disk_cost`)."""
    try:
        result = subprocess.run(_docker_cmd(sock) + ["image", "inspect", "--format", "{{json .}}",
                                                    str(image)],
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        doc = json.loads(result.stdout or "null")
    except ValueError:
        return None
    if isinstance(doc, list):
        doc = doc[0] if doc else None
    return doc if isinstance(doc, dict) else None


def has_image(image, sock="", timeout=15):
    """``{"id", "size_bytes"}`` when that daemon holds this exact reference,
    else None. A digest-pinned reference matches the digest, so a different
    build under the same tag is not a copy.

    ``size_bytes`` is the daemon's own ``Size`` and nothing more: on the
    containerd image store that is the compressed content, not the space the
    image takes (see :func:`disk_cost` for that). This is the cheap presence
    check — a store that can list an image but not describe it still answers
    here, and says so later (:func:`identity`)."""
    try:
        result = subprocess.run(_docker_cmd(sock) + ["image", "inspect", "--format",
                                                    "{{.Id}} {{.Size}}", str(image)],
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    parts = result.stdout.strip().split()
    if not parts:
        return None
    size = None
    if len(parts) > 1:
        try:
            size = int(parts[1])
        except ValueError:
            size = None
    return {"id": parts[0], "size_bytes": size}


def _manifest_unpacked(manifests):
    """The unpacked snapshot bytes of an image's manifests (Engine API
    ``Manifests``).

    Each entry describes one platform manifest. Only the ones that are images
    *and* present here contribute (``Kind == "image"``, ``Available``): the
    snapshot size of a manifest this computer has not unpacked is zero, and an
    attestation manifest has no layers of its own."""
    total = 0
    for entry in manifests if isinstance(manifests, list) else []:
        if not isinstance(entry, dict) or str(entry.get("Kind") or "image") != "image":
            continue
        if entry.get("Available") is False:
            continue
        data = entry.get("ImageData")
        size = data.get("Size") if isinstance(data, dict) else None
        unpacked = _int(size.get("Unpacked")) if isinstance(size, dict) else None
        if unpacked and unpacked > 0:
            total += unpacked
    return total


def _strings(value):
    """Every string in a JSON value, however it is nested (a DriverStatus is a
    list of pairs, and one daemon's answer is shaped differently from another's)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)


def unix_path(host):
    """``unix:///run/d.sock`` -> ``/run/d.sock``; anything else -> None.

    Only a unix socket is a daemon on this computer: ``tcp://``, ``ssh://`` and
    ``npipe://`` endpoints are somewhere else, so there is no file to open."""
    host = str(host or "").strip()
    if not host.startswith("unix://"):
        return None
    return host[len("unix://"):] or None


def current_context_host(environ=None, timeout=8):
    """What the CLI's *current docker context* names, or None when it will not say.

    `docker context inspect --format '{{.Endpoints.docker.Host}}'` resolves the
    context exactly as the CLI does — ``DOCKER_CONTEXT`` when it is set, else
    ``currentContext`` from ``~/.docker/config.json`` (or ``$DOCKER_CONFIG``) —
    and that is what "the default daemon" means: `docker context use rootless`
    and Docker Desktop for Linux are both just a non-default current context.
    Reading ``/var/run/docker.sock`` there would be a different daemon, and its
    image sizes would be labelled as this one's."""
    try:
        result = subprocess.run(["docker", "context", "inspect", "--format",
                                 "{{.Endpoints.docker.Host}}"],
                                capture_output=True, text=True, timeout=timeout,
                                env=None if environ is None else dict(environ))
    except (OSError, subprocess.TimeoutExpired):
        return None
    host = result.stdout.strip() if result.returncode == 0 else ""
    return host or None


def cli_endpoint(sock="", environ=None, timeout=8):
    """The unix socket the docker CLI would reach for that daemon, or None.

    ``sock`` is what the launcher passes to the CLI: an isolated daemon names
    its own socket (``/run/…sock`` or ``unix:///run/…sock``), and everything
    else is the default daemon, resolved the way the CLI resolves it —
    ``DOCKER_HOST`` wins over the current context, which is asked from the CLI
    itself (see :func:`current_context_host`). Only a unix endpoint is read:
    ``tcp://``, ``ssh://``, ``npipe://`` and a named context that does not
    resolve all answer None, and the caller falls back to its estimate."""
    env = os.environ if environ is None else environ
    sock = str(sock or "").strip()
    if sock:
        if sock.startswith("unix://"):
            return unix_path(sock)
        return None if "://" in sock else sock
    host = str(env.get("DOCKER_HOST") or "").strip()
    if host:                      # the CLI gives DOCKER_HOST priority over the context
        return unix_path(host)
    context = str(env.get("DOCKER_CONTEXT") or "").strip()
    found = current_context_host(env, timeout=timeout)
    if found is not None:
        # an answered context is the daemon, even when it is not a unix socket
        return unix_path(found)
    # no answer at all: a context that was named but does not resolve is a
    # daemon this computer cannot reach; with none named the CLI uses this one
    return DEFAULT_SOCKET if not context or context == "default" else None


def _probe_daemon(sock="", timeout=8):
    """One look at the daemon the CLI would talk to on ``sock``:
    ``{"socket": its unix socket or None, "kind": "containerd" | "classic" | None}``.

    Both answers are about the *same* daemon and are read together on purpose:
    half of one (a store type from the context's daemon, a size from
    ``/var/run/docker.sock``) is how another daemon's unpacked size gets
    labelled exact."""
    kind = None
    try:
        result = subprocess.run(_docker_cmd(sock) + ["info", "--format", "{{json .DriverStatus}}"],
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0:
        try:
            pairs = json.loads(result.stdout or "null")
        except ValueError:
            pairs = None
        if isinstance(pairs, list) and pairs:
            flat = " ".join(_strings(pairs))
            kind = "containerd" if CONTAINERD_MARKER in flat else "classic"
    return {"socket": cli_endpoint(sock, timeout=timeout), "kind": kind}


def daemon_info(sock="", timeout=8):
    """Cached :func:`_probe_daemon` — the socket and the store type of one daemon.

    A daemon's store type and endpoint do not change under it, so they are
    remembered per socket (for a shorter while when it would not say, so a
    daemon that comes up later is asked again)."""
    # the main daemon is whatever the CLI resolves now: a changed DOCKER_HOST,
    # DOCKER_CONTEXT or `docker context use` (config.json) is another daemon
    key = str(sock or "")
    if not sock:
        config = os.path.join(os.environ.get("DOCKER_CONFIG") or os.path.expanduser("~/.docker"),
                              "config.json")
        try:
            mtime = os.stat(config).st_mtime_ns
        except OSError:
            mtime = 0
        key = ("", os.environ.get("DOCKER_HOST", ""), os.environ.get("DOCKER_CONTEXT", ""), mtime)
    with _LOCK:
        hit = _STORE_CACHE.get(key)
        if hit and time.time() - hit[0] < hit[2]:
            return dict(hit[1])
    record = _probe_daemon(sock, timeout=timeout)
    ttl = STORE_TTL_S if record["kind"] else STORE_UNKNOWN_TTL_S
    with _LOCK:
        _STORE_CACHE[key] = (time.time(), record, ttl)
    return dict(record)


def store_kind(sock="", timeout=8):
    """``"containerd"``, ``"classic"`` or None (that daemon would not say).

    With the containerd image store — the default on a fresh Docker 29 —
    ``docker info``'s ``DriverStatus`` carries
    ``["driver-type","io.containerd.snapshotter.v1"]``; a daemon on the legacy
    graphdrivers reports its own pairs (Backing Filesystem, Native Overlay
    Diff, …) and no driver-type.

    The image document cannot answer this. `docker image inspect` never prints
    ``Manifests`` (the CLI has no ``--manifests`` flag) whatever the store is,
    so a missing field there says nothing — asking the daemon which store it
    uses is the only honest way to read its ``Size``."""
    return daemon_info(sock, timeout=timeout)["kind"]


def engine_socket(sock="", environ=None):
    """The unix socket that daemon's Engine API answers on, or None.

    The daemon, not just the socket: this is resolved exactly as the CLI was
    told to reach it (see :func:`cli_endpoint`), and cached with the store type
    so a size is always read from the daemon the rest of the numbers came from.
    ``environ`` (tests) answers from the given environment instead of the
    process's, without the cache."""
    if environ is not None or sock:
        # a named socket is the daemon: nothing to ask the CLI
        return cli_endpoint(sock, environ)
    return daemon_info(sock)["socket"]


class _UnixHTTPConnection(http.client.HTTPConnection):
    """http.client over an AF_UNIX socket: the Docker Engine API's transport."""

    def __init__(self, path, timeout=HTTP_TIMEOUT_S):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _api_document(image, path, timeout, box):
    """Read the image document from the Engine API on ``path`` into
    ``box["doc"]`` (a thread body: only the HTTP exchange, which the caller can
    cut by shutting ``box["sock"]``)."""
    url = f"/images/{urllib.parse.quote(str(image), safe=':@/')}/json?manifests=1"
    connection = _UnixHTTPConnection(path, timeout=timeout)
    try:
        connection.connect()
        # the raw socket, kept here: http.client drops `connection.sock` once a
        # response takes it over, and the caller must be able to shut it
        box["sock"] = connection.sock
        connection.request("GET", url, headers={"User-Agent": USER_AGENT})
        response = connection.getresponse()
        if response.status == 200:
            box["doc"] = json.loads(response.read(4 << 20) or b"null")
    except (OSError, http.client.HTTPException, ValueError):
        return
    finally:
        connection.close()


def api_unpacked(image, sock="", timeout=HTTP_TIMEOUT_S):
    """The unpacked snapshot bytes of ``image``, asked of the daemon's own
    Engine API, or None.

    ``GET /images/<ref>/json?manifests=1`` carries
    ``Manifests[].ImageData.Size.Unpacked``, which is the only place Docker
    says how much space the unpacked layers take on a containerd store — the
    ``Size`` of the same document (and of `docker image inspect`) is the
    compressed content. Without the query parameter the field is not sent; the
    CLI has no flag for it at all.

    The *whole* exchange is bounded by ``timeout``, not each read: a socket
    timeout is per read, so something that drips a byte at a time (a daemon
    under load, a listener that is not Docker at all) would otherwise hold
    ``/api/launch`` and ``/api/state`` for as long as it liked. The read runs in
    a daemon thread that is abandoned if it overruns, so a caller never waits
    past its budget.

    Nothing here raises: no socket, a closed one, a non-unix daemon, a 404 for
    an image the store no longer holds — all answer None, and the caller says
    "estimate"."""
    path = engine_socket(sock)   # cached with the store type; bounded on its own
    if not path:
        return None
    box = {}
    thread = threading.Thread(target=_api_document, args=(image, path, timeout, box),
                              daemon=True, name=f"image-api-{str(image)[:24]}")
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        # over budget: an estimate is worth more than a stall. Shut the socket
        # so the abandoned read ends now instead of holding a thread and an fd
        # for as long as the other end keeps dripping
        sock_ = box.get("sock")
        if sock_ is not None:
            try:
                sock_.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        return None
    doc = box.get("doc")
    return _manifest_unpacked(doc.get("Manifests") if isinstance(doc, dict) else None) or None


def disk_cost(image, sock="", timeout=20):
    """What writing a copy of ``image`` into another Docker store costs on disk:
    ``{"unpacked_bytes", "exact", "content_bytes"}``.

    ``unpacked_bytes`` is the number the disk check must use — ``docker save |
    docker load`` unpacks every layer into the receiving store, whatever the
    source store says the image "is":

    * containerd store: the Engine API's ``Unpacked`` (exact), else the
      documented four-times estimate, flagged;
    * legacy graphdriver: the image's ``Size``, which *is* the unpacked layers;
    * store unknown (`docker info` would not say): the estimate, flagged.

    ``content_bytes`` is what the daemon holds compressed — the bytes the export
    stream carries, and on a containerd store the same quantity as the
    registry's compressed size. It is shown only when ``exact`` is false and the
    estimate has to be said out loud, and it is never reported as the disk cost."""
    content = _int((_inspect_doc(image, sock, timeout=timeout) or {}).get("Size"))
    kind = store_kind(sock)
    if kind == "containerd":
        unpacked = api_unpacked(image, sock)
        return {"unpacked_bytes": unpacked or unpacked_estimate(content),
                "exact": bool(unpacked), "content_bytes": content}
    if kind == "classic" and content:
        return {"unpacked_bytes": content, "exact": True, "content_bytes": content}
    return {"unpacked_bytes": unpacked_estimate(content), "exact": False,
            "content_bytes": content}


def copy_source(image, target_sock, main_sock="", timeout=15):
    """The main Docker store an image can be copied from, or None.

    ``target_sock`` is the socket the launch will run on; when it is the main
    daemon there is nothing to copy. Otherwise this is the check that keeps an
    isolated daemon from claiming an image is "not on this computer" while
    ``docker images`` lists it.

    ``unpacked_bytes`` is what the copy will write into the receiving store and
    ``exact`` says whether Docker measured it (see :func:`disk_cost`);
    ``size_bytes`` is only the source daemon's own ``Size``, which on a
    containerd store is the compressed content."""
    if not target_sock:
        return None
    found = has_image(image, main_sock, timeout=timeout)
    if not found:
        return None
    # the presence answer stands even when the store cannot describe the image:
    # the copy then fails on the proof of its content, not on "not on this
    # computer" (see `runtime._copy_image`)
    cost = disk_cost(image, main_sock, timeout=timeout)
    return {"socket": main_sock, "id": found.get("id"),
            "size_bytes": found.get("size_bytes"),
            "unpacked_bytes": cost["unpacked_bytes"], "exact": cost["exact"]}


# ---------------------------------------------------------------- a verified copy

LOCAL_TAG_NAMESPACE = "b70-local"   # a copy lives under this namespace, never a registry's
LOCAL_TAG_HEX = 16                  # digest characters kept in the tag

LOADED_ID_RE = re.compile(r"Loaded image ID:\s*(sha256:[0-9a-fA-F]+)", re.I)
LOADED_NAME_RE = re.compile(r"Loaded image:\s*(\S+)", re.I)


def local_tag(image):
    """The launcher-local tag a verified copy is given on the daemon that
    received it: ``b70-local/<repo-basename>:<digest hex>``.

    ``docker save | docker load`` loses the pinned digest — the copy comes back
    under a different image id with no repo digests — and Docker cannot tag by
    digest, so the tag is derived from the digest instead of carrying it. None
    when the reference pins no digest: there is nothing to derive it from, and
    a made-up name could collide with a name a registry serves."""
    try:
        _host, repo, reference = split_reference(image)
    except ValueError:
        return None
    hexpart = reference.split(":", 1)[1] if reference.startswith("sha256:") else ""
    if len(hexpart) < LOCAL_TAG_HEX:
        return None
    return f"{LOCAL_TAG_NAMESPACE}/{repo.rsplit('/', 1)[-1]}:{hexpart[:LOCAL_TAG_HEX]}"


def loaded_reference(text):
    """What a `docker load` run says it loaded: the image id when it printed
    one (``Loaded image ID: sha256:…``), else the name (``Loaded image: …``).

    The id is the handle that can be inspected afterwards: the pinned digest
    does not survive the round trip."""
    text = str(text or "")
    found = LOADED_ID_RE.search(text)
    if found:
        return found.group(1)
    found = LOADED_NAME_RE.search(text)
    return found.group(1) if found else None


def identity(image, sock="", timeout=20):
    """What the image *is*, according to that daemon: the image config and the
    diff ID of every layer.

    That is the only honest way to compare two stores. The image ids differ by
    construction — the main (containerd) store reports the manifest digest, a
    loaded classic-store copy reports its config digest — so equal ids prove
    nothing and unequal ids prove nothing either.

    ``size`` is the daemon's own ``Size``, which is what the ``docker save``
    stream of that store carries (the compressed blobs on a containerd store,
    the layer tars on a legacy one): it is the right denominator for a copy's
    progress, and the wrong number for its disk cost (see :func:`disk_cost`)."""
    doc = _inspect_doc(image, sock, timeout=timeout)
    if not isinstance(doc, dict):
        return None
    layers = list(((doc.get("RootFS") or {}).get("Layers")) or [])
    if not layers:
        return None
    config = doc.get("Config") or {}
    blob = json.dumps({"layers": layers, "config": config}, sort_keys=True, default=str)
    size = doc.get("Size")
    return {"id": doc.get("Id"), "layers": layers, "config": config,
            "size": size if isinstance(size, int) and not isinstance(size, bool) else None,
            "key": hashlib.sha256(blob.encode()).hexdigest()}


def tag(source, name, sock="", timeout=30):
    """Tag ``source`` (an image id, or a reference) as ``name`` on that daemon."""
    try:
        result = subprocess.run(_docker_cmd(sock) + ["tag", str(source), str(name)],
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def remove(image, sock="", timeout=60):
    """Remove an image from that daemon (`docker image rm`), best effort. Used
    to take a copy back out when its content could not be verified."""
    try:
        result = subprocess.run(_docker_cmd(sock) + ["image", "rm", str(image)],
                                capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


# ---------------------------------------------------------------- one plan

def plan(image, sock="", copy=None, fallback_root=None, wait=None):
    """What getting ``image`` onto this computer costs, in numbers.

    ``copy`` is what :func:`copy_source` found in the main Docker store; then
    nothing is downloaded and the space it needs is the source image's
    *unpacked* size — what `docker save | docker load` writes, not what the
    source daemon advertises as ``Size``. ``exact`` says Docker measured that;
    when it could not, the number is the documented estimate and ``estimate`` is
    true. Otherwise the compressed size comes from the registry and the unpacked
    size is that same estimate.
    """
    copy_from = (copy or {}).get("socket")
    out = {"image": str(image or ""), "copy_from": copy_from, "compressed_bytes": None,
           "unpacked_bytes": None, "estimate": copy_from is None, "registry": None,
           "store": None, "total_bytes": None, "free_bytes": None, "after_bytes": None,
           "floor_bytes": None, "ok": None, "known": False}
    if copy_from is not None:
        unpacked = copy.get("unpacked_bytes")
        exact = bool(copy.get("exact"))
        content = _int(copy.get("size_bytes"))
        if not unpacked:
            # the caller only asked *whether* it is there: read what the copy writes
            cost = disk_cost(image, copy_from)
            unpacked, exact = cost["unpacked_bytes"], cost["exact"]
            content = cost["content_bytes"]
        out["unpacked_bytes"] = unpacked
        out["estimate"] = not exact
        # the compressed content is named only when the unpacked size is an
        # estimate: on a measured copy there is only one number to show
        out["compressed_bytes"] = None if exact else content
    else:
        sized = size(image, wait=wait)
        if sized:
            out["registry"] = sized.get("registry")
            out["compressed_bytes"] = sized.get("compressed_bytes")
            out["unpacked_bytes"] = unpacked_estimate(sized.get("compressed_bytes"))
    try:
        root, total, free = store(sock, fallback_root)
    except Exception:  # noqa: BLE001 — a store we cannot read is "unknown", not a failure
        root, total, free = None, None, None
    out.update(store=root, total_bytes=total, free_bytes=free)
    out.update(verdict(out["unpacked_bytes"], total, free))
    return out
