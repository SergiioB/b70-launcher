"""Why a launch did not reach a serving engine: one classification, one wording.

Every way a launch can fail becomes a ``LaunchFailure``: a stable ``code``, a
``title``, a plain ``message`` and the ``next_step`` lines that fix it. The
daemon attaches it to the ``POST /api/launch`` answer or to the server entry;
``cli.py`` and ``web/index.html`` render those four fields and never classify
on their own, so the CLI and the app say the same thing.

Only causes the launcher can see directly are classified: a missing binary, a
socket that does not exist or refuses the user, a bound port, a busy card, an
exact line in the engine's log. Anything else stays ``engine_exited`` with the
last log lines and a pointer to ``b70 logs``.

Importing this module has no side effects and runs no command: the callers
pass in what they measured (``which``, ``access``, ``free``), so every
function is testable without Docker, a GPU or a network.
"""
import os
import re
import shlex
import shutil
import time

try:  # POSIX only; Windows never gets past the GPU preflight
    import grp
    import pwd
except ImportError:  # pragma: no cover
    grp = pwd = None

DOCS_DOCKER = "https://docs.docker.com/engine/install/"
LOG_TAIL_LINES = 8
LOG_TAIL_WIDTH = 300
LOG_READ_BYTES = 65536
DEFAULT_TIMEOUT_S = 900  # `b70 launch --timeout`; a load past this with no history is slow
PULL_NOTE = ("The first launch of a recipe downloads its engine image. "
             "This happens once; later launches start straight away.")
COPY_NOTE = ("The same image is already in your main Docker store; it is copied into the "
             "isolated daemon's own store instead of being downloaded again.")

TITLES = {
    "docker_missing": "Docker is not installed",
    "docker_daemon_down": "Docker is not running",
    "docker_permission": "Docker does not allow this user",
    "docker_remote": "Docker is pointed at another computer",
    "docker_error": "Docker could not start the engine",
    "docker_gpu_runtime": "Docker cannot hand the engine a GPU",
    "sudo_required": "EXL3 needs passwordless sudo",
    "exl3_stack": "The EXL3 Docker daemon did not start",
    "image_missing": "The engine image is not on this computer",
    "image_copy_failed": "The engine image could not be copied",
    "image_not_pulled": "The engine image is not downloaded yet",
    "image_not_found": "The engine image is not on the registry",
    "image_auth": "The registry refused the image download",
    "image_rate_limited": "The registry is limiting downloads",
    "disk_full": "The disk filled up",
    "disk_low": "Not enough free disk for the engine image",
    "network": "The engine image could not be downloaded",
    "port_in_use": "That port is already taken",
    "gpu_none": "No GPU was found",
    "gpu_not_b70": "No Arc Pro B70 was found",
    "gpu_no_access": "This user cannot use the GPU",
    "gpu_missing": "That GPU does not exist",
    "gpu_busy": "That GPU is already in use",
    "gpu_reserved": "That GPU is held by another engine",
    "gpu_unavailable": "The engine could not see the GPU",
    "model_missing": "The model is not downloaded",
    "recipe_hold": "This recipe is on hold",
    "build_error": "Cannot launch this recipe",
    "stopped": "The launch was stopped",
    "daemon_restarted": "The launcher daemon restarted",
    "already_running": "That engine is already running",
    "blocked": "Launch blocked",
    "start_failed": "The engine could not be started",
    "engine_exited": "The engine stopped while loading",
    "engine_stopped": "The engine stopped",
    "oom": "The engine ran out of memory",
    "ctx_too_large": "The context does not fit in the GPU memory",
    "engine_killed": "The engine was killed",
    "bad_flag": "The engine rejected an option",
    "file_missing": "A file the engine needs is missing",
    "file_permission": "A file could not be read",
    "engine_crash": "The engine crashed",
    "load_timeout": "The model is still loading",
    "load_slow": "Still loading",
}

# First load per engine kind, shown until this computer has a measured load
# of the recipe. Says what the engine does before its first answer, not a time.
FIRST_LOAD_NOTES = {
    "exl3": "First load compiles kernels: usually several minutes; later loads are faster.",
    "strata": "First load builds engine caches: usually several minutes; later loads are faster.",
    "strata-hy4": "First load builds engine caches: usually several minutes; later loads are faster.",
    "xestrata": "First load builds engine caches: usually several minutes; later loads are faster.",
    "gguf": "First load compiles SYCL kernels: usually one to three minutes; later loads are faster.",
    "ovms": "First load builds the model cache: usually a few minutes; later loads are faster.",
    "xeserve": "First load reads the weights and the n-gram table from disk before the engine serves; "
               "a cold disk cache makes it slower than later loads.",
}
FIRST_LOAD_DEFAULT = ("First load of this engine: usually several minutes; "
                      "later loads are faster.")


def first_load_note(kind):
    kind = str(kind or "")
    if kind.startswith("vllm"):
        return FIRST_LOAD_NOTES["exl3"]
    if kind.startswith("gguf"):
        return FIRST_LOAD_NOTES["gguf"]
    return FIRST_LOAD_NOTES.get(kind, FIRST_LOAD_DEFAULT)


class LaunchFailure(ValueError):
    """A launch refused or stopped, in a way the user can act on.

    ``code`` is a stable id from ``TITLES``; ``str()`` is the plain message.
    A ``ValueError``, so the API handlers that already answer refusals keep
    doing so. ``details`` ride along into the JSON answer (``port``,
    ``suggested_port``, ``log_tail``, ...)."""

    def __init__(self, code, message=None, next_step=(), title=None, **details):
        self.code = code
        self.title = title or TITLES.get(code, "Launch failed")
        self.message = message or TITLES.get(code, "Launch failed") + "."
        self.next_step = [str(step) for step in next_step if step]
        self.details = details
        super().__init__(self.message)

    def as_dict(self):
        """The four rendered fields under their API names, plus the details."""
        out = {"error_code": self.code, "error_title": self.title,
               "error": self.message, "error_next": list(self.next_step)}
        out.update(self.details)
        return out

    def __repr__(self):
        return f"LaunchFailure({self.code!r}, {self.message!r})"


def _plain(dict_):
    """A failure dict without the per-failure details (for the `failures` list)."""
    return {k: dict_[k] for k in ("error_code", "error_title", "error", "error_next") if k in dict_}


def error_body(failures, **extra):
    """JSON body for a refused launch: a single failure's fields at the top
    level, or ``blocked`` with every failure listed when several things are
    wrong. ``error`` stays the joined message for callers that read only it."""
    items = failures if isinstance(failures, (list, tuple)) else [failures]
    dicts = [f.as_dict() if isinstance(f, LaunchFailure) else dict(f) if isinstance(f, dict)
             else LaunchFailure("blocked", str(f)).as_dict() for f in items]
    body = {"error": "; ".join(d.get("error") or d.get("message") or "" for d in dicts),
            "failures": [_plain(d) for d in dicts]}
    if not dicts:
        body = {"error": "", "failures": []}  # nothing is wrong
    elif len(dicts) == 1:
        body.update(dicts[0])
    else:
        body.update(error_code="blocked", error_title=TITLES["blocked"],
                    error_next=[step for d in dicts for step in d.get("error_next") or []])
    body.update(extra)
    return body


def fmt_dur(seconds):
    """900 -> '15m 0s', 95 -> '1m 35s', 3720 -> '1h 2m'."""
    try:
        s = int(seconds or 0)
    except (TypeError, ValueError):
        return "?"
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {s % 3600 // 60}m"


def fmt_exit(code):
    """'exit code 137' / 'signal 9' / '' for a process exit status."""
    if code is None or code == 0:
        return ""
    if isinstance(code, int) and code < 0:
        return f"signal {-code}"
    return f"exit code {code}"


def launch_cmd(model_id, engine, *flags, path=None):
    """The `b70 launch …` line that repeats this launch, in backticks, or ''.
    A custom artifact is launched by its path, a recipe by its model id."""
    if path or model_id == "__custom__":
        if not path:
            return ""
        words = ["b70", "launch", str(path)]
    elif model_id:
        words = ["b70", "launch", str(model_id)]
    else:
        return ""
    words += ["-e", engine] if engine else []
    words += [str(f) for f in flags]
    return "`" + " ".join(shlex.quote(w) for w in words) + "`"


def image_registry(image):
    """The registry a user recognises for an image reference."""
    first = str(image or "").split("/", 1)[0]
    return first if "/" in str(image or "") and ("." in first or ":" in first or first == "localhost") \
        else "Docker Hub"


def pull_cost(facts):
    """What getting the image costs, in sentences: the download (or the copy),
    the space it takes unpacked, and what is free where it lands. Empty when
    nothing could be measured — the caller still says the size is unknown."""
    facts = facts or {}
    out = []
    copy_from = facts.get("copy_from")
    compressed = facts.get("compressed_bytes")
    unpacked = facts.get("unpacked_bytes")
    if copy_from is not None and unpacked and facts.get("estimate"):
        out.append(f"Copying it into that store writes about {human_bytes(unpacked)} unpacked "
                   "(estimate"
                   + (f": about four times the {human_bytes(compressed)} Docker reports for "
                      "the image" if compressed else "")
                   + ").")
    elif copy_from is not None and unpacked:
        out.append(f"Copying it into that store writes about {human_bytes(unpacked)} unpacked.")
    elif copy_from is not None:
        out.append("Copying it into that store writes an amount of space Docker did not say.")
    elif compressed:
        out.append(f"The download is {human_bytes(compressed)} from "
                   f"{facts.get('registry') or 'the registry'} (the registry's own size for "
                   f"linux/amd64); once Docker unpacks it, it takes about {human_bytes(unpacked)} "
                   "on disk (estimate: about four times the download).")
    elif unpacked:
        out.append(f"It takes about {human_bytes(unpacked)} on disk (estimate).")
    free = facts.get("free_bytes")
    if free is not None:
        store = facts.get("store") or "Docker's store"
        sentence = f"{store} has {human_bytes(free)} free"
        after = facts.get("after_bytes")
        floor = facts.get("floor_bytes")
        if after is not None and facts.get("need_bytes"):
            sentence += (f"; afterwards about {human_bytes(after)} would be left" if after >= 0
                         else f"; this needs {human_bytes(-after)} more than it has free")
            # the question has to say when the answer would be no: the space the
            # launcher keeps free is the line this would cross
            if facts.get("ok") is False and floor:
                sentence += f", under the {human_bytes(floor)} the launcher keeps free"
        out.append(sentence + ".")
    elif facts.get("store"):
        out.append(f"Docker keeps it in {facts['store']} (free space unknown).")
    return out


def _space_steps(facts, image, model_id="", engine="", path=None, target_sock="",
                 override_flag="--pull-anyway"):
    """The ways out of a store that is too full, most useful first, the override
    last. Shared by ``disk_low`` and by the question (``image_not_pulled``): when
    the image does not fit, the honest next step is to make room, never to run a
    command the launcher is about to refuse."""
    facts = facts or {}
    store = facts.get("store") or "Docker's store"
    steps = [f"Free space on {store}: `b70 storage` lists what the launcher uses, and "
             "`b70 rm --suggested -y` removes what nothing uses.",
             "Or move Docker's image store to a larger disk (`data-root` in "
             "/etc/docker/daemon.json), then restart Docker."]
    if target_sock:
        steps[1] = ("Or set \"exl3_data_root\" in settings-override.json to a folder on a larger "
                    "disk: the isolated daemon keeps its images in <exl3_data_root>-docker.")
    cmd = launch_cmd(model_id, engine, "--pull", override_flag, path=path)
    steps.append(f"Or go ahead anyway, accepting the risk: {cmd}" if cmd
                 else f"Or go ahead anyway with `{override_flag}`.")
    return steps


def image_not_pulled(image, model_id, engine, path=None, facts=None, target_sock="",
                     store_label=""):
    """A launch that needs a multi-GB engine image first. Never a silent pull:
    the user says yes (`--pull`, the app's button, or the CLI's question).

    ``facts`` are the numbers from ``images.plan()`` — the download size, the
    estimate unpacked, the free space of the store that would receive it, and
    ``copy_from`` when the same digest already sits in the main Docker store.
    An image that is on this computer is never called missing: this says where
    it is and offers the copy instead of the download.

    When ``facts["ok"]`` is false the image does not fit that store as it is,
    and the same ``--pull`` this question would offer is refused by
    ``disk_low``. Then the steps are the ways to make room (and the explicit
    ``--pull-anyway`` override): a next step that the launcher would refuse is
    not a next step."""
    label = short_image(image)
    cmd = launch_cmd(model_id, engine, "--pull", path=path)
    fits = (facts or {}).get("ok") is not False
    if (facts or {}).get("copy_from") is not None:
        where = store_label or "the isolated daemon's own image store"
        message = (f"{label} is on this computer, in your main Docker store, but not in {where}, "
                   "which cannot see it. Launching needs it there first; nothing has to be "
                   "downloaded.")
        steps = ([f"Copy it there and launch: {cmd}" if cmd else "Launch again with `--pull`.",
                  "Or copy it by hand: `docker save "
                  f"{image} | docker -H unix://{target_sock or '<socket>'} load`.",
                  "In the app: press Download image and launch."] if fits
                 else _space_steps(facts, image, model_id, engine, path, target_sock))
    else:
        compressed = (facts or {}).get("compressed_bytes")
        size_text = (f"a one-time {human_bytes(compressed)} download" if compressed
                     else "a one-time download of unknown size")
        message = (f"{label} is not on this computer. Launching needs it first: {size_text} "
                   f"from {image_registry(image)}, the exact pinned version.")
        steps = ([f"Download it and launch: {cmd}" if cmd else "Launch again with `--pull`.",
                  "In the app: press Download image and launch."] if fits
                 else _space_steps(facts, image, model_id, engine, path, target_sock))
    message = " ".join([message] + pull_cost(facts) + ["Nothing was downloaded."])
    details = {"image": image, "estimate": True}
    details.update({k: v for k, v in (facts or {}).items() if v is not None})
    details["disk_ok"] = (facts or {}).get("ok")
    return LaunchFailure("image_not_pulled", message, steps, **details)


def image_copy_failed(image, sock="", detail="", unverified=False, model_id="", engine="",
                      path=None):
    """A copy out of the main Docker store did not happen, or could not be
    proved to be the same image. The launch stops there.

    A download is a different yes from the copy the user agreed to: it is
    offered in the next steps, never taken here. The copy that could not be
    proved is removed from the receiving store, so nothing half-verified is
    left behind for a later launch to run."""
    label = short_image(image)
    cmd = launch_cmd(model_id, engine, "--pull", path=path)
    target = f"unix://{sock}" if sock else "the Docker daemon"
    if unverified:
        message = (f"{label} was copied into the isolated daemon's store, but the copy is not "
                   f"the pinned image ({detail or 'its content does not match'}). The copy was "
                   "removed; nothing was downloaded and nothing was left behind.")
        steps = [f"Download it instead (a download, not a copy): {cmd}" if cmd
                 else "Download it instead: launch again with `--pull`.",
                 f"Or copy it by hand: `docker save {image} | docker -H {target} load`.",
                 "Check Docker: `docker info`."]
    else:
        message = (f"{label} could not be copied out of your main Docker store: Docker would not "
                   f"export it" + (f" ({detail})" if detail else "") + ". Nothing was downloaded "
                   "and nothing was started.")
        steps = [f"Download it instead (a download, not a copy): {cmd}" if cmd
                 else "Download it instead: launch again with `--pull`.",
                 f"Or copy it by hand: `docker save {image} | docker -H {target} load`.",
                 "Check Docker: `docker info`."]
    return LaunchFailure("image_copy_failed", message, steps, image=image, socket=sock,
                         unverified=bool(unverified), detail=detail)


def image_copy_unpinned(image, sock="", model_id="", engine="", path=None):
    """A copy out of the main Docker store was asked for, but the reference pins
    no digest, so no copy can exist.

    ``docker save | docker load`` keeps no digest: the copy is named by a tag
    derived from the pinned digest (``images.local_tag``) and proved against it.
    A tag-only reference would be copied, get no such name, and then be absent
    from the store the run names — which is exactly the download this path
    exists to prevent. Refused instead, before anything is streamed."""
    label = short_image(image)
    cmd = launch_cmd(model_id, engine, "--pull", path=path)
    target = f"unix://{sock}" if sock else "the Docker daemon"
    message = (f"{label} pins no digest, so it cannot be copied into the isolated "
               "daemon's store: a copy keeps no digest, and the launcher names a copy by "
               "the digest it was proved against. Nothing was copied and nothing was "
               "downloaded.")
    steps = [f"Pin the digest in the recipe's image (`repo:tag@sha256:…`) and launch again.",
             f"Or copy it by hand: `docker save {image} | docker -H {target} load` — the "
             "launcher still will not run it under a name it cannot check.",
             f"Or download it into that store instead (a download, not a copy): {cmd}" if cmd
             else "Or download it into that store instead: launch again with `--pull`."]
    return LaunchFailure("image_copy_failed", message, steps, image=image, socket=sock,
                         pinned=False, detail="the image reference pins no digest")


def disk_low(image, facts, model_id="", engine="", path=None, target_sock="",
             override_flag="--pull-anyway"):
    """The estimate would leave the store too full: refuse the pull and say by
    how much, unless the user passes ``--pull-anyway``."""
    facts = facts or {}
    need, free = facts.get("need_bytes"), facts.get("free_bytes")
    after, floor = facts.get("after_bytes"), facts.get("floor_bytes")
    store = facts.get("store") or "Docker's store"
    copying = facts.get("copy_from") is not None
    need_text = (f"about {human_bytes(need)} on disk" if need else "more space than it has")
    if need and facts.get("estimate"):
        need_text += " (estimate)"
    compressed = facts.get("compressed_bytes")
    message = (f"Not enough room for {short_image(image)}: getting it needs {need_text}"
               + (f" (a {human_bytes(compressed)} download)" if compressed and not copying else "")
               + f", and {store} has {human_bytes(free)} free. "
               + (f"It does not fit: {human_bytes(-after)} short."
                  if after is not None and after < 0 else
                  f"Afterwards {human_bytes(after)} would be left, under the "
                  f"{human_bytes(floor)} the launcher keeps free.")
               + " Nothing was downloaded.")
    steps = _space_steps(facts, image, model_id, engine, path, target_sock,
                         override_flag=override_flag)
    details = {"image": image, "estimate": True}
    details.update({k: v for k, v in facts.items() if v is not None})
    return LaunchFailure("disk_low", message, steps, **details)


def short_image(image):
    """`name:tag@sha256:<64 hex>` -> `name:tag@sha256:abcd1234…` for display;
    the full reference stays in the log and in the failure details."""
    image = str(image or "")
    head, sep, digest = image.partition("@sha256:")
    if sep and len(digest) > 12:
        return f"{head}@sha256:{digest[:12]}…"
    return image


# ---------------------------------------------------------------- Docker

def default_docker_sock(env):
    """The local Docker socket a plain `docker` would use: the rootless one
    under the runtime dir when it exists, else the system one."""
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    if os.path.exists(os.path.join(runtime_dir, "docker.sock")):
        return os.path.join(runtime_dir, "docker.sock")
    return "/var/run/docker.sock"


def user_name():
    if pwd is not None:
        try:
            return pwd.getpwuid(os.getuid()).pw_name
        except KeyError:
            pass
    return os.environ.get("USER") or "your user"


def group_facts(sock):
    """(group name or None, 'yes' | 'pending' | 'no' | 'unknown') for the group
    that owns the Docker socket. 'pending': listed in the group database but
    not yet in this login session."""
    try:
        gid = os.stat(sock).st_gid
    except OSError:
        return None, "unknown"
    name, in_database = None, None
    if grp is not None:
        try:
            entry = grp.getgrgid(gid)
            name = entry.gr_name
            user = user_name()
            in_database = user in entry.gr_mem or pwd.getpwnam(user).pw_gid == entry.gr_gid
        except (KeyError, AttributeError):
            pass
    in_session = gid == os.getgid() or gid in os.getgroups()
    state = "yes" if in_session else "pending" if in_database else "no" if in_database is False else "unknown"
    return name, state


def docker_permission(sock=None, group=None, state=None, user=None):
    """The user cannot talk to the Docker daemon. ``state``: 'no' (not in the
    group), 'pending' (added, new login needed), anything else (not known)."""
    sock = sock or default_docker_sock(os.environ)
    user = user or user_name()
    if group is None or state is None:
        found, measured = group_facts(sock)
        group, state = group or found, state or measured
    check = "Check with `docker info`, then `b70 doctor`."
    relogin = "Log out and back in. A new terminal is not enough."
    if state == "pending" and group:
        return LaunchFailure(
            "docker_permission",
            f"Docker is running and {user} has been added to its group `{group}`, "
            "but that change only takes effect at the next login.",
            [f"{relogin} `newgrp {group}` opens one shell with the group right away.", check],
            socket=sock, group=group)
    if state == "no" and group:
        return LaunchFailure(
            "docker_permission",
            f"Docker is running, but {user} is not allowed to use it. {sock} belongs to "
            f"the group `{group}`, and {user} is not in that group.",
            [f"Add your user to the group: `sudo usermod -aG {group} $USER`",
             f"{relogin} `newgrp {group}` opens one shell with the group right away.", check],
            socket=sock, group=group)
    return LaunchFailure(
        "docker_permission",
        f"Docker is running, but {user} is not allowed to use it: {sock} refuses this user.",
        [f"Ask an administrator to let {user} use Docker (add it to the group that owns "
         f"{sock}), then log out and back in.", check],
        socket=sock)


def docker_daemon_down(sock=None):
    sock = sock or default_docker_sock(os.environ)
    return LaunchFailure(
        "docker_daemon_down",
        f"Docker is installed but it is not running: nothing is listening at {sock}.",
        ["Start Docker: `sudo systemctl start docker`",
         "Make it start at boot: `sudo systemctl enable docker`",
         "Check with `docker info`, then `b70 doctor`."],
        socket=sock)


def docker_missing():
    return LaunchFailure(
        "docker_missing",
        "The `docker` command is not on this computer. Every engine that runs in a "
        "container needs it, so none of those can launch. A native engine — a local "
        "llama.cpp binary, a vLLM venv, XeStrata, xe-serve — launches without it.",
        [f"Install Docker Engine: {DOCS_DOCKER} to run the container engines",
         "Start it and make it start at boot: `sudo systemctl enable --now docker`",
         "Check with `docker info`, then `b70 doctor`."])


def docker_remote(var, value):
    return LaunchFailure(
        "docker_remote",
        f"{var} is set to `{value}`, so Docker would talk to another computer. "
        "The launcher only starts engines on this computer.",
        [f"Unset it for the launcher (`unset {var}`). If you chose a Docker context, run "
         "`docker context use default`. Then try again."],
        variable=var)


def docker_problems(env=None, which=None, sock=None, access=None):
    """Everything wrong with local Docker, in the order to fix it. Used by the
    preflight: an empty list means a container can be started."""
    env = os.environ if env is None else env
    which = shutil.which if which is None else which
    access = os.access if access is None else access
    if which("docker") is None:
        return [docker_missing()]  # nothing else can be true or fixed first
    out = []
    for var in ("DOCKER_HOST", "DOCKER_CONTEXT"):
        if env.get(var):
            out.append(docker_remote(var, env[var]))
            break
    if sock is None:
        sock = default_docker_sock(env)
    if not os.path.exists(sock):
        out.append(docker_daemon_down(sock))
    elif not access(sock, os.R_OK | os.W_OK):
        out.append(docker_permission(sock))
    return out


# What the Docker client prints when it cannot do what was asked.
_NETWORK_RE = re.compile(
    r"no such host|dial tcp|i/o timeout|tls handshake timeout|context deadline exceeded|"
    r"unexpected eof|connection (?:reset|refused)|network is unreachable|"
    r"name resolution|proxyconnect|unexpected http status|x509:|certificate", re.I)
_SOCK_RE = re.compile(r"unix://([/\w\-@]*(?:[.\-][/\w\-@]+)*)")


def classify_docker(text, image=None, pulling=True):
    """A ``LaunchFailure`` for a Docker client error output, or None when the
    text is none of the shapes known here. ``pulling=False`` keeps only the
    access causes (no permission, daemon down): the download causes (disk,
    network, registry) are only true of `docker pull` output."""
    text = text or ""
    low = text.lower()
    found = _SOCK_RE.search(text)
    sock = found.group(1) if found else None
    image = image or "?"
    first = image.split("/", 1)[0]
    registry = first if "/" in image and ("." in first or ":" in first or first == "localhost") else "Docker Hub"
    if ("permission denied while trying to connect to the docker daemon socket" in low
            or re.search(r"connect: permission denied", low)):
        return docker_permission(sock)
    if "cannot connect to the docker daemon" in low or "is the docker daemon running" in low:
        return docker_daemon_down(sock)
    if not pulling:
        return None
    if "no space left on device" in low or "not enough disk space" in low:
        return LaunchFailure(
            "disk_full", f"The disk filled up while downloading the engine image {short_image(image)}.",
            ["Free some space (`b70 storage` shows what the launcher uses), then launch "
             "again. Layers that finished downloading are kept."], image=image)
    if "toomanyrequests" in low or "pull rate limit" in low or "too many requests" in low:
        return LaunchFailure(
            "image_rate_limited",
            f"{registry} refused the download of {short_image(image)} because this computer pulled too "
            "many images in the last hours.",
            ["Wait about an hour, or sign in with `docker login` (signed-in pulls have a "
             "higher limit), then launch again."], image=image)
    if ("manifest unknown" in low or "pull access denied" in low or "repository does not exist" in low
            or "not found: not found" in low or "unknown blob" in low):
        return LaunchFailure(
            "image_not_found",
            f"The registry does not have {short_image(image)}, or the image is private. The recipe pins "
            "this exact image, so nothing else can take its place.",
            [f"If it is a private image, sign in: `docker login {registry}`.",
             "Otherwise the recipe is out of date: run `b70 recipes-update`, or report it."],
            image=image)
    if ("unauthorized: authentication required" in low or "no basic auth credentials" in low
            or "denied: requested access" in low):
        return LaunchFailure(
            "image_auth", f"{registry} will not hand out {short_image(image)} without an account.",
            [f"Sign in: `docker login {registry}`, then launch again."], image=image)
    if _NETWORK_RE.search(text):
        host = re.search(r"https?://([^/\s\"']+)", text)
        return LaunchFailure(
            "network",
            f"The engine image {short_image(image)} could not be downloaded: this computer cannot reach "
            f"{host.group(1) if host else registry}.",
            ["Check the internet connection (or the proxy), then launch again. Layers that "
             "finished downloading are kept."], image=image)
    return None


# ---------------------------------------------------------------- ports

def listening_inodes(port, proc_root="/proc"):
    """Socket inodes listening on TCP ``port`` (IPv4 and IPv6), from procfs."""
    inodes = set()
    for table in ("tcp", "tcp6"):
        try:
            with open(os.path.join(proc_root, "net", table)) as stream:
                rows = stream.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            cols = row.split()
            if len(cols) < 10 or cols[3] != "0A":  # 0A = LISTEN
                continue
            try:
                if int(cols[1].rsplit(":", 1)[1], 16) == int(port):
                    inodes.add(cols[9])
            except (ValueError, IndexError):
                continue
    return inodes


def _proc_name(proc_root, pid):
    try:
        with open(os.path.join(proc_root, str(pid), "comm")) as stream:
            return stream.read().strip() or "a process"
    except OSError:
        return "a process"


def _proc_cmd(proc_root, pid):
    try:
        with open(os.path.join(proc_root, str(pid), "cmdline"), "rb") as stream:
            return stream.read(2000).replace(b"\0", b" ").decode("utf-8", "replace").strip()[:200]
    except OSError:
        return ""


def port_owner(port, proc_root="/proc"):
    """The process listening on TCP ``port``: {pid, name, cmd} or None.

    Same technique as `ss -p`: the listening socket's inode from procfs, then
    the process whose file descriptor is that socket. Sockets held by another
    user cannot be read without root, so None also means 'taken, but not
    identifiable'."""
    inodes = listening_inodes(port, proc_root)
    if not inodes:
        return None
    try:
        pids = sorted(int(p) for p in os.listdir(proc_root) if p.isdigit())
    except OSError:
        return None
    names = {f"socket:[{inode}]" for inode in inodes}
    for pid in pids:
        fd_dir = os.path.join(proc_root, str(pid), "fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if target in names:
                return {"pid": pid, "name": _proc_name(proc_root, pid), "cmd": _proc_cmd(proc_root, pid)}
    return None


def next_free_port(port, free, taken=(), span=50):
    """First port after ``port`` that ``free(p)`` accepts and nobody holds."""
    taken = {int(p) for p in taken}
    for candidate in range(int(port) + 1, min(int(port) + 1 + span, 65536)):
        if candidate not in taken and free(candidate):
            return candidate
    return None


def port_failure(port, holder=None, loading=None, owner=None, suggested=None,
                 model_id="", engine="", path=None):
    """Port ``port`` is taken: say by what, and where to launch instead.

    ``holder``: a launcher-tracked server already serving on it; ``loading``:
    a tracked entry still loading on it; ``owner``: the process from
    ``port_owner``; ``suggested``: the next free port, when there is one."""
    if holder is not None:
        rid = holder.get("id")
        what = f"an engine this launcher started ({holder.get('model') or rid})"
        steps = [f"Open it instead: `b70 open {port}`.", f"Or stop it first: `b70 stop {rid}`."]
    elif loading is not None and loading.get("status") == "stopping":
        rid = loading.get("id")
        what = f"{rid}, which is being stopped and has not exited yet"
        steps = ["Wait for it to exit: `b70 status` shows it until it is gone.",
                 f"Or ask again: `b70 stop {rid}`."]
    elif loading is not None and loading.get("status") == "stop_failed":
        rid = loading.get("id")
        what = f"{rid}, which could not be stopped and is still running"
        steps = [f"Stop it: `b70 stop {rid}`.", f"See why it did not stop: `b70 logs {rid}`."]
    elif loading is not None:
        rid = loading.get("id")
        what = f"{rid}, another launch that is still loading"
        steps = [f"Watch it: `b70 logs {rid} -f`.", f"Or stop it first: `b70 stop {rid}`."]
    elif owner:
        what = f"`{owner.get('name') or 'a process'}` (PID {owner.get('pid')})"
        steps = ["Stop that program, or let it use another port."]
    else:
        what = "another program. It could not be identified (it may belong to another user)"
        steps = ["Stop the program that uses it, or let it use another port."]
    cmd = launch_cmd(model_id, engine, "--port", suggested, path=path) if suggested else ""
    steps.append(f"Or launch on the next free port: {cmd}." if cmd else
                 "No free port was found right after this one; pick one with `--port`.")
    return LaunchFailure(
        "port_in_use", f"Port {port} is in use by {what}.", steps,
        port=port, suggested_port=suggested,
        owner={"pid": owner.get("pid"), "name": owner.get("name")} if owner else None)


# ---------------------------------------------------------------- GPUs

def _short_label(device):
    # lspci text: "Vendor [Vendor] Board (rev aa) · 0b:00.0" -> the board name
    label = str(device.get("label") or device.get("render") or "?").split(" · ")[0].strip()
    return label[:60]


def gpu_blockers(devices):
    """Preflight blockers about the cards themselves: exactly one when this
    machine cannot launch — no card, no B70, or a B70 this user cannot open."""
    if not devices:
        return [LaunchFailure(
            "gpu_none",
            "No GPU render node was found. This computer exposes nothing under /dev/dri, "
            "so no engine can start.",
            ["Install the Intel GPU driver (the `xe` driver), reboot, then run `b70 doctor`."])]
    b70s = [d for d in devices if d.get("b70")]
    if not b70s:
        names = ", ".join(_short_label(d) for d in devices[:4])
        return [LaunchFailure(
            "gpu_not_b70",
            f"No Arc Pro B70 was found. The launcher checks for the PCI ID 8086:e223; what it "
            f"found ({names}) is not validated, so real launches are refused. A dry run still "
            "shows the command.",
            ["Check what the system sees: `lspci | grep -i -E 'vga|display|3d'`.",
             "Other Intel GPUs are not validated by this launcher."])]
    if not any(d.get("accessible") for d in b70s):
        node = b70s[0].get("render") or "its render node"
        return [LaunchFailure(
            "gpu_no_access",
            f"An Arc Pro B70 was found, but this user cannot open {node}.",
            ["Add your user to the render and video groups: `sudo usermod -aG render,video $USER`",
             "Log out and back in.",
             "Check with `b70 doctor`."])]
    return []


def gpu_missing(gpu, count):
    return LaunchFailure(
        "gpu_missing",
        f"GPU {gpu} does not exist. This computer has {count} GPU{'s' if count != 1 else ''} "
        f"(numbered {'0' if count == 1 else f'0 to {count - 1}'}).",
        ["List the cards with `b70 status`, then pick one with `--gpus`."],
        gpu=gpu, gpu_count=count)


def gpu_not_b70(gpu, label=""):
    which = f" ({label})" if label else ""
    return LaunchFailure(
        "gpu_not_b70", f"GPU {gpu}{which} is not an Arc Pro B70. Only a B70 can launch.",
        ["List the cards with `b70 status`, then pick a B70 with `--gpus`."], gpu=gpu)


def gpu_no_access(gpu, render=""):
    node = f" ({render})" if render else ""
    return LaunchFailure(
        "gpu_no_access",
        f"GPU {gpu} is an Arc Pro B70, but this user cannot open its render node{node}.",
        ["Add your user to the render and video groups: `sudo usermod -aG render,video $USER`",
         "Log out and back in.",
         "Check with `b70 doctor`."], gpu=gpu)


def gpu_busy(gpu, busy_by="", owner="", stop_id="", free_gpus=(), model_id="", engine="", path=None,
             owner_state=""):
    """Something holds the card: a launcher-tracked engine (``owner`` rid) or a
    foreign workload (``busy_by`` from the preflight, stoppable as
    ``stop_id``, a `pid:<n>` id or a container name). ``free_gpus`` lists the
    cards that are free (None when the caller has not looked). ``owner_state``
    is the tracked engine's state when it is not simply serving."""
    if owner:
        what = {"stopping": f"{owner}, an engine this launcher is stopping (it has not exited yet)",
                "stop_failed": f"{owner}, an engine this launcher could not stop and that is still running",
                }.get(owner_state, f"{owner}, an engine this launcher started")
        stop = (f"Stop it: `b70 stop {owner}`." if owner_state == "stop_failed" else
                f"Wait for it to exit (`b70 status`), or ask again: `b70 stop {owner}`."
                if owner_state == "stopping" else f"Stop it first: `b70 stop {owner}`.")
    else:
        what = busy_by or "another program"
        stop = (f"Stop it first: `b70 stop {stop_id}`." if stop_id else
                "Stop it first: the Hardware dialog lists what holds the card, and `b70 "
                "stop --all` stops the engines this launcher started.")
    free = [g for g in (free_gpus or ()) if g != gpu]
    if free:
        where = f" Or use a free card: {launch_cmd(model_id, engine, '--gpus', ','.join(map(str, free)), path=path)}."
    elif free_gpus is None:
        where = " Or pick another card with `--gpus`; `b70 status` lists the cards."
    else:
        where = " No other Arc Pro B70 is free right now."
    return LaunchFailure(
        "gpu_busy", f"GPU {gpu} is in use by {what}.", [stop + where],
        gpu=gpu, busy_by=busy_by or None, owner=owner or None, free_gpus=free)


# ---------------------------------------------------------------- model

def model_missing(model_id, engine, downloadable):
    steps = []
    if downloadable:
        steps.append(f"Download it: `b70 download {model_id} -e {engine}`.")
    steps.append("Or point a model folder at a local copy: `b70 scan --roots <folder>`.")
    return LaunchFailure(
        "model_missing", f"The files of {model_id} are not on this computer.", steps,
        model_id=model_id, engine=engine, downloadable=bool(downloadable))


# ---------------------------------------------------------------- engine log

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_PROGRESS_RE = re.compile(r"^\s*\d+%\|")
_FRAME_RE = re.compile(r'^\s*File "[^"]*", line \d+|^\s*(?:raise|return|yield)\b')  # traceback frames
_TRACEBACK = "Traceback (most recent call last):"
# A process the engine started names itself and its pid on every line it logs,
# and a logged record repeats the level, time and source on each of its lines
# (vLLM: `(EngineCore pid=1663614) ERROR 12-01 20:28:43 [core.py:1777] ValueError: …`).
# The server that started it (`APIServer`) is the parent, not a child.
_CHILD_RE = re.compile(r"^\((?P<who>[^()\n]+? pid=\d+)\) "
                       r"(?:(?P<level>[A-Z]+) \d\d-\d\d \d\d:\d\d:\d\d \[[^\]\n]*\] )?(?P<body>.*)$")
_PARENT_RE = re.compile(r"^APIServer\b")
# `ValueError: …`, `KeyboardInterrupt`: the last line of a traceback.
_EXCEPTION_RE = re.compile(r"^[\w.]+(?::|\s*$)")
# a chained exception's header: another traceback follows it
_CHAIN_RE = re.compile(r"^(?:The above exception was the direct cause of the following exception:"
                       r"|During handling of the above exception, another exception occurred:)$")
# what Python 3.11+ adds under a frame: the failing expression's marks (`~~^~~`),
# the lines it left out (`...<7 lines>...`), exception-group numbering
_POINTER_RE = re.compile(r"^\s*(?:[~^]+|\.\.\.<\d+ lines?>\.\.\.|\+ -+ \d+ -+ \+?)\s*$")
_FRAME_LINE_RE = re.compile(r'^\s*File "[^"]*", line \d+')


def log_frames(text):
    """Lines with carriage-return redraws collapsed to their last frame
    (progress bars rewrite one line many times) and colour codes removed."""
    out = []
    for line in (text or "").split("\n"):
        frames = [f.strip() for f in _ANSI_RE.sub("", line).split("\r")]
        frames = [f for f in frames if f]
        if frames:
            out.append(frames[-1])
    return out


def _meaningful(line):
    return line != _TRACEBACK and not _PROGRESS_RE.match(line) and not _FRAME_RE.match(line)


def _child_line(line):
    """``(who, level, body)`` for a line a child process logged, else None.
    ``body`` is the line without the process name, level, time and source."""
    match = _CHILD_RE.match(line)
    if match is None or _PARENT_RE.match(match["who"]):
        return None
    return match["who"], match["level"], match["body"]


def _shown(line):
    """A log line as the excerpt shows it: a child's keeps its process name, not
    the level, time and source that come with every line of a logged record."""
    child = _child_line(line)
    return f"({child[0]}) {child[2].strip()}" if child else line


def _body(line):
    child = _child_line(line)
    return child[2] if child else line


def _child_root_cause(lines):
    """``(first, last)``: the indexes in ``lines`` of the `Traceback` line and of
    the exception line of the last traceback a child process logged, the last
    of a chain of exceptions. None when no child that logged an error has one.

    A child's lines are followed through the log, not read as one block: the
    next process may log between them. A traceback is its `Traceback` line, the
    indented lines under it and its exception line."""
    errored, state, found = set(), {}, None
    for index, line in enumerate(lines):
        child = _child_line(line)
        if child is None:
            continue
        who, level, body = child
        if level in ("ERROR", "CRITICAL"):
            errored.add(who)
        trace = state.get(who)  # (index of its first line, whether another follows)
        if body == _TRACEBACK:
            state[who] = (trace[0] if trace and trace[1] else index, False)
        elif trace is None or not body.strip() or body[0] in " \t":
            continue  # not in a traceback; or a frame, its source, the marks under it
        elif _CHAIN_RE.match(body):
            state[who] = (trace[0], True)
        else:
            if _EXCEPTION_RE.match(body) and who in errored:
                found = (trace[0], index)
            del state[who]
    return found


def _root_cause_lines(lines, first, last, limit, width):
    """The excerpt of a log whose root cause a child process logged (``first``,
    ``last``: `_child_root_cause`): the frame the exception was raised in and its
    source line, the exception, then the log's last line — the parent's summary."""
    frames = [i for i in range(first, last) if _FRAME_LINE_RE.match(_body(lines[i]))]
    where = []
    if frames:
        where = [frames[-1]]
        nxt = _body(lines[frames[-1] + 1]) if frames[-1] + 1 < last else ""
        if nxt.strip() and not _POINTER_RE.match(nxt) and not _FRAME_LINE_RE.match(nxt):
            where.append(frames[-1] + 1)
    exception = _shown(lines[last])[:width]
    after = [_shown(line)[:width] for line in lines[last + 1:]
             if _meaningful(_body(line)) and not _POINTER_RE.match(_body(line))]
    # the exception and the log's last line are the point: a short limit drops the frame first
    final = [after[-1]] if after and after[-1] != exception and limit > 1 else []
    room = max(0, limit - 1 - len(final))
    before = [_shown(lines[i])[:width] for i in where][-room:] if room else []
    return [*before, exception, *final]


def log_tail(text, cause="", limit=LOG_TAIL_LINES, width=LOG_TAIL_WIDTH, skip=0):
    """The last meaningful lines of an engine log: not the command line the
    launcher wrote first (``skip`` bytes), not the traceback header or file
    frames, not progress-bar noise. ``cause`` is kept even when later lines
    would push it out, so the line the classification rests on is shown.

    When a process the engine started logged a traceback (vLLM's
    ``(EngineCore pid=…) ERROR`` line), that is where the failure started: the
    parent process only repeats it as a summary many lines later ("See root
    cause above"). The lines then are the frame the exception was raised in,
    the exception itself, then the log's last line."""
    lines = log_frames((text or "")[skip:])
    root = _child_root_cause(lines)
    if root is None:
        tail = [line[:width] for line in lines if _meaningful(line)][-limit:]
    else:
        tail = _root_cause_lines(lines, *root, limit, width)
    if cause:
        frames = log_frames(cause)
        cause = frames[-1] if frames else cause
        if cause[:width] not in tail and _shown(cause)[:width] not in tail:
            tail = [cause[:width]] + tail[:limit - 1]  # in, in place of the oldest line
    return tail


def _line_at(text, index):
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    return text[start:end if end >= 0 else len(text)].strip()


def _first(patterns, text):
    """(kind, match) of the first pattern that matches anywhere in ``text``."""
    for kind, pattern in patterns:
        match = re.search(pattern, text, re.I | re.M)
        if match:
            return kind, match
    return None, None


# (memory kind, pattern): the line an engine prints when an allocation fails.
_OOM_RULES = (
    ("gpu", r"(?:cuda|xpu|gpu|vram|device)\]?\s+out of memory"),
    ("gpu", r"out of (?:device|gpu|graphics) memory"),
    ("gpu", r"OUT_OF_DEVICE_MEMORY|CL_OUT_OF_DEVICE_MEMORY"),
    ("gpu", r"alloc_ptr failed"),
    ("gpu", r"Free memory on device .* is less than desired GPU memory utilization"),
    # the weights and workspace already exceed the budget: the model does not fit,
    # no context is the culprit (vLLM's own fix is a larger gpu_memory_utilization)
    ("gpu", r"No available memory for the cache blocks"),
    ("system", r"OUT_OF_HOST_MEMORY|std::bad_alloc|MemoryError|Cannot allocate memory|"
               r"failed to allocate host"),
    ("gpu", r"failed to allocate \S* ?buffer of size"),
    ("unknown", r"\bout of memory\b"),
)
_BAD_FLAG_RULES = (
    ("arg", r"error: unrecognized arguments?:? (?P<arg>.+)"),
    ("arg", r"error: unknown argument: (?P<arg>\S+)"),
    ("arg", r"error: invalid argument: (?P<arg>\S+)"),
    ("arg", r"the following arguments are required: (?P<arg>.+)"),
    ("arg", r"(?:argument|option)s? (?P<arg>--[\w.-]+): invalid \w+ value"),
    ("arg", r"invalid choice: '(?P<arg>[^']+)'"),
    ("arg", r"got an unexpected keyword argument '(?P<arg>[^']+)'"),
    ("", r"error: (?:unknown|unrecognized|invalid) (?:command[- ]line )?(?:argument|option|parameter|flag)"),
    ("", r"Error: Invalid parameter"),
    ("", r"Error: unknown command line option"),
    ("arg", r"Unknown CLI flag: (?P<arg>--[\w.-]+)"),
)
_FILE_RULES = (
    ("model", r"FileNotFoundError: \[Errno 2\] No such file or directory: '(?P<path>[^']+)'"),
    ("model", r"failed to load model from: (?P<path>\S+)"),
    ("model", r"does not appear to have a file named (?P<path>[\w.\-]+)"),
    ("", r"No such file or directory: '(?P<path>[^']+)'"),
    ("", r"FileNotFoundError"),
    ("", r"No such file or directory"),
)
_GPU_RULES = (
    ("", r"No device of requested type available"),
    ("", r"PI_ERROR_DEVICE_NOT_FOUND|ZE_RESULT_ERROR_DEVICE_NOT_FOUND|DeviceNotFound"),
    ("path", r"(/dev/dri/renderD\d+): (?:No such file or directory|Permission denied)"),
)
_PORT_RULES = (("", r"bind: address already in use"), ("", r"error while attempting to bind on address"),
               ("", r"[Aa]ddress already in use"))
_PERM_RULES = (("", r"(?<!no )(?<!not )Permission denied"),)
_CRASH_RULES = (
    ("", r"Segmentation fault|core dumped"),
    ("", r"GGML_ASSERT|GGML_ABORT"),
    ("", r"terminate called after throwing an instance of '[^']+'"),
)
_DAEMON_RULES = (("what", r"docker: Error response from daemon: (?P<what>.+)"),)

# What vLLM prints when the KV cache cannot hold one request at the model's
# max seq len (`_check_enough_kv_cache_memory`): the measured first sentence
# only, byte-identical from v0.27 to `main`. The advice after it was reworded
# in v0.33 and in v0.34, and since v0.34 part of it is computed, so it is never
# matched. One real log prints the two numbers at a different precision.
_KV_RULES = (
    ("fit", r"To serve at least one request with the model's max seq len \((?P<seq>\d+)\), "
            r"\((?P<needed>\d+(?:\.\d+)?) GiB KV cache is needed, which is larger than the "
            r"available KV cache memory \((?P<available>\d+(?:\.\d+)?) GiB\)\."),
)
_KV_FIT_RE = re.compile(r"estimated maximum model length is (?P<fit>\d+)\.")
# never suggest less: `b70 launch --ctx N` reads 1..512 as thousands (cli.parse_ctx),
# so a smaller value would relaunch far larger, and so little context is no fix
MIN_SUGGEST_CTX = 1024
_EIGHT_BIT_KV = ("fp8", "fp8_e4m3", "fp8_e5m2")
_GPU_RUNTIME_RE = re.compile(r"could not select device driver|with capabilities: \[\[gpu\]\]|"
                             r"/dev/dri|level zero|ze_", re.I)
_MODEL_PATH_RE = re.compile(r"/models?/|\.gguf\b|\.safetensors\b|\.bin\b|\.xml\b|snapshots/|hf-repo", re.I)
_WHAT_RE = re.compile(r"what\(\):[ \t]*(?P<what>[^\n]+)")
_SIGNALS = {4: "illegal instruction", 6: "abort", 7: "bus error", 8: "floating point exception",
            11: "segmentation fault"}


def _signal_of(exitcode):
    """The signal behind an exit status: negative from Popen, 128+n from a
    container, None when the process exited on its own."""
    if isinstance(exitcode, int):
        if exitcode < 0:
            return -exitcode
        if 128 < exitcode < 192:
            return exitcode - 128
    return None


def _ctx_that_fits(fit):
    """The context to suggest under vLLM's estimate of what fits: rounded down
    to a step of its size, and nothing when that is below the build's floor."""
    fit = int(fit or 0)
    step = 1024 if fit >= 8192 else 256 if fit >= 1024 else 128
    fit -= fit % step
    return fit if fit >= MIN_SUGGEST_CTX else None


def _context_does_not_fit(measured, model_id, engine, path, port, gpus, free_gpus, display_gpus,
                          kv_options, kv, phase=""):
    """``(message, steps, details)`` for ``ctx_too_large``, the message without
    its last period.

    ``measured`` is what the log line said — ``seq``, ``needed`` and
    ``available`` (GiB, as printed) and ``fit`` (vLLM's estimate of the largest
    context that fits, 0 when it gave none). ``gpus``: the cards the engine ran on;
    ``free_gpus``: the cards that are free now (None when nobody looked);
    ``display_gpus``: the cards that drive the desktop, which leave the engine
    less memory; ``kv_options`` and ``kv``: the recipe's KV cache dtypes and
    the one this launch used."""
    def cmd(*flags):
        return launch_cmd(model_id, engine, *flags, path=path)

    pin = ["--gpus", ",".join(map(str, gpus))] if len(gpus) else []
    port_flag = ["--port", port] if port else []
    desktop = sorted(set(gpus) & set(display_gpus or ()))
    steps, details = [], {}

    seq, fit = int(measured["seq"]), int(measured["fit"])
    details = {"ctx": seq, "kv_needed_gib": float(measured["needed"]),
               "kv_available_gib": float(measured["available"]), "ctx_max_fit": fit or None}
    message = (f"The engine stopped{phase}: a {seq:,}-token context needs {measured['needed']} GiB "
               f"of KV cache, but only {measured['available']} GiB are left on the GPU")
    if fit:
        message += f". By vLLM's estimate, a context of at most {fit:,} tokens fits"
    suggest = _ctx_that_fits(fit)
    if suggest:
        details["suggested_ctx"] = suggest
        if cmd(*pin, '--ctx', suggest, *port_flag):
            steps.append(f"Launch with a smaller context: {cmd(*pin, '--ctx', suggest, *port_flag)}.")

    # the same launch on as many free cards, none of them one that drives the desktop
    others = []
    if free_gpus is not None and len(gpus):
        others = [g for g in free_gpus if g not in gpus and g not in (display_gpus or ())][:len(gpus)]
    if others and len(others) == len(gpus) and cmd('--gpus', ','.join(map(str, others))):
        cards = f"GPU {others[0]}" if len(others) == 1 else "GPUs " + ",".join(map(str, others))
        note = (f" GPU {desktop[0]} drives the desktop, which leaves it less memory for the model."
                if desktop else "")
        steps.append(f"Or launch on {cards}, which {'is' if len(others) == 1 else 'are'} free: "
                     f"{cmd('--gpus', ','.join(map(str, others)), *port_flag)}.{note}")
    if "fp8" in kv_options and kv not in _EIGHT_BIT_KV and cmd('--kv', 'fp8'):
        # only when the recipe offers it and this launch did not already use an 8-bit cache
        how = ("which halves the memory the context needs" if kv in ("", "auto", "bf16", "fp16", "f16")
               else "which needs less memory per token")
        steps.append(f"Or use an fp8 KV cache, {how}: {cmd(*pin, '--kv', 'fp8', *port_flag)}.")
    if not steps:
        steps += ["Free the card: `b70 status` shows what uses each GPU, and `b70 stop --all` stops "
                  "the engines this launcher started.",
                  "Or close the other programs that use the GPU."]
    return message, steps, details


def classify_exit(exitcode, log_text, *, native=False, model_id="", engine="", ctx=None,
                  port=None, downloadable=False, while_loading=True, rid="", image=None,
                  skip=0, path=None, kv_options=(), kv="", gpus=(), free_gpus=None, display_gpus=()):
    """Why an engine process or container stopped, from its exit status and log.

    Returns a ``LaunchFailure`` carrying ``exitcode`` and the ``log_tail``. The
    cause is named only when an exact log line or exit status says so; the
    default is ``engine_exited`` (``engine_stopped`` once it had been serving).

    For a context that does not fit, the fix steps name this launch again:
    ``path`` is a custom artifact's path, ``kv_options`` the recipe's KV cache
    dtypes and ``kv`` the one used, ``gpus`` the cards it ran on, and
    ``free_gpus`` / ``display_gpus`` the cards that are free now and those that
    drive the desktop (``free_gpus`` None when nobody looked)."""
    text = (log_text or "")[skip:]
    phase = " while loading" if while_loading else ""
    logs = f"Read the full log: `b70 logs {rid}`." if rid else ""
    exit_word = fmt_exit(exitcode)
    stopped = f" It stopped with {exit_word}." if exit_word and exitcode != 1 else ""
    code, cause, kind, extra = None, "", "", {}

    def finish(message, steps, **details):
        failure = LaunchFailure(code, message, [s for s in steps if s], **extra, **details)
        failure.details.update(exitcode=exitcode, log_tail=log_tail(text, cause), cause=cause or None)
        return failure

    if not native:
        # only the Docker client's own lines: the engine's log may say "connection
        # refused" or "no space left on device" for reasons of its own
        client = "\n".join(line for line in text.splitlines()
                           if line.lower().startswith("docker:") or "docker daemon" in line.lower())
        docker = classify_docker(client, image=image, pulling=False)
        if docker is not None:
            docker.details.update(exitcode=exitcode, log_tail=log_tail(text, cause), cause=cause or None)
            return docker
        dkind, dmatch = _first(_DAEMON_RULES, text)
        if dmatch is not None:
            reason = dmatch.group("what").strip()
            cause = _line_at(text, dmatch.start())
            if re.search(r"address already in use|port is already allocated|bind for .* failed",
                         reason, re.I):
                code = "port_in_use"
                return finish(f"Another program took port {port} while the engine was starting.",
                              ["Launch on another port.", logs], port=port)
            if _GPU_RUNTIME_RE.search(reason):
                code = "docker_gpu_runtime"
                return finish("Docker could not give the engine its GPU. The GPU container "
                              "runtime may be missing on this computer.",
                              ["Install the Intel GPU container runtime listed in the README "
                               "requirements, then check `docker info`.", logs])
            code, kind = "docker_error", "daemon"

    if code is None and _signal_of(exitcode) is None:
        kind, match = _first(_KV_RULES, text)
        if match is not None:
            # vLLM's own check that one request of the model's max seq len fits
            # in the memory left for the KV cache: more exact than any OOM line
            code, cause = "ctx_too_large", _line_at(text, match.start())
            found = _KV_FIT_RE.search(cause)
            measured = {"seq": int(match["seq"]), "needed": match["needed"],
                        "available": match["available"], "fit": int(found["fit"]) if found else 0}
            message, steps, details = _context_does_not_fit(
                measured, model_id, engine, path, port, gpus, free_gpus, display_gpus,
                kv_options, kv, phase)
            return finish(message + "." + stopped, steps + [logs], **details)

    if code is None:
        kind, match = _first(_OOM_RULES, text)
        if match is not None:
            code, cause = "oom", _line_at(text, match.start())
            extra["memory"] = kind
            where = {"gpu": " It could not get enough GPU memory.",
                     "system": " It could not get enough system memory (RAM)."}.get(kind, "")
            lower = ""
            if ctx:
                half = max(512, int(ctx) // 2)
                flags = ["--ctx", half] + (["--port", port] if port else [])
                lower = f"Launch with a smaller context: {launch_cmd(model_id, engine, *flags)}."
            return finish(f"The engine ran out of memory{phase}.{where}{stopped}",
                          [lower, "Free the card: `b70 status` shows what uses each GPU, and "
                           "`b70 stop --all` stops the engines this launcher started.",
                           "Or close the other programs that use the GPU.", logs])

    if code is None and exitcode in (137, -9):
        code = "engine_killed"
    if code is None and _signal_of(exitcode) in _SIGNALS:
        code, kind = "engine_crash", "signal"

    if code is None:
        kind, match = _first(_BAD_FLAG_RULES, text)
        if match is not None:
            code, cause = "bad_flag", _line_at(text, match.start())
            arg = match.groupdict().get("arg")
            what = f"option `{arg}`" if arg else "one of its start options"
            return finish(f"The engine did not accept {what} and stopped{phase}.",
                          ["Remove or fix that option. Extra flags come from `--extra`; the "
                           "others come from the recipe and its settings.", logs])

    if code is None:
        kind, match = _first(_FILE_RULES, text)
        if match is not None and not re.search(r"/dev/dri", _line_at(text, match.start())):
            code, cause = "file_missing", _line_at(text, match.start())
            path = (match.groupdict().get("path") or "").rstrip(".,")
            if kind == "model" or (path and _MODEL_PATH_RE.search(path)):
                steps = [f"Download it: `b70 download {model_id} -e {engine}`." if downloadable else "",
                         "Or point a model folder at a local copy: `b70 scan --roots <folder>`."]
                return finish(f"A model file is missing{': ' + path if path else ''}.{stopped}", steps)
            return finish(f"A file the engine needs is missing{': ' + path if path else ''}.{stopped}", [logs])

    if code is None:
        kind, match = _first(_GPU_RULES, text)
        if match is not None:
            code, cause = "gpu_unavailable", _line_at(text, match.start())
            where = "" if native else " from inside its container"
            return finish(f"The engine could not see the GPU{where}{phase}.",
                          ["Check the card is there: `ls -l /dev/dri`.",
                           "Check this user can open it: `b70 doctor`.", logs])

    if code is None:
        kind, match = _first(_PORT_RULES, text)
        if match is not None:
            code, cause = "port_in_use", _line_at(text, match.start())
            return finish(f"Another program took port {port} while the engine was starting.",
                          ["Launch on another port.", logs], port=port)

    if code is None:
        kind, match = _first(_PERM_RULES, text)
        if match is not None:
            code, cause = "file_permission", _line_at(text, match.start())
            return finish(f"The engine was refused a file or device it needs{phase}.{stopped}",
                          ["Check that this user can read the model folder and open /dev/dri "
                           "(`ls -l`).", logs])

    if code is None:
        kind, match = _first(_CRASH_RULES, text)
        if match is not None:
            code, cause = "engine_crash", _line_at(text, match.start())
            found = _WHAT_RE.search(text)
            what = found.group("what").strip() if found else ""
            extra["what"] = what or None
            return finish(f"The engine crashed{phase}. It reported: {what}" if what else
                          f"The engine crashed{phase}.{stopped}",
                          ["Launch again. If it repeats, keep the log and report it.", logs])

    if code is None and not native and exitcode in (126, 127):
        code, kind = "docker_error", "command"
    if code == "engine_crash":
        return finish(f"The engine crashed{phase} ({_SIGNALS[_signal_of(exitcode)]}).",
                      ["Launch again. If it repeats, keep the log and report it.", logs])
    if code == "docker_error":
        if kind == "command":
            return finish(f"The engine image could not run its command{phase} ({exit_word}).",
                          ["Check Docker: `docker info`.", logs])
        return finish(f"Docker could not start the engine. Docker said: {cause.split('daemon: ', 1)[-1][:240]}",
                      ["Check Docker: `docker info`.", logs])
    if code == "engine_killed":
        return finish(f"The engine was killed by the system (signal 9). This usually means the "
                      f"computer ran out of RAM, not of GPU memory.",
                      ["Close other programs so more RAM is free, or launch with a smaller context.",
                       "See whether the kernel killed it: `journalctl -k | grep -i 'killed process'`.",
                       logs])
    code = "engine_exited" if while_loading else "engine_stopped"
    return finish(f"The engine stopped{phase}{(' with ' + exit_word) if exit_word else ''} and the "
                  "launcher cannot tell why from its log. The last lines are below.",
                  [logs])


# ---------------------------------------------------------------- slow loads

def usual_load(entry):
    """How long this recipe normally takes on this computer, in one sentence."""
    expected, last = entry.get("load_expected_s"), entry.get("load_last_s")
    if expected:
        note = f"On this computer this recipe usually loads in about {fmt_dur(expected)}"
        if last and round(last) != round(expected):
            note += f" (last time {fmt_dur(last)})"
        return note + "."
    return ("The launcher has no measured load time for this recipe on this computer yet. "
            + first_load_note(entry.get("kind")))


def elapsed_s(entry, now=None):
    """Seconds since the engine itself started. A launch that had to download
    or copy its image first does not count that time as loading: ``load_s``,
    ``load_expected_s`` and the slow-load note are all about the engine."""
    now = time.time() if now is None else now
    start = entry.get("engine_started_at") or entry.get("launch_ts") or entry.get("started_at")
    return max(0, now - start) if start else None


def slow_load(entry, now=None):
    """A 'still loading, longer than usual' note once a load is well past its
    usual time (twice the measured load, or the CLI default timeout when
    nothing was measured). None while the load is within the usual range."""
    elapsed = elapsed_s(entry, now)
    if elapsed is None or entry.get("status") != "starting":
        return None
    pull = entry.get("pull") or {}
    if pull and not pull.get("finished"):
        return None  # an image download is not a slow load
    expected = entry.get("load_expected_s")
    limit = max(expected * 2, expected + 120) if expected else DEFAULT_TIMEOUT_S
    if elapsed < limit:
        return None
    rid = entry.get("id") or ""
    return LaunchFailure(
        "load_slow", f"This load has taken {fmt_dur(elapsed)}. {usual_load(entry)}",
        ["Keep waiting: first loads and cold caches take longer than later ones.",
         f"Or stop it: `b70 stop {rid}`." if rid else ""],
        elapsed_s=round(elapsed), load_expected_s=expected)


def load_timeout(entry, waited=None, now=None):
    """The CLI stopped waiting and the engine is not ready yet: how long it
    has been, how long it usually takes, how to keep waiting or stop."""
    rid = entry.get("id") or ""
    elapsed = waited if waited is not None else elapsed_s(entry, now)
    pull = entry.get("pull") or {}
    if pull and not pull.get("finished"):
        doing = f"downloading the engine image {short_image(pull.get('image'))}"
        if pull.get("detail"):
            doing += f" ({pull['detail']})"
    else:
        doing = "loading the model"
    attach = launch_cmd(entry.get("model_id"), entry.get("engine"), "--attach",
                        path=(entry.get("cfg") or {}).get("custom_path"))
    keep = (f"Keep waiting: {attach} (add `--timeout 1800` to wait longer)."
            if attach and rid else "")
    follow = f"Follow its log: `b70 logs {rid} -f`; `b70 status` shows the phase." if rid else ""
    return LaunchFailure(
        "load_timeout", f"The engine is still {doing} after {fmt_dur(elapsed)}. {usual_load(entry)}",
        [keep, follow, f"Or stop it: `b70 stop {rid}`." if rid else ""],
        elapsed_s=round(elapsed or 0), load_expected_s=entry.get("load_expected_s"))


# ---------------------------------------------------------------- image pull

_LAYER_RE = re.compile(r"^(?P<id>[0-9a-f]{12,64}): (?P<state>.+)$")
_BYTES_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([KMGT]?i?B)\s*/\s*(\d+(?:\.\d+)?)\s*([KMGT]?i?B)")
_UNITS = {"B": 1, "KB": 1000, "MB": 1000 ** 2, "GB": 1000 ** 3, "TB": 1000 ** 4,
          "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "TiB": 1024 ** 4}


def _bytes(num, unit):
    return float(num) * _UNITS.get(unit, 1)


def human_bytes(n):
    n = float(n)
    for unit in ("B", "KiB", "MiB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GiB"


class PullProgress:
    """What `docker pull` has reported so far, from its output lines.

    Docker prints one line per layer event; with a terminal it also draws
    byte bars. Both shapes are read: the byte totals when every layer reports
    them, otherwise a coarse layers-complete count, otherwise nothing."""

    def __init__(self, image):
        self.image = image
        self.layers = {}        # layer id -> last state line
        self.bytes = {}         # layer id -> (current, total)
        self.status = ""
        self.lines = []         # the last output lines, for a failure message

    def feed(self, text):
        for frame in log_frames(text):
            self.line(frame)

    def line(self, line):
        self.lines.append(line)
        self.lines = self.lines[-40:]
        match = _LAYER_RE.match(line)
        if match:
            lid, state = match.group("id"), match.group("state").strip()
            self.layers[lid] = state
            sizes = _BYTES_RE.search(state)
            if sizes:
                self.bytes[lid] = (_bytes(sizes[1], sizes[2]), _bytes(sizes[3], sizes[4]))
            elif state.startswith(("Pull complete", "Already exists")) and lid in self.bytes:
                self.bytes[lid] = (self.bytes[lid][1], self.bytes[lid][1])
        elif line.startswith("Status:") or line.startswith("Digest:"):
            self.status = line

    @property
    def layers_done(self):
        return sum(1 for s in self.layers.values() if s.startswith(("Pull complete", "Already exists")))

    @property
    def pct(self):
        if self.layers and len(self.bytes) == len(self.layers):
            total = sum(t for _c, t in self.bytes.values())
            if total > 0:
                return round(min(100, sum(c for c, _t in self.bytes.values()) / total * 100))
        if self.layers and self.layers_done:
            return round(self.layers_done / len(self.layers) * 100)
        return None

    @property
    def detail(self):
        if self.status.startswith("Status:"):
            return self.status.split(":", 1)[1].strip()
        if self.layers and len(self.bytes) == len(self.layers):
            total = sum(t for _c, t in self.bytes.values())
            if total > 0:
                return (f"{human_bytes(sum(c for c, _t in self.bytes.values()))} of "
                        f"{human_bytes(total)} downloaded")
        if self.layers:
            return f"{self.layers_done} of {len(self.layers)} layers complete"
        return "asking Docker for the image"

    def as_dict(self):
        return {"image": self.image, "label": short_image(self.image), "pct": self.pct,
                "layers_done": self.layers_done, "layers_total": len(self.layers),
                "detail": self.detail}
