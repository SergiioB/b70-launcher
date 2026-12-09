"""Owned server lifecycle. Slow process and HTTP work never holds LOCK."""
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import catalog, hardware, images, launch_errors, paths
from .builders import common
from .builders.common import rid_for
from .locks import LOCK, STATE_LOCK

LaunchFailure = launch_errors.LaunchFailure
PULL_UPDATE_S = 0.25  # min seconds between progress updates of an image pull
# `docker save`'s only error when `load` went away first: the pipe it writes to is
# gone. Any other stderr is save's own failure (see `_copy_image`).
BROKEN_PIPE_RE = re.compile(r"broken pipe|write error|epipe", re.I)

RUNNING = {}
TRANSIENT_PROCS = []
LIVE_STATES = frozenset(("starting", "running"))
# States that still reserve the entry's port and cards until it is proven gone.
HOLDING_STATES = LIVE_STATES | {"stopping", "stop_failed"}
# `docker stop --time 5` sends SIGKILL after 5 s, but a GPU container's teardown
# (driver release, memory unmap) can take far longer than that: bound each docker
# command by this, then look at what really runs instead of trusting the timeout.
DOCKER_STOP_S = 60
# After a docker command failed or timed out, how long to let the container
# finish exiting before it is called stuck (the daemon goes on without the client).
STOP_RECHECK_S = 10
# `docker inspect` that decides whether a stuck entry is gone. /api/state runs
# it on every poll and the CLI gives up after 15 s, so a Docker that does not
# answer must cost seconds, and leaves the entry blocking.
STALE_CHECK_S = 3
STOP_GROUP_S = 5   # a stopped engine's children get this long to exit before SIGKILL
STOP_EVT = threading.Event()
SERVER = None
SHUTDOWN = {"started": False}
# Last LOAD_HISTORY_KEEP successful load times (seconds) per "<model_id>:<engine>",
# so a new load of the same recipe can show an expected time.
LOAD_HISTORY_PATH = paths.DATA / "load-history.json"
# Where a copy this launcher made and proved is recorded, per local tag: a tag
# alone is a name, this is what says which image it was proved to be (see
# `_trusted_copy`).
IMAGE_COPY_PATH = paths.DATA / "image-copies.json"
LOAD_HISTORY_KEEP = 5
_LOAD_HISTORY = None  # lazily read cache of LOAD_HISTORY_PATH


def _load_history():
    global _LOAD_HISTORY
    if _LOAD_HISTORY is None:
        try:
            raw = json.loads(LOAD_HISTORY_PATH.read_text())
        except (OSError, ValueError):
            raw = {}
        rows = {}
        if isinstance(raw, dict):
            for key, vals in raw.items():
                if isinstance(vals, list):
                    good = [float(v) for v in vals
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
                    if good:
                        rows[str(key)] = good[-LOAD_HISTORY_KEEP:]
        _LOAD_HISTORY = rows
    return _LOAD_HISTORY


def _recipe_key(entry):
    if not entry.get("model_id") or not entry.get("engine"):
        return None
    return f"{entry['model_id']}:{entry['engine']}"


def record_load(entry):
    """Remember a successful load time for this recipe (the last 5 are kept)."""
    key, secs = _recipe_key(entry), entry.get("load_s")
    if not key or not isinstance(secs, (int, float)) or isinstance(secs, bool) or secs <= 0:
        return
    with STATE_LOCK:
        hist = _load_history()
        hist[key] = (hist.get(key, []) + [float(secs)])[-LOAD_HISTORY_KEEP:]
        try:
            paths.atomic_write(LOAD_HISTORY_PATH, json.dumps(hist, indent=1, sort_keys=True))
        except OSError as exc:  # never break the monitor loop over a history file
            print(f"load history not saved: {exc}")


def expected_load_s(entry):
    """Median of the recent successful loads of this recipe, or None."""
    rows = _load_history().get(_recipe_key(entry) or "")
    return round(statistics.median(rows), 1) if rows else None


def last_load_s(entry):
    """The most recent successful load time of this recipe, or None.
    The median (expected_load_s) is the usual-case estimate; this is the
    freshest measurement, shown alongside it."""
    rows = _load_history().get(_recipe_key(entry) or "")
    return round(rows[-1], 1) if rows else None


def docker_cmd(sock=""):
    return ["docker"] + (["-H", f"unix://{sock}"] if sock else [])


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def parse_port(value):
    """Validated TCP port; ValueError (HTTP 400) for anything else."""
    try:
        port = int(value)
    except (TypeError, ValueError):
        raise ValueError("invalid port") from None
    if not 1 <= port <= 65535:
        raise ValueError("invalid port")
    return port


def port_free(port):
    try:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", int(port)))
        return True
    except OSError:
        return False


def entry_for_port(port):
    """The tracked server that owns ``port`` right now, or None. A live entry
    wins; a stopped, exited or failed one never answers for a port that has
    been reused. Call with LOCK held or accept a racy read."""
    rank = {"running": 0, "starting": 1, "stopping": 2, "stop_failed": 3}
    owners = [e for e in RUNNING.values() if e.get("port") == port and e.get("status") in rank]
    return min(owners, key=lambda e: rank[e["status"]], default=None)


def _live_entries(reconcile=True):
    """Snapshot of the tracked servers that still hold a port or a card.

    A stopping or stop_failed entry whose process or container is already gone
    holds nothing: it is reconciled to stopped first, never reported as a
    blocker. ``reconcile=False`` is for a caller that just did it."""
    if reconcile:
        reconcile_stale_stops()
    with LOCK:
        return [dict(e) for e in RUNNING.values() if e.get("status") in HOLDING_STATES]


def port_failure(port, cfg):
    """Why port ``port`` cannot be used, by what, and the next free one."""
    live = _live_entries()
    holder = next((e for e in live if e.get("port") == port), None)
    serving = holder if holder and holder.get("status") == "running" else None
    loading = holder if holder and holder is not serving else None
    owner = None if holder else launch_errors.port_owner(port)
    suggested = launch_errors.next_free_port(
        port, port_free, [e.get("port") for e in live])
    return launch_errors.port_failure(
        port, holder=serving, loading=loading, owner=owner, suggested=suggested,
        model_id=cfg.get("model_id") or cfg.get("model"), engine=cfg.get("engine"),
        path=cfg.get("custom_path"))


def gpu_failure(gpus, cfg):
    """Another tracked server holds one of ``gpus``: name it and the free cards."""
    live = _live_entries()
    held_by = next((e for e in live if any(g in (e.get("gpus") or []) for g in gpus)), None)
    if not held_by:
        return None
    gpu = next(g for g in gpus if g in (held_by.get("gpus") or []))
    # the preflight named the free cards before this point; here they are not known
    return launch_errors.gpu_busy(gpu, owner=held_by.get("id"), owner_state=held_by.get("status"),
                                  free_gpus=None,
                                  model_id=cfg.get("model_id") or cfg.get("model"),
                                  engine=cfg.get("engine"), path=cfg.get("custom_path"))


def persist_state():
    with LOCK:
        snap = {rid: {k: v for k, v in e.items() if k not in ("proc", "log_proc") and not k.startswith("_")}
                for rid, e in RUNNING.items() if e.get("status") != "stopped"}
    with STATE_LOCK:
        paths.atomic_write(paths.STATE_PATH, json.dumps(snap, indent=1))


def docker_containers_status(cnames, docker_sock="", timeout=10):
    """One batched `docker inspect`: {name: state} for the containers that
    exist, or None when Docker gave no usable answer (unknown, not "gone")."""
    if not cnames:
        return {}
    try:
        res = subprocess.run(docker_cmd(docker_sock) + ["inspect", "--format", "{{json .}}", *cnames],
                             capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode and "No such object" not in res.stderr and "No such container" not in res.stderr:
        return None
    out = {}
    for line in res.stdout.splitlines():
        try:
            obj = json.loads(line)
            state = obj.get("State", {})
            out[obj["Name"].lstrip("/")] = {"running": bool(state.get("Running")),
                                                "status": state.get("Status") or "",
                                                "exitcode": state.get("ExitCode"), "object": obj}
        except (ValueError, KeyError, TypeError):
            continue
    return out


def engine_models(port, timeout=1):
    with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/v1/models", timeout=timeout) as response:
        obj = json.loads(response.read(1 << 20))
    return [x["id"] for x in obj.get("data", []) if isinstance(x, dict) and x.get("id")]


def preflight(reconcile=True):
    # an engine being stopped, or that failed to stop, still owns its card (and
    # must not show up as a foreign workload) until it is proven gone
    live = _live_entries(reconcile)
    return hardware.enrich_busy(hardware.hardware_preflight(),
                                [g for e in live for g in e.get("gpus", [])],
                                [e["cname"] for e in live if e.get("cname")],
                                [e.get("pid") for e in live if e.get("native")])


def built_failure(built):
    """The LaunchFailure a build result carries, or a plain ValueError for a
    build error that has no code."""
    if built.get("error_code"):
        return LaunchFailure(built["error_code"], built.get("error"), built.get("error_next") or (),
                             built.get("error_title"), model_id=built.get("model_id") or None)
    return ValueError(built.get("error") or "build failed")


def launch(cfg, built):
    rid = built.get("rid") or rid_for(cfg)
    if cfg.get("dry_run"):
        if not port_free(cfg.get("port") or 8000):
            problem = port_failure(cfg.get("port") or 8000, cfg)
            built.setdefault("warnings", []).append(problem.message + (
                f" The next free port is {problem.details['suggested_port']}." if
                problem.details.get("suggested_port") else " Choose another port before launching."))
        return rid
    if built.get("error"):
        raise built_failure(built)
    port = int(cfg.get("port") or 8000)
    live = _live_entries()
    old = next((e for e in live if e.get("id") == rid), None)
    if old:
        raise LaunchFailure(
            "already_running", f"{rid} is already {old.get('status')} on port {old.get('port')}.",
            [f"Follow it: `b70 logs {rid} -f`." if old.get("status") != "running" else
             f"Open it: `b70 open {old.get('port')}`.", f"Or stop it first: `b70 stop {rid}`."],
            id=rid)
    if any(e.get("port") == port for e in live) or not port_free(port):
        raise port_failure(port, cfg)
    held = gpu_failure(built["gpus"], cfg)
    if held:
        raise held
    log = paths.LOGDIR / f"{rid}-{time.time_ns()}.log"
    entry = {"id": rid, "model_id": cfg.get("model_id") or cfg.get("model"),
             "model": built["model_name"], "model_name": built["model_name"],
             "served_name": built["served_name"], "engine": built["engine"], "kind": built["kind"],
             "cfg": dict(cfg), "gpus": list(built["gpus"]), "ctx": built["ctx"],
             "quant": built.get("quant", ""), "variant": bool(built.get("variant")),
             "found_name": built.get("found_name", ""), "custom": bool(built.get("custom")),
             "recipe_ver": built.get("recipe_ver", ""), "ctx_source": built.get("ctx_source", ""),
             "detected_path": built.get("detected_path"), "artifact_mib": built.get("artifact_mib"),
             "client": cfg.get("harness") or catalog.SETTINGS.get("open_with", "pi"),
             "cname": built.get("cname", ""), "docker_sock": built.get("docker_sock", ""),
             "native": built["native"], "endpoint": built["endpoint"], "port": port,
             "image": "" if built["native"] else built.get("effective_binary") or "",
             "image_hint": built.get("image_hint") or "",
             "cmd": built["cmd"], "log": str(log), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
             "started_at": time.time(), "launch_ts": time.time(), "ready_at": None,
             "status": "starting", "phase": "starting process", "exitcode": None,
             "proc": None, "adopted": False, "tokens_in": 0, "tokens_out": 0, "requests": 0,
             "test": {"state": "pending"}}
    # Recipe identity is snapshotted above (quant/variant/found_name/recipe_ver/
    # ctx_source/client): later catalog, scan or settings edits must never
    # rewrite what an existing session is. Only served_name is refreshed, by
    # the engine itself, when the endpoint first answers.
    with LOCK:
        # re-check under the lock: two launches racing for the same port or
        # card both passed the checks above; the loser sees the winner here
        racers = [e for e in RUNNING.values() if e.get("status") in HOLDING_STATES]
        if any(e.get("id") == rid for e in racers):
            raise LaunchFailure("already_running", f"{rid} is already starting.",
                                [f"Follow it: `b70 logs {rid} -f`.", f"Or stop it: `b70 stop {rid}`."],
                                id=rid)
        if any(e.get("port") == port for e in racers):
            raise port_failure(port, cfg)
        if any(any(g in e.get("gpus", ()) for g in entry["gpus"]) for e in racers):
            raise gpu_failure(entry["gpus"], cfg) or ValueError("Selected GPU is reserved.")
        RUNNING[rid] = entry
    persist_state()
    threading.Thread(target=_start, args=(entry, built), daemon=True).start()
    return rid


def _failure_fields(failure, entry=None):
    """Entry fields for a failure: message, code, title, steps, then the
    details (never overwriting an identity field of an existing entry)."""
    fields = {"error": failure.message, "error_code": failure.code,
              "error_title": failure.title, "error_next": list(failure.next_step)}
    for key, value in failure.details.items():
        if entry is None or key not in entry or key == "exitcode":
            fields[key] = value
    return fields


def _mark_failed(entry, failure, exitcode=1):
    """Record why a launch stopped: the failure's fields go on the entry and
    one line into its log."""
    with LOCK:
        if entry["status"] != "starting":
            return
        entry.update(_failure_fields(failure, entry), status="exited", exitcode=exitcode,
                     phase="process exited")
    try:
        with open(entry["log"], "ab") as log:
            log.write((f"Launch failed: {failure.message}\n").encode())
    except OSError:
        pass
    persist_state()


def _read_log(path, limit=launch_errors.LOG_READ_BYTES):
    """The last ``limit`` bytes of a log file, or ''."""
    try:
        with open(path, "rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - limit))
            return stream.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _recipe_of(entry):
    """The recipe an entry was launched with: the catalog's, or the template
    a custom artifact's synthetic recipe was built from. {} when neither has it."""
    engine = entry.get("engine") or ""
    model = catalog.find_model(entry.get("model_id") or "")
    recipe = (model or {}).get("recipes", {}).get(engine)
    if not recipe and entry.get("model_id") == "__custom__":
        from .builders import CUSTOM_TEMPLATES
        recipe = CUSTOM_TEMPLATES.get(engine)
    return recipe or {}


def _downloadable(entry):
    return bool((_recipe_of(entry).get("download") or {}).get("repo"))


def _kv_used(entry, recipe):
    """The KV cache dtype the launch used: the one asked for, else the recipe's
    (as `builders.common.resolve_kv` settled it)."""
    options = recipe.get("kv_options") or ()
    return (entry.get("cfg") or {}).get("kv") or recipe.get("kv") or (options[0] if options else "")


def _cards_now():
    """``(free, display)``: the cards that are free right now and those that
    drive the desktop, as the preflight sees them (None, () when it fails).
    Same tests as the launch default and the builder's display-card warning."""
    try:
        devices = preflight().get("devices") or []
    except Exception:
        return None, ()
    free = [i for i, d in enumerate(devices)
            if d.get("b70") and d.get("accessible") and not d.get("busy")]
    display = [i for i, d in enumerate(devices)
               if d.get("is_display") or (d.get("desktop_vram_mib") or 0) >= hardware.DESKTOP_VRAM_BUSY_MIB]
    return free, display


def classify_stopped(entry, exitcode):
    """Why a live engine stopped, from its exit status and log (launch_errors).
    Only called for an entry that has no failure recorded yet."""
    cmd = entry.get("cmd") or ""
    text = _read_log(entry.get("log", ""))
    recipe = _recipe_of(entry)
    launch = dict(
        native=bool(entry.get("native")), model_id=entry.get("model_id"), engine=entry.get("engine"),
        ctx=entry.get("ctx"), port=entry.get("port"), downloadable=_downloadable(entry),
        while_loading=entry.get("ready_at") is None, rid=entry.get("id") or "",
        image=entry.get("image"), skip=len(cmd.encode()) + 1 if cmd else 0,
        path=(entry.get("cfg") or {}).get("custom_path"), kv_options=tuple(recipe.get("kv_options") or ()),
        kv=_kv_used(entry, recipe), gpus=entry.get("gpus") or ())
    failure = launch_errors.classify_exit(exitcode, text, **launch)
    if failure.code == "ctx_too_large":
        # its fix steps name the cards, so look at them — only now that they matter
        free, display = _cards_now()
        failure = launch_errors.classify_exit(exitcode, text, free_gpus=free, display_gpus=display, **launch)
    with LOCK:
        if entry["status"] == "exited" and not entry.get("error_code"):
            entry.update(_failure_fields(failure, entry))
    return failure


def _docker_free_gb(sock):
    """Free space on the disk Docker stores images on, or None."""
    try:
        res = subprocess.run(docker_cmd(sock) + ["info", "--format", "{{.DockerRootDir}}"],
                             capture_output=True, text=True, timeout=10)
        root = res.stdout.strip()
        if res.returncode or not root:
            return None
        return round(shutil.disk_usage(root).free / 1073741824, 1)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def _isolated_root(sock):
    """Where a non-default Docker daemon keeps its images when it is not up yet.

    The isolated EXL3 dockerd only runs during a launch, so its store is named
    by settings (``exl3_data_root``) instead of asked from `docker info`."""
    if not sock or sock == launch_errors.default_docker_sock(os.environ):
        return None
    root = str(Path(catalog.SETTINGS.get("exl3_data_root")
                    or "~/.local/share/b70-exl3").expanduser())
    return root + "-docker"


def image_facts(image, sock="", copy=None, wait=None):
    """Sizes and free space for one engine image, for a message.

    ``copy`` is what ``images.copy_source()`` found in the main Docker store,
    and it carries what the copy itself will write (the unpacked size, measured
    by Docker). Never raises and never parks a caller on the registry: the
    compressed size comes from `images` (cached, asked in a background thread),
    the free space from the store that would receive the image on this socket.
    """
    try:
        return images.plan(image, sock, copy=copy,
                           fallback_root=_isolated_root(sock), wait=wait)
    except Exception:  # noqa: BLE001 — a message without numbers still gets written
        return None


def _free_gb(facts):
    """The plan's free space in GiB for the entry's pull block, or None."""
    free = (facts or {}).get("free_bytes")
    return round(free / 1073741824, 1) if isinstance(free, (int, float)) else None


def _pull_image(entry, image, facts=None):
    """`docker pull` the pinned image, streaming its output into the engine
    log and its progress onto ``entry['pull']``. Raises a LaunchFailure when
    the pull fails; returns early when the launch was stopped meanwhile.

    ``facts`` is the plan from :func:`image_facts` (already measured for the
    disk check), so Docker is not asked twice for its store."""
    sock = entry["docker_sock"]
    free_gb = _free_gb(facts) if facts is not None else _docker_free_gb(sock)  # outside the lock
    with LOCK:
        if entry["status"] != "starting":
            return False
        entry["phase"] = "pulling image"
        entry["pull"] = {"image": image, "label": launch_errors.short_image(image),
                         "note": launch_errors.PULL_NOTE, "pct": None,
                         "layers_done": 0, "layers_total": 0, "detail": "asking Docker for the image",
                         "started": time.time(), "finished": None, "free_gb": free_gb}
    progress = launch_errors.PullProgress(image)
    rc = None
    with open(entry["log"], "ab") as log:
        log.write((f"Pulling engine image {image}: not on this computer yet, and the first "
                   "launch of a recipe downloads it.\n").encode())
        log.flush()
        try:
            proc = subprocess.Popen(docker_cmd(sock) + ["pull", image], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, cwd=paths.HERE, start_new_session=True)
        except OSError as exc:
            raise _spawn_failure(exc, ["docker"]) from exc
        with LOCK:
            entry["_pull"] = {"proc": proc}
        try:
            pending = bytearray()
            last = 0.0

            def publish(force=False):
                nonlocal last
                now = time.monotonic()
                if not force and now - last < PULL_UPDATE_S:
                    return
                last = now
                with LOCK:
                    if entry["status"] == "starting":
                        entry["pull"].update(progress.as_dict())

            # read1: return as soon as any bytes arrive, so sparse progress lines show at once
            for chunk in iter(lambda: proc.stdout.read1(4096), b""):
                pending += chunk
                # docker redraws progress with carriage returns; keep one line per frame
                frames = re.split(rb"[\r\n]", bytes(pending))
                pending = bytearray(frames.pop())
                for frame in frames:
                    line = frame.decode("utf-8", "replace").strip()
                    if line:
                        log.write((line[:400] + "\n").encode())
                        progress.line(line[:400])
                publish()
            if pending.strip():
                log.write(bytes(pending).rstrip() + b"\n")
                progress.line(pending.decode("utf-8", "replace").strip()[:400])
            rc = proc.wait()
            publish(force=True)
        finally:
            if rc is None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            proc.stdout.close()
            with LOCK:
                entry.pop("_pull", None)
                if entry.get("pull"):
                    entry["pull"].update(finished=time.time(), detail=progress.detail)
                    if entry["status"] == "starting":
                        entry["phase"] = "starting process"
    with LOCK:
        stopped = entry["status"] != "starting"
    if stopped:
        return False
    if rc:
        raise launch_errors.classify_docker("\n".join(progress.lines), image=image) or \
            LaunchFailure("docker_error", f"Docker could not download the engine image "
                          f"{launch_errors.short_image(image)}.",
                          ["Run it by hand to see the full error: "
                           f"`docker{' -H unix://' + sock if sock else ''} pull {image}`.",
                           "Check Docker: `docker info`."], image=image, exitcode=rc,
                          log_tail=launch_errors.log_tail("\n".join(progress.lines)))
    return True


def _drain(stream, sink, log=None):
    """Read ``stream`` line by line into ``sink`` in a thread (and into ``log``
    when one is given), so neither side of a pipe can block the copy."""
    def run():
        try:
            for line in iter(stream.readline, b""):
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    sink.append(text)
                    if log is not None:
                        log.write((text[:400] + "\n").encode())
                        log.flush()
        except (OSError, ValueError):
            pass
    thread = threading.Thread(target=run, daemon=True, name="image-copy-drain")
    thread.start()
    return thread


def _copy_image(entry, image, src_sock, free_gb=None):
    """Copy the image out of the main Docker store into this daemon's own
    store (``docker save | docker load``), with the progress a pull shows.

    Nothing is downloaded: the bytes come from the image the main daemon
    already holds. ``save | load`` does not keep the pinned digest — the copy
    comes back under a *different* image id and with no repo digests — so it is
    proved by content instead: the image config and the diff ID of every layer,
    read from both daemons, must match; then the copy is tagged with a
    launcher-local name derived from the digest.

    A copy that cannot be made (the main store will not export it) or cannot be
    proved stops the launch, and the copy is taken back out. Falling back to a
    download would be a different yes: it is offered in the message, never
    taken."""
    sock = entry["docker_sock"]
    # what the bytes are, from the store that has them — and read *before* a byte
    # is streamed: a copy is proved against this, so an unreadable source means
    # the stream could not be proved and 32 GB of it would be wasted
    source = images.identity(image, src_sock)
    local_tag = images.local_tag(image)
    if not local_tag:
        # a copy keeps no digest, so the tag derived from the pinned digest is
        # the only name it can be run under and the only thing a later launch
        # can check. Without a pinned digest the bytes would be copied and then
        # be absent from the store the run names (that is the download this
        # whole path exists to prevent), so it is refused before it starts.
        raise launch_errors.image_copy_unpinned(image, sock=sock,
                                               model_id=entry.get("model_id") or "",
                                               engine=entry.get("engine") or "")
    if not source:
        raise launch_errors.image_copy_failed(
            image, sock=sock,
            detail=f"`docker image inspect {image}` in your main Docker store did not answer",
            model_id=entry.get("model_id") or "", engine=entry.get("engine") or "")
    size = (source or {}).get("size")
    with LOCK:
        if entry["status"] != "starting":
            return False
        entry["phase"] = "pulling image"
        entry["pull"] = {"image": image, "label": launch_errors.short_image(image),
                         "note": launch_errors.COPY_NOTE, "pct": None, "mode": "copy",
                         "layers_done": 0, "layers_total": 0, "source": src_sock,
                         "detail": "copying from your main Docker store",
                         "started": time.time(), "finished": None,
                         "free_gb": free_gb if free_gb is not None else _docker_free_gb(sock)}
    done = 0
    save = load = None
    src_rc = rc = None
    save_err, load_out = [], []
    broken = False
    with open(entry["log"], "ab") as log:
        log.write((f"Copying engine image {image} from the main Docker store "
                   f"(docker save | docker -H unix://{sock} load): no download.\n").encode())
        log.flush()
        try:
            save = subprocess.Popen(docker_cmd(src_sock) + ["save", image],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    start_new_session=True)
            load = subprocess.Popen(docker_cmd(sock) + ["load"], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError as exc:
            raise _spawn_failure(exc, ["docker"]) from exc
        with LOCK:
            entry["_pull"] = {"proc": load, "src": save}
        readers = [_drain(save.stderr, save_err, log), _drain(load.stdout, load_out, log)]
        try:
            last = 0.0

            def publish(force=False):
                nonlocal last
                now = time.monotonic()
                if not force and now - last < PULL_UPDATE_S:
                    return
                last = now
                pct = round(min(100, done / size * 100)) if size else None
                detail = (f"{launch_errors.human_bytes(done)} of {launch_errors.human_bytes(size)} copied"
                          if size else f"{launch_errors.human_bytes(done)} copied")
                with LOCK:
                    if entry["status"] == "starting":
                        entry["pull"].update(pct=pct, detail=detail)

            # 1 MiB chunks: `save` streams what the source store exports — the
            # compressed blobs on a containerd store, the layer tars on a legacy
            # one — so the percentage counts that stream, not the unpacked bytes
            # the copy is about to write (see `images.disk_cost` for those)
            for chunk in iter(lambda: save.stdout.read1(1 << 20), b""):
                try:
                    load.stdin.write(chunk)
                except (BrokenPipeError, ValueError):
                    # `load` is gone (a full disk is the usual cause): its own
                    # error says why, and it is read below
                    broken = True
                    break
                done += len(chunk)
                publish()
            try:
                load.stdin.close()
            except (BrokenPipeError, OSError):
                broken = True
            if broken:
                # nothing reads save's stream any more: with more than a pipe's
                # worth left it would block on the write forever. load's own
                # words say why it stopped; save has nothing left to add
                try:
                    os.killpg(save.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass  # a stop reaped it already
            src_rc = save.wait()
            rc = load.wait()
            for reader in readers:
                reader.join(10)
            publish(force=True)
        finally:
            for proc in (load, save):
                if proc is not None and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            for stream in (save.stdout if save else None, save.stderr if save else None,
                           load.stdin if load else None, load.stdout if load else None):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
            with LOCK:
                entry.pop("_pull", None)
                if entry.get("pull") and entry["pull"].get("finished") is None:
                    finished = "image copied" if entry["status"] == "starting" else "copy stopped"
                    entry["pull"].update(finished=time.time(), detail=finished)
                if entry["status"] == "starting":
                    entry["phase"] = "starting process"
    with LOCK:
        stopped = entry["status"] != "starting"
    if stopped:
        return False
    # save's own words say whether the main store could not export the image; load
    # only ever saw the short stream that followed, so its "unexpected EOF" is not
    # a network problem and must not be reported as one
    save_text = "\n".join(save_err)
    if src_rc and not broken and save_text.strip() and not BROKEN_PIPE_RE.search(save_text):
        raise launch_errors.image_copy_failed(
            image, sock=sock, detail=_last_line(save_err),
            model_id=entry.get("model_id") or "", engine=entry.get("engine") or "")
    if rc or broken:
        # load's own words, not save's: a full disk makes load exit first and
        # save only reports the broken pipe it caused
        text = "\n".join(load_out[-40:] or save_err[-20:])
        raise launch_errors.classify_docker(text, image=image) or \
            LaunchFailure("docker_error",
                          f"Docker could not load the copied engine image "
                          f"{launch_errors.short_image(image)}.",
                          [f"Run it by hand to see the full error: `docker save {image} | "
                           f"docker -H unix://{sock} load`.", "Check Docker: `docker info`."],
                          image=image, exitcode=rc,
                          log_tail=launch_errors.log_tail(text))
    if src_rc:
        raise launch_errors.image_copy_failed(
            image, sock=sock, detail=_last_line(save_err),
            model_id=entry.get("model_id") or "", engine=entry.get("engine") or "")
    loaded = images.loaded_reference("\n".join(load_out)) or (source or {}).get("id")
    got = images.identity(loaded, sock) if loaded else None
    if not source or not got or got["key"] != source["key"]:
        if loaded:
            images.remove(loaded, sock)
        raise launch_errors.image_copy_failed(
            image, sock=sock, unverified=True,
            detail=(f"the copy has {len((got or {}).get('layers') or [])} layers, the pinned "
                    f"image has {len((source or {}).get('layers') or [])}"
                    if got and source else "the copy could not be read back"),
            model_id=entry.get("model_id") or "", engine=entry.get("engine") or "")
    if not images.tag(loaded, local_tag, sock):
        images.remove(loaded, sock)
        raise launch_errors.image_copy_failed(
            image, sock=sock, unverified=True,
            detail=f"the copy could not be tagged {local_tag}",
            model_id=entry.get("model_id") or "", engine=entry.get("engine") or "")
    # what makes the tag a copy of *this* image for every later launch that finds
    # the main store without it (see `_trusted_copy`)
    record_image_copy(local_tag, got["key"], image, sock)
    entry["_image_local"] = local_tag
    with open(entry["log"], "ab") as log:
        log.write((f"The copy is the same image as {launch_errors.short_image(image)}: "
                   f"{len(got['layers'])} layers with the same diff IDs and the same config"
                   f"; tagged {local_tag} on this daemon (a copy keeps no digest).\n").encode())
    return True


def _last_line(lines):
    """The last non-empty line of a captured stderr, trimmed for a sentence."""
    for line in reversed(list(lines or [])):
        text = str(line).strip()
        if text:
            return text[:200]
    return ""


def _spawn_failure(exc, argv):
    """A LaunchFailure for the OSError Popen raised for ``argv``."""
    if isinstance(exc, FileNotFoundError):
        if argv[0] == "docker":
            return launch_errors.docker_missing()
        return LaunchFailure("file_missing", f"The engine program {argv[0]} was not found.",
                             ["Check the path of the engine binary in the recipe or in "
                              "settings (`llama_bin`), then launch again."])
    if isinstance(exc, PermissionError):
        return LaunchFailure("file_permission", f"The engine program {argv[0]} cannot be run "
                             f"by this user ({exc.strerror}).",
                             ["Check that the file exists and that this user may run it "
                             "(`ls -l`)."])
    return LaunchFailure("start_failed", f"The engine could not be started: {exc.strerror or exc}.")


def _exl3_failure(exc):
    text = str(exc)
    low = text.lower()
    if "password is required" in low or "a terminal is required" in low or "sudo" in low:
        return LaunchFailure(
            "sudo_required",
            "EXL3 starts its own Docker daemon with sudo, and sudo would not run without a "
            "password.",
            ["Let this user run the EXL3 daemon commands without a password (the README section "
             "on the EXL3 XPU engine says which), or launch another engine.",
             "Try it: `sudo -n true`."])
    return LaunchFailure(
        "exl3_stack", text,
        ["Read the daemon's own log: `exl3-stack.log` in the launcher logs folder.",
         "Its state was left unchanged; nothing was removed."])


def _text(value):
    return value if isinstance(value, str) else ""


def _local_copy(built, sock):
    """The launcher-local tag of a copy that is still provably the pinned image
    on this daemon, or None (see :func:`_trusted_copy`).

    A copy keeps no digest, so the digest-pinned reference is absent from the
    store that holds it; the tag derived from the digest is what names those
    bytes there (see ``images.local_tag``)."""
    if built.get("image_hint"):      # built on this computer (Strata): never a copy
        return None
    if not sock:                    # a copy only ever lands on a second daemon
        return None
    return _trusted_copy(built, sock)


def _image_copies():
    """The copies this launcher made and proved: tag -> {key, image, socket, at}."""
    try:
        raw = json.loads(IMAGE_COPY_PATH.read_text())
    except (OSError, ValueError):
        return {}
    rows = {}
    if isinstance(raw, dict):
        for tag, row in raw.items():
            if isinstance(row, dict) and isinstance(row.get("key"), str):
                rows[str(tag)] = row
    return rows


def record_image_copy(tag, identity_key, image, sock=""):
    """Remember that this launcher made ``tag`` from ``image`` and proved it.

    The proof cannot be repeated on demand: once the main Docker store no longer
    holds the pinned image (removed, pruned, rebuilt), the copy's own content is
    the only thing left, and this record is what says which content that tag was
    proved to be. Nothing here trusts the record alone — the tag's content must
    still hash to it (see :func:`_trusted_copy`)."""
    if not tag or not identity_key:
        return
    with STATE_LOCK:
        rows = _image_copies()
        rows[tag] = {"key": identity_key, "image": str(image), "socket": sock,
                     "at": round(time.time(), 3)}
        try:
            paths.atomic_write(IMAGE_COPY_PATH, json.dumps(rows, indent=1, sort_keys=True))
        except OSError as exc:      # never lose a proven copy over its record
            print(f"image copy record not saved: {exc}")


def _trusted_copy(built, sock):
    """The local tag on ``sock`` that holds the pinned image's bytes, or None.

    `docker save | docker load` keeps no digest, so a copy is named by a tag
    derived from the digest — and a name proves nothing: `docker tag anything
    b70-local/<repo>:<digest prefix>` creates one, and a launch that trusted the
    name would run layers nobody checked. So the tag's content (the diff ID of
    every layer and the image config, see ``images.identity``) is compared with:

    * the pinned image in the main Docker store, when that store still has it —
      the bytes on this computer, which is the strongest comparison there is;
    * the identity this launcher recorded when it made the copy, when the main
      store no longer has the pinned image.

    A tag that matches neither is not run: the launch asks for the image again
    instead of running bytes that were never proved."""
    image = built.get("effective_binary") or ""
    tag = images.local_tag(image)
    if not tag or not images.has_image(tag, sock):
        return None
    got = images.identity(tag, sock)
    if not got:
        return None
    source = images.identity(image)          # the main Docker store, when it has it
    if source:
        return tag if got["key"] == source["key"] else None
    row = _image_copies().get(tag) or {}
    if row.get("image") == image and row.get("key") == got["key"]:
        return tag
    return None


def image_present(built, sock=None):
    """True when the build's engine image is usable on that daemon: the pinned
    reference itself, or the launcher-local tag of a verified copy (see
    :func:`_local_copy`). Raises the Docker failure when Docker itself cannot
    answer."""
    image = built.get("effective_binary")
    sock = built.get("docker_sock", "") if sock is None else sock
    try:
        found = subprocess.run(docker_cmd(sock) + ["image", "inspect", "--format", "{{.Id}}", image],
                               capture_output=True, text=True, timeout=15)
    except FileNotFoundError as exc:
        raise launch_errors.docker_missing() from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaunchFailure(
            "docker_error", f"Docker did not answer when asked about "
                          f"{launch_errors.short_image(image)}.",
            ["Check Docker: `docker info`."],
            image=image) from exc
    if found.returncode == 0:
        return True
    stderr = _text(found.stderr)
    if "No such image" not in stderr and "not found" not in stderr.lower() \
            and "reference does not exist" not in stderr:
        # not a missing image: unreachable daemon, no permission, bad reference …
        docker = launch_errors.classify_docker(stderr, image=image)
        if docker is not None:
            raise docker
    local = _local_copy(built, sock)
    if local:
        built["_image_local"] = local
        return True
    return False


def _localize_image(entry, built):
    """Point the launch at the launcher-local tag of a verified copy when the
    pinned reference itself is not on this daemon.

    ``docker run repo:tag@sha256:…`` against a store that only holds the copy
    finds nothing and pulls the image — an unconsented download of up to 32 GB,
    on every launch. The tag is derived from the pinned digest and its content
    was proved when it was made, so it names the same bytes."""
    image = built.get("effective_binary") or ""
    tag = built.pop("_image_local", "") or entry.get("_image_local") or ""
    if not image or not tag:
        return image
    built["tokens"] = [tag if token == image else token for token in built.get("tokens") or []]
    built["cmd"] = common.pretty(built["tokens"])
    entry["_image_local"] = tag
    with open(entry["log"], "ab") as log:
        log.write((f"The pinned reference is not in this daemon's store; launching the verified "
                   f"copy under its local tag {tag} (same layers and config).\n").encode())
    return tag


def _require_pinned(image, sock, copy_from, model_id="", engine="", path=None):
    """A copy is only possible for an image that pins its digest.

    `docker save | docker load` keeps no digest, so the copy is named by a tag
    derived from the pinned digest (``images.local_tag``); without one there is
    no name to give it and no digest to prove it against. Refused *before* the
    question, so nobody is asked to agree to a copy that cannot be made."""
    if copy_from is None or images.local_tag(image):
        return
    raise launch_errors.image_copy_unpinned(image, sock=sock, model_id=model_id,
                                           engine=engine, path=path)


def image_gate(built, model_id="", engine="", path=None):
    """The consent question for an image that is not on this computer, with
    the numbers a yes commits to — the same body the launch itself raises.

    Used before the launch when the target daemon answers (see
    ``http_api._launch``) so a container launch asks its question up front; an
    isolated daemon that is not up yet answers it from the launch instead."""
    image = built.get("effective_binary")
    sock = built.get("docker_sock") or ""
    copy = images.copy_source(image, sock)
    copy_from = copy["socket"] if copy else None
    _require_pinned(image, sock, copy_from, model_id, engine, path)
    facts = image_facts(image, sock, copy)
    label = (f"the isolated daemon's own image store ({facts.get('store')})"
             if copy_from is not None and (facts or {}).get("store") else "")
    return launch_errors.image_not_pulled(image, model_id, engine, path=path, facts=facts,
                                         target_sock=sock, store_label=label)


def _ensure_image(entry, built):
    """The engine image is local, or copied from the main Docker store, or
    pulled now with visible progress — only when the user asked for it
    (``cfg['pull']``). An image built on this computer (Strata: ``image_hint``)
    is never pulled: refused with its hint.

    An isolated daemon (EXL3) has a store of its own, so an image the main
    Docker store already holds is invisible to it: that case says so and
    copies instead of claiming the image is not on this computer."""
    image = built.get("effective_binary")
    sock = entry["docker_sock"]
    if not image or image_present(built, sock):
        return
    if built.get("image_hint"):
        # built here, never pulled (Strata): refuse with the build hint
        raise LaunchFailure(
            "image_missing",
            f"Engine image is not on this machine: {image}. {built['image_hint']}",
            [built["image_hint"]], image=image)
    cfg = entry.get("cfg") or {}
    model_id, engine = entry.get("model_id") or "", entry.get("engine") or ""
    copy = images.copy_source(image, sock)
    copy_from = copy["socket"] if copy else None
    _require_pinned(image, sock, copy_from, model_id, engine, cfg.get("custom_path"))
    facts = image_facts(image, sock, copy)
    if not cfg.get("pull"):
        raise image_gate(built, model_id, engine, path=cfg.get("custom_path"))
    if facts and facts.get("known") and not facts.get("ok") and not cfg.get("pull_anyway"):
        # never fill the disk other containers live on without saying so first
        raise launch_errors.disk_low(image, facts, model_id=model_id, engine=engine,
                                     path=cfg.get("custom_path"), target_sock=sock)
    if copy_from is not None:
        _copy_image(entry, image, copy_from, free_gb=_free_gb(facts))
    else:
        _pull_image(entry, image, facts=facts)


def _start(entry, built):
    try:
        with LOCK:
            if entry["status"] != "starting":
                return
            with open(entry["log"], "ab") as log:
                log.write((built["cmd"] + "\n").encode())
        if built["kind"] == "exl3":
            from .exl3_stack import ensure_exl3_stack
            entry["phase"] = "starting EXL3 Docker daemon"
            try:
                ensure_exl3_stack(entry["docker_sock"])
            except LaunchFailure:
                raise
            except Exception as exc:
                raise _exl3_failure(exc) from exc
        if not built.get("native"):
            _ensure_image(entry, built)
            if entry["status"] != "starting":
                with open(entry["log"], "ab") as log:
                    log.write(b"Launch stopped before the engine started.\n")
                return
            _localize_image(entry, built)
        env = dict(os.environ)
        env.update(built.get("env") or {})
        with LOCK:
            if entry["status"] != "starting":
                return
            entry["engine_started_at"] = time.time()
            with open(entry["log"], "ab") as log:
                try:
                    entry["proc"] = subprocess.Popen(built["tokens"], env=env, stdout=log,
                                                      stderr=subprocess.STDOUT, cwd=paths.HERE,
                                                      start_new_session=True)
                except OSError as exc:
                    raise _spawn_failure(exc, built["tokens"]) from exc
            entry["pid"] = entry["proc"].pid
            entry["phase"] = "loading weights"
        hardware.invalidate_clients()
        persist_state()
    except LaunchFailure as failure:
        _mark_failed(entry, failure)
    except Exception as exc:  # noqa: BLE001 — every failure ends as one plain message
        _mark_failed(entry, LaunchFailure("start_failed", str(exc)))


def _public(entry):
    out = {k: v for k, v in entry.items()
           if k not in ("proc", "log_proc", "cfg") and not k.startswith(("_", "sess_"))}
    # explicit readiness: the endpoint answered /v1/models with model ids.
    # App-open success is tracked separately (client_open), never by "ready".
    out["ready"] = out.get("status") == "running"
    if out.get("status") in ("stopping", "stop_failed"):
        # still reserves its port and cards: say how to clear it
        out["clear_cmd"] = f"b70 stop {out.get('id')}"
    out["load_expected_s"] = expected_load_s(entry)
    out["load_last_s"] = last_load_s(entry)
    out["first_load_note"] = launch_errors.first_load_note(entry.get("kind"))
    if out.get("status") == "starting":
        out["phase"] = "pulling image" if entry.get("pull") and not entry["pull"].get("finished") \
            else out.get("phase")
        slow = launch_errors.slow_load(entry)
        if slow:
            out["slow_load"] = slow.as_dict()
    return out


def servers_snapshot():
    with LOCK:
        entries = list(RUNNING.values())
        for p in TRANSIENT_PROCS[:]:
            if p.poll() is not None:
                TRANSIENT_PROCS.remove(p)
    # one `docker inspect` per socket covers the live engines and the stuck
    # ones, all sockets at once and with one short bound: no answer is
    # "unknown", which keeps a live engine live and a stuck one blocking
    groups = {}
    for e in entries:
        if e.get("status") in HOLDING_STATES and e.get("cname") and not e.get("native"):
            groups.setdefault(e.get("docker_sock", ""), []).append(e["cname"])
    answers, lock = {}, threading.Lock()

    def ask(sock, names):
        got = docker_containers_status(names, sock, STALE_CHECK_S)
        with lock:
            answers[sock] = got

    askers = [threading.Thread(target=ask, args=item, daemon=True) for item in groups.items()]
    for t in askers:
        t.start()
    for t in askers:
        t.join(STALE_CHECK_S + 1)
    with lock:  # a late answer lands in `answers` only, never in what this snapshot decides on
        statuses = {sock: answers.get(sock) for sock in groups}
    reconcile_stale_stops(statuses, entries)
    changed = False
    for e in entries:
        if e.get("status") not in LIVE_STATES:
            continue
        proc = e.get("proc")
        rc = proc.poll() if proc else None
        if e.get("native") and not proc:
            # Before Popen there is no pid yet: a "starting" entry is mid-launch
            # (env setup, spawn) and must not be reaped as "process exited" —
            # that flip both fakes a failure and re-opens the duplicate-start
            # window (a second launch would see status "exited" and proceed).
            alive = _pid_alive(e["pid"]) if e.get("pid") else e.get("status") == "starting"
        else:
            alive = rc is None
        if not e.get("native"):
            st = statuses.get(e.get("docker_sock", ""))
            container = st.get(e.get("cname")) if st is not None else None
            if container and container.get("status") == "created":
                # created but not started yet (Running false, ExitCode 0 for a
                # second or more with a big image): the attached `docker run`
                # client decides, as before the container existed
                pass
            elif container:
                alive, rc = container["running"], container["exitcode"]
            elif e.get("adopted") and st is not None:
                alive, rc = False, None
        if not alive:
            explain = False
            with LOCK:
                if e["status"] in LIVE_STATES:
                    e.update(status="exited", exitcode=rc, phase="process exited")
                    changed = True
                    explain = not e.get("error_code")
            if explain:
                # why it stopped: exit status + the last lines of its log
                classify_stopped(e, rc)
                changed = True
            from .telemetry import record_usage
            record_usage(e, "exited")
            continue
        try:
            names = engine_models(e["port"], .5)
            ready = bool(names)
        except Exception:
            ready = False
        test = sync = False
        with LOCK:
            if e["status"] not in LIVE_STATES:
                continue
            if ready:
                e["status"] = "running"
                e["served_name"] = names[0]
                e["phase"] = "ready"
                if e.get("ready_at") is None:
                    e["ready_at"] = time.time()
                    # a download or a copy is not loading: measure the engine
                    started = e.get("engine_started_at") or e.get("launch_ts", e["ready_at"])
                    e["load_s"] = round(e["ready_at"] - started, 1)
                    changed = True
                    sync = True
                if e["test"].get("state") == "pending" and not e.get("cfg", {}).get("no_test"):
                    e["test"] = {"state": "running"}
                    test = True
            else:
                e["status"] = "starting"
                from .telemetry import _log_phase
                e["phase"] = _log_phase(e.get("log", "")) or e.get("phase", "loading weights")
        if sync:
            record_load(e)
            from .harness import sync_harness_configs
            sync_harness_configs(e["port"], e["served_name"], e.get("model_id"), e.get("engine"), e.get("ctx") or 32768, entry=e)
        if test:
            threading.Thread(target=_auto_test, args=(e,), daemon=True).start()
        if ready and time.time() - e.get("_metrics_ts", 0) > 3:
            from .telemetry import _account_engine
            _account_engine(e["id"], e, time.time())
        if ready and e.get("kind") == "xeserve" and time.time() - e.get("_probe_ts", 0) > 15:
            # what this xe-serve build serves (/health) and which protocols it
            # advertises (/v1/capabilities); asked outside the lock, and a build
            # without the capabilities route answers an unknown document
            from .xeserve_api import probe
            health, caps = probe(e["port"])
            with LOCK:
                if RUNNING.get(e["id"]) is e:
                    e["health"], e["capabilities"] = health, caps
                    e["_probe_ts"] = time.time()
    if changed:
        persist_state()
    with LOCK:
        return [_public(e) for e in RUNNING.values() if e["status"] != "stopped"]


def test_prompt(cfg):
    import re
    with LOCK:
        entry = RUNNING.get(cfg.get("id", ""))
        if not entry and cfg.get("port") is not None:
            # a bare port (CLI `b70 ask`, POST /api/test_prompt {"port": …})
            # still resolves to this launcher's server when one owns the port
            try:
                entry = entry_for_port(parse_port(cfg.get("port")))
            except ValueError:
                entry = None
    if entry and entry.get("status") != "running":
        # honest gating: never dial an endpoint that has not answered
        # /v1/models yet (or whose process already died)
        return {"ok": False, "answer": "", "reasoning": "", "finish_reason": "",
                "http_status": None, "elapsed_s": 0, "tok_s": None, "id": entry.get("id"),
                "error": f"Server {entry.get('id')} is {_state_words(entry)}; "
                         "the endpoint is not ready yet."}
    port = parse_port(entry["port"] if entry else cfg.get("port", 8000))
    out = {"ok": False, "answer": "", "reasoning": "", "finish_reason": "", "http_status": None,
           "elapsed_s": 0, "tok_s": None, "error": ""}
    start = time.monotonic()
    try:
        names = engine_models(port, 2)
        model = cfg.get("model") or (names[0] if names else "")
        if not model:
            raise ValueError("Engine returned no model identifiers.")
        body = {"model": model, "messages": [{"role": "user", "content": cfg.get("prompt") or "Reply with exactly B70-OK."}],
                "max_tokens": int(cfg.get("max_tokens", 512)), "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            obj = json.loads(response.read(8 << 20))
            out["http_status"] = response.status
        choices = obj.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        # thinking markup in `content` means the engine has no reasoning parser:
        # every client gets the reasoning as if it were the answer. A warning, not
        # a failed check: the engine does answer, and engines nobody has checked
        # live (OVMS, llama.cpp, EXL3 thinking models) must not start failing
        # their launch because of it.
        leaked = bool(re.search(r"</?think", content))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        for match in re.finditer(r"<think>(.*?)</think>", content, re.S):
            reasoning += match.group(1)
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        if "<think>" in content:
            answer, pending = content.split("<think>", 1)
            content, reasoning = answer, reasoning + pending
        out.update(answer=content.strip(), reasoning=reasoning.strip(), finish_reason=choice.get("finish_reason"),
                   model=model, tokens=int((obj.get("usage") or {}).get("completion_tokens") or 0))
        out["ok"] = bool(out["answer"])
        if leaked:
            out["warning"] = ("The engine returns its reasoning inside the answer, so agents get "
                              "it as text. The recipe needs a reasoning parser.")
        if not out["ok"]:
            out["error"] = "Engine returned reasoning without an answer." if reasoning else "Engine returned no answer text."
    except urllib.error.HTTPError as exc:
        out.update(http_status=exc.code, error=f"Engine on :{port} answered HTTP {exc.code}: {exc.read(2048).decode('utf-8', 'replace')}")
        exc.close()
    except Exception as exc:
        out["error"] = f"Test on :{port} failed: {exc}"
    out["elapsed_s"] = round(time.monotonic() - start, 3)
    if out.get("tokens") and out["elapsed_s"] > 0:
        out["tok_s"] = round(out["tokens"] / out["elapsed_s"], 2)
    return out


def _auto_test(entry):
    result = test_prompt({"id": entry["id"]})
    with LOCK:
        if RUNNING.get(entry["id"]) is entry:
            entry["test"] = dict(result, state="passed" if result["ok"] else "failed")
    persist_state()


def read_logs(rid, offset=None):
    with LOCK:
        entry = RUNNING.get(rid)
    if not entry:
        raise ValueError("no such server")
    try:
        with open(entry["log"], "rb") as stream:
            stream.seek(0, 2)
            end = stream.tell()
            start = max(0, end - 65536) if offset is None else min(max(0, int(offset)), end)
            stream.seek(start)
            data = stream.read(65536)
            pos = stream.tell()
        lines = data.decode("utf-8", "replace").splitlines()
        return {"id": rid, "offset": pos, "lines": lines[-200:] if offset is None else lines, "eof": pos >= end}
    except FileNotFoundError:
        return {"id": rid, "offset": 0, "lines": [], "eof": True}


def stop_foreign(rid):
    """Stop an active external GPU container or host GPU process discovered by preflight."""
    q = str(rid or "").strip()
    if not q:
        return False
    hardware.invalidate_clients()
    pf = preflight()
    foreign = pf.get("foreign") or []
    q_pid = q[4:] if q.startswith("pid:") else q
    target = next((f for f in foreign
                   if f.get("id") == q or f.get("cname") == q
                   or (q_pid.isdigit() and f.get("pid") == int(q_pid))), None)
    if not target:
        return False
    try:
        if target.get("kind") == "container" and target.get("cname"):
            gone = ("No such container", "No such object", "is already in progress")
            for action in (["stop", "--time", "5", target["cname"]], ["rm", target["cname"]]):
                result = subprocess.run(docker_cmd(target.get("docker_sock", "")) + action,
                                        capture_output=True, text=True, timeout=15)
                if result.returncode and not any(s in result.stderr for s in gone):
                    raise RuntimeError(result.stderr.strip() or "Docker refused to stop container.")
        elif target.get("kind") == "process" and _pid_alive(target.get("pid")):
            pid = int(target["pid"])
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 5
            while _pid_alive(pid) and time.monotonic() < deadline:
                time.sleep(.1)
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
        hardware.invalidate_clients()
        hardware.PREFLIGHT_CACHE["ts"] = 0
        hardware.VRAM_CACHE.clear()
        return True
    except Exception as exc:
        raise ValueError(f"Stop failed: {exc}") from exc


def _gpu_render_names(gpu_idx):
    """Render node basename of a preflight device index; ValueError on a bad index."""
    devs = (hardware.hardware_preflight() or {}).get("devices") or []
    if isinstance(gpu_idx, bool) or not isinstance(gpu_idx, int) or not 0 <= gpu_idx < len(devs):
        raise ValueError(f'"gpu" must be a device index (this machine exposes {len(devs)} GPU(s)).')
    return {Path(devs[gpu_idx].get("render") or "").name}


def _resolve_container(name):
    """``(docker_sock, 64-hex id)`` of a container visible on a recipe socket."""
    if not shutil.which("docker"):
        return None
    for sock in hardware.recipe_sockets():
        try:
            res = subprocess.run(docker_cmd(sock) + ["inspect", "--format", "{{.Id}}", name],
                                 capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            continue
        cid = res.stdout.strip()
        if res.returncode == 0 and len(cid) == 64:
            return sock, cid
    return None


def stop_gpu_client(cfg):
    """Stop one detected foreign GPU client: {"pid": n} or {"container": name}.

    Returns (response, http_status). Refuses anything gpu_clients() does not
    currently see on a card, desktop/compositor processes, PIDs owned by
    another user, and launcher-owned servers (those belong to /api/stop).
    Processes get SIGTERM only — never an immediate SIGKILL; containers get
    `docker stop -t 10` on the socket that manages them."""
    pid_req, cname_req = cfg.get("pid"), cfg.get("container")
    if (pid_req is None) == (not cname_req):
        raise ValueError('Send exactly one of "pid" or "container".')
    if pid_req is not None and (isinstance(pid_req, bool)
                                or not isinstance(pid_req, int) or pid_req <= 0):
        raise ValueError('"pid" must be a positive integer.')
    if cname_req is not None and not (
            isinstance(cname_req, str)
            and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", cname_req.strip())):
        raise ValueError('"container" must be a container name or id.')
    gpu_idx = cfg.get("gpu")
    renders = _gpu_render_names(gpu_idx) if gpu_idx is not None else None
    hardware.invalidate_clients()
    clients = hardware.gpu_clients()
    on_gpu = [p for p in clients if renders is None or p.get("render") in renders]
    with LOCK:
        owned_cnames = {e.get("cname") for e in RUNNING.values() if e.get("status") in LIVE_STATES}
        owned_pids = {e.get("pid") for e in RUNNING.values()
                      if e.get("status") in LIVE_STATES and e.get("pid")}

    if pid_req is not None:
        rows = [p for p in on_gpu if p["pid"] == pid_req]
        where = f" on GPU {gpu_idx}" if gpu_idx is not None else ""
        if not rows:
            return ({"ok": False, "refused": True,
                     "error": f"PID {pid_req} is not a detected GPU client{where} — "
                              "only clients gpu_clients() can see may be stopped."}, 404)
        if any(hardware.owned_by(p, owned_pids) for p in rows):
            return ({"ok": False, "refused": True,
                     "error": f"PID {pid_req} is a launcher-managed server — use /api/stop."}, 409)
        exe = rows[0].get("name") or rows[0].get("exe") or "?"
        if any(p.get("desktop") for p in rows) or hardware.DESKTOP_EXE_RE.match(exe):
            return ({"ok": False, "refused": True,
                     "error": f"{exe} (PID {pid_req}) is a desktop/compositor client — "
                              "stopping it would take the desktop session down."}, 403)
        try:
            uid = os.stat(f"/proc/{pid_req}").st_uid
        except OSError:
            return ({"ok": False, "refused": True,
                     "error": f"cannot verify the owner of PID {pid_req} — refusing to signal it."}, 403)
        if uid != os.getuid():
            cid = next((p.get("container") for p in rows if p.get("container")), "")
            hint = (f" It lives in container {cid[:12]} — stop that container instead."
                    if cid else "")
            return ({"ok": False, "refused": True,
                     "error": f"PID {pid_req} ({exe}) is owned by uid {uid}, not you.{hint}"}, 403)
        if not _pid_alive(pid_req):
            return ({"ok": True, "kind": "process", "pid": pid_req,
                     "note": "process already exited"}, 200)
        os.kill(pid_req, signal.SIGTERM)
        hardware.invalidate_clients()
        return ({"ok": True, "kind": "process", "pid": pid_req, "name": exe,
                 "signal": "SIGTERM",
                 "gpus": [i for i, d in enumerate(
                     (hardware.hardware_preflight() or {}).get("devices") or [])
                     if Path(d.get("render") or "").name in {p.get("render") for p in rows}]}, 200)

    cname_req = cname_req.strip()
    if cname_req in owned_cnames:
        return ({"ok": False, "refused": True,
                 "error": f"{cname_req} is a launcher-managed server — use /api/stop."}, 409)
    found = _resolve_container(cname_req)
    if not found:
        return ({"ok": False, "refused": True,
                 "error": f"no such container on the managed Docker sockets: {cname_req}."}, 404)
    sock, cid = found
    rows = [p for p in on_gpu if p.get("container") == cid]
    if not rows:
        return ({"ok": False, "refused": True,
                 "error": f"container {cname_req} is not a detected GPU client — "
                          "only workloads gpu_clients() can see on a card may be stopped."}, 404)
    res = subprocess.run(docker_cmd(sock) + ["stop", "-t", "10", cname_req],
                         capture_output=True, text=True, timeout=20)
    if res.returncode and "No such container" not in res.stderr:
        raise ValueError(f"Stop failed: {res.stderr.strip() or 'Docker refused to stop the container.'}")
    hardware.invalidate_clients()
    return ({"ok": True, "kind": "container", "container": cname_req,
             "cid": cid[:12], "pids": sorted({p["pid"] for p in rows})}, 200)


def _container_running(cname, sock=""):
    """True if the container runs, False if it is gone or not running, None
    when Docker cannot say."""
    states = docker_containers_status([cname], sock)
    if states is None:
        return None
    return bool((states.get(cname) or {}).get("running"))


def _container_gone_within(cname, sock=""):
    """Poll up to STOP_RECHECK_S for the container to stop running. Returns
    its last state: False (gone), True (still runs) or None (Docker silent)."""
    deadline = time.monotonic() + STOP_RECHECK_S
    while True:
        running = _container_running(cname, sock)
        if running is not True or time.monotonic() >= deadline:
            return running
        time.sleep(min(.5, max(deadline - time.monotonic(), .05)))


def _entry_running(e, statuses=None):
    """Does the container or process behind a tracked entry still run?
    True / False, or None when that cannot be told. ``statuses`` is a batched
    inspect result ({socket: states or None}); without it Docker is asked."""
    if e.get("cname") and not e.get("native"):
        sock = e.get("docker_sock", "")
        if statuses is None:
            return _container_running(e["cname"], sock)
        states = statuses.get(sock)
        if states is None:
            return None
        return bool((states.get(e["cname"]) or {}).get("running"))
    proc = e.get("proc")
    if proc is not None:
        return proc.poll() is None
    # no container, no handle, no pid: nothing to look at, so nothing is proven gone
    return _pid_alive(e["pid"]) if e.get("pid") else None


def _state_words(entry):
    """'starting (loading weights)'; the phase is left out when it only repeats
    the status or is stale (a stopped entry keeps no 'ready' phase)."""
    status, phase = entry.get("status"), entry.get("phase")
    if status in ("stopped", "stopping", "stop_failed", "exited") or not phase or phase == status:
        return str(status)
    return f"{status} ({phase})"


def _mark_stopped(e, why):
    """stopped, once: the stop thread and the reconciler may both get here."""
    with LOCK:
        if e.get("status") == "stopped":
            return False
        e.update(status="stopped", phase="stopped", ended=time.strftime("%Y-%m-%d %H:%M:%S"))
        e.pop("error", None)
    hardware.invalidate_clients()
    from .telemetry import record_usage
    record_usage(e, why)
    return True


def reconcile_stale_stops(statuses=None, entries=None):
    """Mark stopping / stop_failed entries whose container or process is gone
    as stopped. Such an entry holds no port and no card; leaving it tracked
    refuses launches for a reason that no longer exists. An unanswered Docker
    proves nothing: the entry keeps blocking.

    One `docker inspect` per socket, bound by STALE_CHECK_S. ``statuses`` is
    the batched result a caller already has (servers_snapshot) and ``entries``
    the entries that result was asked about: one that appeared since was not
    asked, so its absence from the answer says nothing."""
    with LOCK:
        stuck = [e for e in (RUNNING.values() if entries is None else entries)
                 if e.get("status") in ("stopping", "stop_failed")]
    if statuses is None:
        groups = {}
        for e in stuck:
            if e.get("cname") and not e.get("native"):
                groups.setdefault(e.get("docker_sock", ""), []).append(e["cname"])
        statuses = {sock: docker_containers_status(names, sock, STALE_CHECK_S)
                    for sock, names in groups.items()}
    changed = False
    for e in stuck:
        if _entry_running(e, statuses) is False:
            changed = _mark_stopped(e, "stopped (found gone)") or changed
    if changed:
        persist_state()


def _stop_container(e):
    cname, sock = e["cname"], e.get("docker_sock", "")
    gone = ("No such container", "No such object", "is already in progress")
    for action in (["stop", "--time", "5", cname], ["rm", cname]):
        error = ""
        try:
            result = subprocess.run(docker_cmd(sock) + action, capture_output=True, text=True,
                                    timeout=DOCKER_STOP_S)
            # --rm containers remove themselves right after `stop`
            if result.returncode and not any(s in result.stderr for s in gone):
                error = result.stderr.strip() or "Docker refused to stop the container."
        except subprocess.TimeoutExpired:
            error = f"`docker {action[0]}` did not finish within {DOCKER_STOP_S} s."
        except OSError as exc:
            error = str(exc)
        if error:
            # the command's verdict is not the container's: only a container
            # that still runs (or whose state Docker cannot report) is a failure
            running = _container_gone_within(cname, sock)
            if running is not False:
                raise RuntimeError(error + (" The container is still running." if running else
                                            " Docker did not say whether it still runs."))


def _drain_group(pgid):
    """Return once the engine's process group is empty. The recorded pid leads
    its group, and a child (``VLLM::EngineCore``) can outlive it still holding
    the card; SIGKILL for one that ignores the SIGTERM the group got."""
    deadline = time.monotonic() + STOP_GROUP_S
    try:
        while time.monotonic() < deadline:
            os.killpg(pgid, 0)
            time.sleep(.1)
        os.killpg(pgid, signal.SIGKILL)
    except OSError:   # ProcessLookupError: the group is gone
        pass


def stop_server(rid):
    with LOCK:
        e = RUNNING.get(rid)
        if e:
            if e["status"] == "stopped":
                return True
            e.update(status="stopping", phase="stopping")
    if not e:
        return stop_foreign(rid)
    try:
        pull = (e.get("_pull") or {})
        for key in ("proc", "src"):
            proc = pull.get(key)
            if proc is not None and proc.poll() is None:
                # an image download (or the save side of a copy) still running:
                # the client owns it, killing it cancels
                os.killpg(proc.pid, signal.SIGKILL)
        if e.get("cname") and not e.get("native"):
            _stop_container(e)
        proc = e.get("proc")
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            _drain_group(proc.pid)
        elif proc and not os.path.exists(f"/proc/{proc.pid}"):
            # the leader died on its own (crash, OOM) and a child of it may still
            # hold the card. Its number cannot lead anyone else's group while
            # that child is in it (the kernel keeps a pid in use as a pgid); a
            # live /proc/<pid> would be a new process that took the number, so
            # the group is signalled only while its leader slot is empty
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            _drain_group(proc.pid)
        elif not proc and e.get("native") and _pid_alive(e.get("pid")):
            # adopted after a restart (no Popen): the pid was re-verified then.
            # An entry that has a Popen whose leader is gone never lands here:
            # its number may belong to someone else by now
            os.kill(int(e["pid"]), signal.SIGTERM)
            deadline = time.monotonic() + 5
            while _pid_alive(e["pid"]) and time.monotonic() < deadline:
                time.sleep(.1)
            if _pid_alive(e["pid"]):
                os.kill(int(e["pid"]), signal.SIGKILL)
    except Exception as exc:
        if _entry_running(e) is not False:
            with LOCK:
                e.update(status="stop_failed", phase="stop failed", error=str(exc))
            persist_state()
            raise ValueError(f"Stop failed: {exc}") from exc
        # whatever failed on the way, nothing runs any more: it is stopped
    _mark_stopped(e, "stopped by user")
    persist_state()
    return True


def _adopted_state(saved):
    """State of an entry taken over after a restart. One that was stopping or
    could not stop still holds its port and cards: it comes back as
    stop_failed (nothing is stopping it now), never as a launch that is
    still loading."""
    if (saved or {}).get("status") in ("stopping", "stop_failed"):
        return {"status": "stop_failed", "phase": "stop failed"}
    return {"status": "starting"}


def adopt_containers():
    try:
        saved = json.loads(paths.STATE_PATH.read_text())
    except (OSError, ValueError):
        saved = {}
    for sock in hardware.recipe_sockets():
        try:
            res = subprocess.run(docker_cmd(sock) + ["ps", "--filter", "label=b70.launcher.rid", "--format", "{{.Names}}"],
                                 capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if res.returncode:
            continue
        states = docker_containers_status(res.stdout.split(), sock) or {}
        for cname, state in states.items():
            obj = state["object"]
            labels = obj.get("Config", {}).get("Labels") or {}
            rid = labels.get("b70.launcher.rid")
            try:
                port = int(labels["b70.launcher.port"])
                if not rid or not 1 <= port <= 65535:
                    continue
            except (ValueError, KeyError):
                continue
            entry = dict(saved.get(rid) or {})
            entry.update(id=rid, cname=cname, docker_sock=sock, port=port,
                         endpoint=f"http://127.0.0.1:{port}/v1", native=False, proc=None,
                         adopted=True, **_adopted_state(saved.get(rid)))
            entry.setdefault("model_id", labels.get("b70.launcher.model", ""))
            entry.setdefault("engine", labels.get("b70.launcher.engine", ""))
            entry.setdefault("model", entry["model_id"])
            entry.setdefault("model_name", entry["model"])
            entry.setdefault("served_name", entry["model"])
            entry.setdefault("gpus", [])
            entry.setdefault("test", {"state": "pending"})
            entry.setdefault("log", str(paths.LOGDIR / f"{rid}-adopted.log"))
            with LOCK:
                if rid not in RUNNING:
                    RUNNING[rid] = entry
            with open(entry["log"], "ab") as log:
                entry["log_proc"] = subprocess.Popen(docker_cmd(sock) + ["logs", "--follow", "--since", str(int(time.time())), cname],
                                                    stdout=log, stderr=subprocess.STDOUT)
    for rid, old in saved.items():
        if old.get("native") and _pid_alive(old.get("pid")):
            try:
                cmd = Path(f"/proc/{int(old['pid'])}/cmdline").read_bytes().replace(b"\0", b" ").decode()
                if "llama-server" not in cmd or str(old.get("port")) not in cmd:
                    continue
            except OSError:
                continue
            old.update(proc=None, adopted=True, **_adopted_state(old))
            old.setdefault("test", {"state": "pending"})
            with LOCK:
                RUNNING.setdefault(rid, old)
    persist_state()


def graceful_shutdown(stop_engines=False):
    with LOCK:
        if SHUTDOWN["started"]:
            return
        SHUTDOWN["started"] = True
    from . import downloads
    downloads.cancel_all()
    if stop_engines:
        for rid in list(RUNNING):
            try:
                stop_server(rid)
            except ValueError:
                pass
    persist_state()
    STOP_EVT.set()
    if SERVER:
        SERVER.shutdown()


def monitor():
    while not STOP_EVT.wait(2.5):
        servers_snapshot()
