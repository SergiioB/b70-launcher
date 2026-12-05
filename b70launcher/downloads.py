"""Hugging Face downloads: plan → confirm → transfer → cancel.

A download never starts without a confirmed plan, and the plan is computed on
the DESTINATION filesystem: size_bytes from the HF API listing, free_bytes
from the dir the files will land in. An unknown remote size is never treated
as space-safe (a listing that fails to report sizes rejects the confirm).

Recipes may declare a draft sidecar (``draft.download``) — it is fetched into
the same models_dir in the same transfer (recipe-audit #8).

Bytes already on disk (complete files of the listed size and ``.part``
partials) are resumed, not re-fetched: the plan reports them as
``partial_bytes`` and only ``remaining_bytes`` must fit on the destination.
Live ``speed`` is a sliding-window wall-clock average across all files.

A Hugging Face token (HF_TOKEN, HUGGING_FACE_HUB_TOKEN, $HF_HOME/token or the
huggingface cache token file) is read, never written, and sent only to the HF
origin — redirects to CDN / Xet hosts drop it. Gated repositories without a
token are refused at plan time; a 401/403 mid-transfer stops at once with an
``error_code`` (``gated`` | ``auth``) instead of retrying.

The plan resolves the recipe's revision (or ``main``) to one commit and the
transfer fetches exactly that commit, so the files the user confirmed are the
files that arrive. Every file is checked against the hash Hugging Face lists
for it (SHA-256 for LFS files, the git blob SHA-1 otherwise) before it is
renamed into place; a mismatch deletes the bad copy and stops.

Failures surface as ``DownloadError(code, message)``: one plain sentence that
says what happened and what to do next. Only network-shaped failures retry.
"""
import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

from . import catalog, scan
from .locks import LOCK
from .paths import VERSION

HF = "https://huggingface.co"
UA = {"User-Agent": f"b70-launcher/{VERSION}"}

DOWNLOADS = {}  # id -> download entry

# Repositories verified against the public HF API as the correct artifact
# source for the recipes that pin them. Anything else stays manual.
HF_APPROVED_REPOS = {
    "OpenVINO/Qwen3.6-35B-A3B-int4-ov",
    "Intel/Qwen3.6-27B-int4-AutoRound",
    "llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GPTQ-Int4",
    "unsloth/Qwen3.6-35B-A3B-GGUF",
    "agentionai/Signal-3.8-Flash-Next-GGUF",
    "SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16",
    "unsloth/Qwen3.8-27B-GGUF",
    "SergiioB/Qwen3.8-27B-int4-gdn8-ov",
    "OpenVINO/Qwen3.8-27B-int8-ov",
    "turboderp/Qwen3.8-27B-exl3",
    "Qwen/Qwen3.8-27B-FP8",
    "SergiioB/Nemotron-3.5-Lightning-30B-A3B-GPTQ-INT4-G64-sym",
    "SergiioB/Nemotron-3.5-Lightning-30B-A3B-DFlash-BF16",
    "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
    "bottlecapai/ThinkingCap-Qwen3.6-27B-GGUF",
    "meta-models/Muse-Glimmer-30B-GGUF",
    "unsloth/Muse-Glimmer-30B-GGUF",
    "ornith-ai/Ornith-1.0-35B-GGUF",
    "dzannotti/Qwen3.8-Flash-Next-MTP-GGUF",
    "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    "thinkingmachines/Inkling-2-Mini",
    "caveman-so/caveling-2-mini",
    "strata-engine/Hy4-Flash-Strata",
    "SergiioB/Qwen4-35B-A3B-XeBit3.6m",
    "SergiioB/Qwen4-35B-A3B-XeBit4",
    "SergiioB/Qwen4-35B-A3B-XeBit4.3",
    "SergiioB/Qwen4-35B-A3B-XeBit4.9",
    "SergiioB/Qwen4-35B-A3B-XeBit6.1",
    "SergiioB/Qwen4-35B-A3B-XeBit8.6",
    "SergiioB/Qwen4-35B-A3B-PLE",
    "RadixArk/Qwen4-35B-A3B-Dflash2",
}

SPACE_HEADROOM = 1.05  # require free >= remaining bytes * 1.05
SPEED_WINDOW = 5.0  # seconds of wall time the reported speed averages over
SPEED_MIN_SPAN = 1.0  # speed stays 0 until this much wall time is sampled
SAMPLE_EVERY = 0.1  # min seconds between recorded progress samples
RETRY_BACKOFF = 2.0  # seconds; attempt n waits n * this before resuming
ACTIVE = ("queued", "resolving", "downloading")  # states a download can still change from


GATED_PLAN_ERROR = ("This model is gated on Hugging Face. Accept its terms at {url}, sign in with "
                    "`hf auth login` (or set HF_TOKEN), then try again.")
ACCESS_ERRORS = {
    "gated": "Hugging Face refused the download: accept the model terms at {url} with the account of your token, then resume.",
    "auth": "Hugging Face needs a sign-in for this model: run `hf auth login` (or set HF_TOKEN), then resume.",
}


def hf_token():
    """The user's Hugging Face token, or None. Read-only lookup in the
    huggingface_hub order: env HF_TOKEN, env HUGGING_FACE_HUB_TOKEN,
    $HF_HOME/token, then ${XDG_CACHE_HOME:-~/.cache}/huggingface/token."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        token = os.environ.get(var, "").strip()
        if token:
            return token
    files = []
    if os.environ.get("HF_HOME"):
        files.append(Path(os.environ["HF_HOME"]).expanduser() / "token")
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    files.append(Path(cache).expanduser() / "huggingface" / "token")
    for path in files:
        try:
            token = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if token:
            return token
    return None


def _is_hf(url):
    """True only for the Hugging Face origin itself (scheme + host + port)."""
    got, hf = urllib.parse.urlsplit(url), urllib.parse.urlsplit(HF)
    return (got.scheme, got.netloc.lower()) == (hf.scheme, hf.netloc.lower())


class _HFRedirect(urllib.request.HTTPRedirectHandler):
    """Authorization is an unredirected header, so urllib never copies it;
    re-attach it only when the redirect stays on the HF origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        auth = req.unredirected_hdrs.get("Authorization")
        if new is not None and auth and _is_hf(new.full_url):
            new.add_unredirected_header("Authorization", auth)
        return new


_OPENER = urllib.request.build_opener(_HFRedirect)


def _open(url, headers=None, timeout=30, token=None):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    if token and _is_hf(url):
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return _OPENER.open(req, timeout=timeout)


class DownloadError(Exception):
    """A download step failed in a way the user can act on.

    ``code`` is a short machine id (``offline``, ``timeout``, ``network``,
    ``tls``, ``not_found``, ``rate_limited``, ``server``, ``http``,
    ``disk_full``, ``no_permission``, ``integrity``, ``gated``, ``auth``,
    ``listing``); ``str()`` is one plain sentence with the fix; ``retry`` says
    whether trying the same request again can help."""

    def __init__(self, code, message, retry=False):
        super().__init__(message)
        self.code = code
        self.retry = retry


def explain(exc, dest=None, url=None):
    """Map a low-level failure to a DownloadError (boundary for every
    network and filesystem error in this module)."""
    if isinstance(exc, DownloadError):
        return exc
    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        if code == 404:
            return DownloadError("not_found", f"Hugging Face has no such repository, revision or file (HTTP 404): {url}. "
                                 "The recipe may be out of date: run `b70 recipes-update`, or report it.")
        if code == 429:
            return DownloadError("rate_limited", "Hugging Face is limiting requests from this connection (HTTP 429). "
                                 "Wait a few minutes; signing in with `hf auth login` raises the limit.", retry=True)
        if code >= 500:
            return DownloadError("server", f"Hugging Face had a server error (HTTP {code}). Try again in a few minutes.",
                                 retry=True)
        return DownloadError("http", f"Hugging Face answered HTTP {code} {exc.reason} for {url}.")
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, BaseException):
            return explain(reason, dest, url)
        return DownloadError("network", f"Cannot reach huggingface.co ({reason}). Check the internet connection.",
                             retry=True)
    if isinstance(exc, socket.gaierror):
        return DownloadError("offline", "Cannot reach huggingface.co: the name lookup failed, so this computer looks offline "
                             "(or DNS/proxy is blocking it). Check the connection.", retry=True)
    if isinstance(exc, OSError) and exc.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
        return DownloadError("offline", f"Cannot reach huggingface.co: this computer has no route to the internet ({exc.strerror}). "
                             "Check the connection.", retry=True)
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return DownloadError("timeout", "Hugging Face stopped sending data for 60 seconds.", retry=True)
    if isinstance(exc, ssl.SSLCertVerificationError):
        return DownloadError("tls", f"The secure connection to huggingface.co was not trusted ({getattr(exc, 'verify_message', None) or exc.strerror or exc}). "
                             "A proxy that rewrites HTTPS or a wrong system clock causes this; nothing was downloaded from it.")
    if isinstance(exc, ssl.SSLError):
        return DownloadError("tls", f"The secure connection to huggingface.co broke ({exc.reason}).", retry=True)
    if isinstance(exc, (ConnectionError, http.client.HTTPException)):
        return DownloadError("network", "The connection to Hugging Face dropped.", retry=True)
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return DownloadError("disk_full", f"The disk filled up while saving {dest or 'the download'}. Free some space "
                             "(`b70 storage` shows what uses it).")
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
        return DownloadError("no_permission", f"Cannot write to {dest or exc.filename} ({exc.strerror}). Choose a download "
                             "folder you own: Model folders in the app, or models_dir in settings-override.json.")
    return DownloadError("unknown", f"{type(exc).__name__}: {exc}")


def _http_json(url):
    """GET a JSON document from the HF API; returns (body, next page url)."""
    with _open(url, token=hf_token()) as resp:
        body = json.loads(resp.read(24 << 20))
        link = resp.headers.get("Link") or ""
    nxt = re.search(r'<([^>]+)>;\s*rel="next"', link)
    return body, (nxt.group(1) if nxt and _is_hf(nxt.group(1)) else None)


def hf_repo_info(repo, revision=None):
    """Model info at `revision` (default branch when None): the exact commit
    it resolves to, gating mode (False | "auto" | "manual"), license, author."""
    url = f"{HF}/api/models/{repo}"
    if revision:
        url += f"/revision/{urllib.parse.quote(revision, safe='')}"
    data, _ = _http_json(url)
    sha = str(data.get("sha") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise DownloadError("listing", f"Hugging Face did not report a commit for {repo}; cannot pin the download.")
    gated = data.get("gated") or False
    license_ = (data.get("cardData") or {}).get("license") or next(
        (t.split(":", 1)[1] for t in data.get("tags") or () if str(t).startswith("license:")), None)
    return {"commit": sha, "gated": gated if gated is False else str(gated),
            "license": str(license_) if license_ else None,
            "author": str(data.get("author") or repo.split("/")[0]),
            "last_modified": data.get("lastModified")}


def hf_files(repo, commit):
    """Every file at `commit`: {path: {"size", "sha256", "oid"}}. ``sha256`` is
    the LFS object hash (None for small git files); ``oid`` is the git blob id.
    Follows the listing's pagination so a large repo is never cut short."""
    url = f"{HF}/api/models/{repo}/tree/{urllib.parse.quote(commit, safe='')}?recursive=true&expand=true"
    files = {}
    while url:
        data, url = _http_json(url)
        for node in data:
            if node.get("type") != "file":
                continue
            lfs = node.get("lfs") or {}
            files[node["path"]] = {"size": node.get("size") or lfs.get("size"),
                                   "sha256": lfs.get("oid") or lfs.get("sha256"),
                                   "oid": node.get("oid")}
    return files


def resolve_repo(dl):
    """Only a recipe-pinned repository is suitable for automatic download."""
    repo = dl.get("repo", "")
    if repo not in HF_APPROVED_REPOS:
        return None, "Automatic download unavailable: recipe has no approved official HF repository. Obtain and inspect the artifact manually."
    rev = dl.get("revision")
    if rev and not re.fullmatch(r"[A-Za-z0-9._-]+", rev):
        return None, "Automatic download unavailable: recipe pins an invalid repository revision."
    return repo, None


def safe_artifact(name):
    """Reject absolute/traversing HF filenames (including Windows separators)."""
    parts = name.split("/")
    return bool(name and not name.startswith("/") and "\\" not in name and ":" not in name and all(p not in ("", ".", "..") for p in parts))


def fmt_bytes(n):
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _fetch_groups(model, engine):
    """Every (dl, dest_dir, files) group a recipe download consists of: the
    main artifact plus any draft sidecar declared as draft.download."""
    groups = []
    dl = model["recipes"][engine].get("download") or {}
    if dl.get("repo"):
        groups.append((dl, dest_dir_for(dl, engine), "main"))
    draft_dl = ((model["recipes"][engine].get("draft") or {}).get("download") or {})
    if draft_dl.get("repo"):
        groups.append((draft_dl, dest_dir_for(draft_dl, "vllm"), "draft"))
    return groups


def dest_dir_for(dl, engine):
    """Directory the recipe's files download into (before any network call)."""
    if dl.get("kind") == "file":
        return Path(catalog.SETTINGS.get("models_dir", "~/models")).expanduser()
    root = Path(catalog.SETTINGS.get("ovms_repo", "~/models/ovms-repo")).expanduser()
    if engine != "openvino":
        root = Path(catalog.SETTINGS.get("models_dir", "~/models")).expanduser()
    dest_name = dl.get("dest") or (dl.get("repo") or "").split("/")[-1]
    if "/" in dest_name or not safe_artifact(str(dest_name)):
        raise ValueError("Recipe download dest must be a single directory name")
    return root / dest_name


def _probe(path):
    """Nearest existing ancestor of `path` (the dest dir may not exist yet)."""
    probe = Path(path).expanduser()
    while not probe.is_dir() and probe != probe.parent:
        probe = probe.parent
    return probe


def _fs_free(path):
    """Free bytes on the filesystem that will hold `path`."""
    try:
        return shutil.disk_usage(_probe(path)).free
    except OSError:
        return None


def _space_check(needs):
    """Check every destination filesystem against the bytes it will receive.

    needs: [(dest_dir, size_bytes)]. Returns (free bytes on the first
    destination, error or None). Sidecars on another disk count there."""
    per_fs = {}
    for dest, size in needs:
        free = _fs_free(dest)
        try:
            dev = _probe(dest).stat().st_dev
        except OSError:
            free = None
        if free is None:
            return None, f"cannot determine free space on {dest}"
        per_fs.setdefault(dev, [free, 0, str(dest)])[1] += size
    for free, need, dest in per_fs.values():
        if free < need * SPACE_HEADROOM:
            return free, (f"not enough space on {dest}: {fmt_bytes(free)} free for {fmt_bytes(need)} "
                          f"(needs {fmt_bytes(int(need * SPACE_HEADROOM))})")
    return next(iter(per_fs.values()))[0] if per_fs else None, None


def _reject(msg, code):
    return {"size_bytes": None, "partial_bytes": 0, "remaining_bytes": None,
            "dest_dir": "", "free_bytes": None, "gated": False,
            "hf_token": hf_token() is not None, "repo_url": "",
            "enough": False, "error": msg, "error_code": code, "groups": []}


def _on_disk(dest, size):
    """Bytes of one artifact already present at `dest`: `size` for a regular
    file of exactly that size, else the size of a regular `<dest>.part`
    (uncapped — callers decide what an oversized partial means). An existing
    `dest` of the wrong size and any symlink count as 0."""
    try:
        st = dest.lstat()
    except OSError:
        st = None
    if st is not None:
        return size if size and stat.S_ISREG(st.st_mode) and st.st_size == size else 0
    try:
        st = dest.with_suffix(dest.suffix + ".part").lstat()
    except OSError:
        return 0
    return st.st_size if stat.S_ISREG(st.st_mode) else 0


def _wanted(dl, files):
    """The file names one fetch group transfers, after the safety checks."""
    if dl.get("kind") == "file":
        wanted = [dl["name"]] + list(dl.get("extra_files", []))
    else:
        wanted = list(files.keys())
    if not wanted or any(not safe_artifact(w) for w in wanted):
        raise DownloadError("listing", "The repository lists unsafe or empty file paths; refusing to download it.")
    if dl.get("kind") == "file" and any(w not in files for w in wanted):
        raise DownloadError("listing", "The pinned repository does not contain the exact file this recipe names.")
    if any(files[w]["size"] is None for w in wanted):
        raise DownloadError("listing", "Hugging Face did not report every file size; refusing to start without a size check.")
    return wanted


def plan_download(model, engine):
    """Confirm-first download plan across every fetch group (main + sidecars).

    Each group names its source (repo, the commit it resolves to, whether the
    recipe pinned it, license, author, gating) so the user can judge where
    the bytes come from before anything is written. Sizes come from the wire
    listing, free space from the destination filesystems. Unknown size ->
    enough=False, never space-safe."""
    recipe = model["recipes"][engine]
    hold = str(recipe.get("operator_hold") or "").strip()
    if hold:
        return _reject(f"This recipe is on hold ({hold}), so downloads are switched off for it.", "hold")
    try:
        groups = _fetch_groups(model, engine)
    except ValueError as e:
        return _reject(str(e), "recipe")
    if not groups:
        return _reject("This recipe has no file to download.", "recipe")
    out_groups = []
    total_size = 0
    infos = {}  # (repo, revision) -> info; main and sidecar may share a repo
    for dl, dest_dir, label in groups:
        repo, err = resolve_repo(dl)
        if err:
            return _reject(err, "unapproved")
        rev = dl.get("revision") or None
        try:
            if (repo, rev) not in infos:
                infos[(repo, rev)] = hf_repo_info(repo, rev)
            info = infos[(repo, rev)]
            files = hf_files(repo, info["commit"])
            wanted = _wanted(dl, files)
        except Exception as e:  # noqa: BLE001 — explain() names every failure
            err = explain(e, url=f"{HF}/{repo}")
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
                err = DownloadError("auth", ACCESS_ERRORS["auth"].format(url=f"{HF}/{repo}"))
            return _reject(f"Could not read {repo} on Hugging Face. {err}", err.code)
        sizes = [int(files[w]["size"]) for w in wanted]
        size = sum(sizes)
        present = 0
        for w, sz in zip(wanted, sizes):
            have = _on_disk(dest_dir / w, sz)
            present += have if have <= sz else 0  # an oversized .part resumes nothing
        total_size += size
        out_groups.append({
            "repo": repo, "dest_dir": str(dest_dir), "files": wanted,
            "size_bytes": size, "partial_bytes": present, "label": label,
            "gated": info["gated"], "repo_url": f"{HF}/{repo}",
            "revision": rev or "main", "pinned": bool(rev), "commit": info["commit"],
            "source_url": f"{HF}/{repo}/tree/{info['commit']}",
            "license": info["license"], "author": info["author"],
            "last_modified": info["last_modified"],
            "verifiable_files": sum(1 for w in wanted if files[w]["sha256"] or files[w]["oid"]),
        })
    partial = sum(g["partial_bytes"] for g in out_groups)
    remaining = total_size - partial
    free, error = _space_check([(g["dest_dir"], g["size_bytes"] - g["partial_bytes"]) for g in out_groups])
    code = "space" if error else None
    has_token = hf_token() is not None
    gated_group = next((g for g in out_groups if g["gated"]), None)
    shown = gated_group or out_groups[0]
    if gated_group and not has_token:
        error, code = GATED_PLAN_ERROR.format(url=gated_group["repo_url"]), "gated"
    return {"size_bytes": total_size, "partial_bytes": partial,
            "remaining_bytes": remaining, "dest_dir": out_groups[0]["dest_dir"],
            "free_bytes": free, "free_after_bytes": None if free is None else free - remaining,
            "need_bytes": int(remaining * SPACE_HEADROOM),
            "gated": shown["gated"], "hf_token": has_token,
            "repo_url": shown["repo_url"], "enough": error is None, "error": error,
            "error_code": code, "groups": out_groups}


def _rate(entry, now):
    """Bytes/s received over the last SPEED_WINDOW seconds of wall time.

    `_samples` holds (monotonic_ts, bytes received this run); the oldest kept
    sample is the last one at or before the window start, so file boundaries
    and slow HTTP connects stay inside the average instead of resetting it."""
    samples = entry.get("_samples")
    if not samples:
        return 0.0
    while len(samples) > 1 and samples[1][0] <= now - SPEED_WINDOW:
        samples.popleft()
    t0, x0 = samples[0]
    span = now - t0
    if span < SPEED_MIN_SPAN:
        return 0.0
    return (entry.get("_xfer", 0) - x0) / span


def _refresh(entry, now):
    """Recompute speed/eta/pct from the samples. Caller holds LOCK."""
    speed = _rate(entry, now)
    entry["speed"] = round(speed, 1)
    total, done = entry.get("total"), entry.get("done", 0)
    if total:
        entry["pct"] = round(min(100 * done / total, 100), 1)
    entry["eta"] = round(max(total - done, 0) / speed, 1) if total and speed > 0 else None


def _advance(entry, n):
    """Count `n` freshly received bytes. Caller holds LOCK."""
    entry["done"] = entry.get("done", 0) + n
    entry["_xfer"] = entry.get("_xfer", 0) + n
    samples = entry.setdefault("_samples", deque())
    now = time.monotonic()
    if not samples or now - samples[-1][0] >= SAMPLE_EVERY:
        samples.append((now, entry["_xfer"]))
        _refresh(entry, now)


def _finish(entry, state, **extra):
    """Terminal transition: stop the clock and drop the speed samples."""
    with LOCK:
        entry.update(state=state, finished=time.time(), speed=0, **extra)
        entry.pop("_samples", None)


def _hasher(meta):
    """(hash object, expected hex digest, label) for one listed file: LFS
    files carry their SHA-256; small git files are checked by blob SHA-1.
    None when Hugging Face listed no hash."""
    if meta.get("sha256"):
        return hashlib.sha256(), meta["sha256"], "SHA-256"
    if meta.get("oid") and meta.get("size") is not None:
        h = hashlib.sha1()  # noqa: S324 — git's object id, not a security primitive by itself
        h.update(b"blob %d\0" % int(meta["size"]))
        return h, meta["oid"], "git SHA-1"
    return None


def _feed(h, path, upto, entry):
    """Hash the first `upto` bytes of `path` into `h` (cancellable)."""
    left = upto
    with open(path, "rb") as f:
        while left > 0:
            if entry.get("cancel"):
                raise InterruptedError("cancelled")
            chunk = f.read(min(8 << 20, left))
            if not chunk:
                break
            h.update(chunk)
            left -= len(chunk)


def verify_file(path, meta, entry, name):
    """Check a file on disk against its listed hash; raises DownloadError."""
    hx = _hasher(meta)
    if hx is None:
        return False
    h, want, label = hx
    _feed(h, path, path.stat().st_size, entry)
    if h.hexdigest() != want:
        raise DownloadError("integrity", f"{name} is on disk but does not match the {label} Hugging Face lists "
                            f"for it. It was left untouched; move it aside, then download again: {path}")
    return True


def _finalize(tmp, dest, hx, entry, counted):
    """Rename a complete `.part` into place once its hash matches; a mismatch
    deletes it (it can never become correct). Returns whether it was hashed."""
    if hx and hx[0].hexdigest() != hx[1]:
        tmp.unlink()
        with LOCK:
            entry["done"] = entry.get("done", 0) - counted
        raise DownloadError("integrity", f"{dest.name} arrived but does not match the {hx[2]} Hugging Face "
                            "lists for it, so the copy was deleted. This is usually a network or proxy fault; "
                            "run the same command again. If it repeats, report it.")
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {dest}")
    tmp.rename(dest)
    return bool(hx)


def _download_file(url, dest, entry, meta=None):
    """Stream to dest with HTTP Range resume across network failures (HF/Xet 403s).

    An existing `.part` was already counted into entry["done"] and
    entry["resumed_bytes"] by download_worker before the transfer began.
    A 401/403 raises DownloadError at once (code "gated" or "auth"); the
    `.part` stays for a later resume. Network-shaped failures retry with
    Range; disk, permission and 404 failures stop at once. The finished file
    must match its listed hash before it is renamed into place; a mismatch
    deletes the `.part` (it can never become correct) and stops."""
    meta = meta or {}
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.is_symlink():
        raise ValueError("Refusing symlinked partial download")
    counted = tmp.stat().st_size if tmp.exists() else 0  # this file's bytes in entry["done"]
    resumed = counted  # of those, bytes that pre-dated this transfer
    token = hf_token()
    last = None
    size = meta.get("size")
    for attempt in range(4):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            # hash what is already on disk BEFORE connecting: a long hash on an
            # open response lets the server drop the idle socket
            hx = _hasher(meta)
            if hx and existing:
                with LOCK:
                    entry["note"] = f"Checking the {fmt_bytes(existing)} of {dest.name} already on disk"
                _feed(hx[0], tmp, existing, entry)
                with LOCK:
                    entry["note"] = None
                    entry["_samples"] = deque([(time.monotonic(), entry.get("_xfer", 0))])  # hashing is not transfer time
            if size is not None and existing == size:
                # the whole file is already in the .part (cancel or crash after the
                # last chunk): asking for bytes=<size>- would only earn a 416
                return _finalize(tmp, dest, hx, entry, counted)
            headers = {"Range": f"bytes={existing}-"} if existing else {}
            try:
                resp = _open(url, headers, timeout=60, token=token)
            except urllib.error.HTTPError as e:
                if e.code not in (401, 403):
                    e.close()  # the status is all explain() needs
                    raise
                code = e.headers.get("x-error-code", "") if e.headers else ""
                e.close()
                gated = code == "GatedRepo" or (e.code == 403 and token)
                raise DownloadError("gated" if gated else "auth", "") from None
            with resp:
                if existing and getattr(resp, "status", 200) != 206:
                    existing = 0  # server ignored Range -> restart this file
                    hx = _hasher(meta)
                with LOCK:
                    entry["note"] = None  # connected: drop any "retrying" note
                    entry["done"] = entry.get("done", 0) + existing - counted
                    counted = existing
                    if resumed and not existing:
                        entry["resumed_bytes"] = entry.get("resumed_bytes", 0) - resumed
                        resumed = 0
                    total = resp.headers.get("Content-Length")
                    if total and not entry.get("total"):
                        entry["total"] = entry["done"] + int(total)
                read = getattr(resp, "read1", resp.read)  # return what arrived: smooth progress, prompt cancel
                with open(tmp, "ab" if existing else "wb") as f:
                    while True:
                        if entry.get("cancel"):
                            raise InterruptedError("cancelled")
                        chunk = read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        if hx:
                            hx[0].update(chunk)
                        counted += len(chunk)
                        with LOCK:
                            _advance(entry, len(chunk))
            if size is not None and tmp.stat().st_size != size:
                raise http.client.IncompleteRead(b"", size - tmp.stat().st_size)
            return _finalize(tmp, dest, hx, entry, counted)
        except (InterruptedError, FileExistsError):
            raise
        except Exception as e:  # noqa: BLE001 — explain() classifies; only network-shaped failures retry
            last = explain(e, dest=dest, url=url)
            if not last.retry or attempt == 3:
                break
            with LOCK:
                entry["note"] = f"Connection problem, retrying ({attempt + 2}/4): {last}"
            time.sleep(RETRY_BACKOFF * (attempt + 1))  # resume picks up from .part on retry
    if last.retry:
        raise DownloadError(last.code, f"Tried 4 times. {last}")
    raise last


def _checked_dest(ddir, name):
    dest = ddir / name
    if dest.is_symlink() or not dest.parent.resolve().is_relative_to(ddir.resolve()):
        raise ValueError("Refusing download through symlink or outside destination")
    return dest


def download_worker(did, plan):
    """Fetch exactly the groups of a confirmed plan, each at the commit the
    plan resolved — never a newer `main` that appeared after the confirm."""
    entry = DOWNLOADS[did]
    repo_url = None
    current = None
    try:
        with LOCK:
            entry["state"] = "resolving"
        resolved = []
        for g in plan["groups"]:
            ddir = Path(g["dest_dir"])
            files = hf_files(g["repo"], g["commit"])
            if any(not safe_artifact(w) or w not in files for w in g["files"]):
                raise DownloadError("listing", "The repository changed its file list since the confirm; plan the download again.")
            resolved.append((g, files, ddir))
        # bytes already on disk resume instead of re-downloading; only the
        # remainder needs room on each destination filesystem
        needs, present = [], 0
        for g, files, ddir in resolved:
            size = have = 0
            for w in g["files"]:
                expected = files[w]["size"]
                on_disk = _on_disk(_checked_dest(ddir, w), expected)
                if expected is not None and on_disk > expected:
                    raise ValueError(f"Partial download is larger than the remote file; move it aside manually: {ddir / w}.part")
                size += expected or 0
                have += on_disk
            needs.append((ddir, max(size - have, 0)))
            present += have
        total_known = sum(files[w]["size"] or 0 for g, files, _d in resolved for w in g["files"])
        if total_known:  # disk guard at transfer time, per destination filesystem
            _free, error = _space_check(needs)
            if error:
                raise DownloadError("space", error[0].upper() + error[1:] + ". Free some space (`b70 storage`) and try again.")
        resolved[0][2].mkdir(parents=True, exist_ok=True)
        with LOCK:
            entry.update({"state": "downloading", "total": total_known or None,
                          "dest": str(resolved[0][2]), "done": present, "resumed_bytes": present,
                          "files_done": 0, "files_total": sum(len(g["files"]) for g, _f, _d in resolved),
                          "verified_files": 0, "commit": plan["groups"][0]["commit"],
                          "_xfer": 0, "_samples": deque([(time.monotonic(), 0)])})
            _refresh(entry, time.monotonic())
        for g, files, ddir in resolved:
            repo_url = g["repo_url"]
            with LOCK:
                entry["note"] = f"{g['label']} sidecar: {g['repo']}" if g["label"] != "main" else None
            ddir.mkdir(parents=True, exist_ok=True)
            for w in g["files"]:
                meta = files[w]
                dest = _checked_dest(ddir, w)
                current = dest
                if dest.exists():
                    if meta["size"] is not None and dest.stat().st_size == meta["size"]:
                        with LOCK:
                            entry["file"] = w
                            entry["note"] = f"Checking {w} (already on disk)"
                        ok = verify_file(dest, meta, entry, w)
                        with LOCK:
                            entry["files_done"] += 1  # counted in done/resumed_bytes above
                            entry["verified_files"] += int(ok)
                            entry["note"] = None
                        continue
                    raise FileExistsError(f"Existing artifact has unknown or mismatched size; move it aside manually: {dest}")
                with LOCK:
                    entry["file"] = w
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = f"{HF}/{g['repo']}/resolve/{g['commit']}/{urllib.parse.quote(w)}"
                ok = _download_file(url, dest, entry, meta)
                with LOCK:
                    entry["files_done"] += 1
                    entry["verified_files"] += int(ok)
                    entry["note"] = None
        _finish(entry, "done", pct=100, eta=0, file=None)
        scan.start_scan_async(force=True)
    except InterruptedError:
        _finish(entry, "cancelled", eta=None)
    except Exception as e:  # noqa: BLE001 — every failure ends the entry with a plain message
        err = explain(e, dest=current)
        msg = str(err)
        if err.code in ACCESS_ERRORS:
            msg = ACCESS_ERRORS[err.code].format(url=repo_url)
        elif isinstance(e, (ValueError, FileExistsError)) and not isinstance(e, DownloadError):
            msg, err.code = str(e), "local"
        _finish(entry, "error", eta=None, error_code=err.code, repo_url=repo_url, error=msg)


def start_download(model, engine, plan=None):
    """Begin the transfer after a confirmed plan. Returns (did, error)."""
    did = f"{model['id']}-{engine}"
    if plan is None:
        plan = plan_download(model, engine)
    if plan.get("error") or not plan.get("enough"):
        return None, plan.get("error") or "download plan rejected (insufficient space)"
    import threading
    with LOCK:
        if did in DOWNLOADS and DOWNLOADS[did].get("state") in ACTIVE:
            return did, None
        DOWNLOADS[did] = {"id": did, "model": model["name"], "model_id": model["id"], "engine": engine,
                          "state": "queued", "done": 0, "total": plan.get("size_bytes"),
                          "pct": 0, "speed": 0, "eta": None, "dest": plan.get("dest_dir"),
                          "quant": model["recipes"][engine].get("download", {}).get("quant", ""),
                          "started": time.time(), "finished": None, "file": None,
                          "files_done": 0, "files_total": sum(len(g["files"]) for g in plan.get("groups", [])),
                          "resumed_bytes": 0, "verified_files": 0,
                          "source_url": (plan.get("groups") or [{}])[0].get("source_url")}
    threading.Thread(target=download_worker, args=(did, plan), daemon=True).start()
    return did, None


def cancel_download(did):
    """Cooperative cancel: the worker stops at the next chunk boundary."""
    with LOCK:
        e = DOWNLOADS.get(did)
        if not e:
            return False
        if e.get("state") in ("done", "error", "cancelled"):
            return False
        e["cancel"] = True
    return True


def snapshot():
    """Public view of every download; live transfers get speed/eta recomputed
    against the current time so a stalled connection decays toward 0."""
    now = time.monotonic()
    with LOCK:
        out = {}
        for did, e in DOWNLOADS.items():
            if e.get("state") == "downloading" and e.get("_samples"):
                _refresh(e, now)
            out[did] = {k: v for k, v in e.items() if k != "cancel" and not k.startswith("_")}
        return out


def cancel_all():
    with LOCK:
        for e in DOWNLOADS.values():
            e["cancel"] = True
