"""Disk scan + artifact detection.

SCAN holds the last scan result; detect() maps a recipe onto it. The walk
records each snapshot dir's quantization method (quantization_config.json /
config.json / quantize_config.json) so quant-pinned recipes never match an
artifact the engine cannot load (audit M2).
"""
import os
import re
import time
from pathlib import Path

from . import catalog
from .locks import LOCK

SKIP_DIRS = {"node_modules", ".git", ".svn", ".hg", "__pycache__", ".venv", "venv",
             "lost+found", "$RECYCLE.BIN", "System Volume Information",
             "site-packages", "dist-packages", ".cache", ".npm", ".cargo", "vendor"}

SCAN = {"state": "idle", "items": {"gguf": {}, "snapshots": {}}, "catalog": [], "roots": [], "ts": 0, "error": None}


def scan_roots():
    roots = []
    for r in catalog.SETTINGS.get("scan_dirs", []):
        p = Path(r).expanduser().resolve()
        if p in (Path("/"), Path.home().resolve()):
            continue  # refuse filesystem-wide scans
        if p.is_dir() and p not in roots:
            roots.append(p)
    # download destinations are model locations by definition: always scanned,
    # so a finished download is detectable without extra configuration
    # (recipe-audit #1 — the download→detect loop)
    for key in ("models_dir", "ovms_repo"):
        p = Path(str(catalog.SETTINGS.get(key) or "")).expanduser()
        if p and p != Path("/") and p.is_dir():
            p = p.resolve()
            if p not in roots and p != Path.home().resolve():
                roots.append(p)
    return roots


def hf_cache_roots():
    """Existing Hugging Face hub cache dirs, most specific setting first.

    ``$HF_HUB_CACHE`` already is the hub dir; ``$HF_HOME`` gets ``/hub``
    appended; the default follows huggingface_hub:
    ``${XDG_CACHE_HOME:-~/.cache}/huggingface/hub`` (issue #18)."""
    cands = []
    if os.environ.get("HF_HUB_CACHE"):
        cands.append(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        cands.append(os.path.join(os.environ["HF_HOME"], "hub"))
    xdg = os.environ.get("XDG_CACHE_HOME")
    cands.append(os.path.join(xdg, "huggingface", "hub") if xdg
                 else "~/.cache/huggingface/hub")
    roots = []
    for c in cands:
        try:
            p = Path(c).expanduser().resolve()
        except OSError:
            continue
        if p in (Path("/"), Path.home().resolve()):
            continue  # same refusal as scan_dirs: never the whole disk or home
        if p.is_dir() and p not in roots:
            roots.append(p)
    return roots


def _extra_hf_roots(roots):
    """HF hub caches not already covered by a configured scan root."""
    out = []
    for hub in hf_cache_roots():
        if any(hub == r or hub.is_relative_to(r) for r in roots):
            continue  # a scan root covering the hub finds it via the models-- walk
        out.append(hub)
    return out


def read_ctx_from_config(cfgpath):
    try:
        import json
        cfg = json.loads(Path(cfgpath).read_text())
    except Exception:
        return None
    # multimodal configs nest the language model under text_config
    for scope in (cfg.get("text_config") or {}, cfg):
        if not isinstance(scope, dict):
            continue
        for key in ("max_position_embeddings", "context_length", "max_seq_len", "n_ctx"):
            v = scope.get(key)
            if isinstance(v, int) and v > 512:
                return v
    return None


def read_quant_method(model_dir):
    """Quantization method recorded in an HF snapshot dir, for quant-pinned
    recipe matching (audit M2). None when the artifact does not say."""
    import json
    d = Path(model_dir)
    try:
        qc = json.loads((d / "quantization_config.json").read_text())
        m = qc.get("quant_method")
        if isinstance(m, str) and m:
            return m.lower()
    except Exception:
        pass
    try:
        cfg = json.loads((d / "config.json").read_text())
        m = (cfg.get("quantization_config") or {}).get("quant_method")
        if isinstance(m, str) and m:
            return m.lower()
    except Exception:
        pass
    # the legacy GPTQ sidecar exists only in GPTQ exports
    if (d / "quantize_config.json").is_file():
        return "gptq"
    return None


def read_tier(model_dir):
    """The tier a checkpoint records for itself — ``config.json`` →
    ``quantization_config.tier`` — or None when it does not say. A folder name
    is never taken for a tier: the artifact's own record is what counts."""
    import json
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        tier = (cfg.get("quantization_config") or {}).get("tier")
    except (OSError, ValueError, AttributeError):
        return None
    return tier.strip() if isinstance(tier, str) and tier.strip() else None


def read_exl3_bits(model_dir):
    """Set of trellis bit widths (K) in an EXL3 artifact, from
    quantization_config.json tensor_storage (trellis last dim = 16*K).
    Empty when the file is missing or unreadable."""
    import json
    try:
        qc = json.loads((Path(model_dir) / "quantization_config.json").read_text())
        ks = set()
        for entry in (qc.get("tensor_storage") or {}).values():
            if not isinstance(entry, dict) or entry.get("quant_format") != "exl3":
                continue
            for name, meta in (entry.get("stored_tensors") or {}).items():
                if name.endswith(".trellis"):
                    ks.add(int(meta["shape"][-1]) // 16)
        return ks
    except Exception:
        return set()


WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth")
WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


def _model_kind(dirpath, names):
    """Kind of the model dir holding files `names` (lowercased): "openvino",
    "vllm", "exl3" — or None when it is not a COMPLETE model dir.

    Incomplete means: a launcher partial (``*.part``) is still present, there
    are no weight files at all (a config.json alone is not a model), or the
    weight index lists a shard that is missing. Such dirs must never look
    launchable; the download plan counts their bytes and resumes them."""
    import json
    if any(n.endswith(".part") for n in names):
        return None
    if any(n.startswith("openvino_language_model.") for n in names) or \
            (any(n.endswith(".xml") for n in names) and any(n.endswith(".bin") for n in names)):
        return "openvino"
    if not any(n.endswith(WEIGHT_EXTS) for n in names):
        return None
    for index in WEIGHT_INDEXES:
        if index in names:
            try:
                shards = json.loads((Path(dirpath) / index).read_text()).get("weight_map", {}).values()
            except (OSError, ValueError, AttributeError):
                return None
            if any(str(s).lower() not in names for s in shards):
                return None
    qc = Path(dirpath) / "quantization_config.json"
    if "quantization_config.json" in names and qc.is_file():
        try:
            if json.loads(qc.read_text()).get("quant_method") == "exl3":
                return "exl3"
        except (OSError, ValueError, AttributeError):
            pass
    return "vllm"


def _walk_root(root, items, deadline):
    """Depth-limited iterative walk; returns False when the time budget ran out.

    Classifies every directory: GGUF files are collected individually; model
    directories are tagged openvino (IR xml+bin pairs or the
    openvino_language_model.* prefix) or vllm (HF layout: config.json and/or
    *.safetensors); vllm dirs whose quantization_config says exl3 are tagged
    exl3 (see _model_kind: incomplete dirs are not model dirs). Model dirs are
    never descended into."""
    stack = [(root, 0)]
    while stack:
        dirpath, depth = stack.pop()
        if time.time() > deadline:
            return False
        if depth > 8:
            continue  # skip only this subtree; siblings still get scanned
        names = set()
        subdirs = []
        try:
            with os.scandir(dirpath) as it:  # stream entries — a huge dir must not spike memory
                for e in it:
                    try:
                        if e.is_symlink():
                            continue
                        if e.is_dir(follow_symlinks=False):
                            if e.name in SKIP_DIRS or e.name.startswith("."):
                                continue
                            subdirs.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            n = e.name.lower()
                            names.add(n)
                            if n.endswith((".gguf", ".strata")):
                                # on a basename collision prefer the shallower
                                # path — deterministic regardless of readdir order
                                prev = items["gguf"].get(n)
                                if prev is None or e.path.count(os.sep) < prev.count(os.sep):
                                    items["gguf"][n] = e.path
                    except OSError:
                        continue
        except (PermissionError, OSError):
            continue
        kind = _model_kind(dirpath, names)
        if kind:
            # a model directory: record it, never descend into its weight files
            cfg = Path(dirpath) / "config.json"
            items["snapshots"].setdefault(Path(dirpath).name.lower(), {
                "path": dirpath,
                "kind": kind,
                "repo_hint": f"{Path(dirpath).parent.name}/{Path(dirpath).name}",
                "ctx": read_ctx_from_config(cfg) if cfg.is_file() else None,
                "quant_method": read_quant_method(dirpath),
                "tier": read_tier(dirpath),
            })
            continue
        if Path(dirpath).name.startswith("models--"):
            # an HF hub repo cache inside a scan root: snapshots/<rev> files are
            # symlinks into blobs/, invisible to the classification above
            try:
                _scan_hf_repo(Path(dirpath), Path(dirpath).resolve(), items)
            except OSError:
                pass
            continue  # blobs and refs are never model dirs themselves
        for sub in subdirs:
            stack.append((sub, depth + 1))
    return True


def _hf_snapshot_entry(snapdir, repo_res, org, repo):
    """Classify one ``snapshots/<rev>`` dir of an HF repo cache, or None.

    Snapshot files are symlinks into the repo's own ``blobs/`` — the dir only
    counts as a model artifact when every file link resolves inside the repo
    dir, so a hostile cache cannot point the launcher outside the hub."""
    try:
        if not snapdir.is_dir() or not snapdir.resolve().is_relative_to(repo_res):
            return None
        names = set()
        with os.scandir(snapdir) as it:
            for e in it:
                try:
                    if e.is_symlink():
                        if not e.is_file():  # dangling or dir link — not model content
                            continue
                        if not Path(e.path).resolve().is_relative_to(repo_res):
                            return None  # a file pointing outside the repo — fail closed
                        names.add(e.name.lower())
                    elif e.is_file(follow_symlinks=False):
                        names.add(e.name.lower())
                except OSError:
                    continue
    except OSError:
        return None
    kind = _model_kind(snapdir, names)
    if kind is None:
        return None
    cfg = Path(snapdir) / "config.json"
    return {"path": str(snapdir),
            "kind": kind,
            "repo_hint": f"{org}/{repo}",
            "ctx": read_ctx_from_config(cfg) if "config.json" in names else None,
            "quant_method": read_quant_method(snapdir),
            "tier": read_tier(snapdir),
            "size_mib": _dir_size_mib(Path(snapdir).parent.parent / "blobs"),
            "hf_repo_dir": str(Path(snapdir).parent.parent)}


def _scan_hf_repo(repodir, repo_res, items):
    """Record the best snapshot of one ``models--org--repo`` HF cache dir.

    ``refs/main`` wins; without it the first revision in sorted order is used.
    Only one snapshot per repo is kept — the scan pool is keyed by repo name."""
    parts = repodir.name.split("--", 2)
    if len(parts) != 3 or not parts[1] or not parts[2]:
        return
    org, repo = parts[1], parts[2]
    order = []
    try:
        ref = repodir / "refs" / "main"
        if ref.is_file() and ref.resolve().is_relative_to(repo_res) \
                and ref.stat().st_size < 4096:
            rev = ref.read_text().strip()
            if re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]{0,127}", rev):
                order.append(rev)
    except OSError:
        pass
    try:
        others = sorted(p.name for p in (repodir / "snapshots").iterdir() if p.is_dir())
    except OSError:
        return
    for rev in order + [o for o in others if o not in order]:
        ent = _hf_snapshot_entry(repodir / "snapshots" / rev, repo_res, org, repo)
        if ent:
            items["snapshots"].setdefault(repo.lower(), ent)
            return


def _walk_hf_hub(hub, items, deadline):
    """Scan one HF hub cache dir for ``models--org--repo`` snapshot artifacts."""
    try:
        hub_res = Path(hub).resolve()
        repos = sorted(Path(hub).iterdir())
    except OSError:
        return True
    for repodir in repos:
        if time.time() > deadline:
            return False
        if not repodir.name.startswith("models--"):
            continue
        try:
            if not repodir.is_dir():
                continue
            repo_res = repodir.resolve()
        except OSError:
            continue
        if not repo_res.is_relative_to(hub_res):
            continue  # a symlinked repo dir must stay inside the hub
        _scan_hf_repo(repodir, repo_res, items)
    return True


def _dir_size_mib(path):
    """Fast size estimate: sum of the files directly inside a model dir."""
    total = 0
    try:
        with os.scandir(path) as it:
            for e in it:
                try:
                    if e.is_file(follow_symlinks=False):
                        total += e.stat().st_size
                except OSError:
                    continue
    except OSError:
        return None
    return round(total / 1048576, 1)


def build_catalog(items):
    """Every artifact found on disk, tagged with its serving format."""
    catalog_ = {}
    for name, path in items.get("gguf", {}).items():
        try:
            size = round(Path(path).stat().st_size / 1048576, 1)
        except OSError:
            size = None
        kind = "strata" if name.endswith(".strata") else "gguf"
        catalog_[path] = {"kind": kind, "name": name, "path": path, "size_mib": size, "ctx": None}
    for name, entry in items.get("snapshots", {}).items():
        if entry["path"] in catalog_:
            continue
        catalog_[entry["path"]] = {"kind": entry.get("kind", "vllm"), "name": name,
                                   "path": entry["path"],
                                   "size_mib": entry["size_mib"] if entry.get("size_mib") is not None
                                               else _dir_size_mib(entry["path"]),
                                   "ctx": entry.get("ctx")}
    return sorted(catalog_.values(), key=lambda c: (c["kind"], c["name"]))


def scan_worker():
    items = {"gguf": {}, "snapshots": {}}
    roots = scan_roots()
    extra = _extra_hf_roots(roots)
    deadline = time.time() + 90
    partial = None
    for root in roots:
        try:
            if not _walk_root(root, items, deadline):
                partial = "scan stopped at a time budget; results may be partial"
        except Exception as e:  # never let a scan thread crash the app
            partial = f"scan error: {e}"
    for hub in extra:
        try:
            if not _walk_hf_hub(hub, items, deadline):
                partial = "scan stopped at a time budget; results may be partial"
        except Exception as e:  # never let a scan thread crash the app
            partial = f"scan error: {e}"
    with LOCK:
        SCAN.update({"items": items, "catalog": build_catalog(items),
                     "roots": [str(r) for r in roots + extra],
                     "ts": time.time(), "state": "done", "error": partial})


def start_scan_async(force=False):
    import threading
    with LOCK:
        stale = time.time() - SCAN.get("ts", 0) > 120
        if SCAN.get("state") == "scanning" or (not force and not stale and SCAN.get("ts", 0)):
            return
        SCAN["state"] = "scanning"
    threading.Thread(target=scan_worker, daemon=True).start()


def scan_blocking():
    """Used by /api/scan: serve cached results, kick a rescan when stale."""
    roots = scan_roots()
    want = [str(r) for r in roots + _extra_hf_roots(roots)]
    if SCAN.get("roots") != want or time.time() - SCAN.get("ts", 0) > 120:
        start_scan_async(force=True)
    deadline = time.time() + 5
    with LOCK:
        while SCAN.get("state") == "scanning" and time.time() < deadline:
            LOCK.release()
            time.sleep(0.1)
            LOCK.acquire()
        return dict(SCAN)


# ---------------------------------------------------------------- matching

def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _as_list(v):
    """Recipe match fields accept a string or a list of alternates."""
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x]
    return [str(v)] if v else []


def _first_nonempty(*vals):
    for v in vals:
        if v:
            return v
    return ""


def _recipe_tiers(recipe):
    """Lowercased tier names a recipe serves: ``tier`` plus ``tier_aliases``
    (the earlier names a checkpoint may record). Empty for a recipe that
    pins no tier."""
    return {t.lower() for t in _tier_names(recipe)}


def _tier_names(recipe):
    """The tier names a recipe serves, as written: ``tier`` first."""
    names = [recipe.get("tier")] + _as_list(recipe.get("tier_aliases"))
    return [str(t).strip() for t in names if str(t or "").strip()]


def _tier_matches(hit, norm_name, want):
    """Whether a scanned artifact is one of the tiers ``want`` names. Its own
    record decides (``config.json`` → ``quantization_config.tier``); only an
    artifact that records none is judged by its folder name, which must then
    end with a served tier's name (``…-XeBit4.9`` is not ``…-XeBit4``)."""
    recorded = str((hit.get("tier") if isinstance(hit, dict) else "") or "").strip().lower()
    if recorded:
        return recorded in want
    return any(norm_name.endswith(_norm(t)) for t in want)


def _detect_impl(model, engine):
    """Match a recipe to an on-disk artifact: exact identity first, else same
    model family filtered by format/quant. Returns (detection, reason)."""
    if not model:
        return None, "no such model in the catalog"

    items = SCAN.get("items") or {"gguf": {}, "snapshots": {}}
    r = model["recipes"].get(engine, {})
    dl = r.get("download", {})
    pool = items["gguf"] if dl.get("kind") == "file" else items["snapshots"]
    # dl.name may carry a repo subdirectory ("dir/file.gguf"); the scan pool
    # is keyed by basename only
    want = Path(dl["name"]).name.lower() if dl.get("name") else ""
    keys = [_norm(k) for k in (_as_list(dl.get("match"))
                               or _as_list(dl.get("search"))
                               or _as_list(dl.get("name"))
                               or _as_list(r.get("search_name"))
                               or _as_list((dl.get("repo") or r.get("source_model") or "").split("/")[-1]))]
    keys = [k for k in keys if k]
    # identities that count as an EXACT match even without download.name:
    # the recipe's own destination dir / search string / repo basename
    # (audit M1 — the spurious "variant" warning)
    ident = {_norm(x) for x in
             (_as_list(dl.get("dest")) + _as_list(dl.get("search")) + _as_list(dl.get("name"))
              + _as_list(dl.get("exact")) + _as_list(r.get("search_name"))
              + [str(dl.get("repo") or "").split("/")[-1]]
              + _as_list(r.get("source_model") if not str(r.get("source_model") or "").startswith("http") else "")) if x}
    want_quant = dl.get("quant_method")  # quant-pinned recipe (audit M2)
    # a tier-pinned recipe serves the tiers its artifact may record (the
    # current name and the earlier names it was published under)
    want_tiers = _recipe_tiers(r)

    def wrap(name, hit, exact):
        path = hit if isinstance(hit, str) else hit["path"]
        ctx = None if isinstance(hit, str) else hit.get("ctx")
        p = Path(path)
        # mount the artifact's own directory, not the whole scan root
        mount = p.parent if p.is_file() else p
        try:
            size = hit.get("size_mib") if isinstance(hit, dict) else None
            if size is None:
                size = round(p.stat().st_size / 1048576, 1) if p.is_file() \
                    else _dir_size_mib(str(p))
        except (OSError, AttributeError):
            size = None
        det = {"path": path, "ctx": ctx, "mount_root": str(mount),
               "found_name": name, "variant": not exact, "size_mib": size}
        if isinstance(hit, dict) and hit.get("hf_repo_dir"):
            det["hf_repo_dir"] = hit["hf_repo_dir"]
        return det

    # direct path check from recipe (for custom/pinned local models);
    # relative paths are never resolved against the cwd (audit L5)
    for direct_k in ("gguf", "model_path", "source_model"):
        val = r.get(direct_k)
        if val and not str(val).startswith("http") \
                and (str(val).startswith(("~", "/")) or Path(str(val)).is_absolute()):
            dp = Path(val).expanduser()
            if dp.exists():
                if dp.is_dir():
                    try:
                        files = [p.name.lower() for p in dp.iterdir() if p.is_file()]
                    except OSError:
                        continue
                    if not any(n.endswith((".safetensors", ".bin")) for n in files):
                        continue
                    actual_quant = read_quant_method(dp)
                    if want_quant and actual_quant and actual_quant != str(want_quant).lower():
                        return None, (f"incompatible: recipe path {dp} holds {actual_quant} weights, "
                                      f"this recipe pins {str(want_quant).lower()}")
                cfg_f = dp / "config.json" if dp.is_dir() else None
                c_val = read_ctx_from_config(cfg_f) if cfg_f and cfg_f.is_file() else r.get("ctx")
                akind = "openvino" if engine == "openvino" else ("exl3" if engine == "exl3" else "vllm")
                return wrap(dp.name, str(dp) if dp.is_file() else {"path": str(dp), "ctx": c_val, "kind": akind}, True), ""

    # exact identities: download.name, then every name download.exact lists (a
    # tier also published under an earlier name). A folder is only trusted as
    # far as its own record agrees: one named after a served tier whose
    # checkpoint records another is passed over, not served.
    for exact_name in ([want] if want else []) + [str(x).lower() for x in _as_list(dl.get("exact"))]:
        if exact_name in pool and (not want_tiers
                                   or _tier_matches(pool[exact_name], _norm(exact_name), want_tiers)):
            return wrap(exact_name, pool[exact_name], True), ""
    prefer = [_norm(p) for p in _as_list(dl.get("prefer"))]
    exclude = [_norm(x) for x in _as_list(dl.get("exclude")) if _norm(x)]
    cands = []
    near = []  # family artifacts that exist on disk but cannot serve this recipe
    for name, hit in pool.items():
        nn = _norm(name)
        family = bool(keys and any(k in nn for k in keys))
        if dl.get("kind") != "file" and isinstance(hit, dict):
            eng_kind = {"openvino": "openvino", "exl3": "exl3"}.get(engine, "vllm")
            if hit.get("kind") and hit.get("kind") != eng_kind:
                if family:
                    near.append(f"\"{name}\" is a {hit['kind']} artifact, this engine serves {eng_kind}")
                continue
            # quant-pinned recipes never match an artifact whose recorded
            # quantization method differs (audit M2). An artifact that does
            # not record one falls through to the prefer/exclude filters.
            if want_quant and hit.get("quant_method") \
                    and hit["quant_method"] != str(want_quant).lower():
                if family:
                    near.append(f"\"{name}\" is {hit['quant_method']}, this recipe pins {str(want_quant).lower()}")
                continue
            # a tier-pinned recipe never takes a checkpoint of another tier
            if want_tiers and not _tier_matches(hit, nn, want_tiers):
                if family:
                    near.append(f"\"{name}\" is tier {hit.get('tier') or 'unrecorded'}, this recipe serves "
                                + "/".join(_tier_names(r)))
                continue
        if name.startswith("mmproj"):
            continue  # vision sidecar is never the model itself
        # speculative-decoding draft sidecars (DFlash/MTP) are never the
        # serving artifact — a 1 GB draft must not satisfy a 20 GB model
        want_norm = _norm(want or _first_nonempty(*_as_list(dl.get("search"))) or "")
        if ("dflash" in nn or "draft" in nn) and "dflash" not in want_norm and "draft" not in want_norm:
            if family:
                near.append(f"\"{name}\" is a speculative-decoding draft sidecar, not the serving artifact")
            continue
        if prefer and not any(p in nn for p in prefer):
            if family:
                near.append(f"\"{name}\" is not one of the artifact formats this recipe serves")
            continue  # right model, wrong artifact format for this engine
        if any(x in nn for x in exclude):
            if family:
                near.append(f"\"{name}\" is a sibling artifact another recipe owns (recipe excludes it)")
            continue
        if family:
            score = sum(1 for p in prefer if p and p in nn) - len(nn) / 1000.0
            cands.append((score, name, hit))
    if cands:
        cands.sort(key=lambda t: (-t[0], t[1]))
        _, name, hit = cands[0]
        exact = (name == want) if want else (_norm(name) in ident)
        return wrap(name, hit, exact), ""
    if near:
        return None, "incompatible: " + "; ".join(dict.fromkeys(near))
    return None, "not downloaded"


def detect(model, engine):
    """Match a recipe to an on-disk artifact (None when nothing matches)."""
    return _detect_impl(model, engine)[0]


def detect_status(model, engine):
    """(detection, reason) for the library's local/download/incompatible state.
    reason is "" when detected, "incompatible: …" when a family artifact
    exists on disk but no variant satisfies the recipe, "not downloaded"
    when nothing matching is on disk."""
    return _detect_impl(model, engine)


# recipe kind -> the settings key its engine checkout lives under, and what
# the key should point at (the native engines are never shipped by the launcher)
KIND_SETTINGS = {
    "xestrata": ("xestrata_root", "your XeStrata checkout folder"),
    "strata": ("strata_root", "your Strata checkout folder"),
    "strata-hy4": ("strata_hy4_root", "your Strata v0.2.20 checkout folder"),
    "vllm-native": ("vllm_venv", "your vLLM XPU venv folder (containing bin/vllm)"),
}


def recipe_needs(model, engine, det=None):
    """Settings this recipe needs that the user has not provided yet.

    [{setting, hint}] — empty when the recipe is ready to launch or download:
    * a native-engine recipe needs its checkout setting (xestrata_root,
      strata_root) when unset, and an xe-serve recipe needs the xe-serve
      program (found, or named by xeserve_bin);
    * a recipe with no download repo, no direct artifact path and nothing
      detected on disk needs the model's location — `model_path` via
      recipe_overrides, or its folder added to the model folders.
    This is the dry-run "recipe needs …" warning made cheap and queryable,
    so the library can show "setup" before a launch is attempted.
    """
    if not model:
        return []
    recipe = (model.get("recipes") or {}).get(engine) or {}
    out = []
    setting = KIND_SETTINGS.get(str(recipe.get("kind") or ""))
    if setting and not str(catalog.SETTINGS.get(setting[0]) or "").strip():
        out.append({"setting": setting[0], "hint": setting[1]})
    if str(recipe.get("kind") or "") == "xeserve":
        # xe-serve has no container to fall back on: its program is required,
        # and the same lookup the builder uses says whether this host has it
        from .builders.xeserve import xeserve_binary  # lazy: builders import scan
        binary, problem = xeserve_binary()
        if binary is None:
            out.append({"setting": "xeserve_bin", "hint": (problem + " — ") if problem else
                        ("the xe-serve program: install it at ~/.local/bin/xe-serve, put it on PATH, "
                         "or set its path here — ")})
    if not det:
        dl = recipe.get("download") or {}
        has_direct = any(
            str(recipe.get(k) or "").strip() and not str(recipe.get(k)).startswith("http")
            for k in ("gguf", "model_path", "source_model"))
        if not dl.get("repo") and not has_direct:
            out.append({"setting": "model_path",
                        "hint": "where the model files are — set model_path in "
                                "recipe_overrides, or add their folder to the model folders"})
    return out


def resolve_ctx(model, engine, det):
    """Default context: the recipe's tested value, never above the model's own
    limit (config.json on disk) or the engine ceiling (ctx_max)."""
    r = model["recipes"].get(engine, {})
    cap = r.get("ctx_max")
    disk = (det or {}).get("ctx")
    if r.get("ctx"):
        v, source = r["ctx"], r.get("ctx_note", "cookbook recipe")
        if r.get("kind") != "ovms" and disk and disk < v:
            # OVMS manages KV internally, its IR config is not a limit
            v, source = disk, "config.json on disk"
    elif disk:
        v, source = disk, "config.json on disk"
    else:
        v, source = 32768, "launcher default"
    if cap:
        v = min(v, cap)
    return {"value": v, "source": source}


def _resolve_draft(val):
    """draft_model may be a host path (with ~) or a bare artifact basename that
    resolves through the last disk scan — so recipes stay machine-agnostic."""
    if not val:
        return None
    p = Path(str(val)).expanduser()
    if p.exists():
        return str(p)
    if p.is_absolute() or "/" in str(val) or "\\" in str(val):
        return None  # explicit path that does not exist — do not guess
    hit = (SCAN.get("items") or {}).get("gguf", {}).get(str(val).lower())
    if isinstance(hit, str):
        return hit
    if isinstance(hit, dict):
        return hit.get("path")
    return None


def _find_draft_dir(recipe):
    """Locate a speculative-draft model dir for container mounts.

    recipe["draft"] may hold an absolute "path" or a "search" fragment matched
    (case-insensitive, depth-limited) against configured scan roots. The dir
    must look like a model dir — config.json plus weights — or it is skipped."""
    spec = recipe.get("draft") or {}
    raw = str(spec.get("path") or "").strip()
    if raw:
        p = Path(raw).expanduser()
        return str(p) if p.is_dir() else None
    want = str(spec.get("search") or "").lower()
    if not want:
        return None

    def looks_like_model(d):
        try:
            names = {f.name for f in d.iterdir()}
        except OSError:
            return False
        return "config.json" in names and any(
            n.endswith((".safetensors", ".bin", ".gguf")) for n in names)

    for root in scan_roots():
        stack = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > 4:
                continue
            try:
                if cur.is_dir() and want in cur.name.lower() and looks_like_model(cur):
                    return str(cur)
                for child in cur.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        stack.append((child, depth + 1))
            except OSError:
                continue
    return None
