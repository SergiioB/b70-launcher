"""Build a native ``xe-serve serve`` command.

The launcher neither builds nor ships xe-serve: it runs the user's own binary
and a checkpoint folder that is already on disk. The binary is the
``xeserve_bin`` setting (an absolute path in settings-override.json), else
``~/.local/bin/xe-serve``, else ``xe-serve`` on ``PATH``. Nothing here talks
to a GPU or the network: every path comes from the model scan, and the
artifact's own ``config.json`` says which tier it is (a checkpoint is never
identified by its folder name alone).

Flags come in two groups. The base flags exist in every build this launcher
supports and are always emitted. The optional ones arrived later, and xe-serve
exits on a flag it does not know ("Unknown CLI flag"), so each is emitted only
when the installed binary lists it in its own usage text — ``xe-serve --help``
returns before any device is opened, so asking costs no GPU time. A flag the
caller passes in ``--extra`` is never duplicated: the engine keeps the last
value of a repeated flag, so the caller's copy wins outright.

Devices are selected with ``ZE_AFFINITY_MASK`` and addressed relative to it
(0..n-1), the convention of every native engine in this launcher: the mask
hides the cards that were not selected, so the engine's device numbers do not
depend on how this machine orders its render nodes.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import common
from .. import catalog, scan
from ..paths import IS_WIN

ENGINE = "xe-serve"
DEFAULT_BIN = "~/.local/bin/xe-serve"
MAX_CONCURRENT = 8       # the engine's slot pool: --max-concurrent 1..8
MAX_DRAFT_K = 7          # --dflash-k / --draft-k 1..7

# Flags that only a later xe-serve build knows; see the module docstring.
OPTIONAL_FLAGS = ("--loop", "--loop-depth", "--prefix-cache-mb", "--bf16-head", "--api-key",
                  "--vision", "--no-vision", "--no-mtp", "--vram-cap", "--reasoning-effort")

# Thinking effort as the request field ``reasoning_effort`` understands it. The
# engine's own levels are off / low / high / xhigh (``medium`` is its ``high``);
# ``high`` is what it applies when a request says nothing.
EFFORT_LEVELS = {"off": "off", "none": "off", "low": "low", "medium": "high", "high": "high",
                 "xhigh": "xhigh"}
EFFORT_DEFAULT = "high"

# Host n-gram (PLE) tables the engine loads, in the order it tries them inside a
# checkpoint folder. The half-size table's other spelling is listed too: the
# engine does not look for it, so the launcher passes it when it finds it.
NGRAM_TABLES = ("ngram_int8_row128.bin", "ngram_lm4_row128.bin", "ple_ngram_lm4.bin",
                "ngram_bf16.bin", "ngram_int4_had128.bin")
SHARED_NGRAM_TABLES = ("ngram_int8_row128.bin", "ngram_lm4_row128.bin", "ple_ngram_lm4.bin")
LM4_TABLES = ("ngram_lm4_row128.bin", "ple_ngram_lm4.bin")
BUNDLED_VISION = "qwen4_vision.safetensors"
LOOP_MARKER = "loop_adapter_mlx.json"
LOOP_LEGACY_MARKER = "ckpt_best.json"

_FLAG_CACHE = {}  # (binary, mtime_ns, size) -> flags its usage text lists, or None


def xeserve_binary():
    """``(path or None, problem or "")``: the xe-serve program a launch runs.

    A configured path that is not an executable file is never replaced by
    another copy found elsewhere: the setting names the binary the user chose,
    so its problem is reported instead (an absolute path is required — a
    relative one would resolve against whatever folder the daemon runs in)."""
    raw = str(catalog.SETTINGS.get("xeserve_bin") or "").strip()
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            return None, f'setting "xeserve_bin" must be an absolute path, not {raw!r}'
        if not _executable(p):
            why = "does not exist" if not p.exists() else "is not an executable file"
            return None, f'setting "xeserve_bin" points at {p}, which {why}'
        return str(p), ""
    default = Path(DEFAULT_BIN).expanduser()
    if _executable(default):
        return str(default), ""
    found = shutil.which(ENGINE)
    return (found, "") if found and _executable(Path(found)) else (None, "")


def _executable(p):
    try:
        return p.is_file() and os.access(str(p), os.X_OK)
    except OSError:
        return False


def documented_flags(binary):
    """Flags the installed xe-serve lists in its own usage text, or None when
    it could not be asked (it did not start, or did not answer in time). The
    answer is kept per binary and its file stamp, so a poll that rebuilds a
    plan does not start the engine again for each change."""
    try:
        st = os.stat(binary)
    except OSError:
        return None
    key = (str(binary), st.st_mtime_ns, st.st_size)
    if key in _FLAG_CACHE:
        return _FLAG_CACHE[key]
    try:
        # --help returns before any device is opened: the probe uses no GPU
        res = subprocess.run([str(binary), "--help"], capture_output=True, text=True,
                             timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        flags = None
    else:
        found = re.findall(r"--[a-z][a-z0-9-]*", (res.stderr or "") + "\n" + (res.stdout or ""))
        flags = frozenset(found) or None
    _FLAG_CACHE[key] = flags
    return flags


def vision_cost(recipe):
    """What the vision encoder costs, as the recipe states it:
    ``{"vram_mib", "scratch_gib", "ctx_cost": {topology: tokens}, "note"}``, or
    None for a recipe that says nothing (then nothing is claimed)."""
    spec = recipe.get("vision_cost")
    if not isinstance(spec, dict):
        return None
    cost = {"vram_mib": None, "scratch_gib": None, "ctx_cost": {}, "note": ""}
    for key in ("vram_mib", "scratch_gib"):
        value = spec.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            cost[key] = value
    costs = spec.get("ctx_cost")
    if isinstance(costs, dict):
        cost["ctx_cost"] = {k: v for k, v in costs.items()
                            if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v > 0}
    if isinstance(spec.get("note"), str):
        cost["note"] = spec["note"]
    return cost


def _checkpoint_name(recipe):
    dl = recipe.get("download") or {}
    return str(dl.get("dest") or str(dl.get("repo") or "").split("/")[-1]
               or recipe.get("search_name") or "model")


def _has_weight(folder):
    try:
        return any(p.is_file() and p.suffix.lower() in (".safetensors", ".bin", ".gguf")
                   for p in Path(folder).iterdir())
    except OSError:
        return False


def _find_folder(spec, marker):
    """The folder a recipe names for an add-on checkpoint: ``spec["path"]`` (an
    absolute path or ``~``) when it holds ``marker`` and a weight file, else
    the first folder under the model roots whose name contains
    ``spec["search"]`` and does. None when there is none."""
    raw = str(spec.get("path") or "").strip()
    if raw:
        p = Path(raw).expanduser()
        return str(p) if p.is_dir() and (p / marker).is_file() and _has_weight(p) else None
    want = str(spec.get("search") or "").strip().lower()
    if not want:
        return None
    for root in scan.scan_roots():
        stack = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > 4:
                continue
            try:
                if cur.is_dir() and want in cur.name.lower() and (cur / marker).is_file() \
                        and _has_weight(cur):
                    return str(cur)
                stack += [(child, depth + 1) for child in cur.iterdir()
                          if child.is_dir() and not child.name.startswith(".")
                          and child.name not in scan.SKIP_DIRS]
            except OSError:
                continue
    return None


def find_ngram_table(model_dir, recipe):
    """The host n-gram (PLE) table a launch passes as ``--ngram-table``, or
    None when the engine should look by itself.

    An explicit recipe ``ngram_table`` path wins. Then a table inside the
    checkpoint folder, in the engine's own order (its full-size INT8 table
    first, which is the table the checkpoint ships and was measured with).
    Then the shared half-size table kept next to the checkpoints or anywhere
    under the model folders — the engine never finds that one by itself, and
    it is the only table a checkpoint needs when it ships none."""
    raw = str(recipe.get("ngram_table") or "").strip()
    if raw:
        p = Path(raw).expanduser()
        return str(p) if p.is_file() else None
    folder = Path(model_dir)
    for name in NGRAM_TABLES:
        if (folder / name).is_file():
            return str(folder / name)
    for name in SHARED_NGRAM_TABLES:
        for search_hint in ("ple", name.rsplit(".", 1)[0]):
            found = _find_folder({"search": search_hint}, name)
            if found:
                return str(Path(found) / name)
        # Also match any folder under scan roots holding the shared table directly
        for root in scan.scan_roots():
            if (root / name).is_file():
                return str(root / name)
    return None


def _resolve_loop_leaf(root, depth):
    """Return the concrete loop bundle folder containing ``loop_adapter_mlx.json``
    inside ``root`` (either ``root`` itself or ``mlx/default_tD``,
    ``sushi/default_tD``, or ``loop/`` for depth 3), or None."""
    p = Path(root)
    if (p / LOOP_MARKER).is_file() and _has_weight(p):
        return str(p)
    d = int(depth) if depth else 3
    for sub in (f"mlx/default_t{d}", f"sushi/default_t{d}"):
        cand = p / sub
        if (cand / LOOP_MARKER).is_file() and _has_weight(cand):
            return str(cand)
    if d == 3:
        cand = p / "loop"
        if (cand / LOOP_MARKER).is_file() and _has_weight(cand):
            return str(cand)
    return None


def _find_loop_folder(spec, depth):
    """Locate the Looped-Qwen4 add-on leaf folder in ``$XE_SERVE_ADDONS`` /
    ``~/.local/share/xe-serve/addons`` first, then under the launcher's model roots."""
    raw = str(spec.get("path") or "").strip()
    if raw:
        return _resolve_loop_leaf(Path(raw).expanduser(), depth)
    want = str(spec.get("search") or "Looped-Qwen4-35B-A3B").strip()
    addon_env = os.environ.get("XE_SERVE_ADDONS", "").strip()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    addons_dir = (Path(addon_env) if addon_env else
                  (Path(xdg_data) / "xe-serve" / "addons" if xdg_data else
                   Path.home() / ".local" / "share" / "xe-serve" / "addons"))
    cand_addon = addons_dir / want
    if cand_addon.is_dir():
        leaf = _resolve_loop_leaf(cand_addon, depth)
        if leaf:
            return leaf
    want_l = want.lower()
    for root in scan.scan_roots():
        stack = [(root, 0)]
        while stack:
            cur, d = stack.pop()
            if d > 4:
                continue
            try:
                if cur.is_dir() and want_l in cur.name.lower():
                    leaf = _resolve_loop_leaf(cur, depth)
                    if leaf:
                        return leaf
                stack += [(child, d + 1) for child in cur.iterdir()
                          if child.is_dir() and not child.name.startswith(".")
                          and child.name not in scan.SKIP_DIRS]
            except OSError:
                continue
    return None


def loop_limits(adapter_dir):
    """``(most passes trained, its own default passes)`` of a loop adapter, from
    its ``loop_adapter_mlx.json`` (or legacy ``ckpt_best.json``); either is None
    when it does not say."""
    p = Path(adapter_dir)
    doc = None
    for marker in (LOOP_MARKER, LOOP_LEGACY_MARKER):
        if (p / marker).is_file():
            try:
                doc = json.loads((p / marker).read_text())
                break
            except (OSError, ValueError):
                return None, None
    if not isinstance(doc, dict):
        return None, None
    config = doc.get("loop_config") if isinstance(doc.get("loop_config"), dict) else doc

    def count(key):
        value = config.get(key) if isinstance(config, dict) else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    return count("max_trained_passes"), count("num_passes")


def _flag_in(extra, flag):
    """``flag``'s value in a caller's extra tokens, or None when absent."""
    return extra[extra.index(flag) + 1] if flag in extra and extra.index(flag) + 1 < len(extra) else None


def _loopback(host):
    """Whether ``--host`` keeps the server on this computer. ``0.0.0.0`` and
    ``::`` (every interface) do not: they expose it to the network."""
    host = str(host or "").strip().strip("[]").lower()
    return not host or host == "localhost" or host == "::1" or host.startswith("127.")


def _int_or_none(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def build_xeserve(b):
    cfg, recipe, warns = b.cfg, b.recipe, b.warns
    if IS_WIN:
        raise common.BuildError("xe-serve is a native Linux engine (Level Zero); it does not run on Windows.")
    binary, problem = xeserve_binary()
    if problem or binary is None:
        text = problem or ("xe-serve is not installed: put the binary at ~/.local/bin/xe-serve, add it "
                           'to PATH, or set "xeserve_bin" in settings-override.json')
        if not cfg.get("dry_run"):
            raise common.BuildError(text + ".")
        warns.append(text + " — preview only; a real launch is refused until it is fixed.")

    # ---------------------------------------------------------- checkpoint
    det = b.det or {}
    model_dir = str(det.get("path") or "")
    if not model_dir:
        # preview: where a launcher download puts the checkpoint
        models_dir = cfg.get("models_dir") or catalog.SETTINGS.get("models_dir", "~/models")
        model_dir = str(Path(models_dir).expanduser() / _checkpoint_name(recipe))
        warns.append("checkpoint not detected on disk — preview assumes it at "
                     f"{model_dir}; a real launch needs it there (download it or add its folder to the "
                     "model folders list).")
    elif Path(model_dir).is_file():
        raise common.BuildError(f"xe-serve loads a checkpoint folder, not a single file: {model_dir}")
    model_dir = str(Path(model_dir))
    tier = str(recipe.get("tier") or "").strip()
    tiers = scan._recipe_tiers(recipe)
    found_tier = scan.read_tier(model_dir) if det.get("path") else None
    if tiers and found_tier and found_tier.lower() not in tiers:
        raise common.BuildError(
            f"the checkpoint at {model_dir} records tier {found_tier}, and this recipe serves "
            f"{'/'.join(scan._tier_names(recipe))}: xe-serve refuses weights it does not know. Pick the "
            f"{found_tier} recipe, or point a model folder at the {tier} download.")
    if tiers and det.get("path") and not found_tier:
        warns.append(f"the checkpoint at {model_dir} records no tier in config.json; the engine checks "
                     "the tensor formats itself when it loads.")
    if found_tier and tier and found_tier.lower() != tier.lower():
        warns.append(f"the checkpoint records tier {found_tier}: an earlier name this recipe also serves "
                     f"(now {tier}).")

    # ------------------------------------------------------------ options
    for key in ("mtp", "loop", "vision"):
        if cfg.get(key) is not None and not isinstance(cfg[key], (bool, str)):
            raise common.BuildError(f"--{key.replace('_', '-')} must be on, off or a path.")
    try:
        concurrent = int(cfg["slots"]) if cfg.get("slots") is not None else int(recipe.get("max_concurrent") or 1)
        loop_depth = int(cfg["loop_depth"]) if cfg.get("loop_depth") is not None else None
    except (TypeError, ValueError):
        raise common.BuildError("--slots, recipe max_concurrent and --loop-depth must be whole numbers.")
    if not 1 <= concurrent <= MAX_CONCURRENT:
        raise common.BuildError(f"xe-serve takes 1 to {MAX_CONCURRENT} parallel requests "
                                f"(--slots, recipe max_concurrent), not {concurrent}.")

    # thinking effort: `off` is the engine's own switch; `high` is its default
    effort = cfg.get("reasoning_effort")
    if effort is None:
        effort = recipe.get("reasoning_effort") or EFFORT_DEFAULT
    effort = str(effort).strip().lower()
    if effort not in EFFORT_LEVELS:
        raise common.BuildError(f"Reasoning effort must be off, low, high or xhigh for xe-serve, not "
                                f"'{effort}'.")
    level = EFFORT_LEVELS[effort]

    # speculative decoding: the built-in MTP head, or a block drafter
    spec = recipe.get("spec") if isinstance(recipe.get("spec"), dict) else {}
    method = str(spec.get("method") or "mtp").lower()
    if method not in ("mtp", "dflash", "dflash2", "none"):
        raise common.BuildError(f"recipe spec.method must be mtp, dflash, dflash2 or none, not {method!r}")
    if cfg.get("draft"):
        method = "dflash"      # --dflash asks for the block drafter whatever the recipe defaults to
    if cfg.get("mtp") is False:
        method = "none"
    draft_dir = None
    if method in ("dflash", "dflash2"):
        draft_dir = scan._find_draft_dir(recipe)
        if draft_dir is None:
            if cfg.get("draft") or str(spec.get("method") or "").lower() in ("dflash", "dflash2"):
                name = (recipe.get("draft") or {}).get("search") or "the recipe names"
                raise common.BuildError(
                    f"the DFlash drafter ({name}) is not on disk: `b70 download {b.model['id']} -e xeserve` "
                    "fetches it with the checkpoint, or add its folder to the model folders.")
            method = "mtp"
            warns.append("DFlash drafter not on disk — serving with the built-in MTP head instead.")
    if method in ("dflash", "dflash2") and concurrent > 1:
        # the engine refuses a drafter with more than one stream
        warns.append("DFlash serves one request at a time: parallel requests set to 1.")
        concurrent = 1
    k = _int_or_none(spec.get("k"))
    if method == "mtp" and k is None:
        k = 1
    if method in ("dflash", "dflash2") and k is not None and not 1 <= k <= MAX_DRAFT_K:
        raise common.BuildError(f"recipe spec.k must be 1..{MAX_DRAFT_K} for a drafter, not {k}.")
    if method == "mtp" and not 0 <= k <= 7:
        raise common.BuildError(f"recipe spec.k must be 0..7 for the MTP head, not {k}.")

    listed = documented_flags(binary) if binary else None

    def optional(flag, what):
        """A later-build flag is emitted only when the engine documents it."""
        if binary is None:
            return True   # a preview without a binary shows the whole intended command
        if listed is None:
            warns.append(f"could not read this xe-serve build's usage text, so {flag} was left out: "
                         f"{what} is off for this launch.")
            return False
        if flag not in listed:
            warns.append(f"this xe-serve build does not list {flag}: {what} is off for this launch "
                         "(update xe-serve to use it).")
            return False
        return True

    # -------------------------------------------------------------- loop
    loop_spec = recipe.get("loop") if isinstance(recipe.get("loop"), dict) else {}
    loop_dir = None
    depth = None
    if cfg.get("loop") and optional("--loop", "the looped adapter"):
        want_depth = loop_depth if loop_depth is not None else (_int_or_none(loop_spec.get("depth")) or 3)
        given = cfg["loop"]
        if isinstance(given, str):
            p = Path(given.strip()).expanduser()
            if not p.is_dir():
                raise common.BuildError(f"--loop {given}: no such folder.")
            leaf = _resolve_loop_leaf(p, want_depth)
            if leaf is None:
                raise common.BuildError(
                    f"--loop {p}: no {LOOP_MARKER} there or in mlx/default_t{want_depth}/, "
                    "so it is not a looped-adapter checkpoint.")
            loop_dir = leaf
        else:
            loop_dir = _find_loop_folder(loop_spec, want_depth)
        if loop_dir is None:
            where = loop_spec.get("search") or "the looped adapter"
            raise common.BuildError(
                f"the looped adapter ({where}) is not on disk. Run `xe-serve addon install loop` "
                "(or download " + (loop_spec["repo"] if loop_spec.get("repo") else "its repository") +
                " into a model folder), or pass its folder: --loop <folder>.")
        most, trained = loop_limits(loop_dir)
        depth = loop_depth if loop_depth is not None else (trained or _int_or_none(loop_spec.get("depth")) or 3)
        allowed = [d for d in loop_spec.get("depths", []) if _int_or_none(d)] if isinstance(loop_spec.get("depths"), list) else None
        if allowed and depth not in allowed:
            raise common.BuildError(f"--loop-depth must be {' or '.join(map(str, allowed))} for this "
                                    f"adapter, not {depth}.")
        if most is not None and depth > most:
            raise common.BuildError(f"--loop-depth {depth} is above the {most} passes the adapter at "
                                    f"{loop_dir} was trained for.")
        if concurrent > 1:
            warns.append("Looped adapter serves one request at a time: parallel requests set to 1.")
            concurrent = 1
        if not optional("--loop-depth", "the loop depth"):
            depth = None
    elif loop_depth is not None:
        raise common.BuildError("--loop-depth needs --loop.")

    # ------------------------------------------------------------ vision
    vision = recipe.get("vision") if cfg.get("vision") is None else cfg["vision"]
    if isinstance(vision, str) and not vision.strip():
        vision = False
    vision_dir = None
    if vision:
        if isinstance(vision, str):
            raw = vision
        else:
            bundled = Path(model_dir) / BUNDLED_VISION
            raw = str(bundled) if bundled.is_file() else str(catalog.SETTINGS.get("xeserve_vision") or "").strip()
        p = Path(raw).expanduser()
        if not raw:
            raise common.BuildError(
                "Vision needs the vision-encoder checkpoint: pass `--vision <path>`, place "
                f"{BUNDLED_VISION} inside the model folder, or set "
                '"xeserve_vision" in settings-override.json to its folder or file.')
        if not p.is_absolute():
            raise common.BuildError(f"the vision-encoder path must be absolute, not {raw!r}.")
        if not p.exists():
            raise common.BuildError(f"the vision-encoder checkpoint {p} does not exist.")
        if optional("--vision", "the vision encoder"):
            vision_dir = str(p)
    cost = vision_cost(recipe) or {"vram_mib": None, "scratch_gib": None, "ctx_cost": {}, "note": ""}
    vision_info = None
    if vision_dir:
        topology = common.topology_key(b.selected_devices())
        ctx_cost = cost["ctx_cost"].get(topology) if topology else None
        fit = common.ctx_fit(recipe, b.selected_devices())
        ctx_cap = None
        if ctx_cost and fit:
            # the encoder's VRAM is KV the fit counted: with it on, the most
            # context these cards hold is the fit less that many tokens
            room = max(512, fit[0] - ctx_cost)
            ctx_cap = room
            if b.fit_from_table:
                # preserve any display-card reduction already applied in Bld.__init__
                base = min(b.ctx, fit[0])
                b.ctx = max(512, base - ctx_cost)
                b.ctx_source += f", {ctx_cost:,} tokens less for the vision encoder"
            elif b.ctx > room:
                warns.append(f"context lowered from {b.ctx:,} to {room:,} for the vision encoder.")
                b.ctx, b.ctx_source = room, f"fit for these cards with vision, {room:,}"
            if b.ctx_safe_fit is not None:
                b.ctx_safe_fit = max(512, b.ctx_safe_fit - ctx_cost)
        elif ctx_cost:
            warns.append(f"With the vision encoder on, about {ctx_cost:,} tokens less fit on these "
                         "cards than the same launch without it.")
        vision_info = {"on": True, "path": vision_dir, "vram_mib": cost["vram_mib"],
                       "scratch_gib": cost["scratch_gib"], "ctx_cost": ctx_cost,
                       "ctx_cap": ctx_cap, "note": cost["note"]}
        if cost["note"]:
            warns.append(f"Vision on: {cost['note']}")

    if loop_dir:
        eff_d = depth if depth is not None else 3
        kv_map = loop_spec.get("kv_bytes_per_token") if isinstance(loop_spec.get("kv_bytes_per_token"), dict) else {}
        extra_kv = kv_map.get(str(eff_d))
        if extra_kv and b.fit_from_table:
            tp_n = max(1, len(b.gpus))
            base_kv = 25984 if tp_n == 1 else 13184
            eff_extra = int(extra_kv) if tp_n == 1 else max(1, int(extra_kv) // tp_n + 256)
            scaled = max(4096, int(b.ctx * base_kv / (base_kv + eff_extra)) - 12288)
            scaled = (scaled // 16384) * 16384 if scaled >= 65536 else (scaled // 4096) * 4096
            if scaled < b.ctx:
                b.ctx = max(4096, scaled)
                b.ctx_source += f", lowered to {b.ctx:,} for --loop T={eff_d}"

    # ------------------------------------------------------------ tokens
    tokens = [binary or ENGINE, "serve"]

    def add(flag, *values):
        """Append ``flag values`` unless the caller passed the flag in --extra."""
        if flag not in b.extra:
            tokens.extend([flag] + [str(v) for v in values])

    add("--model", model_dir)
    add("--served-model-name", recipe.get("served_model_name") or Path(model_dir).name)
    table = find_ngram_table(model_dir, recipe) if det.get("path") else None
    if table:
        add("--ngram-table", table)
    elif det.get("path") and "--ngram-table" not in b.extra:
        warns.append("no PLE n-gram table found with the checkpoint or under the model folders: xe-serve "
                     "refuses to load without one. The checkpoint download ships ngram_int8_row128.bin; "
                     "the half-size table is published separately.")

    # devices: the mask hides unselected cards, so the engine sees 0..n-1
    if len(b.gpus) > 1:
        add("--tp", len(b.gpus))
        add("--devices", ",".join(str(i) for i in range(len(b.gpus))))
    else:
        add("--device", "0")

    add("--max-seq", b.ctx)
    add("--max-concurrent", concurrent)

    if method == "dflash":
        add("--dflash", draft_dir)
    elif method == "dflash2":
        add("--dflash2", draft_dir)
        lm_head = str((recipe.get("draft") or {}).get("lm_head") or "").strip()
        if lm_head:
            add("--dflash2-lmhead", str(Path(draft_dir) / lm_head))
    if method in ("dflash", "dflash2"):
        add("--dflash-k" if method == "dflash" else "--draft-k", k)
    elif method == "mtp":
        add("--mtp-k", k)

    if loop_dir:
        eff_d = depth if depth is not None else 3
        add("--loop", loop_dir)
        if depth is not None:
            add("--loop-depth", depth)
        warns.append(
            f"Looped adapter (experimental): {loop_dir} at T={eff_d} "
            f"(~0.2 GiB + {'16.5' if eff_d == 3 else '8.25'} KiB/tok VRAM, "
            f"{'~half' if eff_d == 3 else '~0.7x'} decode speed).")
    if vision_dir:
        add("--vision", vision_dir)
    elif "--vision" not in b.extra and "--no-vision" not in b.extra:
        # Always be explicit when vision is off so a bundled qwen4_vision.safetensors
        # never auto-loads against a text-only context fit budget.
        if binary is None or (listed and "--no-vision" in listed):
            tokens.append("--no-vision")

    effort_via_gateway = False
    if level == "off":
        add("--no-think")
    elif level != EFFORT_LEVELS[EFFORT_DEFAULT] and "--reasoning-effort" not in b.extra:
        if binary is None or (listed and "--reasoning-effort" in listed):
            add("--reasoning-effort", level)
        else:
            # no server-wide switch on this build: the gateway names the level
            # on each request it meters (see gateway._apply_effort)
            effort_via_gateway = True
            why = ("could not read this xe-serve build's usage text, so --reasoning-effort was left out"
                   if listed is None else "this xe-serve build lists no --reasoning-effort")
            warns.append(f"{why}; effort '{level}' is set by the launcher's gateway on the requests it "
                         "meters, while an agent routed straight to the engine gets the engine's own "
                         "default (high).")

    if b.prefix_cache and recipe.get("prefix_cache_mb") is not None:
        cache_mib = _int_or_none(recipe["prefix_cache_mb"])
        if cache_mib is None or cache_mib <= 0:
            raise common.BuildError("recipe prefix_cache_mb must be a whole number of MiB above 0.")
        if optional("--prefix-cache-mb", "the prefix cache"):
            add("--prefix-cache-mb", cache_mib)
    if recipe.get("bf16_head") and optional("--bf16-head", "the BF16 output head"):
        add("--bf16-head")

    host = _flag_in(b.extra, "--host")
    if host is not None and not _loopback(host):
        warns.append(f"--host {host} exposes the server to the network: pair it with --api-key "
                     "(a build that takes --api-key refuses a non-loopback host without one).")
    add("--host", "127.0.0.1")
    add("--port", b.port)
    tokens += list(recipe.get("fixed_flags", [])) + b.extra

    env = common.device_env(b.gpus)
    for k, v in (recipe.get("env") or {}).items():
        if not re.fullmatch(r"XE_[A-Z0-9_]+", str(k)):
            raise common.BuildError(f"recipe env {k} is not an XE_* engine setting")
        if isinstance(v, (dict, list)) or v is None or "\n" in str(v):
            raise common.BuildError(f"recipe env {k} must be a single-line value")
        env[k] = str(v)
    env.update(b.extra_env)

    serving = "no speculation" if method == "none" else (
        f"{method} drafting" if method in ("dflash", "dflash2") else f"MTP-{k}")
    effort_note = f"{level} (via gateway)" if effort_via_gateway else level
    warns.append(f"xe-serve {found_tier or tier or 'checkpoint'} on {len(b.gpus)} card(s) at {b.ctx:,} "
                 f"context · {serving} · effort {effort_note} · parallel requests {concurrent}.")
    return {"tokens": tokens, "env": env, "cname": "",
            "served_name": recipe.get("served_model_name") or Path(model_dir).name,
            "native": True, "docker_sock": "", "effective_binary": binary or ENGINE,
            "ctx_safe_fit": b.ctx_safe_fit, "vision": vision_info}
