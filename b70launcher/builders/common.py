"""Shared builder plumbing: validation, device selection, command rendering."""
import os
import re
import shlex
from pathlib import Path

from .. import catalog, hardware, launch_errors, scan
from ..paths import IS_WIN

# env var names a user-supplied extra_env must not set — they can redirect code
# loading or process startup inside the launched engine/container
BLOCKED_ENV = re.compile(
    r"(?:LD_.*|BASH_ENV|ENV|SHELLOPTS|BASHOPTS|GLOBIGNORE|PROMPT_COMMAND|"
    r"PYTHON.*|PERL5.*|RUBYLIB|NODE_OPTIONS|IFS|PATH|HOME|USER|SHELL|TERM)$")

ENGINES = ("openvino", "vllm", "llamacpp", "exl3", "strata")

# Recipe kinds that run as a process on this PC and never need Docker: the
# preflight's Docker blockers do not apply to them (hardware.blockers_by_kind
# keeps the "native" set), and --native / --docker are not an error for them.
NATIVE_KINDS = ("xestrata", "vllm-native", "xeserve")

# Context ceiling when a recipe names none. The XeStrata recipes legitimately
# go past the 256K house default (see max_ctx).
HOUSE_CTX_MAX = 262144
XESTRATA_CTX_MAX = 350000


def max_ctx(recipe):
    """Largest context a recipe accepts: its own ``ctx_max`` (a recipe may
    raise the house default: XeStrata's 350K, a 1M-native checkpoint), else
    the house ceiling. One rule for the builder and the CLI's range check."""
    kind = str(recipe.get("kind") or "")
    house = XESTRATA_CTX_MAX if kind == "xestrata" else HOUSE_CTX_MAX
    try:
        return max(int(recipe.get("ctx_max") or 0), house)
    except (TypeError, ValueError):
        return house


# Card classes a recipe's ``ctx_fit`` table is keyed by. The B70 is the card
# this launcher identifies by PCI ID; the others are named by visible memory,
# which is what a context fit depends on (such cards resolve a preview's
# default, and are still refused for a real launch: see gpu_not_b70).
CARD_CLASSES = (("b70", 30 * 1024), ("b60", 20 * 1024), ("b50", 14 * 1024), ("b580", 10 * 1024))


def card_class(device):
    """``b70`` / ``b60`` / ``b50`` for one preflight device, or None."""
    if device.get("b70"):
        return "b70"
    mib = device.get("vram_total_mib") or 0
    try:
        mib = float(mib)
    except (TypeError, ValueError):
        return None
    return next((name for name, floor in CARD_CLASSES if mib >= floor), None)


def topology_key(devices):
    """``<count>x<class>`` for cards of one kind (``2xb70``), else None: no
    cards, an unclassifiable card, or a mix has no row in any fit table."""
    devices = list(devices)
    classes = {card_class(d) for d in devices}
    if not devices or len(classes) != 1 or None in classes:
        return None
    return f"{len(devices)}x{classes.pop()}"


def fit_table(recipe, field="ctx_fit"):
    """A recipe's context-per-card-set table as ``{topology: tokens}``, or {}
    when it has none a launch may use. Every row must name a topology and a
    whole, positive context; anything else ignores the whole table (a recipe
    is data, not code). ``ctx_fit`` holds the defaults; ``ctx_fit_safe`` the
    contexts that fit with room to spare (the low end of a measured range)."""
    table = recipe.get(field)
    if not isinstance(table, dict) or not table:
        return {}
    out = {}
    for key, value in table.items():
        if not isinstance(key, str) or not re.fullmatch(r"[1-8]x[a-z0-9]{2,8}", key):
            return {}
        if isinstance(value, bool) or not isinstance(value, int) or value < 512:
            return {}
        out[key] = value
    return out


def ctx_fit(recipe, devices):
    """The context a recipe's ``ctx_fit`` table gives for exactly these cards:
    ``(tokens, source, safe)``, or None when the table cannot say.

    ``safe`` is the ``ctx_fit_safe`` row for the same cards (the context that
    fits with room to spare), or None. A row for this card combination is
    used as is. Cards the table has no row for get its smallest listed fit —
    never more than a listed card holds — and say so; with no cards known the
    recipe's own ``ctx`` stays the default."""
    table = fit_table(recipe)
    devices = [d for d in devices if isinstance(d, dict)]
    if not table or not devices:
        return None
    key = topology_key(devices)
    if key in table:
        return table[key], f"max-fitting context for {key}", fit_table(recipe, "ctx_fit_safe").get(key)
    return min(table.values()), "smallest context the recipe lists for any card set", None


# KV dtypes vLLM accepts on this stack
KV_VLLM = ("fp8", "fp8_e4m3", "fp8_e5m2", "fp16", "bf16", "auto")
KV_LLAMACPP = ("q8_0", "q5_0/q4_1", "q8_0/q4_1", "f16")


class BuildError(Exception):
    """Reject the launch with a user-readable message."""


def inner_port(recipe, default):
    """The port the server listens on inside its container: the recipe's
    ``inner_port``, else ``default``. A value that is not a TCP port refuses
    the build here, instead of failing as an opaque `docker run` error (or a
    500) later."""
    value = recipe.get("inner_port", default)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise BuildError(f"The recipe's inner_port {value!r} is not a TCP port (1-65535).")
    return value


def isolation(native, docker_sock, image):
    """Where a launch runs and what it can touch on this PC, in plain words.

    Containers isolate the user-space stack (Python, oneAPI, Level Zero);
    nothing isolates the kernel or the GPU driver: every engine uses the
    host's `xe` driver. The EXL3 route runs its own dockerd, which sudo
    starts once and which adds a network bridge with a NAT rule."""
    if native:
        return {"where": "host",
                "summary": "Runs directly on this PC",
                "detail": f"Starts {image or 'the engine'} with your own installed Python packages and GPU runtime "
                          "(oneAPI / Level Zero). No container separates it from your system."}
    if docker_sock:
        return {"where": "container",
                "summary": "Runs in a container (separate Docker daemon)",
                "detail": f"Image {image or 'pinned by the recipe'}. The first launch starts a second dockerd with sudo "
                          "and adds the network bridge b70-exl3-br0 (172.31.77.1/24) with a NAT rule."}
    return {"where": "container",
            "summary": "Runs in a container",
            "detail": f"Image {image or 'pinned by the recipe'}. Your system Python and libraries are not touched; "
                      "the container gets only the selected GPU and read-only model files. "
                      "The kernel and GPU driver are always the host's."}


def rid_for(cfg):
    """Tracked-server key; sanitized — it is also used in log filenames and
    container labels. Single authority (runtime + labels share it)."""
    rid = f"{cfg.get('model_id') or cfg.get('model')}-{cfg.get('engine')}-{cfg.get('port') or 8000}"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", rid)


def cname_for(model_id, kind, port):
    """Container name, port-qualified: two servers of the same recipe on
    different ports must never collide (audit H3)."""
    base = re.sub(r"[^a-z0-9_.-]", "-", f"b70-{model_id}-{kind}-{int(port)}".lower())
    return base.strip("-")


# Docker's default, for `docker run` as for everything else, is to download an
# image the store does not have. A launch never lets it: the image is checked,
# copied and proved first, and the launch's own question (`--pull`, the app's
# button) is the only way one arrives. Without this, an image that is missing at
# run time — a copy without a digest, a tag removed between the presence check
# and the run, any race — is pulled silently, and a `b70-local/…` name would even
# resolve on Docker Hub, where anyone may register that namespace. With it the
# run fails instead, and nothing is downloaded behind the user's back.
PULL_NEVER = "--pull=never"       # needs Docker >= 20.10 on the host


def run_head(cname, docker_sock=""):
    """The head of every `docker run` this launcher builds, on the daemon at
    ``docker_sock`` (default: the main one): never pull, always remove the
    container when it exits. Single authority, so a new builder cannot emit a
    run that downloads."""
    return ["docker"] + (["-H", f"unix://{docker_sock}"] if docker_sock else []) + \
        ["run", PULL_NEVER, "--rm", "--name", cname]


def native_path_warning(path, image, label="llama_bin"):
    """The sentence for a configured native binary that will not be used.

    A path that is set but missing (or not executable) used to change where
    the engine runs without a word: the plan silently became a container. Say
    the path, what runs instead, and which setting to fix."""
    p = Path(str(path or ""))
    if p.is_file() and os.access(str(p), os.X_OK):
        return ""
    why = ("does not exist" if not p.exists() else
           "is not a file" if not p.is_file() else "is not executable")
    return (f"{label} {p} {why} — this launch runs the engine in a container "
            f"({image or 'the recipe image'}) instead, not on this PC. Fix the setting "
            f"({label} must point at an existing, executable engine binary) or remove it "
            "to use the container without this warning.")


def pretty(tokens, width=96):
    sep = " ^" if IS_WIN else " \\"
    lines, cur = [], ""
    for tok in tokens:
        quoted = tok if IS_WIN else shlex.quote(tok)
        candidate = (cur + " " + quoted).strip()
        if cur and len(candidate) > width:
            lines.append(cur + sep)
            cur = "    " + quoted
        else:
            cur = candidate
    lines.append(cur)
    return "\n".join(lines)


def by_path_dir(nodes):
    """Directory of /dev/dri/by-path links for the given nodes only.

    oneCCL opens every by-path entry it sees; the host directory also lists
    cards that are not mapped into the container, which fails init_device."""
    from ..paths import DATA
    names = sorted(Path(n).name for n in nodes)
    out = DATA / "dri-by-path" / "-".join(names)
    out.mkdir(parents=True, exist_ok=True)
    host = Path("/dev/dri/by-path")
    for link in (host.iterdir() if host.is_dir() else ()):
        try:
            target = os.readlink(link)
        except OSError:
            continue
        if Path(target).name in names and not (out / link.name).is_symlink():
            (out / link.name).symlink_to(f"../{Path(target).name}")
    return out


def dri_args(b):
    """Docker args exposing only the selected cards (audit: no fd on other cards).

    Maps each selected render node and its card node, plus by-path links for
    those nodes only. Inside the container the selected cards are the only
    devices, so engines address them as 0..n-1 (container_env)."""
    args = []
    nodes = b.render_nodes + b.card_nodes
    for node in nodes:
        args += ["--device", node]
    if nodes:
        args += ["-v", f"{by_path_dir(nodes)}:/dev/dri/by-path:ro"]
    gids = []
    for node in b.render_nodes + b.card_nodes:
        try:
            g = os.stat(node).st_gid
        except OSError:
            continue
        if g not in gids:
            gids.append(g)
            args += ["--group-add", str(g)]
    return args


def container_env(b):
    """Device env for a container that sees only the selected cards."""
    return device_env(list(range(len(b.gpus))))


def artifact_mount(det):
    """``(host dir to bind-mount, model path relative to that dir)``.

    An HF hub artifact is a ``snapshots/<rev>`` dir whose files are symlinks
    into the repo's own ``blobs/`` — the whole ``models--org--repo`` dir must
    be mounted for those links to resolve inside the container. Anything else
    is the artifact dir itself (or its parent, for a file)."""
    p = Path(det["path"])
    repo = det.get("hf_repo_dir")
    if repo:
        try:
            return str(repo), p.relative_to(str(repo)).as_posix()
        except ValueError:
            pass
    return (str(p.parent), p.name) if p.is_file() else (str(p), "")


def container_path(det, fallback):
    """Map an on-disk artifact to its container path and the mount that exposes it.

    GGUF files: the parent directory is mounted at /models, file stays by name.
    Snapshot dirs: the dir itself is mounted AT /models/model so the model always
    has a stable container path regardless of how deep the scan root goes.
    HF cache snapshots mount their whole repo dir at /models/hf-repo instead —
    their files are symlinks into the repo's blobs/ (issue #18)."""
    if not det or not det.get("path"):
        return fallback, None, "/models"
    try:
        p = Path(det["path"])
        if det.get("hf_repo_dir"):
            src, rel = artifact_mount(det)
            return f"/models/hf-repo/{rel}", src, "/models/hf-repo"
        if p.is_file():
            src = str(p.parent)
            return "/models/" + p.name, src, "/models"
        return "/models/model", str(p), "/models/model"
    except (ValueError, KeyError, OSError):
        return fallback, None, "/models"


def device_env(gpus):
    """ZE_AFFINITY_MASK + RELATIVE ONEAPI_DEVICE_SELECTOR (audits H4/H5).

    The mask renumbers the visible devices to 0..n-1, so the selector must
    address relative indices — an absolute selector selects nothing once the
    mask hides the leading card (e.g. gpus=[1])."""
    return {
        "ZE_AFFINITY_MASK": ",".join(str(g) for g in gpus),
        "ONEAPI_DEVICE_SELECTOR": "level_zero:" + ",".join(str(i) for i in range(len(gpus))),
    }


def resolve_kv(kv, recipe, default_options, warns, *, label="--kv"):
    """Validate the KV choice against the recipe's kv_options (audit M4).
    Unsupported values warn and fall back to the recipe default."""
    options = tuple(recipe.get("kv_options") or default_options)
    if kv in ("recipe default", "", None):
        kv = recipe.get("kv") or (options[0] if options else default_options[0])
    if options and kv not in options:
        warns.append(f"{label} '{kv}' isn't supported by this recipe "
                     f"(valid: {', '.join(options)}) — using {recipe.get('kv') or options[0]}.")
        kv = recipe.get("kv") or options[0]
    return kv


def labels_for(cfg, port):
    """Ownership labels every launcher container carries (audit H9): the
    launcher re-adopts and stops by these, never by a bare b70- prefix."""
    return ["--label", f"b70.launcher.rid={rid_for(cfg)}",
            "--label", f"b70.launcher.port={int(port)}"]


def validate_models_dir(cfg):
    """A caller-supplied models_dir may only be the configured one or live
    under a scan root — never an arbitrary host dir mounted into containers
    (audit L9)."""
    md = cfg.get("models_dir")
    if not md:
        return None
    p = Path(str(md)).expanduser().resolve()
    allowed = [Path(catalog.SETTINGS.get("models_dir", "~/models")).expanduser().resolve()]
    allowed += scan.scan_roots()
    if not any(p == a or a in p.parents for a in allowed):
        raise BuildError("models_dir must be the configured models directory or live under a scan root.")
    return p


def parse_extra_env(cfg, warns):
    """extra_env lines -> (envargs for docker, dict for native env)."""
    extra_env = {}
    for line in (cfg.get("extra_env") or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise BuildError(f"Invalid environment entry {line!r} — expected NAME=value")
        k, v = line.split("=", 1)
        k = k.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", k):
            raise BuildError("Invalid environment variable name")
        if BLOCKED_ENV.match(k):
            raise BuildError(f"Environment variable {k} is not allowed (it can redirect code loading or process startup)")
        extra_env[k] = v.strip()
    envargs = [x for k, v in extra_env.items() for x in ("-e", f"{k}={v}")]
    return envargs, extra_env


def default_gpus(recipe, preflight=None):
    """GPU selection a recipe implies when the caller sends no GPU.

    Multi-card intent comes from the recipe (`gpus`/`tp`/dual-card kinds). A
    single-card recipe gets the machine's default card from `preflight` — the
    first free B70 that does not drive the desktop (hardware.default_launch_gpus),
    which is also what the CLI, the picker, the API and the app show. This is the
    only implementation; there is no per-caller copy."""
    g = recipe.get("gpus")
    if isinstance(g, list) and g and all(isinstance(i, int) and i in (0, 1) for i in g):
        return sorted(set(g))
    tp = recipe.get("tp")
    if isinstance(tp, int) and tp > 1:
        return list(range(min(tp, 2)))
    if recipe.get("kind") == "vllm-tp2":
        return [0, 1]
    return hardware.default_launch_gpus((preflight or {}).get("devices") or []) or [0]


# how many cards each kind can actually use (audit M5: honest messages)
MAX_GPUS = {"ovms": 1, "exl3": 1, "vllm": 2, "vllm-tp2": 2, "vllm-arext": 1,
            "vllm-mtp": 1, "vllm-dflash": 1, "vllm-autoround": 2,
            "gguf": 2, "gguf-tiered": 2, "xestrata": 2, "strata": 2, "strata-hy4": 2, "xeserve": 2}


def gmu_str(b, gmu):
    """Render a --gpu-memory-utilization value, capped by the display-card
    reserve (b.gmu_cap) when the selected GPU drives the desktop."""
    cap = getattr(b, "gmu_cap", None)
    if cap is not None and float(gmu) > cap:
        b.gmu_capped = (float(gmu), cap)  # requested → applied, for the plan warning
        return f"{cap:.2f}"
    return str(gmu)


class Bld:
    """Resolved, validated launch parameters shared by every builder."""

    def __init__(self, cfg, model, engine, recipe, det, warns):
        self.cfg = cfg
        self.model = model
        self.engine = engine
        self.recipe = recipe
        self.det = det
        self.warns = warns
        ctxres = scan.resolve_ctx(model, engine, det)
        try:
            self.ctx = int(cfg["ctx"]) if cfg.get("ctx") is not None else ctxres["value"]
            self.port = int(cfg["port"]) if cfg.get("port") is not None else 8000
            self.slots = int(cfg["slots"]) if cfg.get("slots") is not None else 1
            self.extra = shlex.split(cfg.get("extra", "") or "")
        except (ValueError, TypeError) as exc:
            raise BuildError(f"Invalid context, port, slots or extra flags: {exc}")
        self.ctx_source = "manual override" if cfg.get("ctx") else ctxres["source"]
        if recipe.get("ctx_max") and self.ctx > recipe["ctx_max"]:
            warns.append(f"ctx {self.ctx} > engine ceiling {recipe['ctx_max']} for this recipe — clamping.")
            self.ctx = recipe["ctx_max"]
        # the recipe ceiling also raises the absolute sanity bound (vllm-native
        # fp8-KV recipes legitimately go past the 256K house default)
        ceiling = max_ctx(recipe)
        # name the offending field — the user sees these in the UI status line
        if not 1 <= self.port <= 65535:
            raise BuildError(f"Port must be between 1 and 65535 (got {self.port}).")
        if not 1 <= self.slots <= 128:
            raise BuildError(f"Parallel slots must be between 1 and 128 (got {self.slots}).")
        if not 512 <= self.ctx <= ceiling:
            raise BuildError(f"Context must be between 512 and {ceiling} tokens (got {self.ctx}).")
        gpus = cfg.get("gpus")
        # the machine decides when the caller did not: one policy for the CLI,
        # the picker, the API default and the app
        preflight = hardware.hardware_preflight() if not IS_WIN else {"devices": []}
        if gpus is None:
            gpus = default_gpus(recipe, preflight)
        self.preflight = preflight
        devices = preflight["devices"]
        if not isinstance(gpus, list) or not gpus or len(gpus) != len(set(map(str, gpus))) \
                or any(type(g) is not int or not 0 <= g < 8 for g in gpus):
            raise BuildError("Select one or more distinct GPU indices (0-7).")
        needed = recipe.get("gpus") or []
        if len(needed) > 1 and len(gpus) < len(needed):
            raise BuildError(f"This recipe needs {len(needed)} GPUs. "
                             f"Select {len(needed)} cards, or choose a single-card recipe.")
        self.gpus = gpus
        self.kind = recipe.get("kind", "")
        self.max_gpus = MAX_GPUS.get(self.kind, 1)
        if len(gpus) > 1:
            if self.max_gpus < 2:
                warns.append(f"{engine} serves a single GPU — using GPU {gpus[0]}; extra device selections are ignored.")
                self.gpus = gpus[:1]
            elif self.kind.startswith("gguf") or self.kind in ("vllm", "vllm-tp2", "vllm-autoround", "xeserve"):
                warns.append("Dual-card B70 execution enabled: multi-GPU tensor-split or tensor-parallel active.")
                warns.append("Two-card configuration is experimental and requires matching B70 GPUs, verified device order, sufficient PCIe bandwidth, and engine support.")
        self.envargs, self.extra_env = parse_extra_env(cfg, warns)
        self.kv = cfg.get("kv") or "recipe default"
        self.prefill = cfg.get("prefill") or "int8"
        if self.prefill == "fp16" and self.kind != "exl3":
            warns.append("prefill option applies to EXL3 recipes only; ignored")
        # prefix caching: ON unless the recipe opts out (prefix_caching: false
        # + prefix_caching_note) or the caller passes cache "off".
        recipe_cache = recipe.get("prefix_caching", True) is not False
        note = recipe.get("prefix_caching_note") or "recipe sets prefix_caching false"
        cache = cfg.get("cache")
        if isinstance(cache, bool):
            cache = "on" if cache else "off"
        if cache not in (None, "", "on", "off"):
            warns.append(f"cache '{cache}' isn't on or off — using the recipe default.")
            cache = None
        self.prefix_cache = recipe_cache if not cache else cache == "on"
        self.cache_default = not cache or self.prefix_cache == recipe_cache
        if not recipe_cache and self.prefix_cache:
            warns.append(f"prefix caching forced ON over this recipe's default: {note}.")
        elif not recipe_cache:
            warns.append(f"prefix caching OFF for this recipe: {note}. --cache on forces it.")
        elif not self.prefix_cache:
            warns.append("prefix caching OFF (--cache off): useful for correctness checks and cold-input benchmarks; "
                         "every turn re-reads the whole prompt.")
        self.env = {}
        self.native = False
        if devices and any(g >= len(devices) for g in self.gpus):
            raise launch_errors.gpu_missing(max(self.gpus), len(devices))
        selected = [devices[g] for g in self.gpus if g < len(devices)]
        links = [d.get("pcie") or {} for d in selected]
        if len(selected) > 1 and all(p.get("gen") for p in links):
            names = [f"GPU {g}: PCIe {p['gen']}.0 x{p['width']}" for g, p in zip(self.gpus, links)]
            if len({(p["gen"], p["width"]) for p in links}) > 1 or any(p["gen"] < 4 or p["width"] < 8 for p in links):
                warns.append("Cards on different or narrow PCIe links (" + ", ".join(names)
                             + "): multi-card traffic runs at the slowest link.")
        self.render_nodes = [d["render"] for d in selected]
        self.card_nodes = [f"/dev/dri/{d['card']}" for d in selected
                           if re.fullmatch(r"card\d+", str(d.get("card") or ""))]
        self.render_node = self.render_nodes[0] if self.render_nodes else "/dev/dri"
        self.gmu_cap = None
        self.display_gpus = []
        for g in self.gpus:
            if g >= len(devices):
                continue
            d = devices[g]
            if hardware.drives_display(d):
                self.display_gpus.append((g, d))
        if self.display_gpus:
            desk = max((d.get("desktop_vram_mib") or 0) for _g, d in self.display_gpus)
            total = next((d.get("vram_total_mib") for _g, d in self.display_gpus
                          if d.get("vram_total_mib")), None)
            self.gmu_cap = hardware.gmu_cap(desk, total)
            adjustments = []
            # a manually forced ctx is an explicit override — warn, don't shrink it
            safe = recipe.get("ctx_safe")
            if self.ctx_source != "manual override" and safe and self.ctx > safe:
                adjustments.append(f"context stepped down {self.ctx:,} → {safe:,}")
                self.ctx = safe
                self.ctx_source = "display-card safe preset"
            # whether the cap really lowers this engine's budget is only known once
            # the builder ran (gmu_str): build() writes the one display sentence
            self.display_adjustments = adjustments
        # a recipe that lists a context per card set gets the one for the cards
        # actually selected — the caller's own context is kept as given
        self.fit_from_table = False   # the context came from the recipe's ctx_fit
        self.ctx_safe_fit = None      # that card set's "fits with room" context, if listed
        if not cfg.get("ctx"):
            fit = ctx_fit(self.recipe, self.selected_devices())
            if fit:
                value, source, safe = fit
                self.fit_from_table, self.ctx_safe_fit = True, safe
                if self.display_gpus:
                    # the fit assumed a free card; the desktop holds VRAM it counted
                    lowered = safe if safe and safe < value else max(512, value // 2)
                    self.display_adjustments.append(f"context lowered to {lowered:,} (sized for a free card)")
                    value = lowered
                    source += ", lowered on a card that drives the desktop"
                value = min(value, max_ctx(self.recipe))
                # the label says where the number came from, also when the row
                # happens to equal the recipe's own default
                self.ctx, self.ctx_source = value, source
        # power is advisory only: never applied, only warned against the cap
        watts = recipe.get("power")
        if watts:
            sel_dev = preflight["devices"][self.gpus[0]] if self.gpus[0] < len(preflight["devices"]) else None
            if sel_dev and sel_dev.get("power_cap_w") and watts > sel_dev["power_cap_w"]:
                warns.append(f"recipe targets {watts}W, above this card's current {sel_dev['power_cap_w']}W hwmon cap — "
                             "the launcher never changes power settings; benchmark claims above the cap will not reproduce.")

    def selected_devices(self):
        """Preflight rows of the cards this launch uses, in selection order."""
        devices = self.preflight.get("devices") or []
        return [devices[g] for g in self.gpus if g < len(devices)]
