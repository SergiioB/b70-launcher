"""Hardware preflight and telemetry probes.

``hardware_preflight`` computes the cached base result (devices, blockers,
profile). Busy-GPU attribution is a separate enrichment step so callers that
know the launcher's own servers can mark owned VRAM; the base cache never
stores ownership. Render-node clients identify non-desktop GPU workloads.
Without a readable client, unowned VRAM above 4 GiB is a conservative
fallback; it does not identify a workload.
"""
import json
import re
import sys
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from . import catalog, launch_errors
from .paths import IS_WIN

PREFLIGHT_CACHE = {"data": None, "ts": 0.0}
POWER_PREV = {}   # pci -> (ts, energy1_input uJ) for live watt estimation
VRAM_CACHE = {}   # pci -> (ts, used_gb, total_gb); _vram_mm sudo-forks per GPU

BUSY_VRAM_MIB = 4096  # heuristic floor — proof requires engine attribution
CLIENT_CACHE = {"ts": 0.0, "data": [], "gen": 0}
CLIENT_CACHE_LOCK = threading.Lock()  # gen compare + write, and the bump, are one step each

# Probe roots. Production always reads the real ones; the test fixture points
# them at a fake tree so a result never depends on the machine running the
# suite. Caching stays tied to the real roots only.
SYSFS_ROOT = "/sys"
PROC_ROOT = "/proc"
ANCESTOR_DEPTH = 64  # parents followed per client when attributing it to an engine


def _render_accessible(name):
    """Whether this user may open the DRM node an engine would inherit."""
    return os.access(f"/dev/dri/{name}", os.R_OK | os.W_OK)


def _read_int(path):
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


def default_docker_sock():
    return launch_errors.default_docker_sock(os.environ)


def recipe_sockets():
    """Every docker socket the shipped recipes may use (default + isolated)."""
    socks = {""}
    for m in catalog.RECIPES.get("models", []):
        for r in (m.get("recipes") or {}).values():
            s = r.get("docker_sock")
            if isinstance(s, str) and s:
                socks.add(s)
    return socks


def _docker_blockers():
    """Local Docker problems as launch_errors.LaunchFailure objects (missing
    command, remote context, daemon down, socket refuses this user). Empty
    means a container can be started."""
    return launch_errors.docker_problems(sock=default_docker_sock())


# ----------------------------------------------------------------- PCIe link

# trained link speed (GT/s) -> generation, and the approximate usable
# one-direction bandwidth per lane (GB/s) at that generation
PCIE_GEN_BY_GT_S = ((2.5, 1), (5.0, 2), (8.0, 3), (16.0, 4), (32.0, 5), (64.0, 6))
PCIE_GT_S_BY_GEN = {gen: gt_s for gt_s, gen in PCIE_GEN_BY_GT_S}
PCIE_GBPS_PER_LANE = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.877}
PCIE_WIDTHS = (1, 2, 4, 8, 16)
PCI_ADDR = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")
PCI_DOMAIN_DIR = re.compile(r"^pci[0-9a-fA-F]{4}:[0-9a-fA-F]{2}$")


def _link_gt_s(path):
    """Trained speed from a sysfs ``*link_speed`` file ("16.0 GT/s PCIe")."""
    try:
        text = Path(path).read_text().strip()
    except OSError:
        return None
    try:
        gt_s = float(text.split()[0])
    except (IndexError, ValueError):
        return None
    return gt_s if gt_s > 0 else None


def _link_width(path):
    width = _read_int(path)
    return width if width and width > 0 else None


def _link_gen(gt_s):
    for speed, gen in PCIE_GEN_BY_GT_S:
        if gt_s is not None and abs(gt_s - speed) < 0.01:
            return gen
    return None


def _link_gbps(gen, width):
    """Approximate usable one-direction bandwidth (GB/s) of a gen x width link."""
    if gen in PCIE_GBPS_PER_LANE and width:
        return round(PCIE_GBPS_PER_LANE[gen] * width, 1)
    return None


def _clean_pcie_entry(entry):
    """``{"gen", "width"}`` for one valid override entry, else None."""
    if not isinstance(entry, dict) or set(entry) != {"gen", "width"}:
        return None
    gen, width = entry["gen"], entry["width"]
    if isinstance(gen, bool) or not isinstance(gen, int) or not 1 <= gen <= 6:
        return None
    if isinstance(width, bool) or not isinstance(width, int) or width not in PCIE_WIDTHS:
        return None
    return {"gen": gen, "width": width}


def clean_pcie_links(value, current=None):
    """Validate a posted ``pcie_links`` map and merge it onto ``current``.

    ``{pci: {"gen": 1-6, "width": 1|2|4|8|16}}``; a null entry drops that
    card's override, a null map clears them all. Raises ValueError (-> HTTP
    400) on a malformed address, entry or field."""
    merged = {}
    if isinstance(current, dict):
        for pci, entry in current.items():
            clean = _clean_pcie_entry(entry)
            if clean and isinstance(pci, str) and PCI_ADDR.match(pci):
                merged[pci] = clean
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("PCIe link overrides must map a PCI address to gen and width.")
    for pci, entry in value.items():
        if not isinstance(pci, str) or not PCI_ADDR.match(pci):
            raise ValueError(f"Not a PCI address: {pci if isinstance(pci, str) else type(pci).__name__}.")
        if entry is None:
            merged.pop(pci, None)
            continue
        clean = _clean_pcie_entry(entry)
        if clean is None:
            raise ValueError("Each PCIe link override needs gen 1-6 and width 1, 2, 4, 8 or 16.")
        merged[pci] = clean
    return merged


def _pcie_chain(real_path):
    """``(pci####:## anchor, [nested path, ...])`` of a resolved sysfs device path."""
    parts = Path(real_path).parts
    for idx, part in enumerate(parts):
        if PCI_DOMAIN_DIR.match(part):
            anchor = Path(*parts[:idx + 1])
            nested, current = [], anchor
            for part in parts[idx + 1:]:
                current = current / part
                nested.append(current)
            return anchor, nested
    return None, []


def pcie_link(pci, sysfs_root="/sys", overrides=None):
    """Trained PCIe link of one card, as the launcher UI reads it.

    gen/width come from the ROOT PORT (the ancestor directly under
    ``pci####:##``); max_gen/max_width are the card's own capability, read from
    that port's child (the card's uplink, e.g. its internal switch upstream
    port). Deeper switch links report a virtual 2.5 GT/s x1 on a B70 and are
    ignored. A ``settings["pcie_links"]`` entry for this card wins over sysfs
    (``source`` "user") and keeps the sysfs values in ``detected``."""
    unknown = {"gen": None, "width": None, "gt_s": None, "max_gen": None,
               "max_width": None, "gbps": None, "source": "unknown", "detected": None}
    detected = None
    if not IS_WIN and isinstance(pci, str) and PCI_ADDR.match(pci):
        try:
            real = (Path(sysfs_root) / "bus" / "pci" / "devices" / pci).resolve()
        except OSError:
            real = None
        anchor, chain = _pcie_chain(real) if real else (None, [])
        if anchor is not None and chain:
            port = chain[0]                     # root port
            uplink = chain[1] if len(chain) > 1 else port
            gt_s = _link_gt_s(port / "current_link_speed")
            width = _link_width(port / "current_link_width")
            gen = _link_gen(gt_s)
            if gen and width:
                detected = {"gen": gen, "width": width,
                            "max_gen": _link_gen(_link_gt_s(uplink / "max_link_speed")),
                            "max_width": _link_width(uplink / "max_link_width")}
    link = dict(unknown)
    if detected:
        link.update(gen=detected["gen"], width=detected["width"], gt_s=gt_s,
                    max_gen=detected["max_gen"], max_width=detected["max_width"],
                    gbps=_link_gbps(detected["gen"], detected["width"]),
                    source="sysfs", detected=detected)
    if overrides is None:
        overrides = catalog.SETTINGS.get("pcie_links")
    choice = _clean_pcie_entry(overrides.get(pci)) if isinstance(overrides, dict) else None
    if choice:
        link.update(gen=choice["gen"], width=choice["width"], gt_s=PCIE_GT_S_BY_GEN[choice["gen"]],
                    gbps=_link_gbps(choice["gen"], choice["width"]), source="user",
                    detected=detected)
    return link


DESKTOP_VRAM_BUSY_MIB = 512  # desktop VRAM at/above this marks a desktop card
# headroom left on top of the measured desktop VRAM when a selected card also
# drives the display (compositor bursts, video decode, another login session)
DESKTOP_HEADROOM_MIB = 1024


def drives_display(device):
    """Whether this card drives the desktop: a connected DRM connector, or a
    desktop client holding enough VRAM on it (the fallback when the connector
    status is not readable). The preflight publishes it per device as
    ``drives_display`` so the CLI and the app label exactly what the default skips."""
    if "drives_display" in device:
        return bool(device["drives_display"])
    return bool(device.get("is_display")) or \
        (device.get("desktop_vram_mib") or 0) >= DESKTOP_VRAM_BUSY_MIB


def default_launch_gpus(devices):
    """The card a single-card recipe gets when the caller sends no GPU.

    The first free, accessible B70 that does not drive the display; a display
    card only when it is the only free one. Every caller — the CLI default, the
    interactive picker, the API when no ``gpus`` are sent, and the app's
    preselected card — reads this, so the choice is made in one place."""
    free = [i for i, d in enumerate(devices or [])
            if d.get("b70") and d.get("accessible") and not d.get("busy")]
    free.sort(key=lambda i: drives_display(devices[i]))  # stable: index order on ties
    return free[:1]


def gmu_cap(desktop_mib, total_mib):
    """``--gpu-memory-utilization`` ceiling on a card that also drives the
    desktop: the measured desktop footprint plus ``DESKTOP_HEADROOM_MIB``
    stays untouched, clamped to a range an engine can still use."""
    cap = (1 - ((desktop_mib or 0) + DESKTOP_HEADROOM_MIB) / total_mib) if total_mib else 0.85
    return max(0.50, min(round(cap, 2), 0.95))


def display_cap_warning(gpu, device, requested, applied, ctx, devices):
    """One sentence for a single-card launch whose engine budget was lowered
    because the card drives the desktop. The numbers are the ones the builder
    actually used (``requested`` → ``applied`` ``--gpu-memory-utilization``),
    so only engines that take that budget ever get it. The next step names a
    free card that does not drive a display, or says what else can be done."""
    total = (device or {}).get("vram_total_mib") or 0
    desk = (device or {}).get("desktop_vram_mib") or 0
    out = (f"GPU {gpu} drives the desktop ({desk:,.0f} MiB desktop VRAM in use): the engine gets "
           f"{applied:.2f} of {total:,.0f} MiB ({applied * total:,.0f} MiB) instead of the "
           f"{requested:.2f} ({requested * total:,.0f} MiB) it was tuned for")
    out += f", so its {int(ctx):,} context may not fit." if ctx else ", so its context may not fit."
    others = [i for i, d in enumerate(devices or []) if i != gpu and d.get("b70")]
    free = [i for i in others if devices[i].get("accessible") and not devices[i].get("busy")
            and not drives_display(devices[i])]
    if free:
        out += f" GPU {free[0]} does not drive a display — launch there with -g {free[0]}."
    elif others:
        out += (f" GPU {others[0]} is busy or unavailable right now; free it (`b70 status` shows "
                f"what runs there) and launch with -g {others[0]}, or lower the context with --ctx.")
    else:
        out += " This is the only B70 here: if the load fails, lower the context with --ctx."
    return out


def _card_connectors(sysfs, card):
    """Status strings of a DRM card's connectors ("connected"/"disconnected")."""
    out = []
    if not card:
        return out
    for d in (sysfs / "class" / "drm").glob(card + "-*"):
        try:
            out.append((d / "status").read_text().strip())
        except OSError:
            continue
    return out


def _desktop_vram_mib(render_name, clients):
    """VRAM held by desktop-class clients on one render node, deduped by DRM
    client id (a child sharing the desktop's client id must not count twice)."""
    per_cid = {}
    for p in clients or ():
        if not p.get("desktop") or p.get("render") != render_name:
            continue
        key = p.get("cid") or f"pid:{p.get('pid')}"
        per_cid[key] = max(per_cid.get(key, 0.0), p.get("vram_mib") or 0.0)
    return round(sum(per_cid.values()), 1)


def _display_info(sysfs, card, render_name, clients):
    """``(is_display, desktop_vram_mib)`` for one render node's card.

    is_display is true when any of the card's DRM connectors reports
    "connected"; with no readable connector status at all, a desktop client
    holding VRAM on the card is the fallback signal."""
    statuses = _card_connectors(sysfs, card)
    desk = _desktop_vram_mib(render_name, clients)
    is_display = any(s == "connected" for s in statuses)
    if not statuses and not is_display:
        is_display = desk > 0
    return is_display, desk


def hardware_preflight(sysfs_root=None, clients=None):
    """Base preflight (cached 10 s): devices, union blockers, profile, default.

    ``sysfs_root`` defaults to :data:`SYSFS_ROOT`; any other root is a one-off
    read (never cached), which is how tests inspect a fake sysfs tree."""
    import stat as stat_m
    sysfs_root = SYSFS_ROOT if sysfs_root is None else sysfs_root
    now = time.time()
    caching = sysfs_root == "/sys"
    if caching and PREFLIGHT_CACHE["data"] and now - PREFLIGHT_CACHE["ts"] < 10:
        return PREFLIGHT_CACHE["data"]
    devices = []
    if IS_WIN:
        result = {"devices": devices,
                  "blockers": ["Windows GPU execution is not validated; use a supported Linux host."],
                  "blockers_by_kind": {k: ["Windows GPU execution is not validated; use a supported Linux host."]
                                       for k in ("native", "docker", "exl3")},
                  "blocker_info": {}, "notes": [], "profile": {"b70_count": 0, "cards": []}}
        if caching:
            PREFLIGHT_CACHE.update({"data": result, "ts": now})
        return result
    sysfs = Path(sysfs_root)
    if clients is None:
        clients = gpu_clients() if caching else []
    # map render nodes to their DRM card so sysfs/hwmon telemetry can be attached
    card_of = {}
    for card in (sysfs / "class" / "drm").glob("card[0-9]*"):
        try:
            card_of[card.joinpath("device").resolve()] = card.name
        except OSError:
            continue
    for render in sorted((sysfs / "class" / "drm").glob("renderD*"), key=lambda p: int(p.name[7:])):
        dev = render / "device"
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
            device = (dev / "device").read_text().strip().lower()
            subsystem_vendor = (dev / "subsystem_vendor").read_text().strip().lower()
            subsystem_device = (dev / "subsystem_device").read_text().strip().lower()
            pci = dev.resolve().name
            # e223 is the Arc Pro B70 die; the subsystem id only names the board
            # partner (Intel reference 8086:1701, ASRock 1849:6025, Sparkle,
            # Gunnir, ...) and must not gate detection (issue #8)
            b70 = vendor == "0x8086" and device == "0xe223"
            label = f"Arc Pro B70 · {pci[5:]}" if b70 else ""
            if not label and shutil.which("lspci"):
                text = subprocess.run(["lspci", "-s", pci], capture_output=True,
                                      text=True, timeout=3).stdout.strip()
                label = f"{text.partition(': ')[2] or text} · {pci[5:]}"
            vram_total = _read_int(dev / "mem_info_vram_total")
            vram_used = _read_int(dev / "mem_info_vram_used")
            vram_free = _read_int(dev / "mem_info_vram_free")
            if b70 and not vram_total:
                vram_total = 32656 * 1024 * 1024  # visible VRAM on the 32 GB B70
            cap_w = None
            for hm in (sysfs / "class" / "hwmon").glob("hwmon*"):
                try:
                    if hm.joinpath("device").resolve() != dev.resolve():
                        continue
                    c = _read_int(hm / "power1_cap")
                    if c:
                        cap_w = round(c / 1_000_000)
                    break
                except OSError:
                    continue
            is_display, desk_mib = _display_info(sysfs, card_of.get(dev.resolve()),
                                                 render.name, clients)
            vram_free_mib = round(vram_free / 1048576, 1) if vram_free is not None else None
            devices.append({"render": f"/dev/dri/{render.name}", "pci": pci,
                            "vendor": vendor, "device": device, "label": label,
                            "card": card_of.get(dev.resolve()),
                            "accessible": _render_accessible(render.name),
                            "b70": b70,
                            "vram_total_mib": round(vram_total / 1048576, 1) if vram_total else None,
                            "vram_used_mib": round(vram_used / 1048576, 1) if vram_used else None,
                            "vram_free_mib": vram_free_mib,
                            "is_display": is_display,
                            "desktop_vram_mib": desk_mib,
                            "drives_display": bool(is_display) or (desk_mib or 0) >= DESKTOP_VRAM_BUSY_MIB,
                            "usable_vram_mib": (vram_free_mib if vram_free_mib is not None else
                                                (round(vram_total / 1048576 - desk_mib, 1)
                                                 if vram_total else None)),
                            "power_cap_w": cap_w,
                            "subsystem": f"{subsystem_vendor}:{subsystem_device}",
                            "pcie": pcie_link(pci, sysfs_root=sysfs_root)})
        except (OSError, subprocess.TimeoutExpired):
            continue
    # one GPU blocker at most: no card, no B70, or a B70 this user cannot open
    gpu_blockers = launch_errors.gpu_blockers(devices)
    docker_blockers = _docker_blockers()
    b70s = [d for d in devices if d["b70"] and d["accessible"]]
    profile = {"b70_count": len(b70s), "cards": [
        {"render": d["render"], "label": d["label"], "vram_total_mib": d["vram_total_mib"],
         "power_cap_w": d["power_cap_w"], "accessible": d["accessible"], "b70": d["b70"],
         "is_display": d["is_display"], "desktop_vram_mib": d["desktop_vram_mib"],
         "drives_display": d["drives_display"],
         "usable_vram_mib": d["usable_vram_mib"]}
        for d in devices]}
    blockers = gpu_blockers + docker_blockers
    by_kind = blockers_by_kind(gpu_blockers, docker_blockers)
    result = {"devices": devices, "blockers": [str(b) for b in blockers],
              "blockers_by_kind": {k: [str(b) for b in v] for k, v in by_kind.items()},
              # the same blockers with code, title and fix (launch_errors.LaunchFailure.as_dict)
              "blocker_info": dict({k: [b.as_dict() for b in v] for k, v in by_kind.items()},
                                   all=[b.as_dict() for b in blockers]),
              "notes": ["GPU container compatibility and model fit are not proven by this preflight."],
              "profile": profile,
              "default": best_default(b70s, devices)}
    if caching:
        PREFLIGHT_CACHE.update({"data": result, "ts": now})
    return result


CLI_CODES = frozenset(("docker_missing",))
SOCKET_CODES = frozenset(("docker_daemon_down", "docker_permission", "docker_remote"))


def _code_of(blocker):
    if isinstance(blocker, launch_errors.LaunchFailure):
        return blocker.code
    # plain strings from an older caller: keep the prefixes they used before
    if blocker.startswith("Docker CLI missing"):
        return "docker_missing"
    if blocker.startswith("Local Docker socket") or blocker.startswith("Docker remote context"):
        return "docker_permission"
    return "gpu"


def blockers_by_kind(gpu_blockers=(), docker_blockers=()):
    """Per-kind launch blockers (audit M9), as the objects given in.

    native : GPU only (a llama_bin process needs no docker at all)
    docker : GPU + docker CLI + the default local socket
    exl3   : GPU + docker CLI (its own isolated socket is auto-started on
             launch, so the default socket is irrelevant)"""
    gpu_blockers = list(gpu_blockers)
    cli_missing = [b for b in docker_blockers if _code_of(b) in CLI_CODES]
    default_sock = [b for b in docker_blockers if _code_of(b) in SOCKET_CODES]
    return {
        "native": gpu_blockers,
        "docker": gpu_blockers + cli_missing + default_sock,
        "exl3": gpu_blockers + cli_missing,
    }


# Per-client VRAM floor: a process holding a render node but under ~512 MiB of
# VRAM is a desktop shell, not a workload (issue #8). Only applied when the
# driver reports per-client drm-*-vram* numbers — no data stays conservative.
CLIENT_VRAM_QUIET_KIB = 512 * 1024

# Desktop/compositor/extra-GUI clients: never a workload and never stoppable
# through the API (a SIGTERM to a compositor takes the whole session down).
# This single pattern is shared by the /proc scan below and by the
# stop-client refusal — keep them in lock-step.
DESKTOP_EXE_PATTERN = (
    r"^(?:gnome|chrome|chromium|brave|firefox|orca-ide|zcode|antigravity|language_server|slack|code|"
    r"electron|discord|obsidian|t3code|wfica|signal-desktop|thunderbird|WebKit|gjs|Xwayland|Xorg|"
    r"systemd|nautilus|spotify|kitty|tern|codexbar|gpaste|mutter|ibus|pipewire|wireplumber|xdg-|"
    r"gsd-|at-spi|dbus-daemon|plasma|kwin|kded|krunner|ksmserver|kactivitymanage|kdeconnect|konsole|"
    r"dolphin|spectacle|zen|librewolf|telegram|claude|cowork-linux-helper|disclaimer)")
DESKTOP_EXE_RE = re.compile(DESKTOP_EXE_PATTERN, re.I)


def invalidate_clients():
    """Forget the cached client list: the launcher just started or ended an
    engine, so what /proc showed up to 10 s ago is no longer the truth. The
    generation also voids a scan already running: its rows predate the change."""
    with CLIENT_CACHE_LOCK:
        CLIENT_CACHE.update(ts=0, gen=CLIENT_CACHE.get("gen", 0) + 1)


def owned_by(client, owned_pids):
    """Whether a client row belongs to one of the launcher's own engines.

    An engine's recorded pid is its launcher-spawned leader (``vllm``), but the
    process that holds the render node is often a child (``VLLM::EngineCore``,
    a llama.cpp or XeStrata worker). A client belongs to an engine when that
    pid is the client's own or one of its ancestors. Ancestry, not process
    group: a worker that calls ``setsid()`` leaves its group and session but
    keeps its parent. ``ancestors`` is filled in by :func:`gpu_clients`."""
    return client["pid"] in owned_pids or any(a in owned_pids for a in client.get("ancestors") or ())


def gpu_clients(proc_root=None):
    """Rich per-client GPU rows: every render-node holder, desktop included.

    ``proc_root`` defaults to :data:`PROC_ROOT`.

    Each row is ``{"pid", "exe", "name", "render", "cid", "cgroup", "desktop",
    "vram_mib", "uid", "container", "stoppable", "ancestors"}``, one row per
    (pid, render node, DRM client id). ``ancestors`` is the parent chain,
    nearest first, init excluded, bounded and cycle-safe. ``desktop`` marks recognized desktop shells,
    compositors, browser/Electron helpers, sub-512 MiB clients, and children
    sharing a desktop app's DRM client id (a child that inherited a desktop
    app's render fd shares that app's client id — it is the desktop's client,
    not a new workload). ``container`` is the 64-hex Docker id when the
    client's cgroup places it inside a container. ``stoppable`` is a UI hint
    (``not desktop``); the stop endpoint re-verifies detection, desktop
    status and ownership itself before signaling anything."""
    proc_root = PROC_ROOT if proc_root is None else proc_root
    if proc_root == "/proc" and time.monotonic() - CLIENT_CACHE["ts"] < 10:
        return CLIENT_CACHE["data"]
    with CLIENT_CACHE_LOCK:
        gen = CLIENT_CACHE.get("gen", 0)
    code = r'''
import glob,json,os,re,sys
PROC=sys.argv[1]
QUIET_KIB=int(sys.argv[2])
DEPTH=int(sys.argv[3])
desktop=re.compile(__DESKTOP_PATTERN__,re.I)
def _kib(l):
 try:return int(l.split(":",1)[1].split()[0])
 except (IndexError,ValueError):return 0
def _ppid(pid):
 try:
  with open(PROC+"/"+str(pid)+"/stat") as stream: return int(stream.read().rsplit(")",1)[1].split()[1])
 except (OSError,ValueError,IndexError): return 0
def _ancestors(pid):
 seen={pid};out=[];cur=_ppid(pid)
 while cur>1 and cur not in seen and len(out)<DEPTH:
  seen.add(cur);out.append(cur);cur=_ppid(cur)
 return out
procs=[];desktop_ids=set()
for proc in glob.glob(PROC+"/[0-9]*"):
 try:
  exe=os.path.basename(os.readlink(proc+"/exe"))
  quiet=bool(desktop.match(exe))
  if exe.startswith("python") and not quiet:
   with open(proc+"/cmdline","rb") as stream: args=stream.read().split(b"\0")
   quiet=len(args)>1 and os.path.basename(args[1]) in (b"webwindow.py",b"appwindow.py")
  if not quiet:
   # Chromium/Electron helpers (any app name) hold a render node for the window, not a workload.
   try:
    with open(proc+"/cmdline","rb") as stream: args=stream.read().split(b"\0")
    quiet=any(a in (b"--type=gpu-process",b"--type=renderer",b"--type=utility") for a in args)
   except OSError: pass
  clients={};vram_seen=False;vram_total=0;vram_res=0
  for fd in glob.glob(proc+"/fd/*"):
   try:
    target=os.readlink(fd)
    if not target.startswith("/dev/dri/renderD"): continue
    cid="";total=0;res=0
    try:
     with open(proc+"/fdinfo/"+os.path.basename(fd)) as info:
      for l in info:
       if l.startswith("drm-client-id:"):cid=l.split(":",1)[1].strip()
       elif l.startswith("drm-total-vram"):vram_seen=True;total+=_kib(l)
       elif l.startswith("drm-resident-vram"):vram_seen=True;res+=_kib(l)
    except OSError: pass
    vram_total+=total;vram_res+=res
    node=os.path.basename(target)
    cur=clients.setdefault((node,cid),[0,0]);cur[0]+=total;cur[1]+=res
   except OSError: pass
  if not clients: continue
  # Desktop-class footprint: under ~512 MiB of VRAM cannot be an inference
  # engine. Without per-client numbers the process stays a workload candidate.
  if not quiet and vram_seen and max(vram_total,vram_res)<QUIET_KIB:
   quiet=True
  if quiet:
   desktop_ids.update(k for k in clients if k[1])
  pid=int(os.path.basename(proc))
  procs.append((pid,exe,clients,quiet,os.stat(proc).st_uid,
                open(proc+"/cgroup").read(),_ancestors(pid)))
 except OSError: pass
out=[]
for pid,exe,clients,quiet,uid,cg,anc in procs:
 for (node,cid),v in sorted(clients.items()):
  desk=quiet or (bool(cid) and (node,cid) in desktop_ids)
  out.append({"pid":pid,"exe":exe,"name":exe,"render":node,"cid":cid,"cgroup":cg,
              "desktop":bool(desk),"vram_mib":round(max(v[0],v[1])/1024,1),
              "uid":uid,"stoppable":not desk,"ancestors":anc})
print(json.dumps(out))
'''.replace("__DESKTOP_PATTERN__", json.dumps(DESKTOP_EXE_PATTERN))
    py = shutil.which("python3")
    if not py:
        return []
    argv = [py, "-c", code, proc_root, str(CLIENT_VRAM_QUIET_KIB), str(ANCESTOR_DEPTH)]
    data = []
    for command in ([["sudo", "-n"] + argv] if shutil.which("sudo") else []) + [argv]:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                data = json.loads(result.stdout)
                break
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
    for p in data:
        if isinstance(p, dict):
            m = _DOCKER_CG_RE.search(p.get("cgroup") or "")
            p["container"] = m.group(1) if m else ""
    if proc_root == "/proc":
        with CLIENT_CACHE_LOCK:
            if CLIENT_CACHE.get("gen", 0) == gen:
                CLIENT_CACHE.update(ts=time.monotonic(), data=data)
    return data


_DOCKER_CG_RE = re.compile(r"(?:docker[-/]|containers/)([0-9a-f]{64})")


DOCKER_PROBE_S = 3  # one bound for every per-socket docker query on the state path


def docker_on_sockets(args, sockets, timeout=None):
    """Run `docker [-H unix://sock] <args>` on every socket at once and return
    {sock: stdout} for the ones that answered in time. A hung daemon costs one
    ``timeout`` in total, however many sockets there are (they are asked in
    parallel); a socket that did not answer is simply absent (unknown)."""
    out, lock = {}, threading.Lock()
    timeout = DOCKER_PROBE_S if timeout is None else timeout

    def ask(sock):
        cmd = ["docker"] + (["-H", f"unix://{sock}"] if sock else [])
        try:
            res = subprocess.run(cmd + list(args), capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            return
        with lock:
            out[sock] = res

    threads = [threading.Thread(target=ask, args=(sock,), daemon=True) for sock in sockets]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 1)
    with lock:
        return dict(out)


def _resolve_foreign_containers(clients):
    """Map 64-hex container IDs found in client cgroups to container metadata."""
    cids = {}
    for p in clients:
        m = _DOCKER_CG_RE.search(p.get("cgroup") or "")
        if m:
            cids.setdefault(m.group(1), None)
    if not cids or not shutil.which("docker"):
        return {}
    # a container lives on exactly one daemon: ask every socket at once
    sockets = sorted(recipe_sockets())  # "" first: the main daemon wins a (theoretical) tie
    answers = docker_on_sockets(["inspect", "--format", "{{.Id}}\t{{.Name}}\t{{.Config.Image}}", *cids], sockets)
    for sock in sockets:
        for line in (answers[sock].stdout if sock in answers else "").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and len(parts[0]) == 64 and cids.get(parts[0]) is None:
                cname = parts[1].lstrip("/")
                img = parts[2] if len(parts) > 2 else ""
                cids[parts[0]] = {"id": cname, "cid": parts[0], "cname": cname,
                                  "image": img, "docker_sock": sock}
    return {k: v for k, v in cids.items() if v is not None}


def enrich_busy(preflight, owned_gpus=(), owned_cnames=(), owned_pids=()):
    """Attribute actual clients per card, with a fallback VRAM busy threshold."""
    owned_gpus = {int(g) for g in owned_gpus}
    out = {k: (list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v))
           for k, v in preflight.items()}
    devices = []
    owned_pids = {int(p) for p in owned_pids if p}
    owned_ids = []
    if owned_cnames and shutil.which("docker"):
        answers = docker_on_sockets(["inspect", "--format", "{{.Id}}", *owned_cnames], recipe_sockets())
        for res in answers.values():
            owned_ids.extend(x for x in res.stdout.splitlines() if len(x) == 64)
    all_clients = gpu_clients()
    # desktop shells hold a render node but are not a busy workload — they only
    # feed the display/desktop_vram fields and the stoppable-clients list
    clients = [p for p in all_clients if not p.get("desktop") and not owned_by(p, owned_pids)
               and not any(cid in p.get("cgroup", "") for cid in owned_ids)]
    # every detected client for the UI, sanitized (no cgroup/cmdline): what is
    # on each card and whether it is a stoppable inference process vs desktop
    out["clients"] = [{"pid": p["pid"], "name": p.get("name") or p.get("exe") or "",
                       "render": p.get("render"), "vram_mib": p.get("vram_mib"),
                       "desktop": bool(p.get("desktop")),
                       "container": p.get("container") or "",
                       "stoppable": bool(p.get("stoppable", not p.get("desktop")))}
                      for p in all_clients]
    cmap = _resolve_foreign_containers(clients)
    foreign_map = {}
    for idx, d in enumerate(out["devices"]):
        d = dict(d)
        used = d.get("vram_used_mib")
        if used is None:
            used_gb, _tot = _vram_mm(d.get("pci") or "")
            used = round(used_gb * 1024, 1) if used_gb is not None else None
        d["vram_used_mib"] = used
        foreign = [p for p in clients if p["render"] == Path(d.get("render", "")).name]
        busy = bool(foreign) or idx in owned_gpus or used is not None and used >= BUSY_VRAM_MIB
        d["busy"] = busy
        busy_parts = []
        for p in foreign:
            m = _DOCKER_CG_RE.search(p.get("cgroup") or "")
            cinfo = cmap.get(m.group(1)) if m else None
            if cinfo:
                lbl = f"{cinfo['cname']} ({p['exe']} PID {p['pid']})"
                f_ent = foreign_map.setdefault(
                    cinfo["cname"],
                    {"id": cinfo["cname"], "kind": "container", "cname": cinfo["cname"],
                     "image": cinfo["image"], "docker_sock": cinfo["docker_sock"],
                     "gpus": [], "pids": [], "vram_mib": 0.0, "desktop": False,
                     "stoppable": True})
                if idx not in f_ent["gpus"]:
                    f_ent["gpus"].append(idx)
                if int(p["pid"]) not in f_ent["pids"]:
                    f_ent["pids"].append(int(p["pid"]))
                f_ent["vram_mib"] = round(f_ent["vram_mib"] + (p.get("vram_mib") or 0), 1)
            elif m:
                lbl = f"{p['exe']} (PID {p['pid']})"
            else:
                lbl = f"{p['exe']} (PID {p['pid']})"
                fid = f"pid:{p['pid']}"
                f_ent = foreign_map.setdefault(
                    fid,
                    {"id": fid, "kind": "process", "pid": int(p["pid"]),
                     "exe": p["exe"], "gpus": [], "pids": [int(p["pid"])],
                     "vram_mib": 0.0, "desktop": False, "stoppable": True})
                if idx not in f_ent["gpus"]:
                    f_ent["gpus"].append(idx)
                f_ent["vram_mib"] = round(f_ent["vram_mib"] + (p.get("vram_mib") or 0), 1)
            if lbl not in busy_parts:
                busy_parts.append(lbl)
        d["busy_by"] = ", ".join(busy_parts)
        if busy and not d["busy_by"]:
            d["busy_by"] = "Launcher server" if idx in owned_gpus else "unknown (VRAM in use)"
        devices.append(d)
    out["devices"] = devices
    out["foreign"] = list(foreign_map.values())
    # default launch card: a free accessible B70 that does not drive the
    # desktop, from the one selection policy every caller shares
    dflt = dict(out.get("default") or {})
    dflt["gpus"] = default_launch_gpus(devices)
    out["default"] = dflt
    return out


def best_default(b70s, devices):
    """Hardware-aware default model + engine for this machine."""
    first = catalog.RECIPES["models"][0] if catalog.RECIPES.get("models") else {"id": "", "recipes": {}}
    if b70s:
        vram = sum((d.get("vram_total_mib") or 0) for d in b70s)
        # the cookbook's reviewed first run, carried in the catalog as `first_run`
        fr = catalog.RECIPES.get("first_run") or {}
        model = catalog.find_model(fr.get("model") or "") or catalog.find_model("qwen36-35b") or first
        engine = fr.get("engine") if fr.get("engine") in (model.get("recipes") or {}) else \
            (model.get("recommended_engine") or next(iter(model.get("recipes", {})), ""))
        return {"model_id": model.get("id", ""), "engine": engine,
                "reason": f"{len(b70s)}× Arc Pro B70 detected"
                          + (f" · {vram / 1024:.0f} GB total" if vram else "")}
    return {"model_id": first.get("id", ""), "engine": next(iter(first.get("recipes", {})), ""),
            "reason": ("Intel GPU detected but no validated B70 — launch is blocked, dry-run only"
                       if devices else "No GPU detected yet — install the Intel driver, dry-run only")}


def _vram_mm(pci):
    """Real VRAM usage from xe debugfs (same source as the desktop dashboard).

    Each call sudo-forks `cat`, so results are cached briefly — the telemetry
    poller hits this per GPU every couple of seconds."""
    hit = VRAM_CACHE.get(pci)
    now = time.time()
    if hit and now - hit[0] < 10:
        return hit[1], hit[2]
    used_gb = total_gb = None
    try:
        res = subprocess.run(["sudo", "-n", "cat",
                              f"{SYSFS_ROOT}/kernel/debug/dri/{pci}/tile0/vram_mm"],
                             capture_output=True, text=True, timeout=3)
        if res.returncode == 0:
            avail = total = 0
            for line in res.stdout.splitlines():
                if line.startswith("visible_avail:"):
                    avail = int(line.split()[1].replace("MiB", ""))
                elif line.startswith("visible_size:"):
                    total = int(line.split()[1].replace("MiB", ""))
            if total:
                used_gb, total_gb = round((total - avail) / 1024, 2), round(total / 1024, 1)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    VRAM_CACHE[pci] = (now, used_gb, total_gb)
    return used_gb, total_gb


def _act_freq(pci):
    """Actual GT clock in MHz. 0 means idle (RC6); only fall back to cur_freq, the clock the
    driver *requested* and which sits at the maximum on an idle card, when act_freq is absent."""
    for rel in ("tile0/gt0/freq0/act_freq", "tile0/gt0/freq0/cur_freq"):
        v = _read_int(Path(f"{SYSFS_ROOT}/bus/pci/devices/{pci}/{rel}"))
        if v is not None:
            return v
    return None


def power_probe():
    """Live per-card watts from xe hwmon energy deltas + temp + real VRAM + clock-based util."""
    out = []
    now = time.time()
    idx = 0
    labels = {}
    base = PREFLIGHT_CACHE.get("data")
    if base:
        for i, d in enumerate(base.get("devices", [])):
            # real lspci label when present, else the validated B70 name —
            # never label every xe card "Arc Pro B70" (audit L6)
            labels[d.get("pci")] = (d.get("label").split(" (")[0] if d.get("label") else
                                    ("Arc Pro B70" if d.get("b70") else f"Intel GPU {i}"))
    for hm in sorted(Path(SYSFS_ROOT, "class", "hwmon").glob("hwmon*")):
        try:
            if (hm / "name").read_text().strip() != "xe":
                continue
            dev = hm.joinpath("device").resolve()
            pci = dev.name
            energy = _read_int(hm / "energy1_input")
            cap = _read_int(hm / "power1_cap")
            temp = _read_int(hm / "temp2_input") or _read_int(hm / "temp1_input")
            used_gb, total_gb = _vram_mm(pci)
            freq = _act_freq(pci)
            maxfreq = None
            for rel in ("tile0/gt0/freq0/max_freq", "tile0/gt0/freq0/rpn_freq"):
                v = _read_int(Path(f"{SYSFS_ROOT}/bus/pci/devices/{pci}/{rel}"))
                if v:
                    maxfreq = v
                    break

            entry = {
                "index": idx,
                "name": f"GPU {idx} {labels.get(pci) or 'Intel GPU'}",
                "pci": pci,
                "active": True,
                "watts": None,
                "cap_w": round(cap / 1_000_000) if cap else 150,
                "temp_c": round(temp / 1000) if temp else None,
                "freq_mhz": freq,
                "util_pct": None,
                "vram_total_gb": total_gb,
                "vram_used_gb": used_gb,
            }
            if freq is not None and maxfreq:
                entry["util_pct"] = max(0, min(100, round(freq / maxfreq * 100)))
            prev = POWER_PREV.get(pci)
            if energy is not None and prev and now > prev[0] and energy >= prev[1]:
                entry["watts"] = round((energy - prev[1]) / (now - prev[0]) / 1_000_000, 1)
            if energy is not None:
                POWER_PREV[pci] = (now, energy)
            out.append(entry)
            idx += 1
        except OSError:
            continue
    return out


def energy_uj(indices):
    """Cumulative card energy in microjoules for the given GPU indices (xe hwmon order), or None."""
    if IS_WIN or not indices:
        return None
    total, idx, found = 0, 0, False
    want = {int(i) for i in indices}
    for hm in sorted(Path(SYSFS_ROOT, "class", "hwmon").glob("hwmon*")):
        try:
            if (hm / "name").read_text().strip() != "xe":
                continue
        except OSError:
            continue
        if idx in want:
            e = _read_int(hm / "energy1_input")
            if e is not None:
                total += e
                found = True
        idx += 1
    return total if found else None
