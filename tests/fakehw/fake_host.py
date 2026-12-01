"""The deterministic host every test sees.

The launcher reads the machine it runs on: render nodes, PCI ids, hwmon caps,
DRM connectors, GPU clients in /proc. That is right in production and fatal in
a test suite — the same test then passes on a CI runner (no GPU) and fails on a
developer's desktop (one Intel/AMD card, or a display attached).

So the suite runs against a fake machine described here, and nothing else:

  two Arc Pro B70 cards (8086:e223, 32 GB visible VRAM, 300 W hwmon cap)
  on renderD128/card0 (0000:0b:00.0) and renderD129/card1 (0000:0f:00.0),
  neither of them driving a display (no connected DRM connector, no desktop
  client), and a /proc with no GPU clients at all.

``hardware`` exposes the three seams this module patches — ``SYSFS_ROOT``,
``PROC_ROOT`` and ``_render_accessible`` — so the real detection code runs
unchanged against the fake tree (sysfs device enumeration, display detection,
PCI ids, VRAM, hwmon). Tests that want a different machine (a display card, a
four-card host, a non-B70 die) inject their own ``sysfs_root=``/``clients=``
and are unaffected.

``B70_TEST_HOST=empty`` points the same seams at a path with no devices, which
is what a runner without a GPU looks like; the suite has to pass there too.
"""
import contextlib
import os
import tempfile
from pathlib import Path

#: (PCI address, DRM card node, render node) of the two fake B70s.
CARDS = (
    ("0000:0b:00.0", "card0", "renderD128"),
    ("0000:0f:00.0", "card1", "renderD129"),
)
VENDOR = "0x8086"
DEVICE = "0xe223"            # the Arc Pro B70 die
SUBSYSTEM_VENDOR = "0x8086"
SUBSYSTEM_DEVICE = "0x1701"  # Intel reference board
VRAM_TOTAL_MIB = 32656       # visible VRAM on the 32 GB card
VRAM_USED_MIB = 512          # engine idle: below BUSY_VRAM_MIB, never "busy"
POWER_CAP_UW = 300_000_000   # stock hwmon power1_cap: above every recipe's target

#: A root with no devices at all — the "runner without a GPU" view.
EMPTY_ROOT = "/nonexistent/b70-test-empty-host"

#: What this module replaced, kept so a repeated install() stays idempotent.
_ORIGINAL = {}

#: The fake /proc a test scans through the default ``gpu_clients()`` call, or
#: None (no clients). Set by :func:`proc_tree`.
_CLIENT_ROOT = [None]


def want_empty():
    """``B70_TEST_HOST=empty`` simulates a machine with no GPU (CI)."""
    return os.environ.get("B70_TEST_HOST", "").strip().lower() == "empty"


def build_sysfs(root):
    """Write the fake sysfs tree under *root* and return it.

    Layout follows the real one closely enough for
    :func:`b70launcher.hardware.hardware_preflight`: ``class/drm/{card,render}``
    symlinks into ``devices/pci0000:00/<pci>``, one ``class/hwmon/hwmonN`` per
    card, ``mem_info_vram_*`` in bytes, and no DRM connector at all (so no card
    is a display card). PCIe link files are deliberately absent: the tree never
    claims a link speed it does not have, and preflight then reports an unknown
    link instead of a warning the fake machine cannot justify.
    """
    root = Path(root)
    drm = root / "class" / "drm"
    hwmon = root / "class" / "hwmon"
    pci = root / "bus" / "pci" / "devices"
    for folder in (drm, hwmon, pci):
        folder.mkdir(parents=True, exist_ok=True)
    total = VRAM_TOTAL_MIB * 1024 * 1024
    used = VRAM_USED_MIB * 1024 * 1024
    for index, (address, card, render) in enumerate(CARDS):
        dev = root / "devices" / "pci0000:00" / address
        (dev / "drm").mkdir(parents=True, exist_ok=True)
        for name, value in (("vendor", VENDOR), ("device", DEVICE),
                            ("subsystem_vendor", SUBSYSTEM_VENDOR),
                            ("subsystem_device", SUBSYSTEM_DEVICE)):
            (dev / name).write_text(value + "\n")
        (dev / "mem_info_vram_total").write_text(str(total))
        (dev / "mem_info_vram_used").write_text(str(used))
        (dev / "mem_info_vram_free").write_text(str(total - used))
        for node in (card, render):
            nodedir = dev / "drm" / node
            nodedir.mkdir(exist_ok=True)
            (nodedir / "device").symlink_to(Path("..") / "..")
            (drm / node).symlink_to(nodedir)
        hm = hwmon / f"hwmon{index}"
        hm.mkdir()
        (hm / "name").write_text("xe\n")
        (hm / "power1_cap").write_text(str(POWER_CAP_UW))
        (hm / "energy1_input").write_text("0")
        (hm / "temp1_input").write_text(str((40 + index) * 1000))
        (hm / "device").symlink_to(dev)
    return root


def install(tree_root=None):
    """Point ``b70launcher.hardware``'s probe roots at the fake machine.

    *tree_root* is where the fake sysfs tree is written (a fresh temp dir when
    omitted, so a child process can call this on its own). Patches are plain
    module attributes, so a test may still override them per case.
    """
    from b70launcher import hardware
    if want_empty():
        hardware.SYSFS_ROOT = EMPTY_ROOT
        hardware.PROC_ROOT = EMPTY_ROOT
    else:
        root = Path(tree_root) if tree_root else Path(tempfile.mkdtemp(prefix="b70-test-host-"))
        hardware.SYSFS_ROOT = str(build_sysfs(root / "sys"))
        proc = root / "proc"
        proc.mkdir(parents=True, exist_ok=True)   # exists, holds no pid
        hardware.PROC_ROOT = str(proc)
    hardware._render_accessible = lambda name: True
    # xe debugfs VRAM needs root (`sudo -n cat`); the fake machine answers
    # from its own numbers so no test ever forks sudo
    hardware._vram_mm = lambda pci: (None, None) if want_empty() else (
        round(VRAM_USED_MIB / 1024, 2), round(VRAM_TOTAL_MIB / 1024, 1))
    # The default /proc scan reads the real host and forks a client scanner (the
    # production path tries `sudo -n` first). Nothing in the suite may do that,
    # so the default view has no clients at all; a test that wants clients calls
    # gpu_clients(proc_root=...) on a fake tree, or runs inside proc_tree(root),
    # which makes the default call scan that tree. Both run the real scan.
    real_clients = _ORIGINAL.setdefault("gpu_clients", hardware.gpu_clients)

    def gpu_clients(proc_root=None):
        proc_root = _CLIENT_ROOT[0] if proc_root is None else proc_root
        return [] if proc_root is None else real_clients(proc_root)

    hardware.gpu_clients = gpu_clients
    # the fake tree must never be served from a cache filled by another view
    hardware.PREFLIGHT_CACHE.update({"data": None, "ts": 0.0})
    hardware.CLIENT_CACHE.update({"ts": 0.0, "data": []})


def fdinfo(cid="", vram_total_kib=None, vram_res_kib=None):
    """The ``/proc/<pid>/fdinfo/<fd>`` text of a render-node fd."""
    lines = ["pos:\t0", "flags:\t02100002", "mnt_id:\t29", "ino:\t100"]
    if cid:
        lines.append(f"drm-client-id:\t{cid}")
    lines.append("drm-pdev:\t0000:0a:00.0")
    if vram_total_kib is not None:
        lines.append(f"drm-total-vram0:\t{vram_total_kib}")
    if vram_res_kib is not None:
        lines.append(f"drm-resident-vram0:\t{vram_res_kib}")
    return "\n".join(lines) + "\n"


def render_fd(cid="", node="renderD128", num=3, **kw):
    """One ``(fd number, target, fdinfo)`` entry for :func:`add_process`."""
    return (num, f"/dev/dri/{node}", fdinfo(cid, **kw))


def add_process(root, pid, exe, fds=(), cmdline=None, cgroup="0::/fake.slice\n",
                ppid=1, pgid=None):
    """One fake ``/proc/<pid>``: exe symlink, cmdline, cgroup, fd symlinks +
    fdinfo files, and a ``stat`` line that names its parent (``ppid``, default
    1 = init) and process group (``pgid``, default its own pid), so a test can
    build a process tree such as launcher -> vllm -> EngineCore."""
    proc = Path(root) / str(pid)
    (proc / "fd").mkdir(parents=True)
    (proc / "fdinfo").mkdir()
    (proc / "exe").symlink_to("/nonexistent/bin/" + exe)
    (proc / "cmdline").write_bytes(
        cmdline if cmdline is not None else exe.encode() + b"\0")
    (proc / "cgroup").write_text(cgroup)
    # comm may hold spaces and parentheses: readers split after the last ")"
    (proc / "stat").write_text(
        f"{pid} ({exe} (x)) S {ppid} {pid if pgid is None else pgid} {pid} 0 -1 4194560 "
        "1 0 0 0 1 1 0 0 20 0 1 0 100 1000000 100 18446744073709551615\n")
    for num, target, info in fds:
        (proc / "fd" / str(num)).symlink_to(target)
        (proc / "fdinfo" / str(num)).write_text(info)
    return proc


@contextlib.contextmanager
def proc_tree(root):
    """Within the block the default ``hardware.gpu_clients()`` scans the fake
    ``/proc`` at *root* (the real scan, the real probe script)."""
    previous = _CLIENT_ROOT[0]
    _CLIENT_ROOT[0] = str(root)
    try:
        yield root
    finally:
        _CLIENT_ROOT[0] = previous
