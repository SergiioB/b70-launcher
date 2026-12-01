"""The suite runs on the fake host from ``fakehw/fake_host.py``, not this box.

Each case here pins one part of that contract: two Arc Pro B70 cards, no
display card, no GPU clients, and an enumerator that reports zero devices when
its root holds none — the "runner without a GPU" case. If a probe ever reads
the real machine again, one of these fails before a developer sees a red build
that only fails on their desktop.
"""
import tempfile
import unittest
from pathlib import Path

try:
    import support_env
except ImportError:
    from tests import support_env

import fake_host
from b70launcher import hardware, telemetry


class TestFakeHost(unittest.TestCase):
    """What the fixture installed in support_env, before any test touches it."""

    def setUp(self):
        # every LauncherStateCase restores the cache; this class does not, so a
        # cached real-host preflight from an earlier module cannot leak in
        hardware.PREFLIGHT_CACHE.update({"data": None, "ts": 0.0})
        hardware.CLIENT_CACHE.update({"ts": 0.0, "data": []})

    def test_probe_roots_are_the_fake_tree(self):
        if fake_host.want_empty():  # B70_TEST_HOST=empty: the no-GPU run
            self.assertEqual(hardware.SYSFS_ROOT, fake_host.EMPTY_ROOT)
            self.assertEqual(hardware.PROC_ROOT, fake_host.EMPTY_ROOT)
            return
        self.assertNotEqual(hardware.SYSFS_ROOT, "/sys")
        self.assertNotEqual(hardware.PROC_ROOT, "/proc")
        self.assertTrue(Path(hardware.SYSFS_ROOT, "class", "drm").is_dir())
        self.assertTrue(Path(hardware.SYSFS_ROOT, "class", "drm", "renderD128").exists())

    def test_preflight_reports_the_documented_cards(self):
        out = hardware.hardware_preflight()
        if fake_host.want_empty():
            self.assertEqual(out["devices"], [])
            return
        devices = out["devices"]
        self.assertEqual([d["pci"] for d in devices], [pci for pci, _c, _r in fake_host.CARDS])
        self.assertEqual([d["render"] for d in devices],
                         [f"/dev/dri/{render}" for _p, _c, render in fake_host.CARDS])
        self.assertEqual([d["card"] for d in devices],
                         [card for _p, card, _r in fake_host.CARDS])
        for dev in devices:
            self.assertTrue(dev["b70"], dev)
            self.assertTrue(dev["accessible"], dev)
            self.assertEqual((dev["vendor"], dev["device"]), (fake_host.VENDOR, fake_host.DEVICE))
            self.assertEqual(dev["label"], f"Arc Pro B70 · {dev['pci'][5:]}")
            self.assertEqual(dev["vram_total_mib"], float(fake_host.VRAM_TOTAL_MIB))
            self.assertLess(dev["vram_used_mib"], hardware.BUSY_VRAM_MIB)
            self.assertEqual(dev["power_cap_w"], fake_host.POWER_CAP_UW // 1_000_000)
            # no connected connector and no desktop client: nothing drives a screen
            self.assertFalse(dev["is_display"], dev)
            self.assertEqual(dev["desktop_vram_mib"], 0.0)
        self.assertEqual(out["profile"]["b70_count"], 2)
        self.assertFalse([b for b in out["blockers"] if "Arc Pro B70" in b or "DRM render" in b],
                         out["blockers"])
        self.assertEqual(out["blockers_by_kind"]["native"], [])

    def test_preflight_is_not_cached_for_the_fake_tree(self):
        """Caching is tied to the real /sys: a fake view must be re-read."""
        hardware.hardware_preflight()
        self.assertIsNone(hardware.PREFLIGHT_CACHE["data"])

    def test_no_gpu_clients_are_invented(self):
        self.assertEqual(hardware.gpu_clients(), [])

    def test_busy_attribution_finds_no_workload(self):
        out = hardware.enrich_busy(hardware.hardware_preflight())
        if fake_host.want_empty():
            self.assertEqual(out["devices"], [])
            return
        self.assertEqual([d["busy"] for d in out["devices"]], [False, False])
        self.assertEqual(out["default"]["gpus"], [0])
        self.assertEqual(out["clients"], [])


class TestNoGpuHost(unittest.TestCase):
    """A probe root with no devices is what a CI runner looks like."""

    def setUp(self):
        hardware.PREFLIGHT_CACHE.update({"data": None, "ts": 0.0})

    def test_empty_sysfs_root_reports_no_devices(self):
        with tempfile.TemporaryDirectory() as empty:
            out = hardware.hardware_preflight(sysfs_root=empty, clients=[])
        self.assertEqual(out["devices"], [])
        self.assertEqual(out["profile"], {"b70_count": 0, "cards": []})
        # one GPU blocker (launch_errors gives it a code, a title and a fix),
        # and it is the whole `native` list
        gpu = [f for f in out["blocker_info"]["all"] if f["error_code"].startswith("gpu_")]
        self.assertEqual([f["error_code"] for f in gpu], ["gpu_none"])
        self.assertIn(gpu[0]["error"], out["blockers"])
        self.assertEqual(out["blockers_by_kind"]["native"], [gpu[0]["error"]])
        self.assertTrue(gpu[0]["error_next"])

    def test_empty_proc_root_has_no_clients(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(hardware.gpu_clients(proc_root=empty), [])

    def test_unknown_pcie_link_is_not_invented(self):
        self.assertEqual(hardware.pcie_link("0000:0b:00.0", sysfs_root=fake_host.EMPTY_ROOT)["source"],
                         "unknown")

    def test_power_and_vram_probes_read_the_fake_host(self):
        # these probes used to read the literal /sys: on a real xe or amdgpu
        # host they reported that machine's cards inside the suite
        cards = hardware.power_probe()
        if fake_host.want_empty():
            self.assertEqual((cards, telemetry.vram_probe()), ([], None))
            return
        self.assertEqual([c["pci"] for c in cards], [address for address, _c, _r in fake_host.CARDS])
        self.assertEqual({c["cap_w"] for c in cards}, {round(fake_host.POWER_CAP_UW / 1_000_000)})
        vram = telemetry.vram_probe()
        self.assertEqual((vram["used_mib"], vram["total_mib"]),
                         (float(fake_host.VRAM_USED_MIB), float(fake_host.VRAM_TOTAL_MIB)))


if __name__ == "__main__":
    unittest.main()
