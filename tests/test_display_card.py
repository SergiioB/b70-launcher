"""F4: a card that drives the desktop is never the default launch card, and a
launch that lands on one says so before it starts.

Found end to end on a 2× Arc Pro B70 desktop: GPU 0 drove the desktop (5,213 MiB
desktop VRAM), `b70 launch inkling2-mini -e vllm -g 0` lowered the VRAM budget to
0.81 but kept the 90,112-token context, and vLLM refused after 54 s
("4.07 GiB available KV cache … estimated maximum model length 3792"). The same
recipe on the free card loaded in 99 s.

Covers the one selection policy (`hardware.default_launch_gpus`, reached from
`builders.common.default_gpus` by the CLI, the picker, the API default and the
app), the plan warning, the CLI warning before the launch POST, and that a
multi-card recipe is untouched.

No GPU, Docker or network: the machine is `fakehw/fake_host.py`'s two B70s with a
connected connector on card 0 and injected clients, and builds are dry.
"""
import argparse
import contextlib
import io
import unittest
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

import fake_host  # noqa: E402  (installed on sys.path by support_env)
from b70launcher import builders, catalog, hardware
from b70launcher.builders import common

import cli

TMP = support_env.TMPROOT
LauncherStateCase = support_env.LauncherStateCase

DESKTOP_MIB = 5213     # the real desktop footprint from the report
DESKTOP = {"pid": 10, "name": "plasmashell", "exe": "plasmashell", "render": "renderD128",
           "cid": 9, "desktop": True, "vram_mib": float(DESKTOP_MIB), "cgroup": "0::/user.slice"}
WORKLOAD = {"pid": 20, "name": "vllm", "exe": "vllm", "render": "renderD129",
            "cid": 30, "desktop": False, "vram_mib": 20000.0, "cgroup": "0::/docker-abc.scope"}
HOSTS = [0]            # one fresh fake sysfs tree per case, since build_sysfs
                       # is not idempotent on the same root


def _display_host(clients):
    """The fake two-B70 machine with a monitor on card 0, plus *clients*."""
    HOSTS[0] += 1
    root = fake_host.build_sysfs(TMP / f"display-host-{HOSTS[0]}")
    connector = root / "class" / "drm" / "card0-DP-1"
    connector.mkdir(parents=True, exist_ok=True)
    (connector / "status").write_text("connected\n")
    with mock.patch("os.access", return_value=True):
        preflight = hardware.hardware_preflight(sysfs_root=str(root), clients=clients)
    with mock.patch.object(hardware, "gpu_clients", return_value=clients):
        return hardware.enrich_busy(preflight)


# the two B70s of fake_host.py, in the shape /api/state ships them
def _devices(display=True, busy1=False):
    return [
        {"render": "/dev/dri/renderD128", "card": "card0", "b70": True, "accessible": True,
         "busy": False, "vram_total_mib": 32656.0, "is_display": display,
         "desktop_vram_mib": float(DESKTOP_MIB) if display else 0.0},
        {"render": "/dev/dri/renderD129", "card": "card1", "b70": True, "accessible": True,
         "busy": busy1, "busy_by": "vllm (PID 20)" if busy1 else "",
         "vram_total_mib": 32656.0, "is_display": False, "desktop_vram_mib": 0.0},
    ]


INKLING = {"kind": "vllm-native", "gmu": 0.93, "ctx": 106496, "ctx_safe": 90112}


def _bld(recipe, cfg=None, devices=None):
    """A plan built from the same facts the daemon has (dry, no artifact)."""
    model = {"id": "m", "name": "M", "recipes": {"vllm": recipe}}
    wants = dict({"port": 8000}, **(cfg or {}))
    warns = []
    with mock.patch.object(hardware, "hardware_preflight",
                           return_value={"devices": devices or []}):
        return common.Bld(wants, model, "vllm", recipe, None, warns), warns


class TestDefaultCard(LauncherStateCase):
    def test_default_skips_the_card_that_drives_the_desktop(self):
        pf = _display_host([DESKTOP])
        self.assertTrue(pf["devices"][0]["is_display"])
        self.assertEqual(pf["devices"][0]["desktop_vram_mib"], float(DESKTOP_MIB))
        self.assertFalse(pf["devices"][1]["is_display"])
        self.assertEqual(pf["default"]["gpus"], [1])
        # … and a build that is sent no `gpus` at all plans on card 1
        with mock.patch.object(hardware, "hardware_preflight", return_value=pf):
            plan = builders.build({"model_id": "qwen36-35b", "engine": "llamacpp",
                                   "dry_run": True})
        self.assertEqual(plan["gpus"], [1])
        self.assertNotIn("drives the desktop", " ".join(plan["warnings"]))

    def test_every_caller_reads_one_implementation(self):
        pf = _display_host([DESKTOP])
        # the CLI and the picker use the package's function, not a copy
        self.assertIs(cli.default_gpus, common.default_gpus)
        self.assertEqual(common.default_gpus({"kind": "vllm"}, pf), [1])
        # the API default when a build is sent no `gpus` at all
        with mock.patch.object(hardware, "hardware_preflight",
                               return_value={"devices": _devices()}):
            plan = builders.build({"model_id": "qwen36-35b", "engine": "llamacpp",
                                   "dry_run": True})
        self.assertEqual(plan["gpus"], [1])

    def test_desktop_vram_alone_marks_a_display_card(self):
        """No readable connector status: the desktop client's VRAM decides."""
        devices = _devices()
        devices[0]["is_display"] = False
        self.assertTrue(hardware.drives_display(devices[0]))
        self.assertEqual(hardware.default_launch_gpus(devices), [1])

    def test_default_falls_back_to_the_display_card_with_a_warning(self):
        pf = _display_host([DESKTOP, WORKLOAD])
        self.assertTrue(pf["devices"][1]["busy"])          # the only free card left
        self.assertEqual(pf["default"]["gpus"], [0])
        self.assertEqual(common.default_gpus({"kind": "vllm"}, pf), [0])
        with mock.patch.object(hardware, "hardware_preflight", return_value=pf):
            plan = builders.build({"model_id": "qwen36-35b", "engine": "llamacpp",
                                   "dry_run": True})
        warn = next(w for w in plan["warnings"] if "drives the desktop" in w)
        self.assertIn("5213 MiB", warn)
        self.assertIn("No other card is free right now", warn)

    def test_no_display_card_means_no_warning(self):
        devices = _devices(display=False)
        self.assertIsNone(hardware.display_headroom(INKLING, 90112, [0], devices))
        self.assertEqual(hardware.default_launch_gpus(devices), [0])
        b, warns = _bld(INKLING, {"gpus": [0]}, devices)
        self.assertFalse(any("drives the desktop" in w for w in warns))

    def test_a_desktop_reserve_that_still_fits_says_nothing_extra(self):
        """A few hundred MiB of desktop VRAM leaves the recipe's own budget."""
        devices = _devices()
        devices[0]["desktop_vram_mib"] = 200.0
        self.assertIsNone(hardware.display_headroom_warning(INKLING, 90112, [0], devices))


class TestDisplayLaunchWarning(LauncherStateCase):
    def test_explicit_display_card_is_kept_and_the_plan_warns(self):
        b, warns = _bld(INKLING, {"gpus": [0], "ctx": 90112},
                        _devices())
        self.assertEqual(b.gpus, [0])                      # the user's choice stands
        self.assertEqual(b.ctx, 90112)                     # explicit ctx: not touched
        self.assertEqual(b.gmu_cap, 0.81)                  # 1 - (5213 + 1024) / 32656
        warn = next(w for w in warns if "drives the desktop" in w)
        self.assertIn("5213 MiB desktop VRAM in use", warn)
        self.assertIn("0.81", warn)
        self.assertIn("90,112 context may not fit", warn)
        self.assertIn("-g 1", warn)
        self.assertIn("GPU 1 does not drive a display", warn)

    def test_non_explicit_context_steps_down_as_documented(self):
        b, warns = _bld(INKLING, {"gpus": [0]}, _devices())
        self.assertEqual(b.ctx, 90112)                     # ctx_safe
        self.assertEqual(b.ctx_source, "display-card safe preset")
        warn = next(w for w in warns if "drives the desktop" in w)
        self.assertIn("Context stepped down 106,496 → 90,112.", warn)

    def test_explicit_context_above_ctx_safe_is_not_lowered(self):
        b, warns = _bld(INKLING, {"gpus": [0], "ctx": 106496}, _devices())
        self.assertEqual(b.ctx, 106496)
        self.assertEqual(b.ctx_source, "manual override")
        warn = next(w for w in warns if "drives the desktop" in w)
        self.assertIn("106,496 context may not fit", warn)
        self.assertIn("-g 1", warn)


class TestMultiCardUnchanged(LauncherStateCase):
    def test_dual_card_recipe_still_gets_both_cards(self):
        pf = _display_host([DESKTOP])
        self.assertEqual(common.default_gpus({"gpus": [0, 1]}, pf), [0, 1])
        self.assertEqual(common.default_gpus({"tp": 2}, pf), [0, 1])
        self.assertEqual(common.default_gpus({"kind": "vllm-tp2"}, pf), [0, 1])
        # a real dual-card build keeps its indices, and gets no "use the other
        # card" hint: the display reserve only caps the budget, as before
        with mock.patch.object(hardware, "hardware_preflight", return_value=pf):
            plan = builders.build({"model_id": "nemotron-35-bolt-74b", "engine": "vllm",
                                   "dry_run": True})
        self.assertEqual(plan["gpus"], [0, 1])
        self.assertFalse(any("-g " in w for w in plan["warnings"]))
        # and the CLI's pre-launch sentence stays quiet for two cards too
        self.assertIsNone(hardware.display_headroom_warning(
            {"gmu": 0.85}, 65536, [0, 1], _devices()))


class _Client:
    """The daemon answers `b70 launch` needs; records stdout at POST time."""

    def __init__(self, preflight, out):
        self.preflight = preflight
        self.out = out
        self.posts = []
        self.at_post = ""

    def get(self, path, timeout=None):
        if path == "/api/state":
            return {"recipes": catalog.RECIPES, "running": [], "preflight": self.preflight}
        if path == "/api/scan":
            return {"matches": {}}
        return {}

    def post(self, path, obj=None, timeout=None):
        self.at_post = self.out.getvalue()
        self.posts.append((path, obj))
        return {"id": "qwen36-35b-llamacpp-8000", "status": "starting"}


class TestCliWarnsBeforeLaunch(LauncherStateCase):
    def _run(self, preflight, *extra):
        out = io.StringIO()
        client = _Client(preflight, out)
        args = cli.build_parser().parse_args(
            ["launch", "qwen36-35b", "-e", "llamacpp", "--no-wait", *extra])
        with mock.patch.object(cli, "daemon_client", return_value=client), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = cli.cmd_launch(
                argparse.Namespace(api="http://127.0.0.1:7570", token="t",
                                   json=False, quiet=True, no_autostart=True),
                args)
        return rc, client

    def _preflight(self):
        return {"devices": _devices(), "default": {"gpus": [1]}}

    def test_explicit_display_card_warns_before_the_launch_post(self):
        rc, client = self._run(self._preflight(), "-g", "0")
        self.assertEqual(rc, 0)
        self.assertTrue(client.posts)                      # it did launch
        self.assertIn("drives the desktop", client.at_post)   # … warning first
        self.assertIn("-g 1", client.at_post)
        self.assertEqual(client.posts[0][1]["gpus"], [0])   # -g 0 kept

    def test_no_warning_when_the_free_card_is_used(self):
        pf = self._preflight()
        rc, client = self._run(pf)
        self.assertEqual(rc, 0)
        self.assertNotIn("drives the desktop", client.at_post)
        self.assertEqual(client.posts[0][1]["gpus"], [1])   # the default card
        # nothing to say: the CLI asks the one shared policy
        self.assertIsNone(cli._display_launch_warning({"gmu": 0.93}, 90112, [1], pf))


class TestPickerMarksTheDisplayCard(LauncherStateCase):
    def test_picker_preselects_the_free_card_and_marks_the_display_one(self):
        state = {"running": [], "preflight": {"devices": _devices(),
                                              "default": {"gpus": [1]}}}
        model = {"id": "m", "name": "M"}
        recipe = {"kind": "llamacpp", "ctx": 32768, "ctx_safe": 32768, "ctx_max": 32768}
        args = argparse.Namespace(gpus=None, ctx=None, port=None)
        out = io.StringIO()
        with mock.patch("builtins.input", side_effect=["", "32768", "8015"]), \
                contextlib.redirect_stdout(out):
            cli._interactive_launch_opts(state, model, "llamacpp", recipe, args)
        shown = out.getvalue()
        self.assertEqual(args.gpus, "1")                   # the free card, by default
        self.assertIn("[1] GPU 1", shown)
        self.assertIn("★ default", shown)
        self.assertIn("display card", shown)                # why GPU 0 is not it
        self.assertIn("5,213 MiB desktop", shown)


if __name__ == "__main__":
    unittest.main()
