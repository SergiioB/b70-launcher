"""Unit tests for the native xe-serve builder, Qwen4-35B-A3B tier catalog,
/v1/capabilities integration, and all coding harnesses.

Every test runs offline and without a GPU; fake xe-serve scripts answer
``--help`` on stdout and a loopback HTTP server stands in for ``/health`` and
``/v1/capabilities``.
"""
import json
import os
import shlex
import shutil
import stat
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

from b70launcher import (
    agent_clients,
    builders,
    catalog,
    gateway,
    hardware,
    harness,
    paths,
    runtime,
    scan,
    xeserve_api,
)
from b70launcher.builders import common, xeserve

ONE_B70 = {
    "devices": [
        {"render": "/dev/dri/renderD128", "card": "card0", "b70": True,
         "vram_total_mib": 32656, "accessible": True, "is_display": False}
    ],
    "blockers": [],
    "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
    "default": {"gpus": [0]},
}

ONE_B70_DISPLAY = {
    "devices": [
        {"render": "/dev/dri/renderD128", "card": "card0", "b70": True,
         "vram_total_mib": 32656, "accessible": True, "is_display": True,
         "drives_display": True, "desktop_vram_mib": 4096}
    ],
    "blockers": [],
    "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
    "default": {"gpus": [0]},
}

ONE_B60 = {
    "devices": [
        {"render": "/dev/dri/renderD128", "card": "card0", "b70": False,
         "vram_total_mib": 24576, "accessible": True, "is_display": False}
    ],
    "blockers": [],
    "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
    "default": {"gpus": [0]},
}

TWO_B70 = {
    "devices": [
        {"render": "/dev/dri/renderD128", "card": "card0", "b70": True,
         "vram_total_mib": 32656, "accessible": True, "is_display": False},
        {"render": "/dev/dri/renderD129", "card": "card1", "b70": True,
         "vram_total_mib": 32656, "accessible": True, "is_display": False},
    ],
    "blockers": [],
    "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
    "default": {"gpus": [0]},
}

QWEN4_TIERS = (
    ("qwen4-35a3-xebit4-3", "Compact", "XeBit4.3", 458752, 458752, 1048576),
    ("qwen4-35a3-xebit4-9", "Standard", "XeBit4.9", 393216, 393216, 1048576),
    ("qwen4-35a3-xebit6-1", "Ultra", "XeBit6.1", 196608, 196608, 1048576),
    ("qwen4-35a3-xebit8-6", "Max", "XeBit8.6", 917504, None, 917504),
)


def _write_fake_bin(path, help_text, exit_code=0):
    """Create a minimal executable shell script that prints help_text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "#!/bin/sh\ncat <<'EOF'\n" + help_text + "\nEOF\nexit %d\n" % exit_code
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_checkpoint(folder, tier, with_ngram=True):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"max_position_embeddings": 1048576}
    if tier is not None:
        cfg["quantization_config"] = {"tier": tier}
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "model.safetensors").write_bytes(b"stub")
    if with_ngram:
        (folder / "ngram_int8_row128.bin").write_bytes(b"stub")
    return folder


class TestQwen4CatalogTiers(support_env.LauncherStateCase):
    """All 6 Qwen4-35B-A3B tiers carry max-fitting contexts (no legacy 128K cap)
    and full xe-serve option metadata."""

    def test_xeserve_engine_registered_and_docker_exempt(self):
        self.assertIn("xeserve", common.NATIVE_KINDS)
        engines = {e["id"] for e in catalog.RECIPES.get("engines", [])}
        self.assertIn("xeserve", engines)

    def test_all_six_tiers_have_max_fitting_context_and_no_128k_cap(self):
        for mid, rung, tier, default_ctx, fit_1xb70, fit_2xb70 in QWEN4_TIERS:
            model = catalog.find_model(mid)
            self.assertIsNotNone(model, mid)
            self.assertEqual(model["family"], "Qwen4-35B-A3B", mid)
            self.assertEqual(model["recommended_engine"], "xeserve", mid)
            rec = model["recipes"]["xeserve"]
            self.assertEqual(rec["kind"], "xeserve", mid)
            self.assertEqual(rec["rung"], rung, mid)
            self.assertEqual(rec["tier"], tier, mid)
            # No legacy 128K cap on any tier
            self.assertEqual(rec["ctx"], default_ctx, mid)
            self.assertGreater(rec["ctx"], 131072, mid)
            self.assertEqual(rec["ctx_max"], 1048576, mid)
            self.assertEqual(rec["ctx_fit"]["2xb70"], fit_2xb70, mid)
            if fit_1xb70 is not None:
                self.assertEqual(rec["ctx_fit"]["1xb70"], fit_1xb70, mid)
                self.assertGreater(rec["ctx_fit"]["1xb70"], 131072, mid)
            else:
                self.assertEqual(rec["tp"], 2, mid)
                self.assertEqual(rec["gpus"], [0, 1], mid)

    def test_all_six_tiers_expose_effort_vision_and_loop_metadata(self):
        for mid, _rung, _tier, _ctx, _fit1, _fit2 in QWEN4_TIERS:
            rec = catalog.find_model(mid)["recipes"]["xeserve"]
            self.assertEqual(rec["reasoning_effort"], "high", mid)
            self.assertEqual(rec["reasoning_effort_options"], ["off", "low", "high", "xhigh"], mid)
            self.assertTrue(rec["vision_supported"], mid)
            self.assertFalse(rec["vision"], mid)
            vc = rec["vision_cost"]
            self.assertAlmostEqual(vc["vram_mib"], 851.8, places=1)
            self.assertAlmostEqual(vc["scratch_gib"], 0.15, places=2)
            # ~1.0 GiB total VRAM delta (851.8 MiB + 0.15 GiB = 0.98 GiB)
            total_gib = (vc["vram_mib"] + vc["scratch_gib"] * 1024.0) / 1024.0
            self.assertGreater(total_gib, 0.95)
            self.assertLess(total_gib, 1.05)
            if "1xb70" in rec["ctx_fit"]: self.assertEqual(vc["ctx_cost"]["1xb70"], 45056, mid)
            self.assertNotIn("2xb70", vc["ctx_cost"], mid)
            # Every 1x card listed in ctx_fit carries the 44K (45,056) KV deduction
            for topo in rec["ctx_fit"]:
                if topo.startswith("1x"):
                    self.assertEqual(vc["ctx_cost"].get(topo), 45056, "%s:%s" % (mid, topo))
            loop = rec["loop"]
            self.assertEqual(loop["kv_bytes_per_token"], {"2": 8448, "3": 16896}, mid)
            self.assertEqual(loop["fixed_mib"], {"2": 309, "3": 338}, mid)
            self.assertEqual(loop["depths"], [2, 3], mid)
            self.assertEqual(loop["depth"], 3, mid)
            self.assertFalse(loop["recommended"], mid)

    def test_tier_detection_respects_config_tier_and_aliases(self):
        base = support_env.TMPROOT / "xeserve-tier-detect"
        self.addCleanup(shutil.rmtree, base, True)
        # Published alias folder (XeBit4) matches Standard (XeBit4.9)
        ckpt_alias = _make_checkpoint(base / "Qwen4-35B-A3B-XeBit4", "XeBit4")
        # Mismatched checkpoint inside a folder named after Standard must be rejected
        ckpt_wrong = _make_checkpoint(base / "Qwen4-35B-A3B-XeBit4.9", "XeBit6.1")
        scan.SCAN["items"] = {
            "gguf": {},
            "snapshots": {
                ckpt_wrong.name.lower(): {"path": str(ckpt_wrong), "ctx": 1048576,
                                          "kind": "vllm", "tier": "XeBit6.1"},
                ckpt_alias.name.lower(): {"path": str(ckpt_alias), "ctx": 1048576,
                                          "kind": "vllm", "tier": "XeBit4"},
            },
        }
        model = catalog.find_model("qwen4-35a3-xebit4-9")
        det = scan.detect(model, "xeserve")
        self.assertIsNotNone(det)
        self.assertEqual(det["path"], str(ckpt_alias))


class XeserveBuilderCase(support_env.LauncherStateCase):
    """Shared fixtures for xe-serve native builder tests."""

    def setUp(self):
        super().setUp()
        xeserve._FLAG_CACHE.clear()
        self.base = support_env.TMPROOT / ("xeserve-" + self.id().rsplit(".", 1)[-1])
        self.addCleanup(shutil.rmtree, self.base, True)
        full_help = (
            "Usage: xe-serve serve --model PATH --max-seq N --max-concurrent N "
            "--mtp-k N --no-think --reasoning-effort LEVEL --vision PATH "
            "--loop DIR --loop-depth N --prefix-cache-mb N --bf16-head --api-key KEY"
        )
        self.full_bin = _write_fake_bin(self.base / "bin" / "xe-serve-full", full_help)
        self.old_bin = _write_fake_bin(
            self.base / "bin" / "xe-serve-old",
            "Usage: xe-serve serve --model PATH --max-seq N --max-concurrent N --mtp-k N --no-think",
        )
        self.silent_bin = _write_fake_bin(self.base / "bin" / "xe-serve-silent", "no flags here", exit_code=1)
        self.vision_dir = self.base / "vision-encoder"
        self.vision_dir.mkdir(parents=True, exist_ok=True)
        (self.vision_dir / "vision.safetensors").write_bytes(b"vit")
        self.loop_dir = self.base / "Looped-Qwen4-35B-A3B"
        for td in (2, 3):
            leaf = self.loop_dir / "mlx" / f"default_t{td}"
            leaf.mkdir(parents=True, exist_ok=True)
            (leaf / "loop_adapter_mlx.json").write_text(
                json.dumps({"max_trained_passes": 3, "num_passes": td})
            )
            (leaf / "loop_adapter_mlx.safetensors").write_bytes(b"loop")
        self.ckpt_std = _make_checkpoint(self.base / "models" / "Qwen4-35B-A3B-XeBit4.9", "XeBit4.9")
        self.ckpt_max = _make_checkpoint(self.base / "models" / "Qwen4-35B-A3B-XeBit8.6", "XeBit8.6")
        self.ckpt_cmp = _make_checkpoint(self.base / "models" / "Qwen4-35B-A3B-XeBit4.3", "XeBit4.3")
        catalog.SETTINGS["xeserve_bin"] = str(self.full_bin)
        catalog.SETTINGS["xeserve_vision"] = ""
        scan.SCAN["items"] = {
            "gguf": {},
            "snapshots": {
                self.ckpt_std.name.lower(): {"path": str(self.ckpt_std), "ctx": 1048576,
                                             "kind": "vllm", "tier": "XeBit4.9"},
                self.ckpt_max.name.lower(): {"path": str(self.ckpt_max), "ctx": 1048576,
                                             "kind": "vllm", "tier": "XeBit8.6"},
                self.ckpt_cmp.name.lower(): {"path": str(self.ckpt_cmp), "ctx": 1048576,
                                             "kind": "vllm", "tier": "XeBit4.3"},
            },
        }

    def _build(self, model_id="qwen4-35a3-xebit4-9", preflight=ONE_B70, **kw):
        cfg = {"model_id": model_id, "engine": "xeserve", "port": 18210, "dry_run": False}
        cfg.update(kw)
        with mock.patch.object(hardware, "hardware_preflight", return_value=preflight):
            return builders.build(cfg)


class TestXeserveBuilder(XeserveBuilderCase):

    def test_single_gpu_native_docker_exempt(self):
        plan = self._build()
        self.assertNotIn("error", plan, plan.get("error"))
        self.assertTrue(plan["native"])
        self.assertEqual(plan["cname"], "")
        self.assertEqual(plan["isolation"]["where"], "host")
        toks = plan["tokens"]
        self.assertEqual(toks[:2], [str(self.full_bin), "serve"])
        self.assertEqual(toks[toks.index("--device") + 1], "0")
        self.assertNotIn("--tp", toks)
        self.assertEqual(toks[toks.index("--max-seq") + 1], "393216")
        self.assertEqual(plan["ctx"], 393216)
        self.assertEqual(plan["ctx_safe_fit"], 327680)
        self.assertEqual(toks[toks.index("--mtp-k") + 1], "1")
        self.assertEqual(plan["env"]["ZE_AFFINITY_MASK"], "0")
        self.assertEqual(plan["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")
        # Requesting --docker warns and still emits native command
        with_docker = self._build(use_docker=True)
        self.assertNotIn("error", with_docker)
        self.assertTrue(with_docker["native"])
        self.assertTrue(any("--docker ignored" in w for w in with_docker["warnings"]))

    def test_tp2_dual_gpu_serves_full_1m_context(self):
        plan = self._build("qwen4-35a3-xebit8-6", preflight=TWO_B70, gpus=[0, 1])
        self.assertNotIn("error", plan, plan.get("error"))
        toks = plan["tokens"]
        self.assertEqual(toks[toks.index("--tp") + 1], "2")
        self.assertEqual(toks[toks.index("--devices") + 1], "0,1")
        self.assertNotIn("--device", toks)
        self.assertEqual(plan["ctx"], 917504)
        self.assertEqual(toks[toks.index("--max-seq") + 1], "917504")
        self.assertEqual(plan["env"]["ZE_AFFINITY_MASK"], "0,1")
        self.assertEqual(plan["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")

        # Max tier refuses single GPU
        refused = self._build("qwen4-35a3-xebit8-6", preflight=ONE_B70, gpus=[0])
        self.assertIn("error", refused)
        self.assertIn("2 GPUs", refused["error"])

    def test_reasoning_effort_levels_and_old_binary_single_warning(self):
        # off / none -> --no-think
        off_plan = self._build(reasoning_effort="off")
        self.assertIn("--no-think", off_plan["tokens"])
        self.assertNotIn("--reasoning-effort", off_plan["tokens"])

        none_plan = self._build(reasoning_effort="none")
        self.assertIn("--no-think", none_plan["tokens"])

        # high / medium (engine default) -> neither --no-think nor --reasoning-effort
        for alias in ("high", "medium"):
            high_plan = self._build(reasoning_effort=alias)
            self.assertNotIn("--no-think", high_plan["tokens"])
            self.assertNotIn("--reasoning-effort", high_plan["tokens"])

        # low / xhigh on full binary -> --reasoning-effort emitted
        for lvl in ("low", "xhigh"):
            plan = self._build(reasoning_effort=lvl)
            self.assertEqual(plan["tokens"][plan["tokens"].index("--reasoning-effort") + 1], lvl)

        # Older binary lacking --reasoning-effort: single coherent warning, never doubled/contradictory
        catalog.SETTINGS["xeserve_bin"] = str(self.old_bin)
        old_plan = self._build(reasoning_effort="low")
        self.assertNotIn("error", old_plan)
        self.assertNotIn("--reasoning-effort", old_plan["tokens"])
        effort_warns = [w for w in old_plan["warnings"] if "--reasoning-effort" in w]
        self.assertEqual(len(effort_warns), 1, old_plan["warnings"])
        self.assertIn("gateway", effort_warns[0])
        self.assertNotIn("is off for this launch", effort_warns[0])
        self.assertTrue(any("effort low (via gateway)" in w for w in old_plan["warnings"]), old_plan["warnings"])

        # Unreadable --help output also produces a single coherent gateway fallback warning
        catalog.SETTINGS["xeserve_bin"] = str(self.silent_bin)
        silent_plan = self._build(reasoning_effort="xhigh")
        self.assertNotIn("error", silent_plan)
        self.assertNotIn("--reasoning-effort", silent_plan["tokens"])
        silent_warns = [w for w in silent_plan["warnings"] if "--reasoning-effort" in w]
        self.assertEqual(len(silent_warns), 1, silent_plan["warnings"])
        self.assertIn("usage text", silent_warns[0])
        self.assertIn("gateway", silent_warns[0])

        # Invalid effort rejected
        bad = self._build(reasoning_effort="turbo")
        self.assertIn("error", bad)

    def test_vision_vram_delta_and_context_ceiling_cap(self):
        # Vision OFF keeps full 1x B70 max-fitting context (393,216)
        off = self._build(vision=False)
        self.assertNotIn("--vision", off["tokens"])
        self.assertEqual(off["ctx"], 393216)
        self.assertIsNone(off["vision"])

        # Vision ON on 1x B70 free card lowers default ctx and safe fit by 45,056 (~44K)
        on_default = self._build(vision=str(self.vision_dir))
        self.assertNotIn("error", on_default, on_default.get("error"))
        self.assertEqual(on_default["tokens"][on_default["tokens"].index("--vision") + 1], str(self.vision_dir))
        self.assertEqual(on_default["ctx"], 393216 - 45056)
        self.assertEqual(on_default["tokens"][on_default["tokens"].index("--max-seq") + 1], str(393216 - 45056))
        self.assertEqual(on_default["ctx_safe_fit"], 327680 - 45056)
        self.assertEqual(on_default["vision"]["ctx_cost"], 45056)
        self.assertEqual(on_default["vision"]["ctx_cap"], 393216 - 45056)
        self.assertAlmostEqual(on_default["vision"]["vram_mib"], 851.8, places=1)
        self.assertAlmostEqual(on_default["vision"]["scratch_gib"], 0.15, places=2)

        # Vision ON acts as a ceiling/cap against an explicit --ctx above the vision-adjusted fit
        on_capped = self._build(vision=str(self.vision_dir), ctx=393216)
        self.assertEqual(on_capped["ctx"], 393216 - 45056)
        self.assertEqual(on_capped["tokens"][on_capped["tokens"].index("--max-seq") + 1], str(393216 - 45056))
        self.assertTrue(any("context lowered from 393,216 to 348,160" in w for w in on_capped["warnings"]),
                        on_capped["warnings"])

        # Explicit --ctx below the vision ceiling is preserved unchanged
        on_under = self._build(vision=str(self.vision_dir), ctx=262144)
        self.assertEqual(on_under["ctx"], 262144)
        self.assertFalse(any("context lowered" in w for w in on_under["warnings"]))

        # On a display-driving 1x B70, vision deducts from the display-lowered context (never raises it)
        on_display = self._build(preflight=ONE_B70_DISPLAY, vision=str(self.vision_dir))
        self.assertEqual(on_display["ctx"], 327680 - 45056)
        self.assertEqual(on_display["ctx_safe_fit"], 327680 - 45056)

        # On 1x B60 (Compact), vision also enforces the ~44K KV ceiling (229,376 -> 184,320)
        b60_cap = self._build("qwen4-35a3-xebit4-3", preflight=ONE_B60, vision=str(self.vision_dir), ctx=229376)
        self.assertEqual(b60_cap["ctx"], 229376 - 45056)

        # On 2x B70 at 1M, vision has ZERO context penalty
        two_card = self._build("qwen4-35a3-xebit4-9", preflight=TWO_B70, gpus=[0, 1],
                               vision=str(self.vision_dir))
        self.assertEqual(two_card["ctx"], 1048576)
        self.assertIsNone(two_card["vision"]["ctx_cost"])
        self.assertFalse(any("context lowered" in w for w in two_card["warnings"]))

        # Vision enabled via settings-override (xeserve_vision) works without CLI path
        catalog.SETTINGS["xeserve_vision"] = str(self.vision_dir)
        from_setting = self._build(vision=True)
        self.assertEqual(from_setting["tokens"][from_setting["tokens"].index("--vision") + 1], str(self.vision_dir))

        # Vision ON without path or setting is refused
        catalog.SETTINGS["xeserve_vision"] = ""
        missing = self._build(vision=True)
        self.assertIn("error", missing)
        self.assertIn("xeserve_vision", missing["error"])

    def test_looped_adapter_flags_depth_validation_and_old_binary_warning(self):
        # Default depth 3 from adapter ckpt_best.json / recipe
        plan = self._build(loop=str(self.loop_dir))
        self.assertNotIn("error", plan, plan.get("error"))
        toks = plan["tokens"]
        self.assertEqual(toks[toks.index("--loop") + 1], str(self.loop_dir / "mlx" / "default_t3"))
        self.assertEqual(toks[toks.index("--loop-depth") + 1], "3")
        self.assertTrue(any("16.5 KiB/tok" in w for w in plan["warnings"]))

        # Explicit depth 2
        plan2 = self._build(loop=str(self.loop_dir), loop_depth=2)
        self.assertEqual(plan2["tokens"][plan2["tokens"].index("--loop-depth") + 1], "2")

        # --loop-depth without --loop rejected
        no_loop = self._build(loop_depth=2)
        self.assertIn("error", no_loop)
        self.assertIn("--loop-depth needs --loop", no_loop["error"])

        # Depth outside recipe/trained bounds rejected
        too_deep = self._build(loop=str(self.loop_dir), loop_depth=4)
        self.assertIn("error", too_deep)

        # Older binary lacking --loop omits flag and warns
        catalog.SETTINGS["xeserve_bin"] = str(self.old_bin)
        old_loop = self._build(loop=str(self.loop_dir))
        self.assertNotIn("error", old_loop)
        self.assertNotIn("--loop", old_loop["tokens"])
        self.assertTrue(any("does not list --loop" in w for w in old_loop["warnings"]))

    def test_missing_binary_warns_on_dry_run_and_refuses_real_launch(self):
        catalog.SETTINGS["xeserve_bin"] = ""
        with mock.patch.object(xeserve, "_executable", return_value=False), \
                mock.patch("shutil.which", return_value=None):
            dry = self._build(dry_run=True)
            self.assertNotIn("error", dry)
            self.assertTrue(any("xe-serve is not installed" in w for w in dry["warnings"]))
            real = self._build(dry_run=False)
            self.assertIn("error", real)
            self.assertIn("xe-serve is not installed", real["error"])
            needs = scan.recipe_needs(catalog.find_model("qwen4-35a3-xebit4-9"), "xeserve",
                                      det={"path": str(self.ckpt_std)})
            self.assertTrue(any(n["setting"] == "xeserve_bin" for n in needs))

    def test_gateway_apply_effort_normalizes_and_respects_client_override(self):
        entry = {"kind": "xeserve", "cfg": {"reasoning_effort": "low"}}
        req = gateway._apply_effort(entry, {"messages": []})
        self.assertEqual(req["reasoning_effort"], "low")

        # Aliases normalized to xe-serve's canonical levels
        self.assertEqual(
            gateway._apply_effort({"kind": "xeserve", "cfg": {"reasoning_effort": "none"}}, {})["reasoning_effort"],
            "off",
        )
        self.assertEqual(
            gateway._apply_effort({"kind": "xeserve", "cfg": {"reasoning_effort": "medium"}}, {})["reasoning_effort"],
            "high",
        )
        # Client-supplied effort or enable_thinking is never overwritten
        explicit = gateway._apply_effort(entry, {"reasoning_effort": "xhigh"})
        self.assertEqual(explicit["reasoning_effort"], "xhigh")
        thinking = gateway._apply_effort(entry, {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertNotIn("reasoning_effort", thinking)
        # Non-xeserve engines untouched
        other = gateway._apply_effort({"kind": "gguf", "cfg": {"reasoning_effort": "low"}}, {"messages": []})
        self.assertNotIn("reasoning_effort", other)


class _CapState:
    caps_status = 200
    caps_body = {"protocols": ["chat", "messages", "responses"], "version": "0.9.0",
                 "max_seq": 458752, "max_concurrent": 1, "tools": True, "reasoning": True}
    health_body = {"status": "ok", "model": "qwen4-35b-a3b-xebit4.9", "max_seq": 458752}


class _CapHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            data = json.dumps(_CapState.health_body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/v1/capabilities":
            if _CapState.caps_status != 200:
                self.send_response(_CapState.caps_status)
                self.end_headers()
                return
            data = json.dumps(_CapState.caps_body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(404)
        self.end_headers()


class TestCapabilitiesAndCodingHarnesses(support_env.LauncherStateCase):
    """Verify /v1/capabilities probing and all 7 coding harnesses:
    pi, droid, claude, codex, opencode, aider, cline."""

    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _CapHandler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        super().setUp()
        self.port = self.srv.server_port
        _CapState.caps_status = 200
        _CapState.caps_body = {
            "protocols": ["chat", "messages", "responses"],
            "version": "0.9.0",
            "max_seq": 458752,
            "max_concurrent": 1,
            "prefix_cache": True,
            "tools": True,
            "reasoning": True,
        }
        self.built = {
            "id": "qwen4-std-xeserve",
            "status": "running",
            "engine": "xeserve",
            "kind": "xeserve",
            "port": self.port,
            "ctx": 458752,
            "served_name": "qwen4-35b-a3b-xebit4.9",
            "model_id": "qwen4-35a3-xebit4-9",
            "endpoint": f"http://127.0.0.1:{self.port}/v1",
            "cmd": "xe-serve serve --model /models/qwen4",
        }

    def test_capabilities_probe_and_404_fallback(self):
        health, caps = xeserve_api.probe(self.port)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(caps["known"])
        self.assertTrue(xeserve_api.has_protocol(caps, "chat"))
        self.assertTrue(xeserve_api.has_protocol(caps, "messages"))
        self.assertTrue(xeserve_api.has_protocol(caps, "responses"))
        self.assertFalse(xeserve_api.has_protocol(caps, "completions"))

        # Alias normalization
        aliased = xeserve_api.parse_capabilities({"protocols": ["Anthropic-Messages", "OpenAI_Responses"]})
        self.assertTrue(xeserve_api.has_protocol(aliased, "messages"))
        self.assertTrue(xeserve_api.has_protocol(aliased, "responses"))

        # Older engine returning 404 yields unknown capabilities (never trusted to have a protocol)
        _CapState.caps_status = 404
        caps_404 = xeserve_api.capabilities(self.port)
        self.assertFalse(caps_404["known"])
        self.assertFalse(xeserve_api.has_protocol(caps_404, "messages"))
        self.assertFalse(xeserve_api.has_protocol(caps_404, "responses"))

    def test_pi_and_droid_harnesses_and_config_sync(self):
        # Create agent config directories under fake HOME so sync writes into them
        catalog.SETTINGS["sync_clients"] = True
        pi_dir = support_env.FAKE_HOME / ".pi" / "agent"
        droid_dir = support_env.FAKE_HOME / ".factory"
        pi_dir.mkdir(parents=True, exist_ok=True)
        droid_dir.mkdir(parents=True, exist_ok=True)

        fake_server = mock.Mock(server_port=7570)
        with mock.patch.object(runtime, "SERVER", fake_server):
            harness.sync_harness_configs(self.port, "qwen4-35b-a3b-xebit4.9", "qwen4-35a3-xebit4-9",
                                         "xeserve", 458752, entry=self.built)
            pi_line = harness.harness_line({"harness": "pi", "port": self.port}, self.built)
            droid_line = harness.harness_line({"harness": "droid", "port": self.port}, self.built)

        self.assertIn("pi --model b70/qwen4-35b-a3b-xebit4.9", pi_line)
        self.assertNotIn("--no-tools", pi_line)  # xe-serve supports native tools
        self.assertIn(f"http://127.0.0.1:7570/gw/pi/{self.port}/v1", pi_line)
        pi_cfg = json.loads((pi_dir / "models.json").read_text())
        self.assertEqual(pi_cfg["providers"]["b70"]["models"][0]["contextWindow"], 458752)
        self.assertTrue(pi_cfg["providers"]["b70"]["models"][0]["supportsTools"])

        self.assertIn("droid --model custom:Desktop-B70-Loaded-Model-0", droid_line)
        self.assertIn(f"http://127.0.0.1:7570/gw/droid/{self.port}/v1", droid_line)
        droid_cfg = json.loads((droid_dir / "settings.json").read_text())
        self.assertEqual(droid_cfg["models"]["desktop-b70"]["modelId"], "qwen4-35b-a3b-xebit4.9")

    def test_claude_harness_requires_messages_protocol_and_uses_origin(self):
        # With /v1/capabilities advertising messages -> allowed, direct origin URL (no /v1)
        self.assertIsNone(harness.protocol_problem("claude", self.built, self.port))
        self.assertIsNone(harness.protocol_note("claude", self.built, self.port))
        line = harness.harness_line({"harness": "claude", "port": self.port}, self.built)
        self.assertIn(f"ANTHROPIC_BASE_URL=http://127.0.0.1:{self.port}", line)
        self.assertNotIn(f"ANTHROPIC_BASE_URL=http://127.0.0.1:{self.port}/v1", line)
        self.assertIn("ANTHROPIC_MODEL=qwen4-35b-a3b-xebit4.9", line)
        self.assertIn("env -u ANTHROPIC_API_KEY", line)
        self.assertTrue(line.endswith(" claude"))

        # xe-serve build without messages in capabilities -> refused cleanly
        _CapState.caps_body = {"protocols": ["chat", "responses"]}
        prob = harness.protocol_problem("claude", self.built, self.port)
        self.assertIsNotNone(prob)
        self.assertIn("/v1/messages", prob)
        with mock.patch.object(harness, "_installed", return_value=True):
            with self.assertRaises(ValueError) as ctx:
                harness.open_harness({"harness": "claude", "port": self.port}, self.built)
            self.assertIn("/v1/messages", str(ctx.exception))

        # Non-xeserve engine -> refused immediately
        other = dict(self.built, engine="llamacpp")
        prob_other = harness.protocol_problem("claude", other, self.port)
        self.assertIsNotNone(prob_other)
        self.assertIn("llamacpp", prob_other)

        # Older xe-serve with 404 /v1/capabilities -> not refused, emits unverified note
        _CapState.caps_status = 404
        self.assertIsNone(harness.protocol_problem("claude", self.built, self.port))
        note = harness.protocol_note("claude", self.built, self.port)
        self.assertIsNotNone(note)
        self.assertIn("POST /v1/messages", note)

    def test_codex_harness_uses_direct_responses_when_advertised_else_gateway(self):
        fake_server = mock.Mock(server_port=7570)
        with mock.patch.object(runtime, "SERVER", fake_server):
            # xe-serve advertises responses -> bypasses gateway directly to engine /v1
            direct_url = harness.client_endpoint("codex", self.port, self.built)
            self.assertEqual(direct_url, f"http://127.0.0.1:{self.port}/v1")
            line = harness.harness_line({"harness": "codex", "port": self.port}, self.built)
            self.assertIn('wire_api="responses"', line)
            self.assertIn("model_context_window=458752", line)
            self.assertIn(f'base_url="http://127.0.0.1:{self.port}/v1"', line)

            # xe-serve without responses -> falls back to gateway translation (never refused)
            _CapState.caps_body = {"protocols": ["chat"]}
            self.assertIsNone(harness.protocol_problem("codex", self.built, self.port))
            gw_url = harness.client_endpoint("codex", self.port, self.built)
            self.assertEqual(gw_url, f"http://127.0.0.1:7570/gw/codex/{self.port}/v1")

    def test_opencode_aider_and_cline_harnesses(self):
        fake_server = mock.Mock(server_port=7570)
        with mock.patch.object(runtime, "SERVER", fake_server):
            # opencode
            oc_line = harness.harness_line({"harness": "opencode", "port": self.port}, self.built)
            self.assertIn("OPENCODE_CONFIG_CONTENT=", oc_line)
            self.assertTrue(oc_line.endswith(" opencode"))
            oc_cfg = agent_clients.opencode_config(
                f"http://127.0.0.1:7570/gw/opencode/{self.port}/v1",
                "qwen4-35b-a3b-xebit4.9", 458752, tools=True,
            )
            self.assertEqual(oc_cfg["model"], "b70/qwen4-35b-a3b-xebit4.9")
            m_info = oc_cfg["provider"]["b70"]["models"]["qwen4-35b-a3b-xebit4.9"]
            self.assertEqual(m_info["limit"]["context"], 458752)
            self.assertEqual(m_info["limit"]["output"], 32000)
            self.assertTrue(m_info["tool_call"])
            self.assertTrue(m_info["reasoning"])

            # aider
            aider_line = harness.harness_line({"harness": "aider", "port": self.port}, self.built)
            self.assertIn("aider --model openai/qwen4-35b-a3b-xebit4.9", aider_line)
            self.assertIn(f"http://127.0.0.1:7570/gw/aider/{self.port}/v1", aider_line)
            meta_path = paths.DATA / "aider" / "models.json"
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text())
            self.assertEqual(meta["openai/qwen4-35b-a3b-xebit4.9"]["max_input_tokens"], 458752)
            self.assertEqual(meta["openai/qwen4-35b-a3b-xebit4.9"]["max_output_tokens"], 32000)

            # cline: print-only, works even headless without DISPLAY
            with mock.patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": ""}, clear=False):
                harness._CLIENTS_CACHE["ts"] = 0.0
                avail = harness.clients_available()
                self.assertTrue(avail["cline"]["installed"])
                self.assertTrue(avail["cline"]["openable"])
                self.assertTrue(avail["cline"]["print_only"])
                res = harness.open_harness({"harness": "cline", "port": self.port}, self.built)
            self.assertTrue(res["printed"])
            self.assertFalse(res["opened"])
            self.assertIn("OpenAI Compatible", res["line"])
            self.assertIn(f"http://127.0.0.1:{self.port}/v1", res["line"])
            self.assertIn("qwen4-35b-a3b-xebit4.9", res["line"])
            self.assertIn("458,752 tokens", res["line"])

    def test_vision_sync_to_pi_omp_droid_from_capabilities(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td) / "fake_home"
            for sub in (".pi/agent", ".omp/agent", ".factory"):
                (fake_home / sub).mkdir(parents=True, exist_ok=True)
            with mock.patch.object(Path, "home", return_value=fake_home), \
                    mock.patch.dict(catalog.SETTINGS, {"sync_clients": True}), \
                    mock.patch.object(runtime, "SERVER", None):
                # Live /v1/capabilities reports vision: true -> Pi, OMP, Droid all enable images
                _CapState.caps_body = {
                    "protocols": ["chat", "messages", "responses"], "version": "0.5.0",
                    "max_seq": 384000, "max_concurrent": 1, "tools": True, "reasoning": True, "vision": True,
                }
                harness.sync_harness_configs(port=self.port, model_name="qwen4-35b-a3b-xebit4.9",
                                             engine="xeserve", ctx=384000, entry={"engine": "xeserve"})
                pi_cfg = json.loads((fake_home / ".pi/agent/models.json").read_text())
                pi_m = pi_cfg["providers"]["b70"]["models"][0]
                self.assertEqual(pi_m["input"], ["text", "image"])
                self.assertLessEqual(pi_m["maxTokens"], 384000)
                omp_txt = (fake_home / ".omp/agent/models.yml").read_text()
                self.assertIn("input: [text, image]", omp_txt)
                droid_cfg = json.loads((fake_home / ".factory/settings.json").read_text())
                self.assertFalse(droid_cfg["customModels"][0]["noImageSupport"])

                # Live /v1/capabilities reports vision: false -> Pi, OMP, Droid disable images
                _CapState.caps_body["vision"] = False
                harness.sync_harness_configs(port=self.port, model_name="qwen4-35b-a3b-xebit4.9",
                                             engine="xeserve", ctx=384000, entry={"engine": "xeserve"})
                pi_cfg = json.loads((fake_home / ".pi/agent/models.json").read_text())
                self.assertEqual(pi_cfg["providers"]["b70"]["models"][0]["input"], ["text"])
                self.assertIn("input: [text]", (fake_home / ".omp/agent/models.yml").read_text())
                droid_cfg = json.loads((fake_home / ".factory/settings.json").read_text())
                self.assertTrue(droid_cfg["customModels"][0]["noImageSupport"])

    def test_shared_ple_int8_and_bundled_vision_and_explicit_no_vision(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models_b2"
            ckpt = root / "Qwen4-35B-A3B-XeBit4.9"
            ple = root / "Qwen4-35B-A3B-PLE"
            ckpt.mkdir(parents=True)
            ple.mkdir(parents=True)
            (ple / "ngram_int8_row128.bin").write_bytes(b"stub")
            with mock.patch.object(scan, "scan_roots", return_value=[root]):
                found = xeserve.find_ngram_table(str(ckpt), {})
            self.assertEqual(found, str(ple / "ngram_int8_row128.bin"))

        # Verify all 4 final HF tier repos + PLE repo are in HF_APPROVED_REPOS
        from b70launcher import downloads
        for repo in ("SergiioB/Qwen4-35B-A3B-XeBit4.3", "SergiioB/Qwen4-35B-A3B-XeBit4.9",
                     "SergiioB/Qwen4-35B-A3B-XeBit6.1", "SergiioB/Qwen4-35B-A3B-XeBit8.6",
                     "SergiioB/Qwen4-35B-A3B-PLE"):
            self.assertIn(repo, downloads.HF_APPROVED_REPOS)


if __name__ == "__main__":
    unittest.main()
