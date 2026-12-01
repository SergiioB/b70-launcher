"""Tests for build() command generation, KV resolution, draft flags,
usage accounting, state persistence and harness lines.

All calls are dry-builds: build() never executes the generated command.
exl3 is intentionally not exercised — it probes `docker -H unix://...info`
even for dry runs.

Run:  cd b70-launcher && python3 -m unittest discover -s tests -v
"""
from unittest import mock
import json
import unittest
from pathlib import Path

try:
    import support_env
except ImportError:
    from tests import support_env

import b70launcher.catalog as catalog, b70launcher.scan as scan, b70launcher.hardware as hardware, b70launcher.downloads as downloads, b70launcher.builders as builders, b70launcher.builders.common as common, b70launcher.runtime as runtime, b70launcher.telemetry as telemetry, b70launcher.harness as harness, b70launcher.http_api as http_api, b70launcher.paths as paths, b70launcher.exl3_stack as exl3_stack, b70launcher.locks as locks
TMP = support_env.TMPROOT
FAKE_HOME = support_env.FAKE_HOME
LauncherStateCase = support_env.LauncherStateCase
write_file = support_env.write_file
free_port = support_env.free_port

DISK = TMP / "build-disk"


def cfg(**kw):
    base = {"ctx": 8192, "port": free_port(), "dry_run": True}
    base.update(kw)
    return base


class TestBoltSampling(LauncherStateCase):

    def test_model_card_sampling_defaults(self):
        expected = {
            "vllm": {"--override-generation-config": '{"temperature":1.0,"top_p":0.95}'},
            "llamacpp": {"--temp": "1.0", "--top-p": "0.95",
                         "--top-k": "0", "--min-p": "0"},
        }
        for engine, flags in expected.items():
            with self.subTest(engine=engine):
                plan = builders.build(cfg(model_id="nemotron-35-bolt-74b", engine=engine))
                self.assertNotIn("error", plan)
                tokens = plan["tokens"]
                for flag, value in flags.items():
                    self.assertEqual(tokens.count(flag), 1)
                    self.assertEqual(tokens[tokens.index(flag) + 1], value)


class TestNoRunCanPull(LauncherStateCase):
    """Docker's default is to download an image a `run` names. Every launch here
    names an image it has already checked, copied and proved, and the launch's
    own question is the only way one arrives: `--pull=never` makes a missing
    image fail the run instead of downloading up to 32 GB behind the user's back
    — and a `b70-local/…` name would otherwise resolve on Docker Hub, where
    anyone may register that namespace."""

    # one recipe per builder that emits a `docker run` (strata and strata-hy4
    # are covered by their own command-shape tests: they need a checkout)
    CASES = (("nemotron-35", "vllm"), ("qwen36-35b", "llamacpp"),
             ("qwen36-35b", "openvino"), ("qwen38-27b-sc5", "exl3"))

    def test_every_builder_run_refuses_to_pull(self):
        for model_id, engine in self.CASES:
            with self.subTest(engine=engine):
                plan = builders.build(cfg(model_id=model_id, engine=engine))
                self.assertIsNone(plan.get("error"), plan.get("error"))
                tokens = plan["tokens"]
                self.assertIn("run", tokens)
                self.assertEqual(tokens[tokens.index("run") + 1], "--pull=never",
                                 f"{plan['cmd']}")
                # one `docker`, then at most its socket, then `run`: review of #42
                # found EXL3 emitting `docker -H … docker run`, which Docker refuses
                self.assertEqual(tokens.count("docker"), 1, plan["cmd"])
                self.assertIn(tokens.index("run"), (1, 3), plan["cmd"])

    def test_no_builder_writes_a_run_that_could_pull(self):
        offenders = []
        for path in sorted((paths.HERE / "b70launcher" / "builders").glob("*.py")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if '"run"' in line and "run_head(" not in line and "PULL_NEVER" not in line:
                    offenders.append(f"{path.name}: {line.strip()}")
        self.assertEqual(offenders, [],
                         "a docker run that could download the image: %s" % offenders)


class TestBuildLlamaCppDocker(LauncherStateCase):

    def test_kv_map_all_options(self):
        expect = {
            "q5_0/q4_1": ("q5_0", "q4_1"),
            "q8_0": ("q8_0", "q8_0"),
            "q8_0/q4_1": ("q8_0", "q4_1"),
            "f16": ("f16", "f16"),
        }
        for kv, (k, v) in expect.items():
            b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp", kv=kv))
            t = b["tokens"]
            self.assertEqual(t[t.index("--cache-type-k") + 1], k, kv)
            self.assertEqual(t[t.index("--cache-type-v") + 1], v, kv)



    def test_fixed_flags_suppress_kv_map(self):
        # flashnext ships --cache-type-* in fixed_flags: kv_map must not run
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp",
                               kv="f16"))
        t = b["tokens"]
        self.assertEqual(t.count("--cache-type-k"), 1)
        self.assertEqual(t[t.index("--cache-type-k") + 1], "q8_0")
        self.assertNotIn("f16", t)
        self.assertTrue(any("f16 KV wastes VRAM" in w for w in b["warnings"]))

    def test_tiered_memory_flags(self):
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp",
                               gpus=[0, 1]))
        t = b["tokens"]
        self.assertIn("-ot", t)                       # offload_tensors
        self.assertIn("--tensor-split", t)
        self.assertEqual(t[t.index("--tensor-split") + 1], "49,51")
        self.assertIn("--split-mode", t)
        self.assertTrue(any("Dual-GPU tensor split" in w or "3-Tiered" in w
                            for w in b["warnings"]))

    def test_detected_artifact_mounts_parent(self):
        f = write_file(DISK / "det" / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
        scan.SCAN["items"] = {
            "gguf": {"qwen3.6-35b-a3b-ud-q4_k_xl.gguf": str(f)},
            "snapshots": {}}
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp"))
        t = b["tokens"]
        self.assertTrue(b["detected"])
        self.assertIn(f"{f.parent}:/models:ro", t)
        self.assertEqual(t[t.index("-m") + 1], "/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")


    def test_extra_flags_and_env(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               extra="--top-p 0.9", slots=4,
                               extra_env="GOOD=1\n# comment\nX_VAR=two"))
        t = b["tokens"]
        self.assertEqual(t[-2:], ["--top-p", "0.9"])
        self.assertIn("-np", t)
        self.assertEqual(t[t.index("-np") + 1], "4")
        self.assertIn("GOOD=1", t)
        self.assertIn("X_VAR=two", t)


class TestBuildLlamaCppNative(LauncherStateCase):
    def setUp(self):
        super().setUp()
        self.bin = write_file(TMP / "fake-bin" / "llama-server", mode=0o755)
        catalog.SETTINGS["llama_bin"] = str(self.bin)

    def test_native_tokens_and_env(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp"))
        t = b["tokens"]
        self.assertTrue(b["native"])
        self.assertEqual(t[0], str(self.bin))
        self.assertNotIn("docker", t)
        self.assertEqual(t[t.index("--host") + 1], "127.0.0.1")
        env = b["env"]
        self.assertEqual(env["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")
        self.assertEqual(env["SYCL_DEVICE_FILTER"], "level_zero")
        self.assertEqual(env["ZE_FLAT_DEVICE_HIERARCHY"], "COMPOSITE")
        self.assertEqual(env["SYCL_CACHE_PERSISTENT"], "0")

    def test_tiered_env_flags(self):
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp"))
        self.assertEqual(b["env"]["LLAMA_ATTN_ROT_DISABLE"], "1")
        self.assertEqual(b["env"]["SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"], "0")

    def test_use_docker_overrides_binary(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               use_docker=True))
        self.assertFalse(b["native"])
        self.assertEqual(b["tokens"][0], "docker")

    def test_the_container_listens_where_the_image_health_check_asks(self):
        # live 2026-12-01: every llama.cpp container said "(unhealthy)" while it
        # served — the image's HEALTHCHECK curls localhost:8080 and the server
        # listened on the host port. The host port is only the published side.
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp", use_docker=True, port=8312))
        tokens = b["tokens"]
        self.assertIn("127.0.0.1:8312:8080", tokens)
        self.assertEqual(tokens[tokens.index("--port") + 1], "8080")
        self.assertEqual(b["endpoint"], "http://127.0.0.1:8312/v1")

    def test_an_inner_port_that_is_not_a_port_refuses_the_build(self):
        # review of #43: a junk override (null, "", 70000) made build() raise a
        # TypeError (HTTP 500) or failed later as an opaque docker run error
        for engine, model_id in (("llamacpp", "qwen36-35b"), ("exl3", "qwen38-27b-sc5")):
            recipe = next(m for m in catalog.RECIPES["models"] if m["id"] == model_id)["recipes"][engine]
            for bad in (None, "", "8080", 0, 70000, True):
                with self.subTest(engine=engine, value=bad), \
                        mock.patch.dict(recipe, {"inner_port": bad}):
                    b = builders.build(cfg(model_id=model_id, engine=engine, use_docker=True, port=8312))
                    self.assertIn("inner_port", b.get("error") or "", b.get("cmd"))

    def test_a_native_server_listens_on_the_port_asked_for(self):
        f = write_file(FAKE_HOME / "bin" / "llama-server", mode=0o755)
        catalog.SETTINGS["llama_bin"] = str(f)
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp", port=8312))
        self.assertTrue(b["native"])
        self.assertEqual(b["tokens"][b["tokens"].index("--port") + 1], "8312")

    def test_missing_binary_falls_back_to_docker(self):
        catalog.SETTINGS["llama_bin"] = str(TMP / "no-such-bin")
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp"))
        self.assertFalse(b["native"])
        self.assertEqual(b["tokens"][0], "docker")

    def test_tilde_llama_bin(self):
        f = write_file(FAKE_HOME / "bin" / "llama-server", mode=0o755)
        catalog.SETTINGS["llama_bin"] = "~/bin/llama-server"
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp"))
        self.assertTrue(b["native"])
        self.assertEqual(b["tokens"][0], str(f))

    def test_recipe_env_applied_and_user_env_wins(self):
        recipe = catalog.find_model("qwen36-35b")["recipes"]["llamacpp"]
        recipe["env"] = {"GGML_SYCL_GROUPED_MAX_ROWS": 0, "GGML_SYCL_DYNAMIC_PRECISION": "F16"}
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               extra_env="GGML_SYCL_DYNAMIC_PRECISION=BF16"))
        self.assertEqual(b["env"]["GGML_SYCL_GROUPED_MAX_ROWS"], "0")
        self.assertEqual(b["env"]["GGML_SYCL_DYNAMIC_PRECISION"], "BF16")
        d = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp", use_docker=True))
        t = d["tokens"]
        self.assertIn("GGML_SYCL_GROUPED_MAX_ROWS=0", t)
        self.assertLess(t.index("GGML_SYCL_GROUPED_MAX_ROWS=0"), t.index(recipe["image"]))

    def test_recipe_env_rejects_non_engine_names(self):
        catalog.find_model("qwen36-35b")["recipes"]["llamacpp"]["env"] = {"LD_PRELOAD": "/tmp/x.so"}
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp"))
        self.assertIn("LD_PRELOAD", b["error"])


class TestBuildDraftModel(LauncherStateCase):
    """draft_model resolves through the disk scan (0.4.7 feature)."""

    def setUp(self):
        super().setUp()
        self.draft = write_file(DISK / "drafts" / "Qwen3.8-Flash-Next-MTP-Q4_K_M.gguf")
        scan.SCAN["items"] = {
            "gguf": {"qwen3.8-flash-next-mtp-q4_k_m.gguf": str(self.draft)},
            "snapshots": {}}

    def test_draft_flags_docker(self):
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp",
                               gpus=[0, 1]))
        t = b["tokens"]
        self.assertEqual(t[0], "docker")
        self.assertIn(f"{self.draft.parent}:/draft:ro", t)
        self.assertEqual(t[t.index("-md") + 1],
                         "/draft/Qwen3.8-Flash-Next-MTP-Q4_K_M.gguf")
        for flag, val in (("-ngld", "999"), ("--spec-type", "draft-mtp"),
                          ("--spec-draft-n-max", "3"),
                          ("--spec-draft-p-min", "0.75"),
                          ("--spec-draft-device", "SYCL1")):
            self.assertEqual(t[t.index(flag) + 1], val, flag)
        self.assertTrue(any("MTP Speculative Decoding" in w
                            for w in b["warnings"]))

    def test_draft_flags_native_host_path(self):
        catalog.SETTINGS["llama_bin"] = str(
            write_file(TMP / "fake-bin" / "llama-server", mode=0o755))
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp"))
        t = b["tokens"]
        self.assertEqual(t[t.index("-md") + 1], str(self.draft))
        self.assertNotIn("/draft/", " ".join(t))

    def test_no_draft_no_flags(self):
        scan.SCAN["items"] = {"gguf": {}, "snapshots": {}}
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp"))
        self.assertNotIn("-md", b["tokens"])
        self.assertNotIn("--spec-type", b["tokens"])


class TestBuildOtherEngines(LauncherStateCase):

    def test_ovms_no_cim_at_small_ctx(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="openvino",
                               ctx=20480))
        self.assertNotIn("--cache_interval_multiplier", b["tokens"])


    def test_vllm_recipe_default_kv_has_no_flag(self):
        b = builders.build(cfg(model_id="nemotron-35", engine="vllm"))
        self.assertNotIn("--kv-cache-dtype", b["tokens"])

    def test_vllm_tp2_command(self):
        # engine flags live inside the `-lc` script token for vllm-* kinds
        b = builders.build(cfg(model_id="qwen38-27b-fp8-tp2", engine="vllm",
                               gpus=[0, 1]))
        t = b["tokens"]
        script = " ".join(t)
        self.assertIn("--tensor-parallel-size 2", script)
        self.assertIn("--kv-cache-dtype fp8", script)
        self.assertTrue(any("patch_vllm_worker_affinity" in x for x in t))
        self.assertIn("--speculative-config", script)  # spec_tokens 8 + mtp on
        self.assertIn('"num_speculative_tokens": 8', script)
        self.assertTrue(any("Dual" in w or "dual" in w for w in b["warnings"]))

    def test_vllm_mtp_off(self):
        b = builders.build(cfg(model_id="qwen38-27b-fp8-tp2", engine="vllm",
                               gpus=[0, 1], mtp=False))
        self.assertNotIn("--speculative-config", " ".join(b["tokens"]))

    def test_vllm_tp2_entry_wrapper(self):
        # Bolt TP2: bundled entry script applies affinity + topk-pad patches
        b = builders.build(cfg(model_id="nemotron-35-bolt-74b", engine="vllm",
                               gpus=[0, 1], ctx=262144))
        self.assertNotIn("error", b)
        t = b["tokens"]
        i = t.index("--entrypoint")
        self.assertEqual(t[i + 1], "bash")
        self.assertEqual(t[i + 3:i + 6], ["/patches/tp2-entry.sh", "serve", "/model"])
        self.assertIn(f"{paths.HERE / 'patches'}:/patches:ro", t)
        self.assertEqual(t[t.index("--network") + 1], "host")
        self.assertNotIn("-p", t)
        for env in ("CCL_KVS_IFACE=lo", "FI_TCP_IFACE=lo", "VLLM_HOST_IP=127.0.0.1",
                    "B70_WORKER_AFFINITY=1", "ZE_AFFINITY_MASK=0,1"):
            self.assertIn(env, t)
        self.assertNotIn("B70_MTP_BF16_DRAFT=1", t)
        serve = " ".join(t[i + 5:])
        for flag in ("--tensor-parallel-size 2", "--kv-cache-dtype fp8", "--max-model-len 262144",
                     "--enable-prefix-caching", "--mamba-cache-mode align", "--max-num-seqs 4",
                     "--gpu-memory-utilization 0.85", "--max-num-batched-tokens 8192"):
            self.assertIn(flag, serve)
        for flag in ("--quantization", "--language-model-only", "--async-scheduling", "-lc"):
            self.assertNotIn(flag, t)
        self.assertTrue(any("patch_xpu_moe_topk_pad.py" in w for w in b["warnings"]))

    def test_vllm_tp2_recipe_env_rejects_other_names(self):
        recipe = catalog.find_model("nemotron-35-bolt-74b")["recipes"]["vllm"]
        recipe["env"]["LD_PRELOAD"] = "/x.so"
        try:
            b = builders.build(cfg(model_id="nemotron-35-bolt-74b", engine="vllm", gpus=[0, 1]))
        finally:
            del recipe["env"]["LD_PRELOAD"]
        self.assertIn("LD_PRELOAD", b.get("error", ""))



    def test_vllm_mtp_snapshot(self):
        d = DISK / "snap-mtp" / "Qwen3.6-35B-A3B-GPTQ-Int4"
        d.mkdir(parents=True, exist_ok=True)
        scan.SCAN["items"] = {"gguf": {}, "snapshots": {
            "qwen3.6-35b-a3b-gptq-int4": {"path": str(d), "kind": "vllm",
                                        "repo_hint": "x", "ctx": None}}}
        b = builders.build(cfg(model_id="qwen36-35b", engine="vllm"))
        self.assertNotIn("error", b)
        t = b["tokens"]
        script = " ".join(t)
        self.assertIn(f"{d}:/model:ro", t)
        self.assertIn("--speculative-config", script)
        self.assertIn("patch_mtp_nightly", script)

    def test_ctx_clamped_with_warning(self):
        # recipes with ctx_max clamp instead of erroring (qwen38-flashnext: 131072)
        b = builders.build(cfg(model_id="qwen38-flashnext", engine="llamacpp",
                               ctx=200000))
        self.assertNotIn("error", b)
        self.assertEqual(b["ctx"], 131072)
        self.assertTrue(any("clamping" in w for w in b["warnings"]))
        # without ctx_max, an out-of-range ctx is rejected outright
        from unittest import mock
        recipe = catalog.find_model("qwen36-35b")["recipes"]["llamacpp"]
        with mock.patch.dict(recipe):
            del recipe["ctx_max"]
            b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                                   ctx=999999))
        self.assertIn("error", b)

    def test_xestrata_vision_dry_run_preserves_source_config(self):
        import tempfile
        from unittest import mock
        recipe = catalog.find_model("qwen38-flashnext")["recipes"]["xestrata"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            original = '{"args": ["--max-context", "8192"], "vision": {"mmproj": "keep.gguf"}}\n'
            source.write_text(original)
            with mock.patch.dict(recipe, {"config_file": str(source)}):
                plan = builders.build(cfg(model_id="qwen38-flashnext", engine="xestrata",
                                          gpus=[0, 1], vision=False))
            self.assertNotIn("error", plan)
            self.assertEqual(source.read_text(), original)

class TestBuildValidation(LauncherStateCase):
    def test_unknown_model_and_engine(self):
        self.assertIn("error", builders.build(cfg(model_id="nope", engine="x")))
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                                                  engine="nope")))

    def test_port_ctx_slots_ranges(self):
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                        engine="llamacpp", port=70000)))
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                        engine="llamacpp", ctx=511)))
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                        engine="llamacpp", slots=129)))
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                        engine="llamacpp", slots=-1)))

    def test_range_errors_name_the_offending_field(self):
        # the UI status line shows this text — it must say which setting is wrong
        cases = [("port", 0, "Port must be between 1 and 65535"),
                 ("slots", 0, "Parallel slots must be between 1 and 128"),
                 ("ctx", 100, "Context must be between 512 and 262144 tokens")]
        for key, value, message in cases:
            with self.subTest(key=key):
                b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp", **{key: value}))
                self.assertTrue(b.get("error", "").startswith(message), b.get("error"))

    def test_falsy_numeric_fields_rejected(self):
        # explicit 0 is a value, not "unset" — out-of-range port/slots must error
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               port=0, slots=0, ctx=0))
        self.assertIn("error", b)

    def test_bad_ctx_port_values(self):
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                        engine="llamacpp", ctx="abc")))
        self.assertIn("error", builders.build(cfg(model_id="qwen36-35b",
                        engine="llamacpp", port="xyz")))

    @staticmethod
    def _cards(*links):
        """Fake preflight with one B70 per (gen, width) link."""
        devs = [{"render": f"/dev/dri/renderD{128 + i}", "card": f"card{i}", "pci": f"0000:{11 + 4 * i:02x}:00.0",
                 "b70": True, "accessible": True, "label": "Arc Pro B70",
                 "pcie": {"gen": g, "width": w, "source": "sysfs"}} for i, (g, w) in enumerate(links)]
        pre = {"devices": devs, "blockers": [], "notes": [], "profile": {"b70_count": len(devs), "cards": []},
               "blockers_by_kind": {"native": [], "docker": [], "exl3": []}, "default": {"gpus": [0]}}
        from unittest import mock
        return mock.patch.object(hardware, "hardware_preflight", return_value=pre)

    def test_gpu_selection_rules(self):
        base = dict(model_id="qwen36-35b", engine="llamacpp")
        with self._cards((4, 8), (4, 8)):
            for bad in ([0, 0], [2], [], "0", [0, 1, 1], [-1], [8]):
                self.assertIn("error", builders.build(cfg(gpus=bad, **base)), bad)
            self.assertNotIn("error", builders.build(cfg(gpus=[0], **base)))

    def test_any_present_card_pair_and_link_warning(self):
        """A four-card host can split across cards 2 and 3; a narrow or uneven
        PCIe link pair is named in the warnings, a matched x8 pair is not."""
        base = dict(model_id="qwen36-35b", engine="llamacpp")
        with self._cards((4, 8), (4, 8), (4, 4), (3, 16)):
            b = builders.build(cfg(gpus=[2, 3], **base))
            self.assertNotIn("error", b)
            links = lambda build: [w for w in build["warnings"] if "PCIe links (" in w]
            warn = links(b)
            self.assertEqual(len(warn), 1, b["warnings"])
            self.assertIn("GPU 2: PCIe 4.0 x4", warn[0])
            self.assertIn("GPU 3: PCIe 3.0 x16", warn[0])
            self.assertFalse(links(builders.build(cfg(gpus=[0, 1], **base))))
            self.assertIn("error", builders.build(cfg(gpus=[4], **base)))

    def test_bad_extra_env_name(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               extra_env="9BAD=1"))
        self.assertIn("Invalid environment variable name", b["error"])

    def test_bad_extra_flags(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               extra="--unclosed 'quote"))
        self.assertIn("error", b)

    def test_custom_path_through_build(self):
        root = TMP / "custom-scan"
        f = write_file(root / "own.gguf")
        catalog.SETTINGS["scan_dirs"] = [str(root)]
        b = builders.build(cfg(model_id="__custom__", custom_path=str(f),
                               engine="llamacpp"))
        self.assertNotIn("error", b)
        self.assertEqual(b["model_name"], "own.gguf")
        self.assertTrue(b["detected"])
        self.assertEqual(b["tokens"][0], "docker")

    def test_custom_outside_root_error(self):
        catalog.SETTINGS["scan_dirs"] = [str(TMP / "custom-scan")]
        b = builders.build(cfg(model_id="__custom__",
                               custom_path="/etc/hostname", engine="vllm"))
        self.assertIn("error", b)


class TestUsageAndPersist(LauncherStateCase):
    def test_record_usage_deltas(self):
        e = {"id": "r1", "model": "m", "engine": "llamacpp", "port": 8000,
             "started": "2026-01-01 00:00:00",
             "tokens_in": 100, "sess_in": 40,
             "tokens_out": 50, "sess_out": 10,
             "requests": 7, "sess_reqs": 2}
        telemetry.record_usage(e, "stopped by user")
        data = json.loads(paths.USAGE_PATH.read_text())
        self.assertEqual(len(data["sessions"]), 1)
        rec = data["sessions"][0]
        self.assertEqual((rec["tokens_in"], rec["tokens_out"], rec["requests"]),
                         (60, 40, 5))
        self.assertEqual(rec["status"], "stopped by user")
        # sess_* seeds advanced on the SAME entry object: a second record of
        # unchanged counters must write nothing (no double counting)
        telemetry.record_usage(e, "stopped by user")
        data = json.loads(paths.USAGE_PATH.read_text())
        self.assertEqual(len(data["sessions"]), 1)

    def test_usage_summary_totals(self):
        telemetry._usage_save({"sessions": [
            {"tokens_in": 5, "tokens_out": 6, "requests": 1},
            {"tokens_in": 7, "tokens_out": 8, "requests": 2}]})
        s = telemetry.usage_summary()
        self.assertEqual(s["totals"]["tokens_in"], 12)
        self.assertEqual(s["totals"]["tokens_out"], 14)
        self.assertEqual(s["totals"]["requests"], 3)
        self.assertEqual(s["totals"]["sessions"], 2)

    def test_usage_load_corrupt(self):
        paths.USAGE_PATH.write_text("{nope")
        self.assertEqual(telemetry._usage_load(), {"sessions": []})

    def test_persist_state_filters(self):
        runtime.RUNNING["run1"] = {
            "id": "run1", "status": "running", "model": "m", "model_id": "m1",
            "engine": "llamacpp", "cfg": {"x": 1}, "cname": "c", "endpoint": "e",
            "port": 8000, "native": True, "log": "l", "started": "s",
            "cmd": "c", "artifact_mib": 1, "pid": 1,
            "tokens_in": 1, "tokens_out": 2, "requests": 3,
            "sess_in": 0, "sess_out": 0, "sess_reqs": 0,
            "proc": "not-serializable-anyway"}  # extra keys must be filtered
        runtime.RUNNING["stopped1"] = {"id": "stopped1", "status": "stopped"}
        runtime.persist_state()
        snap = json.loads(paths.STATE_PATH.read_text())
        self.assertIn("run1", snap)
        self.assertNotIn("stopped1", snap)
        self.assertNotIn("proc", snap["run1"])
        self.assertEqual(snap["run1"]["tokens_out"], 2)




class TestHarnessSync(LauncherStateCase):
    def test_sync_keeps_other_provider_and_actual_context(self):
        catalog.SETTINGS["sync_clients"] = True
        cfgf = FAKE_HOME / ".omp" / "agent" / "models.yml"
        cfgf.parent.mkdir(parents=True, exist_ok=True)
        suffix = "  external:\n    baseUrl: https://example.invalid/v1\n    models:\n    - id: untouched\n"
        cfgf.write_text("providers:\n  b70-vllm:\n    baseUrl: http://127.0.0.1:9999/v1\n    models: []\n" + suffix)
        harness.sync_harness_configs(8000, "loaded-model", "local-id", "llamacpp", 8192)
        text = cfgf.read_text()
        self.assertTrue(text.endswith(suffix))
        self.assertIn("contextWindow: 8192", text)
        self.assertNotIn("local-id", text)

    def test_opt_out_leaves_client_file_unchanged(self):
        cfgf = FAKE_HOME / ".factory" / "settings.json"
        cfgf.parent.mkdir(parents=True, exist_ok=True)
        before = '{"customModels": [{"model": "other"}]}'
        cfgf.write_text(before)
        catalog.SETTINGS["sync_clients"] = False
        harness.sync_harness_configs(8000, "loaded-model", "id", "llamacpp", 8192)
        self.assertEqual(cfgf.read_text(), before)


class TestLoadPhases(LauncherStateCase):
    """Endpoint readiness drives status; the first ready probe stamps load_s,
    and a still-loading engine exposes a phase from its log tail."""

    def _entry(self, rid, port, log_text):
        logf = TMP / f"{rid}.log"
        logf.write_text(log_text)
        return {"id": rid, "status": "running", "model": "m",
                "model_id": "m1", "engine": "llamacpp",
                "cfg": {"no_test": True}, "test": {"state": "pending"},
                "cname": "", "endpoint": f"http://127.0.0.1:{port}/v1",
                "port": port, "native": True, "log": str(logf),
                "started": "s", "launch_ts": runtime.time.time() - 30,
                "ready_at": None, "proc": None, "pid": __import__("os").getpid(),
                "cmd": "c", "artifact_mib": 1,
                "tokens_in": 0, "tokens_out": 0, "requests": 0,
                "sess_in": 0, "sess_out": 0, "sess_reqs": 0}

    def test_loading_shows_phase_from_log(self):
        port = free_port()  # nothing listens -> probe fails -> still starting
        runtime.RUNNING["loadtest"] = self._entry(
            "loadtest", port,
            "llama_model_load: load_tensors: offloaded 62/62 layers\n"
            "main: Capturing CUDA graph for batch 512\n")
        items = {i["id"]: i for i in runtime.servers_snapshot()}
        self.assertEqual(items["loadtest"]["status"], "starting")
        self.assertEqual(items["loadtest"]["phase"], "graph capture")

    def _serve_models(self):
        import http.server, threading
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                body = b'{"data":[{"id":"served-test-model"}]}'
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *a):
                pass
        port = free_port()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        return port

    def test_ready_stamps_load_s(self):
        port = self._serve_models()
        runtime.RUNNING["ready1"] = self._entry("ready1", port, "")
        items = {i["id"]: i for i in runtime.servers_snapshot()}
        e = runtime.RUNNING["ready1"]
        self.assertEqual(items["ready1"]["status"], "running")
        self.assertIsNotNone(e["ready_at"])
        self.assertGreaterEqual(items["ready1"]["load_s"], 29)

    def test_next_load_shows_expected_time_from_past_loads(self):
        runtime.LOAD_HISTORY_PATH.unlink(missing_ok=True)
        runtime._LOAD_HISTORY = None
        port = self._serve_models()
        for i, ago in enumerate((30, 50, 40, 100, 20, 60)):  # six loads; the last five count
            entry = self._entry(f"hist{i}", port, "")
            entry["launch_ts"] = runtime.time.time() - ago
            runtime.RUNNING[f"hist{i}"] = entry
            runtime.servers_snapshot()
            del runtime.RUNNING[f"hist{i}"]
        saved = json.loads(runtime.LOAD_HISTORY_PATH.read_text())["m1:llamacpp"]
        self.assertEqual(len(saved), 5)
        self.assertAlmostEqual(saved[0], 50, delta=2)
        runtime._LOAD_HISTORY = None  # a restarted daemon reads the file again
        runtime.RUNNING["next"] = self._entry("next", free_port(), "")  # nothing listens: still loading
        item = {i["id"]: i for i in runtime.servers_snapshot()}["next"]
        self.assertEqual(item["status"], "starting")
        self.assertAlmostEqual(item["load_expected_s"], 50, delta=2)
        self.assertAlmostEqual(item["load_last_s"], 60, delta=2)  # the newest kept measurement

    def test_never_loaded_recipe_has_no_estimates(self):
        entry = self._entry("fresh", free_port(), "")
        entry["model_id"], entry["engine"] = "never-loaded", "vllm"
        runtime.RUNNING["fresh"] = entry
        item = {i["id"]: i for i in runtime.servers_snapshot()}["fresh"]
        self.assertIsNone(item["load_expected_s"])
        self.assertIsNone(item["load_last_s"])
        del runtime.RUNNING["fresh"]


class TestExl3Builder(LauncherStateCase):
    def test_exl3_sc5_default_196k(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608))
        self.assertIsNone(b.get("error"))
        t = b["tokens"]
        self.assertIn("vllm.gpu_memory_utilization=0.94", t)
        self.assertIn("vllm.max_model_len=196608", t)
        self.assertFalse(any("clamping" in w for w in b.get("warnings", [])))
        self.assertTrue(any("low VRAM headroom" in w for w in b.get("warnings", [])))

    def test_exl3_sc5_safe_alternate_131k(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=131072))
        self.assertIsNone(b.get("error"))
        t = b["tokens"]
        self.assertIn("vllm.gpu_memory_utilization=0.90", t)
        self.assertIn("vllm.max_model_len=131072", t)
        self.assertFalse(any("low VRAM headroom" in w for w in b.get("warnings", [])))

    def test_exl3_sc5_safe_alternate_with_override_warns(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=131072, gmu="0.94"))
        self.assertIsNone(b.get("error"))
        t = b["tokens"]
        self.assertIn("vllm.gpu_memory_utilization=0.94", t)
        self.assertTrue(any("low VRAM headroom" in w for w in b.get("warnings", [])))

    def test_exl3_sc5_warns_above_tested_profile(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=200000))
        self.assertIsNone(b.get("error"))
        t = b["tokens"]
        self.assertIn("vllm.gpu_memory_utilization=0.94", t)
        self.assertIn("vllm.max_model_len=200000", t)
        self.assertTrue(any("exceeds the 196,608 tested profile" in w for w in b.get("warnings", [])))
    def test_exl3_sc5_explicit_low_gmu_with_high_ctx_raises_budget_error(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608, gmu="0.90"))
        self.assertIsNotNone(b.get("error"))
        self.assertIn("exceeds the engine pool budget for gmu 0.90", b["error"])
    def test_exl3_plain_uses_gmu_094_at_long_ctx(self):
        b = builders.build(cfg(model_id="qwen38-27b", engine="exl3", ctx=131072))
        self.assertIsNone(b.get("error"))
        t = b["tokens"]
        self.assertIn("vllm.gpu_memory_utilization=0.94", t)
        self.assertIn("vllm.max_model_len=131072", t)

    def test_exl3_prefill_default_byte_identical(self):
        port = free_port()
        a = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608,
                               port=port))
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608,
                               port=port, prefill="int8"))
        self.assertIsNone(a.get("error"))
        self.assertEqual(a["tokens"], b["tokens"])
        self.assertFalse(any("env.EXL3_INT8_PREFILL" in tok for tok in b["tokens"]))

    def test_exl3_prefill_fp16(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608,
                               prefill="fp16"))
        self.assertIsNone(b.get("error"))
        t = b["tokens"]
        self.assertEqual([x for x in t if "env.EXL3_INT8_PREFILL" in x],
                         ['env.EXL3_INT8_PREFILL="0"'])
        self.assertEqual(t[t.index('env.EXL3_INT8_PREFILL="0"') - 1], "--set")
        self.assertTrue(any("fp16 prefill" in w for w in b["warnings"]))

    def test_exl3_prefill_invalid_falls_back(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608,
                               prefill="bogus"))
        self.assertIsNone(b.get("error"))
        self.assertTrue(any("isn't supported" in w for w in b["warnings"]))
        self.assertFalse(any("env.EXL3_INT8_PREFILL" in x for x in b["tokens"]))

    def test_exl3_extra_env_emits_set_env(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608,
                               extra_env="FOO=bar"))
        t = b["tokens"]
        self.assertIn("-e", t)
        self.assertIn("FOO=bar", t)
        self.assertIn('env.FOO="bar"', t)
        self.assertEqual(t[t.index('env.FOO="bar"') - 1], "--set")

    def test_exl3_prefill_wins_over_extra_env(self):
        b = builders.build(cfg(model_id="qwen38-27b-sc5", engine="exl3", ctx=196608,
                               prefill="fp16", extra_env="EXL3_INT8_PREFILL=1"))
        t = b["tokens"]
        self.assertEqual([x for x in t if "env.EXL3_INT8_PREFILL" in x],
                         ['env.EXL3_INT8_PREFILL="0"'])
        self.assertTrue(any("overrides extra_env" in w for w in b["warnings"]))

    def test_prefill_warns_and_ignored_on_llamacpp(self):
        b = builders.build(cfg(model_id="qwen36-35b", engine="llamacpp",
                               prefill="fp16"))
        self.assertIsNone(b.get("error"))
        self.assertTrue(any("applies to EXL3 recipes only" in w for w in b["warnings"]))
        self.assertFalse(any("EXL3_INT8_PREFILL" in x for x in b["tokens"]))

if __name__ == "__main__":
    unittest.main()


class TestIsolation(LauncherStateCase):
    """Every build says where the engine runs, in words a user can act on."""

    def test_container_host_and_separate_daemon(self):
        cases = (("qwen36-35b", "openvino", "container", "Runs in a container"),
                 ("qwen38-27b", "exl3", "container", "Runs in a container (separate Docker daemon)"),
                 ("caveling-2-mini", "vllm", "host", "Runs directly on this PC"))
        for mid, engine, where, summary in cases:
            with self.subTest(mid=mid):
                plan = builders.build(cfg(model_id=mid, engine=engine, gpus=[0]))
                self.assertNotIn("error", plan)
                self.assertEqual((plan["isolation"]["where"], plan["isolation"]["summary"]), (where, summary))
                self.assertEqual(plan["native"], where == "host")
        exl3 = builders.build(cfg(model_id="qwen38-27b", engine="exl3", gpus=[0]))["isolation"]["detail"]
        self.assertIn("sudo", exl3)
        self.assertIn("b70-exl3-br0", exl3)
        host = builders.build(cfg(model_id="caveling-2-mini", engine="vllm", gpus=[0]))["isolation"]["detail"]
        self.assertIn("No container", host)
