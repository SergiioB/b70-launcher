"""`reasoning_parser` reaches the engine command line of every vLLM container
kind. Without `--reasoning-parser` vLLM puts the model's thinking inside
`message.content` and every client reads it as the answer.

All calls are dry builds: nothing is executed.
"""
import shlex
import unittest
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

from b70launcher import builders, catalog

LauncherStateCase = support_env.LauncherStateCase

# (model, kind, parser): the shipped vLLM container recipes whose image is known
# to register the parser (vllm/vllm-openai-xpu:v0.31.0 has qwen3 and nemotron_v3)
SHIPPED = (
    ("qwen36-35b", "vllm-mtp", "qwen3"),
    ("qwen38-27b-fp8-tp2", "vllm-tp2", "qwen3"),
    ("nemotron-35", "vllm-dflash", "nemotron_v3"),
    ("nemotron-35-bolt-74b", "vllm-tp2", "nemotron_v3"),
)


def build(model_id, **kw):
    cfg = {"ctx": 8192, "port": support_env.free_port(), "dry_run": True,
           "model_id": model_id, "engine": "vllm"}
    cfg.update(kw)
    plan = builders.build(cfg)
    assert "error" not in plan, plan
    return plan


def words(plan):
    """The command as separate words, `-lc` scripts split like a shell does."""
    out = []
    for token in plan["tokens"]:
        out += shlex.split(token) if "exec " in token else [token]
    return out


def values(plan, flag="--reasoning-parser"):
    w = words(plan)
    return [w[i + 1] for i, x in enumerate(w) if x == flag]


class TestShippedRecipes(LauncherStateCase):
    def test_every_shipped_vllm_container_recipe_sets_its_parser(self):
        for model_id, kind, parser in SHIPPED:
            with self.subTest(model=model_id):
                recipe = catalog.find_model(model_id)["recipes"]["vllm"]
                self.assertEqual(recipe["kind"], kind)
                self.assertEqual(recipe.get("reasoning_parser"), parser)

    def test_every_shipped_vllm_container_recipe_launches_with_it_once(self):
        for model_id, kind, parser in SHIPPED:
            with self.subTest(model=model_id):
                self.assertEqual(values(build(model_id, gpus=[0, 1] if kind == "vllm-tp2" else None)),
                                 [parser])

    def test_recipes_changed_for_launch_flags_carry_a_new_recipe_ver(self):
        for model_id, _kind, _parser in SHIPPED:
            with self.subTest(model=model_id):
                ver = catalog.find_model(model_id)["recipes"]["vllm"]["recipe_ver"]
                self.assertGreaterEqual(catalog._ver_key(ver), catalog._ver_key("2026-12-01"))

    def test_a_parser_is_not_guessed_for_an_image_nobody_checked(self):
        """qwen36-27b-ar runs intel/llm-scaler-vllm:0.26.0-b2: an unregistered parser
        name would stop vllm serve at startup, which is worse than leaked reasoning."""
        recipe = catalog.find_model("qwen36-27b-ar")["recipes"]["vllm"]
        self.assertNotIn("reasoning_parser", recipe)
        self.assertNotIn("--reasoning-parser", words(build("qwen36-27b-ar")))

    def test_vllm_native_keeps_the_flag_it_already_passes(self):
        for model_id in ("inkling2-mini", "caveling-2-mini"):
            with self.subTest(model=model_id):
                recipe = catalog.find_model(model_id)["recipes"]["vllm"]
                self.assertNotIn("reasoning_parser", recipe)
                flags = recipe["fixed_flags"]
                self.assertEqual(flags.count("--reasoning-parser"), 1)
                self.assertEqual(flags[flags.index("--reasoning-parser") + 1], "inkling")


class TestNativeHonoursTheField(LauncherStateCase):
    def test_native_adds_the_recipe_parser_unless_its_flags_carry_one(self):
        recipe = catalog.find_model("inkling2-mini")["recipes"]["vllm"]
        bare = [f for i, f in enumerate(recipe["fixed_flags"])
                if f != "--reasoning-parser" and (i == 0 or recipe["fixed_flags"][i - 1] != "--reasoning-parser")]
        with mock.patch.dict(recipe, {"fixed_flags": bare, "reasoning_parser": "inkling"}):
            self.assertEqual(values(build("inkling2-mini")), ["inkling"])
        with mock.patch.dict(recipe, {"reasoning_parser": "other"}):
            self.assertEqual(values(build("inkling2-mini")), ["inkling"])  # fixed_flags win, no duplicate


class TestBuilderFlag(LauncherStateCase):
    def _kinds(self):
        for model_id, kind, _parser in SHIPPED:
            yield model_id, kind, catalog.find_model(model_id)["recipes"]["vllm"]

    def test_each_kind_emits_the_recipe_parser_once(self):
        for model_id, kind, recipe in self._kinds():
            with self.subTest(kind=kind, model=model_id), \
                 mock.patch.dict(recipe, {"reasoning_parser": "parser-under-test"}):
                plan = build(model_id, gpus=[0, 1] if kind == "vllm-tp2" else None)
                self.assertEqual(values(plan), ["parser-under-test"])

    def test_each_kind_emits_nothing_when_the_recipe_sets_none(self):
        for model_id, kind, recipe in self._kinds():
            gpus = [0, 1] if kind == "vllm-tp2" else None
            with self.subTest(kind=kind, model=model_id), mock.patch.dict(recipe):
                self.assertIn("--reasoning-parser", words(build(model_id, gpus=gpus)))
                recipe.pop("reasoning_parser", None)
                self.assertNotIn("--reasoning-parser", words(build(model_id, gpus=gpus)))

    def test_a_parser_already_in_fixed_flags_is_not_duplicated(self):
        for model_id, kind, recipe in self._kinds():
            for given in (["--reasoning-parser", "from-flags"], ["--reasoning-parser=from-flags"]):
                with self.subTest(kind=kind, flags=given), \
                     mock.patch.dict(recipe, {"reasoning_parser": "parser-under-test",
                                              "fixed_flags": list(recipe.get("fixed_flags") or []) + given}):
                    gpus = [0, 1] if kind == "vllm-tp2" else None
                    with mock.patch.dict(recipe, {"fixed_flags": recipe["fixed_flags"][:-len(given)]}):
                        self.assertEqual(values(build(model_id, gpus=gpus)), ["parser-under-test"])
                    w = words(build(model_id, gpus=gpus))
                    self.assertEqual(sum(x.split("=", 1)[0] == "--reasoning-parser" for x in w), 1)
                    self.assertNotIn("parser-under-test", w)

    def test_caller_extra_flags_follow_and_a_caller_parser_is_not_duplicated(self):
        recipe = catalog.find_model("qwen36-35b")["recipes"]["vllm"]
        with mock.patch.dict(recipe, {"reasoning_parser": "parser-under-test"}):
            w = words(build("qwen36-35b", extra="--max-logprobs 3"))
            self.assertEqual(w[w.index("--reasoning-parser") + 1], "parser-under-test")
            self.assertEqual(w[-2:], ["--max-logprobs", "3"])
            w = words(build("qwen36-35b", extra="--reasoning-parser mine"))
            self.assertEqual(w.count("--reasoning-parser"), 1)
            self.assertEqual(w[w.index("--reasoning-parser") + 1], "mine")


if __name__ == "__main__":
    unittest.main()
