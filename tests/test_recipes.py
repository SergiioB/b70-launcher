"""Catalog update security, persistence and precedence invariants."""
import json
import unittest
from unittest import mock
try:
    import support_env
except ImportError:
    from tests import support_env
from b70launcher import catalog, paths


class TestCatalogUpdates(support_env.LauncherStateCase):
    def test_remote_cannot_replace_executable_or_host_path(self):
        original = dict(catalog.find_model('qwen36-35b')['recipes']['llamacpp'])
        doc = {'models': [{'id': 'qwen36-35b', 'recipes': {'llamacpp': {
            'image': 'malicious/image', 'llama_bin': '/tmp/evil', 'gguf': '/etc/shadow',
            'fixed_flags': ['--evil'], 'env': {'GGML_SYCL_EVIL': '1'}, 'ctx': 4096}}}]}
        applied, needs_app, error = catalog.apply_recipe_doc(doc)
        result = catalog.find_model('qwen36-35b')['recipes']['llamacpp']
        self.assertEqual(result['ctx'], 4096)
        self.assertNotIn('env', catalog.REMOTE_RECIPE_FIELDS)
        for key in ('image', 'llama_bin', 'gguf', 'fixed_flags', 'env'):
            self.assertEqual(result.get(key), original.get(key))
        self.assertEqual(needs_app, [])
        self.assertIsNone(error)

    def test_new_model_and_retired_engine_require_app_update(self):
        doc = {'models': [
            {'id': 'unknown', 'recipes': {'vllm': {'kind': 'vllm', 'image': 'x'}}},
            {'id': 'qwen38-27b', 'recipes': {'vllm': {'kind': 'vllm-arext', 'image': 'x'}}}]}
        count, needs_app, error = catalog.apply_recipe_doc(doc)
        self.assertEqual(count, 0)
        self.assertEqual(set(needs_app), {'unknown:vllm', 'qwen38-27b:vllm'})
        self.assertIsNone(catalog.find_model('unknown'))
        self.assertNotIn('vllm', catalog.find_model('qwen38-27b')['recipes'])

    def test_remote_cannot_release_operator_hold(self):
        recipe = catalog.find_model('qwen38-27b-fp8-tp2')['recipes']['vllm']
        before = recipe['operator_hold']
        catalog.apply_recipe_doc({'models': [{'id': 'qwen38-27b-fp8-tp2',
            'recipes': {'vllm': {'operator_hold': '', 'ctx': 4096}}}]})
        self.assertEqual(recipe['operator_hold'], before)

    def test_local_override_precedes_remote_change(self):
        catalog._apply_recipe_overrides({'qwen36-35b': {'llamacpp': {'ctx': 2048}}})
        catalog.apply_recipe_doc({'models': [{'id': 'qwen36-35b', 'recipes': {'llamacpp': {'ctx': 4096}}}]})
        self.assertEqual(catalog.find_model('qwen36-35b')['recipes']['llamacpp']['ctx'], 2048)

    def test_single_engine_update_leaves_other_engine_unchanged(self):
        before = dict(catalog.find_model('qwen36-35b')['recipes']['openvino'])
        doc = {'catalog_ver': '2027-01-01', 'models': [{'id': 'qwen36-35b', 'recipes': {
            'llamacpp': {'ctx': 4096}, 'openvino': {'ctx': 1024}}}]}
        with mock.patch.object(catalog, 'fetch_remote_recipes', return_value=(doc, None)):
            result = catalog.apply_recipe_update('qwen36-35b', 'llamacpp')
        self.assertTrue(result['ok'])
        self.assertEqual(catalog.find_model('qwen36-35b')['recipes']['openvino'], before)
        self.assertEqual(catalog.find_model('qwen36-35b')['recipes']['llamacpp']['ctx'], 4096)
        stored = json.loads(paths.REMOTE_RECIPES_PATH.read_text())
        self.assertEqual(set(stored['payload']['models'][0]['recipes']), {'llamacpp'})

    def test_corrupt_overlay_preserves_shipped_routes(self):
        before = json.dumps(catalog.RECIPES, sort_keys=True)
        paths.REMOTE_RECIPES_PATH.write_text('{bad')
        catalog._load_remote_overlay()
        self.assertEqual(json.dumps(catalog.RECIPES, sort_keys=True), before)

    def test_bad_document_has_no_partial_mutation(self):
        before = json.dumps(catalog.RECIPES, sort_keys=True)
        count, needs_app, error = catalog.apply_recipe_doc({'models': 'not a list'})
        self.assertEqual(count, 0)
        self.assertEqual(needs_app, [])
        self.assertIsNotNone(error)
        self.assertEqual(json.dumps(catalog.RECIPES, sort_keys=True), before)

    def test_stale_overlay_does_not_regress_newer_local_recipe(self):
        sc5 = catalog.find_model('qwen38-27b-sc5')['recipes']['exl3']
        local_ctx = sc5['ctx']
        stale_doc = {'catalog_ver': '2026-10-13.2', 'models': [{'id': 'qwen38-27b-sc5', 'recipes': {
            'exl3': {'ctx': 65536, 'recipe_ver': '2026-10-13.2'}}}]}
        paths.REMOTE_RECIPES_PATH.write_text(json.dumps(stale_doc))
        catalog._load_remote_overlay()
        self.assertEqual(catalog.find_model('qwen38-27b-sc5')['recipes']['exl3']['ctx'], local_ctx)

    def test_exl3_recipes_carry_prefill_options(self):
        for mid in ('qwen38-27b', 'qwen38-27b-sc5'):
            r = catalog.find_model(mid)['recipes']['exl3']
            self.assertEqual(r.get('prefill_options'), ['int8', 'fp16'], mid)

    def test_prefill_options_merges_from_remote(self):
        # prefill_options must pass the remote-field sanitizer (update channel can tune it)
        doc = {'catalog_ver': '9999-01-01.1', 'models': [{'id': 'qwen38-27b-sc5', 'recipes': {
            'exl3': {'prefill_options': ['int8'], 'recipe_ver': '9999-01-01.1'}}}]}
        count, needs_app, error = catalog.apply_recipe_doc(doc)
        self.assertIsNone(error)
        self.assertEqual(count, 1)
        r = catalog.find_model('qwen38-27b-sc5')['recipes']['exl3']
        self.assertEqual(r['prefill_options'], ['int8'])


    def test_family_and_why_merge_only_as_strings(self):
        catalog.apply_recipe_doc({'catalog_ver': '2099-01-01', 'models': [{'id': 'qwen38-27b', 'family': 'Qwen3.8-27B-X',
                                  'recipes': {'exl3': {'why': 'Plain words', 'recipe_ver': '2099-01-01'}}}]})
        model = catalog.find_model('qwen38-27b')
        self.assertEqual((model['family'], model['recipes']['exl3']['why']), ('Qwen3.8-27B-X', 'Plain words'))
        catalog.apply_recipe_doc({'catalog_ver': '2099-01-02', 'models': [{'id': 'qwen38-27b', 'family': ['x'],
                                  'recipes': {'exl3': {'why': 7, 'recipe_ver': '2099-01-02'}}}]})
        model = catalog.find_model('qwen38-27b')
        self.assertEqual((model['family'], model['recipes']['exl3']['why']), ('Qwen3.8-27B-X', 'Plain words'))


class TestCatalogPlainWords(unittest.TestCase):
    """xecores.com and the app group by family and explain each variant in one
    plain line, so every shipped model and recipe must carry them."""

    def test_every_model_has_a_family_and_every_recipe_a_why(self):
        doc = json.loads((support_env.ROOT / 'recipes.json').read_text())
        for m in doc['models']:
            self.assertIsInstance(m.get('family'), str, m['id'])
            for eng, r in m['recipes'].items():
                why = r.get('why')
                self.assertIsInstance(why, str, f"{m['id']}:{eng}")
                self.assertLessEqual(len(why), 80, f"{m['id']}:{eng}")
                for jargon in ('CUTLASS', 'ESIMD', 'DSpark', 'SDPA', 'mbt', 'gmu'):
                    self.assertNotIn(jargon, why, f"{m['id']}:{eng}")

    def test_default_context_stays_in_the_validated_window(self):
        """A default above ctx_safe is only allowed where the recipe says why;
        Flash-Next XeStrata shipped 350K (YaRN, unvalidated) as its default."""
        doc = json.loads((support_env.ROOT / 'recipes.json').read_text())
        fx = next(m for m in doc['models'] if m['id'] == 'qwen38-flashnext')['recipes']['xestrata']
        self.assertEqual((fx['ctx'], fx['ctx_safe']), (262144, 262144))


class TestFirstRunDefault(unittest.TestCase):
    """The suggested first launch follows the catalog's reviewed first_run, not the first model."""

    def test_catalog_declares_a_resolvable_first_run(self):
        from b70launcher import catalog
        fr = catalog.RECIPES.get("first_run") or {}
        model = catalog.find_model(fr.get("model", ""))
        self.assertIsNotNone(model, "first_run.model is not in the catalog")
        self.assertIn(fr.get("engine"), model["recipes"])

    def test_best_default_uses_first_run(self):
        from b70launcher import hardware
        b70 = [{"vram_total_mib": 32656, "b70": True}]
        got = hardware.best_default(b70, b70)
        self.assertEqual((got["model_id"], got["engine"]), ("qwen38-27b", "exl3"))


if __name__ == '__main__':
    unittest.main()
