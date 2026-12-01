"""Engine images: what an image costs before a launch asks for it.

One defect from a real end-to-end run on a 2x B70 desktop per class:

  1. a configured ``llama_bin`` that is gone warned about nothing and quietly
     became a container launch;
  2. the download question said "several GB" and never looked at the disk that
     receives it: the compressed size now comes from the registry manifest, the
     unpacked size is a stated estimate, the free space is read from that store,
     and a pull that would leave it under 10 GiB / 10%% free is refused unless
     the user passes ``--pull-anyway``;
  3. an isolated daemon (EXL3) called an image "not on this computer" while the
     main Docker store held the same pinned digest — it is copied, not pulled.

Real numbers behind them: llama.cpp 4.0 GiB compressed -> 16.1 GiB unpacked,
exl3 7.2 -> 31.8 GiB, both of which once landed on a Docker disk holding other
containers' data.

No real Docker, no real registry, no GPU: ``docker`` is a Python script on PATH
in a temp dir that answers `info`, `image`, `save`, `load`, `pull` and `run` and
records every call; the registry is a ThreadingHTTPServer on 127.0.0.1 that
demands a bearer token exactly like ghcr.io; disk usage is mocked.

Run:  cd b70-launcher && python3 -m unittest discover -s tests -v
"""
import json
import os
import signal
import sys
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

try:
    import support_env
except ImportError:
    from tests import support_env

from b70launcher import builders, catalog

TMP = support_env.TMPROOT
LauncherStateCase = support_env.LauncherStateCase


class TestConfiguredNativeBinary(LauncherStateCase):
    """A `llama_bin` that is set but unusable is named in the plan instead of
    silently turning the launch into a container."""

    def _plan(self, path):
        catalog.SETTINGS["llama_bin"] = str(path)
        return builders.build({"model_id": "qwen36-35b", "engine": "llamacpp",
                              "gpus": [0], "ctx": 32768, "dry_run": True})

    def test_missing_binary_warns_with_its_path_and_the_container_it_uses(self):
        missing = TMP / "gone-llama-bin" / "llama-server"
        plan = self._plan(missing)
        self.assertFalse(plan["native"])
        self.assertEqual(plan["tokens"][0], "docker")
        warning = next((w for w in plan["warnings"] if "llama_bin" in w), "")
        self.assertIn(str(missing), warning)
        self.assertIn("does not exist", warning)
        self.assertIn("runs the engine in a container", warning)
        self.assertIn("Fix the setting", warning)

    def test_binary_that_is_not_executable_warns_too(self):
        target = TMP / "not-exec" / "llama-server"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\0" * 64)          # a file, but not runnable
        plan = self._plan(target)
        self.assertFalse(plan["native"])
        warning = next((w for w in plan["warnings"] if "llama_bin" in w), "")
        self.assertIn("is not executable", warning)
        self.assertIn(str(target), warning)

    def test_a_usable_binary_still_runs_natively_without_the_warning(self):
        target = TMP / "good-bin" / "llama-server"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\0" * 64)
        target.chmod(0o755)
        plan = self._plan(target)
        self.assertTrue(plan["native"])
        self.assertEqual(plan["tokens"][0], str(target))
        self.assertFalse([w for w in plan["warnings"] if "runs the engine in a container" in w])


# ================================== F2/F3: what an image costs and where it is

if __name__ == "__main__":
    unittest.main()
