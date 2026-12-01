"""Offline, isolated state for package and real-HTTP tests."""
import atexit
import copy
import os
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKEHW = ROOT / "tests" / "fakehw"      # sitecustomize.py + fake_host.py
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FAKEHW))
import fake_host  # noqa: E402  (the deterministic machine, see fakehw/fake_host.py)
TMPROOT = Path(tempfile.mkdtemp(prefix='b70-launcher-tests-')).resolve()
FAKE_HOME = TMPROOT / 'home'
FAKE_STATE = TMPROOT / 'xdg-state'
EMPTY_BIN = TMPROOT / 'empty-bin'
for folder in (FAKE_HOME, FAKE_STATE, EMPTY_BIN):
    folder.mkdir(parents=True)
os.environ['HOME'] = str(FAKE_HOME)
os.environ['XDG_STATE_HOME'] = str(FAKE_STATE)
# every other per-user location a module reads (trash, HF token/cache, docker
# rootless socket) also points into the temp tree, never the developer's own
for var, sub in (('XDG_DATA_HOME', 'xdg-data'), ('XDG_CACHE_HOME', 'xdg-cache'),
                 ('XDG_CONFIG_HOME', 'xdg-config'), ('XDG_RUNTIME_DIR', 'xdg-runtime'),
                 ('HF_HOME', 'hf-home')):
    os.environ[var] = str(TMPROOT / sub)
for var in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_CACHE'):
    os.environ.pop(var, None)
os.environ['B70_UPDATE_URL'] = f'file://{TMPROOT}/no-such-version.json'
os.environ.pop('DOCKER_HOST', None)
os.environ.pop('DOCKER_CONTEXT', None)
atexit.register(shutil.rmtree, TMPROOT, True)
from b70launcher import catalog, downloads, hardware, images, paths, runtime, scan
catalog.load()
paths.init_state(7570)
# Engine-image sizes come from a registry, and the suite must never reach one:
# with a zero wait `images` answers from its cache only (a test that wants a
# real size starts its own registry and raises this constant for its scope).
images.PROBE_WAIT_S = 0.0
# every test runs on the fake host from fakehw/fake_host.py, never this machine
fake_host.install(TMPROOT / 'fake-host')


def free_port():
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        return server.getsockname()[1]


def write_file(path, data=b'\0' * 256, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mode is not None:
        path.chmod(mode)
    return path


def _host_mode(env):
    """Forward the fake-host selector to a child (see fakehw/fake_host.py)."""
    if os.environ.get('B70_TEST_HOST'):
        env['B70_TEST_HOST'] = os.environ['B70_TEST_HOST']
    return env


def server_env(home, state, extra=None):
    """Env for a launcher.py/cli.py child: fake HOME/state, no PATH tools, and
    the fake host installed through PYTHONPATH (tests/fakehw/sitecustomize.py)."""
    env = {'HOME': str(home), 'XDG_STATE_HOME': str(state),
           'B70_UPDATE_URL': f'file://{TMPROOT}/no-such-version.json',
           'PATH': str(EMPTY_BIN), 'PYTHONPATH': str(FAKEHW),
           'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8'}
    env.update(extra or {})
    return _host_mode(env)


def child_env(extra=None):
    """Minimal child env for a CLI/daemon run that keeps the parent's tools."""
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
           'PYTHONPATH': str(FAKEHW), 'NO_COLOR': '1',
           'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8'}
    env.update(extra or {})
    return _host_mode(env)


class LauncherStateCase(unittest.TestCase):
    _STATE = ((catalog, 'SETTINGS'), (catalog, 'RECIPES'), (catalog, 'RECIPE_REMOTE'),
              (catalog, 'USER_RECIPE_OVERRIDES'), (catalog, 'UPDATE_INFO'), (scan, 'SCAN'),
              (hardware, 'PREFLIGHT_CACHE'), (hardware, 'POWER_PREV'), (hardware, 'VRAM_CACHE'))

    def setUp(self):
        self._saved = [(module, name, copy.deepcopy(getattr(module, name))) for module, name in self._STATE]
        self._running = dict(runtime.RUNNING)
        self._downloads = dict(downloads.DOWNLOADS)
        catalog.SETTINGS['sync_clients'] = False

    def tearDown(self):
        for module, name, saved in self._saved:
            value = getattr(module, name)
            value.clear()
            value.update(saved)
        runtime.RUNNING.clear()
        runtime.RUNNING.update(self._running)
        downloads.DOWNLOADS.clear()
        downloads.DOWNLOADS.update(self._downloads)
        for path in (paths.OVERRIDE_PATH, paths.REMOTE_RECIPES_PATH, paths.USAGE_PATH, paths.STATE_PATH,
                     runtime.LOAD_HISTORY_PATH, runtime.IMAGE_COPY_PATH):
            path.unlink(missing_ok=True)
        runtime._LOAD_HISTORY = None
