"""Load the suite's fake machine before a child interpreter runs the launcher.

The parent test process installs it from ``tests/support_env.py``; the daemon
and CLI subprocesses (``launcher.py``, ``cli.py``) get it through ``PYTHONPATH``
instead. ``site`` imports this module during interpreter start-up, before the
entry point is read, so the fake view is in place when ``b70launcher.hardware``
is imported. There is no product-code switch involved: child processes are
started with ``PYTHONPATH=<repo>/tests/fakehw`` and nothing else changes.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _path in (_HERE, _ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import fake_host  # noqa: E402

fake_host.install()
