"""Every test runs with HOME pointed at a throwaway folder.

The CLI keeps its sign-in and its `platform.url` under `~/.webagents`, and a
test that signs in or passes `--url` writes there. A test that forgot to point
HOME elsewhere rewrote the real `~/.webagents/config.json` of whoever ran the
suite, which silently moved their CLI to a test portal. So HOME is replaced
here, when pytest loads this file and before any test module is imported, for
the whole run; a test that sets its own HOME still can. Caches keep the real
`~/.cache` (models, pip), which is not where any sign-in lives.
`tests/test_real_home_untouched.py` fails if this ever stops being true.
"""

import atexit
import os
import shutil
import tempfile

REAL_HOME = os.path.expanduser("~")
_TEST_HOME = tempfile.mkdtemp(prefix="webagents-tests-home-")

os.environ.setdefault("XDG_CACHE_HOME", os.path.join(REAL_HOME, ".cache"))
os.environ["WEBAGENTS_TESTS_REAL_HOME"] = REAL_HOME
os.environ["HOME"] = _TEST_HOME
atexit.register(shutil.rmtree, _TEST_HOME, ignore_errors=True)
