"""The suite never reads or writes the real `~/.webagents` (see `conftest.py`)."""

import os
from pathlib import Path

from webagents.cli.config_store import ConfigStore, global_dir


def test_home_is_a_throwaway_folder_for_the_whole_run():
    real = Path(os.environ["WEBAGENTS_TESTS_REAL_HOME"]).resolve()
    assert Path.home().resolve() != real
    assert real not in global_dir().resolve().parents
    assert real not in ConfigStore().global_path.resolve().parents
