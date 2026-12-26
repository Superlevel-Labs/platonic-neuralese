"""`conftest.py` removes the variables that point git at another repository."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

CONFTEST = Path(__file__).resolve().parent / "conftest.py"


def test_conftest_removes_the_variables_that_point_git_at_another_repository(tmp_path: Path) -> None:
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    ):
        env[name] = str(tmp_path / "other")
    env["GIT_CONFIG_NOSYSTEM"] = "1"  # not one of them: it must stay
    code = (
        "import os, runpy, sys; runpy.run_path(sys.argv[1]); "
        "print(*(name for name in os.environ if name.startswith('GIT_')))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(CONFTEST)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (proc.returncode, proc.stdout.split()) == (0, ["GIT_CONFIG_NOSYSTEM"]), proc.stderr
