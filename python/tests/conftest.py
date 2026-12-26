"""Session setup shared by every test module.

Three things happen here. The repository's own gates depend on the first two:

1. Bytecode. ``tools/check_report_pins.py``, ``tools/check_paper_pins.py`` and many tests fail
   when a ``__pycache__`` directory or a ``.pyc`` file exists anywhere in the working tree.
   Running pytest without ``-B`` and without ``PYTHONDONTWRITEBYTECODE`` would create them, so
   this file turns bytecode writing off before any test module or repository module is imported.
   pytest writes the cache file for this ``conftest.py`` itself before the first line below runs;
   that one file (and its directory, if nothing else is in it) is removed again here.

2. Rosetta. On Apple Silicon an x86_64 Python runs under Rosetta 2. The benchmark tool refuses to
   record timings from a translated process and the merge gate rejects results that say they were
   translated, so tests that exercise those paths are skipped there, with the reason spelled out,
   instead of failing with an unrelated-looking provenance error. Mark such tests with
   ``@pytest.mark.needs_native_python``.

   The same probe also answers 1 for an arm64 Python that an x86_64 program started (an x86_64
   build of ``uv``, say): macOS then runs the universal binaries that Python starts, ``sysctl``
   and ``cc`` among them, as x86_64 under Rosetta. The benchmark tool sees no difference between
   the two cases, so the marked tests are skipped in both; the skip reason says which one it is.

3. Git. Variables such as ``GIT_DIR`` are removed from the environment. Many tests make small
   repositories of their own; with ``GIT_DIR`` set, their ``git commit`` would write to the
   repository that it names.
"""

import sys

sys.dont_write_bytecode = True

import os
import pathlib
import platform
import subprocess
from typing import Optional

import pytest

# With one of these set, git commands of the tests would act on another repository than the test means.
for _git_variable in (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_PREFIX",
):
    os.environ.pop(_git_variable, None)

ROSETTA_SKIP_REASON = "x86_64 Python under Rosetta; use a native arm64 interpreter"
TRANSLATED_CHILDREN_SKIP_REASON = (
    "arm64 Python started by an x86_64 program, so the sysctl and cc it starts run under Rosetta; "
    "start pytest from a native arm64 process"
)


def _remove_own_bytecode() -> None:
    cache_dir = pathlib.Path(__file__).resolve().parent / "__pycache__"
    if not cache_dir.is_dir() or cache_dir.is_symlink():
        return
    for cached in cache_dir.glob("conftest.*.pyc"):
        try:
            cached.unlink()
        except OSError:
            pass
    try:
        cache_dir.rmdir()  # only succeeds when the directory is empty
    except OSError:
        pass


_remove_own_bytecode()


def running_under_rosetta() -> bool:
    """True when the benchmark tool would record ``rosetta_translated = true`` from this process.

    Same probe as ``tools/run_runtime_benchmarks.py`` (``sysctl.proc_translated``); that file is
    byte-pinned, so the two lines are repeated here instead of imported. The probe reports on the
    ``sysctl`` process it starts, so it is true for an x86_64 Python translated by Rosetta 2 and
    also for an arm64 Python whose child processes are translated (see the module docstring).
    """
    if sys.platform != "darwin":
        return False
    try:
        proc = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def rosetta_skip_reason() -> Optional[str]:
    """The reason to skip ``needs_native_python`` tests in this process, or None to run them."""
    if not running_under_rosetta():
        return None
    if platform.machine() == "x86_64":
        return ROSETTA_SKIP_REASON
    return TRANSLATED_CHILDREN_SKIP_REASON


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "needs_native_python: the test records or merges benchmark provenance and is skipped "
        "when the benchmark tool's Rosetta probe answers 1 (an x86_64 Python translated by "
        "Rosetta 2, or an arm64 Python started by an x86_64 program)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    del config
    marked = [item for item in items if item.get_closest_marker("needs_native_python") is not None]
    if not marked:
        return
    reason = rosetta_skip_reason()
    if reason is None:
        return
    skip_marker = pytest.mark.skip(reason=reason)
    for item in marked:
        item.add_marker(skip_marker)
