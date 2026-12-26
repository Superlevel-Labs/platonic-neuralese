#!/usr/bin/env python3
"""Run the Python example of README.md and compare what it prints with the table below it.

The example is the `bash` block that pipes a script into `python3`. The test takes the script out
of the block and runs it from the repository root with `PYTHONPATH=python`, as the block does, but
with the Python that runs the tests. The first column of the table that follows the block holds
the lines the script must print, one row for each line.

The script calls the `platonic-verify` program, which is built with cargo if it has not been built
yet. With no cargo and no built program the test fails with `ERR_CARGO_NOT_FOUND`, like the other
tests that need the runtime.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import os
from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]

# First line of the example's code block; README.md has one block that starts with it.
EXAMPLE_COMMAND = "PYTHONPATH=python python3 -B - <<'EOF'"
EXAMPLE_MAX_LINES = 25

# A hang guard, not a performance claim: the run may include a release build of the runtime.
EXAMPLE_TIMEOUT_S = 1800.0


def _example_and_promised_output(readme: str) -> tuple[list[str], list[str]]:
    """Return the lines of the example's code block and the output lines its table promises."""
    blocks = [
        block
        for block in re.finditer(r"^```bash\n(.*?)\n```\n", readme, re.MULTILINE | re.DOTALL)
        if block.group(1).startswith(EXAMPLE_COMMAND + "\n")
    ]
    assert len(blocks) == 1, (
        f"README.md must have one code block that starts with {EXAMPLE_COMMAND!r}, found {len(blocks)}"
    )
    block_lines = blocks[0].group(1).splitlines()
    assert block_lines[-1] == "EOF", f"the example must end with the line EOF, not {block_lines[-1]!r}"

    table: list[str] = []
    for line in readme[blocks[0].end() :].lstrip("\n").splitlines():
        if not line.startswith("|"):
            break
        table.append(line)
    assert len(table) > 2, "README.md must have a table of the printed lines right after the example"
    promised: list[str] = []
    for row in table[2:]:
        first_cell = re.match(r"\| `([^`]+)` \|", row)
        assert first_cell, f"the first cell of this row must be one printed line in backticks: {row!r}"
        promised.append(first_cell.group(1))
    return block_lines, promised


def test_readme_python_example_prints_what_its_table_says() -> None:
    """Run the example's script in a child process and compare its standard output line by line."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    block_lines, promised = _example_and_promised_output(readme)
    assert len(block_lines) <= EXAMPLE_MAX_LINES, (
        f"the README example has {len(block_lines)} lines; keep it within {EXAMPLE_MAX_LINES}"
    )

    script = "\n".join(block_lines[1:-1]) + "\n"
    proc = subprocess.run(
        [sys.executable, "-B", "-"],
        input=script,
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": "python"},
        capture_output=True,
        text=True,
        check=False,
        timeout=EXAMPLE_TIMEOUT_S,
    )
    assert proc.returncode == 0, (
        f"the README example failed with exit status {proc.returncode}:\n"
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )
    assert proc.stdout.splitlines() == promised, (
        "the README example does not print what the table below it says"
    )
