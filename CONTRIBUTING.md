# Contributing

This repository is a research artifact that accompanies a paper. Issues and pull requests are welcome. There is no commitment to review or answer them within any particular time.

For a suspected vulnerability, follow [SECURITY.md](SECURITY.md) and do not open a public issue.

## Platforms and tools

Linux and macOS are supported. Windows is not: the tools and tests use POSIX-only interfaces (`posix.execv`, `fcntl`, `resource`, `/bin/bash`).

On Apple Silicon, use a native arm64 Python, and start it from native arm64 programs. That includes uv. The benchmark tool asks the system whether it is running under Rosetta and refuses to record a benchmark if the answer is yes (`ERR_ROSETTA_EMULATION_REFUSED`). Its `--check` mode records nothing and is not affected. The answer is yes in two cases: the Python is an x86_64 build, or the Python is an arm64 build that an x86_64 program started, such as an x86_64 build of uv. In the second case the Python itself runs natively, but the `sysctl` it starts to ask the question runs translated. In both cases the five tests that record or merge benchmark results are skipped, and the skip reason says which case applies. Three of them are in `python/tests/test_benchmarks_and_mutation.py` and two in `python/tests/test_pins_and_hygiene.py`. In the runs of 2026-12-22 on one machine, every other test gave the same result as under native programs. To see which build of uv is first on your `PATH`:

```bash
file "$(command -v uv)"
```

| Tool | Version | Needed for |
|---|---|---|
| Rust | 1.89 or newer | The runtime. `Cargo.toml` declares this minimum because `receipt.rs` uses `std::fs::File::try_lock`. With 1.89.0 the crate's own tests pass on Linux. The checks below were run with 1.99.1 (macOS, arm64) and 1.100.1 (Linux, x86_64). Building also needs a C linker (`cc`). |
| Python | 3.12 or newer | Everything else (`requires-python` in `pyproject.toml`). |
| uv | not pinned | Installing the Python dependency groups. The first `uv sync` or `uv run` downloads the locked packages. On Apple Silicon, a native arm64 build (see above). |
| Lean | 4.34.1, as pinned in `lean-toolchain` | The Lean check only. It needs a machine with enough memory: the workflow file `.github/workflows/ci.yml` sizes that job for 4 cores and 16 GB, records its largest Lean process at 10.3 GB, and says that 8 GB is too small. |
| tectonic | not pinned | Building the paper only. The first build downloads the TeX files it needs. |

## Running the checks

README.md lists the twelve checks and the order to run them in. This file, the tools and the other documents call them gates 1 to 12. Six things are easy to get wrong.

- **The development history is not in the public repository.** The public repository begins with one new commit. The result files under `results/v2/` name four commits of the development history before it, which is kept in a private archive.
  - The two pin checks and the manifest check verify these bindings from the proof files in `results/v2/provenance/history/` and pass. Each prints a line that says which source it used.
  - One check is not covered: `uv run --group experiments python -I -B tools/run_runtime_benchmarks.py --check` (it imports NumPy). It has its own lookup in git. In a clone of the public repository it fails with `ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT`, and the `git fetch --unshallow` that it advises does not help. Section 6 of [docs/PROVENANCE.md](docs/PROVENANCE.md) gives a step after which it passes. It also passes in a source archive without `.git`, where it does not look the commit up at all.
  - Eleven tests, all in `python/tests/test_provenance_proofs.py`, need the development history and are skipped with that reason (pytest counts each parametrized case as a test).
  - In a clone that holds the development history, all these checks read the commits from git and pass, and the eleven tests run.

  This was measured on 2026-12-25 in a repository made of one new commit, in a clone of depth 1, in a source archive without `.git` and in a clone with the development history. [docs/PROVENANCE.md](docs/PROVENANCE.md) says what each source can show.
- **Do not leave bytecode or stray files in the checkout.** The hygiene checks read the working tree, not only tracked files.
  - A `__pycache__` directory or a `.pyc` file makes the pin checks fail (`ERR_PYCACHE_DIR`, `ERR_BYTECODE_FILE`). Run Python as `python3 -I -B`, or set `PYTHONDONTWRITEBYTECODE=1`.
  - An untracked file that holds a home-directory path makes a hygiene test fail if its name ends in `.py`, `.sh`, `.rs`, `.lean`, `.toml`, `.yml`, `.md`, `.cff` or `.tex`, for example a `NOTES.md` at the top of the checkout. In a git checkout an untracked file with another suffix, such as `notes.txt`, is not read until it is tracked. In a source archive without `.git` files with other suffixes are read as well, except PDFs and images and files that a `.gitignore` rule names.
  - The top-level `.venv/`, `.lake/` and `.pytest_cache/` directories are never read.
  - In a git checkout the two pin checks (`tools/check_paper_pins.py`, `tools/check_report_pins.py`), the paper build (`tools/build_paper.py`) and the hygiene tests' own walks also leave alone a directory that a `.gitignore` rule names (for example `venv/` or `.mypy_cache/`) and an untracked virtual environment, which they recognize by its `pyvenv.cfg`. A `__pycache__` directory outside such a directory is still reported.
  - Four other checks look for bytecode with a walk of their own, which has no such rule: `tools/mutate_python_ast.py --check` (gate 7), `tools/gen_paper_assets.py --check` (gate 8), `tools/gen_metrics.py --check` and `tools/run_runtime_benchmarks.py --check`. A `.pyc` file or a `__pycache__` directory in `venv/`, in `.mypy_cache/` or in an untracked virtual environment makes each of them fail in any checkout, and the tests that run those tools fail with them. Ten tests of gate 12 make the same walk themselves and fail with `ERR_BYTECODE_POLLUTION`, for example in `python/tests/test_firewall_cert.py` and `python/tests/test_fast_cert.py`.
  - A source archive without `.git` has no such protection for any check: there a second virtual environment, a tool cache or a build directory inside the tree is read like any other directory and can make the checks fail.
- **Know where pytest comes from.** `pytest` is declared in the `dev` dependency group, NumPy and SciPy in `experiments`. uv includes the `dev` group by default (checked with uv 0.12.15), so `--group experiments` alone also finds pytest. The pytest commands in this repository name `--group dev` as well, so that they also work where the default groups are switched off (`--no-default-groups`). For example, this runs the two hygiene test files:

  ```bash
  uv run --group dev --group experiments python -I -B -m pytest -q -p no:cacheprovider \
    python/tests/test_repo_hygiene_v2.py python/tests/test_pins_and_hygiene.py
  ```

- **Have cargo on your `PATH`, or build the runtime first.** Tests that need the runtime build it with cargo if it has not been built. `python3 -I -B scripts/build_fastcert.py` does the same by hand. With no cargo and no built runtime those tests fail with `ERR_CARGO_NOT_FOUND`. The build also writes `runtime/build/platonic-verify.sha256`. That file holds a digest of the Rust sources, by which the tools notice a stale build. It is not the digest of the program.
- **If Lean is installed, run check 4 first.** Two test files call `tools/gen_metrics.py --check`. With `lake` on the `PATH` it builds the Lean library if it is not built, and that needs the memory named above.
- **In a container, run as the owner of the checkout.** Git refuses to read a repository that belongs to another user, and the checks that ask git then fail. With Docker: `docker run -u "$(id -u):$(id -g)" ...`.

17 tests need packages of the `gpu` dependency group, `torch` above all, and are skipped without them. Fourteen of them train or run small models on the CPU, which takes about a minute. This command installs the group and runs the two files that hold these tests:

```bash
uv run --group dev --group experiments --group gpu python -I -B -m pytest -q -p no:cacheprovider \
  python/tests/test_exp4_lora_steering_moe_v2.py python/tests/test_exp4b_object_tracking_by_story.py
```

A few tests time the code. By default they assert only bounds that a slow or busy machine should still meet: a guard of 250 microseconds on the kernel time that the verifier reports (ten times the strict bound), guards on CPU time, bounds on peak memory, and subprocess timeouts that exist only to stop a hung process. The strict wall-clock bounds (25 microseconds, 50 milliseconds, 250 milliseconds) are asserted only when the environment variable `PLATONIC_STRICT_TIMING` is set to something other than `0`. They belong to tests in `python/tests/test_receipt_codec.py` and `python/tests/test_pcr_spec_and_security.py`. Set the variable on an idle machine if you want those bounds checked.

Gate 9 matches the year and the identifier of each bibliography entry against a stored record of its arXiv, DOI or RFC source. It does not compare titles or authors. `tools/check_paper_pins.py` also has a `--verify-online` mode, which queries the live records. That mode is not one of the twelve gates and was not run for this release. A pre-release review found that it fails at this version on a hard-coded volume check.

The workflow in `.github/workflows/ci.yml` runs on Linux. It runs gates 1 to 10 and 12. It does not build the paper (gate 11) and has no macOS job, so both are checked by hand before a release. If you change `paper/`, run gate 11 yourself.

## Installing the Python package

The checks and the examples use the package from the checkout and do not install it. It can also be installed on its own. From a checkout, `uv pip install .` installs the pure-Python package `platonic` (distribution name `platonic-neuralese`) and nothing else: no NumPy, no SciPy and no native verifier. `uv pip` needs a virtual environment, either an active one or a `.venv` directory in the checkout, and stops with an error when it finds neither.

In an installed copy the calls that need the native verifier raise errors. To use them, work from a checkout or install with `uv pip install -e .`, and run Python with `-B`. The note at the top of [pyproject.toml](pyproject.toml) says which calls need NumPy or SciPy, which need the native verifier or cargo, and which error each one raises.

## Pull requests

- **A new or changed result file needs its commit kept.** A result file under `results/v2/` names the commit of the script that wrote it, and the provenance checks look that commit up by its id. Merge such a pull request with a merge commit (`git merge --no-ff`). A squash or a rebase gives the commit a new id, which the result file does not name. No check reports this, because the proof files hold the named commit. The proof files for a new commit are written by `python3 -I -B tools/provenance_proof.py --export`. That command needs a clone that holds every commit the result files name, and some of these belong to the development history. In a clone of the public repository it stops with `ERR_NO_GIT_HISTORY`, also after the step in section 6 of [docs/PROVENANCE.md](docs/PROVENANCE.md). So the export is a step for a maintainer who has the archive of that history. Section 7 of that document gives the steps. Until a maintainer has added the proof files, gates 9, 10 and 12 and the manifest check (`python3 -I -B tools/refresh_v2_manifest.py --check`) fail with `ERR_PROVENANCE_PROOF_MISSING`, in your clone and in the workflow of the pull request. Most of the failing tests of gate 12 print `ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT` instead, because they work on a copy without the git history. This is expected, and you cannot repair it yourself. A failure that prints neither of these two codes has another cause. For example, if you add a new results file, write the manifest again (`python3 -I -B tools/refresh_v2_manifest.py`) and correct the number of its files that `python/tests/test_cloud_pod_provenance.py` and `python/tests/test_pins_and_hygiene.py` expect.
- **An edit of a bound script makes gates fail.** The result files record the SHA-256 of five scripts: the experiment scripts `experiments/v2/exp1_*.py` to `exp4_*.py`, and `tools/run_runtime_benchmarks.py`. After any edit of one of them, even of a comment, gates 9, 10 and 12 and the manifest check fail (`ERR_INVALID_PROVENANCE_SCRIPT_SHA`, `ERR_PROVENANCE_PROOF_INVALID`). The repair needs the archive of the development history too, so it is also a step for a maintainer (section 11 of [docs/PROVENANCE.md](docs/PROVENANCE.md)). Say in the pull request that you edited such a script.
- **Do not edit generated files by hand.** `docs/metrics.md` and the generated `.tex` files under `paper/` are written by tools and compared byte for byte by the checks.
- **Pin every number.** Numbers quoted in README.md, `docs/REPORT.md` and the paper are pinned to the result files they come from. In README.md, `docs/REPORT.md`, `docs/PCR_SPEC.md` and the paper the pin checks fail on a number with a decimal point, an exponent or a percent sign that carries no pin. They pass over a number with a full stop directly after it, a version after `v` (`v2.0`) or directly after the name of its program, if it begins with 4 for Lean, with 3 for Python and with 1 for Rust, `rustc` and Cargo (`Lean 4.34`, `Python 3.12`, `Rust 1.89`), a version with two points (`4.34.1`), a number that is part of a name (`Qwen2.5`, and the model names `0.6B` and `1.7B`), and fenced code blocks. In the paper they also pass over a number directly after PyTorch, CUDA, `RAIL` or the name of a `CC BY` licence (`CC BY 4.0`), arXiv ids and DOIs, lengths such as `1.5em`, and the inside of a `tikzpicture`. In README.md, `docs/REPORT.md` and the paper they fail on a pinned number that disagrees with its source, and on a digit, a sign, a percent sign or an exponent (such as `e3`) written directly beside a pinned number. They know the usual ways to write one, not all of them: `\textbf{1}` in front of a pin and `&minus;` pass, so read the printed page as well. Put a space after a comma that stands beside a pinned number, and around a plus or minus sign between two values. Do not write a sign of your own in front of a pinned number, also not with a space between them: a formula prints `$x = - 0.5$` like `$x = -0.5$`. In Markdown write `rank 160`, not `rank-160`, in front of a pin.
- **Keep the README example working.** `python/tests/test_readme_example.py` runs the Python example of README.md and compares what it prints with the table below it. If you change one, change the other.
- **Claim only what was measured or proved.** State the assumption and then the conclusion. Say what was not measured. The checks reject some retired phrases outright; [docs/HISTORY.md](docs/HISTORY.md) explains why.
- **Add no secrets and no machine details.** The hygiene checks reject home-directory paths, private network addresses and local host names anywhere in the tree.

Section 5 of the licence applies to contributions: unless you state otherwise, what you submit for inclusion is under the Apache License 2.0, the same as the rest of the repository.
