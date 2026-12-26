"""Repository hygiene, retired-sprint purge, metadata, and host-agnostic script tests for v2.0 (H1, E10, P3)."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pytest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL_TIMEOUT_S = 120  # only stops a tool that hangs; the calls below need a second or less


def _load_source_module(mod_name: str, path: pathlib.Path) -> ModuleType:
    """Load a Python module directly from verified source without PEP 420 or `.pyc` cache."""
    assert path.is_file() and not path.is_symlink(), f"Invalid module path: {path}"
    src = path.read_text(encoding="utf-8")
    mod = ModuleType(mod_name)
    mod.__file__ = str(path)
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec(compile(src, str(path), "exec"), mod.__dict__)
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
    return mod


def test_v2_repo_hygiene_and_no_private_hosts() -> None:
    repo = REPO_ROOT
    assert (repo / "LICENSE").is_file(), "Missing Apache-2.0 LICENSE"
    license_txt = (repo / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_txt
    # The licence text ends with its appendix; a shortened copy does not have this line.
    assert "APPENDIX: How to apply the Apache License to your work." in license_txt
    assert (repo / "NOTICE").is_file(), "Missing NOTICE"
    assert (repo / "CITATION.cff").is_file(), "Missing CITATION.cff"
    assert (repo / ".github/workflows/ci.yml").is_file(), "Missing .github/workflows/ci.yml"
    assert (repo / "experiments/v2/__init__.py").is_file(), "Missing experiments/v2/__init__.py"

    pyproject_txt = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "2.0.0"' in pyproject_txt
    assert "scikit-learn>=1.5" in pyproject_txt
    assert "peft>=0.13" in pyproject_txt
    assert "datasets>=3.0" in pyproject_txt

    import platonic

    assert platonic.__version__ == "2.0.0"
    assert "stats_and_provenance" in platonic.__all__

    assert not list((repo / "experiments").glob("run_*.py"))
    assert not list((repo / "experiments").glob("corpus_*.py"))
    assert not (repo / "experiments/sae_probing.py").exists()
    assert not (repo / "docs/plans").exists()
    assert not list((repo / "results").glob("*.json"))
    allowed_certs = {
        "CrossModelSoundnessCert.lean",
        "AdaptiveFirewallCert.lean",
        "Frontier72BSoundnessCert.lean",
    }
    actual_certs = {p.name for p in (repo / "Platonic/Certificates").glob("*.lean")}
    assert actual_certs <= allowed_certs, f"Unexpected retired certificates: {actual_certs - allowed_certs}"
    assert not list((repo / "Platonic/Certificates").glob("*Bridge.lean"))
    actual_cert_tools = {p.name for p in (repo / "tools").glob("*cert_to_lean.py")}
    assert actual_cert_tools <= {"v2_cert_to_lean.py"}, f"Unexpected retired generators: {actual_cert_tools}"

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_repo_test", repo / "tools" / "_pin_hygiene_shared.py"
    )
    private_leak_re = pin_shared.PRIVATE_LEAK_RE
    forbidden_tmp = "/" + "/".join(("tmp", "platonic-fastcert" + "-target"))
    prune_top_dirs = {".git", ".venv", ".lake", ".superpowers", ".pytest_cache"}
    prune_rel_dirs = {
        ("experiments", "v2", ".cache"),
        ("runtime", "platonic_fastcert_rs", "target"),
        ("runtime", "build"),
        ("paper", "build"),
    }
    checked_suffixes = {".py", ".sh", ".rs", ".lean", ".toml", ".yml", ".md", ".cff", ".tex"}

    # In a git working tree, directories that an ignore rule names and virtual environments under
    # which git tracks no file are not scanned; without `.git` every directory below is scanned.
    ignored_dirs = pin_shared.git_ignored_directories(repo)
    tracked_dirs = pin_shared.git_tracked_directories(repo)
    scanned_self = False
    walked_files: list[str] = []
    for dirpath, dirs, files in os.walk(repo, topdown=True):
        cur = pathlib.Path(dirpath)
        rel_dir = cur.relative_to(repo)
        if not rel_dir.parts:
            dirs[:] = sorted(d for d in dirs if d not in prune_top_dirs)
        else:
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in prune_top_dirs and (*rel_dir.parts, d) not in prune_rel_dirs
            )
        dirs[:] = [
            d
            for d in dirs
            if not pin_shared.hygiene_walk_skips_dir(
                cur / d, (rel_dir / d).as_posix(), ignored_dirs, tracked_dirs
            )
        ]

        for fname in sorted(files):
            fpath = cur / fname
            if fpath.is_file():
                walked_files.append(fpath.relative_to(repo).as_posix())
            if fpath.suffix not in checked_suffixes or not fpath.is_file():
                continue
            rel_posix = fpath.relative_to(repo).as_posix()
            if rel_posix == "python/tests/test_repo_hygiene_v2.py":
                scanned_self = True
            txt = fpath.read_text(errors="ignore")
            assert forbidden_tmp not in txt, f"Forbidden token {forbidden_tmp!r} in {rel_posix}"
            if m_leak := private_leak_re.search(txt):
                raise AssertionError(
                    f"Forbidden private host/path {m_leak.group(0)!r} in {rel_posix}"
                )

    assert scanned_self, "Expected test_repo_hygiene_v2.py to scan itself without exemption"

    # Also scan every file of the repository, whatever its suffix, so no residual private IP, user,
    # home-dir, or mDNS host exists. In a git checkout these are the tracked files (`git ls-files`).
    # In an export with no `.git` they are the files `git add -A` would take if the export were
    # committed: every file the walk above visited that the tree's own ignore rules do not name.
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    if (repo / ".git").exists():
        ls_proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(repo),
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        )
        all_files = ls_proc.stdout.splitlines()
        kind = "tracked file"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            probe_repo = pathlib.Path(tmp) / "gitignore_probe"
            probe_repo.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(probe_repo), "init", "-q"],
                env=git_env,
                capture_output=True,
                text=True,
                check=True,
            )
            for rel_f in walked_files:
                if rel_f == ".gitignore" or rel_f.endswith("/.gitignore"):
                    (probe_repo / rel_f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(repo / rel_f, probe_repo / rel_f)
            ign_proc = subprocess.run(
                ["git", "check-ignore", "--stdin", "-z"],
                cwd=str(probe_repo),
                env=git_env,
                input=b"".join(os.fsencode(rel_f) + b"\0" for rel_f in walked_files),
                capture_output=True,
                check=False,
            )
            assert ign_proc.returncode in (0, 1), ign_proc.stderr.decode("utf-8", errors="replace")
            ignored_files = {os.fsdecode(entry) for entry in ign_proc.stdout.split(b"\0") if entry}
        all_files = [rel_f for rel_f in walked_files if rel_f not in ignored_files]
        kind = "file"
    assert "python/tests/test_repo_hygiene_v2.py" in all_files
    assert any(rel_f.endswith(".json") for rel_f in all_files), "Expected the scan to reach results files"
    for rel_f in all_files:
        p = repo / rel_f
        if not p.is_file() or p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".gif"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert forbidden_tmp not in txt, f"Forbidden tmp path in {kind} {rel_f}"
        if m_leak := private_leak_re.search(txt):
            raise AssertionError(
                f"Forbidden private host/path {m_leak.group(0)!r} in {kind} {rel_f}"
            )


def test_private_text_pattern_sees_a_name_wherever_it_stands() -> None:
    """The pattern of the scan above. The made-up names are joined here so that this file passes it."""
    pin_shared = _load_source_module(
        "_pin_hygiene_shared_leak_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    leak_re = pin_shared.PRIVATE_LEAK_RE
    host = ".".join(("node7", "local"))
    for private in (
        host,
        f"ssh://jane@{host}",
        f"http://{host}:8080",
        f"gpu.{host}",
        host.upper(),
        f"{host}/exports",
        f"_{host}_",
        f"{host}-disk",
        f"bench_{host}.json",
        f"{host}.yml",
        f"{host}.",
        ".".join(("jane-laptop-config", "local", "json")),
        ".".join(("jane_laptop_settings", "local", "yml")),
        ".".join(("env", "local")),
        ".".join(("myenv", "local")),
        ".".join(("10", "0", "0", "5")),
        "/".join(("", "Users", "jane", "work")),
        "\\".join(("C:", "Users", "jane", "work")),
        "\\\\".join(("c:", "users", "jane", "work")),  # as a JSON file writes it
    ):
        assert leak_re.search(f"on {private}, for example") is not None, private
    for public in (
        "/usr/local/bin",
        "args.local_json",
        "time.localtime()",
        "C:\\Windows",
        "`.env.local`",
        "app/.env.local",
        "settings.local.json",
        "docker-compose.local.yml",
        "app/config.local.toml",
    ):
        assert leak_re.search(public) is None, public


def _environment_without_lean(tmp_path: pathlib.Path) -> dict[str, str]:
    """An environment in which the tools find no Lean, whatever this machine has installed.

    They look for `lake` on the PATH, so the PATH here is one directory that holds a link to
    `dirname`, the only other program they start before they stop. HOME is an empty directory.
    """
    bin_dir = tmp_path / "bin_without_lean"
    bin_dir.mkdir()
    dirname = shutil.which("dirname")
    assert dirname is not None
    (bin_dir / "dirname").symlink_to(dirname)
    home = tmp_path / "empty_home"
    home.mkdir()
    return {"PATH": str(bin_dir), "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}


def test_host_agnostic_lean_and_diff_check_cli_behavior(tmp_path: pathlib.Path) -> None:
    env = _environment_without_lean(tmp_path)
    proc_lean = subprocess.run(
        ["/bin/bash", str(REPO_ROOT / "scripts/run_lean_check.sh")],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=TOOL_TIMEOUT_S,
    )
    assert proc_lean.returncode != 0
    combined_lean = proc_lean.stdout + proc_lean.stderr
    assert "PLATONIC_SSH_HOST" in combined_lean or "--ssh-host" in combined_lean

    proc_diff = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO_ROOT / "tools/diff_check.py"), "--check"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=TOOL_TIMEOUT_S,
    )
    assert proc_diff.returncode != 0
    combined_diff = proc_diff.stdout + proc_diff.stderr
    assert "PLATONIC_SSH_HOST" in combined_diff or "--ssh-host" in combined_diff

    # Reject leading-dash SSH option injection (`--ssh-host=-V` / `-o...` and `PLATONIC_SSH_HOST=-V`)
    for bad_host in ("-V", "-oProxyCommand=evil", "--bad-flag", "bad host"):
        proc_lean_bad = subprocess.run(
            ["/bin/bash", str(REPO_ROOT / "scripts/run_lean_check.sh"), f"--ssh-host={bad_host}"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=TOOL_TIMEOUT_S,
        )
        assert proc_lean_bad.returncode != 0
        assert "ERR_INVALID_SSH_HOST" in (proc_lean_bad.stdout + proc_lean_bad.stderr)

        env_bad = {**env, "PLATONIC_SSH_HOST": bad_host}
        proc_lean_env_bad = subprocess.run(
            ["/bin/bash", str(REPO_ROOT / "scripts/run_lean_check.sh")],
            cwd=str(REPO_ROOT),
            env=env_bad,
            capture_output=True,
            text=True,
            check=False,
            timeout=TOOL_TIMEOUT_S,
        )
        assert proc_lean_env_bad.returncode != 0
        assert "ERR_INVALID_SSH_HOST" in (proc_lean_env_bad.stdout + proc_lean_env_bad.stderr)

        proc_diff_bad = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(REPO_ROOT / "tools/diff_check.py"),
                "--check",
                f"--ssh-host={bad_host}",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=TOOL_TIMEOUT_S,
        )
        assert proc_diff_bad.returncode != 0
        assert "ERR_INVALID_SSH_HOST" in (proc_diff_bad.stdout + proc_diff_bad.stderr)

        proc_diff_env_bad = subprocess.run(
            [sys.executable, "-I", "-B", str(REPO_ROOT / "tools/diff_check.py"), "--check"],
            cwd=str(REPO_ROOT),
            env=env_bad,
            capture_output=True,
            text=True,
            check=False,
            timeout=TOOL_TIMEOUT_S,
        )
        assert proc_diff_env_bad.returncode != 0
        assert "ERR_INVALID_SSH_HOST" in (proc_diff_env_bad.stdout + proc_diff_env_bad.stderr)

    lean_sh_txt = (REPO_ROOT / "scripts/run_lean_check.sh").read_text(encoding="utf-8")
    diff_py_txt = (REPO_ROOT / "tools/diff_check.py").read_text(encoding="utf-8")
    assert 'ssh -o BatchMode=yes -o ConnectTimeout=15 -- "$REMOTE_HOST"' in lean_sh_txt
    assert '"BatchMode=yes"' in diff_py_txt
    assert '"ConnectTimeout=15"' in diff_py_txt
    assert '"--"' in diff_py_txt

    help_diff = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO_ROOT / "tools/diff_check.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=TOOL_TIMEOUT_S,
    )
    assert help_diff.returncode == 0
    assert "--ssh-host" in help_diff.stdout


def test_build_fastcert_uses_repo_local_target_and_stages_cli() -> None:
    prev_scripts = sys.modules.get("scripts")
    sys.modules["scripts"] = ModuleType("scripts")
    try:
        bf = _load_source_module("build_fastcert_verified", REPO_ROOT / "scripts" / "build_fastcert.py")
    finally:
        if prev_scripts is None:
            sys.modules.pop("scripts", None)
        else:
            sys.modules["scripts"] = prev_scripts

    expected_target = REPO_ROOT / "runtime" / "platonic_fastcert_rs" / "target"
    assert pathlib.Path(bf.DEFAULT_TARGET_DIR).resolve() == expected_target.resolve()

    lib_path = bf.build_fastcert(force=False)
    assert lib_path.is_file()
    cli_name = "platonic-verify.exe" if sys.platform in ("win32", "cygwin") else "platonic-verify"
    cli_path = REPO_ROOT / "runtime" / "build" / cli_name
    assert cli_path.is_file() and os.access(cli_path, os.X_OK)


def _write_imitated_rust(bf: ModuleType, rust: pathlib.Path) -> None:
    """Write a `rustc` whose sysroot is `rust`, and a `cargo` that "builds" copies of the file `rust/built`."""
    (rust / "bin").mkdir(parents=True)
    copies = "".join(
        f'cp "{rust}/built" "$out/release/{name}"\n'
        for name in (bf.shared_lib_filename(), bf.cli_binary_filename())
    )
    cargo = (
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in --target-dir) out="$2" ;; --target) out="$out/$2" ;; esac\n'
        "  shift\n"
        "done\n"
        'mkdir -p "$out/release"\n'
    )
    for name, body in (("rustc", f'echo "{rust}"\n'), ("cargo", cargo + copies)):
        script = rust / "bin" / name
        script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        script.chmod(0o755)


def test_build_fastcert_keeps_only_a_library_that_this_python_can_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a Mac with an arm64 Python, whatever machine this test runs on."""
    bf = _load_source_module("build_fastcert_arch", REPO_ROOT / "scripts" / "build_fastcert.py")
    monkeypatch.setattr(bf, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(bf, "platform", SimpleNamespace(machine=lambda: "arm64"))
    crate, rust, out_dir = tmp_path / "crate", tmp_path / "rust", tmp_path / "out"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
    (crate / "src" / "lib.rs").write_text("", encoding="utf-8")
    _write_imitated_rust(bf, rust)
    monkeypatch.setenv("CARGO", str(rust / "bin" / "cargo"))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "target"))
    lib_path = out_dir / bf.shared_lib_filename()
    stamp_path = out_dir / f"{lib_path.name}.sha256"
    # The start of a Mach-O file, which is all that the build script reads of a library.
    headers = {
        arch: b"\xcf\xfa\xed\xfe" + cpu_type.to_bytes(4, "little")
        for arch, cpu_type in (("arm64", 0x0100000C), ("x86_64", 0x01000007))
    }
    headers["no Mach-O file"] = b"\x7fELF\x02\x01\x01\x00"

    def use_rust(builds_for: str, targets: tuple[str, ...]) -> None:
        shutil.rmtree(rust / "lib", ignore_errors=True)
        for triple in targets:
            (rust / "lib" / "rustlib" / triple / "lib").mkdir(parents=True)
        (rust / "built").write_bytes(headers[builds_for])

    # Without the arm64 target, or with no list of targets and a cargo that builds something else.
    for builds_for, targets, error in (
        ("x86_64", ("x86_64-apple-darwin",), "ERR_RUST_TARGET_NOT_INSTALLED"),
        ("x86_64", (), "ERR_WRONG_LIBRARY_ARCHITECTURE: .* built for x86_64"),
        ("no Mach-O file", (), "ERR_WRONG_LIBRARY_ARCHITECTURE: .* built for an unknown architecture"),
    ):
        use_rust(builds_for, targets)
        with pytest.raises(RuntimeError, match=error) as refused:
            bf.build_fastcert(crate, out_dir)
        assert "`rustup target add aarch64-apple-darwin`" in str(refused.value)
        assert list(out_dir.iterdir()) == [], "a refused library must not be kept"

    # With the arm64 target, or with no list of targets and a cargo that builds for arm64.
    for targets in (("aarch64-apple-darwin",), ()):
        use_rust("arm64", targets)
        assert bf.build_fastcert(crate, out_dir, force=True) == lib_path
        assert lib_path.read_bytes() == headers["arm64"]
        good_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        assert good_stamp["archs"] == ["arm64"]

    # A stamp that names arm64 for an x86_64 file is not trusted, and neither is one that is no object.
    wrong_stamp = {**good_stamp, "lib_sha256": hashlib.sha256(headers["x86_64"]).hexdigest()}
    for stamp in (wrong_stamp, []):
        lib_path.write_bytes(headers["x86_64"])
        stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
        assert bf.build_fastcert(crate, out_dir) == lib_path
        assert lib_path.read_bytes() == headers["arm64"]
        assert json.loads(stamp_path.read_text(encoding="utf-8")) == good_stamp


def test_build_fastcert_benchmark_fails_on_a_wrong_overflow_probe(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe reports the code that the library returns, and `--benchmark` fails if it is wrong."""
    from platonic import fast_cert, rational_cert

    bf = _load_source_module("build_fastcert_probe", REPO_ROOT / "scripts" / "build_fastcert.py")
    overflow = bf._overflow_probe(fast_cert, rational_cert, k=2, d=256)
    assert overflow["ffi_status"] == fast_cert.PLATONIC_ERR_OVERFLOW
    assert overflow["exact_bigint_parity"] is True
    no_overflow = bf._overflow_probe(fast_cert, rational_cert, k=2, d=256, scale=10)
    assert no_overflow["ffi_status"] == fast_cert.PLATONIC_OK
    assert no_overflow["exact_bigint_parity"] is False

    payload = {
        "all_parity_checks_passed": True,
        "all_fastpath_used": True,
        "d4096_rust_firewall_us": 1.0,
        "d4096_fraction_firewall_us": 1.0,
        "d4096_speedup_vs_fraction": 1.0,
    }
    monkeypatch.setattr(bf, "build_fastcert", lambda force: tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_fastcert.py", "--benchmark"])
    monkeypatch.setattr(bf, "run_benchmark", lambda **_: {**payload, "overflow_escalation_probe": overflow})
    assert bf.main() == 0
    monkeypatch.setattr(bf, "run_benchmark", lambda **_: {**payload, "overflow_escalation_probe": no_overflow})
    with pytest.raises(SystemExit, match="ERR_BENCHMARK_OVERFLOW_PROBE_FAILED"):
        bf.main()


def test_gitignore_covers_superpowers_and_v2_cache() -> None:
    git_env = dict(os.environ)
    git_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    git_env["GIT_CONFIG_NOSYSTEM"] = "1"
    probes = (".superpowers/sdd/probe.md", "experiments/v2/.cache/shard.npz")

    if (REPO_ROOT / ".git").exists():
        for probe in probes:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", probe],
                cwd=str(REPO_ROOT),
                env=git_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Expected {probe!r} to be git-ignored in root .gitignore"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            probe_repo = pathlib.Path(tmp) / "gitignore_probe"
            probe_repo.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(probe_repo), "init", "-q"],
                env=git_env,
                capture_output=True,
                text=True,
                check=True,
            )
            shutil.copy2(REPO_ROOT / ".gitignore", probe_repo / ".gitignore")
            for probe in probes:
                proc = subprocess.run(
                    ["git", "check-ignore", "-q", probe],
                    cwd=str(probe_repo),
                    env=git_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"Expected {probe!r} to be git-ignored in root .gitignore"


def test_diff_check_export_lean_jsonl_with_local_lake_on_path(tmp_path: pathlib.Path) -> None:
    """With a local `lake`, `diff_check.export_lean_jsonl` always builds first, one certificate module at a time."""
    diff_mod = _load_source_module("diff_check_local_lake_probe", REPO_ROOT / "tools" / "diff_check.py")

    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "tools").mkdir(parents=True, exist_ok=True)
    (fake_repo / "tools" / "DiffExport.lean").write_text("-- stub\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    log_path = tmp_path / "lake_invocations.log"
    lake_stub = bin_dir / "lake"
    lake_stub.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{log_path}"\n'
        'if [ "$1" = "build" ] && [ "$2" = "--wfail" ]; then\n'
        '  mod="$3"\n'
        '  rel=$(printf "%s" "$mod" | tr "." "/")\n'
        f'  mkdir -p "{fake_repo}/.lake/build/lib/lean/$(dirname "$rel")"\n'
        f'  touch "{fake_repo}/.lake/build/lib/lean/$rel.olean"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "env" ] && [ "$2" = "lean" ]; then\n'
        '  echo \'{"id":"stub_0"}\'\n'
        "  exit 0\n"
        "fi\n"
        "exit 2\n",
        encoding="utf-8",
    )
    lake_stub.chmod(0o755)
    lean_stub = bin_dir / "lean"
    lean_stub.write_text("#!/bin/sh\necho '{\"id\":\"lean_stub\"}'\n", encoding="utf-8")
    lean_stub.chmod(0o755)

    orig_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{orig_path}"
    try:
        # The second call finds the compiled files of the first and must build again all the same:
        # `lake env lean` does not rebuild what it imports.
        for _ in range(2):
            log_path.write_text("", encoding="utf-8")
            assert diff_mod.export_lean_jsonl(fake_repo, ssh_host=None).strip() == '{"id":"stub_0"}'
            assert log_path.read_text(encoding="utf-8").splitlines() == [
                "build --wfail Platonic.Certificates.CrossModelSoundnessCert",
                "build --wfail Platonic.Certificates.AdaptiveFirewallCert",
                "build --wfail Platonic.Certificates.Frontier72BSoundnessCert",
                "build --wfail Platonic",
                "env lean -DwarningAsError=true --run tools/DiffExport.lean",
            ]
    finally:
        os.environ["PATH"] = orig_path


def _stand_in_lean(tmp_path: pathlib.Path) -> tuple[dict[str, str], pathlib.Path]:
    """An environment whose `lake` and `leanchecker` record their arguments, and the file they write to."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "calls.log"
    for name in ("lake", "leanchecker"):
        stub = bin_dir / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log_path}"\n', encoding="utf-8")
        stub.chmod(0o755)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "PLATONIC_SSH_HOST"}
    return {**env, "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin", "TMPDIR": str(scratch)}, log_path


def test_identifiability_option_of_the_lean_check_finishes(tmp_path: pathlib.Path) -> None:
    """The option runs its three checks, exits with status 0 and leaves no temporary file behind."""
    env, log_path = _stand_in_lean(tmp_path)
    for _ in range(2):
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "run_lean_check.sh"), "--identifiability"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert list((tmp_path / "tmp").iterdir()) == []
    calls = log_path.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 6
    assert calls[0].startswith("lake build --wfail Platonic.Types ")
    assert calls[1].startswith("lake env lean -DwarningAsError=true ")
    assert calls[2].startswith("lake env leanchecker --verbose Platonic.Types ")


def test_metrics_check_builds_one_certificate_module_at_a_time(tmp_path: pathlib.Path) -> None:
    """With Lean the check builds in the order of gate 4; without Lean it says that Lean was not asked."""
    script = [sys.executable, "-I", "-B", str(REPO_ROOT / "tools" / "gen_metrics.py"), "--check"]
    env, log_path = _stand_in_lean(tmp_path)
    proc = subprocess.run(
        script, env=env, capture_output=True, text=True, check=False, timeout=TOOL_TIMEOUT_S
    )
    assert proc.returncode != 0, "the stand-in prints no axiom report"
    assert log_path.read_text(encoding="utf-8").splitlines() == [
        "lake build --wfail Platonic.Certificates.AdaptiveFirewallCert",
        "lake build --wfail Platonic.Certificates.CrossModelSoundnessCert",
        "lake build --wfail Platonic.Certificates.Frontier72BSoundnessCert",
        "lake build --wfail",
        "lake env lean -DwarningAsError=true tools/AxiomReport.lean",
    ]
    no_lean = subprocess.run(
        script,
        env=_environment_without_lean(tmp_path),
        capture_output=True,
        text=True,
        check=False,
        timeout=TOOL_TIMEOUT_S,
    )
    assert no_lean.returncode == 0, no_lean.stdout + no_lean.stderr
    assert "not with Lean" in no_lean.stderr


def test_ci_workflow_concurrency_timeouts_fetch_depth_and_push_filter() -> None:
    """CI workflow: a group per pull request or pushed commit, timeouts, full-depth checkouts, pinned inputs."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_txt = ci_path.read_text(encoding="utf-8")
    assert "concurrency:" in ci_txt
    # Superseded pull-request runs are cancelled. A push has its own group: in a shared one GitHub
    # keeps a single waiting run and drops the others.
    assert "${{ github.event.pull_request.number || github.sha }}" in ci_txt
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in ci_txt
    assert ci_txt.count("timeout-minutes:") >= 2
    assert ci_txt.count("fetch-depth: 0") >= 2
    assert ci_txt.count("persist-credentials: false") >= 2
    assert "feat/**" not in ci_txt
    # Every action is pinned to a full commit id, and no job runs on a moving image label.
    uses = [ln.split("uses:", 1)[1].split("#", 1)[0].strip() for ln in ci_txt.splitlines() if "uses:" in ln]
    assert uses, "workflow uses no actions"
    for ref in uses:
        name, _, rev = ref.partition("@")
        assert name and len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), ref
    assert "ubuntu-latest" not in ci_txt
    # The elan installer is a release asset checked against a recorded digest, not a script from a branch.
    assert "sha256sum --check" in ci_txt
    assert "elan-init.sh" not in ci_txt
    # `uv sync` must not re-resolve silently when the lock file is stale.
    assert "uv sync --locked" in ci_txt
    # Every job that compiles the Rust crate prints the compiler version as a command of its
    # own, the Rust job first of all. There is no clippy gate, and the strict timing bound of
    # the runtime tests is not switched on for shared runners. A job's key line may end in a
    # comment; without that allowance such a job would be read as part of the job before it.
    job_parts = re.split(r"(?m)^  ([A-Za-z0-9_-]+):[ \t]*(?:#.*)?$", ci_txt.split("\njobs:\n", 1)[1])
    jobs = dict(zip(job_parts[1::2], job_parts[2::2]))
    rust_jobs = sorted(
        name for name, body in jobs.items() if "cargo " in body or "scripts/build_fastcert.py" in body
    )
    assert "rust-and-python" in rust_jobs, (sorted(jobs), rust_jobs)
    for name in rust_jobs:
        assert "rustc --version" in [ln.strip() for ln in jobs[name].splitlines()], name
    assert "clippy" not in ci_txt
    assert "PLATONIC_STRICT_TIMING" not in ci_txt

    # One step runs the proof check and the provenance gates in an export of the commit that has
    # no `.git`, where only the committed proof files can settle the commit bindings.
    step_name = "- name: Run pin gates in an export without git history"
    assert ci_txt.count(step_name) == 1
    export_step = ci_txt.split(step_name, 1)[1].split("\n      - name:", 1)[0]
    export_lines = [ln.strip() for ln in export_step.splitlines() if ln.strip()]
    assert export_lines == [
        "run: |",
        "set -o pipefail",
        'mkdir -p "$RUNNER_TEMP/export"',
        'git archive HEAD | tar -x -C "$RUNNER_TEMP/export"',
        'cd "$RUNNER_TEMP/export"',
        "python3 -I -B tools/provenance_proof.py --check",
        "python3 -I -B tools/check_paper_pins.py --self-test --check",
        "python3 -I -B tools/check_report_pins.py --self-test --check",
        "python3 -I -B tools/refresh_v2_manifest.py --check",
    ], export_lines
    # It comes after the same gates have run in the checkout, and before pytest.
    assert ci_txt.index("tools/check_report_pins.py --self-test --check") < ci_txt.index(step_name)
    assert ci_txt.index(step_name) < ci_txt.index("- name: Full pytest suite (gate 12)")
    # The audit compares the proof files with the original history, which a runner of the
    # published repository does not have.
    assert "--audit" not in ci_txt

