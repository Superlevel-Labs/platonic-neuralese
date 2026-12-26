#!/usr/bin/env python3
"""Interrupted calls, ended programs, threads and keyring lists in the Python receipt clients."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import shlex
import signal
import sys
import threading
import time
from typing import Any

import pytest

from platonic import receipt_codec
from platonic.receipt_codec import (
    KeyringStreamReceiptVerifier,
    StreamReceiptVerifier,
    verify_receipt_keyring_cli,
    verify_receipt_keyring_python,
)
from platonic.sdk import DualShiftFirewallGate, PcrV2KeyringStreamVerifier, PcrV2Signer

IDENTITY = [[1, 0], [0, 1]]
GATE = DualShiftFirewallGate(
    Q=[[1, 0], [0, 1], [0, 0], [0, 0]],
    W=IDENTITY,
    W_span=IDENTITY,
    mu_span=[40, 0],
    h=[1, 0],
    g=[1, 0],
    tau=10,
    s=1,
    s_mah=1,
    s_span=1,
    q=5,
    eps_mah_sq=25,
    eps_iso_sq=25,
    eps_null_sq=100,
    eps_span_sq=10_000,
)
WEIGHTS = GATE.export_weights_pcrw()
SIGNER = PcrV2Signer(WEIGHTS, bytes(range(32)))
RECEIPT = SIGNER.sign_single_slot([40, 3, 1, 0], epoch_id=5)
WRONG_DIGEST = "ab" * 32

# Reads one frame before each answer that it gives, and then crashes.
CRASHING_PROGRAM = """
import struct, sys
for answer in {answers!r}:
    size, = struct.unpack("<I", sys.stdin.buffer.read(4))
    sys.stdin.buffer.read(size)
    sys.stdout.buffer.write(answer)
    sys.stdout.buffer.flush()
sys.stderr.write("disk full")
sys.exit(101)
"""


def _close_returns(verifier: StreamReceiptVerifier) -> bool:
    """Call `close()` in a thread of its own, so that a relapse fails and does not hang."""
    closer = threading.Thread(target=verifier.close, daemon=True)
    closer.start()
    closer.join(4)
    return not closer.is_alive()


def test_an_interrupted_batch_raises_at_once_and_the_verifier_can_be_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After an interruption nobody reads the missing answers, so the program has to be ended.

    Otherwise it waits for a reader, the thread that writes the frames waits for it, and `close()` waits
    for that thread.
    """

    def stop(*_: object) -> None:
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, stop)
    verifier = StreamReceiptVerifier(WEIGHTS, pubkey=SIGNER.pubkey)
    program = verifier._proc
    assert program is not None
    try:
        assert verifier.verify_frame(RECEIPT)["verified"] is True
        read_verdict = verifier._read_verdict
        read = 0

        def set_the_alarm_and_read(*args: Any) -> Any:
            nonlocal read
            read += 1
            if read == 1:  # Only the first answer sets it. The frames are on their way by then.
                signal.setitimer(signal.ITIMER_REAL, 0.05)
            return read_verdict(*args)

        monkeypatch.setattr(verifier, "_read_verdict", set_the_alarm_and_read)
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            verifier.verify_frames([RECEIPT] * 20_000)
        late = time.monotonic() - start
        with pytest.raises(RuntimeError, match="ERR_STREAM_DESYNCHRONIZED"):
            verifier.verify_frame(RECEIPT)
        assert _close_returns(verifier)
        assert late < 4, f"the exception came after {late:.1f} s"
        assert read < 20_000, "the whole batch was read before the exception came"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        program.kill()


@pytest.mark.parametrize("already_running", [False, True])
def test_an_interruption_while_the_writing_thread_starts_ends_the_program(
    already_running: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Thread.start` waits for the new thread, so the exception can arrive before or after it runs."""
    start = threading.Thread.start

    def start_and_interrupt(thread: threading.Thread) -> None:
        if already_running:
            start(thread)
        raise KeyboardInterrupt

    verifier = StreamReceiptVerifier(WEIGHTS, pubkey=SIGNER.pubkey)
    program = verifier._proc
    assert program is not None
    try:
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(threading.Thread, "start", start_and_interrupt)
            verifier.verify_frames([RECEIPT] * 20_000)
        assert _close_returns(verifier)
    finally:
        program.kill()


@pytest.mark.parametrize("last_answer", [b"", b'{"verified": tr'])
def test_every_call_after_a_crash_says_why_the_program_ended(
    last_answer: bytes, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reason is its error output, not the error of the last refused frame. It may stop in mid-answer."""
    answers = [b'{"verified": false, "error": "ERR_PCR2_STALE_EPOCH"}\n', last_answer]
    code = CRASHING_PROGRAM.format(answers=answers)
    program = tmp_path / "platonic-verify"
    program.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -c {shlex.quote(code)}\n", encoding="utf-8"
    )
    program.chmod(0o755)
    monkeypatch.setattr(receipt_codec, "ensure_platonic_verify_cli", lambda: program)
    with StreamReceiptVerifier(WEIGHTS, pubkey=SIGNER.pubkey) as verifier:
        assert verifier.verify_frame(RECEIPT)["error"] == "ERR_PCR2_STALE_EPOCH"
        for _ in range(3):
            with pytest.raises(RuntimeError, match=r"ERR_STREAM_DAEMON_EXITED \(rc=101\): disk full"):
                verifier.verify_frame(RECEIPT)


def test_a_program_ended_from_outside_is_not_explained_by_the_last_refused_frame() -> None:
    tampered = bytearray(RECEIPT)
    tampered[177] ^= 2
    with StreamReceiptVerifier(WEIGHTS, pubkey=SIGNER.pubkey) as verifier:
        assert verifier.verify_frame(bytes(tampered))["error"] == "ERR_PCR2_SHA256_MISMATCH"
        assert verifier._proc is not None
        verifier._proc.kill()
        verifier._proc.wait()
        with pytest.raises(RuntimeError, match=r"ERR_STREAM_DAEMON_EXITED \(rc=-9\): no error output"):
            verifier.verify_frame(RECEIPT)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        (
            {"weights_pcrw_path": "PATH", "allowed_weights_sha256": [WRONG_DIGEST]},
            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
        ),
        ({"weights_pcrw_paths": ["PATH"], "weights_sha256": WRONG_DIGEST}, "ERR_KEYRING_INVALID_WEIGHTS_SPEC"),
        (
            {"weights_pcrw": WEIGHTS, "allowed_weights_sha256": [WRONG_DIGEST]},
            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
        ),
        ({"weights_pcrw_list": [WEIGHTS], "weights_sha256": WRONG_DIGEST}, "ERR_KEYRING_INVALID_WEIGHTS_SPEC"),
        ({"weights_pcrw_path": "PATH", "weight_sha256": WRONG_DIGEST}, "ERR_KEYRING_UNKNOWN_FIELD"),
        ({"weights_pcrw_path": "PATH", "weights_pcrw": WEIGHTS}, "ERR_KEYRING_INVALID_WEIGHTS_SPEC"),
    ],
)
def test_a_list_of_spokes_loses_no_digest_and_no_field(fields: dict[str, Any], error: str, tmp_path: Path) -> None:
    """A keyring given as a list is written to a file for the Rust program; nothing may be dropped on the way."""
    weights_file = tmp_path / "w.pcrw"
    weights_file.write_bytes(WEIGHTS)

    def fill(value: Any) -> Any:
        if isinstance(value, list):
            return [fill(v) for v in value]
        return str(weights_file) if value == "PATH" else value

    spoke = {"spoke_id": "a", "pubkey": SIGNER.pubkey_hex, **{name: fill(v) for name, v in fields.items()}}

    def stream(client: Callable[..., Any]) -> dict[str, Any]:
        with client([spoke]) as verifier:
            verdict: dict[str, Any] = verifier.verify_frame(RECEIPT)
            return verdict

    routes: dict[str, Callable[[], dict[str, Any]]] = {
        "Python": lambda: verify_receipt_keyring_python([spoke], RECEIPT),
        "one-shot program": lambda: verify_receipt_keyring_cli([spoke], RECEIPT),
        "stream": lambda: stream(KeyringStreamReceiptVerifier),
        "SDK stream": lambda: stream(PcrV2KeyringStreamVerifier),
    }
    for route, verify in routes.items():
        try:
            verdict = verify()
        except ValueError as exc:
            assert error in str(exc), route
        else:
            assert (verdict["verified"], verdict.get("error")) == (False, error), route


def test_two_threads_cannot_use_one_epoch_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """The barrier lets both threads pass the first comparison before either of them records the epoch."""

    class LockedState(dict[str, int]):
        def __setitem__(self, spoke_id: str, epoch: int) -> None:
            assert receipt_codec._EPOCH_STATE_LOCK.locked()
            super().__setitem__(spoke_id, epoch)

    keyring = [{"spoke_id": "a", "pubkey": SIGNER.pubkey_hex, "weights_pcrw": WEIGHTS}]
    replay = receipt_codec._replay_head_checked_i128
    barrier = threading.Barrier(2)
    state = LockedState()

    def slow_replay(*args: Any) -> Any:
        result = replay(*args)
        barrier.wait(10)
        return result

    monkeypatch.setattr(receipt_codec, "_replay_head_checked_i128", slow_replay)
    answers: list[dict[str, Any]] = []

    def verify() -> None:
        answers.append(
            verify_receipt_keyring_python(keyring, RECEIPT, monotonic_epochs=True, epoch_state=state)
        )

    threads = [threading.Thread(target=verify) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(a.get("error", "accepted") for a in answers) == ["ERR_PCR2_STALE_EPOCH", "accepted"]
    assert state == {"a": 6}


@pytest.mark.parametrize("spoke_id", ['"\\ud800"', '"\\ude00\\ud83d"', '"a",'])
def test_both_keyring_readers_refuse_the_same_malformed_text(spoke_id: str, tmp_path: Path) -> None:
    """Half of a surrogate pair is not text, and a trailing comma is not JSON."""
    (tmp_path / "w.pcrw").write_bytes(WEIGHTS)
    keyring = tmp_path / "keyring.json"
    keyring.write_text(
        '{"schema_version":"platonic_keyring_v1","spokes":[{"spoke_id":%s,"pubkey":"%s","weights_pcrw_path":"w.pcrw"}]}'
        % (spoke_id, SIGNER.pubkey_hex),
        encoding="utf-8",
    )
    for verify in (verify_receipt_keyring_python, verify_receipt_keyring_cli):
        assert verify(keyring, RECEIPT).get("error") == "ERR_KEYRING_INVALID_JSON"
