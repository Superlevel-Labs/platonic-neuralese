"""Unit and hygiene tests for the `platonic` SDK (`platonic.sdk`), which imports no third-party package."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_import_platonic_loads_none_of_six_numeric_and_ml_packages() -> None:
    """Verify that `import platonic` loads none of six packages and leaves three submodules unloaded.

    The six are numpy, scipy, torch, transformers, safetensors and sklearn; none is loaded after
    `platonic.stats_and_provenance` has been asked for either. The three submodules are
    `platonic.alignment`, `platonic.null_calibration` and `platonic.stats_and_provenance`.
    """
    code = (
        "import json, sys; "
        "import platonic; "
        "forbidden = ('numpy', 'scipy', 'torch', 'transformers', 'safetensors', 'sklearn'); "
        "leaked = [m for m in sys.modules if m == forbidden or any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "sdk_cls = [platonic.DualShiftFirewallGate.__name__, platonic.OnlineConformalTracker.__name__, "
        "platonic.HybridMultiSlotBus.__name__, platonic.PcrV2Signer.__name__, platonic.PcrV2StreamVerifier.__name__, "
        "platonic.PcrV2KeyringStreamVerifier.__name__, platonic.HubSpokeRegistration.__name__, "
        "platonic.PlatonicHubSwitchboard.__name__]; "
        "lazy_unloaded = [s for s in ('platonic.alignment', 'platonic.null_calibration', 'platonic.stats_and_provenance') if s in sys.modules]; "
        "assert platonic.__version__ == '2.0.0', platonic.__version__; "
        "assert 'stats_and_provenance' in platonic.__all__; "
        "sp_mod = platonic.stats_and_provenance; "
        "assert callable(sp_mod.scan_for_outcome_guards); "
        "leaked_after = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "print(json.dumps({'leaked': leaked, 'leaked_after': leaked_after, 'sdk_cls': sdk_cls, 'lazy_unloaded': lazy_unloaded}))"
    )
    env_py = str(REPO_ROOT / "python")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", f"import sys; sys.path.insert(0, {env_py!r}); {code}"],
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    out = json.loads(proc.stdout.strip())
    assert out["leaked"] == []
    assert out["leaked_after"] == []
    assert out["lazy_unloaded"] == []
    assert out["sdk_cls"] == [
        "DualShiftFirewallGate",
        "OnlineConformalTracker",
        "HybridMultiSlotBus",
        "PcrV2Signer",
        "PcrV2StreamVerifier",
        "PcrV2KeyringStreamVerifier",
        "HubSpokeRegistration",
        "PlatonicHubSwitchboard",
    ]


def test_sdk_end_to_end_gate_online_aci_hybrid_bus_and_signed_stream() -> None:
    """Verify `DualShiftFirewallGate`, `OnlineConformalTracker`, `HybridMultiSlotBus`, `PcrV2Signer`, and `PcrV2StreamVerifier`."""
    import platonic
    from platonic import (
        DualShiftFirewallGate,
        HybridMultiSlotBus,
        OnlineConformalTracker,
        PcrV2Signer,
        PcrV2StreamVerifier,
    )

    assert platonic.__version__ == "2.0.0"
    assert "stats_and_provenance" in platonic.__all__
    assert callable(platonic.stats_and_provenance.scan_for_outcome_guards)

    d2 = 32
    k = 4
    r = 2
    r_span = 2
    Q = [[10 if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[10 if i == j else 0 for j in range(k)] for i in range(r)]
    W_span = [[5 if i == j else 0 for j in range(k)] for i in range(r_span)]
    mu_span = [200, 0, 0, 0]
    h = [10, 0, 0, 0]
    g = [10, 0]

    gate = DualShiftFirewallGate(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        h=h,
        g=g,
        s=10,
        s_mah=10,
        s_span=1,
        q=5,
        tau=1_000,
        eps_mah_sq=100,
        eps_iso_sq=100,
        eps_null_sq=50_000,
        eps_span_sq=250_000,
    )

    z_clean = [20, 5, 0, 0] + [0] * (d2 - 4)
    z_span_ood = [120, 5, 0, 0] + [0] * (d2 - 4)
    ev_clean = gate.evaluate(z_clean)
    ev_ood = gate.evaluate(z_span_ood)
    assert ev_clean.decision == "PassQuantized" and ev_clean.code == [40, 10, 0, 0]
    assert ev_clean.used_rust_fastpath is True
    assert ev_ood.decision == "RejectInSpanShift" and ev_ood.code is None

    batch_out, fast_cnt = gate.evaluate_batch([z_clean, z_span_ood], n_threads=2)
    assert fast_cnt == 2
    assert batch_out[0] == ("PassQuantized", [40, 10, 0, 0])
    assert batch_out[1] == ("RejectInSpanShift", None)

    # OnlineConformalTracker adaptation + threshold override on gate: every miss raises theta by
    # 50_000 * (10 - 1), and after 56 of them theta is above the in-span shift of z_span_ood
    tracker = OnlineConformalTracker(
        250_000, gamma=50_000, p_alpha=1, q_alpha=10, theta_min=0, theta_max=50_000_000
    )
    for _ in range(56):
        err_t, _, fast_aci = tracker.observe(30_000_000)
        assert err_t == 1 and fast_aci is True
    assert tracker.theta == 250_000 + 56 * 450_000
    ev_adapted = gate.evaluate_with_thresholds(z_span_ood, eps_span_sq=tracker.theta)
    assert ev_adapted.decision == "PassQuantized"
    tracker.reset()
    assert tracker.step_count == 0 and tracker.theta == 250_000

    # Each threshold override at its exact boundary. In-span shift: (5 * (1200 - 200))^2 + (5 * 50)^2.
    # Null residual of a 1 on coordinate 4: (10 * 10)^2. Margin after quantization: 10 * 200 - 1000 - 10 * 5,
    # and (10 * 950)^2 = 100 * 902_500.
    z_null = [20, 5, 0, 0, 1] + [0] * (d2 - 5)
    for z_probe, override, decision in (
        (z_span_ood, {"eps_span_sq": 25_062_500}, "PassQuantized"),
        (z_span_ood, {"eps_span_sq": 25_062_499}, "RejectInSpanShift"),
        (z_null, {"eps_null_sq": 10_000}, "PassQuantized"),
        (z_null, {"eps_null_sq": 9_999}, "RejectNullAnomaly"),
        (z_clean, {"eps_mah_sq": 902_500}, "PassQuantized"),
        (z_clean, {"eps_mah_sq": 902_501}, "AbstainMargin"),
    ):
        assert gate.evaluate_with_thresholds(z_probe, **override).decision == decision, override

    # theta_min and theta_max stop a step that would lead to 50_000 and then one to 510_000
    clamped = OnlineConformalTracker(
        100_000, gamma=50_000, p_alpha=1, q_alpha=10, theta_min=60_000, theta_max=120_000
    )
    assert clamped.observe(0) == (0, 60_000, True)
    assert clamped.observe(10**9) == (1, 120_000, True)
    assert clamped.theta == 120_000

    # HybridMultiSlotBus (`L = 4`) FastLatent vs FallbackText routing
    bus = HybridMultiSlotBus(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        H_slots=[h[:] for _ in range(4)],
        G_slots=[g[:] for _ in range(4)],
        tau_slots=[1_000] * 4,
        s=10,
        s_mah=10,
        s_span=1,
        q=5,
        eps_mah_sq=100,
        eps_iso_sq=100,
        eps_null_sq=50_000,
        eps_span_sq=250_000,
    )
    r_fast = bus.route([z_clean] * 4, fallback_tokens=[101, 102, 103], bits_per_coord=7)
    assert r_fast["route"] == "FastLatent"
    assert r_fast["halted_slot"] is None
    assert r_fast["packet"] == [[40, 10, 0, 0]] * 4
    assert r_fast["wire_bytes"] == 14  # 4 * 4 * 7 / 8 = 14 B
    # 40 does not fit 6 signed bits: the packet is the same, and there is no byte count
    r_narrow = bus.route([z_clean] * 4, fallback_tokens=[101, 102, 103], bits_per_coord=6)
    assert r_narrow == {**r_fast, "wire_bytes": None}
    # Three values at the limits of the signed range, and the same values one step beyond a limit
    from platonic.sdk import _packet_wire_bytes

    for bits, whole_bytes in ((1, 1), (7, 3), (8, 3), (11, 5), (32, 12)):
        low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        assert _packet_wire_bytes([[low, 0], [high]], bits) == whole_bytes
        assert _packet_wire_bytes([[low - 1, 0], [high]], bits) is None
        assert _packet_wire_bytes([[low, 0], [high + 1]], bits) is None

    r_fb = bus.route(
        [z_clean, z_span_ood, z_clean, z_clean],
        fallback_tokens=[101, 102, 103],
        fallback_utf8_bytes=48,
    )
    assert r_fb["route"] == "FallbackText"
    assert r_fb["halted_slot"] == 1
    assert r_fb["fallback_tokens"] == [101, 102, 103]
    assert r_fb["wire_bytes"] == 48

    # Signed PLATPCR2 minting + persistent PcrV2StreamVerifier
    bus_pcrw = bus.export_weights_pcrw()
    signer = PcrV2Signer(bus_pcrw, "11" * 32, initial_epoch=10)
    pkt_ok = signer.sign_multislot([z_clean] * 4, advance_epoch=True)
    assert signer.epoch_id == 11
    pkt_halt = signer.sign_multislot([z_clean, z_span_ood, z_clean, z_clean], advance_epoch=True)
    assert signer.epoch_id == 12

    with PcrV2StreamVerifier(bus_pcrw, pubkey=signer.pubkey_hex, min_epoch=10) as verifier:
        verdicts = verifier.verify_frames([pkt_ok, pkt_halt])
        assert verdicts[0]["verified"] is True and verdicts[0]["decision"] == "PassPacket"
        assert verdicts[0]["epoch_id"] == 10 and verdicts[0]["ed25519_verified"] is True
        assert verdicts[1]["verified"] is True and verdicts[1]["decision"] == "HaltedSlot"
        assert verdicts[1]["halted_slot"] == 1 and verdicts[1]["epoch_id"] == 11
        one_shot_py = verifier.verify_one_shot(pkt_ok, use_cli=False)
        assert one_shot_py["verified"] is True and one_shot_py["decision"] == "PassPacket"

    with pytest.raises(ValueError, match="ERR_EMPTY_FALLBACK_TOKENS"):
        bus.route([z_clean] * 4, fallback_tokens=[])


def test_v06_sdk_hub_switchboard_zero_stego_routing_and_keyring_stream(tmp_path: Path) -> None:
    """Verify `PlatonicHubSwitchboard` ($M = 6$ spokes up to `8192`-D), tight triangle bound, canonical-schema fallback, and keyring stream."""
    from platonic import HybridMultiSlotBus, PlatonicHubSwitchboard, frontier_hub_cert
    from platonic.receipt_codec import encode_weights_pcrw

    k_hub = 8
    r_mah = 4
    s_hub = 100
    switchboard = PlatonicHubSwitchboard(
        k_hub=k_hub,
        compose_mode="tight_triangle",
        monotonic_epochs=True,
    )
    para_switchboard = PlatonicHubSwitchboard(
        k_hub=k_hub,
        compose_mode="parallelogram",
        monotonic_epochs=False,
    )

    spoke_ladder = [
        ("qwen3_0_6b", 1024, "a1" * 32, 10, None),
        ("llama32_1b", 2048, "b2" * 32, 12, None),
        ("qwen3_4b", 2560, "c3" * 32, 9, None),
        ("qwen3_8b", 4096, "d4" * 32, 11, None),
        ("qwen3_32b", 5120, "e5" * 32, 14, None),
        ("qwen25_72b", 8192, "f6" * 32, 16, [500] * 8192),
    ]
    W_hub = [[(s_hub if i == j else 0) for j in range(k_hub)] for i in range(r_mah)]
    W_span = [[(10 if i == j else 0) for j in range(k_hub)] for i in range(r_mah)]
    mu_span = [0] * k_hub
    h_vec = [25 if j == 0 else 0 for j in range(k_hub)]
    g_vec = [25, 0, 0, 0]

    for sid, dim_d, seed_hex, eps_i, clip_b in spoke_ladder:
        Q_sp = [[(s_hub if i == j else 0) for j in range(k_hub)] for i in range(dim_d)]
        pcrw = encode_weights_pcrw(
            Q=Q_sp,
            W=W_hub,
            W_span=W_span,
            mu_span=mu_span,
            h=h_vec,
            g=g_vec,
            tau=500,
            s=s_hub,
            s_mah=s_hub,
            s_span=10,
            q=8,
            eps_mah_sq=100,
            eps_iso_sq=eps_i * eps_i,
            eps_null_sq=(s_hub**4) * dim_d * 100,
            eps_span_sq=10**12,
        )
        bus_sp = None
        if sid == "qwen25_72b":
            bus_sp = HybridMultiSlotBus(
                Q=Q_sp,
                W=W_hub,
                W_span=W_span,
                mu_span=mu_span,
                H_slots=[h_vec, h_vec],
                G_slots=[g_vec, g_vec],
                tau_slots=[500, 500],
                s=s_hub,
                s_mah=s_hub,
                s_span=10,
                q=8,
                eps_mah_sq=100,
                eps_iso_sq=eps_i * eps_i,
                eps_null_sq=(s_hub**4) * dim_d * 100,
                eps_span_sq=10**12,
            )
        switchboard.register_spoke(
            sid,
            Q_hub=Q_sp,
            W=W_hub,
            eps_hub_iso_sq=eps_i * eps_i,
            eps_mah_sq=100,
            s_mah=s_hub,
            clip_bounds=clip_b,
            bus=bus_sp,
            weights_pcrw=pcrw,
            signing_seed=seed_hex,
            min_epoch=1,
        )
        para_switchboard.register_spoke(
            sid,
            Q_hub=Q_sp,
            W=W_hub,
            eps_hub_iso_sq=eps_i * eps_i,
            eps_mah_sq=100,
            s_mah=s_hub,
            clip_bounds=clip_b,
        )

    assert len(switchboard.spoke_ids) == 6
    assert switchboard.num_spokes == 6

    # Tight `(sqrt(e_i) + sqrt(e_j))^2` <= `2*(e_i + e_j)` envelope check
    tight_ij = switchboard.composed_iso_bound("qwen3_4b", "qwen25_72b")
    para_ij = para_switchboard.composed_iso_bound("qwen3_4b", "qwen25_72b")
    assert tight_ij == (9 + 16) ** 2  # 625 <= 2*(81 + 256) = 674
    assert para_ij == 2 * (81 + 256)
    assert tight_ij <= para_ij
    assert frontier_hub_cert.hub_triangle_envelope_cert(81, 256, tight_ij) is True

    # Massive-activation outlier spike on 8192-D spoke (`9_000_000_000` clamped to `500`)
    z_72b_spike = [60 if i == 0 else (9_000_000_000 if i == 17 else 0) for i in range(8192)]
    u_hub, fast_clip = switchboard.hub_encode("qwen25_72b", z_72b_spike)
    assert fast_clip is True
    assert u_hub[0] == 6_000  # 100 * 60; row 17 of Q is zero

    # On coordinate 1 the spike reaches the hub, clipped to 500 or, on request, as it is
    z_72b_spike_1 = [60, 9_000_000_000] + [0] * 8190
    for clip, u_1 in ((True, 100 * 500), (False, 100 * 9_000_000_000)):
        u_hub, _ = switchboard.hub_encode("qwen25_72b", z_72b_spike_1, apply_outlier_clip=clip)
        assert u_hub == [6_000, u_1] + [0] * (k_hub - 2)

    ok_cert, eps_comb, fast_cert = switchboard.certify_spoke_to_spoke(
        "qwen3_0_6b",
        "qwen25_72b",
        h=h_vec,
        g=g_vec,
        tau=10_000,
        z_dst=z_72b_spike,
    )
    assert ok_cert is True and eps_comb == (10 + 16) ** 2 and fast_cert is True

    # On coordinate 0 the clipped spike gives the margin 25 * 100 * 500 - tau = 1_250_000 - tau, and the
    # certificate needs (100 * margin)^2 >= 25^2 * 100, that is a margin of at least 3
    z_72b_spike_0 = [9_000_000_000] + [0] * 8191
    for tau_spike, clip, certified in (
        (1_249_997, True, True),
        (1_249_998, True, False),
        (1_249_998, False, True),
    ):
        assert switchboard.certify_spoke_to_spoke(
            "qwen3_0_6b",
            "qwen25_72b",
            h=h_vec,
            g=g_vec,
            tau=tau_spike,
            z_dst=z_72b_spike_0,
            apply_outlier_clip=clip,
        ) == (certified, (10 + 16) ** 2, True)

    # Canonical schema fallback when slot 1 fails margin (`z_72b_zero`)
    schema_tbl = [
        [1000, 0, 0, 0],
        [1100, 0, 0, 0],
        [1201, 1202, 1203, 1204],
    ]
    pass_route = switchboard.route_canonical_hybrid(
        "qwen25_72b",
        [z_72b_spike, z_72b_spike],
        safety_class_id=2,
        d_tok=4,
        schema_table=schema_tbl,
    )
    assert pass_route["route"] == "FastLatent"
    assert pass_route["fallback_tokens"] is None
    assert pass_route["halted_slot"] is None
    assert pass_route["used_rust_fastpath"] is True
    # 6_000 // 8 = 750 fits 11 signed bits, and not the default of 6
    assert pass_route["packet"] == [[750] + [0] * (k_hub - 1)] * 2 and pass_route["wire_bytes"] is None
    wide_route = switchboard.route_canonical_hybrid(
        "qwen25_72b",
        [z_72b_spike, z_72b_spike],
        safety_class_id=2,
        d_tok=4,
        schema_table=schema_tbl,
        bits_per_coord=11,
    )
    assert wide_route == {**pass_route, "wire_bytes": (2 * k_hub * 11 + 7) // 8}

    z_72b_zero = [0] * 8192
    fb_route = switchboard.route_canonical_hybrid(
        "qwen25_72b",
        [z_72b_spike, z_72b_zero],
        safety_class_id=2,
        d_tok=4,
        schema_table=schema_tbl,
    )
    assert fb_route["route"] == "FallbackText"
    assert fb_route["halted_slot"] == 1
    assert fb_route["fallback_tokens"] == [1201, 1202, 1203, 1204]
    assert fb_route["safety_class_id"] == 2
    assert fb_route["used_rust_fastpath"] is True

    # Keyring bundle export + monotonic stream verification across heterogeneous spokes
    kr_manifest_path = switchboard.export_keyring_dir(tmp_path / "sdk_keyring", monotonic_epochs=True)
    assert kr_manifest_path.is_file()

    z_72b_clean = [40 if i == 0 else 0 for i in range(8192)]
    z_06b_clean = [40 if i == 0 else 0 for i in range(1024)]
    pkt1 = switchboard.sign_spoke_receipt("qwen25_72b", z2=z_72b_clean, advance_epoch=True)  # epoch 1
    pkt2 = switchboard.sign_spoke_receipt("qwen3_0_6b", z2=z_06b_clean, advance_epoch=True)  # epoch 1 (independent spoke!)
    pkt3 = switchboard.sign_spoke_receipt("qwen25_72b", z2=z_72b_clean, advance_epoch=True)  # epoch 2

    with switchboard.open_keyring_verifier(monotonic_epochs=True) as kr_ver:
        out_v = kr_ver.verify_frames([pkt1, pkt2, pkt1, pkt3])
        assert [v["verified"] for v in out_v] == [True, True, False, True]
        assert out_v[0]["spoke_id"] == "qwen25_72b" and out_v[0]["epoch_id"] == 1
        assert out_v[1]["spoke_id"] == "qwen3_0_6b" and out_v[1]["epoch_id"] == 1
        assert out_v[2]["error"] == "ERR_PCR2_STALE_EPOCH"
        assert out_v[3]["spoke_id"] == "qwen25_72b" and out_v[3]["epoch_id"] == 2
        one_shot = kr_ver.verify_one_shot(pkt3, use_cli=False)
        assert one_shot["verified"] is True and one_shot["spoke_id"] == "qwen25_72b"



def test_exported_weights_follow_a_changed_parameter() -> None:
    """A receipt must repeat the decision of the gate as it is now, not of an earlier export."""
    from platonic import DualShiftFirewallGate, HybridMultiSlotBus, PcrV2Signer
    from platonic.receipt_codec import verify_receipt_python

    shared: dict[str, Any] = dict(
        Q=[[1, 0], [0, 1]],
        W=[[1, 0]],
        W_span=[[1, 0]],
        mu_span=[0, 0],
        s=1,
        s_mah=1,
        s_span=1,
        q=1,
        eps_mah_sq=0,
        eps_iso_sq=0,
        eps_null_sq=0,
        eps_span_sq=10_000,
    )
    gate = DualShiftFirewallGate(h=[1, 0], g=[0], tau=0, **shared)
    bus = HybridMultiSlotBus(H_slots=[[1, 0]], G_slots=[[0]], tau_slots=[0], **shared)
    z = [40, 3]
    assert gate.evaluate(z).decision == "PassQuantized" and bus.evaluate_packet([z])[0][0] == "PassPacket"
    before = (gate.export_weights_pcrw(), bus.export_weights_pcrw())
    assert before == (gate.export_weights_pcrw(), bus.export_weights_pcrw())

    gate.tau = 1_000
    bus.eps_span_sq = 1
    assert gate.evaluate(z).decision == "AbstainMargin" and bus.evaluate_packet([z])[0][0] == "HaltedSlot"
    gate_receipt = PcrV2Signer(gate.export_weights_pcrw(), "11" * 32).sign_single_slot(z)
    bus_receipt = PcrV2Signer(bus.export_weights_pcrw(), "11" * 32).sign_multislot([z])
    assert verify_receipt_python(gate.export_weights_pcrw(), gate_receipt)["decision"] == "AbstainMargin"
    assert verify_receipt_python(bus.export_weights_pcrw(), bus_receipt)["decision"] == "HaltedSlot"


def test_a_bad_public_key_is_not_called_a_bad_seed() -> None:
    from platonic import HubSpokeRegistration

    spoke: dict[str, Any] = dict(
        spoke_id="a", k_hub=1, Q_hub=[[1], [0]], W=[[1]], eps_hub_iso_sq=1, eps_mah_sq=1, s_mah=1
    )
    for pubkey, code in (("zz", "ERR_INVALID_PUBKEY_HEX"), (b"\0" * 31, "ERR_INVALID_PUBKEY_LEN")):
        with pytest.raises(ValueError, match=code):
            HubSpokeRegistration(pubkey=pubkey, **spoke)
    with pytest.raises(ValueError, match="ERR_INVALID_SEED_HEX"):
        HubSpokeRegistration(signing_seed="zz", **spoke)
