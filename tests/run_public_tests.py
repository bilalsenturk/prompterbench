#!/usr/bin/env python3
"""Standalone public verification test runner for PrompterBench Verification Core.

Verifies ONLY the public mathematical & cryptographic verification modules:
  - 3-competitor optical tracker ceiling (`test_optical_trackers_ceiling.py`)
  - Clock synchronization & 0-1000 scorer invariants (`test_clock_and_scorer.py`)
  - Deterministic block-bootstrap 95% CI & trajectory smoothness (`statistics.py`)
  - Ed25519 signature & SHA-256 Merkle tamper detection (`provenance.py`)
  - Motion psychophysics & Stage-v3 acoustic/symbol dataset generation
  - Frozen-screen anti-gaming invariant
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompterbench.dataset_builder import build_public_dataset  # noqa: E402
from prompterbench.inspector import TelemetrySummary  # noqa: E402
from prompterbench.optical_tracker import LocusPoint  # noqa: E402
from prompterbench.provenance import (  # noqa: E402
    compute_merkle_root,
    compute_receipt_sha256,
    generate_ed25519_keypair,
    sign_receipt_ed25519,
    verify_receipt_file,
)
from prompterbench.psychophysics import (  # noqa: E402
    aggregate_psychophysics,
    analyze_run_psychophysics,
    downsample_trajectory_for_compare,
)
from prompterbench.scorer import WordTruth, score_scenario  # noqa: E402
from prompterbench.sensitivity import (  # noqa: E402
    compute_tolerance_band_ablation,
    compute_weight_sensitivity_dirichlet,
)
from prompterbench.stage_acoustics import build_stage_v3_dataset  # noqa: E402
from prompterbench.statistics import audit_trajectory_smoothness, bootstrap_ci95  # noqa: E402
from tests.test_clock_and_scorer import (  # noqa: E402
    test_clock_sync_recovers_known_offset,
    test_scorer_separates_good_tracker_from_fixed_speed_and_keeps_failures_in_denominator,
)
from tests.test_optical_trackers_ceiling import test_three_competitor_optical_trackers_ceiling  # noqa: E402


def test_public_bootstrap_ci_and_smoothness(_tmp: Path) -> None:
    ci1 = bootstrap_ci95([800.0, 820.0, 840.0, 860.0, 880.0, 900.0])
    ci2 = bootstrap_ci95([800.0, 820.0, 840.0, 860.0, 880.0, 900.0])
    assert ci1 is not None and ci1 == ci2 and ci1[0] < 850.0 < ci1[1]
    traj = [
        {"t": 0.0, "locus": 0.0, "conf": 0.95},
        {"t": 0.5, "locus": 2.0, "conf": 0.92},
        {"t": 1.0, "locus": 4.0, "conf": 0.91},
        {"t": 1.5, "locus": 2.5, "conf": 0.89},
        {"t": 2.0, "locus": 6.0, "conf": 0.94},
    ]
    sm = audit_trajectory_smoothness(traj, events=[])
    assert sm["sample_count"] == 5 and sm["backward_micro_stutter_pct"] == 25.0


def test_public_merkle_ed25519_and_tamper_detection(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_v2"
    manifest = build_public_dataset(ds_dir, synthetic_tone=True, version="v2")
    sc_ids = {s["id"] for s in manifest["scenarios"]}
    assert {"P07_numbers_and_jargon", "P08_rapid_sprint_200wpm"} <= sc_ids

    leaf_a = compute_merkle_root(["a" * 64])
    leaf_b = compute_merkle_root(["b" * 64])
    payload = {
        "schema": "prompterbench.report.v2",
        "evidenceMerkleRoot": compute_merkle_root([leaf_a, leaf_b]),
        "suites": {
            "SuiteA": [
                {
                    "app_id": "demo",
                    "composite_1000": 900.0,
                    "scenarios": [
                        {"scenario_id": "P01", "provenance": {"run_merkle_leaf_sha256": leaf_a}},
                        {"scenario_id": "P02", "provenance": {"run_merkle_leaf_sha256": leaf_b}},
                    ],
                }
            ]
        },
    }
    priv, pub = tmp_path / "priv.pem", tmp_path / "pub.pem"
    has_ssl = bool(shutil.which("openssl"))
    if has_ssl:
        generate_ed25519_keypair(priv, pub)
        sign_receipt_ed25519(payload, priv, pub)
    else:
        payload["receiptSha256"] = compute_receipt_sha256(payload)
    signed = payload
    rec_path = tmp_path / "receipt.json"
    rec_path.write_text(json.dumps(signed, indent=2), encoding="utf-8")

    v_ok = verify_receipt_file(rec_path, pub_key_path=pub if has_ssl else None)
    assert v_ok["valid"] is True
    if has_ssl:
        assert v_ok["signatureStatus"] == "verified_ed25519"

    signed["suites"]["SuiteA"][0]["composite_1000"] = 999.9
    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(signed, indent=2), encoding="utf-8")
    v_bad = verify_receipt_file(bad_path, pub_key_path=pub if has_ssl else None)
    assert v_bad["valid"] is False and v_bad["sha256Valid"] is False


def test_public_frozen_screen_anti_gaming(_tmp: Path) -> None:
    truth = [WordTruth(display_index=i, word=f"word{i}", start_s=0.8 + i * 0.4, end_s=1.1 + i * 0.4) for i in range(100)]
    events = [
        {"id": "P1", "type": "pause", "displayed_index": 25, "next_word_index": 26, "start_s": 11.0, "end_s": 16.0, "next_word_time": 16.2, "rendered": True},
        {"id": "A1", "type": "adlib", "displayed_index": 55, "next_word_index": 56, "start_s": 24.0, "end_s": 34.0, "next_word_time": 34.2, "rendered": True},
    ]
    frozen = [LocusPoint(time_s=t * 0.5, frame_id=f"f_{t:04d}.png", locus_idx=0.0, band_low=0.0, band_high=12.0, highlight_idx=None, confidence=0.9, mode="smooth_scroll") for t in range(84)]
    telem = TelemetrySummary(0, 0.0, 0.0, 0.0, 0.0, [], 0, "Not Sampled")
    sc = score_scenario("P_frozen", "frozen_app", 100, 42.0, truth, events, frozen, telem)
    assert sc.pause_score == 0.0 and sc.adlib_score == 0.0 and sc.composite_1000 < 120.0


def test_public_psychophysics_and_stage_v3(tmp_path: Path) -> None:
    traj, truth = [], []
    for k in range(81):
        t = k * 0.25
        tr_w = t * 2.5 if t < 4.0 else (10.0 if t <= 8.0 else 10.0 + (t - 8.0) * 2.5)
        lo_w = tr_w if t <= 8.0 else 10.0 + max(0.0, (t - 8.25) * 2.5)
        traj.append({"t": t, "locus": lo_w, "conf": 0.95})
        truth.append({"display_index": int(round(tr_w)), "start_s": t})
    events = [{"type": "pause", "start_s": 4.0, "end_s": 8.0, "next_word_time": 8.0}]
    psy = analyze_run_psychophysics(traj, truth, events)
    assert psy["onset_events_measured"] == 1 and psy["eye_comfort_100"] >= 70.0
    assert aggregate_psychophysics([psy])["eye_comfort_100"] == psy["eye_comfort_100"]
    assert downsample_trajectory_for_compare(traj, truth, events, step_s=0.5)["dt"] == 0.5

    ds = tmp_path / "stage_v3"
    man = build_stage_v3_dataset(ds)
    assert man["suite"] == "PrompterBench-Stage-v3" and len(man["scenarios"]) == 3
    with wave.open(str(ds / "S03_international_symbols_keynote/voice.wav"), "rb") as wf:
        assert wf.getframerate() == 48000

    # Multi-band tolerance & Dirichlet weight-sensitivity invariants
    ab = compute_tolerance_band_ablation(
        {
            "P01": {
                "apps": {
                    "tight": {"label": "Tight", "t": [0.0, 1.0, 2.0, 3.0], "err": [0.5, 1.0, 2.0, 1.5], "events": []},
                    "loose": {"label": "Loose", "t": [0.0, 1.0, 2.0, 3.0], "err": [7.0, 9.0, 11.0, 10.0], "events": []},
                }
            }
        }
    )
    assert ab[0]["appId"] == "tight" and ab[0]["band4Pct"] == 100.0 and ab[1]["band4Pct"] == 0.0 and ab[1]["band12Pct"] == 100.0
    ws = compute_weight_sensitivity_dirichlet(
        [
            {"app_id": "a", "composite_1000": 950.0, "meta": {"displayName": "A"}, "scenarios": [{"sync_score": 240, "pause_score": 150, "adlib_score": 250, "jump_score": 240, "stability_score": 100}]},
            {"app_id": "b", "composite_1000": 700.0, "meta": {"displayName": "B"}, "scenarios": [{"sync_score": 180, "pause_score": 120, "adlib_score": 150, "jump_score": 180, "stability_score": 80}]},
        ],
        draws=500,
    )
    assert ws["rows"][0]["appId"] == "a" and ws["rows"][0]["top1RankSharePct"] == 100.0


def main() -> int:
    tests = [
        ("test_three_competitor_optical_trackers_ceiling", test_three_competitor_optical_trackers_ceiling, False),
        ("test_clock_sync_recovers_known_offset", test_clock_sync_recovers_known_offset, True),
        ("test_scorer_separates_good_tracker_from_fixed_speed_and_keeps_failures_in_denominator", test_scorer_separates_good_tracker_from_fixed_speed_and_keeps_failures_in_denominator, True),
        ("test_public_bootstrap_ci_and_smoothness", test_public_bootstrap_ci_and_smoothness, True),
        ("test_public_merkle_ed25519_and_tamper_detection", test_public_merkle_ed25519_and_tamper_detection, True),
        ("test_public_frozen_screen_anti_gaming", test_public_frozen_screen_anti_gaming, True),
        ("test_public_psychophysics_and_stage_v3", test_public_psychophysics_and_stage_v3, True),
    ]
    passed = 0
    for name, fn, needs_tmp in tests:
        if needs_tmp:
            with tempfile.TemporaryDirectory() as td:
                fn(Path(td))
        else:
            fn()
        print(f"[PASS] {name}")
        passed += 1
    print(f"ALL {passed}/{len(tests)} PROMPTERBENCH PUBLIC VERIFICATION TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
