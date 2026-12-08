"""Targeted tests for acoustic clock sync, Eye-Line scoring, and denominator honesty."""

from __future__ import annotations

import array
import json
import math
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prompterbench.clock_sync import calibrate_run_clock
from prompterbench.inspector import TelemetrySummary, summarize_telemetry_jsonl
from prompterbench.optical_tracker import LocusPoint
from prompterbench.scorer import WordTruth, aggregate_app_suite, score_scenario


def _write_test_wav(path: Path, seconds: float = 12.0, rate: int = 16000) -> array.array:
    pcm = array.array("h")
    n = int(seconds * rate)
    for i in range(n):
        t = i / rate
        # Speech-like burst envelope every 0.7s so cross-correlation has sharp unique peaks
        burst = 1.0 if (math.sin(2 * math.pi * 0.73 * t) + 0.5 * math.sin(2 * math.pi * 1.9 * t)) > 0.1 else 0.05
        val = int(16000 * burst * math.sin(2 * math.pi * (240 + 40 * math.sin(t)) * t))
        pcm.append(val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return pcm


def test_clock_sync_recovers_known_offset(tmp_path: Path):
    wav_path = tmp_path / "voice.wav"
    pcm = _write_test_wav(wav_path, seconds=12.0, rate=16000)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cap_rate = 48000
    downsample = 8  # effective 6000 Hz in mic-s16.raw
    lead_silence_s = 0.50
    before_play_ns = 10_000_000_000
    # Synthesize captured loopback audio with +120ms onset delay after before_play_ns
    onset_delay_s = 0.12
    total_cap_s = lead_silence_s + onset_delay_s + 12.0 + 0.5
    eff_rate = cap_rate // downsample
    cap_pcm = array.array("h", [0] * int(round((lead_silence_s + onset_delay_s) * eff_rate)))
    # Resample 16k -> 6k simply by nearest neighbor
    n_out = int(round(12.0 * eff_rate))
    for k in range(n_out):
        src_i = min(len(pcm) - 1, int(k * 16000 / eff_rate))
        cap_pcm.append(pcm[src_i])
    cap_pcm.extend([0] * int(round(0.5 * eff_rate)))
    (run_dir / "mic-s16.raw").write_bytes(cap_pcm.tobytes())

    # Write mic-time.tsv in 48 kHz frames anchored so lead_silence_s ends exactly at before_play_ns
    cap_start_ns = before_play_ns - int(lead_silence_s * 1e9)
    pkt_frames = 480  # 10 ms packets
    total_48k = int(total_cap_s * cap_rate)
    lines = []
    for f0 in range(0, total_48k, pkt_frames):
        f1 = min(total_48k, f0 + pkt_frames)
        t_ns = cap_start_ns + int(f1 * 1e9 / cap_rate)
        lines.append(f"{f0}\t{f1}\t{t_ns}")
    (run_dir / "mic-time.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "audio.json").write_text(
        json.dumps(
            {
                "captureRate": cap_rate,
                "captureDownsample": downsample,
                "beforePlayNs": before_play_ns,
                "duration": 12.0,
                "maxGapMs": 55.0,
                "box": [0, 0, 640, 240],
            }
        ),
        encoding="utf-8",
    )

    cal = calibrate_run_clock(wav_path, run_dir)
    assert cal.anchor_count >= 3
    assert cal.mean_correlation >= 0.85
    # Verify mapping accuracy: at before_play_ns + onset_delay + 5.0s, ref_s should be ~5.0s (±40ms)
    mapped = cal.ns_to_ref_s(before_play_ns + int((onset_delay_s + 5.0) * 1e9))
    assert abs(mapped - 5.0) < 0.05, f"Expected ~5.0s, got {mapped}"


def test_scorer_separates_good_tracker_from_fixed_speed_and_keeps_failures_in_denominator(tmp_path: Path):
    truth = [WordTruth(display_index=i, word=f"w{i}", start_s=1.0 + i * 0.35, end_s=1.3 + i * 0.35) for i in range(80)]
    # Add a 7s pause after word 19 (t=8.0..15.0) and shift remaining words +7s
    shifted_truth = truth[:20] + [
        WordTruth(display_index=w.display_index, word=w.word, start_s=w.start_s + 7.0, end_s=w.end_s + 7.0)
        for w in truth[20:]
    ]
    events = [
        {"id": "P1", "type": "pause", "displayed_index": 19, "start_s": 8.0, "end_s": 15.0, "next_word_index": 20, "next_word_time": 15.05, "rendered": True}
    ]
    telem_path = tmp_path / "telemetry.jsonl"
    telem_path.write_text(
        json.dumps({"ns": 1, "cpuPct": 22.0, "ramMb": 210.0, "remoteEndpoints": []}) + "\n",
        encoding="utf-8",
    )
    telem = summarize_telemetry_jsonl(telem_path)
    assert telem.privacy_verdict.startswith("100% On-Device")

    # Good voice tracker: follows speech and holds during the 7s pause
    good_traj = []
    for k in range(380):
        t = k * 0.1
        if t < 1.0:
            loc = 0.0
        elif t <= 8.0:
            loc = min(19.0, (t - 1.0) / 0.35)
        elif t <= 15.0:
            loc = 19.0
        else:
            loc = min(79.0, 20.0 + (t - 15.05) / 0.35)
        good_traj.append(LocusPoint(t, f"{k:05d}.png", loc, max(0, round(loc) - 12), min(79, round(loc) + 12), 0.95))

    # Fixed-speed scroller: keeps scrolling blindly through the 7s pause!
    fixed_traj = []
    for k in range(380):
        t = k * 0.1
        loc = min(79.0, max(0.0, (t - 1.0) / 0.35))
        fixed_traj.append(LocusPoint(t, f"{k:05d}.png", loc, max(0, round(loc) - 12), min(79, round(loc) + 12), 0.95))

    good_sc = score_scenario("S1", "good_app", 80, 38.0, shifted_truth, events, good_traj, telem)
    fixed_sc = score_scenario("S1", "fixed_wpm", 80, 38.0, shifted_truth, events, fixed_traj, telem)
    failed_sc = score_scenario("S2", "good_app", 80, 38.0, shifted_truth, events, [], telem)

    assert good_sc.pause_hold_rate_pct == 100.0
    assert fixed_sc.pause_max_drift_words > 15.0
    assert good_sc.composite_1000 > fixed_sc.composite_1000 + 350.0

    # Denominator honesty: 1 completed (~980) + 1 failed (0) must average down, NOT drop failed run!
    agg = aggregate_app_suite("good_app", "TestSuite", [good_sc, failed_sc], {"displayName": "GoodApp"})
    assert agg["completed_count"] == 1 and agg["total_scenarios"] == 2
    assert agg["composite_1000"] < good_sc.composite_1000 * 0.6
