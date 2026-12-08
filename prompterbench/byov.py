"""Bring Your Own Voice (BYOV) packager (Rule 3: eliminates overfitting/memorization objections).

Allows any user to drop in their own 16-bit PCM WAV recording + script text file,
automatically detects speech vs silent pause spans via energy gating, builds a
PrompterBench scenario folder (`text.txt`, `voice.wav`, `truth.tsv`, `events.json`,
`manifest.json`), and lets the user replay that exact identical recording into
App A vs App B.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import wave
from pathlib import Path

from .clock_sync import load_reference_envelope


def _detect_long_pauses(env: list[float], min_pause_s: float = 2.5) -> list[tuple[float, float]]:
    if not env:
        return []
    peak = max(env)
    thresh = max(1.0, peak * 0.25)
    pauses: list[tuple[float, float]] = []
    start: int | None = None
    for i, val in enumerate(env):
        if val < thresh:
            if start is None:
                start = i
        else:
            if start is not None:
                dur_s = (i - start) / 100.0
                if dur_s >= min_pause_s and start > 30:
                    pauses.append((round(start / 100.0, 2), round(i / 100.0, 2)))
                start = None
    return pauses


def package_byov_scenario(
    wav_path: Path,
    script_path: Path,
    out_dir: Path,
    scenario_id: str = "BYOV_custom_voice",
    title: str = "User Recorded Voice (BYOV)",
) -> dict:
    """Create a validated PrompterBench scenario from user-provided WAV + script."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    if not script_path.is_file():
        raise FileNotFoundError(f"Script file not found: {script_path}")

    sc_dir = out_dir / scenario_id
    sc_dir.mkdir(parents=True, exist_ok=True)
    dst_wav = sc_dir / "voice.wav"
    dst_txt = sc_dir / "text.txt"
    shutil.copy2(wav_path, dst_wav)
    script_text = script_path.read_text(encoding="utf-8-sig").strip()
    dst_txt.write_text(script_text + "\n", encoding="utf-8")

    env, duration_s = load_reference_envelope(dst_wav)
    pauses = _detect_long_pauses(env, min_pause_s=2.5)
    words = script_text.split()
    if not words:
        raise ValueError("Script file contains zero words")

    # Compute active speech intervals by subtracting detected long pauses
    speech_intervals: list[tuple[float, float]] = []
    cursor = 0.0
    for p0, p1 in pauses:
        if p0 > cursor:
            speech_intervals.append((cursor, p0))
        cursor = p1
    if cursor < duration_s:
        speech_intervals.append((cursor, duration_s))
    total_speech = sum(max(0.01, b - a) for a, b in speech_intervals)

    # Map words across active speech time proportionally to word length
    weights = [max(2, len(w)) for w in words]
    w_total = float(sum(weights))

    def _speech_offset_to_wall(s_off: float) -> float:
        acc = 0.0
        for a, b in speech_intervals:
            span = b - a
            if acc + span >= s_off:
                return a + (s_off - acc)
            acc += span
        return duration_s

    truth_rows: list[dict] = []
    acc_w = 0.0
    for idx, (w, wt) in enumerate(zip(words, weights)):
        t0 = _speech_offset_to_wall(total_speech * (acc_w / w_total))
        acc_w += wt
        t1 = _speech_offset_to_wall(total_speech * (acc_w / w_total))
        truth_rows.append(
            {
                "spoken_index": idx,
                "word": w,
                "display_index": idx,
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "flags": "",
            }
        )

    with (sc_dir / "truth.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["spoken_index", "word", "display_index", "start_s", "end_s", "flags"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(truth_rows)

    events: list[dict] = []
    for k, (p0, p1) in enumerate(pauses, start=1):
        before_idx = max((r["display_index"] for r in truth_rows if r["end_s"] <= p0 + 0.1), default=0)
        next_row = next((r for r in truth_rows if r["start_s"] >= p1 - 0.1), None)
        events.append(
            {
                "id": f"BYOV_P{k}",
                "type": "pause",
                "displayed_index": before_idx,
                "next_word_index": next_row["display_index"] if next_row else min(len(words) - 1, before_idx + 1),
                "next_word_time": next_row["start_s"] if next_row else p1,
                "start_s": p0,
                "end_s": p1,
                "rendered": True,
            }
        )

    (sc_dir / "events.json").write_text(
        json.dumps(
            {
                "id": scenario_id,
                "title": title,
                "category": "byov_custom",
                "duration_s": round(duration_s, 3),
                "word_count": len(words),
                "events": events,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with wave.open(str(dst_wav), "rb") as wf:
        sr = wf.getframerate()

    manifest = {
        "suite": "PrompterBench-BYOV",
        "version": "1.0.0",
        "sampleRate": sr,
        "scenarios": [
            {
                "id": scenario_id,
                "title": title,
                "category": "byov_custom",
                "duration": round(duration_s, 3),
                "wordCount": len(words),
                "eventCount": len(events),
                "wavSha256": hashlib.sha256(dst_wav.read_bytes()).hexdigest(),
                "scriptSha256": hashlib.sha256(dst_txt.read_bytes()).hexdigest(),
            }
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
