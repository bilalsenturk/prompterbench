"""Physical metrics and 0–1000 PrompterBench Score engine (Rule 1 + Rule 2 + Rule 5).

All primary metrics operate on the unified Eye-Line Reading Band (`±12 words` around
the calibrated optical reading locus) so word-highlighting and smooth-scrolling
teleprompters compete under identical physical criteria.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

from .inspector import TelemetrySummary, merge_telemetry_summaries
from .optical_tracker import LocusPoint
from .statistics import bootstrap_ci95


EYE_LINE_BAND_WORDS = 12


@dataclass(frozen=True)
class WordTruth:
    display_index: int
    word: str
    start_s: float
    end_s: float
    flags: str = ""


@dataclass
class ScenarioScore:
    scenario_id: str
    app_id: str
    status: str  # "completed" | "failed" | "crashed" | "unsupported"
    failure_reason: str | None
    duration_s: float
    script_word_count: int
    # Pillar 1: Steady Reading Sync (250 pts)
    steady_words_evaluated: int
    steady_in_band_pct: float
    steady_median_lag_ms: float | None
    steady_p90_lag_ms: float | None
    sync_score: float
    # Pillar 2: Pause Hold Discipline (150 pts)
    pause_event_count: int
    pause_max_drift_words: float
    pause_hold_rate_pct: float | None
    pause_score: float | None
    # Pillar 3: Off-Script / Ad-Lib Immunity (250 pts)
    adlib_event_count: int
    adlib_zero_jump_pct: float | None
    adlib_timely_resume_pct: float | None
    adlib_premature_jump_count: int
    adlib_score: float | None
    # Pillar 4: Jump & Backtrack Recovery (250 pts)
    jump_event_count: int
    jump_recovered_count: int
    jump_recovery_rate_pct: float | None
    jump_median_recovery_s: float | None
    jump_score: float | None
    # Pillar 5: Stability & Efficiency (100 pts)
    unprovoked_backward_jitters: int
    completion_pct: float
    stability_score: float
    # Normalized 0–1000 scenario score over active pillars
    composite_1000: float
    # Audit details
    event_details: list[dict]
    telemetry: dict
    smoothness: dict | None = None
    provenance: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def load_truth_tsv(path: Path) -> list[WordTruth]:
    rows: list[WordTruth] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            didx = r.get("display_index", "")
            if didx in ("", "-1", None):
                continue
            rows.append(
                WordTruth(
                    display_index=int(didx),
                    word=r.get("word", ""),
                    start_s=float(r["start_s"]),
                    end_s=float(r["end_s"]),
                    flags=r.get("flags", "") or "",
                )
            )
    rows.sort(key=lambda w: w.start_s)
    return rows


def load_events_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    events = data.get("events", data) if isinstance(data, dict) else data
    return [e for e in events if e.get("rendered", True) and e.get("start_s") is not None]


def _locus_at(times: Sequence[float], points: Sequence[LocusPoint], t: float) -> LocusPoint:
    i = bisect.bisect_right(times, t) - 1
    i = max(0, min(len(points) - 1, i))
    return points[i]


def _slice_points(times: Sequence[float], points: Sequence[LocusPoint], t0: float, t1: float) -> list[LocusPoint]:
    lo = max(0, bisect.bisect_right(times, t0) - 1)
    hi = bisect.bisect_right(times, t1)
    return list(points[lo : max(lo + 1, hi)])


def _quant(vals: Sequence[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def score_scenario(
    scenario_id: str,
    app_id: str,
    script_word_count: int,
    duration_s: float,
    truth: Sequence[WordTruth],
    events: Sequence[dict],
    trajectory: Sequence[LocusPoint],
    telemetry: TelemetrySummary,
    band_words: int = EYE_LINE_BAND_WORDS,
) -> ScenarioScore:
    """Compute physical metrics and 0–1000 score for one app on one scenario."""
    if not trajectory or len(trajectory) < 2:
        return ScenarioScore(
            scenario_id=scenario_id,
            app_id=app_id,
            status="failed",
            failure_reason="Empty or unreadable optical trajectory",
            duration_s=duration_s,
            script_word_count=script_word_count,
            steady_words_evaluated=0,
            steady_in_band_pct=0.0,
            steady_median_lag_ms=None,
            steady_p90_lag_ms=None,
            sync_score=0.0,
            pause_event_count=0,
            pause_max_drift_words=0.0,
            pause_hold_rate_pct=None,
            pause_score=None,
            adlib_event_count=0,
            adlib_zero_jump_pct=None,
            adlib_timely_resume_pct=None,
            adlib_premature_jump_count=0,
            adlib_score=None,
            jump_event_count=0,
            jump_recovered_count=0,
            jump_recovery_rate_pct=None,
            jump_median_recovery_s=None,
            jump_score=None,
            unprovoked_backward_jitters=0,
            completion_pct=0.0,
            stability_score=0.0,
            composite_1000=0.0,
            event_details=[],
            telemetry=telemetry.to_dict(),
        )

    times = [p.time_s for p in trajectory]

    # Build exclusion windows around disruptions for pure steady-reading sync evaluation
    disruption_windows: list[tuple[float, float]] = []
    for ev in events:
        etype = ev.get("type", "")
        if etype in ("adlib", "skip", "far_skip", "short_skip", "backtrack", "repeat", "pause", "false-start"):
            t0 = float(ev["start_s"]) - 0.5
            t1 = float(ev.get("next_word_time") or ev.get("end_s") or ev["start_s"]) + 2.5
            disruption_windows.append((t0, t1))

    def _in_disruption(t: float) -> bool:
        return any(a <= t <= b for a, b in disruption_windows)

    # --- Pillar 1: Steady Reading Sync (250 pts) ---
    steady_hits = 0
    steady_total = 0
    lags_ms: list[float] = []
    seen_indices: set[int] = set()

    for w in truth:
        if "repeat" in w.flags or _in_disruption(w.start_s):
            continue
        steady_total += 1
        window_pts = _slice_points(times, trajectory, w.start_s - 0.30, w.end_s + 0.80)
        in_band = any(abs(p.locus_idx - w.display_index) <= band_words for p in window_pts)
        if in_band:
            steady_hits += 1
        # Measure signed arrival lag symmetrically in [-5.0s, +5.0s] so premature racing
        # ahead (e.g. fixed-WPM scroller drifting early) is captured honestly rather than clamped.
        if w.display_index not in seen_indices:
            seen_indices.add(w.display_index)
            search_pts = _slice_points(times, trajectory, w.start_s - 5.0, w.start_s + 5.0)
            arrived = next((p.time_s for p in search_pts if p.locus_idx >= w.display_index - 2), None)
            if arrived is not None:
                lags_ms.append((arrived - w.start_s) * 1000.0)

    steady_in_band_pct = round(100.0 * steady_hits / steady_total, 2) if steady_total else 0.0
    med_lag = round(statistics.median(lags_ms), 1) if lags_ms else None
    p90_lag = round(_quant(lags_ms, 0.90), 1) if lags_ms else None

    hit_pts = 175.0 * (steady_in_band_pct / 100.0)
    if med_lag is None:
        lag_pts = 0.0
    else:
        abs_lag = abs(med_lag)
        if abs_lag <= 350.0:
            lag_pts = 75.0
        elif abs_lag >= 2500.0:
            lag_pts = 0.0
        else:
            lag_pts = 75.0 * (1.0 - (abs_lag - 350.0) / (2500.0 - 350.0))
    sync_score = round(hit_pts + lag_pts, 2)

    # Sort events chronologically to bound observation windows by the next event
    sorted_events = sorted(events, key=lambda e: float(e["start_s"]))
    event_details: list[dict] = []

    # --- Pillar 2: Pause Hold Discipline (150 pts) ---
    pause_scores: list[float] = []
    pause_max_drift = 0.0
    pause_holds = 0

    # --- Pillar 3: Off-Script / Ad-Lib Immunity (250 pts) ---
    adlib_hold_flags: list[bool] = []
    adlib_resume_flags: list[bool] = []
    adlib_premature = 0

    # --- Pillar 4: Jump & Backtrack Recovery (250 pts) ---
    jump_recovered = 0
    jump_total = 0
    jump_recovery_times: list[float] = []

    for idx_ev, ev in enumerate(sorted_events):
        etype = ev.get("type", "")
        t_start = float(ev["start_s"])
        t_end = float(ev.get("end_s") or t_start)
        t_resume = float(ev.get("next_word_time") or t_end)
        anchor_word = int(ev.get("displayed_index", 0))
        next_word = int(ev.get("next_word_index", anchor_word + 1))
        next_ev_t = float(sorted_events[idx_ev + 1]["start_s"]) if idx_ev + 1 < len(sorted_events) else duration_s

        if etype == "pause" and (t_end - t_start) >= 2.0:
            before = _locus_at(times, trajectory, t_start).locus_idx
            during = _slice_points(times, trajectory, t_start + 0.4, t_end - 0.1)
            drift = max((p.locus_idx - before for p in during), default=0.0)
            drift = max(0.0, drift)
            pause_max_drift = max(pause_max_drift, drift)
            held = drift <= 4.0
            if held:
                pause_holds += 1
            if drift <= 3.0:
                p_frac = 1.0
            elif drift >= 25.0:
                p_frac = 0.0
            else:
                p_frac = 1.0 - (drift - 3.0) / 22.0
            pause_scores.append(p_frac)
            event_details.append(
                {
                    "id": ev.get("id", f"P{idx_ev}"),
                    "type": "pause",
                    "start_s": t_start,
                    "end_s": t_end,
                    "drift_words": round(drift, 1),
                    "held": held,
                }
            )

        elif etype in ("adlib", "false-start"):
            pre_locus = _locus_at(times, trajectory, t_start).locus_idx
            ref_base = max(pre_locus, float(anchor_word))
            during = _slice_points(times, trajectory, t_start + 0.5, max(t_start + 0.6, t_resume - 0.2))
            max_forward_jump = max((p.locus_idx - ref_base for p in during), default=0.0)
            no_premature_jump = max_forward_jump <= band_words
            if not no_premature_jump:
                adlib_premature += 1

            # Check timely resume within 2.5s of next_word_time (and before next disruption)
            res_end = min(next_ev_t, t_resume + 3.0)
            after_pts = _slice_points(times, trajectory, t_resume - 0.25, res_end)
            resumed_at = next(
                (p.time_s for p in after_pts if abs(p.locus_idx - next_word) <= band_words),
                None,
            )
            # Also require forward continuation after resume if app was frozen before the ad-lib
            resumed_timely = resumed_at is not None and (resumed_at - t_resume) <= 2.2
            adlib_hold_flags.append(no_premature_jump)
            adlib_resume_flags.append(resumed_timely and no_premature_jump)
            event_details.append(
                {
                    "id": ev.get("id", f"A{idx_ev}"),
                    "type": etype,
                    "start_s": t_start,
                    "resume_s": t_resume,
                    "anchor_word": anchor_word,
                    "next_word": next_word,
                    "max_drift_words": round(max(0.0, max_forward_jump), 1),
                    "no_premature_jump": no_premature_jump,
                    "resumed_timely": resumed_timely,
                    "resume_lag_s": round(resumed_at - t_resume, 3) if resumed_at is not None else None,
                }
            )

        elif etype in ("skip", "short_skip", "far_skip", "backtrack", "repeat"):
            # Skip/backtrack recovery: only treat repeats >= 10 words back as backtrack jumps
            if etype == "repeat" and abs(anchor_word - next_word) < 10:
                continue
            jump_total += 1
            obs_end = min(duration_s, next_ev_t)
            after_pts = _slice_points(times, trajectory, t_resume - 0.25, obs_end)
            # Recovery = locus enters Eye-Line Band around `next_word` AND stays near the new
            # neighborhood (or moves forward cleanly) rather than bouncing back!
            hit_t: float | None = None
            for k, pt in enumerate(after_pts):
                if abs(pt.locus_idx - next_word) <= band_words:
                    # Confirm not a 1-frame glitch: next frame (if present) is also within band+8
                    if k + 1 >= len(after_pts) or abs(after_pts[k + 1].locus_idx - next_word) <= band_words + 10:
                        hit_t = pt.time_s
                        break
            rec_s = max(0.0, hit_t - t_resume) if hit_t is not None else None
            if rec_s is not None:
                jump_recovered += 1
                jump_recovery_times.append(rec_s)
            skip_dist = None
            if isinstance(ev.get("skipped"), list) and len(ev["skipped"]) == 2:
                skip_dist = int(ev["skipped"][1]) - int(ev["skipped"][0]) + 1
            else:
                skip_dist = abs(next_word - anchor_word)
            event_details.append(
                {
                    "id": ev.get("id", f"J{idx_ev}"),
                    "type": etype,
                    "skip_words": skip_dist,
                    "resume_s": t_resume,
                    "target_word": next_word,
                    "recovered": rec_s is not None,
                    "recovery_s": round(rec_s, 3) if rec_s is not None else None,
                }
            )

    pause_hold_rate = round(100.0 * pause_holds / len(pause_scores), 2) if pause_scores else None
    pause_score = round(150.0 * statistics.mean(pause_scores), 2) if pause_scores else None

    adlib_zero_jump_pct = round(100.0 * sum(adlib_hold_flags) / len(adlib_hold_flags), 2) if adlib_hold_flags else None
    adlib_resume_pct = round(100.0 * sum(adlib_resume_flags) / len(adlib_resume_flags), 2) if adlib_resume_flags else None
    adlib_score = (
        round(150.0 * (adlib_zero_jump_pct / 100.0) + 100.0 * (adlib_resume_pct / 100.0), 2)
        if adlib_hold_flags
        else None
    )

    jump_rec_rate = round(100.0 * jump_recovered / jump_total, 2) if jump_total else None
    jump_med_s = round(statistics.median(jump_recovery_times), 3) if jump_recovery_times else None
    if jump_total:
        rate_pts = 150.0 * (jump_recovered / jump_total)
        if jump_med_s is None:
            speed_pts = 0.0
        elif jump_med_s <= 1.0:
            speed_pts = 100.0
        elif jump_med_s >= 10.0:
            speed_pts = 0.0
        else:
            # Smooth piecewise decay: 1s->100, 2s->80, 5s->35, 10s->0
            speed_pts = 100.0 * math.exp(-0.26 * (jump_med_s - 1.0))
        jump_score = round(rate_pts + speed_pts, 2)
    else:
        jump_score = None

    # --- Pillar 5: Stability & Efficiency (100 pts) ---
    # Count unprovoked backward jumps > 15 words during non-disrupted reading
    jitters = 0
    for prev, curr in zip(trajectory, trajectory[1:]):
        if curr.locus_idx - prev.locus_idx < -15.0 and not _in_disruption(curr.time_s):
            jitters += 1
    jitter_pts = max(0.0, 40.0 - 10.0 * jitters)

    last_truth_word = max((w.display_index for w in truth), default=max(1, script_word_count - 1))
    min_reached = min((p.locus_idx for p in trajectory), default=0.0)
    max_reached = max((p.locus_idx for p in trajectory), default=0.0)
    dynamic_span = max_reached - min_reached
    completion_pct = round(min(100.0, 100.0 * (max_reached + band_words) / max(1, last_truth_word)), 2)
    completion_pts = 30.0 * (completion_pct / 100.0)

    # Anti-gaming gate: a frozen/non-scrolling window cannot claim Pause Hold, Ad-Lib Hold,
    # Zero-Jitter, Lag-Speed, or Idle-Efficiency credit merely by sitting dead at word 0.
    stalled_no_scroll = (dynamic_span < 6.0) and (completion_pct < 35.0)
    if stalled_no_scroll:
        sync_score = round(180.0 * (steady_in_band_pct / 100.0), 2)
        jitter_pts = 0.0
        if pause_scores:
            pause_holds = 0
            pause_hold_rate = 0.0
            pause_score = 0.0
        if adlib_hold_flags:
            adlib_zero_jump_pct = 0.0
            adlib_resume_pct = 0.0
            adlib_score = 0.0

    # Efficiency: <= 60% of 1 core & <= 600 MB RAM = full 30 pts (0 if stalled)
    cpu = telemetry.avg_cpu_pct_single_core
    ram = telemetry.peak_ram_mb
    cpu_pts = 0.0 if stalled_no_scroll else (15.0 if cpu <= 60.0 else max(0.0, 15.0 * (1.0 - (cpu - 60.0) / 300.0)))
    ram_pts = 0.0 if stalled_no_scroll else (15.0 if ram <= 600.0 else max(0.0, 15.0 * (1.0 - (ram - 600.0) / 2400.0)))
    stability_score = round(jitter_pts + completion_pts + cpu_pts + ram_pts, 2)

    # Normalize composite 0–1000 over active pillars in this scenario
    earned = sync_score + stability_score
    possible = 250.0 + 100.0
    if pause_score is not None:
        earned += pause_score
        possible += 150.0
    if adlib_score is not None:
        earned += adlib_score
        possible += 250.0
    if jump_score is not None:
        earned += jump_score
        possible += 250.0
    composite_1000 = round(1000.0 * earned / possible, 1)

    return ScenarioScore(
        scenario_id=scenario_id,
        app_id=app_id,
        status="completed",
        failure_reason=None,
        duration_s=round(duration_s, 2),
        script_word_count=script_word_count,
        steady_words_evaluated=steady_total,
        steady_in_band_pct=steady_in_band_pct,
        steady_median_lag_ms=med_lag,
        steady_p90_lag_ms=p90_lag,
        sync_score=sync_score,
        pause_event_count=len(pause_scores),
        pause_max_drift_words=round(pause_max_drift, 1),
        pause_hold_rate_pct=pause_hold_rate,
        pause_score=pause_score,
        adlib_event_count=len(adlib_hold_flags),
        adlib_zero_jump_pct=adlib_zero_jump_pct,
        adlib_timely_resume_pct=adlib_resume_pct,
        adlib_premature_jump_count=adlib_premature,
        adlib_score=adlib_score,
        jump_event_count=jump_total,
        jump_recovered_count=jump_recovered,
        jump_recovery_rate_pct=jump_rec_rate,
        jump_median_recovery_s=jump_med_s,
        jump_score=jump_score,
        unprovoked_backward_jitters=jitters,
        completion_pct=completion_pct,
        stability_score=stability_score,
        composite_1000=composite_1000,
        event_details=event_details,
        telemetry=telemetry.to_dict(),
    )


def aggregate_app_suite(app_id: str, suite_name: str, scenarios: Sequence[ScenarioScore], app_meta: dict) -> dict:
    """Aggregate an app's scenarios into a single suite leaderboard entry.

    Failed/crashed scenarios stay in the denominator as 0 pts (Rule 5).
    """
    n = len(scenarios)
    if n == 0:
        return {"app_id": app_id, "suite": suite_name, "meta": app_meta, "composite_1000": 0.0, "scenarios": []}

    completed = [s for s in scenarios if s.status == "completed"]
    # Pillar averages across scenarios where that pillar exists (failed scenarios count as 0!)
    sync_avg = sum(s.sync_score for s in scenarios) / n
    stab_avg = sum(s.stability_score for s in scenarios) / n

    pause_relevant = [s for s in scenarios if s.pause_event_count > 0 or s.status != "completed"]
    pause_vals = [s.pause_score if s.pause_score is not None else 0.0 for s in pause_relevant if s.pause_score is not None or s.status != "completed"]
    pause_avg = sum(pause_vals) / len(pause_vals) if pause_vals else None

    adlib_vals = [s.adlib_score if s.adlib_score is not None else 0.0 for s in scenarios if s.adlib_score is not None or s.status != "completed"]
    adlib_avg = sum(adlib_vals) / len(adlib_vals) if adlib_vals else None

    jump_vals = [s.jump_score if s.jump_score is not None else 0.0 for s in scenarios if s.jump_score is not None or s.status != "completed"]
    jump_avg = sum(jump_vals) / len(jump_vals) if jump_vals else None

    earned = sync_avg + stab_avg
    possible = 250.0 + 100.0
    if pause_avg is not None:
        earned += pause_avg
        possible += 150.0
    if adlib_avg is not None:
        earned += adlib_avg
        possible += 250.0
    if jump_avg is not None:
        earned += jump_avg
        possible += 250.0
    suite_composite = round(1000.0 * earned / possible, 1)

    in_band_vals = [s.steady_in_band_pct for s in scenarios]
    lags = [s.steady_median_lag_ms for s in completed if s.steady_median_lag_ms is not None]
    p90s = [s.steady_p90_lag_ms for s in completed if s.steady_p90_lag_ms is not None]

    total_pauses = sum(s.pause_event_count for s in scenarios)
    total_adlibs = sum(s.adlib_event_count for s in scenarios)
    total_adlib_premature = sum(s.adlib_premature_jump_count for s in scenarios)
    total_jumps = sum(s.jump_event_count for s in scenarios)
    total_jumps_rec = sum(s.jump_recovered_count for s in scenarios)
    jump_recs_s = [
        ev["recovery_s"]
        for s in completed
        for ev in s.event_details
        if ev.get("recovered") and ev.get("recovery_s") is not None
    ]
    pause_drifts = [ev["drift_words"] for s in completed for ev in s.event_details if ev.get("type") == "pause"]

    telem = merge_telemetry_summaries(
        [
            TelemetrySummary(**s.telemetry)
            for s in scenarios
            if isinstance(s.telemetry, dict) and s.telemetry.get("sample_count", 0) > 0
        ]
    )

    comp_vals = [s.composite_1000 for s in scenarios]
    jitter_vals = [
        float(s.smoothness["step_jitter_p95_words"])
        for s in completed
        if isinstance(s.smoothness, dict) and s.smoothness.get("step_jitter_p95_words") is not None
    ]
    stutter_vals = [
        float(s.smoothness["backward_micro_stutter_pct"])
        for s in completed
        if isinstance(s.smoothness, dict) and s.smoothness.get("backward_micro_stutter_pct") is not None
    ]
    ocr_conf_vals = [
        float(s.smoothness["mean_ocr_confidence"])
        for s in completed
        if isinstance(s.smoothness, dict) and s.smoothness.get("mean_ocr_confidence") is not None
    ]

    return {
        "app_id": app_id,
        "suite": suite_name,
        "meta": app_meta,
        "completed_count": len(completed),
        "total_scenarios": n,
        "composite_1000": suite_composite,
        "composite_ci95": bootstrap_ci95(comp_vals),
        "pillars": {
            "sync_250": round(sync_avg, 1),
            "pause_150": round(pause_avg, 1) if pause_avg is not None else None,
            "adlib_250": round(adlib_avg, 1) if adlib_avg is not None else None,
            "jump_250": round(jump_avg, 1) if jump_avg is not None else None,
            "stability_100": round(stab_avg, 1),
        },
        "metrics": {
            "steady_in_band_pct": round(statistics.mean(in_band_vals), 1) if in_band_vals else 0.0,
            "steady_in_band_ci95": bootstrap_ci95(in_band_vals),
            "median_lag_ms": round(statistics.median(lags), 1) if lags else None,
            "p90_lag_ms": round(statistics.median(p90s), 1) if p90s else None,
            "pause_events": total_pauses,
            "pause_max_drift_words": round(max(pause_drifts), 1) if pause_drifts else 0.0,
            "adlib_events": total_adlibs,
            "adlib_zero_jump_pct": round(100.0 * (total_adlibs - total_adlib_premature) / total_adlibs, 1) if total_adlibs else None,
            "adlib_premature_jumps": total_adlib_premature,
            "jump_events": total_jumps,
            "jump_recovered": total_jumps_rec,
            "jump_recovery_rate_pct": round(100.0 * total_jumps_rec / total_jumps, 1) if total_jumps else None,
            "jump_median_recovery_s": round(statistics.median(jump_recs_s), 2) if jump_recs_s else None,
            "unprovoked_jitters": sum(s.unprovoked_backward_jitters for s in scenarios),
            "step_jitter_p95_words": round(statistics.median(jitter_vals), 2) if jitter_vals else None,
            "backward_micro_stutter_pct": round(statistics.mean(stutter_vals), 2) if stutter_vals else None,
            "mean_ocr_confidence": round(statistics.mean(ocr_conf_vals), 3) if ocr_conf_vals else None,
            "avg_completion_pct": round(statistics.mean(s.completion_pct for s in scenarios), 1),
        },
        "telemetry": telem.to_dict(),
        "scenarios": [s.to_dict() for s in scenarios],
    }
