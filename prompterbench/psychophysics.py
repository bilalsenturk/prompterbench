"""Motion Psychophysics, Speech-Onset Response Latency & Trajectory Export (PrompterBench Pillar 4).

Operates strictly on real archived black-box trajectories (`trajectory.json`, `truth.tsv`,
`events.json`) without synthetic interpolation or internal application logs.
"""

from __future__ import annotations

import bisect
import math
import statistics
from typing import Sequence


def _truth_word_at(truth_times: list[float], truth_idx: list[int], t: float) -> float:
    if not truth_times:
        return 0.0
    if t <= truth_times[0]:
        return float(truth_idx[0])
    if t >= truth_times[-1]:
        return float(truth_idx[-1])
    pos = bisect.bisect_right(truth_times, t) - 1
    pos = max(0, min(len(truth_times) - 2, pos))
    t0, t1 = truth_times[pos], truth_times[pos + 1]
    w0, w1 = truth_idx[pos], truth_idx[pos + 1]
    if t1 <= t0:
        return float(w0)
    frac = (t - t0) / (t1 - t0)
    return float(w0) + frac * float(w1 - w0)


def _locus_at(traj_t: list[float], traj_l: list[float], t: float) -> float:
    if not traj_t:
        return 0.0
    if t <= traj_t[0]:
        return traj_l[0]
    if t >= traj_t[-1]:
        return traj_l[-1]
    pos = bisect.bisect_right(traj_t, t) - 1
    pos = max(0, min(len(traj_t) - 2, pos))
    t0, t1 = traj_t[pos], traj_t[pos + 1]
    if t1 <= t0:
        return traj_l[pos]
    frac = (t - t0) / (t1 - t0)
    return traj_l[pos] + frac * (traj_l[pos + 1] - traj_l[pos])


def _disruption_windows(events: Sequence[dict]) -> list[tuple[float, float]]:
    wins: list[tuple[float, float]] = []
    for ev in events or []:
        t0 = float(ev.get("start_s", 0.0))
        t1 = float(ev.get("next_word_time") or ev.get("end_s") or t0) + 1.5
        wins.append((t0 - 0.5, t1))
    return wins


def analyze_run_psychophysics(
    trajectory: Sequence[dict],
    truth_rows: Sequence[dict],
    events: Sequence[dict] | None = None,
) -> dict:
    """Compute speech-onset response latency (ms), velocity CV, jerk RMS, and 0-100 eye comfort."""
    pts = sorted(
        (
            {"t": float(p.get("t", 0.0)), "locus": float(p.get("locus", 0.0))}
            for p in (trajectory or [])
            if p.get("t") is not None and p.get("locus") is not None
        ),
        key=lambda x: x["t"],
    )
    if len(pts) < 4:
        return {
            "onset_response_median_ms": None,
            "onset_events_measured": 0,
            "velocity_cv": None,
            "jerk_rms_words_s3": None,
            "backward_micro_stutter_pct": None,
            "eye_comfort_100": None,
        }

    traj_t = [p["t"] for p in pts]
    traj_l = [p["locus"] for p in pts]
    wins = _disruption_windows(events or [])

    def _in_disruption(t: float) -> bool:
        return any(a <= t <= b for a, b in wins)

    # 1. Post-pause speech-onset-to-motion latency (ms)
    onset_latencies_ms: list[float] = []
    for ev in events or []:
        ev_type = str(ev.get("type") or ev.get("kind") or "").lower()
        if "pause" not in ev_type:
            continue
        t_resume = ev.get("next_word_time")
        if t_resume is None:
            t_resume = ev.get("end_s")
        if t_resume is None:
            continue
        t_res = float(t_resume)
        base_locus = _locus_at(traj_t, traj_l, t_res)
        # Find first captured point after t_res where locus advances by >= 0.5 words (within 4.0s)
        found_ms: float | None = None
        for pt in pts:
            if pt["t"] < t_res:
                continue
            if pt["t"] > t_res + 4.0:
                break
            if pt["locus"] >= base_locus + 0.5:
                found_ms = max(0.0, (pt["t"] - t_res) * 1000.0)
                break
        if found_ms is not None:
            onset_latencies_ms.append(found_ms)

    onset_med_ms = round(statistics.median(onset_latencies_ms), 1) if onset_latencies_ms else None

    # 2. Resample steady-state locus on a uniform 0.25s grid for unbiased velocity & jerk derivatives
    t_start = max(0.0, traj_t[0])
    t_end = traj_t[-1]
    dt = 0.25
    grid_t: list[float] = []
    grid_l: list[float] = []
    cur = t_start
    while cur <= t_end + 1e-6:
        grid_t.append(cur)
        grid_l.append(_locus_at(traj_t, traj_l, cur))
        cur += dt

    # 1.0s windowed forward velocities (step = 4 samples at dt=0.25s) during steady speech
    win_vels: list[float] = []
    for i in range(len(grid_t) - 4):
        mid_t = 0.5 * (grid_t[i] + grid_t[i + 4])
        if _in_disruption(mid_t):
            continue
        v = (grid_l[i + 4] - grid_l[i]) / (4 * dt)
        if v > 0.05:
            win_vels.append(v)

    if len(win_vels) >= 3:
        v_mean = statistics.mean(win_vels)
        v_sd = statistics.pstdev(win_vels)
        vel_cv = round(v_sd / max(0.1, v_mean), 3)
    else:
        vel_cv = None

    # Discrete jerk (third derivative of smoothed locus) during steady segments
    # Light 3-point moving average suppresses raw OCR quantization while preserving lurch/judder
    sm_l = list(grid_l)
    for i in range(1, len(grid_l) - 1):
        sm_l[i] = 0.25 * grid_l[i - 1] + 0.5 * grid_l[i] + 0.25 * grid_l[i + 1]

    jerks: list[float] = []
    for i in range(len(sm_l) - 3):
        mid_t = 0.5 * (grid_t[i] + grid_t[i + 3])
        if _in_disruption(mid_t):
            continue
        j = (sm_l[i + 3] - 3.0 * sm_l[i + 2] + 3.0 * sm_l[i + 1] - sm_l[i]) / (dt ** 3)
        jerks.append(j)

    jerk_rms = round(math.sqrt(sum(j * j for j in jerks) / len(jerks)), 2) if jerks else None

    # Backward micro-stutter rate during steady frames
    stutters = 0
    steady_steps = 0
    for a, b in zip(pts, pts[1:]):
        if _in_disruption(b["t"]):
            continue
        steady_steps += 1
        d = b["locus"] - a["locus"]
        if -4.0 <= d <= -0.8:
            stutters += 1
    stutter_pct = round(100.0 * stutters / max(1, steady_steps), 2) if steady_steps else 0.0

    # Monotonic 0-100 Eye-Comfort Psychophysics Index
    cv_pen = min(45.0, (vel_cv or 0.35) * 32.0)
    jerk_pen = min(35.0, (jerk_rms or 4.0) * 1.4)
    stut_pen = min(20.0, stutter_pct * 2.5)
    eye_comfort = round(max(0.0, min(100.0, 100.0 - cv_pen - jerk_pen - stut_pen)), 1)

    return {
        "onset_response_median_ms": onset_med_ms,
        "onset_events_measured": len(onset_latencies_ms),
        "velocity_cv": vel_cv,
        "jerk_rms_words_s3": jerk_rms,
        "backward_micro_stutter_pct": stutter_pct,
        "eye_comfort_100": eye_comfort,
    }


def aggregate_psychophysics(per_scenario_metrics: Sequence[dict]) -> dict:
    """Aggregate per-scenario psychophysics dictionaries cleanly across a suite."""
    def _med(key: str) -> float | None:
        vals = [float(d[key]) for d in per_scenario_metrics if isinstance(d, dict) and d.get(key) is not None]
        return round(statistics.median(vals), 2) if vals else None

    def _mean(key: str) -> float | None:
        vals = [float(d[key]) for d in per_scenario_metrics if isinstance(d, dict) and d.get(key) is not None]
        return round(statistics.mean(vals), 1) if vals else None

    return {
        "onset_response_median_ms": _med("onset_response_median_ms"),
        "velocity_cv": _med("velocity_cv"),
        "jerk_rms_words_s3": _med("jerk_rms_words_s3"),
        "backward_micro_stutter_pct": _med("backward_micro_stutter_pct"),
        "eye_comfort_100": _mean("eye_comfort_100"),
    }


def downsample_trajectory_for_compare(
    trajectory: Sequence[dict],
    truth_rows: Sequence[dict],
    events: Sequence[dict] | None = None,
    step_s: float = 0.5,
) -> dict:
    """Export compact 0.5s-grid trajectory + truth + error_words(t) for interactive /compare/ scrubber."""
    pts = sorted(
        (
            {"t": float(p.get("t", 0.0)), "locus": float(p.get("locus", 0.0))}
            for p in (trajectory or [])
            if p.get("t") is not None and p.get("locus") is not None
        ),
        key=lambda x: x["t"],
    )
    truth_sorted = sorted(
        (
            {"t": float(r.get("start_s", 0.0)), "idx": int(r.get("display_index", 0))}
            for r in (truth_rows or [])
            if r.get("start_s") is not None and r.get("display_index") is not None
        ),
        key=lambda x: x["t"],
    )
    traj_t = [p["t"] for p in pts]
    traj_l = [p["locus"] for p in pts]
    tr_t = [r["t"] for r in truth_sorted]
    tr_i = [r["idx"] for r in truth_sorted]

    dur = max(traj_t[-1] if traj_t else 0.0, tr_t[-1] if tr_t else 0.0)
    t_arr: list[float] = []
    l_arr: list[float] = []
    tr_arr: list[float] = []
    err_arr: list[float] = []
    cur = 0.0
    while cur <= dur + 1e-6:
        lv = _locus_at(traj_t, traj_l, cur)
        tv = _truth_word_at(tr_t, tr_i, cur)
        t_arr.append(round(cur, 2))
        l_arr.append(round(lv, 2))
        tr_arr.append(round(tv, 2))
        err_arr.append(round(lv - tv, 2))
        cur += step_s

    ev_compact = []
    for ev in events or []:
        ev_compact.append(
            {
                "type": str(ev.get("type") or ev.get("kind") or "event"),
                "start_s": round(float(ev.get("start_s", 0.0)), 2),
                "end_s": round(float(ev.get("end_s") or ev.get("next_word_time") or ev.get("start_s", 0.0)), 2),
            }
        )

    return {
        "dt": step_s,
        "duration_s": round(dur, 2),
        "t": t_arr,
        "locus": l_arr,
        "truth": tr_arr,
        "err": err_arr,
        "events": ev_compact,
    }
