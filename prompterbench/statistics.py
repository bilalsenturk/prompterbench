"""Statistical rigor & visual smoothness metrics for PrompterBench v2.0.

Provides:
  - Deterministic percentile bootstrap 95% confidence intervals (`n_boot=1000`, `seed=20261207`)
    for composite scores and steady-state Eye-Line Sync rates across scenarios.
  - Visual frame-pacing & micro-stutter audit from tracked optical trajectories.
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def bootstrap_ci95(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 20261207,
) -> list[float] | None:
    """Return deterministic 95% percentile bootstrap CI `[low, high]` for the mean of `values`."""
    nums = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not nums:
        return None
    if len(nums) == 1:
        v = round(nums[0], 1)
        return [v, v]

    rng = random.Random(seed)
    n = len(nums)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += nums[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, int(0.025 * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int(0.975 * (n_boot - 1)))
    return [round(means[lo_idx], 1), round(means[hi_idx], 1)]


def audit_trajectory_smoothness(
    trajectory_points: Sequence[dict],
    events: Sequence[dict] | None = None,
) -> dict:
    """Measure step jitter (p95 words/frame), backward micro-stutter rate, and OCR confidence."""
    if not trajectory_points:
        return {
            "sample_count": 0,
            "step_jitter_p95_words": None,
            "backward_micro_stutter_pct": None,
            "mean_ocr_confidence": None,
        }

    disruption_windows: list[tuple[float, float]] = []
    for ev in events or []:
        t0 = float(ev.get("start_s", 0.0))
        t1 = float(ev.get("next_word_time") or ev.get("end_s") or t0) + 1.5
        disruption_windows.append((t0 - 0.5, t1))

    def _in_disruption(t: float) -> bool:
        return any(a <= t <= b for a, b in disruption_windows)

    step_deltas: list[float] = []
    micro_stutters = 0
    steady_steps = 0
    confs: list[float] = []

    for pt in trajectory_points:
        c = pt.get("conf")
        if c is not None:
            confs.append(float(c))

    for prev, curr in zip(trajectory_points, trajectory_points[1:]):
        t = float(curr.get("t", 0.0))
        if _in_disruption(t):
            continue
        steady_steps += 1
        delta = float(curr.get("locus", 0.0)) - float(prev.get("locus", 0.0))
        step_deltas.append(abs(delta))
        if -4.0 <= delta <= -0.8:
            micro_stutters += 1

    step_deltas.sort()
    if step_deltas:
        p95_idx = min(len(step_deltas) - 1, int(0.95 * (len(step_deltas) - 1)))
        p95_words = round(step_deltas[p95_idx], 2)
    else:
        p95_words = 0.0

    stutter_pct = round(100.0 * micro_stutters / max(1, steady_steps), 2) if steady_steps else 0.0
    mean_conf = round(sum(confs) / len(confs), 3) if confs else None

    return {
        "sample_count": len(trajectory_points),
        "step_jitter_p95_words": p95_words,
        "backward_micro_stutter_pct": stutter_pct,
        "mean_ocr_confidence": mean_conf,
    }
