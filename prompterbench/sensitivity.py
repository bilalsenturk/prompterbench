"""Empirical Sensitivity & Weight-Invariance Analysis for PrompterBench.

Computes two transparent robustness diagnostics strictly from archived trajectories
and scenario subscore receipts:
  1. Multi-Band Eye-Line Tolerance Ablation (`±4w`, `±6w`, `±8w`, `±12w` + MAE)
     — demonstrates whether the nominal `±12-word` eye-line band artificially favors
     any implementation compared to strict half-line tolerances.
  2. Rubric Weight Sensitivity & Pareto Dominance (`Published Weights` vs.
     `Equal 200×5 Weights` vs. deterministic `N = 10,000` Dirichlet(1,1,1,1,1)
     Monte Carlo weight draws) — measures rank stability across all positive weights.
"""

from __future__ import annotations

import random
import statistics


def compute_tolerance_band_ablation(trajectories_suite: dict) -> list[dict]:
    """Compute steady-speech in-band sync % across ±4w, ±6w, ±8w, ±12w and MAE from archived trajectories."""
    buckets: dict[str, dict] = {}
    for _sid, sc in (trajectories_suite or {}).items():
        apps = sc.get("apps") or {}
        for aid, a in apps.items():
            errs: list[float] = []
            events = a.get("events") or []
            for t, e in zip(a.get("t") or [], a.get("err") or []):
                tf = float(t)
                in_ev = any(
                    float(ev.get("start_s", 0.0)) - 0.5 <= tf <= float(ev.get("end_s", 0.0)) + 2.0
                    for ev in events
                )
                if not in_ev:
                    errs.append(abs(float(e)))
            entry = buckets.setdefault(aid, {"appId": aid, "label": str(a.get("label") or aid), "errs": []})
            entry["errs"].extend(errs)

    rows: list[dict] = []
    for aid, info in buckets.items():
        es = info["errs"]
        n = len(es)
        if n == 0:
            continue
        rows.append(
            {
                "appId": aid,
                "label": info["label"],
                "sampleCount": n,
                "band4Pct": round(100.0 * sum(1 for x in es if x <= 4.0) / n, 1),
                "band6Pct": round(100.0 * sum(1 for x in es if x <= 6.0) / n, 1),
                "band8Pct": round(100.0 * sum(1 for x in es if x <= 8.0) / n, 1),
                "band12Pct": round(100.0 * sum(1 for x in es if x <= 12.0) / n, 1),
                "maeWords": round(statistics.mean(es), 2),
            }
        )
    rows.sort(key=lambda r: (-r["band12Pct"], -r["band4Pct"], r["maeWords"]))
    return rows


def compute_weight_sensitivity_dirichlet(
    public_rows: list[dict],
    draws: int = 10000,
    seed: int = 20261208,
) -> dict:
    """Measure rank stability across N deterministic Dirichlet(1,1,1,1,1) weight vectors."""
    pillars_by_app: dict[str, tuple[float, float, float, float, float]] = {}
    meta_by_app: dict[str, dict] = {}
    for app in public_rows or []:
        aid = str(app.get("app_id") or "")
        if not aid:
            continue
        scs = app.get("scenarios") or []
        n = max(1, len(scs))
        sync = sum(float(s.get("sync_score") or 0.0) / 250.0 for s in scs) / n
        pause_sc = [s for s in scs if s.get("pause_score") is not None]
        pause = sum(float(s["pause_score"]) / 150.0 for s in pause_sc) / max(1, len(pause_sc)) if pause_sc else 0.0
        adlib_sc = [s for s in scs if s.get("adlib_score") is not None]
        adlib = sum(float(s["adlib_score"]) / 250.0 for s in adlib_sc) / max(1, len(adlib_sc)) if adlib_sc else 0.0
        jump_sc = [s for s in scs if s.get("jump_score") is not None]
        jump = sum(float(s["jump_score"]) / 250.0 for s in jump_sc) / max(1, len(jump_sc)) if jump_sc else 0.0
        stab = sum(float(s.get("stability_score") or 0.0) / 100.0 for s in scs) / n
        pillars_by_app[aid] = (sync, pause, adlib, jump, stab)
        meta_by_app[aid] = {
            "label": str((app.get("meta") or {}).get("displayName") or aid),
            "published1000": round(float(app.get("composite_1000") or 0.0), 1),
            "equalWeight1000": round(200.0 * (sync + pause + adlib + jump + stab), 1),
        }

    app_ids = list(pillars_by_app.keys())
    if not app_ids:
        return {"draws": draws, "seed": seed, "rows": []}

    top1_counts = {aid: 0 for aid in app_ids}
    top2_counts = {aid: 0 for aid in app_ids}
    rng = random.Random(seed)
    for _ in range(draws):
        ws = [rng.expovariate(1.0) for _ in range(5)]
        s = sum(ws)
        ws = [w / s for w in ws]
        ranked = sorted(
            app_ids,
            key=lambda aid: -sum(w * p for w, p in zip(ws, pillars_by_app[aid])),
        )
        top1_counts[ranked[0]] += 1
        if len(ranked) >= 2:
            top2_counts[ranked[1]] += 1

    out_rows = []
    for aid in sorted(app_ids, key=lambda a: (-meta_by_app[a]["published1000"], -meta_by_app[a]["equalWeight1000"])):
        out_rows.append(
            {
                "appId": aid,
                "label": meta_by_app[aid]["label"],
                "published1000": meta_by_app[aid]["published1000"],
                "equalWeight1000": meta_by_app[aid]["equalWeight1000"],
                "top1RankSharePct": round(100.0 * top1_counts[aid] / max(1, draws), 2),
                "top2RankSharePct": round(100.0 * top2_counts[aid] / max(1, draws), 2),
            }
        )
    return {"draws": draws, "seed": seed, "rows": out_rows}
