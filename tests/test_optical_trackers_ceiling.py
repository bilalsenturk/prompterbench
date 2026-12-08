"""Optical Tracker Ceiling Test: Race 3 competing black-box optical reading-locus trackers.

Evaluates:
  1. `BaselineCenterOcrTracker` (per-frame center line exact N-gram)
  2. `CalibratedEyeLineNgramTracker` (t=0 calibrated eye-line + continuous scroll interpolation)
  3. `CausalViterbiEyeLineTracker` (multi-line joint passage + highlight frontier + causal jump gate)

on BOTH UI paradigms under realistic `Windows.Media.Ocr` noise (12% word typo/drop,
single-frame OCR hallucination glitches, repeated 7-word refrains, pauses, and +65-word jumps):
  - Paradigm A: Smooth-Scrolling Multi-Line Prompter (no word coloring, eye-line near top 25%)
  - Paradigm B: 3-Line Word-Highlighting Strip Prompter (static lines + amber/gold active word)
"""

from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prompterbench.optical_tracker import (
    BaselineCenterOcrTracker,
    CalibratedEyeLineNgramTracker,
    CausalViterbiEyeLineTracker,
    OcrFrame,
    OcrWord,
)


def _corrupt_word(w: str, rng: random.Random) -> str:
    if len(w) <= 3:
        return w
    op = rng.choice(["sub", "drop", "swap"])
    if op == "sub":
        i = rng.randrange(1, len(w))
        return w[:i] + rng.choice("aeiorstln") + w[i + 1 :]
    if op == "drop":
        i = rng.randrange(1, len(w))
        return w[:i] + w[i + 1 :]
    i = rng.randrange(0, len(w) - 1)
    return w[:i] + w[i + 1] + w[i] + w[i + 2 :]


def _build_synthetic_script() -> list[str]:
    # Includes a 7-word repeated refrain across 3 paragraphs to stress-test lookalike ambiguity!
    refrain = "measure every bolt before trusting the span"
    p1 = f"Every bridge starts with quiet habits. {refrain}. Steel cables carry fourteen thousand tons of morning commuter traffic across the eastern harbor tower daily."
    p2 = f"Winter storms bring salt mist along drainage joints. {refrain}. Ultrasonic probes inspect thirty eight anchor plates without closing highway traffic lanes."
    p3 = f"Night crews replace worn neoprene bearings under floodlights. {refrain}. Structural teams publish transparent safety ledgers for residents across the northern valley."
    p4 = "Dispatch teams verify wind velocity sensors every twenty minutes while ferries cross the bay smoothly toward the central terminal dock."
    p5 = "Final quarterly reports confirm zero unplanned closures across ninety days of heavy autumn cargo operations."
    return " ".join([p1, p2, p3, p4, p5]).split()


def _simulate_smooth_scroller(script: list[str], seed: int = 42) -> tuple[list[OcrFrame], list[float]]:
    """Simulate a smooth-scrolling multi-line prompter (y_eye = 60 px in 240 px viewport, 9 words/line)."""
    rng = random.Random(seed)
    wpl = 9
    line_h = 38.0
    vw, vh = 640.0, 240.0
    y_eye = 58.0  # Near top 24%, deliberately far from 0.5*H = 120 px!

    # Ground-truth locus timeline:
    # 0..1s pre-speech hold at word 0; 1..11s smooth read 0->32; 11..15s pause hold at 32;
    # 15..19s instant +55w far jump to word 87 and smooth read 87->102
    frames: list[OcrFrame] = []
    truth: list[float] = []

    for step in range(200):
        t = step * 0.1
        if t < 1.0:
            true_idx = 4.0
        elif t < 11.0:
            true_idx = 4.0 + (t - 1.0) * 2.8
        elif t < 15.0:
            true_idx = 32.0
        else:
            true_idx = min(len(script) - 5.0, 87.0 + (t - 15.0) * 2.5)
        truth.append(true_idx)

        # Inject 2 single-frame OCR hallucination frames where wrong paragraph words flash briefly
        glitch = step in (65, 130)
        render_center_idx = 110.0 if glitch else true_idx
        center_line_float = render_center_idx / wpl

        words_out: list[OcrWord] = []
        min_line = max(0, int(math.floor(center_line_float)) - 2)
        max_line = min((len(script) - 1) // wpl, int(math.ceil(center_line_float)) + 5)
        for ln_i in range(min_line, max_line + 1):
            y = y_eye + (ln_i - center_line_float) * line_h
            if y < 4 or y > vh - 22:
                continue
            lo = ln_i * wpl
            hi = min(len(script), lo + wpl)
            x = 18.0
            for wi in range(lo, hi):
                txt = script[wi]
                if rng.random() < 0.12:
                    if rng.random() < 0.25:
                        x += 62.0
                        continue  # OCR dropped token
                    txt = _corrupt_word(txt, rng)
                words_out.append(OcrWord(text=txt, x=x, y=y, w=54.0, h=20.0, r=230, g=230, b=230))
                x += 64.0
        frames.append(OcrFrame(time_s=round(t, 2), frame_id=f"{step:05d}.png", viewport_w=vw, viewport_h=vh, words=words_out))
    return frames, truth


def _simulate_word_highlighter(script: list[str], seed: int = 99) -> tuple[list[OcrFrame], list[float]]:
    """Simulate a 3-line static-page word-highlighting strip (amber highlight RGB=(240,175,45))."""
    rng = random.Random(seed)
    wpl = 9
    vw, vh = 430.0, 155.0
    frames: list[OcrFrame] = []
    truth: list[float] = []

    for step in range(180):
        t = step * 0.1
        if t < 1.0:
            true_idx = 0
        elif t < 9.0:
            true_idx = min(len(script) - 1, int((t - 1.0) * 3.0))
        elif t < 13.0:
            true_idx = 24  # hold during off-script tangent
        else:
            true_idx = min(len(script) - 1, 72 + int((t - 13.0) * 3.0))
        truth.append(float(true_idx))

        # Display 3-line window anchored at the current line (changes only every ~9 words!)
        top_line = max(0, (true_idx // wpl) - 0)
        words_out: list[OcrWord] = []
        for row in range(3):
            ln_i = top_line + row
            lo = ln_i * wpl
            if lo >= len(script):
                break
            hi = min(len(script), lo + wpl)
            y = 18.0 + row * 40.0
            x = 16.0
            for wi in range(lo, hi):
                txt = script[wi]
                if rng.random() < 0.08:
                    txt = _corrupt_word(txt, rng)
                # Words <= true_idx painted amber; unread words light gray
                if wi <= true_idx and t >= 1.0:
                    r, g, b = 242.0, 178.0, 48.0
                else:
                    r, g, b = 225.0, 225.0, 228.0
                words_out.append(OcrWord(text=txt, x=x, y=y, w=40.0, h=18.0, r=r, g=g, b=b))
                x += 44.0
        frames.append(OcrFrame(time_s=round(t, 2), frame_id=f"{step:05d}.png", viewport_w=vw, viewport_h=vh, words=words_out))
    return frames, truth


def _eval_tracker(tracker, frames: list[OcrFrame], script: list[str], truth: list[float], jump_step: int) -> dict:
    pts = tracker.track(frames, script)
    errs = [abs(p.locus_idx - tr) for p, tr in zip(pts, truth)]
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    # Count true false-jump hallucinations: tracker jumps >25 words to a location >15 words away from truth[i]
    false_jumps = 0
    for i in range(1, len(pts)):
        if abs(pts[i].locus_idx - pts[i - 1].locus_idx) > 25.0 and abs(pts[i].locus_idx - truth[i]) > 15.0:
            false_jumps += 1
    # Also compute steady-state MAE (excluding the single instant-jump transition frame)
    steady_errs = [abs(pts[i].locus_idx - truth[i]) for i in range(len(pts)) if abs(i - jump_step) > 1]
    # Jump reaction lag in frames after `jump_step`
    target_after = truth[jump_step]
    lag_frames = None
    for k in range(jump_step, min(len(pts), jump_step + 15)):
        if abs(pts[k].locus_idx - target_after) <= 12.0:
            lag_frames = k - jump_step
            break
    return {
        "tracker": tracker.name,
        "rmse_words": round(rmse, 2),
        "steady_mae_words": round(statistics.mean(steady_errs), 2),
        "median_err_words": round(statistics.median(errs), 2),
        "false_jumps": false_jumps,
        "jump_lag_frames": lag_frames,
    }


def test_three_competitor_optical_trackers_ceiling():
    script = _build_synthetic_script()
    scroll_frames, scroll_truth = _simulate_smooth_scroller(script)
    hl_frames, hl_truth = _simulate_word_highlighter(script)

    competitors = [
        BaselineCenterOcrTracker(),
        CalibratedEyeLineNgramTracker(),
        CausalViterbiEyeLineTracker(),
    ]

    scroll_res = {c.name: _eval_tracker(c, scroll_frames, script, scroll_truth, jump_step=150) for c in competitors}
    hl_res = {c.name: _eval_tracker(c, hl_frames, script, hl_truth, jump_step=130) for c in competitors}

    # CausalViterbiEyeLineTracker must beat Baseline on BOTH paradigms and have 0 false-jump hallucinations!
    v_scroll = scroll_res["causal_viterbi_eyeline_fusion"]
    b_scroll = scroll_res["baseline_center_ocr"]
    c_scroll = scroll_res["calibrated_eyeline_ngram"]
    assert v_scroll["false_jumps"] == 0, f"Expected 0 false jumps on smooth scroll, got {v_scroll}"
    assert c_scroll["false_jumps"] >= 2, f"Control check: unsmoothed tracker should hit injected glitches: {c_scroll}"
    assert v_scroll["rmse_words"] < c_scroll["rmse_words"] < b_scroll["rmse_words"]
    assert v_scroll["steady_mae_words"] < 1.5, f"Smooth scroll steady MAE too high: {v_scroll}"
    assert v_scroll["jump_lag_frames"] is not None and v_scroll["jump_lag_frames"] <= 2

    v_hl = hl_res["causal_viterbi_eyeline_fusion"]
    c_hl = hl_res["calibrated_eyeline_ngram"]
    assert v_hl["false_jumps"] == 0
    assert v_hl["steady_mae_words"] < c_hl["steady_mae_words"], f"Highlight fusion should sharpen sub-line precision: {v_hl} vs {c_hl}"
    assert v_hl["steady_mae_words"] < 1.0, f"Word-highlighter steady MAE too high: {v_hl}"
    assert v_hl["jump_lag_frames"] is not None and v_hl["jump_lag_frames"] <= 2
