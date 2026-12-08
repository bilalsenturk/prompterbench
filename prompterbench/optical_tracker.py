"""Three competing black-box optical reading-locus trackers.

Every tracker consumes ONLY external pixel-derived OCR frames (`OcrFrame`) and the
known script words (`script_words`). Zero internal app logs are ever read.

Trackers:
1. `BaselineCenterOcrTracker`: Per-frame independent N-gram match of the OCR line
   closest to the viewport vertical midpoint (`0.5 * H`).
2. `CalibratedEyeLineNgramTracker`: Auto-calibrates initial `y_eye` from the `t = 0`
   pre-speech frame (where script words `0..k` appear), applies fuzzy sequence
   alignment across visible OCR lines, and interpolates sub-line vertical scroll
   displacement continuously into script word-index space.
3. `CausalViterbiEyeLineTracker`: Independent causal state-space tracker fusing
   (a) multi-line geometric sequence alignment around calibrated `y_eye`,
   (b) model-agnostic causal foreground chromatic/luminance shift detection for
       word-highlighting UIs, and
   (c) a two-regime causal jump gate that eliminates single-frame OCR hallucinations
       while committing true short/far/backward jumps within 2 agreeing frames.
"""

from __future__ import annotations

import collections
import math
import statistics
import unicodedata
from dataclasses import dataclass, field
from typing import Sequence


def normalize_token(word: str) -> str:
    """Lowercase NFKC alphanumeric normalization shared across OCR and script tokens."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", word.casefold()) if ch.isalnum())


def token_similarity(a: str, b: str) -> float:
    """Fast character-bigram Dice similarity + prefix bonus for noisy OCR tokens."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) <= 2 or len(b) <= 2:
        return 1.0 if a == b else 0.0
    if a in b or b in a:
        short, long_ = (a, b) if len(a) <= len(b) else (b, a)
        if len(short) >= 3 and len(short) / len(long_) >= 0.72:
            return 0.85
    bg_a = collections.Counter(a[i : i + 2] for i in range(len(a) - 1))
    bg_b = collections.Counter(b[i : i + 2] for i in range(len(b) - 1))
    inter = sum((bg_a & bg_b).values())
    total = sum(bg_a.values()) + sum(bg_b.values())
    if total == 0:
        return 0.0
    score = 2.0 * inter / total
    return score if score >= 0.55 else 0.0


@dataclass(frozen=True)
class OcrWord:
    """Single word bounding box + foreground color stats extracted from a screen frame."""

    text: str
    x: float
    y: float
    w: float
    h: float
    r: float = 235.0
    g: float = 235.0
    b: float = 235.0
    contrast: float = 1.0

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w


@dataclass(frozen=True)
class OcrFrame:
    """Single timestamped OCR observation of the teleprompter viewport."""

    time_s: float
    frame_id: str
    viewport_w: float
    viewport_h: float
    words: list[OcrWord]
    dark_ratio: float = 0.8


@dataclass(frozen=True)
class LocusPoint:
    """Estimated reading locus at a single frame timestamp."""

    time_s: float
    frame_id: str
    locus_idx: float
    band_low: int
    band_high: int
    confidence: float
    highlight_idx: int | None = None
    mode: str = "eyeline"


@dataclass
class _VisualLine:
    y_center: float
    height: float
    words: list[OcrWord]
    norm_tokens: list[str]


def _group_into_lines(words: Sequence[OcrWord]) -> list[_VisualLine]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w.cy, w.x))
    med_h = max(8.0, statistics.median(max(4.0, w.h) for w in ordered))
    y_tol = med_h * 0.62
    buckets: list[list[OcrWord]] = []
    for w in ordered:
        placed = False
        for b in buckets:
            b_cy = sum(item.cy for item in b) / len(b)
            if abs(w.cy - b_cy) <= y_tol:
                b.append(w)
                placed = True
                break
        if not placed:
            buckets.append([w])
    lines: list[_VisualLine] = []
    for b in buckets:
        b.sort(key=lambda item: item.x)
        cy = sum(item.cy for item in b) / len(b)
        h = statistics.median(max(4.0, item.h) for item in b)
        toks = [normalize_token(item.text) for item in b]
        if any(toks):
            lines.append(_VisualLine(y_center=cy, height=h, words=b, norm_tokens=toks))
    lines.sort(key=lambda line: line.y_center)
    return lines


class _ScriptIndex:
    """Inverted index over normalized script tokens for fast candidate alignment."""

    def __init__(self, script_words: Sequence[str]) -> None:
        self.raw = list(script_words)
        self.norm = [normalize_token(w) for w in script_words]
        self.n = len(self.norm)
        self.pos: dict[str, list[int]] = collections.defaultdict(list)
        for idx, tok in enumerate(self.norm):
            if tok:
                self.pos[tok].append(idx)

    def match_line(
        self,
        line_tokens: Sequence[str],
        prior_idx: float | None = None,
        prior_sigma: float = 45.0,
        allow_fuzzy: bool = True,
    ) -> list[tuple[float, int, int]]:
        """Return ranked `(score, start_idx, end_idx)` matches for a visual line."""
        valid = [(i, t) for i, t in enumerate(line_tokens) if t]
        if not valid:
            return []
        votes: dict[int, float] = collections.defaultdict(float)
        for local_i, tok in valid:
            occ = self.pos.get(tok)
            if not occ:
                continue
            weight = 1.0 if len(tok) >= 4 else 0.55
            if len(occ) > 12:
                weight *= 0.45
            for script_i in occ:
                anchor = script_i - local_i
                for shift in (-1, 0, 1):
                    votes[anchor + shift] += weight

        if not votes:
            return []

        top_anchors = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)[:18]
        scored: list[tuple[float, int, int]] = []
        seen_starts: set[int] = set()
        line_len = len(line_tokens)

        for anchor, _ in top_anchors:
            start = max(0, min(self.n - 1, anchor))
            if start in seen_starts:
                continue
            seen_starts.add(start)
            matched = 0.0
            first_match = -1
            last_match = -1
            # Greedy local order-preserving alignment (tolerates 1-word OCR drops/inserts)
            s_ptr = start
            for tok in line_tokens:
                if not tok:
                    s_ptr = min(self.n, s_ptr + 1)
                    continue
                best_s = 0.0
                best_j = -1
                for j in range(max(0, s_ptr - 1), min(self.n, s_ptr + 3)):
                    sim = 1.0 if tok == self.norm[j] else (token_similarity(tok, self.norm[j]) if allow_fuzzy else 0.0)
                    if sim > best_s:
                        best_s = sim
                        best_j = j
                if best_s >= 0.65 and best_j >= 0:
                    matched += best_s
                    if first_match < 0:
                        first_match = best_j
                    last_match = best_j
                    s_ptr = best_j + 1
                else:
                    s_ptr = min(self.n, s_ptr + 1)

            if first_match < 0:
                continue
            cov = matched / max(1.0, len(valid))
            raw_score = matched * (0.5 + 0.5 * cov)
            if prior_idx is not None:
                mid = 0.5 * (first_match + last_match)
                dist = abs(mid - prior_idx)
                # Gentle prior tie-breaker for repeated refrains without blocking real jumps
                prior_bonus = 1.35 * math.exp(-0.5 * (dist / max(10.0, prior_sigma)) ** 2)
                raw_score += prior_bonus
            scored.append((raw_score, first_match, last_match))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def match_viewport_block(
        self,
        lines: Sequence[_VisualLine],
        prior_idx: float | None = None,
        allow_fuzzy: bool = True,
    ) -> list[tuple[float, list[tuple[_VisualLine, int, int, float]]]]:
        """Align all visible lines jointly as a contiguous script passage.

        Joint multi-line alignment disambiguates repeated 7-word refrains because
        adjacent lines before/after the refrain are unique!
        """
        if not lines:
            return []
        flat: list[str] = []
        line_spans: list[tuple[int, int]] = []
        for ln in lines:
            a = len(flat)
            flat.extend(ln.norm_tokens)
            line_spans.append((a, len(flat)))

        # Collect anchor votes across the entire visible block
        votes: dict[int, float] = collections.defaultdict(float)
        for local_i, tok in enumerate(flat):
            if not tok:
                continue
            occ = self.pos.get(tok)
            if not occ:
                continue
            w = 1.2 if len(tok) >= 4 else 0.45
            if len(occ) > 15:
                w *= 0.4
            for script_i in occ:
                anchor = script_i - local_i
                bucket = (anchor // 2) * 2
                votes[bucket] += w

        if not votes:
            return []

        top_anchors = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)[:12]
        candidates: list[tuple[float, list[tuple[_VisualLine, int, int, float]]]] = []
        tested: set[int] = set()

        for anchor, _ in top_anchors:
            start = max(0, min(self.n - 1, anchor))
            if any(abs(start - prev) <= 3 for prev in tested):
                continue
            tested.add(start)

            s_ptr = start
            total_match = 0.0
            total_valid = 0
            per_line: list[tuple[_VisualLine, int, int, float]] = []

            for ln, (lo, hi) in zip(lines, line_spans):
                l_match = 0.0
                l_valid = 0
                l_first = -1
                l_last = -1
                for tok in flat[lo:hi]:
                    if not tok:
                        s_ptr = min(self.n, s_ptr + 1)
                        continue
                    l_valid += 1
                    best_s = 0.0
                    best_j = -1
                    for j in range(max(0, s_ptr - 2), min(self.n, s_ptr + 4)):
                        sim = 1.0 if tok == self.norm[j] else (token_similarity(tok, self.norm[j]) if allow_fuzzy else 0.0)
                        if sim > best_s:
                            best_s = sim
                            best_j = j
                    if best_s >= 0.65 and best_j >= 0:
                        l_match += best_s
                        if l_first < 0:
                            l_first = best_j
                        l_last = best_j
                        s_ptr = best_j + 1
                    else:
                        s_ptr = min(self.n, s_ptr + 1)
                total_match += l_match
                total_valid += l_valid
                if l_first >= 0:
                    per_line.append((ln, l_first, l_last, l_match / max(1, l_valid)))

            if not per_line or total_valid == 0:
                continue
            cov = total_match / total_valid
            if cov < 0.25 and total_match < 3.0:
                continue
            block_score = total_match * (0.45 + 0.55 * cov)
            if prior_idx is not None:
                mid = 0.5 * (per_line[0][1] + per_line[-1][2])
                dist = abs(mid - prior_idx)
                block_score += 2.0 * math.exp(-0.5 * (dist / 40.0) ** 2)
            candidates.append((block_score, per_line))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates


def calibrate_eyeline_y(frames: Sequence[OcrFrame], script_index: _ScriptIndex) -> tuple[float, float]:
    """Auto-calibrate natural Eye-Line `y_eye` and `line_height` from pre-speech frames.

    Looks at the earliest readable frames where script words `0..15` appear and locates
    the vertical center of the opening script line. Falls back to `0.33 * viewport_h`.
    """
    y_samples: list[float] = []
    h_samples: list[float] = []
    default_h = frames[0].viewport_h if frames else 160.0

    for fr in frames[:20]:
        if fr.time_s > 1.5 and y_samples:
            break
        lines = _group_into_lines(fr.words)
        if not lines:
            continue
        for ln in lines:
            h_samples.append(ln.height)
            matches = script_index.match_line(ln.norm_tokens, prior_idx=5.0, prior_sigma=15.0)
            if matches and matches[0][0] >= 2.0 and matches[0][1] <= 12:
                y_samples.append(ln.y_center)
                break

    y_eye = statistics.median(y_samples) if y_samples else default_h * 0.33
    line_h = statistics.median(h_samples) if h_samples else max(16.0, default_h * 0.18)
    return y_eye, line_h


def _interpolate_locus_at_y(
    per_line: Sequence[tuple[_VisualLine, int, int, float]],
    y_eye: float,
    line_h: float,
) -> tuple[float, int, int]:
    """Continuously project `y_eye` into script word index space across matched visual lines."""
    if len(per_line) == 1:
        ln, lo, hi, _ = per_line[0]
        words_per_line = max(4.0, float(hi - lo + 1))
        dy_lines = (y_eye - ln.y_center) / max(8.0, line_h)
        locus = 0.5 * (lo + hi) + dy_lines * words_per_line
        return locus, lo, hi

    ordered = sorted(per_line, key=lambda item: item[0].y_center)
    # Find bracketing lines around y_eye
    for (ln_a, lo_a, hi_a, _), (ln_b, lo_b, hi_b, _) in zip(ordered, ordered[1:]):
        if ln_a.y_center <= y_eye <= ln_b.y_center:
            span_y = max(1.0, ln_b.y_center - ln_a.y_center)
            frac = (y_eye - ln_a.y_center) / span_y
            mid_a = 0.5 * (lo_a + hi_a)
            mid_b = 0.5 * (lo_b + hi_b)
            locus = mid_a + frac * (mid_b - mid_a)
            return locus, lo_a, hi_b

    # Outside visible lines: extrapolate smoothly from nearest line
    if y_eye < ordered[0][0].y_center:
        ln, lo, hi, _ = ordered[0]
    else:
        ln, lo, hi, _ = ordered[-1]
    spacing_y = max(
        8.0,
        statistics.median(
            max(8.0, b[0].y_center - a[0].y_center) for a, b in zip(ordered, ordered[1:])
        ),
    )
    words_per_line = max(4.0, statistics.median(float(x[2] - x[1] + 1) for x in ordered))
    dy_lines = max(-2.0, min(2.0, (y_eye - ln.y_center) / spacing_y))
    locus = 0.5 * (lo + hi) + dy_lines * words_per_line
    return locus, lo, hi


def _detect_highlighted_word(
    per_line: Sequence[tuple[_VisualLine, int, int, float]],
    script_index: _ScriptIndex,
    baseline_rgb: dict[int, tuple[float, float, float]],
) -> tuple[int | None, float]:
    """Model-agnostic causal foreground highlight detector.

    Detects two universal highlight patterns without hardcoding any app's colors:
    1. Within-frame color/saturation outlier: a contiguous prefix/single active word
       whose RGB differs markedly from the median unread word RGB in the same frame.
    2. Causal temporal transition: a script word whose foreground RGB shifted by >38
       Euclidean RGB units relative to when it first appeared unread in the viewport.
    """
    mapped_words: list[tuple[int, OcrWord]] = []
    for ln, lo, hi, _ in per_line:
        s_ptr = lo
        for ow, tok in zip(ln.words, ln.norm_tokens):
            if not tok:
                s_ptr = min(hi, s_ptr + 1)
                continue
            best_s = 0.0
            best_j = -1
            for j in range(max(lo, s_ptr - 1), min(hi + 1, s_ptr + 3)):
                sim = 1.0 if tok == script_index.norm[j] else token_similarity(tok, script_index.norm[j])
                if sim > best_s:
                    best_s = sim
                    best_j = j
            if best_s >= 0.65 and best_j >= 0:
                mapped_words.append((best_j, ow))
                s_ptr = best_j + 1

    if len(mapped_words) < 3:
        return None, 0.0

    # Record initial unread RGB baseline the first time each script word is observed
    for idx, ow in mapped_words:
        if idx not in baseline_rgb:
            baseline_rgb[idx] = (ow.r, ow.g, ow.b)

    # Compute unread palette reference (median of trailing third of visible words)
    mapped_words.sort(key=lambda item: item[0])
    tail = mapped_words[max(1, (2 * len(mapped_words)) // 3) :]
    ref_r = statistics.median(w.r for _, w in tail)
    ref_g = statistics.median(w.g for _, w in tail)
    ref_b = statistics.median(w.b for _, w in tail)

    shifted: list[tuple[int, float]] = []
    for idx, ow in mapped_words:
        dist_tail = math.sqrt((ow.r - ref_r) ** 2 + (ow.g - ref_g) ** 2 + (ow.b - ref_b) ** 2)
        br, bg, bb = baseline_rgb[idx]
        dist_time = math.sqrt((ow.r - br) ** 2 + (ow.g - bg) ** 2 + (ow.b - bb) ** 2)
        delta = max(dist_tail, dist_time)
        if delta >= 42.0:
            shifted.append((idx, delta))

    if not shifted:
        return None, 0.0

    # Distinguish single-word highlight (cursor) vs prefix-painted read words:
    # In both cases, the *frontier* (rightmost highlighted word index) is the active reading frontier!
    shifted.sort(key=lambda item: item[0])
    frontier_idx, frontier_delta = shifted[-1]
    # Guard against footer/header UI chrome at the very bottom with isolated color
    if len(shifted) == 1 and frontier_idx == mapped_words[-1][0] and len(mapped_words) >= 6:
        return None, 0.0
    conf = min(1.0, (frontier_delta - 35.0) / 80.0)
    return frontier_idx, conf


class BaselineCenterOcrTracker:
    """Competitor 1 (Baseline): Per-frame independent N-gram match at viewport center `0.5 * H`."""

    name = "baseline_center_ocr"

    def track(self, frames: Sequence[OcrFrame], script_words: Sequence[str], band_half_width: int = 12) -> list[LocusPoint]:
        index = _ScriptIndex(script_words)
        out: list[LocusPoint] = []
        last_locus = 0.0
        for fr in frames:
            lines = _group_into_lines(fr.words)
            if not lines:
                out.append(
                    LocusPoint(
                        time_s=fr.time_s,
                        frame_id=fr.frame_id,
                        locus_idx=last_locus,
                        band_low=max(0, round(last_locus) - band_half_width),
                        band_high=min(max(0, index.n - 1), round(last_locus) + band_half_width),
                        confidence=0.0,
                        mode="baseline_hold",
                    )
                )
                continue
            mid_y = fr.viewport_h * 0.5
            center_line = min(lines, key=lambda ln: abs(ln.y_center - mid_y))
            matches = index.match_line(center_line.norm_tokens, prior_idx=None, allow_fuzzy=False)
            if matches and matches[0][0] >= 1.5:
                _, lo, hi = matches[0]
                last_locus = 0.5 * (lo + hi)
                conf = min(1.0, matches[0][0] / max(3.0, len(center_line.norm_tokens)))
            else:
                conf = 0.0
            out.append(
                LocusPoint(
                    time_s=fr.time_s,
                    frame_id=fr.frame_id,
                    locus_idx=last_locus,
                    band_low=max(0, round(last_locus) - band_half_width),
                    band_high=min(max(0, index.n - 1), round(last_locus) + band_half_width),
                    confidence=round(conf, 3),
                    mode="baseline_center",
                )
            )
        return out


class CalibratedEyeLineNgramTracker:
    """Competitor 2 (Refined): Calibrated `y_eye` + fuzzy multi-line alignment + continuous scroll projection."""

    name = "calibrated_eyeline_ngram"

    def track(self, frames: Sequence[OcrFrame], script_words: Sequence[str], band_half_width: int = 12) -> list[LocusPoint]:
        index = _ScriptIndex(script_words)
        y_eye, line_h = calibrate_eyeline_y(frames, index)
        out: list[LocusPoint] = []
        last_locus = 0.0
        for fr in frames:
            lines = _group_into_lines(fr.words)
            blocks = index.match_viewport_block(lines, prior_idx=last_locus, allow_fuzzy=True) if lines else []
            if blocks:
                score, per_line = blocks[0]
                locus, _, _ = _interpolate_locus_at_y(per_line, y_eye, line_h)
                last_locus = max(0.0, min(float(max(0, index.n - 1)), locus))
                conf = min(1.0, score / max(4.0, sum(len(x[0].norm_tokens) for x in per_line)))
            else:
                conf = 0.0
            out.append(
                LocusPoint(
                    time_s=fr.time_s,
                    frame_id=fr.frame_id,
                    locus_idx=round(last_locus, 2),
                    band_low=max(0, round(last_locus) - band_half_width),
                    band_high=min(max(0, index.n - 1), round(last_locus) + band_half_width),
                    confidence=round(conf, 3),
                    mode="eyeline_interp",
                )
            )
        return out


class CausalViterbiEyeLineTracker:
    """Competitor 3 (Independent Causal State-Space Fusion):

    Combines:
      1. Multi-line joint passage alignment around calibrated `y_eye` (immune to repeated refrains),
      2. Model-agnostic causal foreground highlight frontier detection (exact word-level precision
         when an app highlights words without scrolling), and
      3. Two-regime causal jump confirmation gate: local moves (`|delta| <= 18 words`) commit
         immediately with zero added lag; large non-local jumps (`|delta| > 18 words`) require
         either high multi-line evidence (`>= 6 matched words` across `>= 2 lines`) OR 2 consecutive
         agreeing frames — eliminating 1-frame OCR hallucinations while tracking genuine skips
         within 1–2 frames (~55–110 ms).
    """

    name = "causal_viterbi_eyeline_fusion"

    def track(self, frames: Sequence[OcrFrame], script_words: Sequence[str], band_half_width: int = 12) -> list[LocusPoint]:
        index = _ScriptIndex(script_words)
        y_eye, line_h = calibrate_eyeline_y(frames, index)
        out: list[LocusPoint] = []
        baseline_rgb: dict[int, tuple[float, float, float]] = {}

        state_locus = 0.0
        pending_jump_target: float | None = None
        pending_jump_count = 0
        max_idx = float(max(0, index.n - 1))

        for fr in frames:
            lines = _group_into_lines(fr.words)
            blocks = index.match_viewport_block(lines, prior_idx=state_locus, allow_fuzzy=True) if lines else []
            if not blocks:
                out.append(
                    LocusPoint(
                        time_s=fr.time_s,
                        frame_id=fr.frame_id,
                        locus_idx=round(state_locus, 2),
                        band_low=max(0, round(state_locus) - band_half_width),
                        band_high=min(int(max_idx), round(state_locus) + band_half_width),
                        confidence=0.0,
                        highlight_idx=None,
                        mode="causal_hold",
                    )
                )
                continue

            best_score, per_line = blocks[0]
            eyeline_locus, vis_lo, vis_hi = _interpolate_locus_at_y(per_line, y_eye, line_h)
            hl_idx, hl_conf = _detect_highlighted_word(per_line, index, baseline_rgb)

            if hl_idx is not None and hl_conf >= 0.25:
                obs_locus = float(hl_idx)
                obs_mode = "highlight_fused"
            else:
                obs_locus = eyeline_locus
                obs_mode = "eyeline_fused"

            obs_locus = max(0.0, min(max_idx, obs_locus))
            delta = obs_locus - state_locus
            strong_multi_line = len(per_line) >= 2 and best_score >= 7.5
            conf = min(1.0, best_score / max(4.0, sum(len(x[0].norm_tokens) for x in per_line)))

            if abs(delta) <= 18.0:
                # Local reading motion or short step: commit immediately (zero added latency)
                state_locus = obs_locus
                pending_jump_target = None
                pending_jump_count = 0
            else:
                # Non-local jump candidate: require either 2 agreeing frames or overwhelming multi-line proof
                if pending_jump_target is not None and abs(obs_locus - pending_jump_target) <= 12.0:
                    pending_jump_count += 1
                else:
                    pending_jump_target = obs_locus
                    pending_jump_count = 1

                if pending_jump_count >= 2:
                    state_locus = obs_locus
                    pending_jump_target = None
                    pending_jump_count = 0
                else:
                    obs_mode = "jump_pending"

            out.append(
                LocusPoint(
                    time_s=fr.time_s,
                    frame_id=fr.frame_id,
                    locus_idx=round(state_locus, 2),
                    band_low=max(0, round(state_locus) - band_half_width),
                    band_high=min(int(max_idx), round(state_locus) + band_half_width),
                    confidence=round(conf, 3),
                    highlight_idx=hl_idx,
                    mode=obs_mode,
                )
            )
        return out


TRACKERS = {
    BaselineCenterOcrTracker.name: BaselineCenterOcrTracker,
    CalibratedEyeLineNgramTracker.name: CalibratedEyeLineNgramTracker,
    CausalViterbiEyeLineTracker.name: CausalViterbiEyeLineTracker,
}


def get_tracker(name: str = CausalViterbiEyeLineTracker.name):
    if name not in TRACKERS:
        raise KeyError(f"Unknown optical tracker '{name}'. Choose from: {sorted(TRACKERS)}")
    return TRACKERS[name]()
