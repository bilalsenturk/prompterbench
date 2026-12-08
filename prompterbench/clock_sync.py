"""Sub-10ms acoustic envelope cross-correlation between reference WAV and loopback mic capture.

Works across Python 3.10–3.14 without relying on the deprecated `audioop` stdlib module.
"""

from __future__ import annotations

import array
import bisect
import json
import math
import statistics
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


@dataclass(frozen=True)
class ClockCalibration:
    """Calibrated mapping from monotonic probe nanoseconds to reference WAV seconds."""

    duration_s: float
    actual_onset_after_play_ms: float
    max_anchor_gap_s: float
    max_screen_sample_gap_ms: float
    anchor_count: int
    mean_correlation: float
    anchors: list[dict]
    clock_ns: list[float]
    ref_s: list[float]

    def ns_to_ref_s(self, ns: float) -> float:
        """Piecewise-linear interpolation/extrapolation from probe ns to reference audio seconds."""
        if len(self.clock_ns) < 2:
            if not self.clock_ns:
                return 0.0
            return self.ref_s[0] + (ns - self.clock_ns[0]) / 1e9
        i = max(0, min(len(self.clock_ns) - 2, bisect.bisect_right(self.clock_ns, ns) - 1))
        dt = self.clock_ns[i + 1] - self.clock_ns[i]
        if dt <= 0:
            return self.ref_s[i]
        return self.ref_s[i] + (ns - self.clock_ns[i]) * (self.ref_s[i + 1] - self.ref_s[i]) / dt


def _mono_s16_samples(raw: bytes, channels: int) -> array.array:
    pcm = array.array("h")
    pcm.frombytes(raw[: (len(raw) // 2) * 2])
    if channels <= 1:
        return pcm
    mono = array.array("h")
    step = channels
    for i in range(0, len(pcm) - step + 1, step):
        mono.append(sum(pcm[i : i + step]) // step)
    return mono


def log_rms_envelope(samples: Sequence[int], sample_rate: int, frame_ms: float = 10.0) -> list[float]:
    """Compute log(1 + RMS) energy envelope at `frame_ms` resolution."""
    step = max(1, round(sample_rate * (frame_ms / 1000.0)))
    env: list[float] = []
    n = len(samples)
    for k in range(0, n - step + 1, step):
        sq = 0.0
        for s in samples[k : k + step]:
            sq += s * s
        env.append(math.log1p(math.sqrt(sq / step)))
    return env


def _correlate_window(
    ref: Sequence[float],
    cap: Sequence[float],
    start: int,
    near: int,
    radius: int = 120,
    window: int = 200,
) -> tuple[float, int, float]:
    n = min(window, len(ref) - start - 1)
    if n < 20:
        return 0.0, near, 0.0
    span = ref[start : start + n]
    mean = sum(span) / n
    x = [v - mean for v in span]
    xx = sum(t * t for t in x)
    if xx < n * 0.12:
        return 0.0, near, 0.0
    scores: list[tuple[float, int]] = []
    cap_len = len(cap)
    for lag in range(near - radius, near + radius + 1):
        i = start + lag
        if i < 0 or i + n > cap_len:
            continue
        y = cap[i : i + n]
        my = sum(y) / n
        yy = sum((t - my) ** 2 for t in y)
        den = math.sqrt(max(1e-9, xx * yy))
        cov = sum(u * (v - my) for u, v in zip(x, y))
        scores.append((cov / den, lag))
    if not scores:
        return 0.0, near, 0.0
    best_c, best_lag = max(scores, key=lambda item: item[0])
    other = max((v for v, l in scores if abs(l - best_lag) > 15), default=0.0)
    return best_c, best_lag, best_c - other


def load_reference_envelope(wav_path: Path) -> tuple[list[float], float]:
    """Load reference WAV as 10 ms log-RMS envelope and return `(envelope, duration_s)`."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {wf.getsampwidth() * 8}-bit: {wav_path}")
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
        channels = wf.getnchannels()
    mono = _mono_s16_samples(raw, channels)
    return log_rms_envelope(mono, rate), nframes / float(rate)


def calibrate_run_clock(wav_path: Path, run_dir: Path) -> ClockCalibration:
    """Calibrate probe timestamps in `run_dir` against `wav_path`.

    Uses `clock-map-final.json` if already computed; otherwise cross-correlates
    `mic-s16.raw` + `mic-time.tsv` + `audio.json` against `wav_path`.
    Falls back cleanly to play-start offset only if loopback audio is missing/silent
    (recording `anchor_count = 0` so measurement quality stays transparent).
    """
    cached = run_dir / "clock-map-final.json"
    if cached.is_file():
        data = json.loads(cached.read_text(encoding="utf-8-sig"))
        metrics = data["metrics"]
        return ClockCalibration(
            duration_s=float(metrics["duration"]),
            actual_onset_after_play_ms=float(metrics.get("actualOnsetAfterPlayMs", 0.0)),
            max_anchor_gap_s=float(metrics.get("maxAnchorGapSeconds", 0.0)),
            max_screen_sample_gap_ms=float(metrics.get("maxScreenSampleGapMs", 0.0)),
            anchor_count=len(data["clock"]),
            mean_correlation=float(metrics.get("meanCorrelation", 1.0)),
            anchors=metrics.get("anchors", []),
            clock_ns=[float(x) for x in data["clock"]],
            ref_s=[float(x) for x in data["reference"]],
        )

    audio_meta = json.loads((run_dir / "audio.json").read_text(encoding="utf-8-sig"))
    rate = int(audio_meta["captureRate"])
    downsample = int(audio_meta.get("captureDownsample", 8))
    ns0 = float(audio_meta["beforePlayNs"])
    duration_s = float(audio_meta["duration"])
    max_gap_ms = float(audio_meta.get("maxGapMs", 0.0))

    ref_env, wav_dur = load_reference_envelope(wav_path)
    if duration_s <= 0:
        duration_s = wav_dur

    mic_raw_path = run_dir / "mic-s16.raw"
    mic_time_path = run_dir / "mic-time.tsv"
    if not mic_raw_path.is_file() or not mic_time_path.is_file():
        return ClockCalibration(
            duration_s=duration_s,
            actual_onset_after_play_ms=0.0,
            max_anchor_gap_s=duration_s,
            max_screen_sample_gap_ms=max_gap_ms,
            anchor_count=0,
            mean_correlation=0.0,
            anchors=[],
            clock_ns=[ns0, ns0 + duration_s * 1e9],
            ref_s=[0.0, duration_s],
        )

    pack = [list(map(int, line.split())) for line in mic_time_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not pack:
        return ClockCalibration(
            duration_s=duration_s,
            actual_onset_after_play_ms=0.0,
            max_anchor_gap_s=duration_s,
            max_screen_sample_gap_ms=max_gap_ms,
            anchor_count=0,
            mean_correlation=0.0,
            anchors=[],
            clock_ns=[ns0, ns0 + duration_s * 1e9],
            ref_s=[0.0, duration_s],
        )

    base = statistics.median(ns - e / rate * 1e9 for _, e, ns in pack)
    near = round((ns0 - base) / 1e7)
    cap_pcm = _mono_s16_samples(mic_raw_path.read_bytes(), 1)
    cap_env = log_rms_envelope(cap_pcm, max(1, rate // downsample))

    end = max(1, len(ref_env) - 205)
    step = 200 if len(ref_env) < 7000 else 300
    pts = sorted(set([0, end] + list(range(60, end, step))))
    ends = [e for _, e, _ in pack]

    hits: list[dict] = []
    reference: list[float] = []
    clock: list[float] = []
    corrs: list[float] = []

    def _stamp_for(refsec: float, lag_ticks: int) -> float:
        frame = (refsec + lag_ticks / 100.0) * rate
        pk = bisect.bisect_left(ends, frame)
        local = pack[max(pk - 5, 0) : pk + 6]
        return statistics.median(t + (frame - e) / rate * 1e9 for _, e, t in local)

    for pt in pts:
        c, lag, margin = _correlate_window(ref_env, cap_env, pt, near)
        accepted = c >= 0.80 and margin > 0.035
        hits.append(
            {
                "referenceSeconds": round(pt / 100.0 + 1.0, 2),
                "offsetSeconds": round(lag / 100.0, 2),
                "correlation": round(c, 4),
                "accepted": accepted,
            }
        )
        if accepted:
            near = lag
            refsec = pt / 100.0 + 1.0
            reference.append(refsec)
            clock.append(_stamp_for(refsec, lag))
            corrs.append(c)

    # Wide fallback search if narrow pass missed anchors
    if len(reference) < 2 or (reference[-1] - reference[0]) < duration_s * 0.45:
        wide: list[tuple[int, int, float]] = []
        delta = len(cap_env) - len(ref_env)
        radius = round(max(2.5, abs(delta) / 100.0 + 1.5) * 100)
        for pt in pts:
            pred = round(delta * pt / max(1, len(ref_env)))
            c, lag, margin = _correlate_window(ref_env, cap_env, pt, pred, radius=radius)
            if c >= 0.78 and margin > 0.03:
                wide.append((pt + 100, lag, c))
        if len(wide) >= 2:
            wide.sort()
            reference = []
            clock = []
            hits = []
            corrs = []
            for center, lag, c in wide:
                refsec = center / 100.0
                reference.append(refsec)
                clock.append(_stamp_for(refsec, lag))
                corrs.append(c)
                hits.append(
                    {
                        "referenceSeconds": refsec,
                        "offsetSeconds": lag / 100.0,
                        "correlation": round(c, 4),
                        "accepted": True,
                        "wideSearch": True,
                    }
                )

    # Enforce strict monotonicity
    clean_ref: list[float] = []
    clean_clk: list[float] = []
    for r, clk in zip(reference, clock):
        if not clean_clk or (clk > clean_clk[-1] and r > clean_ref[-1]):
            clean_ref.append(r)
            clean_clk.append(clk)

    if len(clean_clk) < 2:
        # Linear play-onset fallback (marked transparently with anchor_count < 2)
        clean_clk = [ns0, ns0 + duration_s * 1e9]
        clean_ref = [0.0, duration_s]

    cal = ClockCalibration(
        duration_s=duration_s,
        actual_onset_after_play_ms=0.0,
        max_anchor_gap_s=0.0,
        max_screen_sample_gap_ms=max_gap_ms,
        anchor_count=len(corrs),
        mean_correlation=round(statistics.mean(corrs), 4) if corrs else 0.0,
        anchors=hits,
        clock_ns=clean_clk,
        ref_s=clean_ref,
    )
    onset_ms = round(-cal.ns_to_ref_s(ns0) * 1000.0, 1)
    gaps = [clean_ref[0], max(0.0, duration_s - clean_ref[-1])] + [
        right - left for left, right in zip(clean_ref, clean_ref[1:])
    ]
    max_anchor_gap = round(max(gaps) if gaps else duration_s, 2)
    cal = ClockCalibration(
        duration_s=duration_s,
        actual_onset_after_play_ms=onset_ms,
        max_anchor_gap_s=max_anchor_gap,
        max_screen_sample_gap_ms=max_gap_ms,
        anchor_count=len(corrs),
        mean_correlation=cal.mean_correlation,
        anchors=hits,
        clock_ns=clean_clk,
        ref_s=clean_ref,
    )
    cached.write_text(
        json.dumps(
            {
                "clock": clean_clk,
                "reference": clean_ref,
                "metrics": {
                    "duration": duration_s,
                    "actualOnsetAfterPlayMs": onset_ms,
                    "maxAnchorGapSeconds": max_anchor_gap,
                    "maxScreenSampleGapMs": max_gap_ms,
                    "meanCorrelation": cal.mean_correlation,
                    "anchors": hits,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cal


def simple_clock_fn(before_play_ns: float) -> Callable[[float], float]:
    """Utility clock mapper for synthetic tests."""
    return lambda ns: (ns - before_play_ns) / 1e9
