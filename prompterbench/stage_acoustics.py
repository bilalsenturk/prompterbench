"""PrompterBench-Stage-v3 Acoustic Realism & International Symbols Suite Builder (Pillar 3).

Pure-Python 48 kHz mono DSP generator (zero external scipy/numpy dependencies):
  - `S01_auditorium_reverb_rt60`: conference-hall reverberation (Schroeder comb+allpass, RT60=0.65s)
  - `S02_stage_noise_applause_pause`: +10 dB HVAC rumble + loud audience applause/cough bursts
    injected specifically inside silent speaker pause windows to test false-advance immunity
  - `S03_international_symbols_keynote`: universal world currencies & scientific symbols read in English
    ($14,850,000.50, €71,99/mo, 1'250'000 CHF, 1.284.500 ₺, ±0.5%, ≈250 bps, 24.5 °C, ≤120 µs, §4.2)
"""

from __future__ import annotations

import array
import csv
import json
import math
import random
import shutil
import wave
from pathlib import Path

SAMPLE_RATE = 48000


def _read_wav_mono_f32(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sw}")
    ints = array.array("h")
    ints.frombytes(raw)
    if nch == 1:
        return [s / 32768.0 for s in ints], sr
    out = []
    for i in range(0, len(ints), nch):
        out.append(sum(ints[i : i + nch]) / (nch * 32768.0))
    return out, sr


def _write_wav_mono_f32(path: Path, samples: list[float], sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(x) for x in samples), default=1.0)
    scale = (0.92 / peak) if peak > 0.92 else 1.0
    pcm = array.array("h", (max(-32767, min(32767, int(x * scale * 32767.0))) for x in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _synth_voiced_syllable_track(words: list[tuple[str, float, float]], sr: int = SAMPLE_RATE, seed: int = 42) -> list[float]:
    """Deterministic speech-cadence vocal formant track when TTS/base WAV is unavailable."""
    rng = random.Random(seed)
    dur_s = (max(end for _, _, end in words) + 1.5) if words else 10.0
    n = int(dur_s * sr)
    buf = [0.0] * n
    for idx, (word, t0, t1) in enumerate(words):
        i0 = max(0, int(t0 * sr))
        i1 = min(n, int(t1 * sr))
        if i1 <= i0:
            continue
        f0 = 128.0 + 26.0 * math.sin(idx * 0.43) + rng.uniform(-6.0, 6.0)
        f1 = 540.0 + (hash(word) % 240)
        f2 = 1480.0 + (hash(word) % 520)
        length = i1 - i0
        for k in range(length):
            t = k / sr
            env = math.sin(math.pi * k / max(1, length)) ** 0.7
            val = (
                0.42 * math.sin(2.0 * math.pi * f0 * t)
                + 0.25 * math.sin(2.0 * math.pi * f1 * t)
                + 0.14 * math.sin(2.0 * math.pi * f2 * t)
            )
            buf[i0 + k] += 0.45 * env * val
    return buf


def apply_auditorium_reverb(
    samples: list[float],
    sr: int = SAMPLE_RATE,
    rt60_s: float = 0.65,
    wet: float = 0.34,
) -> list[float]:
    """Fast Schroeder 4-parallel-comb reverberator simulating a conference hall (RT60=0.65s)."""
    n = len(samples)
    if n == 0:
        return []
    # Prime-like delay lengths in samples (~29.7ms, 37.1ms, 41.1ms, 43.7ms)
    delays = [int(sr * d) for d in (0.0297, 0.0371, 0.0411, 0.0437)]
    wet_acc = [0.0] * n
    for d in delays:
        if d <= 0:
            continue
        g = 10.0 ** (-3.0 * (d / float(sr)) / max(0.1, rt60_s))
        comb = [0.0] * n
        for i in range(n):
            y = samples[i] + (g * comb[i - d] if i >= d else 0.0)
            comb[i] = y
            wet_acc[i] += 0.25 * y
    dry = 1.0 - wet
    return [dry * samples[i] + wet * wet_acc[i] for i in range(n)]


def apply_stage_noise_and_applause(
    samples: list[float],
    sr: int = SAMPLE_RATE,
    snr_db: float = 10.0,
    applause_windows: list[tuple[float, float]] | None = None,
    seed: int = 20261208,
) -> list[float]:
    """Mix calibrated HVAC room rumble (+10 dB SNR) + loud applause/cough bursts inside pause windows."""
    n = len(samples)
    if n == 0:
        return []
    rng = random.Random(seed)
    sig_rms = math.sqrt(sum(x * x for x in samples) / max(1, n)) or 0.1
    noise_target_rms = sig_rms / (10.0 ** (snr_db / 20.0))

    # Generate brown/pink-filtered HVAC rumble
    hvac = [0.0] * n
    lp = 0.0
    for i in range(n):
        w = rng.uniform(-1.0, 1.0)
        lp = 0.92 * lp + 0.08 * w
        hvac[i] = lp + 0.18 * math.sin(2.0 * math.pi * 60.0 * (i / sr))
    h_rms = math.sqrt(sum(x * x for x in hvac) / max(1, n)) or 1.0
    h_gain = noise_target_rms / h_rms

    out = [samples[i] + h_gain * hvac[i] for i in range(n)]

    # Inject loud non-speech applause & cough transients inside pause windows (should NOT advance teleprompter!)
    for t0, t1 in applause_windows or []:
        i0 = max(0, int(t0 * sr))
        i1 = min(n, int(t1 * sr))
        span = max(1, i1 - i0)
        amp = sig_rms * 1.15
        for k in range(span):
            t = k / sr
            env = math.sin(math.pi * k / span) ** 0.6
            clap_mod = 0.55 + 0.45 * abs(math.sin(2.0 * math.pi * 11.5 * t))
            burst = rng.uniform(-1.0, 1.0) * env * clap_mod * amp
            out[i0 + k] += burst
    return out


INTERNATIONAL_SYMBOLS_SCRIPT = (
    "Good afternoon everyone and welcome to our global quarterly systems briefing. "
    "Across twenty four regional hubs, annual recurring revenue reached $14,850,000.50 "
    "while European enterprise seats normalized at €71,99/mo with Swiss treasury reserves "
    "holding 1'250'000 CHF and Turkish partner settlements totaling 1.284.500 ₺ in local reporting. "
    "PAUSE_MARKER "
    "Let us review our physical telemetry tolerance bounds before opening questions. "
    "Core alignment variance stayed within ±0.5% across forty eight kilohertz virtual cables, "
    "treasury yield spreads compressed by ≈250 bps, thermal chambers held steady at 24.5 °C, "
    "median audio callback jitter remained ≤120 µs, and full compliance audits follow §4.2 of the open specification. "
    "Thank you for verifying every single numeral and symbol on screen with zero dropped lines."
)


def _build_symbol_scenario(out_dir: Path, sr: int = SAMPLE_RATE) -> dict:
    sc_dir = out_dir / "S03_international_symbols_keynote"
    sc_dir.mkdir(parents=True, exist_ok=True)
    raw_tokens = INTERNATIONAL_SYMBOLS_SCRIPT.split()
    display_words: list[str] = []
    truth_tuples: list[tuple[str, float, float]] = []
    events: list[dict] = []

    t_cur = 0.8
    for tok in raw_tokens:
        if tok == "PAUSE_MARKER":
            pause_start = t_cur
            t_cur += 4.5
            events.append(
                {
                    "type": "pause",
                    "start_s": round(pause_start, 3),
                    "end_s": round(t_cur, 3),
                    "next_word_time": round(t_cur, 3),
                    "word_index": len(display_words),
                    "note": "4.5s dramatic pause between financial symbols and scientific tolerances",
                }
            )
            continue
        # Longer spoken duration for dense currency/numeric tokens (spoken in English)
        word_dur = 0.95 if any(ch.isdigit() for ch in tok) else 0.34
        truth_tuples.append((tok, t_cur, t_cur + word_dur * 0.88))
        display_words.append(tok)
        t_cur += word_dur

    text_clean = " ".join(display_words)
    (sc_dir / "text.txt").write_text(text_clean + "\n", encoding="utf-8")

    with (sc_dir / "truth.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["display_index", "word", "start_s", "end_s", "flags"])
        for idx, (word, t0, t1) in enumerate(truth_tuples):
            flag = "symbol_numeral" if any(c in word for c in "$€£₺±≈°≤§0123456789") else ""
            w.writerow([idx, word, f"{t0:.3f}", f"{t1:.3f}", flag])

    (sc_dir / "events.json").write_text(json.dumps({"scenario_id": "S03_international_symbols_keynote", "events": events}, indent=2) + "\n", encoding="utf-8")
    samples = _synth_voiced_syllable_track(truth_tuples, sr=sr, seed=20261208)
    _write_wav_mono_f32(sc_dir / "voice.wav", samples, sr=sr)
    return {
        "id": "S03_international_symbols_keynote",
        "duration": round(len(samples) / float(sr), 2),
        "word_count": len(display_words),
        "acoustic_profile": "clean_english_universal_symbols",
    }


def _copy_and_transform_base(
    base_sc_dir: Path | None,
    dst_dir: Path,
    scenario_id: str,
    transform_fn,
    acoustic_profile: str,
) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if base_sc_dir and (base_sc_dir / "voice.wav").is_file():
        samples, sr = _read_wav_mono_f32(base_sc_dir / "voice.wav")
        shutil.copy2(base_sc_dir / "text.txt", dst_dir / "text.txt")
        shutil.copy2(base_sc_dir / "truth.tsv", dst_dir / "truth.tsv")
        ev_raw = json.loads((base_sc_dir / "events.json").read_text(encoding="utf-8"))
        ev_raw["scenario_id"] = scenario_id
        ev_raw["acoustic_profile"] = acoustic_profile
        (dst_dir / "events.json").write_text(json.dumps(ev_raw, indent=2) + "\n", encoding="utf-8")
        events_list = ev_raw.get("events") or []
        words_count = len((dst_dir / "text.txt").read_text(encoding="utf-8").split())
    else:
        # Standalone deterministic synthetic speech track with 2 dramatic pauses
        sr = SAMPLE_RATE
        script = (
            "Welcome to the live auditorium acoustic stress benchmark for real time teleprompter tracking. "
            "Speakers frequently pause during applause or room reverberation while standing on stage. "
            "PAUSE_1 "
            "When the audience claps or coughs during silence the reading band must remain completely stationary "
            "without scrolling forward prematurely into upcoming paragraphs. "
            "PAUSE_2 "
            "Once speech resumes cleanly the eye line should track forward smoothly at natural presentation speed."
        )
        toks = script.split()
        words: list[str] = []
        tuples: list[tuple[str, float, float]] = []
        events_list = []
        t_cur = 0.8
        for tok in toks:
            if tok.startswith("PAUSE_"):
                ps = t_cur
                t_cur += 5.0
                events_list.append({"type": "pause", "start_s": round(ps, 3), "end_s": round(t_cur, 3), "next_word_time": round(t_cur, 3), "word_index": len(words)})
                continue
            tuples.append((tok, t_cur, t_cur + 0.32))
            words.append(tok)
            t_cur += 0.38
        (dst_dir / "text.txt").write_text(" ".join(words) + "\n", encoding="utf-8")
        with (dst_dir / "truth.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["display_index", "word", "start_s", "end_s", "flags"])
            for i, (wd, t0, t1) in enumerate(tuples):
                w.writerow([i, wd, f"{t0:.3f}", f"{t1:.3f}", ""])
        (dst_dir / "events.json").write_text(
            json.dumps({"scenario_id": scenario_id, "acoustic_profile": acoustic_profile, "events": events_list}, indent=2) + "\n",
            encoding="utf-8",
        )
        samples = _synth_voiced_syllable_track(tuples, sr=sr, seed=hash(scenario_id) & 0xFFFF)
        words_count = len(words)

    transformed = transform_fn(samples, sr, events_list)
    _write_wav_mono_f32(dst_dir / "voice.wav", transformed, sr=sr)
    return {
        "id": scenario_id,
        "duration": round(len(transformed) / float(sr), 2),
        "word_count": words_count,
        "acoustic_profile": acoustic_profile,
    }


def build_stage_v3_dataset(out_dir: Path, base_public_v1_dir: Path | None = None) -> dict:
    """Build PrompterBench-Stage-v3 (Auditorium Reverb, Stage Noise + Applause Pause, International Symbols)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p02_dir = (base_public_v1_dir / "P02_dramatic_pauses") if base_public_v1_dir else None

    s01 = _copy_and_transform_base(
        p02_dir,
        out_dir / "S01_auditorium_reverb_rt60",
        "S01_auditorium_reverb_rt60",
        lambda sig, sr, _ev: apply_auditorium_reverb(sig, sr=sr, rt60_s=0.65, wet=0.34),
        "auditorium_reverb_rt60_0.65s",
    )

    def _noise_applause(sig: list[float], sr: int, evs: list[dict]) -> list[float]:
        wins = []
        for ev in evs:
            if "pause" in str(ev.get("type") or ev.get("kind") or "").lower():
                t0 = float(ev.get("start_s", 0.0)) + 0.8
                t1 = float(ev.get("next_word_time") or ev.get("end_s") or (t0 + 2.0)) - 0.6
                if t1 > t0 + 0.5:
                    wins.append((t0, min(t1, t0 + 2.2)))
        if not wins:
            wins = [(6.0, 8.0)]
        return apply_stage_noise_and_applause(sig, sr=sr, snr_db=10.0, applause_windows=wins)

    s02 = _copy_and_transform_base(
        p02_dir,
        out_dir / "S02_stage_noise_applause_pause",
        "S02_stage_noise_applause_pause",
        _noise_applause,
        "hvac_snr10db_plus_pause_applause",
    )

    s03 = _build_symbol_scenario(out_dir)

    manifest = {
        "suite": "PrompterBench-Stage-v3",
        "sampleRate": SAMPLE_RATE,
        "scenarios": [s01, s02, s03],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
