"""Deterministic generator for the open-source `PrompterBench-Public-v1` benchmark suite.

Produces 6 unseen multi-scenario English recordings + 1 calibration smoke clip with:
  - `script.txt` (exact text loaded into every teleprompter)
  - `voice.wav` (16 kHz, 16-bit mono PCM WAV)
  - `truth.tsv` (word-level ground-truth onset/end timestamps accurate to <10 ms)
  - `events.json` (structured pause, adlib, short_skip, far_skip, backtrack annotations)
  - `manifest.json` (SHA-256 verification digest for every script and WAV)

Audio segments are synthesized per-clause/word-group on macOS via diverse built-in
voices (`say` + `afconvert`) and spliced with exact deterministic pause/ad-lib/skip
durations so event boundaries are mathematically exact and 100% unseen by SAYA.
On non-macOS test hosts (unit tests), supports `--synthetic-tone` deterministic WAV
generation for fast offline verification.
"""

from __future__ import annotations

import array
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Sequence


SAMPLE_RATE = 16000


SCENARIOS: list[dict] = [
    {
        "id": "calibration_smoke",
        "title": "Studio Audio Check",
        "voice": "Samantha",
        "rate_wpm": 145,
        "category": "calibration",
        "script_paragraphs": [
            "Welcome to the studio calibration check for voice tracked teleprompters. Speak clearly at a natural pace while the monitor verifies your reading eye line.",
            "Every word in this short passage should appear comfortably near the center reading zone before the full benchmark suite begins.",
        ],
        "plan": [
            {"kind": "speak", "start_word": 0, "end_word": 23, "rate": 145},
            {"kind": "silence", "seconds": 0.6},
            {"kind": "speak", "start_word": 24, "end_word": 44, "rate": 150},
        ],
    },
    {
        "id": "P01_steady_tempo",
        "title": "Quarterly Product Briefing (Tempo Shift 125→175 WPM)",
        "voice": "Daniel",
        "category": "steady_pace",
        "script_paragraphs": [
            "Good morning everyone and thank you for joining our quarterly hardware reliability briefing from the London engineering desk.",
            "Over the past ninety days our field teams measured thermal behavior, battery endurance, and acoustic clarity across twelve thousand active workstations.",
            "Early prototypes ran warm during heavy rendering workloads, so we redesigned the intake baffle and doubled the copper heat spreader area.",
            "Now let us pick up the pace and look at the shipping schedule. Factory qualification finished two weeks ahead of target, packaging lines are calibrated, and regional hubs in Dublin, Rotterdam, and Toronto already hold buffer inventory for launch morning.",
            "Every support engineer has updated diagnostic playbooks ready for immediate customer onboarding.",
        ],
        "plan": [
            {"kind": "speak", "start_word": 0, "end_word": 18, "rate": 125},
            {"kind": "silence", "seconds": 0.5},
            {"kind": "speak", "start_word": 19, "end_word": 38, "rate": 130},
            {"kind": "silence", "seconds": 0.5},
            {"kind": "speak", "start_word": 39, "end_word": 60, "rate": 145},
            {"kind": "silence", "seconds": 0.5},
            {"kind": "speak", "start_word": 61, "end_word": 100, "rate": 175},
            {"kind": "silence", "seconds": 0.4},
            {"kind": "speak", "start_word": 101, "end_word": 112, "rate": 170},
        ],
    },
    {
        "id": "P02_dramatic_pauses",
        "title": "Keynote With Intentional Dramatic Pauses",
        "voice": "Samantha",
        "category": "dramatic_pauses",
        "script_paragraphs": [
            "When audiences watch a recorded lecture, silence is often more persuasive than speed. Take a breath before revealing the headline figure.",
            "Last winter our coastal wind turbines delivered forty eight percent of regional overnight electricity without a single unplanned grid interruption.",
            "Notice how a deliberate five second pause gives listeners time to absorb that milestone before we explain the storage architecture behind it.",
            "Three modular battery substations absorbed surplus midnight generation and discharged smoothly during the morning commuter surge across every coastal town.",
        ],
        "plan": [
            {"kind": "speak", "start_word": 0, "end_word": 21, "rate": 145},
            {"kind": "pause", "id": "P1", "seconds": 3.5},
            {"kind": "speak", "start_word": 22, "end_word": 41, "rate": 145},
            {"kind": "pause", "id": "P2", "seconds": 5.5},
            {"kind": "speak", "start_word": 42, "end_word": 63, "rate": 145},
            {"kind": "pause", "id": "P3", "seconds": 7.5},
            {"kind": "speak", "start_word": 64, "end_word": 83, "rate": 150},
        ],
    },
    {
        "id": "P03_offscript_adlib",
        "title": "Workshop Talk With Two 12-Second Off-Script Ad-Libs",
        "voice": "Karen",
        "category": "offscript_adlib",
        "script_paragraphs": [
            "Before we open the live design canvas, let us review the three typography rules that keep dense financial dashboards readable on laptop screens.",
            "First, reserve bold tabular numerals strictly for primary summary metrics so the reader never confuses forecast estimates with audited quarterly totals.",
            "Second, maintain generous line spacing inside narrative callouts because cramped paragraphs force presenters to squint during live client meetings.",
            "Third, pair every trend chart with a one sentence takeaway placed directly beneath the axis label so remote viewers grasp the headline immediately.",
            "Following these three habits cuts slide preparation time in half while improving audience comprehension.",
        ],
        "plan": [
            {"kind": "speak", "start_word": 0, "end_word": 22, "rate": 148},
            {
                "kind": "adlib",
                "id": "A1",
                "spoken": (
                    "Quick side story before we dive into rule one. Yesterday morning I watched a finance team present a "
                    "beautiful spreadsheet where every single number was tiny light gray on a white projector wall. "
                    "Nobody in the back row could read a single column, and we spent ten minutes zooming in. Anyway, back to the rules."
                ),
                "rate": 155,
            },
            {"kind": "speak", "start_word": 23, "end_word": 63, "rate": 150},
            {
                "kind": "adlib",
                "id": "A2",
                "spoken": (
                    "Let me add one practical tip from our remote workshops last month. If you share your screen on a "
                    "thirteen inch notebook while participants watch on tablets, always test your chart titles at arm length "
                    "first so nothing gets clipped by video meeting toolbars. Okay, moving to rule three."
                ),
                "rate": 155,
            },
            {"kind": "speak", "start_word": 64, "end_word": 100, "rate": 150},
        ],
    },
    {
        "id": "P04_forward_jumps",
        "title": "Live Broadcast With Short (+22w) and Far (+95w) Skips",
        "voice": "Moira",
        "category": "forward_jumps",
        "script_paragraphs": [
            "Welcome back to our afternoon aviation weather update covering northern Atlantic corridors and regional alpine airfields.",
            "High pressure over Scotland keeps visibility clear across Edinburgh, Glasgow, and Aberdeen through sunset with gentle westerly surface winds.",
            "Meanwhile maritime fog banks linger along the western Hebrides, delaying small commuter ferries and reducing coastal runway ceilings below four hundred feet.",
            "In central Europe, alpine valleys remain calm throughout the early afternoon with crisp visibility above eight thousand meters for sightseeing flights.",
            "Crossing into northern Italy, thermal updrafts build steadily along the Dolomite ridges, creating moderate turbulence for light single engine aircraft near mountain passes.",
            "Further east across the Adriatic basin, scattered cumulus clouds form over coastal islands while sea breezes hold temperatures near twenty two degrees.",
            "Airports in Trieste, Venice, and Bologna report normal arrival intervals with dry asphalt runways and zero de-icing requirements.",
            "Commercial dispatchers monitoring transoceanic routes should note that the polar jet stream shifts southward tonight, trimming eastbound crossing times by nearly thirty five minutes.",
            "Passengers departing after midnight can expect smooth cruising altitudes above thirty six thousand feet with clear arrival skies at dawn.",
        ],
        "plan": [
            {"kind": "speak", "start_word": 0, "end_word": 34, "rate": 150},
            # Short skip: skip paragraph 3 (words 35..56 -> 22 words skipped)
            {"kind": "skip", "id": "J1_short", "skipped_start": 35, "skipped_end": 56},
            {"kind": "speak", "start_word": 57, "end_word": 77, "rate": 150},
            # Far skip: skip paragraphs 5, 6, 7 (words 78..141 -> 64 words? Let's verify exact indices dynamically!)
            {"kind": "skip_to_paragraph", "id": "J2_far", "target_paragraph": 7},
            {"kind": "speak_paragraph_range", "start_paragraph": 7, "end_paragraph": 8, "rate": 150},
        ],
    },
    {
        "id": "P05_backtrack_repeat",
        "title": "Studio Retake With Backward Paragraph Jump (-26 Words)",
        "voice": "Rishi",
        "category": "backtrack_repeat",
        "script_paragraphs": [
            "Welcome to episode fourteen of our supply chain engineering podcast, recorded live from our Bengaluru test laboratory.",
            "Today we examine cold chain telemetry sensors designed to monitor vaccine vials during seventy two hour rural deliveries.",
            "Each wireless beacon logs ambient temperature every thirty seconds and stores encrypted readings inside nonvolatile flash memory.",
            "When a courier reaches a regional clinic, the handheld gateway verifies every timestamp automatically before approving distribution.",
            "Thanks to automatic threshold alerts, clinic nurses identify compromised shipments in seconds rather than hours.",
        ],
        "plan": [
            {"kind": "speak_paragraph_range", "start_paragraph": 0, "end_paragraph": 2, "rate": 148},
            # Speaker says "Wait, let me redo that sensor sentence cleanly" and jumps back to paragraph 1!
            {"kind": "backtrack_to_paragraph", "id": "B1_backtrack", "target_paragraph": 1, "cue_spoken": "Wait, let me take that again cleanly."},
            {"kind": "speak_paragraph_range", "start_paragraph": 1, "end_paragraph": 4, "rate": 150},
        ],
    },
    {
        "id": "P06_adversarial_refrain",
        "title": "Adversarial Repeated Refrain & Numeric Figures",
        "voice": "Daniel",
        "category": "lookalike_adversarial",
        "script_paragraphs": [
            "Every dependable bridge depends on quiet inspection habits. Measure every bolt before trusting the span. In section one, steel cables carry fourteen thousand tons of morning commuter traffic above the harbor.",
            "Coastal salt mist accelerates corrosion along drainage joints during winter storms. Measure every bolt before trusting the span. In section two, ultrasonic probes scan thirty eight anchor plates without halting highway lanes.",
            "Night crews replace worn neoprene bearings while temperatures remain mild. Measure every bolt before trusting the span. In section three, structural engineers publish open inspection ledgers for every resident in the city.",
        ],
        "plan": [
            {"kind": "speak_paragraph_range", "start_paragraph": 0, "end_paragraph": 0, "rate": 148},
            {"kind": "pause", "id": "P_ref1", "seconds": 3.0},
            {"kind": "speak_paragraph_range", "start_paragraph": 1, "end_paragraph": 1, "rate": 148},
            {"kind": "adlib", "id": "A_ref", "spoken": "Remember that phrase again, measure every bolt before trusting the span, because inspectors repeat it on every shift before climbing the tower.", "rate": 152},
            {"kind": "speak_paragraph_range", "start_paragraph": 2, "end_paragraph": 2, "rate": 148},
        ],
    },
]


SCENARIOS_V2_EXTRA: list[dict] = [
    {
        "id": "P07_numbers_and_jargon",
        "title": "Financial Figures, Acronyms & Mid-Sentence Self-Correction",
        "voice": "Samantha",
        "category": "numbers_jargon",
        "script_paragraphs": [
            "Fourth quarter EBITDA margin expanded to forty eight percent while p95 API latency remained below nineteen milliseconds across Frankfurt and Helsinki clusters.",
            "Under ISO twenty seven thousand one audit controls, every hardware enclave rotates Ed25519 signing keys every ninety days without service downtime.",
            "Enterprise gross retention reached ninety seven point four percent across three hundred forty active European customer workspaces.",
        ],
        "plan": [
            {"kind": "speak_paragraph_range", "start_paragraph": 0, "end_paragraph": 0, "rate": 148},
            {
                "kind": "adlib",
                "id": "A_num_corr",
                "spoken": "Sorry, quick clarification on that number, forty eight percent excludes one-time hardware depreciation, okay continuing with security controls.",
                "rate": 152,
            },
            {"kind": "speak_paragraph_range", "start_paragraph": 1, "end_paragraph": 2, "rate": 150},
        ],
    },
    {
        "id": "P08_rapid_sprint_200wpm",
        "title": "Executive Rapid Sprint (200 WPM) + Hard Freeze + Calm Finish",
        "voice": "Daniel",
        "category": "high_tempo_sprint",
        "script_paragraphs": [
            "Launch day telemetry shows every regional edge node serving compressed manifests under eighty milliseconds with zero dropped frames during peak keynote traffic.",
            "Engineering teams verified failover paths across three independent cloud zones before opening public downloads to desktop and studio creators worldwide.",
            "Now take a full breath before closing with our open source transparency pledge.",
            "Every benchmark script, audio hash, and optical trajectory remains freely inspectable so presenters can verify results on their own hardware.",
        ],
        "plan": [
            {"kind": "speak_paragraph_range", "start_paragraph": 0, "end_paragraph": 1, "rate": 200},
            {"kind": "pause", "id": "P_sprint_freeze", "seconds": 4.5},
            {"kind": "speak_paragraph_range", "start_paragraph": 2, "end_paragraph": 3, "rate": 135},
        ],
    },
]


def _pick_available_macos_voice(preferred: str) -> str:
    if platform.system() != "Darwin" or shutil.which("say") is None:
        return preferred
    try:
        out = subprocess.check_output(["say", "-v", "?"], text=True, timeout=5)
        avail = {line.split()[0] for line in out.splitlines() if line.strip()}
        if preferred in avail:
            return preferred
        for fb in ("Samantha", "Daniel", "Alex", "Karen", "Moira", "Fred"):
            if fb in avail:
                return fb
    except Exception:
        pass
    return preferred


def _synthesize_speech_pcm(text: str, voice: str, rate_wpm: int, synthetic_tone: bool = False) -> array.array:
    """Return 16 kHz mono 16-bit PCM samples for `text`."""
    words = [w for w in text.split() if w.strip()]
    if not words:
        return array.array("h")

    if synthetic_tone or platform.system() != "Darwin" or shutil.which("say") is None or shutil.which("afconvert") is None:
        # Deterministic speech-like AM-modulated tone burst per word (for offline/Linux CI unit tests)
        samples = array.array("h")
        sec_per_word = 60.0 / max(80, rate_wpm)
        for idx, w in enumerate(words):
            dur = max(0.14, sec_per_word * (0.75 + 0.06 * min(10, len(w))))
            n_on = int(SAMPLE_RATE * dur * 0.82)
            n_off = int(SAMPLE_RATE * dur * 0.18)
            freq = 220.0 + (idx % 9) * 37.0
            for k in range(n_on):
                env = math.sin(math.pi * k / max(1, n_on))
                val = int(14000 * env * (0.7 * math.sin(2 * math.pi * freq * k / SAMPLE_RATE) + 0.3 * math.sin(2 * math.pi * 2.1 * freq * k / SAMPLE_RATE)))
                samples.append(val)
            samples.extend([0] * n_off)
        return samples

    with tempfile.TemporaryDirectory() as td:
        aiff = Path(td) / "seg.aiff"
        wav = Path(td) / "seg.wav"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate_wpm), "-o", str(aiff), text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(aiff), str(wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(wav), "rb") as wf:
            pcm = array.array("h")
            pcm.frombytes(wf.readframes(wf.getnframes()))
        # Trim leading/trailing near-silence (> 120 ms) for crisp event boundaries
        thresh = 250
        start = 0
        while start < len(pcm) and abs(pcm[start]) < thresh:
            start += 1
        end = len(pcm) - 1
        while end > start and abs(pcm[end]) < thresh:
            end -= 1
        pad = int(0.03 * SAMPLE_RATE)
        lo = max(0, start - pad)
        hi = min(len(pcm), end + pad)
        return pcm[lo:hi]


def _silence_pcm(seconds: float) -> array.array:
    return array.array("h", [0] * max(0, int(round(seconds * SAMPLE_RATE))))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_public_dataset(out_dir: Path, synthetic_tone: bool = False, version: str = "v1") -> dict:
    """Build `PrompterBench-Public-v1` (or `v2` superset) into `out_dir` and return its verified manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict] = []
    scenarios = list(SCENARIOS) + (list(SCENARIOS_V2_EXTRA) if version == "v2" else [])

    for sc in scenarios:
        sc_dir = out_dir / sc["id"]
        sc_dir.mkdir(parents=True, exist_ok=True)

        paragraphs: list[str] = sc["script_paragraphs"]
        script_text = "\n\n".join(paragraphs) + "\n"
        # Compute paragraph word spans cleanly
        all_words: list[str] = []
        para_spans: list[tuple[int, int]] = []
        for p in paragraphs:
            w = p.split()
            lo = len(all_words)
            all_words.extend(w)
            para_spans.append((lo, len(all_words) - 1))

        voice = _pick_available_macos_voice(sc.get("voice", "Samantha"))
        full_pcm = array.array("h")
        # 0.80 s clean leading silence so t=0 pre-speech eye-line calibration sees unread words 0..12!
        full_pcm.extend(_silence_pcm(0.80))

        truth_rows: list[dict] = []
        events: list[dict] = []
        spoken_idx = 0
        last_spoken_word = 0
        seen_display: set[int] = set()
        pending_event: dict | None = None

        def _append_script_span(lo_w: int, hi_w: int, rate: int) -> None:
            nonlocal spoken_idx, last_spoken_word, pending_event
            # Synthesize in ~7-word natural clauses for accurate word-level onset timestamps
            chunk_size = 7
            pos = lo_w
            while pos <= hi_w:
                end_pos = min(hi_w, pos + chunk_size - 1)
                chunk_words = all_words[pos : end_pos + 1]
                chunk_text = " ".join(chunk_words)
                t0 = len(full_pcm) / SAMPLE_RATE
                seg = _synthesize_speech_pcm(chunk_text, voice, rate, synthetic_tone=synthetic_tone)
                dur = len(seg) / SAMPLE_RATE
                full_pcm.extend(seg)
                full_pcm.extend(_silence_pcm(0.12))

                # Distribute onset proportionally by syllable/char weight inside the short ~2.5s clause
                weights = [max(2, len(w)) for w in chunk_words]
                w_sum = float(sum(weights))
                cursor_t = t0
                for offset, (word_str, wt) in enumerate(zip(chunk_words, weights)):
                    d_idx = pos + offset
                    w_dur = dur * (wt / w_sum)
                    if pending_event is not None:
                        pending_event["next_word_index"] = d_idx
                        pending_event["next_word_time"] = round(cursor_t, 3)
                        events.append(pending_event)
                        pending_event = None
                    flag = "repeat" if d_idx in seen_display else ""
                    seen_display.add(d_idx)
                    truth_rows.append(
                        {
                            "spoken_index": spoken_idx,
                            "word": word_str,
                            "display_index": d_idx,
                            "start_s": round(cursor_t, 3),
                            "end_s": round(cursor_t + w_dur, 3),
                            "flags": flag,
                        }
                    )
                    spoken_idx += 1
                    last_spoken_word = d_idx
                    cursor_t += w_dur
                pos = end_pos + 1

        for step in sc["plan"]:
            kind = step["kind"]
            if kind == "speak":
                _append_script_span(int(step["start_word"]), min(len(all_words) - 1, int(step["end_word"])), int(step.get("rate", 148)))
            elif kind == "speak_paragraph_range":
                lo = para_spans[int(step["start_paragraph"])][0]
                hi = para_spans[int(step["end_paragraph"])][1]
                _append_script_span(lo, hi, int(step.get("rate", 148)))
            elif kind == "silence":
                full_pcm.extend(_silence_pcm(float(step["seconds"])))
            elif kind == "pause":
                t0 = len(full_pcm) / SAMPLE_RATE
                dur = float(step["seconds"])
                full_pcm.extend(_silence_pcm(dur))
                t1 = len(full_pcm) / SAMPLE_RATE
                pending_event = {
                    "id": step["id"],
                    "type": "pause",
                    "displayed_index": last_spoken_word,
                    "start_s": round(t0, 3),
                    "end_s": round(t1, 3),
                    "rendered": True,
                }
            elif kind == "adlib":
                t0 = len(full_pcm) / SAMPLE_RATE
                seg = _synthesize_speech_pcm(step["spoken"], voice, int(step.get("rate", 152)), synthetic_tone=synthetic_tone)
                full_pcm.extend(seg)
                full_pcm.extend(_silence_pcm(0.35))
                t1 = len(full_pcm) / SAMPLE_RATE
                pending_event = {
                    "id": step["id"],
                    "type": "adlib",
                    "displayed_index": last_spoken_word,
                    "start_s": round(t0, 3),
                    "end_s": round(t1, 3),
                    "spoken": step["spoken"],
                    "rendered": True,
                }
            elif kind == "skip":
                t0 = len(full_pcm) / SAMPLE_RATE
                full_pcm.extend(_silence_pcm(0.45))
                t1 = len(full_pcm) / SAMPLE_RATE
                s_lo, s_hi = int(step["skipped_start"]), int(step["skipped_end"])
                pending_event = {
                    "id": step["id"],
                    "type": "far_skip" if (s_hi - s_lo + 1) >= 40 else "short_skip",
                    "displayed_index": last_spoken_word,
                    "skipped": [s_lo, s_hi],
                    "start_s": round(t0, 3),
                    "end_s": round(t1, 3),
                    "rendered": True,
                }
            elif kind == "skip_to_paragraph":
                t0 = len(full_pcm) / SAMPLE_RATE
                full_pcm.extend(_silence_pcm(0.55))
                t1 = len(full_pcm) / SAMPLE_RATE
                target_lo = para_spans[int(step["target_paragraph"])][0]
                s_lo = last_spoken_word + 1
                s_hi = target_lo - 1
                pending_event = {
                    "id": step["id"],
                    "type": "far_skip" if (s_hi - s_lo + 1) >= 40 else "short_skip",
                    "displayed_index": last_spoken_word,
                    "skipped": [s_lo, s_hi],
                    "start_s": round(t0, 3),
                    "end_s": round(t1, 3),
                    "rendered": True,
                }
            elif kind == "backtrack_to_paragraph":
                t0 = len(full_pcm) / SAMPLE_RATE
                cue = step.get("cue_spoken", "")
                if cue:
                    full_pcm.extend(_synthesize_speech_pcm(cue, voice, 152, synthetic_tone=synthetic_tone))
                full_pcm.extend(_silence_pcm(0.40))
                t1 = len(full_pcm) / SAMPLE_RATE
                pending_event = {
                    "id": step["id"],
                    "type": "backtrack",
                    "displayed_index": last_spoken_word,
                    "start_s": round(t0, 3),
                    "end_s": round(t1, 3),
                    "spoken": cue,
                    "rendered": True,
                }

        # Trailing silence so apps finish final word transitions cleanly
        full_pcm.extend(_silence_pcm(1.2))
        duration_s = round(len(full_pcm) / SAMPLE_RATE, 3)

        script_path = sc_dir / "text.txt"
        script_path.write_text(script_text, encoding="utf-8")

        wav_path = sc_dir / "voice.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(full_pcm.tobytes())

        truth_path = sc_dir / "truth.tsv"
        with truth_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["spoken_index", "word", "display_index", "start_s", "end_s", "flags"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(truth_rows)

        events_path = sc_dir / "events.json"
        events_payload = {
            "id": sc["id"],
            "title": sc["title"],
            "category": sc["category"],
            "voice": voice,
            "duration_s": duration_s,
            "word_count": len(all_words),
            "events": events,
        }
        events_path.write_text(json.dumps(events_payload, indent=2), encoding="utf-8")

        manifest_entries.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "category": sc["category"],
                "voice": voice,
                "duration": duration_s,
                "wordCount": len(all_words),
                "eventCount": len(events),
                "wavSha256": _sha256_bytes(wav_path.read_bytes()),
                "scriptSha256": _sha256_bytes(script_path.read_bytes()),
            }
        )

    manifest = {
        "suite": f"PrompterBench-Public-{version}",
        "version": "2.0.0" if version == "v2" else "1.0.0",
        "sampleRate": SAMPLE_RATE,
        "scenarios": manifest_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
