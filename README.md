# PrompterBench v2.0.0 — Source-Available Verification Core

[![CI](https://github.com/bilalsenturk/prompterbench/actions/workflows/prompterbench-ci.yml/badge.svg)](https://github.com/bilalsenturk/prompterbench/actions/workflows/prompterbench-ci.yml)
[![License: PolyForm Noncommercial 1.0.0 + Restrictions](https://img.shields.io/badge/License-PolyForm--NC--1.0.0%20%2B%20Restrictions-b45309.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2b7a78.svg)](pyproject.toml)
[![Live Portal](https://teleprompterbenchmark.org/badges/prompterbench-v2.svg)](https://teleprompterbenchmark.org/)

**PrompterBench** is a **source-available, strictly non-commercial** black-box optical scoring specification and cryptographic receipt verifier for voice-tracked and studio teleprompter evaluations published at **[teleprompterbenchmark.org](https://teleprompterbenchmark.org/)**.

> **Important License & Scope Notice (Read [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) Before Use):**
> - **Permitted:** Personal, academic, journalistic, and non-commercial verification of published `teleprompterbenchmark.org` receipts, scoring formulas, and statistical intervals.
> - **Strictly Prohibited (without prior written commercial license from SAYA SIA):** Commercial use; use by competing commercial teleprompter, autocue, speech-tracking, or presentation software vendors (including internal QA, CI gating, parameter tuning, or marketing); AI/ML model training or distillation on any benchmark audio, scripts, or trajectories; and hosting derivative benchmark portals (`CC BY-NC-ND 4.0` on specification/datasets).
> - **Zero Proprietary Product Code:** This repository contains **only** the external mathematical scoring, optical eye-line calibration, psychophysics, dataset, and Ed25519 receipt verification core. No proprietary SAYA application source code, neural models, UI automation adapters, or web-portal source code is included.

---

## Live Published Results (Exact Parity with `receipts/latest-receipt.json`)

### 1. `PrompterBench-Public-v1` (6 Unseen Scenarios, 0–1000 Composite)

| Rank | Implementation | Host Platform | Composite (95% CI) | Sync (±12w) | Pause Drift | Ad-Lib Hold | Jumps | Peak RAM |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **SAYA Windows Direct v2.0.9.55** | Windows 2025 | **970.0** `[950–973]` | 100.0% | 0.0 w | 100.0% | 6/6 (1.28s) | 438.5 MB |
| 2 | TalkPrompter v1.2.0 (MIT) | Windows 2025 | 748.0 `[671–816]` | 92.5% | 0.0 w | 50.0% | 6/6 (3.00s) | 184.5 MB |
| 3 | CuePrompter | UpCloud Ubuntu 24.04 | 581.1 `[534–639]` | 62.6% | 26.8 w | 25.0% | 0/6 | 241.0 MB |
| 4 | Fixed-WPM Control (148 WPM) `[Reference Baseline]` | Windows 2025 | 550.0 `[529–584]` | 78.7% | 12.1 w | 0.0% | 0/6 | 62.1 MB |
| 5 | PromptMe-AI (Moonshine ONNX) | Windows 2025 | 506.3 `[445–598]` | 53.0% | 1.9 w | 75.0% | 0/6 | 428.0 MB |
| 6 | Flow Teleprompter v2.0.0 (GPL-3.0) | Windows 2025 | 480.6 `[433–530]` | 51.6% | 4.8 w | 75.0% | 0/6 | 1479.8 MB |
| 7 | Fixed-WPM Control (Linux Repro) `[Reference Baseline]` | UpCloud Ubuntu 24.04 | 457.5 `[419–513]` | 23.0% | 0.0 w | 100.0% | 0/6 | 238.1 MB |
| 8 | Echo-Prompter (Web Speech API) | Windows 2025 | 421.5 `[400–453]` | 33.4% | 0.0 w | 100.0% | 0/6 | 194.2 MB |

### 2. Additional Published Suites

- **`Real-Human-MultiAccent` (American, French, Turkish English):** SAYA **`979.0`** vs. TalkPrompter **`774.2`**
- **`PrompterBench-Blind-Holdout-v2` (Unseen `P07–P08`):** SAYA **`980.7`** vs. TalkPrompter **`845.5`**
- **`PrompterBench-Stage-v3` (Reverb, Pause Applause & Universal Symbols):** CuePrompter **`703.7`**, Energy-VAD Baseline **`93.1`**, Fixed-WPM Linux `[Reference Baseline]` **`70.8`**

### 3. Multi-Band Eye-Line Sensitivity (`±4w..±12w`) & `10,000`-Draw Dirichlet Weight Invariance

Re-scoring all archived `PrompterBench-Public-v1` trajectories across tighter half-line tolerances (`±4w`, `±6w`, `±8w`, `±12w`) and `10,000` deterministic `Dirichlet(1,1,1,1,1)` weight vectors (`seed=20261208`) confirms that neither threshold width nor rubric weights drive the ordering:

| Implementation | ±4w | ±6w | ±8w | ±12w | MAE (w) | Published / 1000 | Equal 200×5 | Rank #1 (10k draws) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SAYA Windows Direct** | **99.5%** | **99.6%** | **99.8%** | **100.0%** | **0.53** | **970.0** | **976.0** | **100.00%** |
| TalkPrompter v1.2.0 | 36.6% | 56.0% | 70.2% | 84.4% | 8.74 | 748.0 | 792.3 | 0.00% |
| Fixed-WPM Win `[Baseline]` | 31.0% | 47.4% | 59.5% | 71.0% | 14.35 | 550.0 | 495.5 | 0.00% |
| CuePrompter | 25.5% | 32.5% | 39.2% | 55.6% | 21.25 | 581.1 | 446.6 | 0.00% |
| PromptMe-AI | 19.3% | 27.4% | 34.3% | 47.8% | 18.78 | 506.3 | 477.1 | 0.00% |
| Flow Teleprompter | 25.4% | 32.6% | 38.1% | 46.8% | 24.33 | 480.6 | 440.8 | 0.00% |
| Echo-Prompter | 12.0% | 14.6% | 21.3% | 29.9% | 20.92 | 421.5 | 405.3 | 0.00% |
| Fixed-WPM Linux `[Baseline]` | 12.4% | 13.9% | 15.6% | 20.8% | 25.96 | 457.5 | 448.1 | 0.00% |

---

## Live Portal & Verification Links

- **Canonical Multi-Suite Leaderboard:** [teleprompterbenchmark.org](https://teleprompterbenchmark.org/)
- **Interactive Head-to-Head Trajectory Scrubber:** [teleprompterbenchmark.org/compare/](https://teleprompterbenchmark.org/compare/)
- **Zero-Install Browser Optical Self-Test:** [teleprompterbenchmark.org/live/](https://teleprompterbenchmark.org/live/)
- **Blind Human Readability Elo Arena:** [teleprompterbenchmark.org/arena/](https://teleprompterbenchmark.org/arena/)
- **Technical Whitepaper (HTML + LaTeX):** [teleprompterbenchmark.org/paper/](https://teleprompterbenchmark.org/paper/)
- **Governance & Open RFCs:** [teleprompterbenchmark.org/governance/](https://teleprompterbenchmark.org/governance/)

---

## Five Golden Neutrality Rules

1. **Strict Black-Box Parity:** Every evaluated teleprompter—desktop or browser-based, including SAYA—receives identical 48 kHz pre-recorded audio over an external virtual loopback microphone and is measured purely from screen capture pixels + OS OCR. Zero internal application logs or hooks are read for scoring.
2. **Eye-Line Band Normalization (`±12 words`):** Continuous smooth scrollers and word-highlighting teleprompters are evaluated on identical physical criteria by calibrating each app's reading locus at `t = 0` before speech onset via `CausalViterbiEyeLineTracker` (`0.09 w` steady MAE and `0` false jumps on synthetic ground truth).
3. **Transparent Scenarios & Multi-Suite Corpus:** Covers `PrompterBench-Public-v1` (`P01–P06`), `Real-Human-MultiAccent`, `Blind-Holdout-v2` (`P07–P08`), `PrompterBench-Stage-v3` (auditorium `RT60=0.65s` reverb, `+10 dB` HVAC + pause applause, universal world currency & scientific symbols), and personal Bring Your Own Voice (`byov`) scenario packaging.
4. **Motion Psychophysics & Ed25519 Merkle Receipts:** Reports deterministic 95% block-bootstrap CIs (`B = 1,000`), post-pause speech-onset latency (`ms`), velocity CV, jerk RMS, and Ed25519-signed SHA-256 Merkle receipts.
5. **Measurement Honesty:** Failed or incomplete runs remain in the denominator (`0 pts`), and gated commercial apps are never bypassed.

---

## Quick Start (Independent Non-Commercial Verification)

Zero third-party Python dependencies are required (`Python >= 3.10`).

```bash
git clone https://github.com/bilalsenturk/prompterbench.git
cd prompterbench

# 1. Inspect verification core metadata & license
python3 -m prompterbench info --json

# 2. Run the standalone mathematical & cryptographic verification suite
python3 tests/run_public_tests.py

# 3. Verify the live Ed25519-signed authority receipt offline
python3 -m prompterbench verify-receipt receipts/latest-receipt.json --pub-key receipts/authority-pubkey.pem

# 4. Inspect deterministic Public-v1 scenario scripts & event boundaries
python3 -m prompterbench build-dataset --out ./datasets/public_v1 --synthetic-tone
```

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff), [`prompterbench.bib`](prompterbench.bib), and [`.zenodo.json`](.zenodo.json).

```bibtex
@techreport{prompterbench2026,
  title       = {PrompterBench v2.0.0: Black-Box Optical Evaluation of Voice-Tracked Teleprompters},
  author      = {{PrompterBench Working Group}},
  institution = {teleprompterbenchmark.org},
  year        = {2026},
  month       = dec,
  version     = {2.0.0},
  url         = {https://teleprompterbenchmark.org/},
  note        = {Source-Available Non-Commercial Verification (PolyForm-Noncommercial-1.0.0 + Restrictions; Spec/Datasets CC BY-NC-ND 4.0)}
}
```

## Governance, Provenance & Commercial Licensing

Initial harness engineering and hosting infrastructure for PrompterBench were contributed by founding engineers from **SAYA SIA** under the PrompterBench Working Group charter (see [teleprompterbenchmark.org/governance/](https://teleprompterbenchmark.org/governance/) for Phase 1 Independent Advisory Panel nominations and the University Independent Replication Protocol). All implementations—including SAYA—are evaluated strictly through external black-box audio loopback and screen pixels. Third-party teleprompter maintainers may request **free official re-evaluation** or open commercial licensing inquiries via [GitHub Issues](https://github.com/bilalsenturk/prompterbench/issues) (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).
