# PrompterBench v2.0 — Measurement Methodology, Sensitivity Audit & Scoring Specification

## 1. Physical Signal Path (Rule 1: Strict Black-Box Parity)
Every application under test (AUT) is treated strictly as an opaque black box:

```
Reference WAV (16/24 kHz PCM)
   └──► Virtual Audio Render Endpoint (CABLE Input / Loopback Out)
           └──► OS Loopback ──► Virtual Capture Endpoint (CABLE Output / Loopback In)
                                   ├──► Application Under Test (AUT)
                                   │       └──► Desktop Window Pixels (18–25 fps SHA-256 dedup)
                                   │               └──► Built-in OS OCR (Windows.Media.Ocr)
                                   │                       └──► Causal Optical Reading-Locus Tracker
                                   └──► Simultaneous Probe Loopback Recorder (mic-s16.raw + QPC ns)
```

### Sub-10 ms Acoustic Clock Calibration (`clock_sync.py`)
System playback latency and audio-buffer jitter are eliminated by recording the actual loopback microphone signal (`mic-s16.raw`) alongside monotonic high-resolution timestamps (`Stopwatch.GetTimestamp()` converted to nanoseconds) while playing `voice.wav`. Cross-correlating 10 ms log-RMS energy envelopes between the reference WAV and captured loopback audio anchors every screen frame timestamp $t_{\text{ns}}$ directly to true reference speech time $t_{\text{speech}}$ with drift compensation.

## 2. Unified Visual Normalization (Rule 2: Eye-Line Reading Band)
Teleprompters use two distinct rendering paradigms:
- **Word-highlighting UIs** (color/contrast change on the currently active word inside a static or semi-static viewport), and
- **Continuous / line-scrolling UIs** (vertical pixel scrolling without word coloring).

To compare both fairly without penalizing either design:
1. At $t = 0$ (after loading `script.txt` and starting the prompter, before speech begins), the optical tracker locates script words `0..12` on screen and locks the application's natural **Eye-Line vertical coordinate** $y_{\text{eye}}$ and line height $h_{\text{line}}$.
2. On every subsequent captured frame, the **Causal Viterbi Eye-Line Tracker** (`optical_tracker.py`) maps all OCR-recognized words and their bounding boxes `(x, y, w, h, rgb)` back to script token indices $i \in [0, N-1]$ using:
   - Multi-line geometric N-gram alignment weighted by vertical proximity to $y_{\text{eye}}$,
   - Sub-line continuous scroll interpolation from frame-to-frame vertical pixel motion $\Delta y$,
   - Causal chromatic/luminance foreground-shift detection (model-agnostic; detects any color or brightness transition relative to a word's initial unread appearance), and
   - A causal state-space transition filter requiring multi-frame agreement before committing large non-local jumps (eliminating 1-frame OCR hallucinations).
3. Primary tracking accuracy evaluates the **Eye-Line Reading Band**:
   $$\text{Band}(t) = [\hat{c}(t) - 12,\ \hat{c}(t) + 12] \quad (\approx \pm 1 \text{ visual line})$$
   A spoken script word $w_i$ with ground-truth interval $[t_i^{\text{start}}, t_i^{\text{end}}]$ is counted as **In-Band** if $\hat{c}(t)$ places $i \in \text{Band}(t)$ during $[t_i^{\text{start}} - 0.30\text{s},\ t_i^{\text{end}} + 0.80\text{s}]$.

## 3. PrompterBench Composite Score (0–1000)
Every sub-score corresponds directly to physical, verifiable measurements:

| Pillar | Max Points | Physical Definition |
|---|---:|---|
| **1. Steady Reading Sync (`Sync`)** | **250** | Eye-Line Band hit rate (`0–100%`, 175 pts) + median tracking lag penalty (`0 ms..350 ms` = full 75 pts, linearly decaying to 0 pts at `2500 ms`) across non-disrupted spoken words. |
| **2. Pause Hold Discipline (`Hold-Pause`)** | **150** | Across silent pauses $\ge 2.5\text{s}$, measures maximum forward drift $\Delta w_{\text{pause}}$. Zero drift (`<= 3 words`) = 100%; decays linearly to 0% at `>= 25 words` unwanted drift. |
| **3. Off-Script / Ad-Lib Immunity (`Hold-AdLib`)** | **250** | Across off-script speech (`adlib`, `false-start`, `filler`), fraction of events with **zero premature forward jump** (`<= 12 words` ahead of last spoken word) during the tangent (150 pts) + timely resume (`<= 2.0s`) after returning to the script (100 pts). |
| **4. Jump & Backtrack Recovery (`Recovery`)** | **250** | Across short skips, far skips (+50..150 words), and backward repeats: recovery rate before the next disruption (150 pts) + speed score based on median recovery time (`<= 1.0s` = 100%, `2.0s` = 80%, `5.0s` = 35%, `>= 10.0s` = 0%, 100 pts). |
| **5. Stability & Efficiency (`Stability`)** | **100** | Unprovoked backward jitter rate during straight reading (40 pts), end-of-script completion (30 pts), and runtime resource efficiency (CPU % + Peak RAM MB, 30 pts). |

If a test suite omits an event category (for example, a pure steady-pace clip with no pauses or jumps), the overall scenario score normalizes over the active pillars present in that scenario; the **Suite Composite Score (0–1000)** aggregates all 5 pillars across the complete multi-scenario suite. Crashed, timed-out, or non-responsive runs score `0` and remain visible in the denominator.

## 4. Runtime Capability & Privacy Telemetry (`inspector.py`)
During active audio playback, the probe samples the target process tree every 500 ms:
- **Exact Binary Identity:** Executable version info + SHA-256 digest (or web URL + browser version).
- **CPU & Memory Footprint:** Average CPU (% of 1 core and % of system) and Peak Working Set RAM (MB).
- **Zero-Cloud Privacy Audit:** Enumerates active non-loopback remote TCP sockets owned by the AUT process tree during speech tracking to distinguish **100% On-Device (0 remote speech endpoints)** from **Cloud-Connected** applications.

## 5. Neutrality & Comparative Advertising Compliance (Rule 5)
Published benchmark tables must report:
1. Exact application name, version, and binary SHA-256 (or exact URL & UTC capture date for web apps),
2. Host OS, CPU, RAM, screen DPI, and virtual audio driver,
3. Default or explicitly documented app configuration,
4. Both machine-verifiable JSON receipts and synchronized split-screen MP4 clips,
5. Multi-band eye-line sensitivity (`±4w`, `±6w`, `±8w`, `±12w`, MAE) and `10,000`-draw Dirichlet rubric weight-invariance audits (`prompterbench/sensitivity.py`),
6. Clear verification epistemology: Ed25519 + SHA-256 Merkle proofs verify data integrity and non-repudiation after publication, while experimental validity rests on synchronized video evidence, sensitivity invariance, and independent replication.
