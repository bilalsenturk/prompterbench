"""Command-line interface for PrompterBench (`python -m prompterbench ...`)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from . import __version__
from .byov import package_byov_scenario
from .clock_sync import calibrate_run_clock
from .dataset_builder import build_public_dataset
from .inspector import summarize_telemetry_jsonl
from .optical_tracker import OcrFrame, OcrWord, get_tracker
from .provenance import collect_run_provenance, verify_receipt_file
from .scorer import aggregate_app_suite, load_events_json, load_truth_tsv, score_scenario
from .statistics import audit_trajectory_smoothness


def load_ocr_frames(run_dir: Path, wav_path: Path) -> tuple[list[OcrFrame], dict]:
    """Load probe `ocr.jsonl` and calibrate frame timestamps against `wav_path`."""
    cal = calibrate_run_clock(wav_path, run_dir)
    audio_meta = json.loads((run_dir / "audio.json").read_text(encoding="utf-8-sig"))
    box = audio_meta.get("box", [0, 0, 640, 240])
    vw, vh = float(box[2]), float(box[3])

    ocr_path = run_dir / "ocr.jsonl"
    if not ocr_path.is_file():
        return [], {"calibration": cal.__dict__}

    frames: list[OcrFrame] = []
    for line in ocr_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        words = [
            OcrWord(
                text=w["text"],
                x=float(w["x"]),
                y=float(w["y"]),
                w=float(w["w"]),
                h=float(w["h"]),
                r=float(w.get("r", 235)),
                g=float(w.get("g", 235)),
                b=float(w.get("b", 235)),
                contrast=float(w.get("contrast", 1.0)),
            )
            for w in row.get("words", [])
        ]
        frames.append(
            OcrFrame(
                time_s=cal.ns_to_ref_s(float(row["ns"])),
                frame_id=row["frame"],
                viewport_w=vw,
                viewport_h=vh,
                words=words,
                dark_ratio=float(row.get("darkRatio", 0.8)),
            )
        )
    frames.sort(key=lambda f: f.time_s)
    return frames, {
        "duration_s": cal.duration_s,
        "actualOnsetAfterPlayMs": cal.actual_onset_after_play_ms,
        "maxAnchorGapSeconds": cal.max_anchor_gap_s,
        "maxScreenSampleGapMs": cal.max_screen_sample_gap_ms,
        "anchorCount": cal.anchor_count,
        "meanCorrelation": cal.mean_correlation,
    }


def score_single_run(
    run_dir: Path,
    scenario_dir: Path,
    app_id: str,
    scenario_id: str,
    tracker_name: str = "causal_viterbi_eyeline_fusion",
) -> dict:
    wav_path = scenario_dir / "voice.wav"
    script_words = (scenario_dir / "text.txt").read_text(encoding="utf-8-sig").split()
    truth = load_truth_tsv(scenario_dir / "truth.tsv")
    events = load_events_json(scenario_dir / "events.json")

    status_file = run_dir / "run_status.json"
    telem = summarize_telemetry_jsonl(run_dir / "telemetry.jsonl")
    if status_file.is_file():
        st = json.loads(status_file.read_text(encoding="utf-8-sig"))
        if st.get("status") not in (None, "completed", "ok"):
            sc = score_scenario(
                scenario_id=scenario_id,
                app_id=app_id,
                script_word_count=len(script_words),
                duration_s=float(st.get("duration_s", 0.0)),
                truth=truth,
                events=events,
                trajectory=[],
                telemetry=telem,
            )
            out = sc.to_dict()
            out["status"] = st["status"]
            out["failure_reason"] = st.get("reason", "Run failed")
            return out

    frames, cal_meta = load_ocr_frames(run_dir, wav_path)
    tracker = get_tracker(tracker_name)
    traj = tracker.track(frames, script_words)
    sc = score_scenario(
        scenario_id=scenario_id,
        app_id=app_id,
        script_word_count=len(script_words),
        duration_s=float(cal_meta.get("duration_s", 0.0)),
        truth=truth,
        events=events,
        trajectory=traj,
        telemetry=telem,
    )
    traj_rows = [
        {
            "t": round(p.time_s, 3),
            "frame": p.frame_id,
            "locus": p.locus_idx,
            "lo": p.band_low,
            "hi": p.band_high,
            "hl": p.highlight_idx,
            "conf": p.confidence,
            "mode": p.mode,
        }
        for p in traj
    ]
    (run_dir / "trajectory.json").write_text(json.dumps(traj_rows, indent=2), encoding="utf-8")
    sc.smoothness = audit_trajectory_smoothness(traj_rows, events)
    sc.provenance = collect_run_provenance(run_dir, scenario_dir)

    out = sc.to_dict()
    out["clockCalibration"] = cal_meta
    out["tracker"] = tracker_name
    out["trajectorySampleCount"] = len(traj)
    (run_dir / "prompterbench-score.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prompterbench", description="PrompterBench v2.0 Black-Box Optical Verification Core")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Display PrompterBench verification core version and license metadata")
    p_info.add_argument("--json", action="store_true", help="Emit JSON metadata")

    p_pre = sub.add_parser("preflight", help="Inspect OS, virtual audio loopback, and readiness (internal harness)")
    p_pre.add_argument("--json", action="store_true", help="Emit JSON report")

    p_setup = sub.add_parser("setup-guide", help="Print guided virtual-audio setup script for Windows or macOS")
    p_setup.add_argument("--os", choices=["windows", "macos"], default=None)

    p_ds = sub.add_parser("build-dataset", help="Generate PrompterBench-Public-v1/v2 deterministic dataset")
    p_ds.add_argument("--out", type=Path, required=True)
    p_ds.add_argument("--version", choices=["v1", "v2"], default="v1")
    p_ds.add_argument("--synthetic-tone", action="store_true", help="Use offline synthetic tones (CI tests)")

    p_byov = sub.add_parser("byov", help="Package your own WAV + script for Bring Your Own Voice testing")
    p_byov.add_argument("--wav", type=Path, required=True)
    p_byov.add_argument("--script", type=Path, required=True)
    p_byov.add_argument("--out", type=Path, required=True)
    p_byov.add_argument("--id", default="BYOV_custom_voice")
    p_byov.add_argument("--title", default="User Recorded Voice (BYOV)")

    p_sc = sub.add_parser("score-run", help="Score a single black-box capture directory")
    p_sc.add_argument("--run-dir", type=Path, required=True)
    p_sc.add_argument("--scenario-dir", type=Path, required=True)
    p_sc.add_argument("--app-id", required=True)
    p_sc.add_argument("--scenario-id", required=True)
    p_sc.add_argument("--tracker", default="causal_viterbi_eyeline_fusion")

    p_cmp = sub.add_parser("compare", help="Score and compare multiple apps across one or more suites")
    p_cmp.add_argument("--config", type=Path, required=True, help="JSON config describing suites, apps, and run folders")
    p_cmp.add_argument("--out", type=Path, required=True)
    p_cmp.add_argument("--sign-key", type=Path, default=None, help="Optional Ed25519 private PEM key to sign receipt")
    p_cmp.add_argument("--pub-key", type=Path, default=None, help="Optional Ed25519 public PEM key embedded in receipt")

    p_ver = sub.add_parser("verify-receipt", help="Verify SHA-256, Merkle root, and Ed25519 signature of a benchmark receipt")
    p_ver.add_argument("receipt", type=Path, help="Path to benchmark-receipt.json")
    p_ver.add_argument("--pub-key", type=Path, default=None, help="Optional authority Ed25519 public PEM key")

    p_vid = sub.add_parser("render-video", help="Render synchronized multi-app split-screen MP4 proof")
    p_vid.add_argument("--wav", type=Path, required=True)
    p_vid.add_argument("--out", type=Path, required=True)
    p_vid.add_argument("--start", type=float, required=True)
    p_vid.add_argument("--end", type=float, required=True)
    p_vid.add_argument("--title", required=True)
    p_vid.add_argument("--app", action="append", required=True, help="Format: Label=/path/to/run_dir")

    p_ui = sub.add_parser("ui", help="Launch local interactive PrompterBench Wizard UI")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)

    if args.cmd == "info":
        meta = {
            "name": "PrompterBench Verification Core",
            "version": __version__,
            "license": "PolyForm-Noncommercial-1.0.0 (Non-Commercial Independent Verification Only; No Competing Product or AI Training Use)",
            "python": platform.python_version(),
            "os": platform.system().lower(),
            "verifierReady": True,
            "portalUrl": "https://teleprompterbenchmark.org/",
        }
        print(json.dumps(meta, indent=2) if args.json else f"{meta['name']} v{meta['version']} ({meta['license']})")
        return 0

    if args.cmd == "preflight":
        try:
            from .preflight import run_preflight
        except ImportError:
            print("preflight is not included in the restricted public verification bundle; use `verify-receipt`, `score-run`, `build-dataset`, or `byov`.", file=sys.stderr)
            return 2
        rep = run_preflight()
        if args.json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(f"PrompterBench Preflight — {rep.os_version} ({rep.arch})")
            print(f"  Virtual Audio Ready : {rep.virtual_audio_ready} {rep.virtual_audio_devices}")
            print(f"  ffmpeg Available    : {rep.ffmpeg_available}")
            print(f"  Screen Capture      : {rep.screen_capture_note}")
            print("  Detected Targets:")
            for a in rep.detected_apps:
                status = "READY" if a["installed"] else "not installed"
                print(f"    - {a['name']:44s} [{status}] ({a['automation']})")
        return 0

    if args.cmd == "setup-guide":
        try:
            from .preflight import generate_setup_script, run_preflight
        except ImportError:
            print("setup-guide is not included in the restricted public verification bundle.", file=sys.stderr)
            return 2
        target = args.os or run_preflight().os_name
        print(generate_setup_script(target))
        return 0

    if args.cmd == "build-dataset":
        manifest = build_public_dataset(args.out, synthetic_tone=args.synthetic_tone, version=args.version)
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "byov":
        manifest = package_byov_scenario(args.wav, args.script, args.out, scenario_id=args.id, title=args.title)
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "score-run":
        res = score_single_run(args.run_dir, args.scenario_dir, args.app_id, args.scenario_id, tracker_name=args.tracker)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "compare":
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
        suite_results: dict[str, list[dict]] = {}
        from .scorer import ScenarioScore

        for suite_name, suite_cfg in cfg["suites"].items():
            dataset_root = Path(suite_cfg["datasetRoot"])
            scenario_ids: list[str] = suite_cfg["scenarios"]
            app_entries: list[dict] = []
            for app in suite_cfg["apps"]:
                app_id = app["id"]
                runs_root = Path(app["runsRoot"])
                scored_objs: list[ScenarioScore] = []
                for sid in scenario_ids:
                    sc_dir = dataset_root / sid
                    r_dir = runs_root / sid
                    if (r_dir / "ocr.jsonl").is_file() and (r_dir / "audio.json").is_file() and (sc_dir / "voice.wav").is_file():
                        raw = score_single_run(r_dir, sc_dir, app_id, sid, tracker_name=cfg.get("tracker", "causal_viterbi_eyeline_fusion"))
                    elif (r_dir / "prompterbench-score.json").is_file():
                        raw = json.loads((r_dir / "prompterbench-score.json").read_text(encoding="utf-8-sig"))
                        if not raw.get("smoothness") and (r_dir / "trajectory.json").is_file():
                            t_pts = json.loads((r_dir / "trajectory.json").read_text(encoding="utf-8-sig"))
                            ev_list = load_events_json(sc_dir / "events.json") if (sc_dir / "events.json").is_file() else []
                            raw["smoothness"] = audit_trajectory_smoothness(t_pts, ev_list)
                        if not raw.get("provenance"):
                            raw["provenance"] = collect_run_provenance(r_dir, sc_dir if sc_dir.is_dir() else None)
                    else:
                        raw = score_single_run(r_dir, sc_dir, app_id, sid, tracker_name=cfg.get("tracker", "causal_viterbi_eyeline_fusion"))
                    # Convert back to ScenarioScore for aggregate_app_suite
                    fields = {k: v for k, v in raw.items() if k in ScenarioScore.__dataclass_fields__}
                    scored_objs.append(ScenarioScore(**fields))
                app_entries.append(aggregate_app_suite(app_id, suite_name, scored_objs, app.get("meta", {})))
            suite_results[suite_name] = app_entries

        try:
            from .report_html import write_benchmark_report
        except ImportError:
            print("HTML portal generation is not included in the restricted public verification bundle; JSON receipt scoring is available via `score-run` and `verify-receipt`.", file=sys.stderr)
            return 2
        report_info = write_benchmark_report(
            suite_results=suite_results,
            host_info=cfg.get("host", {}),
            video_clips=cfg.get("videoClips", []),
            out_dir=args.out,
            notes=cfg.get("notes", []),
            commercial_audit=cfg.get("commercialAudit", []),
            downloads=cfg.get("downloads", []),
            sign_key_path=args.sign_key,
            pub_key_path=args.pub_key,
        )
        print(json.dumps(report_info, indent=2))
        return 0

    if args.cmd == "verify-receipt":
        res = verify_receipt_file(args.receipt, pub_key_path=args.pub_key)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 2

    if args.cmd == "render-video":
        try:
            from .video_evidence import render_split_screen_video
        except ImportError:
            print("render-video is not included in the restricted public verification bundle.", file=sys.stderr)
            return 2
        pairs: list[tuple[str, Path]] = []
        for spec in args.app:
            label, path_str = spec.split("=", 1)
            pairs.append((label, Path(path_str)))
        info = render_split_screen_video(pairs, args.wav, args.out, args.start, args.end, args.title)
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "ui":
        try:
            from .ui_server import start_ui_server
        except ImportError:
            print("Local desktop UI is not included in the restricted public verification bundle; visit https://teleprompterbenchmark.org/live/ for browser optical self-testing.", file=sys.stderr)
            return 2
        srv = start_ui_server(host=args.host, port=args.port)
        print(f"PrompterBench UI running at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
