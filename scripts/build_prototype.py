#!/usr/bin/env python3
"""Build an OV25 Video Benchmark prototype from open-source benchmark annotations.

Example:
  python3 scripts/build_prototype.py \
    --lvb raw/longvideobench/lvb_val.json \
    --etbench raw/et_bench/etbench_txt_v1.0.json \
    --ovo raw/ovo_bench/ovo_bench_new.json \
    --max-videos-per-source 15 \
    --out ov25_benchmark_proto \
    --export-flat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution without pip install
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ov25_bench.adapters import adapt_et_bench, adapt_longvideobench, adapt_ovo_bench
from ov25_bench.qc import OpenAICompatClient, load_exclusion_set, run_blind_text_filter, run_step1_qc
from ov25_bench.schema import flatten_for_eval, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OV25 Benchmark prototype JSONL dataset.")
    parser.add_argument("--lvb", type=str, default=None, help="Path to LongVideoBench lvb_val.json")
    parser.add_argument("--etbench", type=str, default=None, help="Path to E.T. Bench etbench_txt_v1.0.json")
    parser.add_argument("--ovo", type=str, default=None, help="Path to OVO-Bench ovo_bench_new.json")
    parser.add_argument("--out", type=str, default="ov25_benchmark_proto", help="Output benchmark directory")

    parser.add_argument("--min-dur", type=float, default=180.0, help="Min video duration in seconds (default 180)")
    parser.add_argument("--max-dur", type=float, default=600.0, help="Max video duration in seconds (default 600)")
    parser.add_argument("--max-videos-per-source", type=int, default=15, help="Prototype video cap per source")
    parser.add_argument("--max-samples-per-video", type=int, default=5, help="Max tasks per video across tracks")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic subsampling")

    parser.add_argument("--train-exclude-ids", type=str, default=None, help="Text file of OV25 train video IDs to exclude")
    parser.add_argument("--train-exclude-phashes", type=str, default=None, help="Text file of OV25 train video pHashes")
    parser.add_argument(
        "--only-existing-videos",
        action="store_true",
        help="Pin built annotations strictly to videos whose MP4 already exists under <out>/<video_path>",
    )

    # Optional Step 2: 0-Frame Blind Filter via OpenAI-compatible API
    parser.add_argument("--blind-api-base", type=str, default=None, help="OpenAI-compatible API base URL for 0-frame blind test")
    parser.add_argument("--blind-api-key", type=str, default="EMPTY", help="API key for blind test endpoint")
    parser.add_argument("--blind-models", type=str, nargs="*", default=None, help="Model name(s) for 0-frame blind test")
    parser.add_argument("--blind-drop-threshold", type=int, default=1, help="Drop MCQ if >= K blind models answer correctly")

    parser.add_argument("--export-flat", action="store_true", help="Also export flattened JSONL joined with video_path/duration")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not any([args.lvb, args.etbench, args.ovo]):
        raise SystemExit("Please supply at least one source annotation path (--lvb / --etbench / --ovo).")

    all_videos = []
    t1_samples = []
    t2_samples = []
    t3_sessions = []

    max_vids_arg = None if args.only_existing_videos else args.max_videos_per_source

    if args.lvb:
        v, s = adapt_longvideobench(
            args.lvb,
            min_duration_sec=args.min_dur,
            max_duration_sec=args.max_dur,
            max_videos=max_vids_arg,
            seed=args.seed,
        )
        all_videos.extend(v)
        t1_samples.extend(s)

    if args.etbench:
        v, s = adapt_et_bench(
            args.etbench,
            min_duration_sec=args.min_dur,
            max_duration_sec=args.max_dur,
            max_videos=max_vids_arg,
            seed=args.seed,
        )
        all_videos.extend(v)
        t2_samples.extend(s)

    if args.ovo:
        v, s = adapt_ovo_bench(
            args.ovo,
            min_duration_sec=args.min_dur,
            max_duration_sec=args.max_dur,
            max_videos=max_vids_arg,
            seed=args.seed,
        )
        all_videos.extend(v)
        t3_sessions.extend(s)

    if args.only_existing_videos:
        out_root = Path(args.out)
        existing_videos = [
            v for v in all_videos if (out_root / v.video_path).exists() and (out_root / v.video_path).stat().st_size > 10_000
        ]
        existing_ids = {v.video_id for v in existing_videos}
        all_videos = existing_videos
        t1_samples = [s for s in t1_samples if s.video_id in existing_ids]
        t2_samples = [s for s in t2_samples if s.video_id in existing_ids]
        t3_sessions = [s for s in t3_sessions if s.video_id in existing_ids]

    # Step 1: Deterministic QC & Deduplication
    qc = run_step1_qc(
        videos=all_videos,
        track1_samples=t1_samples,
        track2_samples=t2_samples,
        track3_sessions=t3_sessions,
        train_exclude_ids=load_exclusion_set(args.train_exclude_ids),
        train_exclude_phashes=load_exclusion_set(args.train_exclude_phashes),
        min_duration_sec=args.min_dur,
        max_duration_sec=args.max_dur,
        max_samples_per_video=args.max_samples_per_video,
    )

    # Optional Step 2: 0-Frame Blind Filter
    if args.blind_api_base and args.blind_models:
        solvers = [
            OpenAICompatClient(args.blind_api_base, args.blind_api_key, m)
            for m in args.blind_models
        ]
        qc.track1_samples, dropped_t1, t1_blind_stats = run_blind_text_filter(
            qc.track1_samples, solvers, drop_if_correct_at_least=args.blind_drop_threshold
        )
        qc.track2_samples, dropped_t2, t2_blind_stats = run_blind_text_filter(
            qc.track2_samples, solvers, drop_if_correct_at_least=args.blind_drop_threshold
        )
        qc.summary["step2_blind_filter"] = {
            "track1": t1_blind_stats,
            "track2": t2_blind_stats,
        }
        # Prune orphaned videos after blind filtering
        used_vids = (
            {s.video_id for s in qc.track1_samples}
            | {s.video_id for s in qc.track2_samples}
            | {s.video_id for s in qc.track3_sessions}
        )
        qc.videos = [v for v in qc.videos if v.video_id in used_vids]
        qc.summary["kept_counts"]["videos_after_blind"] = len(qc.videos)

        out_dir = Path(args.out)
        write_jsonl(out_dir / "qc_logs" / "dropped_blind_shortcuts.jsonl", dropped_t1 + dropped_t2)

    # Write standardized directory layout
    out_dir = Path(args.out)
    write_jsonl(out_dir / "meta" / "videos.jsonl", qc.videos)
    write_jsonl(out_dir / "annotations" / "track1_video_qa.jsonl", qc.track1_samples)
    write_jsonl(out_dir / "annotations" / "track2_grounding.jsonl", qc.track2_samples)
    write_jsonl(out_dir / "annotations" / "track3_streaming.jsonl", qc.track3_sessions)

    if args.export_flat:
        vids_by_id = {v.video_id: v for v in qc.videos}
        flat_rows = flatten_for_eval(
            list(qc.track1_samples) + list(qc.track2_samples) + list(qc.track3_sessions),
            vids_by_id,
        )
        write_jsonl(out_dir / "annotations" / "flat_eval_all.jsonl", flat_rows)

    qc_log_path = out_dir / "qc_logs" / "qc_summary.json"
    qc_log_path.parent.mkdir(parents=True, exist_ok=True)
    qc_log_path.write_text(json.dumps(qc.summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] Built OV25 prototype at: {out_dir}")
    print(json.dumps(qc.summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
