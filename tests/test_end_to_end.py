"""End-to-end automated verification for OV25 Benchmark prototype toolkit."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ov25_bench.adapters import adapt_et_bench, adapt_longvideobench, adapt_ovo_bench
from ov25_bench.adapters.base import clip_window_and_shift, normalize_options, parse_time_to_sec
from ov25_bench.eval import evaluate_all, multi_span_matching_f1, temporal_iou
from ov25_bench.qc import load_exclusion_set, run_blind_text_filter, run_step1_qc
from ov25_bench.qc.blind_filter import extract_option_letter
from ov25_bench.schema import OfflineSample, StreamingSession, read_jsonl

FIXTURES = ROOT / "tests" / "fixtures"


class TestOV25BenchmarkPrototype(unittest.TestCase):
    def test_base_helpers(self) -> None:
        self.assertAlmostEqual(parse_time_to_sec("02:15.5"), 135.5)
        self.assertAlmostEqual(parse_time_to_sec("01:02:03"), 3723.0)
        self.assertAlmostEqual(parse_time_to_sec("45.2s"), 45.2)

        opts, ans, fmt = normalize_options(["Apple", "Banana", "Cherry", "Date"], 2)
        self.assertEqual(opts, ["A. Apple", "B. Banana", "C. Cherry", "D. Date"])
        self.assertEqual(ans, "C")
        self.assertEqual(fmt, "mcq_4")

        # Option letter parser edge cases
        self.assertEqual(extract_option_letter("A camera is visible, so the answer is B."), "B")
        self.assertEqual(extract_option_letter("最终答案是：D"), "D")
        self.assertIsNone(extract_option_letter("A person walks into a kitchen and opens the fridge."))

        # Test >10 min window cropping & timestamp shift (for CG-Bench style videos)
        cropped = clip_window_and_shift(
            duration_sec=800.0,
            clue_intervals=[[410.0, 435.0], [500.0, 520.0]],
            target_min_sec=180.0,
            target_max_sec=600.0,
        )
        self.assertIsNotNone(cropped)
        offset, shifted = cropped  # type: ignore[misc]
        self.assertAlmostEqual(offset[1] - offset[0], 600.0)
        self.assertGreaterEqual(shifted[0][0], 0.0)
        self.assertLessEqual(shifted[-1][1], 600.0)

    def test_adapters_and_step1_qc(self) -> None:
        v1, s1 = adapt_longvideobench(FIXTURES / "lvb_val_sample.json")
        v2, s2 = adapt_et_bench(FIXTURES / "etbench_sample.json")
        v3, s3 = adapt_ovo_bench(FIXTURES / "ovo_bench_sample.json")

        # Short video (45s) filtered out at adapter stage
        self.assertNotIn("short_vid", {v.source_orig_id for v in v1})

        train_excl = load_exclusion_set(FIXTURES / "train_exclude.txt")
        qc = run_step1_qc(
            videos=v1 + v2 + v3,
            track1_samples=s1,
            track2_samples=s2,
            track3_sessions=s3,
            train_exclude_ids=train_excl,
        )

        # Verify train leakage caught
        self.assertEqual(qc.summary["rejected_by_reason"].get("VIDEO_ERR_TRAIN_LEAKAGE_ID"), 1)
        # Verify cross-benchmark duplicate video (SHARED_YT_DUP_001) kept E.T. Bench over LVB
        self.assertEqual(qc.summary["rejected_by_reason"].get("VIDEO_ERR_CROSS_BENCHMARK_DUP_ID"), 1)
        kept_sources_for_shared = [
            v.source_benchmark for v in qc.videos if v.source_orig_id == "SHARED_YT_DUP_001"
        ]
        self.assertEqual(kept_sources_for_shared, ["et_bench"])

        # Verify out-of-bounds span (idx=106) rejected
        self.assertEqual(qc.summary["rejected_by_reason"].get("ERR_SPAN_OUT_OF_BOUNDS"), 1)
        # Verify streaming causal leak (ovo_back_causal_bad) rejected
        self.assertEqual(qc.summary["rejected_by_reason"].get("ERR_CAUSAL_LEAK_BACKWARD"), 1)

        # Verify surviving counts
        self.assertEqual(len(qc.track1_samples), 2)
        self.assertEqual(len(qc.track2_samples), 5)  # single span, multi span, point, grounded qa, negative
        self.assertEqual(len(qc.track3_sessions), 4)  # realtime, backward, proactive pos, proactive neg

    def test_blind_text_filter(self) -> None:
        _, s1 = adapt_longvideobench(FIXTURES / "lvb_val_sample.json")
        # Mock blind solver that always answers "A" -> drops sample whose GT is A
        kept, dropped, stats = run_blind_text_filter(
            samples=s1[:2],
            solvers=[lambda _prompt: "A"],
            drop_if_correct_at_least=1,
        )
        self.assertEqual(len(dropped), 1)
        self.assertEqual(len(kept), 1)
        self.assertFalse(dropped[0].qc_meta.blind_0f_pass)
        self.assertTrue(kept[0].qc_meta.blind_0f_pass)
        self.assertAlmostEqual(stats["shortcut_rate"], 0.5)

    def test_metrics_math(self) -> None:
        self.assertAlmostEqual(temporal_iou([10.0, 20.0], [15.0, 25.0]), 5.0 / 15.0)
        prec, rec, f1 = multi_span_matching_f1(
            pred_spans=[[46.0, 57.0], [208.0, 225.0], [10.0, 20.0]],
            gt_spans=[[45.0, 58.0], [210.0, 224.0], [350.0, 365.0]],
            iou_thresh=0.5,
        )
        self.assertAlmostEqual(prec, 2.0 / 3.0)
        self.assertAlmostEqual(rec, 2.0 / 3.0)
        self.assertAlmostEqual(f1, 2.0 / 3.0)

    def test_native_ovo_far_formats(self) -> None:
        """Verify native OVO-Bench CRR, SSR, and REC schemas convert cleanly & pass QC."""
        native_rows = [
            {
                "id": 1468,
                "task": "CRR",
                "video": "MovieNet/tt0048028.mp4",
                "question": "What action does the woman take toward the black car?",
                "answer": "She walks past the car.",
                "ask_time": 297,
                "clue_time": 308,
                "test_info": [
                    {"realtime": 297, "type": 0},
                    {"realtime": 310, "type": 1},
                    {"realtime": 318, "type": 1},
                ],
            },
            {
                "id": 1516,
                "task": "SSR",
                "video": "COIN/xZecGPPhbHE.mp4",
                "tutorial": "PutOnHairExtensions",
                "all_steps": ["pull up hair", "put on extensions", "comb hair"],
                "start_time": [25, 90, 200],
                "end_time": [35, 110, 220],
            },
            {
                "id": 1558,
                "task": "REC",
                "video": "perception_test/video_4017.mp4",
                "activity": "breaking something",
                "start_times": [20, 190],
                "end_times": [30, 205],
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "ovo_native.json"
            p.write_text(json.dumps(native_rows), encoding="utf-8")
            vids, sess = adapt_ovo_bench(p)
            self.assertEqual(len(vids), 3)
            self.assertEqual(len(sess), 3)
            qc = run_step1_qc(vids, [], [], sess)
            self.assertEqual(len(qc.track3_sessions), 3)
            self.assertEqual(qc.summary["rejected_by_reason"], {})

    def test_lvb_subtitle_filter(self) -> None:
        """Verify subtitle-dependent LongVideoBench questions are dropped under visual_only=True."""
        rows = [
            {
                "id": "sub_0",
                "video_id": "v_sub",
                "duration": 300.0,
                "question_category": "TOS",
                "question": "Which subtitles appear at the same time as the man on stage?",
                "candidates": ["a", "b", "c", "d"],
                "correct_choice": 0,
            },
            {
                "id": "vis_0",
                "video_id": "v_vis",
                "duration": 300.0,
                "question_category": "SAA",
                "question": "After the meat is placed into the pot, what color does the broth become?",
                "candidates": ["Red", "White", "Brown", "Clear"],
                "correct_choice": 2,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "lvb_sub.json"
            p.write_text(json.dumps(rows), encoding="utf-8")
            _, vis_only = adapt_longvideobench(p, visual_only=True)
            _, with_sub = adapt_longvideobench(p, visual_only=False)
            self.assertEqual(len(vis_only), 1)
            self.assertEqual(vis_only[0].capability, "L2_physical_state")
            self.assertEqual(len(with_sub), 2)
            self.assertTrue(any(s.requires_audio for s in with_sub))

    def test_cli_build_and_evaluate_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "proto"
            report_path = Path(tmpdir) / "eval_report.json"

            build_cmd = [
                sys.executable,
                str(ROOT / "scripts" / "build_prototype.py"),
                "--lvb",
                str(FIXTURES / "lvb_val_sample.json"),
                "--etbench",
                str(FIXTURES / "etbench_sample.json"),
                "--ovo",
                str(FIXTURES / "ovo_bench_sample.json"),
                "--train-exclude-ids",
                str(FIXTURES / "train_exclude.txt"),
                "--out",
                str(out_dir),
                "--export-flat",
            ]
            subprocess.run(build_cmd, check=True, capture_output=True, text=True)

            # Verify files generated
            self.assertTrue((out_dir / "meta" / "videos.jsonl").exists())
            self.assertTrue((out_dir / "annotations" / "track1_video_qa.jsonl").exists())
            self.assertTrue((out_dir / "annotations" / "track2_grounding.jsonl").exists())
            self.assertTrue((out_dir / "annotations" / "track3_streaming.jsonl").exists())
            self.assertTrue((out_dir / "annotations" / "flat_eval_all.jsonl").exists())
            self.assertTrue((out_dir / "qc_logs" / "qc_summary.json").exists())

            eval_cmd = [
                sys.executable,
                str(ROOT / "scripts" / "evaluate_predictions.py"),
                "--bench-dir",
                str(out_dir),
                "--preds",
                str(FIXTURES / "sample_predictions.jsonl"),
                "--out",
                str(report_path),
            ]
            subprocess.run(eval_cmd, check=True, capture_output=True, text=True)
            report = json.loads(report_path.read_text(encoding="utf-8"))

            # Track 1: 1 raw pass + 1 unparsed recovered by retry -> raw=50%, retry=100%, unparsed=50%
            t1 = report["track1_long_video"]
            self.assertEqual(t1["raw_acc"], 50.0)
            self.assertEqual(t1["retry_acc"], 100.0)
            self.assertEqual(t1["unparsed_rate"], 50.0)

            # Track 2: verify all 5 sub-metrics computed cleanly
            t2 = report["track2_grounding"]
            self.assertGreater(t2["G1_single_span"]["mIoU"], 80.0)
            self.assertEqual(t2["G1_single_point"]["Point_Acc@2s"], 100.0)
            self.assertAlmostEqual(t2["G2_multi_span"]["Multi_F1@0.5"], 66.67)
            self.assertEqual(t2["G3_grounded_qa"]["Joint_Grounded_Acc@0.5"], 100.0)
            self.assertEqual(t2["G4_negative_abstention"]["Abstention_Acc"], 100.0)

            # Track 3: realtime=100%, backward=100% (>3m bucket), proactive F1=100%, delay=3.0s, silence=100%
            t3 = report["track3_streaming"]
            self.assertEqual(t3["S1_realtime_perception"]["RealTime_Acc"], 100.0)
            self.assertEqual(t3["S2_backward_memory"]["Backward_Acc"], 100.0)
            self.assertIn(">3m", t3["S2_backward_memory"]["by_lookback_lag"])
            self.assertEqual(t3["S3_proactive_trigger"]["Event_F1"], 100.0)
            self.assertEqual(t3["S3_proactive_trigger"]["Mean_Trigger_Delay_sec"], 3.0)
            self.assertEqual(t3["S3_proactive_trigger"]["Silence_Specificity"], 100.0)


if __name__ == "__main__":
    unittest.main()
