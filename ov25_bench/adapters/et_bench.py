"""Adapter for E.T. Bench (Track 2: Event Localization & Temporal Grounding, 3-10 min)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ..schema import GroundTruth, OfflineSample, QCMeta, VideoMeta
from .base import load_json_or_jsonl, make_video_id, normalize_options, parse_intervals, parse_time_to_sec

# E.T. Bench official 12 task abbreviations
_GROUNDING_TASKS = {"tvg", "epm", "tal", "evs", "vhd", "dvc", "slc", "tem"}
_MCQ_TASKS = {"rar", "eca", "rvq", "gvq"}


def _extract_et_targets(row: Dict) -> Tuple[List[List[float]], Optional[float]]:
    """Extract spans or instant point timestamp from E.T. Bench 'tgt' field."""
    raw_tgt = row.get("tgt")
    if raw_tgt is None:
        return [], None

    # Single point timestamp e.g. tgt: [124.5] or tgt: 124.5
    if isinstance(raw_tgt, (int, float)):
        return [], round(float(raw_tgt), 3)
    if isinstance(raw_tgt, list) and len(raw_tgt) == 1 and isinstance(raw_tgt[0], (int, float, str)):
        pt = parse_time_to_sec(raw_tgt[0])
        return [], round(pt, 3) if pt is not None else None

    spans = parse_intervals(raw_tgt)
    # Collapse zero-length or <3s single span into instant point localization
    if len(spans) == 1 and (spans[0][1] - spans[0][0]) < 3.0:
        center = round(0.5 * (spans[0][0] + spans[0][1]), 3)
        return [], center
    return spans, None


def adapt_et_bench(
    annotation_path: Union[str, Path],
    video_root: str = "videos/et_bench",
    min_duration_sec: float = 180.0,
    max_duration_sec: float = 600.0,
    max_videos: Optional[int] = None,
    max_samples_per_video: int = 3,
    point_tolerance_sec: float = 2.0,
    seed: int = 42,
) -> Tuple[List[VideoMeta], List[OfflineSample]]:
    """Parse E.T. Bench JSON (etbench_txt_v1.0.json) into Track 2 VideoMeta + OfflineSample lists."""
    rows = load_json_or_jsonl(annotation_path)

    by_video: Dict[str, List[Dict]] = {}
    for row in rows:
        duration = float(row.get("duration", 0.0) or 0.0)
        if not (min_duration_sec <= duration <= max_duration_sec):
            continue
        raw_video_rel = str(row.get("video", "")).strip()
        if not raw_video_rel:
            continue
        task = str(row.get("task", "")).strip().lower()
        if task and task not in _GROUNDING_TASKS and task not in _MCQ_TASKS:
            continue
        by_video.setdefault(raw_video_rel, []).append(row)

    video_keys = sorted(by_video.keys())
    if max_videos is not None and len(video_keys) > max_videos:
        rng = random.Random(seed)
        video_keys = sorted(rng.sample(video_keys, max_videos))

    videos: List[VideoMeta] = []
    samples: List[OfflineSample] = []

    for raw_video_rel in video_keys:
        group = by_video[raw_video_rel][:max_samples_per_video]
        first = group[0]
        duration = float(first["duration"])
        orig_stem = Path(raw_video_rel).stem
        source_sub = str(first.get("source", Path(raw_video_rel).parent.name or "etbench"))
        orig_id = f"{source_sub}_{orig_stem}"
        vid_id = make_video_id("etb", orig_id)
        video_path = str(Path(video_root) / raw_video_rel)

        videos.append(
            VideoMeta(
                video_id=vid_id,
                source_benchmark="et_bench",
                source_orig_id=orig_stem,
                video_path=video_path,
                duration_sec=round(duration, 3),
                domain=source_sub,
                has_audio=True,
            )
        )

        for idx, row in enumerate(group):
            task = str(row.get("task", "tvg")).strip().lower()
            src_idx = str(row.get("idx", f"{orig_stem}_{idx}"))
            question = str(row.get("q") or row.get("question") or "").strip()
            if not question:
                continue

            spans, point_ts = _extract_et_targets(row)
            is_negative = bool(row.get("is_negative", False)) or (
                not spans and point_ts is None and task in _GROUNDING_TASKS
            )

            raw_opts = row.get("o") or row.get("options")
            raw_ans = row.get("p") if row.get("p") is not None else row.get("answer")

            if raw_opts and raw_ans is not None:
                # Grounded QA (MCQ + temporal clue)
                try:
                    options, answer_letter, _ = normalize_options(raw_opts, raw_ans)
                except ValueError:
                    continue
                capability = "G3_grounded_qa"
                qa_format = "mcq_with_clue"
                grounding_type = "point" if point_ts is not None else ("multi_span" if len(spans) > 1 else "span")
                gt = GroundTruth(
                    answer=answer_letter,
                    clue_intervals=spans,
                    point_timestamp=point_ts,
                    point_tolerance_sec=point_tolerance_sec if point_ts is not None else None,
                    is_negative=False,
                )
            elif is_negative:
                options = None
                capability = "G4_negative_abstention"
                qa_format = "temporal_grounding"
                grounding_type = "none"
                gt = GroundTruth(answer=None, clue_intervals=[], is_negative=True)
            elif point_ts is not None:
                options = None
                capability = "G1_single_point"
                qa_format = "temporal_grounding"
                grounding_type = "point"
                gt = GroundTruth(
                    answer=None,
                    clue_intervals=[],
                    point_timestamp=point_ts,
                    point_tolerance_sec=point_tolerance_sec,
                    is_negative=False,
                )
            else:
                options = None
                capability = "G2_multi_span" if len(spans) > 1 else "G1_single_span"
                qa_format = "temporal_grounding"
                grounding_type = "multi_span" if len(spans) > 1 else "span"
                gt = GroundTruth(
                    answer=None,
                    clue_intervals=spans,
                    is_negative=False,
                )

            samples.append(
                OfflineSample(
                    sample_id=f"ov25_t2_etb_{src_idx}",
                    video_id=vid_id,
                    source_benchmark="et_bench",
                    source_sample_id=src_idx,
                    track="grounding",
                    capability=capability,
                    qa_format=qa_format,
                    grounding_type=grounding_type,
                    requires_audio=False,
                    source_task_raw=task,
                    question=question,
                    options=options,
                    ground_truth=gt,
                    qc_meta=QCMeta(),
                )
            )

    return videos, samples
