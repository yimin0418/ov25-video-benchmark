"""Adapter for LongVideoBench (Track 1: Medium-Long Video Understanding, 3-10 min)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ..schema import GroundTruth, OfflineSample, QCMeta, VideoMeta
from .base import load_json_or_jsonl, make_video_id, normalize_options, parse_intervals

# Map LongVideoBench question_category codes to OV25 Track 1 atomic capabilities
_LVB_CATEGORY_MAP = {
    # Referring / object / attribute / OCR detail retrieval
    "S2E": "L4_needle_detail",
    "S2O": "L4_needle_detail",
    "S2A": "L4_needle_detail",
    "E2O": "L2_physical_state",
    "O2E": "L2_physical_state",
    "T2E": "L1_multi_hop",
    "T2O": "L4_needle_detail",
    "T2A": "L4_needle_detail",
    # Global / temporal / counting / reasoning
    "E3E": "L5_temporal_compare",
    "O3O": "L2_physical_state",
    "SSS": "L5_temporal_compare",
    "SAA": "L2_physical_state",
    "SOS": "L2_physical_state",
    "TAA": "L2_physical_state",
    "TOS": "L1_multi_hop",
    "T3E": "L1_multi_hop",
    "T3O": "L1_multi_hop",
    "TOS_COUNT": "L3_counting",
}


def _infer_capability(question_category: str, question_text: str) -> str:
    q_lower = question_text.lower()
    if any(k in q_lower for k in ("how many times", "how many ", "total number of", "count of")):
        return "L3_counting"
    if any(k in q_lower for k in ("chronological", "order", "before or after", "which happened first")):
        return "L5_temporal_compare"
    cat = (question_category or "").strip().upper()
    if cat in _LVB_CATEGORY_MAP:
        return _LVB_CATEGORY_MAP[cat]
    if any(k in q_lower for k in ("move", "placed", "put", "state", "change", "opened", "closed")):
        return "L2_physical_state"
    return "L1_multi_hop"


def _is_subtitle_dependent(row: Dict) -> bool:
    """Detect LongVideoBench questions that explicitly require external subtitles/audio."""
    q = str(row.get("question", "")).lower()
    q_wo = str(row.get("question_wo_referring_query", "")).lower()
    return "subtitle" in q or "subtitle" in q_wo


def adapt_longvideobench(
    annotation_path: Union[str, Path],
    video_root: str = "videos/longvideobench",
    min_duration_sec: float = 180.0,
    max_duration_sec: float = 600.0,
    max_videos: Optional[int] = None,
    max_samples_per_video: int = 3,
    visual_only: bool = True,
    seed: int = 42,
) -> Tuple[List[VideoMeta], List[OfflineSample]]:
    """Parse LongVideoBench lvb_val.json into OV25 VideoMeta + Track 1 OfflineSample lists."""
    rows = load_json_or_jsonl(annotation_path)

    # Group eligible records by raw video_id
    by_video: Dict[str, List[Dict]] = {}
    for row in rows:
        duration = float(row.get("duration", 0.0) or 0.0)
        if not (min_duration_sec <= duration <= max_duration_sec):
            continue
        if visual_only and _is_subtitle_dependent(row):
            continue
        raw_vid = str(row.get("video_id") or Path(str(row.get("video_path", ""))).stem)
        if not raw_vid:
            continue
        # Must have ground-truth choice (skip test_wo_gt rows)
        if row.get("correct_choice") is None and row.get("answer") is None:
            continue
        by_video.setdefault(raw_vid, []).append(row)

    video_keys = sorted(by_video.keys())
    if max_videos is not None and len(video_keys) > max_videos:
        rng = random.Random(seed)
        video_keys = sorted(rng.sample(video_keys, max_videos))

    videos: List[VideoMeta] = []
    samples: List[OfflineSample] = []

    for raw_vid in video_keys:
        group = by_video[raw_vid][:max_samples_per_video]
        first = group[0]
        duration = float(first["duration"])
        vid_id = make_video_id("lvb", raw_vid)
        rel_video_file = str(first.get("video_path") or f"{raw_vid}.mp4")
        video_path = str(Path(video_root) / Path(rel_video_file).name)

        videos.append(
            VideoMeta(
                video_id=vid_id,
                source_benchmark="longvideobench",
                source_orig_id=raw_vid,
                video_path=video_path,
                duration_sec=round(duration, 3),
                domain=str(first.get("topic_category", "general")),
                has_audio=True,
            )
        )

        for idx, row in enumerate(group):
            raw_opts = row.get("candidates") or row.get("options") or []
            raw_ans = row.get("correct_choice") if row.get("correct_choice") is not None else row.get("answer")
            try:
                options, answer_letter, qa_format = normalize_options(raw_opts, raw_ans)
            except ValueError:
                continue

            question = str(row.get("question", "")).strip()
            raw_cat = str(row.get("question_category", ""))
            capability = _infer_capability(raw_cat, question)

            # Extract optional clue intervals if provided
            clues = parse_intervals(row.get("clue_intervals") or row.get("evidence_spans"))
            src_sample_id = str(row.get("id", f"{raw_vid}_{idx}"))

            samples.append(
                OfflineSample(
                    sample_id=f"ov25_t1_lvb_{src_sample_id}",
                    video_id=vid_id,
                    source_benchmark="longvideobench",
                    source_sample_id=src_sample_id,
                    track="long_video",
                    capability=capability,
                    qa_format=qa_format,
                    requires_audio=_is_subtitle_dependent(row),
                    source_task_raw=raw_cat or None,
                    question=question,
                    options=options,
                    ground_truth=GroundTruth(
                        answer=answer_letter,
                        clue_intervals=clues,
                        is_negative=False,
                    ),
                    qc_meta=QCMeta(),
                )
            )

    return videos, samples
