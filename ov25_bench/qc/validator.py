"""Step 1 QC: training-set & cross-benchmark dedup, schema, timestamp, and causal checks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ..schema import (
    OfflineSample,
    StreamingSession,
    VALID_CAPABILITIES,
    VALID_GROUNDING_TYPES,
    VALID_QA_FORMATS,
    VALID_TRACKS,
    VideoMeta,
)

# Priority when the same raw video appears across multiple source benchmarks
_SOURCE_PRIORITY = {
    "cg_bench": 5,
    "et_bench": 4,
    "timelens_bench": 4,
    "ovo_bench": 3,
    "proactive_video_qa": 3,
    "longvideobench": 2,
    "mlvu": 2,
}


@dataclass
class QCResult:
    videos: List[VideoMeta]
    track1_samples: List[OfflineSample]
    track2_samples: List[OfflineSample]
    track3_sessions: List[StreamingSession]
    summary: Dict[str, Any] = field(default_factory=dict)


def load_exclusion_set(path: Optional[Union[str, Path]]) -> Set[str]:
    """Load newline-delimited IDs or pHashes (e.g. OV25 train video_ids) to exclude."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Exclusion list not found: {p}")
    items: Set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        token = line.strip()
        if token and not token.startswith("#"):
            items.add(token)
    return items


def _check_mcq_options(options: Optional[List[str]], answer: Optional[str]) -> Optional[str]:
    if not options or len(options) < 2:
        return "ERR_MCQ_TOO_FEW_OPTIONS"
    cleaned = [o.strip() for o in options]
    if any(not o for o in cleaned):
        return "ERR_MCQ_EMPTY_OPTION"
    # Check duplicate option texts after stripping leading 'A. '
    bodies = [o.split(".", 1)[1].strip().lower() if len(o) > 2 and o[1] == "." else o.lower() for o in cleaned]
    if len(set(bodies)) != len(bodies):
        return "ERR_MCQ_DUPLICATE_OPTIONS"
    if not answer or len(answer) != 1:
        return "ERR_MCQ_INVALID_ANSWER"
    valid_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options)]
    if answer.upper() not in valid_letters:
        return "ERR_MCQ_ANSWER_OUT_OF_RANGE"
    return None


def _check_spans(spans: List[List[float]], duration_sec: float, eps: float = 0.5) -> Optional[str]:
    prev_end = -1.0
    for span in spans:
        if len(span) != 2:
            return "ERR_SPAN_MALFORMED"
        s, e = span
        if s < -eps or e > duration_sec + eps or s >= e:
            return "ERR_SPAN_OUT_OF_BOUNDS"
        if prev_end >= 0 and s < prev_end - eps:
            return "ERR_SPAN_OVERLAP"
        prev_end = e
    return None


def _validate_offline_sample(
    sample: OfflineSample,
    video: VideoMeta,
) -> Optional[str]:
    if sample.track not in VALID_TRACKS:
        return "ERR_INVALID_TRACK"
    if sample.capability not in VALID_CAPABILITIES:
        return "ERR_INVALID_CAPABILITY"
    if sample.qa_format not in VALID_QA_FORMATS:
        return "ERR_INVALID_QA_FORMAT"
    if sample.grounding_type not in VALID_GROUNDING_TYPES:
        return "ERR_INVALID_GROUNDING_TYPE"
    if not sample.question.strip():
        return "ERR_EMPTY_QUESTION"

    gt = sample.ground_truth

    # MCQ check
    if sample.qa_format.startswith("mcq"):
        err = _check_mcq_options(sample.options, gt.answer)
        if err:
            return err

    # Grounding & timestamp checks
    if gt.is_negative:
        if gt.clue_intervals or gt.point_timestamp is not None:
            return "ERR_NEGATIVE_HAS_TIMESTAMPS"
    else:
        if gt.clue_intervals:
            err = _check_spans(gt.clue_intervals, video.duration_sec)
            if err:
                return err
        if gt.point_timestamp is not None:
            if gt.point_timestamp < 0.0 or gt.point_timestamp > video.duration_sec + 0.5:
                return "ERR_POINT_OUT_OF_BOUNDS"
        if sample.track == "grounding" and not gt.clue_intervals and gt.point_timestamp is None:
            return "ERR_GROUNDING_MISSING_TARGET"

    return None


def _validate_streaming_session(
    session: StreamingSession,
    video: VideoMeta,
    eps: float = 0.5,
) -> Optional[str]:
    if session.capability not in VALID_CAPABILITIES:
        return "ERR_INVALID_CAPABILITY"
    if session.qa_format not in VALID_QA_FORMATS:
        return "ERR_INVALID_QA_FORMAT"

    cfg = session.stream_config
    if cfg.clip_start_sec < 0 or cfg.clip_end_sec <= cfg.clip_start_sec:
        return "ERR_STREAM_INVALID_CLIP_RANGE"
    if cfg.clip_end_sec > video.duration_sec + eps:
        return "ERR_STREAM_CLIP_EXCEEDS_DURATION"
    if not session.events:
        return "ERR_STREAM_NO_EVENTS"

    latest_prompt_t: Optional[float] = None
    for ev in session.events:
        if ev.event_type == "online_mcq":
            if ev.timestamp_sec is None or not (cfg.clip_start_sec < ev.timestamp_sec <= cfg.clip_end_sec + eps):
                return "ERR_STREAM_QUERY_TIME_OUT_OF_BOUNDS"
            if not (ev.question or "").strip():
                return "ERR_EMPTY_QUESTION"
            err = _check_mcq_options(ev.options, ev.answer)
            if err:
                return err
            # Strict causality: referenced history spans must end before query timestamp
            if ev.referenced_history_spans:
                span_err = _check_spans(ev.referenced_history_spans, video.duration_sec)
                if span_err:
                    return span_err
                if max(e for _, e in ev.referenced_history_spans) > ev.timestamp_sec + eps:
                    return "ERR_CAUSAL_LEAK_BACKWARD"

        elif ev.event_type == "user_prompt":
            if ev.timestamp_sec is None or not (cfg.clip_start_sec <= ev.timestamp_sec < cfg.clip_end_sec):
                return "ERR_STREAM_PROMPT_TIME_INVALID"
            if not (ev.content or "").strip():
                return "ERR_EMPTY_PROMPT"
            latest_prompt_t = ev.timestamp_sec

        elif ev.event_type == "proactive_trigger":
            if latest_prompt_t is None:
                return "ERR_PROACTIVE_MISSING_PROMPT"
            if ev.t_earliest is None or ev.t_ideal is None or ev.t_latest is None:
                return "ERR_PROACTIVE_MISSING_WINDOW"
            if not (
                latest_prompt_t < ev.t_earliest <= ev.t_ideal <= ev.t_latest <= cfg.clip_end_sec + eps
            ):
                return "ERR_CAUSAL_LEAK_PROACTIVE"

        elif ev.event_type == "proactive_abstention":
            if latest_prompt_t is None:
                return "ERR_PROACTIVE_MISSING_PROMPT"
        else:
            return "ERR_UNKNOWN_STREAM_EVENT_TYPE"

    return None


def _evidence_centers(
    t1: List[OfflineSample],
    t2: List[OfflineSample],
    t3: List[StreamingSession],
    videos_by_id: Dict[str, VideoMeta],
) -> List[float]:
    """Compute normalized [0, 1] temporal center positions of evidence/events."""
    norm_centers: List[float] = []
    for s in t1 + t2:
        vid = videos_by_id.get(s.video_id)
        if not vid or vid.duration_sec <= 0:
            continue
        if s.ground_truth.point_timestamp is not None:
            norm_centers.append(min(1.0, max(0.0, s.ground_truth.point_timestamp / vid.duration_sec)))
        elif s.ground_truth.clue_intervals:
            for a, b in s.ground_truth.clue_intervals:
                norm_centers.append(min(1.0, max(0.0, 0.5 * (a + b) / vid.duration_sec)))
    for sess in t3:
        vid = videos_by_id.get(sess.video_id)
        if not vid or vid.duration_sec <= 0:
            continue
        for ev in sess.events:
            if ev.event_type == "online_mcq" and ev.timestamp_sec is not None:
                norm_centers.append(min(1.0, max(0.0, ev.timestamp_sec / vid.duration_sec)))
            elif ev.event_type == "proactive_trigger" and ev.t_ideal is not None:
                norm_centers.append(min(1.0, max(0.0, ev.t_ideal / vid.duration_sec)))
    return norm_centers


def run_step1_qc(
    videos: List[VideoMeta],
    track1_samples: List[OfflineSample],
    track2_samples: List[OfflineSample],
    track3_sessions: List[StreamingSession],
    train_exclude_ids: Optional[Set[str]] = None,
    train_exclude_phashes: Optional[Set[str]] = None,
    min_duration_sec: float = 180.0,
    max_duration_sec: float = 600.0,
    max_samples_per_video: int = 5,
) -> QCResult:
    """Execute Step 1 deterministic QC across videos and all three tracks."""
    train_ids = train_exclude_ids or set()
    train_phashes = train_exclude_phashes or set()
    rejected: Counter = Counter()

    # 1) Deduplicate & filter videos
    # Sort descending by source priority so higher-value annotations win cross-benchmark ties
    sorted_videos = sorted(
        videos,
        key=lambda v: (-_SOURCE_PRIORITY.get(v.source_benchmark, 1), v.video_id),
    )
    kept_videos: Dict[str, VideoMeta] = {}
    seen_orig_ids: Set[str] = set()
    seen_phashes: Set[str] = set()

    for vid in sorted_videos:
        if not (min_duration_sec <= vid.duration_sec <= max_duration_sec):
            rejected["VIDEO_ERR_DURATION_OUT_OF_RANGE"] += 1
            continue
        if vid.source_orig_id in train_ids or vid.video_id in train_ids:
            rejected["VIDEO_ERR_TRAIN_LEAKAGE_ID"] += 1
            continue
        if vid.video_phash and vid.video_phash in train_phashes:
            rejected["VIDEO_ERR_TRAIN_LEAKAGE_PHASH"] += 1
            continue
        if vid.source_orig_id in seen_orig_ids:
            rejected["VIDEO_ERR_CROSS_BENCHMARK_DUP_ID"] += 1
            continue
        if vid.video_phash and vid.video_phash in seen_phashes:
            rejected["VIDEO_ERR_CROSS_BENCHMARK_DUP_PHASH"] += 1
            continue

        seen_orig_ids.add(vid.source_orig_id)
        if vid.video_phash:
            seen_phashes.add(vid.video_phash)
        kept_videos[vid.video_id] = vid

    # 2) Validate samples & enforce per-video cap
    per_video_count: Counter = Counter()
    valid_t1: List[OfflineSample] = []
    valid_t2: List[OfflineSample] = []
    valid_t3: List[StreamingSession] = []

    def _filter_offline(items: List[OfflineSample], out: List[OfflineSample]) -> None:
        seen_ids: Set[str] = set()
        for sample in items:
            if sample.sample_id in seen_ids:
                rejected["SAMPLE_ERR_DUPLICATE_ID"] += 1
                continue
            vid = kept_videos.get(sample.video_id)
            if vid is None:
                rejected["SAMPLE_ERR_VIDEO_DROPPED"] += 1
                continue
            err = _validate_offline_sample(sample, vid)
            if err:
                rejected[err] += 1
                continue
            if per_video_count[sample.video_id] >= max_samples_per_video:
                rejected["SAMPLE_ERR_VIDEO_CAP_EXCEEDED"] += 1
                continue

            seen_ids.add(sample.sample_id)
            per_video_count[sample.video_id] += 1
            sample.qc_meta.train_dedup_pass = True
            sample.qc_meta.cross_dedup_pass = True
            sample.qc_meta.rule_sanity_pass = True
            out.append(sample)

    _filter_offline(track1_samples, valid_t1)
    _filter_offline(track2_samples, valid_t2)

    seen_sess_ids: Set[str] = set()
    for sess in track3_sessions:
        if sess.sample_id in seen_sess_ids:
            rejected["SESSION_ERR_DUPLICATE_ID"] += 1
            continue
        vid = kept_videos.get(sess.video_id)
        if vid is None:
            rejected["SESSION_ERR_VIDEO_DROPPED"] += 1
            continue
        err = _validate_streaming_session(sess, vid)
        if err:
            rejected[err] += 1
            continue
        if per_video_count[sess.video_id] >= max_samples_per_video:
            rejected["SESSION_ERR_VIDEO_CAP_EXCEEDED"] += 1
            continue

        seen_sess_ids.add(sess.sample_id)
        per_video_count[sess.video_id] += 1
        sess.qc_meta.train_dedup_pass = True
        sess.qc_meta.cross_dedup_pass = True
        sess.qc_meta.rule_sanity_pass = True
        sess.qc_meta.causal_order_pass = True
        valid_t3.append(sess)

    # Keep only videos that actually have >= 1 surviving annotation
    referenced_vid_ids = (
        {s.video_id for s in valid_t1}
        | {s.video_id for s in valid_t2}
        | {s.video_id for s in valid_t3}
    )
    final_videos = [v for vid_id, v in sorted(kept_videos.items()) if vid_id in referenced_vid_ids]
    final_videos_by_id = {v.video_id: v for v in final_videos}

    # Compute summary stats (duration buckets, capabilities, quintile uniformity)
    dur_buckets: Counter = Counter()
    for v in final_videos:
        if v.duration_sec < 300.0:
            dur_buckets["3_5m"] += 1
        elif v.duration_sec < 480.0:
            dur_buckets["5_8m"] += 1
        else:
            dur_buckets["8_10m"] += 1

    cap_counts: Counter = Counter()
    for s in valid_t1 + valid_t2:
        cap_counts[s.capability] += 1
    for sess in valid_t3:
        cap_counts[sess.capability] += 1

    centers = _evidence_centers(valid_t1, valid_t2, valid_t3, final_videos_by_id)
    quintiles = [0, 0, 0, 0, 0]
    for c in centers:
        q_idx = min(4, int(c * 5.0))
        quintiles[q_idx] += 1
    total_centers = len(centers) or 1
    quintile_ratios = [round(q / total_centers, 3) for q in quintiles]

    summary = {
        "input_counts": {
            "videos": len(videos),
            "track1": len(track1_samples),
            "track2": len(track2_samples),
            "track3": len(track3_sessions),
        },
        "kept_counts": {
            "videos": len(final_videos),
            "track1": len(valid_t1),
            "track2": len(valid_t2),
            "track3": len(valid_t3),
            "total_items": len(valid_t1) + len(valid_t2) + len(valid_t3),
        },
        "rejected_by_reason": dict(sorted(rejected.items())),
        "videos_by_source": dict(Counter(v.source_benchmark for v in final_videos)),
        "duration_buckets": dict(dur_buckets),
        "capability_distribution": dict(sorted(cap_counts.items())),
        "timeline_quintile_ratios": {
            "0_20pct": quintile_ratios[0],
            "20_40pct": quintile_ratios[1],
            "40_60pct": quintile_ratios[2],
            "60_80pct": quintile_ratios[3],
            "80_100pct": quintile_ratios[4],
            "uniformity_warning": any(r > 0.28 for r in quintile_ratios) and len(centers) >= 20,
        },
    }

    return QCResult(
        videos=final_videos,
        track1_samples=valid_t1,
        track2_samples=valid_t2,
        track3_sessions=valid_t3,
        summary=summary,
    )
