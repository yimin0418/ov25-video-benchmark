"""Unified data models and JSONL serialization for OV25 Video Benchmark.

Pure Python 3.9+ stdlib implementation (no third-party runtime dependencies).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

VALID_TRACKS = {"long_video", "grounding", "streaming"}

VALID_CAPABILITIES = {
    # Track 1: Long / Medium-Long Video Understanding
    "L1_multi_hop",
    "L2_physical_state",
    "L3_counting",
    "L4_needle_detail",
    "L5_temporal_compare",
    # Track 2: Event Localization & Grounding
    "G1_single_span",
    "G1_single_point",
    "G2_multi_span",
    "G3_grounded_qa",
    "G4_negative_abstention",
    # Track 3: Online Streaming Understanding
    "S1_realtime_perception",
    "S2_backward_memory",
    "S3_proactive_trigger",
}

VALID_QA_FORMATS = {
    "mcq_4",
    "mcq_5",
    "mcq_6",
    "exact_count",
    "temporal_grounding",
    "mcq_with_clue",
    "streaming_mcq",
    "streaming_proactive",
}

VALID_GROUNDING_TYPES = {"span", "point", "multi_span", "none", None}


@dataclass
class VideoMeta:
    """Video-level metadata stored in meta/videos.jsonl."""

    video_id: str
    source_benchmark: str
    source_orig_id: str
    video_path: str
    duration_sec: float
    clip_offset_sec: List[float] = field(default_factory=lambda: [0.0, 0.0])
    fps: Optional[float] = None
    resolution: Optional[List[int]] = None
    domain: str = "general"
    has_audio: Optional[bool] = None
    video_phash: Optional[str] = None

    def __post_init__(self) -> None:
        if self.clip_offset_sec == [0.0, 0.0] and self.duration_sec > 0:
            self.clip_offset_sec = [0.0, round(float(self.duration_sec), 3)]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoMeta":
        return cls(
            video_id=str(data["video_id"]),
            source_benchmark=str(data["source_benchmark"]),
            source_orig_id=str(data["source_orig_id"]),
            video_path=str(data["video_path"]),
            duration_sec=float(data["duration_sec"]),
            clip_offset_sec=[float(x) for x in data.get("clip_offset_sec", [0.0, float(data["duration_sec"])])],
            fps=float(data["fps"]) if data.get("fps") is not None else None,
            resolution=[int(x) for x in data["resolution"]] if data.get("resolution") is not None else None,
            domain=str(data.get("domain", "general")),
            has_audio=data.get("has_audio"),
            video_phash=data.get("video_phash"),
        )


@dataclass
class GroundTruth:
    """Ground truth payload for Track 1 & Track 2 samples."""

    answer: Optional[str] = None
    clue_intervals: List[List[float]] = field(default_factory=list)
    point_timestamp: Optional[float] = None
    point_tolerance_sec: Optional[float] = None
    is_negative: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GroundTruth":
        intervals = [[float(s), float(e)] for s, e in data.get("clue_intervals", [])]
        return cls(
            answer=str(data["answer"]) if data.get("answer") is not None else None,
            clue_intervals=intervals,
            point_timestamp=float(data["point_timestamp"]) if data.get("point_timestamp") is not None else None,
            point_tolerance_sec=float(data["point_tolerance_sec"])
            if data.get("point_tolerance_sec") is not None
            else None,
            is_negative=bool(data.get("is_negative", False)),
        )


@dataclass
class QCMeta:
    """Lightweight quality-control provenance flags."""

    train_dedup_pass: Optional[bool] = None
    cross_dedup_pass: Optional[bool] = None
    rule_sanity_pass: Optional[bool] = None
    blind_0f_pass: Optional[bool] = None
    sparse_8f_pass: Optional[bool] = None
    asr_only_pass: Optional[bool] = None
    causal_order_pass: Optional[bool] = None
    spot_checked: bool = False
    qc_notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "QCMeta":
        if not data:
            return cls()
        return cls(
            train_dedup_pass=data.get("train_dedup_pass"),
            cross_dedup_pass=data.get("cross_dedup_pass"),
            rule_sanity_pass=data.get("rule_sanity_pass"),
            blind_0f_pass=data.get("blind_0f_pass"),
            sparse_8f_pass=data.get("sparse_8f_pass"),
            asr_only_pass=data.get("asr_only_pass"),
            causal_order_pass=data.get("causal_order_pass"),
            spot_checked=bool(data.get("spot_checked", False)),
            qc_notes=data.get("qc_notes"),
        )


@dataclass
class OfflineSample:
    """Unified annotation sample for Track 1 (long_video) and Track 2 (grounding)."""

    sample_id: str
    video_id: str
    source_benchmark: str
    source_sample_id: str
    track: str
    capability: str
    qa_format: str
    question: str
    ground_truth: GroundTruth
    options: Optional[List[str]] = None
    grounding_type: Optional[str] = None
    requires_audio: bool = False
    source_task_raw: Optional[str] = None
    qc_meta: QCMeta = field(default_factory=QCMeta)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "video_id": self.video_id,
            "source_benchmark": self.source_benchmark,
            "source_sample_id": self.source_sample_id,
            "track": self.track,
            "capability": self.capability,
            "qa_format": self.qa_format,
            "grounding_type": self.grounding_type,
            "requires_audio": self.requires_audio,
            "source_task_raw": self.source_task_raw,
            "question": self.question,
            "options": self.options,
            "ground_truth": self.ground_truth.to_dict(),
            "qc_meta": self.qc_meta.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OfflineSample":
        return cls(
            sample_id=str(data["sample_id"]),
            video_id=str(data["video_id"]),
            source_benchmark=str(data["source_benchmark"]),
            source_sample_id=str(data["source_sample_id"]),
            track=str(data["track"]),
            capability=str(data["capability"]),
            qa_format=str(data["qa_format"]),
            grounding_type=data.get("grounding_type"),
            requires_audio=bool(data.get("requires_audio", False)),
            source_task_raw=data.get("source_task_raw"),
            question=str(data["question"]),
            options=list(data["options"]) if data.get("options") is not None else None,
            ground_truth=GroundTruth.from_dict(data["ground_truth"]),
            qc_meta=QCMeta.from_dict(data.get("qc_meta")),
        )


@dataclass
class StreamConfig:
    """Streaming simulator configuration for Track 3."""

    clip_start_sec: float = 0.0
    clip_end_sec: float = 0.0
    eval_step_sec: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamConfig":
        return cls(
            clip_start_sec=float(data.get("clip_start_sec", 0.0)),
            clip_end_sec=float(data.get("clip_end_sec", 0.0)),
            eval_step_sec=float(data.get("eval_step_sec", 1.0)),
        )


@dataclass
class StreamEvent:
    """Single timeline event inside a Track 3 streaming session.

    Supported event_type values:
      - 'online_mcq': query posed at timestamp_sec with options + answer
      - 'user_prompt': standing instruction issued at timestamp_sec
      - 'proactive_trigger': expected proactive response window [t_earliest, t_latest]
      - 'proactive_abstention': negative stream expecting silence throughout
    """

    event_id: str
    event_type: str
    timestamp_sec: Optional[float] = None
    content: Optional[str] = None
    question: Optional[str] = None
    options: Optional[List[str]] = None
    answer: Optional[str] = None
    referenced_history_spans: List[List[float]] = field(default_factory=list)
    is_negative: bool = False
    t_earliest: Optional[float] = None
    t_ideal: Optional[float] = None
    t_latest: Optional[float] = None
    reference_answer: Optional[str] = None
    expected_keywords: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamEvent":
        spans = [[float(s), float(e)] for s, e in data.get("referenced_history_spans", [])]
        return cls(
            event_id=str(data["event_id"]),
            event_type=str(data["event_type"]),
            timestamp_sec=float(data["timestamp_sec"]) if data.get("timestamp_sec") is not None else None,
            content=data.get("content"),
            question=data.get("question"),
            options=list(data["options"]) if data.get("options") is not None else None,
            answer=str(data["answer"]) if data.get("answer") is not None else None,
            referenced_history_spans=spans,
            is_negative=bool(data.get("is_negative", False)),
            t_earliest=float(data["t_earliest"]) if data.get("t_earliest") is not None else None,
            t_ideal=float(data["t_ideal"]) if data.get("t_ideal") is not None else None,
            t_latest=float(data["t_latest"]) if data.get("t_latest") is not None else None,
            reference_answer=data.get("reference_answer"),
            expected_keywords=list(data.get("expected_keywords", [])),
        )


@dataclass
class StreamingSession:
    """Unified Track 3 streaming session."""

    sample_id: str
    video_id: str
    source_benchmark: str
    source_sample_id: str
    capability: str
    qa_format: str
    stream_config: StreamConfig
    events: List[StreamEvent]
    track: str = "streaming"
    requires_audio: bool = False
    source_task_raw: Optional[str] = None
    qc_meta: QCMeta = field(default_factory=QCMeta)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "video_id": self.video_id,
            "source_benchmark": self.source_benchmark,
            "source_sample_id": self.source_sample_id,
            "track": self.track,
            "capability": self.capability,
            "qa_format": self.qa_format,
            "requires_audio": self.requires_audio,
            "source_task_raw": self.source_task_raw,
            "stream_config": self.stream_config.to_dict(),
            "events": [ev.to_dict() for ev in self.events],
            "qc_meta": self.qc_meta.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamingSession":
        return cls(
            sample_id=str(data["sample_id"]),
            video_id=str(data["video_id"]),
            source_benchmark=str(data["source_benchmark"]),
            source_sample_id=str(data["source_sample_id"]),
            track=str(data.get("track", "streaming")),
            capability=str(data["capability"]),
            qa_format=str(data["qa_format"]),
            requires_audio=bool(data.get("requires_audio", False)),
            source_task_raw=data.get("source_task_raw"),
            stream_config=StreamConfig.from_dict(data["stream_config"]),
            events=[StreamEvent.from_dict(e) for e in data.get("events", [])],
            qc_meta=QCMeta.from_dict(data.get("qc_meta")),
        )


# ---------------------------------------------------------------------------
# JSONL I/O utilities
# ---------------------------------------------------------------------------


def write_jsonl(path: Union[str, Path], records: Iterable[Any]) -> int:
    """Write dataclass instances or dicts to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            payload = rec.to_dict() if hasattr(rec, "to_dict") else rec
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    in_path = Path(path)
    if not in_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {in_path}:{line_no}: {exc}") from exc
    return rows


def flatten_for_eval(
    samples: Iterable[Union[OfflineSample, StreamingSession]],
    videos_by_id: Dict[str, VideoMeta],
) -> List[Dict[str, Any]]:
    """Export flat evaluation-ready records (joined with video_path and duration).

    Useful when plugging into flat-table harnesses such as lmms-eval / VLMEvalKit.
    """
    flat: List[Dict[str, Any]] = []
    for sample in samples:
        vid = videos_by_id.get(sample.video_id)
        base = {
            "sample_id": sample.sample_id,
            "video_id": sample.video_id,
            "video_path": vid.video_path if vid else "",
            "duration_sec": vid.duration_sec if vid else 0.0,
            "domain": vid.domain if vid else "general",
            "source_benchmark": sample.source_benchmark,
            "track": sample.track,
            "capability": sample.capability,
            "qa_format": sample.qa_format,
            "requires_audio": sample.requires_audio,
        }
        if isinstance(sample, OfflineSample):
            base.update(
                {
                    "question": sample.question,
                    "options": sample.options,
                    "answer": sample.ground_truth.answer,
                    "clue_intervals": sample.ground_truth.clue_intervals,
                    "point_timestamp": sample.ground_truth.point_timestamp,
                    "point_tolerance_sec": sample.ground_truth.point_tolerance_sec,
                    "is_negative": sample.ground_truth.is_negative,
                    "grounding_type": sample.grounding_type,
                }
            )
        else:
            base.update(
                {
                    "stream_config": sample.stream_config.to_dict(),
                    "events": [e.to_dict() for e in sample.events],
                }
            )
        flat.append(base)
    return flat
