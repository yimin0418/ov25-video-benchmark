"""Adapter for OVO-Bench (Track 3: Online / Streaming Video Understanding, 3-10 min).

Handles the exact native schema of JoeLeelyf/OVO-Bench `data/ovo_bench_new.json`:
  - Real-Time Perception: OCR, ACR, ATR, STU, FPD, OJR (realtime + options + int gt)
  - Backward Tracing: EPM, ASI, HLD (realtime + options + int gt)
  - Forward Active Responding:
      * CRR: question + answer + ask_time + clue_time + test_info[{realtime, type}]
      * SSR: tutorial + all_steps + start_time[] + end_time[] + test_info[{realtime, step, type}]
      * REC: activity + start_times[] + end_times[] + test_info[{realtime, count}]
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ..schema import QCMeta, StreamConfig, StreamEvent, StreamingSession, VideoMeta
from .base import load_json_or_jsonl, make_video_id, normalize_options, parse_intervals, parse_time_to_sec

_REALTIME_TASKS = {"OCR", "ACR", "ATR", "STU", "FPD", "OJR"}
_BACKWARD_TASKS = {"EPM", "ASI", "HLD"}
_PROACTIVE_TASKS = {"REC", "SSR", "CRR"}


def _resolve_ovo_duration(row: Dict[str, Any]) -> float:
    """Infer effective streaming clip horizon (seconds) for an OVO-Bench entry."""
    for key in ("duration", "video_duration", "clip_end_sec"):
        val = parse_time_to_sec(row.get(key))
        if val is not None and val > 0:
            return val

    max_t = 0.0
    for key in ("realtime", "query_timestamp", "ask_time", "clue_time"):
        val = parse_time_to_sec(row.get(key))
        if val is not None:
            max_t = max(max_t, val)
    for list_key in ("end_time", "end_times", "start_time", "start_times"):
        vals = row.get(list_key)
        if isinstance(vals, list):
            for x in vals:
                t = parse_time_to_sec(x)
                if t is not None:
                    max_t = max(max_t, t)
    test_info = row.get("test_info")
    if isinstance(test_info, list):
        for item in test_info:
            if isinstance(item, dict):
                t = parse_time_to_sec(item.get("realtime") or item.get("timestamp"))
                if t is not None:
                    max_t = max(max_t, t)
    return max_t


def _build_proactive_events(
    row: Dict[str, Any],
    task_raw: str,
    clip_end_sec: float,
    default_window_sec: float = 8.0,
) -> List[StreamEvent]:
    """Convert OVO-Bench CRR / SSR / REC (and generic proactive rows) into StreamEvents."""
    events: List[StreamEvent] = []

    # 1) Native OVO-Bench CRR (Clues Reveal Responding)
    if task_raw == "CRR" and row.get("ask_time") is not None and row.get("clue_time") is not None:
        ask_t = float(parse_time_to_sec(row["ask_time"]) or 0.0)
        clue_t = float(parse_time_to_sec(row["clue_time"]) or ask_t)
        question = str(row.get("question") or "").strip()
        if not question:
            return []
        events.append(
            StreamEvent(
                event_id="e0_prompt",
                event_type="user_prompt",
                timestamp_sec=round(ask_t, 3),
                content=question,
            )
        )
        pos_times: List[float] = []
        if isinstance(row.get("test_info"), list):
            for item in row["test_info"]:
                if isinstance(item, dict) and item.get("type") == 1:
                    t = parse_time_to_sec(item.get("realtime"))
                    if t is not None:
                        pos_times.append(t)
        if bool(row.get("is_negative", False)) or (clue_t <= ask_t and not pos_times):
            events.append(StreamEvent(event_id="e1_silence", event_type="proactive_abstention", is_negative=True))
            return events

        t_earliest = max(ask_t + 0.5, clue_t)
        t_ideal = min(pos_times) if pos_times else t_earliest
        t_ideal = max(t_earliest, t_ideal)
        t_latest = max(pos_times) if pos_times else min(clip_end_sec, t_earliest + default_window_sec)
        t_latest = max(t_ideal, min(clip_end_sec, t_latest))
        events.append(
            StreamEvent(
                event_id="e1_trigger",
                event_type="proactive_trigger",
                is_negative=False,
                t_earliest=round(t_earliest, 3),
                t_ideal=round(t_ideal, 3),
                t_latest=round(t_latest, 3),
                reference_answer=str(row.get("answer") or row.get("gt") or ""),
            )
        )
        return events

    # 2) Native OVO-Bench SSR (Sequential Steps Recognition)
    if task_raw == "SSR" and isinstance(row.get("all_steps"), list) and isinstance(row.get("start_time"), list):
        tutorial = str(row.get("tutorial") or "the procedure").strip()
        all_steps = [str(s).strip() for s in row["all_steps"]]
        starts = [parse_time_to_sec(x) for x in row["start_time"]]
        ends = [parse_time_to_sec(x) for x in row.get("end_time", [])]
        prompt_text = (
            f"Track the procedure '{tutorial}' in real time and alert me as each step occurs: "
            + "; ".join(f"({i + 1}) {st}" for i, st in enumerate(all_steps))
        )
        events.append(StreamEvent(event_id="e0_prompt", event_type="user_prompt", timestamp_sec=0.0, content=prompt_text))
        for i, step_desc in enumerate(all_steps):
            if i >= len(starts) or starts[i] is None:
                continue
            s = max(0.5, float(starts[i]))
            e = float(ends[i]) if (i < len(ends) and ends[i] is not None) else min(clip_end_sec, s + default_window_sec)
            e = max(s, min(clip_end_sec, e))
            events.append(
                StreamEvent(
                    event_id=f"e{i + 1}_trigger",
                    event_type="proactive_trigger",
                    is_negative=False,
                    t_earliest=round(s, 3),
                    t_ideal=round(0.5 * (s + e), 3),
                    t_latest=round(e, 3),
                    reference_answer=step_desc,
                )
            )
        return events

    # 3) Native OVO-Bench REC (Repetition Event Count)
    if task_raw == "REC" and row.get("activity") and isinstance(row.get("start_times"), list):
        activity = str(row["activity"]).strip()
        starts = [parse_time_to_sec(x) for x in row["start_times"]]
        ends = [parse_time_to_sec(x) for x in row.get("end_times", [])]
        prompt_text = f"Monitor the video stream and proactively alert me each time '{activity}' occurs."
        events.append(StreamEvent(event_id="e0_prompt", event_type="user_prompt", timestamp_sec=0.0, content=prompt_text))
        for i, s_raw in enumerate(starts):
            if s_raw is None:
                continue
            s = max(0.5, float(s_raw))
            e = float(ends[i]) if (i < len(ends) and ends[i] is not None) else min(clip_end_sec, s + default_window_sec)
            e = max(s, min(clip_end_sec, e))
            events.append(
                StreamEvent(
                    event_id=f"e{i + 1}_trigger",
                    event_type="proactive_trigger",
                    is_negative=False,
                    t_earliest=round(s, 3),
                    t_ideal=round(0.5 * (s + e), 3),
                    t_latest=round(e, 3),
                    reference_answer=f"{activity} (count {i + 1})",
                )
            )
        return events

    # 4) Generic / fixture proactive format with prompt_time + test_info[{realtime, type}]
    prompt_t = parse_time_to_sec(row.get("prompt_time") or row.get("ask_time") or row.get("start_time")) or 0.0
    question = str(row.get("question") or row.get("instruction") or "").strip()
    if not question:
        return []

    events.append(
        StreamEvent(
            event_id="e0_prompt",
            event_type="user_prompt",
            timestamp_sec=round(prompt_t, 3),
            content=question,
        )
    )

    test_info = row.get("test_info")
    if isinstance(test_info, list) and test_info:
        positive_idx = 0
        for item in test_info:
            if not isinstance(item, dict):
                continue
            t_chk = parse_time_to_sec(item.get("realtime") or item.get("timestamp"))
            if t_chk is None:
                continue
            is_pos = bool(item.get("type") == 1 or item.get("trigger") is True or item.get("should_respond") is True)
            if is_pos:
                positive_idx += 1
                t_earliest = round(max(prompt_t + 0.5, parse_time_to_sec(item.get("t_earliest")) or t_chk), 3)
                t_ideal = round(parse_time_to_sec(item.get("t_ideal")) or t_chk, 3)
                t_latest = round(
                    parse_time_to_sec(item.get("t_latest")) or min(clip_end_sec, t_earliest + default_window_sec),
                    3,
                )
                t_latest = max(t_earliest, t_latest)
                ref_ans = item.get("reference_answer") or item.get("gt") or item.get("step")
                events.append(
                    StreamEvent(
                        event_id=f"e{positive_idx}_trigger",
                        event_type="proactive_trigger",
                        is_negative=False,
                        t_earliest=t_earliest,
                        t_ideal=min(max(t_ideal, t_earliest), t_latest),
                        t_latest=t_latest,
                        reference_answer=str(ref_ans) if ref_ans is not None else None,
                    )
                )
        if positive_idx == 0:
            events.append(StreamEvent(event_id="e1_silence", event_type="proactive_abstention", is_negative=True))
        return events

    if bool(row.get("is_negative", False)):
        events.append(StreamEvent(event_id="e1_silence", event_type="proactive_abstention", is_negative=True))
        return events

    t_earliest = parse_time_to_sec(row.get("t_earliest") or row.get("realtime"))
    if t_earliest is not None:
        t_earliest = max(prompt_t + 0.5, t_earliest)
        t_latest = parse_time_to_sec(row.get("t_latest")) or min(clip_end_sec, t_earliest + default_window_sec)
        t_latest = max(t_earliest, t_latest)
        t_ideal = parse_time_to_sec(row.get("t_ideal")) or round(0.5 * (t_earliest + t_latest), 3)
        events.append(
            StreamEvent(
                event_id="e1_trigger",
                event_type="proactive_trigger",
                is_negative=False,
                t_earliest=round(t_earliest, 3),
                t_ideal=round(min(max(t_ideal, t_earliest), t_latest), 3),
                t_latest=round(t_latest, 3),
                reference_answer=str(row.get("gt") or row.get("reference_answer") or ""),
            )
        )
    return events


def adapt_ovo_bench(
    annotation_path: Union[str, Path],
    video_root: str = "videos/ovo_bench",
    min_duration_sec: float = 180.0,
    max_duration_sec: float = 600.0,
    max_videos: Optional[int] = None,
    max_sessions_per_video: int = 3,
    eval_step_sec: float = 1.0,
    seed: int = 42,
) -> Tuple[List[VideoMeta], List[StreamingSession]]:
    """Parse OVO-Bench JSON (ovo_bench_new.json) into Track 3 VideoMeta + StreamingSession lists."""
    rows = load_json_or_jsonl(annotation_path)

    by_video: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        duration = _resolve_ovo_duration(row)
        if not (min_duration_sec <= duration <= max_duration_sec):
            continue
        raw_vid_ref = str(row.get("video") or row.get("video_id") or "").strip()
        if not raw_vid_ref:
            continue
        by_video.setdefault(raw_vid_ref, []).append(row)

    video_keys = sorted(by_video.keys())
    if max_videos is not None and len(video_keys) > max_videos:
        rng = random.Random(seed)
        video_keys = sorted(rng.sample(video_keys, max_videos))

    videos: List[VideoMeta] = []
    sessions: List[StreamingSession] = []

    for raw_vid_ref in video_keys:
        group = by_video[raw_vid_ref][:max_sessions_per_video]
        duration = max(_resolve_ovo_duration(r) for r in group)
        orig_stem = Path(raw_vid_ref).stem
        vid_id = make_video_id("ovo", orig_stem)
        video_path = str(Path(video_root) / raw_vid_ref)
        if not video_path.endswith(".mp4"):
            video_path = f"{video_path}.mp4"

        domain = str(group[0].get("domain") or Path(raw_vid_ref).parts[0] if "/" in raw_vid_ref else "general")
        videos.append(
            VideoMeta(
                video_id=vid_id,
                source_benchmark="ovo_bench",
                source_orig_id=orig_stem,
                video_path=video_path,
                duration_sec=round(duration, 3),
                domain=domain,
                has_audio=True,
            )
        )

        for idx, row in enumerate(group):
            task_raw = str(row.get("task", "")).strip().upper()
            src_id = str(row.get("id", f"{orig_stem}_{idx}"))

            if task_raw in _PROACTIVE_TASKS or str(row.get("scenario", "")).lower() == "proactive":
                events = _build_proactive_events(row, task_raw=task_raw, clip_end_sec=duration)
                if len(events) < 2:
                    continue
                sessions.append(
                    StreamingSession(
                        sample_id=f"ov25_t3_ovo_{src_id}",
                        video_id=vid_id,
                        source_benchmark="ovo_bench",
                        source_sample_id=src_id,
                        capability="S3_proactive_trigger",
                        qa_format="streaming_proactive",
                        requires_audio=False,
                        source_task_raw=task_raw or "FAR",
                        stream_config=StreamConfig(
                            clip_start_sec=0.0,
                            clip_end_sec=round(duration, 3),
                            eval_step_sec=eval_step_sec,
                        ),
                        events=events,
                        qc_meta=QCMeta(),
                    )
                )
            else:
                raw_opts = row.get("options") or row.get("candidates")
                raw_ans = row.get("gt") if row.get("gt") is not None else row.get("answer")
                if not raw_opts or raw_ans is None:
                    continue
                try:
                    options, answer_letter, _ = normalize_options(raw_opts, raw_ans)
                except ValueError:
                    continue

                query_t = parse_time_to_sec(
                    row.get("realtime") or row.get("query_timestamp") or row.get("ask_time")
                )
                if query_t is None:
                    continue

                hist_spans = parse_intervals(
                    row.get("evidence_interval") or row.get("clue_intervals") or row.get("referenced_history_spans")
                )
                if task_raw in _BACKWARD_TASKS or str(row.get("scenario", "")).lower() == "backward":
                    capability = "S2_backward_memory"
                else:
                    capability = "S1_realtime_perception"

                event = StreamEvent(
                    event_id="e0_query",
                    event_type="online_mcq",
                    timestamp_sec=round(query_t, 3),
                    question=str(row.get("question", "")).strip(),
                    options=options,
                    answer=answer_letter,
                    referenced_history_spans=hist_spans,
                )
                sessions.append(
                    StreamingSession(
                        sample_id=f"ov25_t3_ovo_{src_id}",
                        video_id=vid_id,
                        source_benchmark="ovo_bench",
                        source_sample_id=src_id,
                        capability=capability,
                        qa_format="streaming_mcq",
                        requires_audio=False,
                        source_task_raw=task_raw or "ONLINE_MCQ",
                        stream_config=StreamConfig(
                            clip_start_sec=0.0,
                            clip_end_sec=round(duration, 3),
                            eval_step_sec=eval_step_sec,
                        ),
                        events=[event],
                        qc_meta=QCMeta(),
                    )
                )

    return videos, sessions
