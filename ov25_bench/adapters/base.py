"""Shared helpers for parsing timestamps, normalizing MCQ options, and window cropping."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_PREFIX_RE = re.compile(r"^\s*([A-Z])\s*[\.\):：、]\s*(.*)$", re.DOTALL)


def load_json_or_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load annotation records from either .json (list or dict wrapper) or .jsonl."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("data", "annotations", "samples", "items", "videos"):
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
        # Some benchmarks map id -> record dict
        if all(isinstance(v, dict) for v in parsed.values()):
            records = []
            for k, v in parsed.items():
                item = dict(v)
                item.setdefault("id", k)
                records.append(item)
            return records
    raise ValueError(f"Unsupported JSON structure in {p}")


def parse_time_to_sec(value: Any) -> Optional[float]:
    """Convert numeric seconds or HH:MM:SS / MM:SS / '125.5s' strings to float seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    # Strip trailing 's' / 'sec' / 'seconds'
    cleaned = re.sub(r"\s*(seconds?|secs?|s)\s*$", "", text, flags=re.IGNORECASE)
    if ":" in cleaned:
        parts = cleaned.split(":")
        try:
            nums = [float(x) for x in parts]
        except ValueError:
            return None
        if len(nums) == 2:
            return nums[0] * 60.0 + nums[1]
        if len(nums) == 3:
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_intervals(raw: Any) -> List[List[float]]:
    """Normalize diverse span representations into sorted [[start, end], ...] float lists.

    Handles:
      - [[15.0, 31.0], [45.0, 52.0]]
      - [15.0, 31.0] (single interval)
      - [15.0, 31.0, 45.0, 52.0] (flat even-length list from E.T. Bench)
      - [["00:15", "00:31"]]
    """
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) == 0:
        return []

    spans: List[List[float]] = []
    if all(isinstance(x, (int, float, str)) for x in raw):
        nums = [parse_time_to_sec(x) for x in raw]
        nums_valid = [x for x in nums if x is not None]
        if len(nums_valid) >= 2 and len(nums_valid) % 2 == 0:
            for i in range(0, len(nums_valid), 2):
                s, e = nums_valid[i], nums_valid[i + 1]
                spans.append([round(min(s, e), 3), round(max(s, e), 3)])
        return sorted(spans, key=lambda pair: (pair[0], pair[1]))

    for elem in raw:
        if isinstance(elem, (list, tuple)) and len(elem) == 2:
            s = parse_time_to_sec(elem[0])
            e = parse_time_to_sec(elem[1])
            if s is not None and e is not None:
                spans.append([round(min(s, e), 3), round(max(s, e), 3)])
        elif isinstance(elem, dict):
            s = parse_time_to_sec(elem.get("start", elem.get("start_sec", elem.get("t_start"))))
            e = parse_time_to_sec(elem.get("end", elem.get("end_sec", elem.get("t_end"))))
            if s is not None and e is not None:
                spans.append([round(min(s, e), 3), round(max(s, e), 3)])
    return sorted(spans, key=lambda pair: (pair[0], pair[1]))


def normalize_options(
    raw_options: Union[Sequence[str], Dict[str, str]],
    raw_answer: Any,
) -> Tuple[List[str], str, str]:
    """Normalize MCQ options into ['A. ...', 'B. ...'] + canonical single letter + qa_format.

    Supports:
      - list of raw texts + int index (e.g., LongVideoBench correct_choice=2, E.T. Bench p=0)
      - list of 'A. text' strings + letter 'A'
      - dict {'A': 'text', 'B': 'text'} + letter 'A'
      - answer given as matching option text (e.g., CG-Bench right_answer)
    """
    ordered_texts: List[str] = []
    if isinstance(raw_options, dict):
        keys = sorted(raw_options.keys())
        for k in keys:
            ordered_texts.append(str(raw_options[k]).strip())
    else:
        for item in raw_options:
            s = str(item).strip()
            m = _PREFIX_RE.match(s)
            if m:
                ordered_texts.append(m.group(2).strip())
            else:
                ordered_texts.append(s)

    if len(ordered_texts) < 2 or len(ordered_texts) > len(OPTION_LETTERS):
        raise ValueError(f"Unsupported option count: {len(ordered_texts)}")

    formatted = [f"{OPTION_LETTERS[i]}. {txt}" for i, txt in enumerate(ordered_texts)]

    # Resolve canonical answer letter
    answer_letter: Optional[str] = None
    if isinstance(raw_answer, int):
        if 0 <= raw_answer < len(ordered_texts):
            answer_letter = OPTION_LETTERS[raw_answer]
    elif raw_answer is not None:
        ans_str = str(raw_answer).strip()
        if ans_str.isdigit():
            idx = int(ans_str)
            if 0 <= idx < len(ordered_texts):
                answer_letter = OPTION_LETTERS[idx]
        elif len(ans_str) == 1 and ans_str.upper() in OPTION_LETTERS[: len(ordered_texts)]:
            answer_letter = ans_str.upper()
        else:
            # Check prefix like 'B. something'
            m = _PREFIX_RE.match(ans_str)
            if m and m.group(1) in OPTION_LETTERS[: len(ordered_texts)]:
                answer_letter = m.group(1)
            else:
                # Match by exact option text (case-insensitive)
                ans_lower = ans_str.lower()
                for idx, txt in enumerate(ordered_texts):
                    if txt.lower() == ans_lower:
                        answer_letter = OPTION_LETTERS[idx]
                        break

    if answer_letter is None:
        raise ValueError(f"Cannot resolve answer {raw_answer!r} against {len(ordered_texts)} options")

    n_opts = len(ordered_texts)
    qa_format = f"mcq_{n_opts}" if n_opts in (4, 5, 6) else "mcq_4"
    return formatted, answer_letter, qa_format


def make_video_id(source_abbr: str, orig_id: str) -> str:
    """Create a deterministic, filesystem-safe video_id."""
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", str(orig_id)).strip("_")
    if len(clean) > 36:
        digest = hashlib.md5(str(orig_id).encode("utf-8")).hexdigest()[:8]
        clean = f"{clean[:24]}_{digest}"
    return f"ov25_{source_abbr}_{clean}"


def clip_window_and_shift(
    duration_sec: float,
    clue_intervals: List[List[float]],
    target_min_sec: float = 180.0,
    target_max_sec: float = 600.0,
    margin_sec: float = 20.0,
) -> Optional[Tuple[List[float], List[List[float]]]]:
    """Compute a 3-10 min window enclosing all clue_intervals and shift timestamps.

    Useful when adapting >10 min videos (e.g., CG-Bench 10-15 min clips) down to [180s, 600s].
    Returns (clip_offset_sec [win_start, win_end], shifted_intervals) or None if clues span > target_max_sec.
    """
    if duration_sec < target_min_sec:
        return None
    if duration_sec <= target_max_sec:
        return [0.0, round(duration_sec, 3)], clue_intervals

    if not clue_intervals:
        return [0.0, round(target_max_sec, 3)], []

    earliest = min(s for s, _ in clue_intervals)
    latest = max(e for _, e in clue_intervals)
    span_needed = latest - earliest
    if span_needed + 2 * margin_sec > target_max_sec:
        return None

    # Center a window of size min(duration_sec, target_max_sec) around clues
    win_len = min(duration_sec, target_max_sec)
    center = 0.5 * (earliest + latest)
    win_start = max(0.0, min(center - 0.5 * win_len, duration_sec - win_len))
    win_end = win_start + win_len

    # Verify all clues sit comfortably inside window
    if earliest < win_start or latest > win_end:
        return None

    shifted = [[round(s - win_start, 3), round(e - win_start, 3)] for s, e in clue_intervals]
    return [round(win_start, 3), round(win_end, 3)], shifted
