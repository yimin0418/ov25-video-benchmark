"""Step 2 QC: 0-Frame Text-Only (and optional ASR-Only) blind-test shortcut filter.

Uses pure Python stdlib urllib to call any OpenAI-compatible Chat Completions endpoint
(e.g., local vLLM Qwen/Llama server or cloud API), plus a deterministic callable hook
for local unit tests / dry runs.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..schema import OfflineSample

_ANSWER_LETTER_RE = re.compile(r"\b([A-F])\b")

BLIND_TEXT_SYSTEM_PROMPT = (
    "You are taking a multiple-choice video comprehension test WITHOUT seeing the video. "
    "Based solely on the question text and options, guess the most likely answer. "
    "Respond ONLY with a single uppercase option letter (e.g., A, B, C, or D)."
)


class OpenAICompatClient:
    """Zero-dependency OpenAI-compatible HTTP client using urllib."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        timeout_sec: float = 90.0,
        max_tokens: int = 2048,
    ) -> None:
        self.endpoint = api_base.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.max_tokens = max_tokens

    def __call__(self, prompt: str, system_prompt: str = BLIND_TEXT_SYSTEM_PROMPT) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"]).strip()


def extract_option_letter(raw_text: str, num_options: int = 4) -> Optional[str]:
    """Parse a single MCQ option letter from model text output without false positives on 'A <noun>'."""
    if not raw_text:
        return None
    valid = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:num_options])
    stripped = raw_text.strip()
    upper = stripped.upper()
    if len(upper) == 1 and upper in valid:
        return upper

    # 1) Explicit answer patterns (English & Chinese)
    explicit = re.search(
        r"(?:ANSWER|CHOICE|OPTION|答案|选项)\s*(?:IS|ARE|为|是|[:：])?\s*\(?([A-F])\)?(?:\b|[\.\)）\s]|$)",
        upper,
    )
    if explicit and explicit.group(1) in valid:
        return explicit.group(1)

    # 2) Leading option prefix like "B." or "(C) ..."
    leading = re.match(r"^\s*\(?([A-F])\)?\s*(?:[\.\):：、]|$)", stripped)
    if leading and leading.group(1) in valid:
        return leading.group(1)

    # 3) Standalone uppercase option letters on original case (avoids "A camera..." false match)
    # Exclude "A" when immediately followed by a lowercase word (English indefinite article)
    candidates = []
    for m in re.finditer(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", stripped):
        ch = m.group(1)
        if ch not in valid:
            continue
        if ch == "A":
            tail = stripped[m.end() :]
            if re.match(r"^\s+[a-z]", tail):
                continue
        candidates.append(ch)
    if candidates:
        return candidates[-1]
    return None


def build_blind_mcq_prompt(sample: OfflineSample, asr_transcript: Optional[str] = None) -> str:
    parts: List[str] = []
    if asr_transcript:
        parts.append(f"Video Audio Transcript (ASR):\n{asr_transcript.strip()}\n")
    parts.append(f"Question: {sample.question}")
    if sample.options:
        parts.append("Options:\n" + "\n".join(sample.options))
    parts.append("Answer (single letter only):")
    return "\n".join(parts)


def run_blind_text_filter(
    samples: List[OfflineSample],
    solvers: List[Callable[[str], str]],
    drop_if_correct_at_least: int = 1,
    asr_by_video: Optional[Dict[str, str]] = None,
) -> Tuple[List[OfflineSample], List[OfflineSample], Dict[str, Any]]:
    """Run 0-frame blind test (or ASR-only test if asr_by_video is supplied).

    Samples solved correctly by >= drop_if_correct_at_least blind solvers are flagged
    as shortcuts and separated into the dropped list. Non-MCQ samples pass through unchanged.
    """
    kept: List[OfflineSample] = []
    dropped: List[OfflineSample] = []
    tested = 0
    errors = 0
    unparsed = 0

    for sample in samples:
        if not sample.qa_format.startswith("mcq") or not sample.options or not sample.ground_truth.answer:
            kept.append(sample)
            continue

        tested += 1
        transcript = asr_by_video.get(sample.video_id) if asr_by_video else None
        prompt = build_blind_mcq_prompt(sample, asr_transcript=transcript)
        gt_letter = sample.ground_truth.answer.upper()
        n_opts = len(sample.options)

        hits = 0
        for solver in solvers:
            try:
                raw_out = solver(prompt)
                pred_letter = extract_option_letter(raw_out, num_options=n_opts)
                if pred_letter is None:
                    unparsed += 1
                elif pred_letter == gt_letter:
                    hits += 1
            except Exception:
                errors += 1

        passed = hits < drop_if_correct_at_least
        if asr_by_video is not None:
            sample.qc_meta.asr_only_pass = passed
        else:
            sample.qc_meta.blind_0f_pass = passed

        if passed:
            kept.append(sample)
        else:
            sample.qc_meta.qc_notes = (
                f"Dropped by {'asr_only' if asr_by_video else 'blind_0f'} filter "
                f"(hits={hits}/{len(solvers)})"
            )
            dropped.append(sample)

    stats = {
        "mode": "asr_only" if asr_by_video is not None else "blind_0f",
        "num_solvers": len(solvers),
        "drop_threshold": drop_if_correct_at_least,
        "mcq_tested": tested,
        "kept": len(kept),
        "dropped_shortcuts": len(dropped),
        "unparsed_responses": unparsed,
        "solver_errors": errors,
        "shortcut_rate": round(len(dropped) / tested, 4) if tested else 0.0,
    }
    return kept, dropped, stats
