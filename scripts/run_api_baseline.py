#!/usr/bin/env python3
"""Zero-GPU OpenAI-compatible VLM baseline runner for OV25 Video Benchmark.

Works with any OpenAI-compatible multimodal Chat Completions endpoint
(e.g., DeepSeek Vision, Qwen-VL, GPT-4o, OpenRouter, local vLLM) using pure Python stdlib.

Supports:
  - Track 1 (long_video): uniform timestamped frame sampling across [0, duration]
  - Track 2 (grounding): denser uniform timestamped sampling + JSON span/point prompt
  - Track 3 (streaming):
      * S1/S2 online_mcq: strict causal frame sampling strictly within [0, query_timestamp]
      * S3 proactive_trigger: causal step-by-step online simulation along [prompt_t, clip_end]
  - `--zero-frame` mode: runs 0-frame text-only blind baseline with identical harness
  - Automatic resume (skips sample_ids already written to --out)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ov25_bench.schema import OfflineSample, StreamingSession, VideoMeta, read_jsonl

_MACOS_HELPER_BIN = Path("/tmp/ov25_extract_frames_macos")
_BUILD_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Cross-platform frame extraction (ffmpeg on Linux/macOS, AVFoundation fallback on macOS)
# ---------------------------------------------------------------------------


def _ensure_macos_extractor() -> Path:
    with _BUILD_LOCK:
        if _MACOS_HELPER_BIN.exists():
            return _MACOS_HELPER_BIN
        swift_src = ROOT / "scripts" / "extract_frames_macos.swift"
        if not swift_src.exists():
            raise RuntimeError(f"Missing macOS frame extractor source: {swift_src}")
        subprocess.run(
            ["swiftc", "-O", str(swift_src), "-o", str(_MACOS_HELPER_BIN)],
            check=True,
            capture_output=True,
            text=True,
        )
        return _MACOS_HELPER_BIN


def extract_frames_b64(
    video_path: Path,
    timestamps: List[float],
    max_width: int = 448,
) -> List[Tuple[float, str]]:
    """Extract JPEG frames at specified timestamps and return [(actual_sec, base64_jpeg), ...]."""
    if not timestamps:
        return []
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    with tempfile.TemporaryDirectory(prefix="ov25_frames_") as tmpdir:
        out_dir = Path(tmpdir)
        ffmpeg_bin = shutil.which("ffmpeg")
        frames_meta: List[Tuple[float, Path]] = []

        if ffmpeg_bin:
            for idx, ts in enumerate(timestamps):
                out_jpg = out_dir / f"frame_{idx:03d}.jpg"
                cmd = [
                    ffmpeg_bin,
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{max(0.0, ts):.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale='min({max_width},iw)':-2",
                    "-q:v",
                    "5",
                    str(out_jpg),
                ]
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and out_jpg.exists():
                    frames_meta.append((round(ts, 2), out_jpg))
        elif platform.system() == "Darwin" and shutil.which("swiftc"):
            helper = _ensure_macos_extractor()
            cmd = [str(helper), str(video_path), str(out_dir), str(max_width)] + [f"{max(0.0, t):.2f}" for t in timestamps]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            info = json.loads(res.stdout)
            for item in info.get("frames", []):
                p = Path(item["path"])
                if p.exists():
                    frames_meta.append((round(float(item["requested_sec"]), 2), p))
        else:
            raise RuntimeError("Neither `ffmpeg` nor macOS `swiftc` (AVFoundation) is available for frame extraction.")

        encoded: List[Tuple[float, str]] = []
        for ts, jpg in frames_meta:
            b64 = base64.b64encode(jpg.read_bytes()).decode("ascii")
            encoded.append((ts, b64))
        return encoded


def uniform_timestamps(start_sec: float, end_sec: float, num_frames: int) -> List[float]:
    if num_frames <= 0 or end_sec <= start_sec:
        return []
    if num_frames == 1:
        return [round(0.5 * (start_sec + end_sec), 2)]
    span = end_sec - start_sec
    return [round(start_sec + span * (i + 0.5) / num_frames, 2) for i in range(num_frames)]


def causal_streaming_timestamps(query_t: float, num_frames: int, focus_recent: bool = False) -> List[float]:
    """Strictly causal frame sampling within [0, query_t]."""
    if query_t <= 0 or num_frames <= 0:
        return []
    if focus_recent and num_frames >= 6 and query_t > 15.0:
        # Allocate half frames uniformly over history and half densely over last 12 seconds
        n_hist = num_frames // 2
        n_rec = num_frames - n_hist
        hist = uniform_timestamps(0.0, max(1.0, query_t - 12.0), n_hist)
        rec = [round(query_t - 12.0 + 12.0 * (i + 1) / n_rec, 2) for i in range(n_rec)]
        return sorted(set(hist + rec))
    # Ensure final timestamp sits right near query_t without exceeding it
    if num_frames == 1:
        return [round(query_t, 2)]
    return [round(query_t * i / (num_frames - 1), 2) for i in range(num_frames)]


# ---------------------------------------------------------------------------
# OpenAI-compatible Chat Completions caller
# ---------------------------------------------------------------------------


def call_vlm_api(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    frames: Optional[List[Tuple[float, str]]] = None,
    max_tokens: int = 2048,
    timeout_sec: float = 120.0,
) -> Tuple[str, Dict[str, Any]]:
    """Call OpenAI-compatible multimodal endpoint with automatic retries."""
    endpoint = api_base.rstrip("/") + "/chat/completions"
    if frames:
        user_content: Any = []
        for ts, b64 in frames:
            user_content.append({"type": "text", "text": f"[t={ts:.1f}s]"})
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        user_content.append({"type": "text", "text": user_text})
    else:
        user_content = user_text

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }

    last_err: Optional[Exception] = None
    for attempt in range(4):
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = str(msg.get("content") or "").strip()
            meta = {
                "finish_reason": data["choices"][0].get("finish_reason"),
                "usage": data.get("usage", {}),
            }
            if not content and msg.get("reasoning_content"):
                meta["reasoning_truncated"] = True
            return content, meta
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403):
                body = exc.read().decode("utf-8", errors="ignore")[:300]
                raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"API call failed after retries: {last_err}")


# ---------------------------------------------------------------------------
# Per-track inference handlers
# ---------------------------------------------------------------------------


def infer_track1_sample(
    sample: OfflineSample,
    video: VideoMeta,
    bench_dir: Path,
    args: argparse.Namespace,
    api_key: str,
) -> Dict[str, Any]:
    frames = None
    if not args.zero_frame:
        ts = uniform_timestamps(0.0, video.duration_sec, args.t1_frames)
        frames = extract_frames_b64(bench_dir / video.video_path, ts, max_width=args.max_width)

    sys_prompt = (
        "You are a precise video comprehension assistant. Watch the timestamped video frames carefully "
        "and answer the multiple-choice question. Respond ONLY with the single uppercase option letter (e.g., A, B, C, or D)."
        if not args.zero_frame
        else "You are taking a multiple-choice test WITHOUT seeing the video. Guess the single most likely option letter (e.g., A, B, C, or D). Respond ONLY with that single uppercase letter."
    )
    opts_block = "\n".join(sample.options or [])
    user_text = f"Video duration: {video.duration_sec:.1f}s.\nQuestion: {sample.question}\nOptions:\n{opts_block}\nAnswer (single uppercase letter):"

    t0 = time.time()
    raw_out, meta = call_vlm_api(
        args.api_base, api_key, args.model, sys_prompt, user_text, frames=frames, max_tokens=args.max_tokens
    )
    return {
        "sample_id": sample.sample_id,
        "track": "long_video",
        "raw_output": raw_out,
        "latency_sec": round(time.time() - t0, 2),
        "meta": meta,
    }


def infer_track2_sample(
    sample: OfflineSample,
    video: VideoMeta,
    bench_dir: Path,
    args: argparse.Namespace,
    api_key: str,
) -> Dict[str, Any]:
    frames = None
    if not args.zero_frame:
        ts = uniform_timestamps(0.0, video.duration_sec, args.t2_frames)
        frames = extract_frames_b64(bench_dir / video.video_path, ts, max_width=args.max_width)

    if sample.capability == "G1_single_point":
        sys_prompt = (
            "You are a precise video temporal localization assistant. Given timestamped frames, "
            "pinpoint the exact timestamp in seconds where the target event occurs. "
            'Respond ONLY with valid JSON: {"point": 123.4}'
        )
    elif sample.capability == "G3_grounded_qa":
        sys_prompt = (
            "You are a precise video grounding assistant. Answer the multiple-choice question AND "
            "locate the supporting time interval(s) in seconds. "
            'Respond ONLY with valid JSON: {"answer": "A", "spans": [[start_sec, end_sec]]}'
        )
    else:
        sys_prompt = (
            "You are a precise video temporal grounding assistant. Given timestamped frames from a video, "
            "identify all start and end timestamps (in seconds) of the target event. "
            "If the event never occurs, return an empty list. "
            'Respond ONLY with valid JSON: {"spans": [[start_sec, end_sec], ...]}'
        )

    opts_str = ("\nOptions:\n" + "\n".join(sample.options)) if sample.options else ""
    user_text = (
        f"Video duration: {video.duration_sec:.1f}s.\n"
        f"Task: {sample.question}{opts_str}\n"
        "Respond ONLY with JSON."
    )

    t0 = time.time()
    raw_out, meta = call_vlm_api(
        args.api_base, api_key, args.model, sys_prompt, user_text, frames=frames, max_tokens=args.max_tokens
    )
    return {
        "sample_id": sample.sample_id,
        "track": "grounding",
        "raw_output": raw_out,
        "latency_sec": round(time.time() - t0, 2),
        "meta": meta,
    }


def infer_track3_session(
    sess: StreamingSession,
    video: VideoMeta,
    bench_dir: Path,
    args: argparse.Namespace,
    api_key: str,
) -> Dict[str, Any]:
    t0 = time.time()
    if sess.qa_format == "streaming_mcq":
        ev_preds: Dict[str, Any] = {}
        for ev in sess.events:
            if ev.event_type != "online_mcq" or ev.timestamp_sec is None:
                continue
            frames = None
            if not args.zero_frame:
                focus_recent = sess.capability == "S1_realtime_perception"
                ts = causal_streaming_timestamps(ev.timestamp_sec, args.t3_frames, focus_recent=focus_recent)
                frames = extract_frames_b64(bench_dir / video.video_path, ts, max_width=args.max_width)

            sys_prompt = (
                "You are an online real-time video assistant. You can ONLY observe the video up to the current timestamp. "
                "Answer the multiple-choice question accurately. Respond ONLY with the single uppercase option letter."
                if not args.zero_frame
                else "You are taking a multiple-choice test WITHOUT seeing the video. Guess the single most likely uppercase option letter ONLY."
            )
            opts_block = "\n".join(ev.options or [])
            user_text = (
                f"Current video stream timestamp: t={ev.timestamp_sec:.1f}s.\n"
                f"Question: {ev.question}\nOptions:\n{opts_block}\nAnswer (single uppercase letter):"
            )
            raw_out, _ = call_vlm_api(
                args.api_base, api_key, args.model, sys_prompt, user_text, frames=frames, max_tokens=args.max_tokens
            )
            ev_preds[ev.event_id] = {"raw_output": raw_out}

        return {
            "sample_id": sess.sample_id,
            "track": "streaming",
            "event_predictions": ev_preds,
            "latency_sec": round(time.time() - t0, 2),
        }

    # S3 Proactive Triggering: step-by-step causal online simulation
    if args.zero_frame:
        return {"sample_id": sess.sample_id, "track": "streaming", "triggers": [], "latency_sec": 0.0}

    prompt_ev = next((e for e in sess.events if e.event_type == "user_prompt"), None)
    prompt_t = float(prompt_ev.timestamp_sec or 0.0) if prompt_ev else 0.0
    standing_instr = str(prompt_ev.content or "") if prompt_ev else ""

    clip_end = sess.stream_config.clip_end_sec
    step = max(5.0, float(args.proactive_step_sec))
    check_times: List[float] = []
    cur = prompt_t + step
    while cur <= clip_end:
        check_times.append(round(cur, 2))
        cur += step
    if not check_times or clip_end - check_times[-1] >= 3.0:
        check_times.append(round(clip_end, 2))

    # Pre-extract 1 frame per check_time in one fast AVFoundation/ffmpeg pass!
    all_frames = extract_frames_b64(bench_dir / video.video_path, check_times, max_width=args.max_width)
    sys_prompt = (
        "You are a proactive real-time streaming video assistant monitoring a live video feed. "
        "At the latest timestamp, decide whether a NEW target event/step requested by the user is happening RIGHT NOW "
        "and has not already been reported. If NO new trigger is happening right now, respond ONLY with: SILENT\n"
        "If YES, respond with ONE brief sentence describing the event/step happening right now."
    )

    triggers: List[Dict[str, Any]] = []
    past_alerts: List[str] = []
    for idx, (t_now, _b64) in enumerate(all_frames):
        # Strictly causal window: last 6 sampled frames up to t_now
        win_frames = all_frames[max(0, idx - 5) : idx + 1]
        history_str = (
            "\nPreviously reported alerts:\n" + "\n".join(f"- {a}" for a in past_alerts)
            if past_alerts
            else "\nPreviously reported alerts: None."
        )
        user_text = (
            f"Standing user instruction: {standing_instr}\n"
            f"Current live timestamp: t={t_now:.1f}s.{history_str}\n"
            "Is a NEW target event/step happening right now? Reply SILENT or a brief 1-sentence alert:"
        )
        raw_out, _ = call_vlm_api(
            args.api_base, api_key, args.model, sys_prompt, user_text, frames=win_frames, max_tokens=args.max_tokens
        )
        cleaned = raw_out.strip()
        if cleaned and not cleaned.upper().startswith("SILENT") and cleaned.upper() != "NONE":
            triggers.append({"timestamp_sec": t_now, "text": cleaned})
            past_alerts.append(f"[t={t_now:.1f}s] {cleaned}")

    return {
        "sample_id": sess.sample_id,
        "track": "streaming",
        "triggers": triggers,
        "proactive_steps_checked": len(all_frames),
        "latency_sec": round(time.time() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible VLM API baseline on OV25 Benchmark.")
    parser.add_argument("--bench-dir", type=str, default="ov25_benchmark_proto")
    parser.add_argument("--api-base", type=str, required=True, help="OpenAI-compatible base URL (e.g., https://api.deepseek.com/v1)")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY", help="Env var name holding API key")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g., deepseek-flash)")
    parser.add_argument("--out", type=str, required=True, help="Output predictions JSONL path")

    parser.add_argument("--tracks", nargs="+", choices=["1", "2", "3"], default=["1", "2", "3"])
    parser.add_argument("--t1-frames", type=int, default=16, help="Frames per Track 1 video")
    parser.add_argument("--t2-frames", type=int, default=20, help="Frames per Track 2 grounding video")
    parser.add_argument("--t3-frames", type=int, default=12, help="Causal frames per Track 3 online MCQ")
    parser.add_argument("--proactive-step-sec", type=float, default=15.0, help="Step interval (sec) for S3 proactive checks")
    parser.add_argument("--max-width", type=int, default=448, help="Max JPEG frame width (px)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens (keep >=4096 for reasoning models)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads")
    parser.add_argument("--zero-frame", action="store_true", help="Run 0-frame blind text-only baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Environment variable `{args.api_key_env}` is not set.")

    bench_dir = Path(args.bench_dir)
    videos = {r["video_id"]: VideoMeta.from_dict(r) for r in read_jsonl(bench_dir / "meta" / "videos.jsonl")}
    t1 = [OfflineSample.from_dict(r) for r in read_jsonl(bench_dir / "annotations" / "track1_video_qa.jsonl")] if "1" in args.tracks else []
    t2 = [OfflineSample.from_dict(r) for r in read_jsonl(bench_dir / "annotations" / "track2_grounding.jsonl")] if "2" in args.tracks else []
    t3 = [StreamingSession.from_dict(r) for r in read_jsonl(bench_dir / "annotations" / "track3_streaming.jsonl")] if "3" in args.tracks else []

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-completed sample_ids for resume
    done_ids = {r["sample_id"] for r in read_jsonl(out_path) if "sample_id" in r}
    jobs: List[Tuple[str, Any]] = []
    for s in t1:
        if s.sample_id not in done_ids:
            jobs.append(("1", s))
    for s in t2:
        if s.sample_id not in done_ids:
            jobs.append(("2", s))
    for sess in t3:
        if sess.sample_id not in done_ids:
            jobs.append(("3", sess))

    mode_str = "0-FRAME BLIND" if args.zero_frame else f"VISUAL (t1={args.t1_frames}f, t2={args.t2_frames}f, t3={args.t3_frames}f)"
    print(f"[START] model={args.model} | mode={mode_str} | pending={len(jobs)} (already_done={len(done_ids)}) | workers={args.workers}")
    if not jobs:
        print("[OK] All tasks already completed.")
        return

    # Pre-compile macOS helper once before spawning threads
    if not args.zero_frame and not shutil.which("ffmpeg") and platform.system() == "Darwin":
        _ensure_macos_extractor()

    write_lock = threading.Lock()
    completed = 0
    failed = 0
    t_start = time.time()

    def _run_one(item: Tuple[str, Any]) -> Dict[str, Any]:
        track_code, obj = item
        vid = videos[obj.video_id]
        if track_code == "1":
            return infer_track1_sample(obj, vid, bench_dir, args, api_key)
        if track_code == "2":
            return infer_track2_sample(obj, vid, bench_dir, args, api_key)
        return infer_track3_session(obj, vid, bench_dir, args, api_key)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one, j): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            track_code, obj = futs[fut]
            try:
                rec = fut.result()
                with write_lock:
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed += 1
                    print(
                        f"  [{completed + failed:2d}/{len(jobs)}] T{track_code} {obj.sample_id} "
                        f"({rec.get('latency_sec', 0):.1f}s) -> {str(rec.get('raw_output', rec.get('triggers', rec.get('event_predictions'))))[:70]}"
                    )
            except Exception as exc:
                with write_lock:
                    failed += 1
                    print(f"  [ERR {completed + failed:2d}/{len(jobs)}] T{track_code} {obj.sample_id}: {exc}")

    print(
        f"[DONE] completed={completed}, failed={failed}, elapsed={time.time() - t_start:.1f}s -> {out_path}"
    )


if __name__ == "__main__":
    main()
