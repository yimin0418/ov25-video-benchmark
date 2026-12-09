"""Core evaluation metrics aligned with OV25 Benchmark design spec.

Explicitly tracks Raw Score, Unparsed Rate, and Format-Retry Score (matching OV25's
internal evaluation reporting standard for 4B / 9B / 35B-A3B).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from ..adapters.base import parse_intervals, parse_time_to_sec
from ..qc.blind_filter import extract_option_letter
from ..schema import OfflineSample, StreamingSession

_NEG_KEYWORDS = ("none", "not found", "no event", "does not appear", "未出现", "没有发生", "无")
_SPAN_TEXT_RE = re.compile(
    r"(\d+(?::\d{1,2}){1,2}|\d+(?:\.\d+)?)\s*(?:s|sec|秒)?\s*(?:-|~|to|到|至|,)\s*(\d+(?::\d{1,2}){1,2}|\d+(?:\.\d+)?)\s*(?:s|sec|秒)?",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


# ---------------------------------------------------------------------------
# Basic geometry & parsing utilities
# ---------------------------------------------------------------------------


def temporal_iou(span_a: List[float], span_b: List[float]) -> float:
    """Compute 1D temporal Intersection-over-Union in [0.0, 1.0]."""
    s1, e1 = min(span_a[0], span_a[1]), max(span_a[0], span_a[1])
    s2, e2 = min(span_b[0], span_b[1]), max(span_b[0], span_b[1])
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    if union <= 0.0:
        return 0.0
    return inter / union


def multi_span_matching_f1(
    pred_spans: List[List[float]],
    gt_spans: List[List[float]],
    iou_thresh: float = 0.5,
) -> Tuple[float, float, float]:
    """One-to-one bipartite matching Precision, Recall, F1 at a given tIoU threshold.

    Uses exact bitmask DP when len(gt_spans) <= 12 (optimal), greedy descending tIoU fallback otherwise.
    """
    n_pred = len(pred_spans)
    n_gt = len(gt_spans)
    if n_pred == 0 and n_gt == 0:
        return 1.0, 1.0, 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0, 0.0, 0.0

    # Build valid edge matrix
    adj: List[List[int]] = []
    for p in pred_spans:
        edges = [j for j, g in enumerate(gt_spans) if temporal_iou(p, g) >= iou_thresh]
        adj.append(edges)

    if n_gt <= 12:
        # Exact maximum bipartite matching via DP over GT bitmask
        dp = {0: 0}
        for i in range(n_pred):
            next_dp = dict(dp)
            for mask, cnt in dp.items():
                for j in adj[i]:
                    if not (mask & (1 << j)):
                        new_mask = mask | (1 << j)
                        if cnt + 1 > next_dp.get(new_mask, -1):
                            next_dp[new_mask] = cnt + 1
            dp = next_dp
        tp = max(dp.values())
    else:
        pairs = []
        for i, p in enumerate(pred_spans):
            for j, g in enumerate(gt_spans):
                score = temporal_iou(p, g)
                if score >= iou_thresh:
                    pairs.append((score, i, j))
        pairs.sort(reverse=True)
        used_p, used_g = set(), set()
        tp = 0
        for _, i, j in pairs:
            if i not in used_p and j not in used_g:
                used_p.add(i)
                used_g.add(j)
                tp += 1

    prec = tp / n_pred
    rec = tp / n_gt
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _try_parse_json_obj(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    # Strip markdown code fence if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fence.group(1) if fence else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def parse_mcq_prediction(pred_entry: Dict[str, Any], num_options: int, use_retry: bool = False) -> Optional[str]:
    """Parse canonical MCQ answer letter from structured or raw text prediction."""
    if use_retry and pred_entry.get("retry_answer") is not None:
        return extract_option_letter(str(pred_entry["retry_answer"]), num_options=num_options)
    if use_retry and pred_entry.get("retry_raw_output") is not None:
        raw = pred_entry["retry_raw_output"]
    else:
        if pred_entry.get("answer") is not None:
            return extract_option_letter(str(pred_entry["answer"]), num_options=num_options)
        raw = pred_entry.get("raw_output")

    obj = _try_parse_json_obj(raw)
    if obj and obj.get("answer") is not None:
        return extract_option_letter(str(obj["answer"]), num_options=num_options)
    if isinstance(raw, str):
        return extract_option_letter(raw, num_options=num_options)
    return None


def parse_count_prediction(pred_entry: Dict[str, Any], use_retry: bool = False) -> Optional[int]:
    """Parse integer count from structured or raw prediction."""
    val = (
        pred_entry.get("retry_answer")
        if (use_retry and pred_entry.get("retry_answer") is not None)
        else pred_entry.get("answer")
    )
    if val is None:
        raw = pred_entry.get("retry_raw_output") if use_retry else pred_entry.get("raw_output")
        obj = _try_parse_json_obj(raw)
        val = obj.get("answer") if obj else raw
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(round(float(val)))
    m = _NUM_RE.search(str(val))
    return int(round(float(m.group(0)))) if m else None


def parse_grounding_prediction(
    pred_entry: Dict[str, Any],
    use_retry: bool = False,
) -> Tuple[bool, List[List[float]], Optional[float], bool]:
    """Parse temporal grounding output.

    Returns:
      (parsed_ok, spans, point_timestamp, declared_negative)
    """
    if use_retry and pred_entry.get("retry_spans") is not None:
        spans = parse_intervals(pred_entry["retry_spans"])
        is_neg = bool(pred_entry.get("retry_is_negative", len(spans) == 0))
        return True, spans, None, is_neg

    if not use_retry:
        if "spans" in pred_entry or "clue_intervals" in pred_entry:
            raw_spans = pred_entry.get("spans", pred_entry.get("clue_intervals"))
            spans = parse_intervals(raw_spans)
            pt = parse_time_to_sec(pred_entry.get("point_timestamp"))
            is_neg = bool(pred_entry.get("is_negative", len(spans) == 0 and pt is None))
            return True, spans, pt, is_neg
        if "point_timestamp" in pred_entry and pred_entry["point_timestamp"] is not None:
            pt = parse_time_to_sec(pred_entry["point_timestamp"])
            return (pt is not None), [], pt, False

    raw = pred_entry.get("retry_raw_output") if use_retry else pred_entry.get("raw_output")
    if raw is None:
        return False, [], None, False

    obj = _try_parse_json_obj(raw)
    if obj is not None:
        if obj.get("found") is False or obj.get("is_negative") is True:
            return True, [], None, True
        for key in ("spans", "clue_intervals", "evidence_spans", "evidence", "timestamps"):
            if key in obj:
                spans = parse_intervals(obj[key])
                return True, spans, None, len(spans) == 0
        if "point" in obj or "point_timestamp" in obj:
            pt = parse_time_to_sec(obj.get("point", obj.get("point_timestamp")))
            return (pt is not None), [], pt, False

    if isinstance(raw, str):
        text_lower = raw.strip().lower()
        if any(tok in text_lower for tok in _NEG_KEYWORDS) or text_lower == "[]":
            return True, [], None, True
        matches = _SPAN_TEXT_RE.findall(raw)
        if matches:
            spans = []
            for a_str, b_str in matches:
                a = parse_time_to_sec(a_str)
                b = parse_time_to_sec(b_str)
                if a is not None and b is not None:
                    spans.append([min(a, b), max(a, b)])
            if spans:
                return True, spans, None, False
        # Fallback: single timestamp number for point localization
        m = _NUM_RE.search(raw)
        if m:
            return True, [], float(m.group(0)), False

    return False, [], None, False


# ---------------------------------------------------------------------------
# Track 1 Evaluator
# ---------------------------------------------------------------------------


def _clue_span_bucket(spans: List[List[float]]) -> Optional[str]:
    if not spans:
        return None
    width = max(e for _, e in spans) - min(s for s, _ in spans)
    if width < 60.0:
        return "<1m"
    if width <= 240.0:
        return "1_4m"
    return ">4m"


def evaluate_track1(
    samples: List[OfflineSample],
    preds_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Track 1 (Long/Medium-Long Video QA) with Raw / Unparsed / Retry split."""
    total = len(samples)
    if total == 0:
        return {"count": 0}

    raw_correct = 0
    retry_correct = 0
    unparsed = 0
    cap_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "raw_correct": 0, "retry_correct": 0})
    span_bucket_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "raw_correct": 0})
    count_exact = 0
    count_within_1 = 0
    count_total = 0

    for sample in samples:
        pred = preds_by_id.get(sample.sample_id, {})
        cap = sample.capability
        cap_stats[cap]["total"] += 1

        bucket = _clue_span_bucket(sample.ground_truth.clue_intervals)
        if bucket:
            span_bucket_stats[bucket]["total"] += 1

        if sample.qa_format == "exact_count":
            count_total += 1
            gt_num = int(round(float(sample.ground_truth.answer or 0)))
            p_raw = parse_count_prediction(pred, use_retry=False)
            p_retry = parse_count_prediction(pred, use_retry=True) if p_raw is None else p_raw
            if p_raw is None:
                unparsed += 1
            is_raw_ok = p_raw is not None and p_raw == gt_num
            is_retry_ok = p_retry is not None and p_retry == gt_num
            if is_raw_ok:
                count_exact += 1
            if p_raw is not None and abs(p_raw - gt_num) <= 1:
                count_within_1 += 1
        else:
            n_opts = len(sample.options or []) or 4
            gt_letter = (sample.ground_truth.answer or "").upper()
            p_raw = parse_mcq_prediction(pred, num_options=n_opts, use_retry=False)
            p_retry = parse_mcq_prediction(pred, num_options=n_opts, use_retry=True) if p_raw is None else p_raw
            if p_raw is None:
                unparsed += 1
            is_raw_ok = p_raw == gt_letter
            is_retry_ok = p_retry == gt_letter

        if is_raw_ok:
            raw_correct += 1
            cap_stats[cap]["raw_correct"] += 1
            if bucket:
                span_bucket_stats[bucket]["raw_correct"] += 1
        if is_retry_ok:
            retry_correct += 1
            cap_stats[cap]["retry_correct"] += 1

    res: Dict[str, Any] = {
        "count": total,
        "raw_acc": round(100.0 * raw_correct / total, 2),
        "retry_acc": round(100.0 * retry_correct / total, 2),
        "unparsed_count": unparsed,
        "unparsed_rate": round(100.0 * unparsed / total, 2),
        "by_capability": {
            cap: {
                "count": st["total"],
                "raw_acc": round(100.0 * st["raw_correct"] / st["total"], 2),
                "retry_acc": round(100.0 * st["retry_correct"] / st["total"], 2),
            }
            for cap, st in sorted(cap_stats.items())
        },
    }
    if count_total > 0:
        res["counting_detail"] = {
            "count": count_total,
            "exact_match": round(100.0 * count_exact / count_total, 2),
            "within_1_acc": round(100.0 * count_within_1 / count_total, 2),
        }
    if span_bucket_stats:
        res["by_clue_span_width"] = {
            b: {
                "count": st["total"],
                "raw_acc": round(100.0 * st["raw_correct"] / st["total"], 2),
            }
            for b, st in sorted(span_bucket_stats.items())
        }
    return res


# ---------------------------------------------------------------------------
# Track 2 Evaluator
# ---------------------------------------------------------------------------


def evaluate_track2(
    samples: List[OfflineSample],
    preds_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Track 2: Single-Span, Point, Multi-Span, Grounded QA, Negative Abstention."""
    total = len(samples)
    if total == 0:
        return {"count": 0}

    unparsed = 0
    single_ious: List[float] = []
    point_errors: List[float] = []
    point_hits_2s = 0
    point_hits_5s = 0
    multi_f1s: List[float] = []
    multi_precs: List[float] = []
    multi_recs: List[float] = []

    gqa_total = 0
    gqa_qa_ok = 0
    gqa_ev_ok = 0
    gqa_joint_ok = 0

    neg_total = 0
    neg_correct = 0

    for sample in samples:
        pred = preds_by_id.get(sample.sample_id, {})
        parsed_ok, p_spans, p_point, p_neg = parse_grounding_prediction(pred, use_retry=False)
        if not parsed_ok:
            unparsed += 1

        cap = sample.capability
        gt = sample.ground_truth

        if cap == "G4_negative_abstention" or gt.is_negative:
            neg_total += 1
            if parsed_ok and (p_neg or (len(p_spans) == 0 and p_point is None)):
                neg_correct += 1

        elif cap == "G1_single_point" or (gt.point_timestamp is not None and not gt.clue_intervals):
            gt_pt = float(gt.point_timestamp or 0.0)
            pred_pt = p_point
            if pred_pt is None and p_spans:
                pred_pt = 0.5 * (p_spans[0][0] + p_spans[0][1])
            if pred_pt is not None:
                err = abs(pred_pt - gt_pt)
                point_errors.append(err)
                if err <= 2.0:
                    point_hits_2s += 1
                if err <= 5.0:
                    point_hits_5s += 1
            else:
                point_errors.append(999.0)

        elif cap == "G2_multi_span" or len(gt.clue_intervals) > 1:
            prec, rec, f1 = multi_span_matching_f1(p_spans, gt.clue_intervals, iou_thresh=0.5)
            multi_precs.append(prec)
            multi_recs.append(rec)
            multi_f1s.append(f1)

        elif cap == "G3_grounded_qa":
            gqa_total += 1
            n_opts = len(sample.options or []) or 4
            gt_letter = (gt.answer or "").upper()
            p_ans = parse_mcq_prediction(pred, num_options=n_opts, use_retry=False)
            qa_ok = p_ans == gt_letter
            ev_iou = 0.0
            if p_spans and gt.clue_intervals:
                ev_iou = max(temporal_iou(ps, gs) for ps in p_spans for gs in gt.clue_intervals)
            ev_ok = ev_iou >= 0.5
            if qa_ok:
                gqa_qa_ok += 1
            if ev_ok:
                gqa_ev_ok += 1
            if qa_ok and ev_ok:
                gqa_joint_ok += 1

        else:
            # G1_single_span
            if p_spans and gt.clue_intervals:
                best_iou = max(temporal_iou(p_spans[0], g) for g in gt.clue_intervals)
            else:
                best_iou = 0.0
            single_ious.append(best_iou)

    result: Dict[str, Any] = {
        "count": total,
        "unparsed_count": unparsed,
        "unparsed_rate": round(100.0 * unparsed / total, 2),
    }

    if single_ious:
        n = len(single_ious)
        result["G1_single_span"] = {
            "count": n,
            "mIoU": round(100.0 * sum(single_ious) / n, 2),
            "R1@0.3": round(100.0 * sum(1 for x in single_ious if x >= 0.3) / n, 2),
            "R1@0.5": round(100.0 * sum(1 for x in single_ious if x >= 0.5) / n, 2),
            "R1@0.7": round(100.0 * sum(1 for x in single_ious if x >= 0.7) / n, 2),
        }

    if point_errors:
        n = len(point_errors)
        finite = [e for e in point_errors if e < 999.0]
        result["G1_single_point"] = {
            "count": n,
            "Point_Acc@2s": round(100.0 * point_hits_2s / n, 2),
            "Point_Acc@5s": round(100.0 * point_hits_5s / n, 2),
            "MAE_sec": round(sum(finite) / len(finite), 2) if finite else None,
        }

    if multi_f1s:
        n = len(multi_f1s)
        result["G2_multi_span"] = {
            "count": n,
            "Precision@0.5": round(100.0 * sum(multi_precs) / n, 2),
            "Recall@0.5": round(100.0 * sum(multi_recs) / n, 2),
            "Multi_F1@0.5": round(100.0 * sum(multi_f1s) / n, 2),
        }

    if gqa_total:
        qa_acc = round(100.0 * gqa_qa_ok / gqa_total, 2)
        ev_r = round(100.0 * gqa_ev_ok / gqa_total, 2)
        joint = round(100.0 * gqa_joint_ok / gqa_total, 2)
        result["G3_grounded_qa"] = {
            "count": gqa_total,
            "QA_Acc": qa_acc,
            "Evidence_R@0.5": ev_r,
            "Joint_Grounded_Acc@0.5": joint,
            "Blind_Evidence_Gap": round(qa_acc - joint, 2),
        }

    if neg_total:
        abst = round(100.0 * neg_correct / neg_total, 2)
        result["G4_negative_abstention"] = {
            "count": neg_total,
            "Abstention_Acc": abst,
            "False_Grounding_Rate": round(100.0 - abst, 2),
        }

    return result


# ---------------------------------------------------------------------------
# Track 3 Evaluator (Online Streaming)
# ---------------------------------------------------------------------------


def evaluate_track3(
    sessions: List[StreamingSession],
    preds_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Track 3: Real-Time MCQ, Backward MCQ (lag buckets), Proactive Triggering."""
    total_sessions = len(sessions)
    if total_sessions == 0:
        return {"sessions": 0}

    rt_total = 0
    rt_correct = 0
    rt_unparsed = 0

    back_total = 0
    back_correct = 0
    back_unparsed = 0
    back_lag_buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    # Proactive metrics
    pro_tp = 0
    pro_fp = 0
    pro_fn = 0
    pro_redundant = 0
    pro_delays: List[float] = []
    neg_stream_total = 0
    neg_stream_silent = 0

    for sess in sessions:
        pred = preds_by_id.get(sess.sample_id, {})

        if sess.qa_format == "streaming_mcq":
            ev_preds = pred.get("event_predictions", {})
            for ev in sess.events:
                if ev.event_type != "online_mcq":
                    continue
                ep = ev_preds.get(ev.event_id, pred)
                n_opts = len(ev.options or []) or 4
                p_letter = parse_mcq_prediction(ep, num_options=n_opts, use_retry=False)
                is_ok = p_letter == (ev.answer or "").upper()

                if sess.capability == "S2_backward_memory":
                    back_total += 1
                    if p_letter is None:
                        back_unparsed += 1
                    if is_ok:
                        back_correct += 1
                    if ev.referenced_history_spans and ev.timestamp_sec is not None:
                        hist_end = max(e for _, e in ev.referenced_history_spans)
                        lag = max(0.0, ev.timestamp_sec - hist_end)
                        b_key = "<1m" if lag < 60.0 else ("1_3m" if lag <= 180.0 else ">3m")
                        back_lag_buckets[b_key]["total"] += 1
                        if is_ok:
                            back_lag_buckets[b_key]["correct"] += 1
                else:
                    rt_total += 1
                    if p_letter is None:
                        rt_unparsed += 1
                    if is_ok:
                        rt_correct += 1

        elif sess.qa_format == "streaming_proactive":
            # Predicted triggers format: [{"timestamp_sec": 266.0, "text": "..."}, ...]
            pred_triggers = list(pred.get("triggers", []))
            pred_triggers.sort(key=lambda x: float(x.get("timestamp_sec", 0.0)))

            is_neg_stream = any(ev.event_type == "proactive_abstention" for ev in sess.events)
            if is_neg_stream:
                neg_stream_total += 1
                if len(pred_triggers) == 0:
                    neg_stream_silent += 1
                else:
                    pro_fp += len(pred_triggers)
                continue

            gt_triggers = [ev for ev in sess.events if ev.event_type == "proactive_trigger"]
            matched_gt = set()
            for pt in pred_triggers:
                t_pred = parse_time_to_sec(pt.get("timestamp_sec"))
                if t_pred is None:
                    continue
                p_text = str(pt.get("text", "")).lower()
                hit_idx = None
                for j, gt_ev in enumerate(gt_triggers):
                    if gt_ev.t_earliest is None or gt_ev.t_latest is None:
                        continue
                    if gt_ev.t_earliest <= t_pred <= gt_ev.t_latest:
                        # Optional keyword sanity check if expected_keywords provided
                        if gt_ev.expected_keywords and not any(
                            kw.lower() in p_text for kw in gt_ev.expected_keywords
                        ):
                            continue
                        hit_idx = j
                        break

                if hit_idx is None:
                    pro_fp += 1
                elif hit_idx in matched_gt:
                    pro_redundant += 1
                    pro_fp += 1
                else:
                    matched_gt.add(hit_idx)
                    pro_tp += 1
                    t_early = float(gt_triggers[hit_idx].t_earliest or t_pred)
                    pro_delays.append(max(0.0, t_pred - t_early))

            pro_fn += len(gt_triggers) - len(matched_gt)

    res: Dict[str, Any] = {"sessions": total_sessions}
    if rt_total:
        res["S1_realtime_perception"] = {
            "count": rt_total,
            "RealTime_Acc": round(100.0 * rt_correct / rt_total, 2),
            "unparsed_rate": round(100.0 * rt_unparsed / rt_total, 2),
        }
    if back_total:
        back_res: Dict[str, Any] = {
            "count": back_total,
            "Backward_Acc": round(100.0 * back_correct / back_total, 2),
            "unparsed_rate": round(100.0 * back_unparsed / back_total, 2),
        }
        if back_lag_buckets:
            back_res["by_lookback_lag"] = {
                k: {
                    "count": v["total"],
                    "acc": round(100.0 * v["correct"] / v["total"], 2),
                }
                for k, v in sorted(back_lag_buckets.items())
            }
        res["S2_backward_memory"] = back_res

    if (pro_tp + pro_fp + pro_fn) > 0 or neg_stream_total > 0:
        prec = pro_tp / (pro_tp + pro_fp) if (pro_tp + pro_fp) > 0 else 0.0
        rec = pro_tp / (pro_tp + pro_fn) if (pro_tp + pro_fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        pro_res: Dict[str, Any] = {
            "TP": pro_tp,
            "FP": pro_fp,
            "FN": pro_fn,
            "Event_Precision": round(100.0 * prec, 2),
            "Event_Recall": round(100.0 * rec, 2),
            "Event_F1": round(100.0 * f1, 2),
            "Mean_Trigger_Delay_sec": round(sum(pro_delays) / len(pro_delays), 2) if pro_delays else None,
            "Redundant_Triggers": pro_redundant,
        }
        if neg_stream_total > 0:
            pro_res["Negative_Streams"] = neg_stream_total
            pro_res["Silence_Specificity"] = round(100.0 * neg_stream_silent / neg_stream_total, 2)
        res["S3_proactive_trigger"] = pro_res

    return res


def evaluate_all(
    track1: List[OfflineSample],
    track2: List[OfflineSample],
    track3: List[StreamingSession],
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run all three track evaluators on a unified list of prediction dicts."""
    preds_by_id = {str(p["sample_id"]): p for p in predictions if "sample_id" in p}
    return {
        "track1_long_video": evaluate_track1(track1, preds_by_id),
        "track2_grounding": evaluate_track2(track2, preds_by_id),
        "track3_streaming": evaluate_track3(track3, preds_by_id),
    }
