#!/usr/bin/env python3
"""Selectively extract ONLY matched 3-10 min prototype MP4 videos from remote HF tar archives.

Uses HTTP 206 Range requests on uncompressed HuggingFace tar / split-tar archives:
  - Reads only 512-byte tar headers to inspect filenames & sizes;
  - Skips unwanted videos with zero bandwidth by seeking to the next tar header offset;
  - Downloads ONLY matched MP4 files directly into `<out-dir>/videos/...`.

Zero third-party dependencies (pure Python 3.9+ stdlib).
"""

from __future__ import annotations

import argparse
import http.client
import os
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ov25_bench.adapters import adapt_et_bench, adapt_longvideobench, adapt_ovo_bench
from ov25_bench.qc import load_exclusion_set, run_step1_qc


class _RangeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and "huggingface.co" not in new_req.full_url:
            for k in list(new_req.headers.keys()):
                if k.lower() == "authorization":
                    del new_req.headers[k]
            for k in list(new_req.unredirected_hdrs.keys()):
                if k.lower() == "authorization":
                    del new_req.unredirected_hdrs[k]
        return new_req


_OPENER = urllib.request.build_opener(_RangeRedirectHandler())


def _probe_part_size(url: str, hf_token: Optional[str]) -> Tuple[int, str]:
    """Probe exact byte length and resolved CDN URL for an HF file via 1-byte Range request."""
    headers = {"User-Agent": "ov25-bench/0.1", "Range": "bytes=0-0"}
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with _OPENER.open(req, timeout=30) as resp:
        cr = resp.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"Server did not return Content-Range for {url} (headers={dict(resp.headers)})")
        total_size = int(cr.rsplit("/", 1)[1])
        resolved_url = resp.geturl()
        resp.read()
    return total_size, resolved_url


class RemoteMultiPartTar:
    """Random-access HTTP/1.1 Keep-Alive Range reader over single or split .tar archives."""

    def __init__(self, urls: List[str], hf_token: Optional[str] = None) -> None:
        self.raw_urls = urls
        self.hf_token = hf_token
        self.parts: List[Tuple[int, int, str, str]] = []  # (global_start, global_end, orig_url, resolved_url)
        self._conns: Dict[str, http.client.HTTPSConnection] = {}
        offset = 0
        for u in urls:
            size, resolved = _probe_part_size(u, hf_token)
            self.parts.append((offset, offset + size, u, resolved))
            offset += size
        self.total_size = offset

    def close(self) -> None:
        for conn in self._conns.values():
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()

    def _get_conn(self, netloc: str) -> http.client.HTTPSConnection:
        conn = self._conns.get(netloc)
        if conn is None:
            conn = http.client.HTTPSConnection(netloc, timeout=60)
            self._conns[netloc] = conn
        return conn

    def _reset_conn(self, netloc: str) -> None:
        conn = self._conns.pop(netloc, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _refresh_part(self, part_idx: int) -> None:
        start, end, orig_url, _ = self.parts[part_idx]
        _, resolved = _probe_part_size(orig_url, self.hf_token)
        self.parts[part_idx] = (start, end, orig_url, resolved)

    def _request_slice(self, part_idx: int, local_start: int, local_end_inclusive: int) -> http.client.HTTPResponse:
        for attempt in range(4):
            _, _, _, resolved_url = self.parts[part_idx]
            parsed = urllib.parse.urlsplit(resolved_url)
            path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            headers = {
                "User-Agent": "ov25-bench/0.1",
                "Range": f"bytes={local_start}-{local_end_inclusive}",
                "Connection": "keep-alive",
            }
            if self.hf_token and "huggingface.co" in parsed.netloc:
                headers["Authorization"] = f"Bearer {self.hf_token}"
            try:
                conn = self._get_conn(parsed.netloc)
                conn.request("GET", path_q, headers=headers)
                resp = conn.getresponse()
                if resp.status in (200, 206):
                    return resp
                resp.read()
                self._reset_conn(parsed.netloc)
                self._refresh_part(part_idx)
            except Exception:
                self._reset_conn(parsed.netloc)
                if attempt == 3:
                    raise
                if attempt >= 1:
                    self._refresh_part(part_idx)
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError("Failed to fetch HTTP range slice after retries")

    def read_bytes(self, global_offset: int, length: int) -> bytes:
        """Read exact `length` bytes starting at `global_offset`, transparently crossing split parts."""
        chunks: List[bytes] = []
        remaining = length
        pos = global_offset
        while remaining > 0 and pos < self.total_size:
            part_idx = self._find_part(pos)
            p_start, p_end, _, _ = self.parts[part_idx]
            take = min(remaining, p_end - pos)
            local_start = pos - p_start
            local_end = local_start + take - 1
            resp = self._request_slice(part_idx, local_start, local_end)
            data = resp.read()
            if not data:
                break
            chunks.append(data)
            pos += len(data)
            remaining -= len(data)
        return b"".join(chunks)

    def download_range_to_file(self, global_offset: int, length: int, dest: Path, chunk_size: int = 1024 * 1024) -> None:
        """Stream a file slice from the tar archive directly to `dest` atomically."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        remaining = length
        pos = global_offset
        with tmp.open("wb") as out:
            while remaining > 0 and pos < self.total_size:
                part_idx = self._find_part(pos)
                p_start, p_end, _, _ = self.parts[part_idx]
                take = min(remaining, p_end - pos)
                local_start = pos - p_start
                local_end = local_start + take - 1
                resp = self._request_slice(part_idx, local_start, local_end)
                left = take
                while left > 0:
                    buf = resp.read(min(chunk_size, left))
                    if not buf:
                        break
                    out.write(buf)
                    left -= len(buf)
                    pos += len(buf)
                    remaining -= len(buf)
        if dest.exists():
            dest.unlink()
        tmp.replace(dest)

    def _find_part(self, pos: int) -> int:
        for idx, (s, e, _, _) in enumerate(self.parts):
            if s <= pos < e:
                return idx
        raise IndexError(f"Offset {pos} out of range (total={self.total_size})")


def _parse_pax_headers(raw: bytes) -> Dict[str, str]:
    """Parse POSIX PAX extended header block to recover long path names if present."""
    out: Dict[str, str] = {}
    idx = 0
    n = len(raw)
    while idx < n:
        sp = raw.find(b" ", idx)
        if sp == -1:
            break
        rec_len = int(raw[idx:sp])
        rec = raw[sp + 1 : idx + rec_len].rstrip(b"\n")
        if b"=" in rec:
            k, v = rec.split(b"=", 1)
            out[k.decode("utf-8", errors="ignore")] = v.decode("utf-8", errors="ignore")
        idx += rec_len
    return out


def extract_matching_videos(
    archive_name: str,
    urls: List[str],
    candidate_stems_to_dest: Dict[str, Path],
    target_count: int,
    max_file_mb: float = 150.0,
    max_headers_scan: int = 800,
    hf_token: Optional[str] = None,
) -> List[Path]:
    """Scan tar headers over HTTP Range and extract up to `target_count` matched MP4 videos."""
    # Check already downloaded matches first (resume friendly)
    extracted: List[Path] = []
    extracted_stems: Set[str] = set()
    for stem, dest in candidate_stems_to_dest.items():
        if dest.exists() and dest.stat().st_size > 10_000:
            extracted.append(dest)
            extracted_stems.add(stem)
    if len(extracted) >= target_count:
        print(f"[{archive_name}] Already have {len(extracted)}/{target_count} videos on disk, skipping download.")
        return extracted[:target_count]

    print(
        f"[{archive_name}] Probing archive ({len(urls)} part(s)) | "
        f"candidates={len(candidate_stems_to_dest)} | need={target_count - len(extracted)} more ..."
    )
    reader = RemoteMultiPartTar(urls, hf_token=hf_token)

    offset = 0
    scanned = 0
    zero_blocks = 0
    pending_longname: Optional[str] = None
    pending_pax_path: Optional[str] = None
    max_bytes = int(max_file_mb * 1024 * 1024)

    while offset + 512 <= reader.total_size and len(extracted) < target_count and scanned < max_headers_scan:
        hdr = reader.read_bytes(offset, 512)
        if len(hdr) < 512:
            break
        if hdr == b"\x00" * 512:
            zero_blocks += 1
            offset += 512
            if zero_blocks >= 2:
                break
            continue
        zero_blocks = 0

        try:
            info = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
        except Exception as exc:
            print(f"  [WARN] Tar header parse error at offset {offset}: {exc}")
            break

        data_offset = offset + 512
        padded_size = ((info.size + 511) // 512) * 512
        next_offset = data_offset + padded_size

        # Handle GNU longname ('L') or PAX extended header ('x')
        if info.type == tarfile.GNUTYPE_LONGNAME:
            raw_name = reader.read_bytes(data_offset, info.size)
            pending_longname = raw_name.rstrip(b"\x00").decode("utf-8", errors="ignore")
            offset = next_offset
            continue
        if info.type == tarfile.XHDTYPE:
            raw_pax = reader.read_bytes(data_offset, info.size)
            pax = _parse_pax_headers(raw_pax)
            if "path" in pax:
                pending_pax_path = pax["path"]
            offset = next_offset
            continue

        member_name = pending_pax_path or pending_longname or info.name
        pending_longname = None
        pending_pax_path = None
        scanned += 1

        if info.isfile() and member_name.lower().endswith(".mp4"):
            stem = Path(member_name).stem
            if stem in candidate_stems_to_dest and stem not in extracted_stems:
                if info.size > max_bytes:
                    print(
                        f"  [SKIP-LARGE] {member_name} ({info.size / (1024 * 1024):.1f} MB > {max_file_mb:.0f} MB)"
                    )
                else:
                    dest = candidate_stems_to_dest[stem]
                    t0 = time.time()
                    reader.download_range_to_file(data_offset, info.size, dest)
                    dt = max(0.01, time.time() - t0)
                    mb = info.size / (1024 * 1024)
                    extracted.append(dest)
                    extracted_stems.add(stem)
                    print(
                        f"  [OK {len(extracted):2d}/{target_count}] {dest.name} "
                        f"({mb:.1f} MB in {dt:.1f}s, {mb / dt:.1f} MB/s) [scanned={scanned}]"
                    )

        offset = next_offset

    print(
        f"[{archive_name}] Done: {len(extracted)}/{target_count} videos ready "
        f"(scanned {scanned} headers, byte offset {offset / (1024 ** 3):.2f} GB)."
    )
    reader.close()
    return extracted


def extract_stratified_videos(
    archive_name: str,
    urls: List[str],
    bucket_candidates: Dict[str, Dict[str, Path]],
    bucket_targets: Dict[str, int],
    max_file_mb: float = 150.0,
    max_headers_scan: int = 3000,
    hf_token: Optional[str] = None,
) -> Dict[str, List[Path]]:
    """Single-pass HTTP Range tar scan extracting up to bucket_targets[bucket] MP4s per bucket."""
    extracted: Dict[str, List[Path]] = {b: [] for b in bucket_targets}
    extracted_stems: Set[str] = set()
    stem_to_bucket_dest: Dict[str, Tuple[str, Path]] = {}

    for bucket, cand_map in bucket_candidates.items():
        for stem, dest in cand_map.items():
            if dest.exists() and dest.stat().st_size > 10_000:
                if stem not in extracted_stems:
                    extracted[bucket].append(dest)
                    extracted_stems.add(stem)
            elif stem not in stem_to_bucket_dest:
                stem_to_bucket_dest[stem] = (bucket, dest)

    def _all_done() -> bool:
        return all(len(extracted[b]) >= tgt for b, tgt in bucket_targets.items())

    if _all_done():
        print(f"[{archive_name}] All stratified buckets already satisfied on disk.")
        return extracted

    status_str = ", ".join(f"{b}={len(extracted[b])}/{tgt}" for b, tgt in bucket_targets.items())
    print(f"[{archive_name}] Probing archive ({len(urls)} part(s)) | start: {status_str} ...")
    reader = RemoteMultiPartTar(urls, hf_token=hf_token)

    offset = 0
    scanned = 0
    zero_blocks = 0
    pending_longname: Optional[str] = None
    pending_pax_path: Optional[str] = None
    max_bytes = int(max_file_mb * 1024 * 1024)
    seen_dirs: Set[str] = set()

    try:
        while offset + 512 <= reader.total_size and not _all_done() and scanned < max_headers_scan:
            hdr = reader.read_bytes(offset, 512)
            if len(hdr) < 512:
                break
            if hdr == b"\x00" * 512:
                zero_blocks += 1
                offset += 512
                if zero_blocks >= 2:
                    break
                continue
            zero_blocks = 0

            try:
                info = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
            except Exception as exc:
                print(f"  [WARN] Tar header parse error at offset {offset}: {exc}")
                break

            data_offset = offset + 512
            padded_size = ((info.size + 511) // 512) * 512
            next_offset = data_offset + padded_size

            if info.type == tarfile.GNUTYPE_LONGNAME:
                raw_name = reader.read_bytes(data_offset, info.size)
                pending_longname = raw_name.rstrip(b"\x00").decode("utf-8", errors="ignore")
                offset = next_offset
                continue
            if info.type == tarfile.XHDTYPE:
                raw_pax = reader.read_bytes(data_offset, info.size)
                pax = _parse_pax_headers(raw_pax)
                if "path" in pax:
                    pending_pax_path = pax["path"]
                offset = next_offset
                continue

            member_name = pending_pax_path or pending_longname or info.name
            pending_longname = None
            pending_pax_path = None
            scanned += 1

            parts = [p for p in Path(member_name).parts if p not in (".", "src_videos")]
            if parts and parts[0] not in seen_dirs:
                seen_dirs.add(parts[0])
                print(f"  [DIR] Entering '{parts[0]}' at header #{scanned} ({offset / (1024 ** 3):.2f} GB)")

            if info.isfile() and member_name.lower().endswith(".mp4"):
                stem = Path(member_name).stem
                if stem in stem_to_bucket_dest and stem not in extracted_stems:
                    bucket, dest = stem_to_bucket_dest[stem]
                    if len(extracted[bucket]) < bucket_targets[bucket]:
                        if info.size > max_bytes:
                            print(
                                f"  [SKIP-LARGE:{bucket}] {member_name} ({info.size / (1024 * 1024):.1f} MB > {max_file_mb:.0f} MB)"
                            )
                        else:
                            t0 = time.time()
                            reader.download_range_to_file(data_offset, info.size, dest)
                            dt = max(0.01, time.time() - t0)
                            mb = info.size / (1024 * 1024)
                            extracted[bucket].append(dest)
                            extracted_stems.add(stem)
                            print(
                                f"  [OK {bucket} {len(extracted[bucket])}/{bucket_targets[bucket]}] "
                                f"{dest.name} ({mb:.1f} MB in {dt:.1f}s, {mb / dt:.1f} MB/s) [scanned={scanned}]"
                            )

            offset = next_offset
    finally:
        reader.close()

    done_str = ", ".join(f"{b}={len(extracted[b])}/{tgt}" for b, tgt in bucket_targets.items())
    print(f"[{archive_name}] Done: {done_str} (scanned {scanned} headers, offset {offset / (1024 ** 3):.2f} GB).")
    return extracted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selectively fetch prototype MP4 videos via HTTP Range tar seek.")
    parser.add_argument("--lvb", type=str, default="raw_sources/longvideobench/lvb_val.json")
    parser.add_argument("--etbench", type=str, default="raw_sources/et_bench/etbench_txt_v1.0.json")
    parser.add_argument("--ovo", type=str, default="raw_sources/ovo_bench/ovo_bench_new.json")
    parser.add_argument("--out", type=str, default="ov25_benchmark_proto", help="Prototype directory (videos go under <out>/videos)")
    parser.add_argument("--per-source", type=int, default=15, help="Target videos per source benchmark (default 15)")
    parser.add_argument("--ovo-s1", type=int, default=None, help="OVO-Bench S1 Real-Time video quota")
    parser.add_argument("--ovo-s2", type=int, default=None, help="OVO-Bench S2 Backward Memory video quota")
    parser.add_argument("--ovo-s3", type=int, default=None, help="OVO-Bench S3 Proactive Trigger video quota")
    parser.add_argument("--max-file-mb", type=float, default=150.0, help="Skip oversized single MP4s above this MB limit")
    parser.add_argument("--train-exclude-ids", type=str, default=None, help="Optional OV25 train exclusion IDs")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["longvideobench", "et_bench", "ovo_bench"],
        default=["longvideobench", "et_bench", "ovo_bench"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path(args.out)

    # 1) Build full clean candidate pool via adapters + Step 1 QC (ensures zero dupes & valid 3-10m only)
    v1, s1 = adapt_longvideobench(args.lvb) if "longvideobench" in args.sources and Path(args.lvb).exists() else ([], [])
    v2, s2 = adapt_et_bench(args.etbench) if "et_bench" in args.sources and Path(args.etbench).exists() else ([], [])
    v3, s3 = adapt_ovo_bench(args.ovo) if "ovo_bench" in args.sources and Path(args.ovo).exists() else ([], [])

    qc = run_step1_qc(
        videos=v1 + v2 + v3,
        track1_samples=s1,
        track2_samples=s2,
        track3_sessions=s3,
        train_exclude_ids=load_exclusion_set(args.train_exclude_ids),
    )

    by_src: Dict[str, List] = {"longvideobench": [], "et_bench": [], "ovo_bench": []}
    for v in qc.videos:
        if v.source_benchmark in by_src:
            by_src[v.source_benchmark].append(v)

    total_ready = 0

    # 2) LongVideoBench (videos.tar.part.aa .. ad)
    if "longvideobench" in args.sources and by_src["longvideobench"]:
        if not hf_token:
            print("[WARN] Skipping LongVideoBench videos: HF_TOKEN not set (repo is gated: auto).")
        else:
            cand = {v.source_orig_id: out_dir / v.video_path for v in by_src["longvideobench"]}
            lvb_parts = [
                f"https://huggingface.co/datasets/longvideobench/LongVideoBench/resolve/main/videos.tar.part.a{c}"
                for c in "abcdefgh"
            ]
            got = extract_matching_videos(
                "longvideobench",
                lvb_parts,
                cand,
                target_count=args.per_source,
                max_file_mb=args.max_file_mb,
                max_headers_scan=1200,
                hf_token=hf_token,
            )
            total_ready += len(got)

    # 3) E.T. Bench (mix diverse sub-archives: 10 ego4d_nlq + 3 thumos14 + 2 youtube_highlights)
    if "et_bench" in args.sources and by_src["et_bench"]:
        et_quota = args.per_source
        n_ego = max(1, round(et_quota * 10 / 15))
        n_thum = max(1, round(et_quota * 3 / 15))
        n_ythl = max(0, et_quota - n_ego - n_thum)
        et_plan = [
            ("et_ego4d_nlq", "ego4d_nlq", "https://huggingface.co/datasets/PolyU-ChenLab/ETBench/resolve/main/videos/ego4d_nlq.tar.gz", n_ego),
            ("et_thumos14", "thumos14", "https://huggingface.co/datasets/PolyU-ChenLab/ETBench/resolve/main/videos/thumos14.tar.gz", n_thum),
            ("et_youtube_highlights", "youtube_highlights", "https://huggingface.co/datasets/PolyU-ChenLab/ETBench/resolve/main/videos/youtube_highlights.tar.gz", n_ythl),
        ]
        for tag, dom, url, sub_n in et_plan:
            if sub_n <= 0:
                continue
            cand = {v.source_orig_id: out_dir / v.video_path for v in by_src["et_bench"] if v.domain == dom}
            if not cand:
                continue
            got = extract_matching_videos(
                tag,
                [url],
                cand,
                target_count=sub_n,
                max_file_mb=args.max_file_mb,
                max_headers_scan=600,
            )
            total_ready += len(got)

    # 4) OVO-Bench (src_videos.tar.partaa .. ae), stratified across S1/S2/S3
    if "ovo_bench" in args.sources and by_src["ovo_bench"]:
        ovo_parts = [
            f"https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/resolve/main/src_videos.tar.parta{c}"
            for c in "abcde"
        ]
        # Map each OVO video to its primary capability (prioritize S3 > S2 > S1 for balanced coverage)
        vid_by_id = {v.video_id: v for v in by_src["ovo_bench"]}
        caps_by_vid: Dict[str, Set[str]] = {}
        for sess in qc.track3_sessions:
            if sess.video_id in vid_by_id:
                caps_by_vid.setdefault(sess.video_id, set()).add(sess.capability)

        bucket_cands: Dict[str, Dict[str, Path]] = {
            "S1_realtime": {},
            "S2_backward": {},
            "S3_proactive": {},
        }
        for vid_id, caps in caps_by_vid.items():
            v = vid_by_id[vid_id]
            dest = out_dir / v.video_path
            if "S3_proactive_trigger" in caps:
                bucket_cands["S3_proactive"][v.source_orig_id] = dest
            elif "S2_backward_memory" in caps:
                bucket_cands["S2_backward"][v.source_orig_id] = dest
            else:
                bucket_cands["S1_realtime"][v.source_orig_id] = dest

        s1_q = args.ovo_s1 if args.ovo_s1 is not None else max(1, args.per_source // 3)
        s2_q = args.ovo_s2 if args.ovo_s2 is not None else max(1, args.per_source // 3)
        s3_q = args.ovo_s3 if args.ovo_s3 is not None else max(1, args.per_source - s1_q - s2_q)

        got_map = extract_stratified_videos(
            "ovo_bench",
            ovo_parts,
            bucket_cands,
            bucket_targets={"S1_realtime": s1_q, "S2_backward": s2_q, "S3_proactive": s3_q},
            max_file_mb=args.max_file_mb,
            max_headers_scan=3000,
        )
        total_ready += sum(len(paths) for paths in got_map.values())

    print(f"\n[SUMMARY] Total real prototype MP4 videos ready under {out_dir / 'videos'}: {total_ready}")


if __name__ == "__main__":
    main()
