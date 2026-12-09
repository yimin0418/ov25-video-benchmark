#!/usr/bin/env python3
"""Download real annotation JSONs for prototype open-source benchmarks.

Uses pure Python stdlib urllib (zero third-party dependencies required for metadata).
Only downloads lightweight JSON annotations (~7-10 MB total), NOT raw video tarballs.

Note: Gated HuggingFace repos (e.g., LongVideoBench, MLVU, CG-Bench) require:
  1) Clicking "Agree" on the dataset page on HuggingFace (instant auto-approval), and
  2) Exporting `HF_TOKEN=hf_xxx` before running this script.
"""

from __future__ import annotations

import argparse
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

PROTOTYPE_SOURCES = {
    "longvideobench": {
        "url": "https://huggingface.co/datasets/longvideobench/LongVideoBench/resolve/main/lvb_val.json",
        "local_rel": "longvideobench/lvb_val.json",
        "gated": True,
        "page": "https://huggingface.co/datasets/longvideobench/LongVideoBench",
        "notes": "LongVideoBench val annotations (~1.3 MB, gated: auto).",
    },
    "et_bench": {
        "url": "https://huggingface.co/datasets/PolyU-ChenLab/ETBench/resolve/main/annotations/etbench_txt_v1.0.json",
        "local_rel": "et_bench/etbench_txt_v1.0.json",
        "gated": False,
        "page": "https://huggingface.co/datasets/PolyU-ChenLab/ETBench",
        "notes": "E.T. Bench v1.0 text-timestamp annotations (~4.9 MB, open).",
    },
    "ovo_bench": {
        "url": "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/main/data/ovo_bench_new.json",
        "local_rel": "ovo_bench/ovo_bench_new.json",
        "gated": False,
        "page": "https://github.com/JoeLeelyf/OVO-Bench",
        "notes": "OVO-Bench online/streaming annotations (~0.9 MB, open on GitHub).",
    },
    "timelens_bench": {
        "url": "https://huggingface.co/datasets/TencentARC/TimeLens-Bench/resolve/main/activitynet-timelens.json",
        "local_rel": "timelens_bench/activitynet-timelens.json",
        "gated": False,
        "page": "https://huggingface.co/datasets/TencentARC/TimeLens-Bench",
        "notes": "TimeLens-Bench ActivityNet refined grounding JSON (open).",
    },
    "proactive_video_qa": {
        "url": "https://huggingface.co/datasets/wangyueqian/ProactiveVideoQA/resolve/main/EGO/anno.json",
        "local_rel": "proactive_video_qa/ego_anno.json",
        "gated": False,
        "page": "https://huggingface.co/datasets/wangyueqian/ProactiveVideoQA",
        "notes": "ProactiveVideoQA Egocentric subset annotations (open).",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch prototype benchmark annotation JSONs.")
    parser.add_argument("--out-dir", type=str, default="raw_sources", help="Local directory to store downloaded JSONs")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(PROTOTYPE_SOURCES.keys()),
        default=["longvideobench", "et_bench", "ovo_bench"],
        help="Subset of sources to download",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if local file already exists")
    parser.add_argument("--dry-run", action="store_true", help="Print curl commands without downloading")
    return parser.parse_args()


def _download_file(url: str, dest: Path, hf_token: Optional[str]) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "ov25-bench/0.1"}
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    size = 0
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
            size += len(chunk)
    tmp.replace(dest)
    return size


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if args.dry_run:
        print("# Dry-run download targets:\n")
        for key in args.sources:
            spec = PROTOTYPE_SOURCES[key]
            print(f"# {key}: {spec['notes']}")
            auth_flag = ' -H "Authorization: Bearer $HF_TOKEN"' if spec["gated"] else ""
            print(f"curl -L{auth_flag} '{spec['url']}' -o '{out_root / spec['local_rel']}' --create-dirs\n")
        return

    for key in args.sources:
        spec = PROTOTYPE_SOURCES[key]
        dest = out_root / spec["local_rel"]
        if dest.exists() and not args.force:
            print(f"[SKIP] {key}: already exists at {dest} ({dest.stat().st_size:,} bytes)")
            continue
        print(f"[GET]  {key}: {spec['url']}")
        try:
            nbytes = _download_file(spec["url"], dest, hf_token=hf_token)
            print(f"  [OK] Saved {dest} ({nbytes / (1024 * 1024):.2f} MB)")
        except urllib.error.HTTPError as err:
            if err.code in (401, 403) and spec["gated"]:
                print(
                    f"  [SKIP: GATED] {key} requires HF access token.\n"
                    f"    1) Visit {spec['page']} and click 'Agree' (auto-approved)\n"
                    f"    2) Re-run with: HF_TOKEN=hf_xxx python3 scripts/download_prototype_sources.py --sources {key}"
                )
            else:
                raise


if __name__ == "__main__":
    main()
