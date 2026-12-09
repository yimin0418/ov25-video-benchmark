#!/usr/bin/env python3
"""Download annotation metadata for the 3 prototype open-source benchmarks from HuggingFace.

Requires optional dependency: pip install huggingface_hub
Run with --dry-run to print exact commands without downloading.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PROTOTYPE_SOURCES = {
    "longvideobench": {
        "repo_id": "longvideobench/LongVideoBench",
        "files": ["lvb_val.json"],
        "notes": "Contains val annotations with duration_group (includes 3-10 min bucket).",
    },
    "et_bench": {
        "repo_id": "PolyU-ChenLab/ETBench",
        "files": ["etbench_txt_v1.0.json"],
        "notes": "Event-level & time-sensitive benchmark annotations (if repo layout differs, check HF files tab).",
    },
    "ovo_bench": {
        "repo_id": "JoeLeelyf/OVO-Bench",
        "files": ["data/ovo_bench_new.json"],
        "notes": "Online/streaming annotations covering Real-Time, Backward, and Forward Active Responding.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch prototype benchmark annotation files from HuggingFace.")
    parser.add_argument("--out-dir", type=str, default="raw_sources", help="Local directory to store downloaded JSONs")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=list(PROTOTYPE_SOURCES.keys()),
        default=list(PROTOTYPE_SOURCES.keys()),
        help="Subset of sources to download",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print huggingface-cli commands without executing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)

    if args.dry_run:
        print("# Dry-run: run these commands after `pip install huggingface_hub`:\n")
        for key in args.sources:
            spec = PROTOTYPE_SOURCES[key]
            target = out_root / key
            print(f"# {key}: {spec['notes']}")
            for fname in spec["files"]:
                print(
                    f"hf download {spec['repo_id']} {fname} --repo-type dataset --local-dir {target}"
                )
            print()
        return

    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependency `huggingface_hub`.\n"
            "Install it with: pip install huggingface_hub\n"
            "Or run with `--dry-run` to inspect download commands."
        ) from exc

    for key in args.sources:
        spec = PROTOTYPE_SOURCES[key]
        target = out_root / key
        target.mkdir(parents=True, exist_ok=True)
        for fname in spec["files"]:
            print(f"[Downloading] {spec['repo_id']} :: {fname} -> {target}")
            try:
                local_path = hf_hub_download(
                    repo_id=spec["repo_id"],
                    filename=fname,
                    repo_type="dataset",
                    local_dir=str(target),
                )
                print(f"  [OK] {local_path}")
            except Exception as err:
                print(f"  [WARN] Failed to fetch {fname} from {spec['repo_id']}: {err}")


if __name__ == "__main__":
    main()
