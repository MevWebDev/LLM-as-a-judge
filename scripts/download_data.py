#!/usr/bin/env python3
"""Download pinned RewardBench 2 datasets required to reproduce the analysis.

Fetches exact revisions from HuggingFace:
  - allenai/reward-bench-2 @ 7ff08853b0d5686e79b13fda8677024f566a104a
  - allenai/reward-bench-2-results @ b19c7033e964187d12e74a43a07f2d727a3d37e5

Optionally verifies SHA-256 checksums against results/data_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MANIFEST = ROOT / "results" / "data_manifest.json"

BASE_REPO = "allenai/reward-bench-2"
BASE_REV = "7ff08853b0d5686e79b13fda8677024f566a104a"

RESULTS_REPO = "allenai/reward-bench-2-results"
RESULTS_REV = "b19c7033e964187d12e74a43a07f2d727a3d37e5"

MODELS = [
    # 14 Generative LLM Judges
    "anthropic/claude-opus-4-20250514",
    "anthropic/claude-sonnet-4-20250514",
    "anthropic/claude-3-7-sonnet-20250219",
    "anthropic/claude-3-5-sonnet-20240620",
    "anthropic/claude-3-opus-20240229",
    "anthropic/claude-3-haiku-20240307",
    "openai/gpt-4.1-2025-04-14",
    "openai/gpt-4.1-mini-2025-04-14",
    "openai/gpt-4.1-nano-2025-04-14",
    "openai/gpt-4o-2024-08-06",
    "openai/gpt-4o-mini-2024-07-18",
    "google/gemini-2.5-pro-preview-05-06",
    "google/gemini-2.5-flash-preview-04-17",
    "google/gemini-1.5-flash-8b",
    # 9 Scalar Reward Models (reference)
    "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
    "Skywork/Skywork-Reward-V2-Qwen3-8B",
    "infly/INF-ORM-Llama3.1-70B",
    "allenai/Llama-3.1-70B-Instruct-RM-RB2",
    "Skywork/Skywork-Reward-V2-Qwen3-4B",
    "Skywork/Skywork-Reward-V2-Llama-3.2-3B",
    "LxzGordon/URM-LLaMa-3.1-8B",
    "Skywork/Skywork-Reward-Llama-3.1-8B",
    "allenai/Llama-3.1-8B-Instruct-RM-RB2",
]


def hf_resolve_url(repo: str, rev: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "rewardbench2-preprint-replication/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def main() -> int:
    print("Downloading RewardBench 2 base dataset...")
    download(
        hf_resolve_url(BASE_REPO, BASE_REV, "data/test-00000-of-00001.parquet"),
        DATA / "rb2_test.parquet",
    )
    download(
        hf_resolve_url(BASE_REPO, BASE_REV, "README.md"),
        DATA / "README_base.md",
    )

    print(f"Downloading per-item scores and summaries for {len(MODELS)} models...")
    for idx, model in enumerate(MODELS, 1):
        print(f"  [{idx:02d}/{len(MODELS)}] {model}")
        download(
            hf_resolve_url(RESULTS_REPO, RESULTS_REV, f"eval-set-scores/{model}.json"),
            DATA / "eval-set-scores" / f"{model}.json",
        )
        download(
            hf_resolve_url(RESULTS_REPO, RESULTS_REV, f"eval-set/{model}.json"),
            DATA / "eval-set" / f"{model}.json",
        )

    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = {entry["path"]: entry["sha256"] for entry in manifest.get("files", [])}
        mismatches = 0
        checked = 0
        for rel, exp_hash in expected.items():
            p = ROOT / rel
            if p.exists():
                checked += 1
                got = sha256_file(p)
                if got != exp_hash:
                    print(f"SHA-256 MISMATCH for {rel}: expected {exp_hash}, got {got}", file=sys.stderr)
                    mismatches += 1
        print(f"Verified {checked} files against results/data_manifest.json ({mismatches} mismatches).")
        if mismatches:
            return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
