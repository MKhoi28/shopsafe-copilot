"""Validate and publish quantized ShopSafe ONNX release bundle to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

REQUIRED_FILES: tuple[str, ...] = (
    "seeding_detector.onnx",
    "scam_detector.onnx",
    "tokenizer_config.json",
    "seeding_metrics.json",
    "scam_metrics.json",
    "benchmark.json",
)


def validate_release_bundle(release_dir: Path) -> list[Path]:
    """Verify every required ONNX, tokenizer, and benchmark file exists."""
    release_dir = Path(release_dir)
    missing = [rel for rel in REQUIRED_FILES if not (release_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required release artifacts in {release_dir}: {', '.join(missing)}"
        )
    return sorted(p for p in release_dir.rglob("*") if p.is_file())


def upload_release_bundle(
    release_dir: Path,
    repo_id: str,
    token: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload validated release folder to a public Hugging Face Hub model repo."""
    release_dir = Path(release_dir)
    files = validate_release_bundle(release_dir)
    manifest = {
        "repo_id": repo_id,
        "dry_run": dry_run,
        "files": [str(f.relative_to(release_dir)).replace("\\", "/") for f in files],
    }
    if dry_run:
        return manifest

    hf_token = token or os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN environment variable (or --token) is required for upload."
        )

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(release_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload ShopSafe Copilot XLM-RoBERTa ONNX INT8 models & metrics",
    )
    return manifest


def main() -> None:
    """CLI entry point for validating and uploading a release bundle to HF Hub."""
    parser = argparse.ArgumentParser(description="Upload ONNX models to HF Hub.")
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--token", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = upload_release_bundle(
        release_dir=args.release_dir,
        repo_id=args.repo_id,
        token=args.token,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
