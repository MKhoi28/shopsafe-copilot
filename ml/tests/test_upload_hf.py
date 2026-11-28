"""Unit tests for Hugging Face Hub release bundle validation and upload."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ml.export.upload_hf import (
    REQUIRED_FILES,
    main,
    upload_release_bundle,
    validate_release_bundle,
)


def _populate_release_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel in REQUIRED_FILES:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub-artifact-bytes")


def test_validate_release_bundle_raises_when_missing_required_file(tmp_path: Path) -> None:
    _populate_release_dir(tmp_path)
    (tmp_path / "scam_detector.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="scam_detector.onnx"):
        validate_release_bundle(tmp_path)


def test_validate_release_bundle_returns_sorted_files(tmp_path: Path) -> None:
    _populate_release_dir(tmp_path)
    extra = tmp_path / "subdir" / "tokenizer.json"
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text("{}", encoding="utf-8")

    files = validate_release_bundle(tmp_path)
    assert files == sorted(files)
    assert len(files) == len(REQUIRED_FILES) + 1
    assert extra in files


def test_upload_release_bundle_dry_run_returns_manifest(tmp_path: Path) -> None:
    _populate_release_dir(tmp_path)
    result = upload_release_bundle(
        release_dir=tmp_path,
        repo_id="shopsafe-demo/xlmr-onnx",
        dry_run=True,
    )
    assert result["dry_run"] is True
    assert result["repo_id"] == "shopsafe-demo/xlmr-onnx"
    assert len(result["files"]) >= len(REQUIRED_FILES)
    assert all("\\" not in f for f in result["files"])


def test_upload_release_bundle_requires_token_when_not_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _populate_release_dir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        upload_release_bundle(
            release_dir=tmp_path,
            repo_id="shopsafe-demo/xlmr-onnx",
            token=None,
            dry_run=False,
        )


def test_upload_release_bundle_calls_hf_api_with_env_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _populate_release_dir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test_env_token")

    mock_api_instance = MagicMock()
    mock_hf_api_cls = MagicMock(return_value=mock_api_instance)
    monkeypatch.setattr("ml.export.upload_hf.HfApi", mock_hf_api_cls)

    result = upload_release_bundle(
        release_dir=tmp_path,
        repo_id="shopsafe-demo/xlmr-onnx",
        dry_run=False,
    )

    mock_hf_api_cls.assert_called_once_with(token="hf_test_env_token")
    mock_api_instance.create_repo.assert_called_once_with(
        repo_id="shopsafe-demo/xlmr-onnx",
        repo_type="model",
        exist_ok=True,
        private=False,
    )
    mock_api_instance.upload_folder.assert_called_once_with(
        folder_path=str(tmp_path),
        repo_id="shopsafe-demo/xlmr-onnx",
        repo_type="model",
        commit_message="Upload ShopSafe Copilot XLM-RoBERTa ONNX INT8 models & metrics",
    )
    assert result["dry_run"] is False
    assert result["repo_id"] == "shopsafe-demo/xlmr-onnx"


def test_cli_dry_run_outputs_json_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _populate_release_dir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ml.export.upload_hf",
            "--release-dir",
            str(tmp_path),
            "--repo-id",
            "shopsafe-demo/xlmr-onnx",
            "--dry-run",
        ],
    )
    main()
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["dry_run"] is True
    assert payload["repo_id"] == "shopsafe-demo/xlmr-onnx"
    assert set(REQUIRED_FILES).issubset(set(payload["files"]))
