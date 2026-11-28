from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from ml.export.export_onnx import export_to_onnx_int8
from ml.export.verify_onnx import verify_onnx_parity_and_latency
from ml.src.inference import ScamDetectorONNX, SeedingDetectorONNX
from ml.src.schemas import MAX_REVIEWS_BATCH, SCAM_ID2LABEL, SEEDING_ID2LABEL
from ml.tests.test_train_and_metrics import TinyWhitespaceTokenizer


def test_inference_module_has_zero_torch_imports():
    inference_path = Path(__file__).resolve().parents[1] / "src" / "inference.py"
    source = inference_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported, "inference.py must stay PyTorch-free for CPU deploy"


def test_export_verify_and_cpu_inference_seeding_and_scam(tmp_path: Path):
    tok = TinyWhitespaceTokenizer()

    # 1. Seeding model export + verify + inference
    torch.manual_seed(0)
    seed_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SEEDING_ID2LABEL),
    )
    seed_model = BertForSequenceClassification(seed_cfg).eval()
    seed_ckpt = tmp_path / "seed_ckpt"
    seed_model.save_pretrained(seed_ckpt)
    tok.save_pretrained(seed_ckpt)

    seed_onnx = export_to_onnx_int8(
        checkpoint_dir=seed_ckpt,
        output_onnx_path=tmp_path / "seeding_detector.onnx",
        max_length=32,
        model_override=seed_model,
    )
    assert seed_onnx.exists() and seed_onnx.stat().st_size > 0

    sample_texts = [
        "Giao hàng nhanh đóng gói cẩn thận 10/10",
        "Đệm tai hơi nóng sau 2 tiếng sử dụng nhưng âm thanh ổn",
    ] * 15  # 30 reviews batch
    report = verify_onnx_parity_and_latency(
        checkpoint_dir=seed_ckpt,
        onnx_path=seed_onnx,
        texts=sample_texts,
        max_length=32,
        min_agreement=0.90,
        model_override=seed_model,
        tokenizer_override=tok,
    )
    assert report["num_samples"] == 30
    assert report["label_agreement"] >= 0.90
    assert report["passed_parity_gate"] is True
    assert report["batch_30_latency_ms"] > 0
    assert report["avg_per_item_ms"] >= 0

    seeding_client = SeedingDetectorONNX(
        onnx_path=seed_onnx,
        tokenizer_dir=seed_ckpt,
        max_length=32,
        tokenizer_override=tok,
    )
    reviews = [
        {"author": "u1", "rating": 5, "comment": "Giao hàng nhanh 10/10"},
        {"author": "u2", "rating": 2, "comment": "Nắp rỉ dầu"},
    ]
    eval_out = seeding_client.predict_reviews(reviews)
    assert eval_out["total_reviews"] == 2
    assert eval_out["authentic_count"] + eval_out["seeding_count"] == 2
    assert 0.0 <= eval_out["seeding_percentage"] <= 100.0
    assert len(eval_out["reviews_breakdown"]) == 2
    assert isinstance(eval_out["reviews_breakdown"][0]["is_seeding"], bool)
    assert 0.0 <= eval_out["reviews_breakdown"][0]["confidence"] <= 1.0

    # Empty reviews list edge case
    empty_out = seeding_client.predict_reviews([])
    assert empty_out == {
        "total_reviews": 0,
        "authentic_count": 0,
        "seeding_count": 0,
        "seeding_percentage": 0.0,
        "reviews_breakdown": [],
    }

    # Max batch cap (Spec Section 6: max 50 reviews per batch)
    oversized_reviews = [
        {"author": f"u{i}", "rating": 5, "comment": "Giao hàng nhanh 10/10"}
        for i in range(MAX_REVIEWS_BATCH + 10)
    ]
    capped_out = seeding_client.predict_reviews(oversized_reviews)
    assert capped_out["total_reviews"] == MAX_REVIEWS_BATCH
    assert len(capped_out["reviews_breakdown"]) == MAX_REVIEWS_BATCH

    # 2. Scam model export + inference
    torch.manual_seed(0)
    scam_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SCAM_ID2LABEL),
    )
    scam_model = BertForSequenceClassification(scam_cfg).eval()
    scam_ckpt = tmp_path / "scam_ckpt"
    scam_model.save_pretrained(scam_ckpt)
    tok.save_pretrained(scam_ckpt)

    scam_onnx = export_to_onnx_int8(
        checkpoint_dir=scam_ckpt,
        output_onnx_path=tmp_path / "scam_detector.onnx",
        max_length=32,
        model_override=scam_model,
    )
    assert scam_onnx.exists() and scam_onnx.stat().st_size > 0

    scam_client = ScamDetectorONNX(
        onnx_path=scam_onnx,
        tokenizer_dir=scam_ckpt,
        max_length=32,
        tokenizer_override=tok,
    )
    pred = scam_client.predict_text("Cọc trước 500k giữ iPhone 16 giá 8 triệu")
    assert pred.scam_category in set(SCAM_ID2LABEL.values())
    assert 0 <= pred.risk_score <= 100
    assert set(pred.probabilities.keys()) == set(SCAM_ID2LABEL.values())
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-4)

    # Long text truncation safety (>4,000 chars)
    long_pred = scam_client.predict_text("Cọc trước 500k " * 500)
    assert long_pred.scam_category in set(SCAM_ID2LABEL.values())
    assert 0 <= long_pred.risk_score <= 100


def test_verify_onnx_rejects_empty_texts(tmp_path: Path):
    with pytest.raises(ValueError, match="at least one"):
        verify_onnx_parity_and_latency(
            checkpoint_dir=tmp_path,
            onnx_path=tmp_path / "missing.onnx",
            texts=[],
        )


def test_seeding_detector_handles_explicit_none_review_fields(tmp_path: Path):
    tok = TinyWhitespaceTokenizer()
    torch.manual_seed(0)
    seed_cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=len(SEEDING_ID2LABEL),
    )
    seed_model = BertForSequenceClassification(seed_cfg).eval()
    seed_ckpt = tmp_path / "seed_none_ckpt"
    seed_model.save_pretrained(seed_ckpt)
    tok.save_pretrained(seed_ckpt)

    seed_onnx = export_to_onnx_int8(
        checkpoint_dir=seed_ckpt,
        output_onnx_path=tmp_path / "seeding_none.onnx",
        max_length=32,
        model_override=seed_model,
    )
    seeding_client = SeedingDetectorONNX(
        onnx_path=seed_onnx,
        tokenizer_dir=seed_ckpt,
        max_length=32,
        tokenizer_override=tok,
    )

    result = seeding_client.predict_reviews(
        [{"author": None, "rating": None, "comment": None}]
    )
    assert result["total_reviews"] == 1
    assert result["authentic_count"] + result["seeding_count"] == 1
    item = result["reviews_breakdown"][0]
    assert item["author"] == "anonymous"
    assert item["rating"] == 5
    assert item["comment"] == ""
    assert isinstance(item["is_seeding"], bool)
    assert 0.0 <= item["confidence"] <= 1.0
