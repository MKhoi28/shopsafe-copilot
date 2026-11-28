"""Verify PyTorch FP32 vs ONNX INT8 prediction parity and measure CPU latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.src.schemas import MAX_LENGTH, truncate_text


def verify_onnx_parity_and_latency(
    checkpoint_dir: Path,
    onnx_path: Path,
    texts: list[str],
    max_length: int = MAX_LENGTH,
    min_agreement: float = 0.98,
    model_override: Any = None,
    tokenizer_override: Any = None,
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX INT8 argmax predictions and time a 30-item batch."""
    if not texts:
        raise ValueError("texts must contain at least one sample")

    checkpoint_dir = Path(checkpoint_dir)
    onnx_path = Path(onnx_path)
    cleaned = [truncate_text(t) for t in texts]

    tokenizer = (
        tokenizer_override
        if tokenizer_override is not None
        else AutoTokenizer.from_pretrained(checkpoint_dir)
    )
    model = (
        model_override
        if model_override is not None
        else AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    )
    model.eval()
    model.to("cpu")

    enc_pt = tokenizer(
        cleaned,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        pt_logits = model(
            input_ids=enc_pt["input_ids"],
            attention_mask=enc_pt["attention_mask"],
        ).logits.numpy()

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    ort_inputs = {
        "input_ids": enc_pt["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc_pt["attention_mask"].numpy().astype(np.int64),
    }

    # Warmup + timed run for up to 30-item batch latency benchmark
    _ = session.run(["logits"], ort_inputs)
    batch_texts = (cleaned * ((30 // max(1, len(cleaned))) + 1))[:30]
    enc_30 = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ort_30 = {
        "input_ids": enc_30["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc_30["attention_mask"].numpy().astype(np.int64),
    }
    t0 = time.perf_counter()
    _ = session.run(["logits"], ort_30)
    batch_30_ms = (time.perf_counter() - t0) * 1000.0

    ort_logits = session.run(["logits"], ort_inputs)[0]
    pt_preds = np.argmax(pt_logits, axis=-1)
    ort_preds = np.argmax(ort_logits, axis=-1)
    agreement = float(np.mean(pt_preds == ort_preds))

    report = {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "num_samples": len(cleaned),
        "label_agreement": round(agreement, 4),
        "passed_parity_gate": agreement >= min_agreement,
        "min_agreement_threshold": min_agreement,
        "batch_30_latency_ms": round(batch_30_ms, 2),
        "avg_per_item_ms": round(batch_30_ms / 30.0, 2),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ONNX parity & CPU latency.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--onnx-path", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--min-agreement", type=float, default=0.98)
    args = parser.parse_args()

    texts = []
    with args.test_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                texts.append(json.loads(line)["text"])
            if len(texts) >= args.max_samples:
                break

    report = verify_onnx_parity_and_latency(
        checkpoint_dir=args.checkpoint_dir,
        onnx_path=args.onnx_path,
        texts=texts,
        min_agreement=args.min_agreement,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed_parity_gate"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
