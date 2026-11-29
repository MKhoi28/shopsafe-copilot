# VENDORED from ml/src/inference.py (Person 1). Only change: the schemas import path.
# Do not edit here; re-copy when the ML side updates and re-run tests/test_ml_parity.py.
"""PyTorch-free CPU ONNX Runtime inference wrappers for ShopSafe Copilot.

Designed to be reused directly inside Member 2's FastAPI backend container
on Hugging Face Spaces (CPU Basic, 16GB RAM) without installing PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from app.services.ml.ml_schemas import (
    MAX_LENGTH,
    MAX_REVIEWS_BATCH,
    SCAM_ID2LABEL,
    ReviewPrediction,
    ScamPrediction,
    compute_scam_risk_score,
    truncate_text,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class _BaseONNXClassifier:
    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer_dir: Path | str,
        max_length: int = MAX_LENGTH,
        tokenizer_override: Any = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.max_length = max_length
        self.tokenizer = (
            tokenizer_override
            if tokenizer_override is not None
            else AutoTokenizer.from_pretrained(str(tokenizer_dir))
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _predict_probs(self, texts: list[str]) -> np.ndarray:
        cleaned = [truncate_text(t) for t in texts]
        enc = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        input_ids = np.asarray(enc["input_ids"], dtype=np.int64)
        attention_mask = np.asarray(enc["attention_mask"], dtype=np.int64)
        logits = self.session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        return _softmax(logits)


class SeedingDetectorONNX(_BaseONNXClassifier):
    """Batch review seeding classifier matching Spec Section 5.1 schema."""

    def predict_reviews(
        self, reviews: list[dict[str, Any]], threshold: float = 0.5
    ) -> dict[str, Any]:
        bounded = reviews[:MAX_REVIEWS_BATCH]
        if not bounded:
            return {
                "total_reviews": 0,
                "authentic_count": 0,
                "seeding_count": 0,
                "seeding_percentage": 0.0,
                "reviews_breakdown": [],
            }

        comments = [str(r.get("comment") or "") for r in bounded]
        probs = self._predict_probs(comments)

        breakdown: list[dict[str, Any]] = []
        seeding_count = 0
        for idx, (rev, prob_vec) in enumerate(zip(bounded, probs)):
            seeding_prob = float(prob_vec[1])
            is_seeding = seeding_prob >= threshold
            if is_seeding:
                seeding_count += 1
            author = str(rev.get("author") or "anonymous")
            raw_rating = rev.get("rating")
            rating = int(raw_rating) if raw_rating is not None else 5
            comment = str(rev.get("comment") or "")
            pred = ReviewPrediction(
                index=idx,
                author=author,
                rating=rating,
                comment=comment,
                is_seeding=is_seeding,
                confidence=seeding_prob if is_seeding else float(prob_vec[0]),
            )
            breakdown.append(pred.to_dict())

        total = len(bounded)
        return {
            "total_reviews": total,
            "authentic_count": total - seeding_count,
            "seeding_count": seeding_count,
            "seeding_percentage": round((seeding_count / total) * 100.0, 1),
            "reviews_breakdown": breakdown,
        }


class ScamDetectorONNX(_BaseONNXClassifier):
    """Vietnamese scam & phishing text classifier matching Spec Section 5.2."""

    def predict_text(self, text: str) -> ScamPrediction:
        probs = self._predict_probs([text])[0]
        pred_idx = int(np.argmax(probs))
        scam_category = SCAM_ID2LABEL[pred_idx]
        risk_score = compute_scam_risk_score(probs.tolist())
        prob_map = {
            SCAM_ID2LABEL[i]: float(probs[i]) for i in range(len(SCAM_ID2LABEL))
        }
        return ScamPrediction(
            scam_category=scam_category,
            risk_score=risk_score,
            probabilities=prob_map,
        )
