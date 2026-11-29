# VENDORED from ml/src/schemas.py (Person 1). Do not edit; re-copy when the ML side updates.
"""Locked ML constants, label mappings, and API-aligned output schemas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

BASE_MODEL_NAME: str = "xlm-roberta-base"
MAX_LENGTH: int = 512
MAX_REVIEWS_BATCH: int = 50
MAX_TEXT_CHARS: int = 4000

SEEDING_ID2LABEL: dict[int, str] = {
    0: "authentic",
    1: "seeding",
}
SEEDING_LABEL2ID: dict[str, int] = {v: k for k, v in SEEDING_ID2LABEL.items()}

SCAM_ID2LABEL: dict[int, str] = {
    0: "clean",
    1: "deposit_scam",
    2: "off_platform_lure",
    3: "impersonation",
}
SCAM_LABEL2ID: dict[str, int] = {v: k for k, v in SCAM_ID2LABEL.items()}

TASK_LABELS: dict[str, dict[int, str]] = {
    "seeding": SEEDING_ID2LABEL,
    "scam": SCAM_ID2LABEL,
}

ONNX_FILENAMES: dict[str, str] = {
    "seeding": "seeding_detector.onnx",
    "scam": "scam_detector.onnx",
}


def truncate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Normalize whitespace and enforce the Spec Section 6 max-character bound."""
    if not text:
        return ""
    cleaned = " ".join(text.strip().split())
    return cleaned[:max_chars]


def compute_scam_risk_score(probs: Sequence[float]) -> int:
    """Convert 4-class softmax probabilities into a 0-100 risk integer.

    Class 0 is always 'clean'. Risk score is round((1 - P(clean)) * 100)
    clamped to [0, 100].
    """
    if len(probs) != len(SCAM_ID2LABEL):
        raise ValueError(
            f"Expected {len(SCAM_ID2LABEL)} scam probabilities, got {len(probs)}"
        )
    prob_clean = float(probs[0])
    score = int(round((1.0 - prob_clean) * 100))
    return max(0, min(100, score))


@dataclass(frozen=True)
class ReviewPrediction:
    """Serialized prediction record for a single review's seeding classification."""

    index: int
    author: str
    rating: int
    comment: str
    is_seeding: bool
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary matching the API contract."""
        return {
            "index": self.index,
            "author": self.author,
            "rating": self.rating,
            "comment": self.comment,
            "is_seeding": self.is_seeding,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(frozen=True)
class ScamPrediction:
    """Serialized prediction record for listing-level scam risk classification."""

    scam_category: str
    risk_score: int
    probabilities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary matching the API contract."""
        return {
            "scam_category": self.scam_category,
            "risk_score": self.risk_score,
            "probabilities": {
                k: round(float(v), 4) for k, v in self.probabilities.items()
            },
        }
