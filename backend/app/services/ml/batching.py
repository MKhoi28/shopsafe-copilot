"""Faster review inference without touching Person 1's vendored wrapper.

Why: the wrapper pads a whole batch to its longest review, so one long review makes 49 short ones slow.
Here we (1) deduplicate identical reviews (seeding farms copy-paste), (2) sort by length and (3) run small chunks,
so padding waste is small. Output format is identical to SeedingDetectorONNX.predict_reviews."""
from collections.abc import Callable

import numpy as np

from app.services.ml.ml_schemas import MAX_REVIEWS_BATCH, ReviewPrediction, truncate_text

ProbFn = Callable[[list[str]], np.ndarray]


def predict_reviews_chunked(
    predict_probs: ProbFn,
    reviews: list[dict],
    threshold: float = 0.5,
    chunk_size: int = 8,
) -> dict:
    bounded = reviews[:MAX_REVIEWS_BATCH]
    if not bounded:
        return {
            "total_reviews": 0, "authentic_count": 0, "seeding_count": 0,
            "seeding_percentage": 0.0, "reviews_breakdown": [],
        }

    cleaned = [truncate_text(str(r.get("comment") or "")) for r in bounded]
    unique = list(dict.fromkeys(cleaned))                       # keeps first-seen order
    order = sorted(range(len(unique)), key=lambda i: len(unique[i]))

    probs: dict[str, np.ndarray] = {}
    for start in range(0, len(order), max(1, chunk_size)):
        batch = [unique[i] for i in order[start:start + chunk_size]]
        for text, vec in zip(batch, predict_probs(batch)):
            probs[text] = vec

    breakdown: list[dict] = []
    seeding_count = 0
    for idx, (rev, text) in enumerate(zip(bounded, cleaned)):
        vec = probs[text]
        seeding_prob = float(vec[1])
        is_seeding = seeding_prob >= threshold
        seeding_count += int(is_seeding)
        raw_rating = rev.get("rating")
        pred = ReviewPrediction(
            index=idx,
            author=str(rev.get("author") or "anonymous"),
            rating=int(raw_rating) if raw_rating is not None else 5,
            comment=str(rev.get("comment") or ""),
            is_seeding=is_seeding,
            confidence=seeding_prob if is_seeding else float(vec[0]),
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
