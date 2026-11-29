import numpy as np

from app.services.ml.batching import predict_reviews_chunked
from app.services.ml.ml_schemas import ReviewPrediction, truncate_text


def fake_probs(texts: list[str]) -> np.ndarray:
    """Deterministic per-text probabilities, independent of batch composition."""
    out = []
    for t in texts:
        p = (sum(map(ord, t)) % 100) / 100.0
        out.append([1 - p, p])
    return np.array(out)


def reference(reviews, threshold):
    """What SeedingDetectorONNX.predict_reviews would return with the same fake model."""
    probs = fake_probs([truncate_text(str(r.get("comment") or "")) for r in reviews])
    items, seeding = [], 0
    for i, (r, v) in enumerate(zip(reviews, probs)):
        is_s = float(v[1]) >= threshold
        seeding += int(is_s)
        items.append(ReviewPrediction(
            index=i, author=str(r.get("author") or "anonymous"),
            rating=int(r["rating"]) if r.get("rating") is not None else 5,
            comment=str(r.get("comment") or ""), is_seeding=is_s,
            confidence=float(v[1]) if is_s else float(v[0])).to_dict())
    n = len(reviews)
    return {"total_reviews": n, "authentic_count": n - seeding, "seeding_count": seeding,
            "seeding_percentage": round(seeding / n * 100.0, 1), "reviews_breakdown": items}


REVIEWS = [
    {"author": "a", "rating": 5, "comment": "Giao hàng nhanh " * 3},
    {"author": "b", "rating": 1, "comment": "Hàng lỗi, shop không trả lời"},
    {"author": None, "rating": None, "comment": "Giao hàng nhanh " * 3},          # duplicate text
    {"author": "d", "rating": 4, "comment": ""},
    {"author": "e", "rating": 5, "comment": "x" * 6000},                          # gets truncated
] * 4


def test_same_output_as_plain_wrapper_logic():
    for chunk in (1, 3, 8, 100):
        assert predict_reviews_chunked(fake_probs, REVIEWS, 0.5, chunk) == reference(REVIEWS[:50], 0.5)


def test_dedupes_and_sorts_by_length():
    calls = []

    def spy(texts):
        calls.append(list(texts))
        return fake_probs(texts)

    predict_reviews_chunked(spy, REVIEWS, 0.5, chunk_size=2)
    flat = [t for c in calls for t in c]
    assert len(flat) == len(set(flat)) == 4                  # 5 patterns, but "" and others: 4 unique non-duplicate texts
    assert [len(t) for t in flat] == sorted(len(t) for t in flat)


def test_empty_and_cap():
    assert predict_reviews_chunked(fake_probs, [])["total_reviews"] == 0
    many = [{"comment": f"c{i}"} for i in range(80)]
    assert predict_reviews_chunked(fake_probs, many)["total_reviews"] == 50
