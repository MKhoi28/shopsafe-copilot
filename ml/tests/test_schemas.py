import pytest

from ml.src.schemas import (
    BASE_MODEL_NAME,
    MAX_LENGTH,
    MAX_REVIEWS_BATCH,
    MAX_TEXT_CHARS,
    SCAM_ID2LABEL,
    SCAM_LABEL2ID,
    SEEDING_ID2LABEL,
    SEEDING_LABEL2ID,
    ReviewPrediction,
    ScamPrediction,
    compute_scam_risk_score,
    truncate_text,
)


def test_locked_constants_match_spec():
    assert BASE_MODEL_NAME == "xlm-roberta-base"
    assert MAX_LENGTH == 512
    assert MAX_REVIEWS_BATCH == 50
    assert MAX_TEXT_CHARS == 4000


def test_label_maps_are_bijective_and_match_spec_enums():
    assert SEEDING_ID2LABEL == {0: "authentic", 1: "seeding"}
    assert SEEDING_LABEL2ID == {"authentic": 0, "seeding": 1}
    assert SCAM_ID2LABEL == {
        0: "clean",
        1: "deposit_scam",
        2: "off_platform_lure",
        3: "impersonation",
    }
    for idx, label in SCAM_ID2LABEL.items():
        assert SCAM_LABEL2ID[label] == idx


def test_compute_scam_risk_score_uses_complement_of_clean_prob():
    assert compute_scam_risk_score([0.95, 0.02, 0.02, 0.01]) == 5
    assert compute_scam_risk_score([0.06, 0.80, 0.10, 0.04]) == 94
    assert compute_scam_risk_score([1.0, 0.0, 0.0, 0.0]) == 0
    assert compute_scam_risk_score([0.0, 1.0, 0.0, 0.0]) == 100


def test_compute_scam_risk_score_rejects_wrong_length():
    with pytest.raises(ValueError):
        compute_scam_risk_score([0.5, 0.5])


def test_truncate_text_bounds_and_strips_whitespace():
    assert truncate_text("  xin chào  ") == "xin chào"
    long_text = "a" * 5000
    assert len(truncate_text(long_text)) == MAX_TEXT_CHARS


def test_prediction_dataclasses_serialize_for_api_contract():
    rev = ReviewPrediction(
        index=0,
        author="minh_99",
        rating=5,
        comment="Giao hàng nhanh 10/10",
        is_seeding=True,
        confidence=0.91234,
    )
    assert rev.to_dict() == {
        "index": 0,
        "author": "minh_99",
        "rating": 5,
        "comment": "Giao hàng nhanh 10/10",
        "is_seeding": True,
        "confidence": 0.9123,
    }

    scam = ScamPrediction(
        scam_category="deposit_scam",
        risk_score=94,
        probabilities={
            "clean": 0.06,
            "deposit_scam": 0.80,
            "off_platform_lure": 0.10,
            "impersonation": 0.04,
        },
    )
    assert scam.to_dict()["scam_category"] == "deposit_scam"
    assert scam.to_dict()["risk_score"] == 94
