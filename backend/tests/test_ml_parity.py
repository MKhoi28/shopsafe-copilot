"""Needs the downloaded models (python scripts/download_models.py). Skipped otherwise.
Compares our loader with Person 1's verified Tier-1 outputs."""
import json
from pathlib import Path

import pytest

from app.core.config import get_settings

pytest.importorskip("onnxruntime")
S = get_settings()
FIX = json.loads((Path(__file__).parent / "fixtures" / "demo-scenarios-verified.json").read_text(encoding="utf-8"))
SCENARIOS = FIX["scenarios"]

pytestmark = pytest.mark.skipif(
    not (S.model_path / "seeding_detector.onnx").exists() or not (S.model_path / "scam_detector.onnx").exists(),
    reason="models not downloaded",
)


@pytest.fixture(scope="module")
def engine():
    from app.services.ml.loader import MLEngine

    e = MLEngine()
    e.load(S)
    assert all(e.models_loaded.values()), e.errors
    return e


@pytest.mark.parametrize("sc", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_seeding_matches_verified(engine, sc):
    reviews = sc["request_payload"]["reviews"]
    ver = sc["verified_tier1_onnx_output"]["seeding_detector"]
    out = engine.predict_reviews_sync(reviews, S.seeding_review_threshold)
    assert out["seeding_count"] == ver["seeding_count"]
    assert out["seeding_percentage"] == ver["seeding_percentage"]
    for got, want in zip(out["reviews_breakdown"], ver["reviews_breakdown"]):
        assert got["is_seeding"] == want["is_seeding"]
        assert abs(got["confidence"] - want["confidence"]) <= 0.003


@pytest.mark.parametrize("sc", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_scam_matches_verified(engine, sc):
    rp = sc["request_payload"]
    ver = sc["verified_tier1_onnx_output"]["scam_detector"]
    candidates = [rp["page_text"], f'{rp["title"]}. {rp["page_text"]}', f'{rp["title"]} {rp["page_text"]}']

    def matches(text: str) -> bool:
        p = engine.scam.predict_text(text)
        return p.scam_category == ver["scam_category"] and all(
            abs(p.probabilities[k] - ver["probabilities"][k]) < 0.01 for k in ver["probabilities"]
        )

    assert any(matches(t) for t in candidates)
