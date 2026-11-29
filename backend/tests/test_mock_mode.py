import json
from pathlib import Path

import pytest

from app.schemas.response import AnalyzePageResponse, AnalyzeTextResponse

FIX = json.loads((Path(__file__).parent / "fixtures" / "demo-scenarios-verified.json").read_text(encoding="utf-8"))
SCENARIOS = FIX["scenarios"]


@pytest.mark.parametrize("sc", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_mock_analyze_page_matches_verified_scenarios(mock_client, sc):
    r = mock_client.post("/api/analyze-page", json=sc["request_payload"])
    assert r.status_code == 200
    body = r.json()
    AnalyzePageResponse.model_validate(body)
    ver = sc["verified_tier1_onnx_output"]
    assert body["overall_status"] == sc["expected_overall_status"]
    assert body["review_evaluation"]["reviews_breakdown"] == ver["seeding_detector"]["reviews_breakdown"]
    assert body["scam_evaluation"]["scam_category"] == ver["scam_detector"]["scam_category"]
    assert body["scam_evaluation"]["risk_score"] == ver["scam_detector"]["risk_score"]
    assert body["security_evaluation"]["soft_shield_active"] is (sc["expected_overall_status"] == "CRITICAL_PHISHING")


def test_mock_unknown_url_returns_default(mock_client):
    r = mock_client.post("/api/analyze-page", json={"url": "https://example.com"})
    assert r.status_code == 200
    AnalyzePageResponse.model_validate(r.json())


def test_mock_analyze_text(mock_client):
    r = mock_client.post("/api/analyze-text", json={
        "content": "Bán gấp iPhone 16 Pro giá 8 triệu, bạn cọc trước 500k vào STK cá nhân để mình giữ máy.",
        "context": "social_chat"})
    assert r.status_code == 200
    body = r.json()
    AnalyzeTextResponse.model_validate(body)
    assert body["overall_status"] == "HIGH_RISK_SCAM" and body["risk_score"] >= 85 and body["counter_action_script"]
    clean = mock_client.post("/api/analyze-text", json={"content": "Chào shop, còn hàng không ạ?"}).json()
    assert clean["risk_level"] == "LOW"
