import asyncio
import json
from pathlib import Path

from app.services.orchestrator import AnalysisService
from app.services.security.engine import SecurityEngine
from tests.replay import CFG, SCENARIOS, FailingML, ReplayML, payload

ENGINE = SecurityEngine()
MOCK_DIR = Path(__file__).resolve().parents[1] / "app" / "mock" / "data"
MOCK_FILE = {"scenario-1-clean-shop": "page_1_safe.json", "scenario-2-seeded-reviews": "page_2_seeding.json",
             "scenario-3-phishing-momo": "page_3_phishing.json", "scenario-4-deposit-scam": "page_4_deposit_scam.json"}


def page(sid, ml=None):
    svc = AnalysisService(ml or ReplayML(), ENGINE, CFG)
    return asyncio.run(svc.analyze_page_data(**payload(sid)))


def text(content, ml=None):
    return asyncio.run(AnalysisService(ml or ReplayML(), ENGINE, CFG).analyze_text_data(content=content))


def test_all_scenarios_reach_the_expected_status():
    for sid, sc in SCENARIOS.items():
        r = page(sid)
        assert r["overall_status"] == sc["expected_overall_status"], sid
        assert r["llm_fallback"] is True and r["explanation"].strip(), sid


def test_response_shape_equals_the_mock_shape():
    for sid, fname in MOCK_FILE.items():
        mock = json.loads((MOCK_DIR / fname).read_text(encoding="utf-8"))
        real = page(sid)
        assert set(real) == set(mock), sid
        for key in ("security_evaluation", "scam_evaluation", "review_evaluation"):
            assert set(real[key]) == set(mock[key]), (sid, key)


def test_scenario_1_safe():
    r = page("scenario-1-clean-shop")
    assert r["trust_score"] >= 90 and r["reason_codes"] == [] and r["suggested_actions"] == []
    assert r["review_evaluation"]["seeding_count"] == 0 and r["review_evaluation"]["pros"]
    assert "shopee.vn" in r["explanation"]


def test_scenario_2_seeding():
    r = page("scenario-2-seeded-reviews")
    ev = r["review_evaluation"]
    assert ev["seeding_percentage"] >= 60 and ev["cons"]
    assert r["reason_codes"] == ["HIGH_SEEDING_RATIO", "PRICE_ANOMALY_DEEP_DISCOUNT"]
    assert r["security_evaluation"]["price_anomaly"] == {"is_anomalous": True, "discount_percent": 76.6}
    assert [a["type"] for a in r["suggested_actions"]] == ["COPY_SELLER_INQUIRY"]
    assert 5 <= r["trust_score"] <= 40
    assert ev["reviews_breakdown"] == SCENARIOS["scenario-2-seeded-reviews"]["verified_tier1_onnx_output"]["seeding_detector"]["reviews_breakdown"]


def test_scenario_3_phishing():
    r = page("scenario-3-phishing-momo")
    sec = r["security_evaluation"]
    assert sec["soft_shield_active"] and sec["is_typosquatting"] and sec["target_brand"] == "momo"
    assert set(sec["suspicious_fields"]) == {"password", "otp"}
    assert [a["type"] for a in r["suggested_actions"]] == ["BLOCK_AND_RETURN", "REPORT_SCAM"]
    assert "momo.vn" in r["explanation"] and r["trust_score"] <= 5
    assert r["reason_codes"][0] == "TYPOSQUATTING_DOMAIN"


def test_scenario_4_deposit_scam():
    r = page("scenario-4-deposit-scam")
    assert r["scam_evaluation"]["scam_category"] == "deposit_scam" and r["scam_evaluation"]["risk_score"] >= 85
    assert set(r["scam_evaluation"]["detected_patterns"]) == {"DEPOSIT_REQUIRED", "OFF_PLATFORM_TRANSFER", "FOMO_URGENCY"}
    types = [a["type"] for a in r["suggested_actions"]]
    assert types == ["COPY_REFUSAL_SCRIPT", "REPORT_SCAM"]
    assert r["suggested_actions"][0]["payload"].startswith("Mình chỉ giao dịch")
    assert not r["security_evaluation"]["soft_shield_active"]


def test_degrades_to_rules_when_models_are_unavailable():
    expected = {"scenario-1-clean-shop": "SAFE", "scenario-2-seeded-reviews": "SUSPICIOUS_SEEDING",
                "scenario-3-phishing-momo": "CRITICAL_PHISHING", "scenario-4-deposit-scam": "HIGH_RISK_SCAM"}
    for sid, status in expected.items():
        r = page(sid, ml=FailingML())
        assert r["overall_status"] == status, sid
    assert "chưa sẵn sàng" in page("scenario-2-seeded-reviews", ml=FailingML())["review_evaluation"]["authentic_summary"]


def test_minimal_playground_inputs():
    svc = AnalysisService(ReplayML(), ENGINE, CFG)
    r = asyncio.run(svc.analyze_page_data(url="https://momo-pay-vn.xyz"))
    assert r["overall_status"] == "HIGH_RISK_SCAM" and r["security_evaluation"]["is_typosquatting"]
    r = asyncio.run(svc.analyze_page_data(url="https://example.com"))
    assert r["overall_status"] == "SAFE" and r["review_evaluation"]["total_reviews"] == 0
    r = asyncio.run(svc.analyze_page_data(url="not a url at all", page_text="", html_snippet="<<>>"))
    assert r["overall_status"] in {"SAFE", "SUSPICIOUS_SEEDING"}


def test_analyze_text_deposit_scam_rules_only_and_with_ml():
    spec_text = ("Bán gấp iPhone 16 Pro giá 8 triệu, đang có 3 người hỏi, bạn cọc trước 500k vào STK cá nhân "
                 "để mình giữ máy rồi ship tận nơi nhé.")
    for ml in (FailingML(), ReplayML()):                 # ReplayML has no entry for this text -> rules take over
        r = text(spec_text, ml=ml)
        assert r["overall_status"] == "HIGH_RISK_SCAM" and r["risk_level"] == "HIGH" and r["risk_score"] >= 70
        assert r["scam_category"] == "deposit_scam"
        assert {"DEPOSIT_REQUIRED", "OFF_PLATFORM_TRANSFER", "FOMO_URGENCY"} <= set(r["detected_patterns"])
        assert r["counter_action_script"].startswith("Mình chỉ giao dịch")
    s4 = SCENARIOS["scenario-4-deposit-scam"]["request_payload"]["page_text"]
    assert text(s4)["risk_score"] == 100                 # verified ML output is used


def test_analyze_text_clean_and_phishing():
    r = text("Chào shop, còn hàng không ạ?", ml=FailingML())
    assert (r["overall_status"], r["risk_level"], r["counter_action_script"]) == ("SAFE", "LOW", None)
    p = SCENARIOS["scenario-3-phishing-momo"]["request_payload"]["page_text"]
    r = text(p)
    assert r["overall_status"] == "CRITICAL_PHISHING" and r["risk_level"] == "CRITICAL" and r["scam_category"] == "impersonation"
