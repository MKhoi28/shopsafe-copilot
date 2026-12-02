import json
from pathlib import Path

from app.services.security.engine import SecurityEngine

FX = json.loads((Path(__file__).parent / "fixtures" / "demo-scenarios-verified.json").read_text(encoding="utf-8"))
BY_ID = {s["id"]: s["request_payload"] for s in FX["scenarios"]}
ENGINE = SecurityEngine()


def run(scenario_id):
    p = BY_ID[scenario_id]
    return ENGINE.evaluate_page(
        url=p["url"], page_text=p["page_text"], html_snippet=p.get("html_snippet", ""),
        price=p.get("price"), market_ref_price=p.get("market_ref_price") or p.get("market_price_ref"))


def test_scenario_1_official_shop_is_clean():
    r = run("scenario-1-clean-shop")
    assert r.official_brand == "shopee"
    assert r.reason_codes == [] and not r.soft_shield and not r.is_typosquatting
    assert not r.price_anomalous and r.discount_percent == 8.0
    assert r.scam_patterns == []                      # "không yêu cầu đặt cọc" is negated


def test_scenario_2_price_anomaly_only():
    r = run("scenario-2-seeded-reviews")
    assert r.reason_codes == ["PRICE_ANOMALY_DEEP_DISCOUNT"]
    assert r.price_anomalous and r.discount_percent == 76.6 and r.price_risk == 100
    assert not r.soft_shield and r.suspicious_fields == []


def test_scenario_3_phishing_triggers_soft_shield():
    r = run("scenario-3-phishing-momo")
    assert r.is_typosquatting and r.target_brand == "momo"
    assert set(r.suspicious_fields) == {"password", "otp"}
    assert r.soft_shield
    assert {"TYPOSQUATTING_DOMAIN", "SENSITIVE_OTP_PIN_FORM", "BRAND_IMPERSONATION_TEXT",
            "FOMO_URGENCY"} <= set(r.reason_codes)
    assert r.reason_codes[0] == "TYPOSQUATTING_DOMAIN"
    assert any("momo.vn" in x for x in r.reasons_vi)


def test_scenario_4_deposit_scam_detected_from_text_and_html():
    r = run("scenario-4-deposit-scam")
    assert not r.is_typosquatting and not r.soft_shield               # .local demo host: no domain findings
    assert {"DEPOSIT_REQUIRED", "OFF_PLATFORM_TRANSFER", "FOMO_URGENCY",
            "PRICE_ANOMALY_DEEP_DISCOUNT"} <= set(r.reason_codes)
    assert r.price_anomalous and r.discount_percent == 72.9


def test_evaluate_text_for_analyze_text_endpoint():
    t = ENGINE.evaluate_text("Bán gấp iPhone 16 Pro giá 8 triệu, đang có 3 người hỏi, chuyển cọc trước 500k vào STK cá nhân")
    assert {"DEPOSIT_REQUIRED", "OFF_PLATFORM_TRANSFER", "FOMO_URGENCY"} <= set(t.patterns)
    assert ENGINE.evaluate_text("Chào shop, còn hàng không ạ?").patterns == []


def test_blocklist_hit_alone_triggers_soft_shield():
    from app.services.security.blocklist import Blocklist
    eng = SecurityEngine(blocklist=Blocklist({"evil-pay.net"}))
    r = eng.evaluate_page(url="https://login.evil-pay.net/pay")
    assert r.blocklisted and r.soft_shield


def test_garbage_input_never_raises():
    for url in ["", "   ", "http://[bad", "not a url at all", "javascript:alert(1)"]:
        r = ENGINE.evaluate_page(url=url, page_text="x", html_snippet="<<>>")
        assert r.signals is not None


def test_official_bank_page_wording_is_not_a_scam_but_lookalike_still_is():
    text = "Chuyển tiền nhanh 24/7, nhận ngay ưu đãi. Đặt cọc giữ chỗ, chuyển khoản trước, số lượng có hạn chỉ hôm nay."
    form = "<form><input name='password' type='password'><input name='otp'></form>"
    for url in ("https://techcombank.com/khach-hang-ca-nhan", "https://momo.vn/chuyen-tien"):
        r = ENGINE.evaluate_page(url=url, page_text=text, html_snippet=form)
        assert r.official_brand and r.reason_codes == [] and r.scam_patterns == [] and not r.soft_shield, url
    fake = ENGINE.evaluate_page(url="https://techcombank-uudai.xyz/login", page_text=text, html_snippet=form)
    assert fake.is_typosquatting and fake.soft_shield
