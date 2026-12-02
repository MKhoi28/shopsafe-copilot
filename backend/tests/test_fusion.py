from types import SimpleNamespace

from app.services.fusion import ScamView, fuse_page, fuse_text, ordered_codes, reconcile_scam
from tests.replay import CFG


def sec(**kw):
    base = dict(soft_shield=False, is_typosquatting=False, suspicious_fields=[], url_points=0, form_points=0,
                price_risk=0, price_anomalous=False)
    base.update(kw)
    return SimpleNamespace(**base)


def reviews(total, seeding):
    return {"total_reviews": total, "seeding_count": seeding, "seeding_percentage": round(seeding / total * 100, 1)}


def test_clean_is_safe_and_trust_is_capped():
    v = fuse_page(sec(), ScamView(), None, CFG)
    assert v.status == "SAFE" and v.risk == 0 and v.trust_score == 97


def test_seeding_threshold_and_minimum_reviews():
    assert fuse_page(sec(), ScamView(), reviews(10, 4), CFG).status == "SUSPICIOUS_SEEDING"        # 40.0%
    assert fuse_page(sec(), ScamView(), reviews(1000, 399), CFG).status == "SAFE"                   # 39.9%
    assert fuse_page(sec(), ScamView(), reviews(1, 1), CFG).status == "SAFE"                        # 1 review is not a pattern
    v = fuse_page(sec(), ScamView(), reviews(2, 1), CFG)                                            # spec example: 2 reviews, 50%
    assert v.status == "SUSPICIOUS_SEEDING" and v.seeding_flagged


def test_price_anomaly_alone_is_suspicious():
    v = fuse_page(sec(price_risk=100, price_anomalous=True), ScamView(), None, CFG)
    assert v.status == "SUSPICIOUS_SEEDING" and v.risk == 80


def test_scam_levels():
    assert fuse_page(sec(), ScamView("deposit_scam", 70), None, CFG).status == "HIGH_RISK_SCAM"
    assert fuse_page(sec(), ScamView("deposit_scam", 69), None, CFG).status == "SUSPICIOUS_SEEDING"   # risk 69 >= 50
    assert fuse_page(sec(), ScamView("deposit_scam", 45), None, CFG).status == "SAFE"


def test_phishing_levels():
    assert fuse_page(sec(soft_shield=True), ScamView(), None, CFG).status == "CRITICAL_PHISHING"
    assert fuse_page(sec(is_typosquatting=True, url_points=65), ScamView(), None, CFG).status == "HIGH_RISK_SCAM"
    v = fuse_page(sec(is_typosquatting=True, suspicious_fields=["otp"]), ScamView("impersonation", 95), None, CFG)
    assert v.status == "CRITICAL_PHISHING"


def test_extra_components_add_a_small_bonus_and_cap():
    v = fuse_page(sec(price_risk=100, price_anomalous=True), ScamView(), reviews(9, 7), CFG)      # 80 + 5
    assert v.risk == 85 and v.trust_score == 15
    assert fuse_page(sec(soft_shield=True), ScamView("impersonation", 100), reviews(9, 9), CFG).risk == 100


def test_reconcile_scam():
    ml_clean = {"scam_category": "clean", "risk_score": 2, "probabilities": {}}
    ml_scam = {"scam_category": "deposit_scam", "risk_score": 99, "probabilities": {}}
    assert reconcile_scam(ml_scam, {}, 0).category == "deposit_scam"
    assert reconcile_scam(ml_clean, {}, 0) == ScamView("clean", 2, {}, "ml")
    r = reconcile_scam(ml_clean, {"DEPOSIT": ["coc truoc"]}, 40)                                # rules raise the alarm
    assert (r.category, r.risk_score, r.source) == ("deposit_scam", 40, "rules")
    assert reconcile_scam(ml_clean, {"OFF_PLATFORM": ["stk"]}, 30).category == "clean"          # 30 < 40: not enough
    assert reconcile_scam(None, {"BRAND_LURE": ["li xi"]}, 40).category == "impersonation"      # ML unavailable
    assert reconcile_scam(None, {}, 0).category == "clean"


def test_fuse_text_levels():
    assert fuse_text(ScamView("clean", 39), CFG) == ("SAFE", "LOW")
    assert fuse_text(ScamView("deposit_scam", 40), CFG) == ("SUSPICIOUS_SEEDING", "MEDIUM")
    assert fuse_text(ScamView("deposit_scam", 69), CFG) == ("SUSPICIOUS_SEEDING", "MEDIUM")
    assert fuse_text(ScamView("deposit_scam", 70), CFG) == ("HIGH_RISK_SCAM", "HIGH")
    assert fuse_text(ScamView("impersonation", 90), CFG) == ("CRITICAL_PHISHING", "CRITICAL")


def test_ordered_codes():
    assert ordered_codes(["FOMO_URGENCY"], ["TYPOSQUATTING_DOMAIN", "DEPOSIT_REQUIRED"]) == [
        "TYPOSQUATTING_DOMAIN", "DEPOSIT_REQUIRED", "FOMO_URGENCY"]


def test_official_financial_domain_suppresses_impersonation_false_positive():
    ml_imp = {"scam_category": "impersonation", "risk_score": 55, "probabilities": {"impersonation": 0.55}}
    # Official bank/e-wallet domains (techcombank.com, momo.vn) cannot impersonate themselves
    tcb = reconcile_scam(ml_imp, {}, 0, official_brand="techcombank")
    assert tcb.category == "clean" and tcb.risk_score == 0
    assert fuse_page(sec(), tcb, None, CFG).status == "SAFE"
    assert fuse_page(sec(), tcb, None, CFG).trust_score == 97

    momo = reconcile_scam(ml_imp, {}, 0, official_brand="momo")
    assert momo.category == "clean" and momo.risk_score == 0

    # Marketplaces (shopee.vn) and unverified/lookalike domains MUST still flag impersonation/scam
    assert reconcile_scam(ml_imp, {}, 0, official_brand="shopee").category == "impersonation"
    assert reconcile_scam(ml_imp, {}, 0, official_brand=None).category == "impersonation"


def test_official_financial_domain_suppresses_every_text_scam_category():
    for cat in ("deposit_scam", "off_platform_lure"):
        ml = {"scam_category": cat, "risk_score": 99, "probabilities": {cat: 0.99}}
        v = reconcile_scam(ml, {}, 0, official_brand="techcombank")
        assert v.category == "clean" and fuse_page(sec(), v, None, CFG).trust_score == 97
        assert reconcile_scam(ml, {}, 0, official_brand="shopee").category == cat        # marketplace keeps it
