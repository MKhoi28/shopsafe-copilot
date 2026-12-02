"""Step 5: combine ML outputs + Security Engine findings into status / trust score.
Pure functions (no I/O). The LLM never touches the score.

risk (0-100) = strongest component + 5 per additional component >= 50 (max +10).
trust_score = 100 - risk (capped at 97 for SAFE: we never claim certainty)."""
from dataclasses import dataclass, field

from app.services.security.brands import OFFICIAL_FINANCIAL_BRANDS

# Order of the public reason codes in responses (most important first).
CODE_PRIORITY = [
    "TYPOSQUATTING_DOMAIN", "SENSITIVE_OTP_PIN_FORM", "BRAND_IMPERSONATION_TEXT", "DEPOSIT_REQUIRED",
    "OFF_PLATFORM_TRANSFER", "HIGH_SEEDING_RATIO", "PRICE_ANOMALY_DEEP_DISCOUNT", "FOMO_URGENCY",
]
CATEGORY_TO_CODE = {
    "deposit_scam": "DEPOSIT_REQUIRED",
    "off_platform_lure": "OFF_PLATFORM_TRANSFER",
    "impersonation": "BRAND_IMPERSONATION_TEXT",
}


@dataclass
class ScamView:
    category: str = "clean"
    risk_score: int = 0
    probabilities: dict | None = None
    source: str = "none"                 # ml | rules | none


@dataclass
class Verdict:
    status: str
    trust_score: int
    risk: int
    components: dict = field(default_factory=dict)
    scam: ScamView = field(default_factory=ScamView)
    seeding_flagged: bool = False


def _rule_category(groups: dict) -> str | None:
    if "BRAND_LURE" in groups:
        return "impersonation"
    if "DEPOSIT" in groups:
        return "deposit_scam"
    if "OFF_PLATFORM" in groups:
        return "off_platform_lure"
    return None


def reconcile_scam(
    ml: dict | None,
    groups: dict,
    rule_points: int,
    *,
    official_brand: str | None = None,
) -> ScamView:
    """ML decides when it sees a scam. If ML says clean but the text rules find a clear deposit / off-platform /
    impersonation pattern worth >= 40 points, the rules raise the alarm. If ML is unavailable, rules decide.
    On a verified official VN bank/e-wallet domain the page IS the brand: its own copy ("chuyển tiền", "nhận ưu đãi")
    is not a scam, so any text-based scam category is dropped. Marketplaces keep it (they host third-party sellers)."""
    rule_cat = _rule_category(groups)
    if ml is None:
        view = ScamView(rule_cat or "clean", rule_points if rule_cat else 0, None, "rules" if rule_cat else "none")
    elif ml["scam_category"] != "clean":
        view = ScamView(ml["scam_category"], int(ml["risk_score"]), ml.get("probabilities"), "ml")
    elif rule_cat and rule_points >= 40:
        view = ScamView(rule_cat, int(rule_points), ml.get("probabilities"), "rules")
    else:
        view = ScamView("clean", int(ml["risk_score"]), ml.get("probabilities"), "ml")

    if official_brand in OFFICIAL_FINANCIAL_BRANDS and view.category != "clean":
        return ScamView("clean", 0, view.probabilities, "official_domain")
    return view


def fuse_page(sec, scam: ScamView, reviews: dict | None, cfg) -> Verdict:
    total = reviews["total_reviews"] if reviews else 0
    pct = float(reviews["seeding_percentage"]) if reviews else 0.0
    seeding_flagged = total >= 2 and pct >= cfg.seeding_page_percent_threshold

    comp = {
        "phishing": 98 if sec.soft_shield else min(100, sec.url_points + sec.form_points),
        "scam": scam.risk_score,
        "seeding": round(pct * (1.0 if total >= 3 else 0.4)),     # 1-2 reviews: weak evidence
        "price": round(sec.price_risk * 0.8),
    }
    vals = sorted(comp.values(), reverse=True)
    risk = min(100, vals[0] + min(10, 5 * sum(1 for v in vals[1:] if v >= 50)))

    impersonating_scam = scam.category == "impersonation" and scam.risk_score >= cfg.scam_high_score
    if sec.soft_shield or (impersonating_scam and (sec.is_typosquatting or sec.suspicious_fields)):
        status = "CRITICAL_PHISHING"
    elif scam.risk_score >= cfg.scam_high_score or sec.is_typosquatting or comp["phishing"] >= 70:
        status = "HIGH_RISK_SCAM"
    elif seeding_flagged or sec.price_anomalous or risk >= 50:
        status = "SUSPICIOUS_SEEDING"
    else:
        status = "SAFE"

    trust = 100 - risk
    if status == "SAFE":
        trust = min(trust, 97)
    return Verdict(status, max(0, min(100, trust)), risk, comp, scam, seeding_flagged)


def fuse_text(scam: ScamView, cfg) -> tuple[str, str]:
    """Returns (overall_status, risk_level) for /api/analyze-text."""
    r = scam.risk_score
    if scam.category == "impersonation" and r >= cfg.scam_high_score:
        return "CRITICAL_PHISHING", "CRITICAL"
    if r >= cfg.scam_high_score:
        return "HIGH_RISK_SCAM", "HIGH"
    if r >= cfg.scam_medium_score:
        return "SUSPICIOUS_SEEDING", "MEDIUM"
    return "SAFE", "LOW"


def ordered_codes(*groups) -> list[str]:
    present = {c for g in groups for c in g}
    return [c for c in CODE_PRIORITY if c in present]
