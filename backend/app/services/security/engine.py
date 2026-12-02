"""Security Engine: runs every rule and returns one SecurityResult. Pure Python, no network, <10 ms.
Fusion (Step 5) combines this with the ML outputs into overall_status / trust_score."""
from dataclasses import dataclass, field

from app.services.security.blocklist import Blocklist
from app.services.security.brands import OFFICIAL_FINANCIAL_BRANDS
from app.services.security.form_rules import FormResult, analyze_forms
from app.services.security.price_rules import analyze_price
from app.services.security.text_rules import TextResult, analyze_text, load_lexicon
from app.services.security.types import Signal
from app.services.security.url_rules import UrlResult, analyze_url

REASON_PRIORITY = [
    "TYPOSQUATTING_DOMAIN", "SENSITIVE_OTP_PIN_FORM", "BRAND_IMPERSONATION_TEXT", "DEPOSIT_REQUIRED",
    "OFF_PLATFORM_TRANSFER", "PRICE_ANOMALY_DEEP_DISCOUNT", "FOMO_URGENCY",
]


@dataclass
class SecurityResult:
    signals: list[Signal] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)       # public vocabulary, most important first
    reasons_vi: list[str] = field(default_factory=list)         # -> security_evaluation.reasons
    is_typosquatting: bool = False
    target_brand: str | None = None
    suspicious_fields: list[str] = field(default_factory=list)
    price_anomalous: bool = False
    discount_percent: float | None = None
    price_risk: int = 0
    soft_shield: bool = False
    url_points: int = 0
    form_points: int = 0
    text_points: int = 0
    official_brand: str | None = None
    blocklisted: bool = False
    scam_patterns: list[str] = field(default_factory=list)      # -> scam_evaluation.detected_patterns
    text_groups: dict[str, list[str]] = field(default_factory=dict)
    avoids_verification: bool = False
    domain: str | None = None                                   # registrable domain of the page URL


class SecurityEngine:
    def __init__(self, blocklist: Blocklist | None = None, lexicon: dict | None = None) -> None:
        self.blocklist = blocklist if blocklist is not None else Blocklist.load()
        self.lexicon = lexicon if lexicon is not None else load_lexicon()

    def evaluate_text(self, content: str) -> TextResult:
        return analyze_text(content, self.lexicon)

    def evaluate_page(
        self,
        *,
        url: str,
        page_text: str = "",
        html_snippet: str = "",
        price: float | None = None,
        market_ref_price: float | None = None,
        anomaly_discount: float = 0.60,
    ) -> SecurityResult:
        u: UrlResult = analyze_url(url, self.blocklist)
        visible = analyze_forms(html_snippet, None, official=True, brand_context=False).visible_text   # text only
        text = analyze_text(f"{page_text} {visible}", self.lexicon, official_brand=u.official_brand)
        if u.official_brand in OFFICIAL_FINANCIAL_BRANDS:   # the bank/wallet's own site: its wording is not a scam
            text = TextResult()
        form: FormResult = analyze_forms(
            html_snippet,
            u.parsed.registrable if u.parsed else None,
            official=bool(u.official_brand),
            brand_context=bool(u.brand_hit or text.brand_impersonation or u.blocklisted),
        )
        price_res = analyze_price(price, market_ref_price, anomaly_discount)

        signals = [*u.signals, *form.signals]
        if price_res.is_anomalous:
            signals.append(Signal(
                "PRICE_ANOMALY", "high", 35,
                f"Giá niêm yết thấp hơn {price_res.discount_percent}% so với giá tham chiếu thị trường",
                public_code="PRICE_ANOMALY_DEEP_DISCOUNT", evidence={"discount_percent": price_res.discount_percent}))

        codes = {s.public_code for s in signals if s.public_code} | set(text.patterns)
        brand_flag = bool(u.brand_hit or text.brand_impersonation)
        return SecurityResult(
            signals=signals,
            reason_codes=[c for c in REASON_PRIORITY if c in codes],
            reasons_vi=[s.reason_vi for s in signals],
            is_typosquatting=bool(u.brand_hit),
            target_brand=u.brand_hit or text.brand_impersonation,
            suspicious_fields=form.suspicious_fields,
            price_anomalous=price_res.is_anomalous,
            discount_percent=price_res.discount_percent,
            price_risk=price_res.risk,
            soft_shield=(not u.official_brand) and (u.blocklisted or (brand_flag and form.sensitive)),
            url_points=u.points,
            form_points=form.points,
            text_points=text.points,
            official_brand=u.official_brand,
            blocklisted=u.blocklisted,
            scam_patterns=text.patterns,
            text_groups=text.groups,
            avoids_verification=text.has_avoid_verify,
            domain=u.parsed.registrable if u.parsed else None,
        )
