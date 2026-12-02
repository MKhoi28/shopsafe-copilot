"""Step 6: the real pipeline.
  security (sync, <10 ms)  +  ML (seeding on reviews, scam on page_text; run concurrently, off the event loop)
  -> fusion -> explanation (template now; Step 7 puts the LLM in front of the template) -> response dict.
Zero-500 rule: if a model is unavailable we degrade to rules-only instead of failing."""
import asyncio
import logging

from app.services.fusion import CATEGORY_TO_CODE, ScamView, fuse_page, fuse_text, ordered_codes, reconcile_scam
from app.services.llm.explainer import build_page_evidence, build_text_evidence
from app.services.llm.fallback import build_page_explanation, build_text_explanation

log = logging.getLogger("shopsafe.pipeline")

EMPTY_REVIEWS = {
    "total_reviews": 0, "authentic_count": 0, "seeding_count": 0, "seeding_percentage": 0.0,
    "authentic_summary": "", "pros": [], "cons": [], "reviews_breakdown": [],
}


async def _none():
    return None


def _as_dict(pred):
    if pred is None:
        return None
    to_dict = getattr(pred, "to_dict", None)
    return to_dict() if callable(to_dict) else pred


class AnalysisService:
    def __init__(self, ml, security, cfg, explainer=None) -> None:
        self.ml, self.security, self.cfg, self.explainer = ml, security, cfg, explainer

    async def _safe(self, name: str, coro):
        try:
            return await coro
        except Exception as exc:                     # model not loaded / ONNX error: degrade, never 500
            log.warning("%s unavailable, using rules only: %s", name, exc)
            return None

    async def _refine(self, coro, base):
        try:
            return await coro
        except Exception as exc:                     # the LLM must never break a request
            log.warning("explainer failed, using template: %s", exc)
            return base, False

    # ------------------------------------------------------------------ /api/analyze-page
    async def analyze_page_data(self, *, url: str, title: str = "", page_text: str = "", price=None,
                                market_ref_price=None, html_snippet: str = "", reviews=()) -> dict:
        cfg = self.cfg
        reviews = list(reviews)
        sec = self.security.evaluate_page(
            url=url, page_text=page_text, html_snippet=html_snippet, price=price,
            market_ref_price=market_ref_price, anomaly_discount=cfg.price_anomaly_discount)

        ml_reviews, ml_scam = await asyncio.gather(
            self._safe("seeding model", self.ml.analyze_reviews(reviews, cfg.seeding_review_threshold)) if reviews else _none(),
            self._safe("scam model", self.ml.predict_scam(page_text)) if page_text.strip() else _none(),
        )
        ml_scam = _as_dict(ml_scam)

        scam = reconcile_scam(ml_scam, sec.text_groups, sec.text_points, official_brand=sec.official_brand)
        verdict = fuse_page(sec, scam, ml_reviews, cfg)
        patterns = ordered_codes(sec.scam_patterns, [CATEGORY_TO_CODE[scam.category]] if scam.category in CATEGORY_TO_CODE else [])
        exp = build_page_explanation(verdict, sec, ml_reviews, patterns)
        llm_used = False
        if self.explainer is not None:
            evidence = build_page_evidence(verdict=verdict, sec=sec, reviews=ml_reviews, patterns=patterns,
                                           price=price, market_ref_price=market_ref_price, base=exp)
            exp, llm_used = await self._refine(self.explainer.refine_page(evidence, exp), exp)

        if ml_reviews:
            review_eval = {**ml_reviews, "authentic_summary": exp.authentic_summary, "pros": exp.pros, "cons": exp.cons}
        elif reviews:
            review_eval = {**EMPTY_REVIEWS, "authentic_summary": "Chưa phân tích được bình luận (mô hình chưa sẵn sàng)."}
        else:
            review_eval = dict(EMPTY_REVIEWS)

        codes = ordered_codes(sec.reason_codes, patterns, ["HIGH_SEEDING_RATIO"] if verdict.seeding_flagged else [])
        return {
            "overall_status": verdict.status,
            "trust_score": verdict.trust_score,
            "llm_fallback": not llm_used,              # true = template wording (LLM off, slow, rate-limited or invalid)
            "explanation": exp.explanation,
            "security_evaluation": {
                "is_typosquatting": sec.is_typosquatting,
                "target_brand": sec.target_brand,
                "suspicious_fields": sec.suspicious_fields,
                "price_anomaly": {"is_anomalous": sec.price_anomalous, "discount_percent": sec.discount_percent},
                "soft_shield_active": sec.soft_shield,
                "reasons": sec.reasons_vi,
            },
            "scam_evaluation": {
                "scam_category": scam.category, "risk_score": scam.risk_score, "detected_patterns": patterns},
            "review_evaluation": review_eval,
            "suggested_actions": exp.actions,
            "reason_codes": codes,
        }

    # ------------------------------------------------------------------ /api/analyze-text
    async def analyze_text_data(self, *, content: str, context: str = "") -> dict:
        cfg = self.cfg
        tr = self.security.evaluate_text(content)
        ml_scam = _as_dict(await self._safe("scam model", self.ml.predict_scam(content)))
        scam = reconcile_scam(ml_scam, tr.groups, tr.points)
        status, level = fuse_text(scam, cfg)
        patterns = ordered_codes(tr.patterns, [CATEGORY_TO_CODE[scam.category]] if scam.category in CATEGORY_TO_CODE else [])
        exp = build_text_explanation(status, scam, patterns)
        llm_used = False
        if self.explainer is not None:
            evidence = build_text_evidence(status=status, risk_level=level, scam=scam, patterns=patterns,
                                           content=content, base=exp)
            exp, llm_used = await self._refine(self.explainer.refine_text(evidence, exp), exp)
        return {
            "overall_status": status,
            "risk_score": scam.risk_score,
            "risk_level": level,
            "scam_category": scam.category,
            "llm_fallback": not llm_used,
            "detected_patterns": patterns,
            "explanation": exp.explanation,
            "counter_action_script": exp.counter_action_script,
        }
