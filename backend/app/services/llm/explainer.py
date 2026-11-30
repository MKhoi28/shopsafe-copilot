"""Refines the deterministic template explanation with the LLM, with cache + single-flight.
The LLM only rewrites words: status, scores and action TYPES always come from fusion."""
import asyncio
import hashlib
import json
import logging
from dataclasses import replace

from app.services.llm.cache import TTLCache
from app.services.llm.chain import LLMChain
from app.services.llm.fallback import PATTERN_TITLES_VI, Explanation
from app.services.llm.prompts import PAGE_SYSTEM, TEXT_SYSTEM, build_user_prompt, clean_untrusted
from app.services.llm.validate import validate_page, validate_text
from app.services.security.brands import display_name

log = logging.getLogger("shopsafe.llm")
_SEVERITY = {"critical": 3, "high": 2, "medium": 1, "low": 0}


def _wanted(actions: list[dict], script: str | None = None) -> list[str]:
    out = []
    for a in actions:
        if a["type"] == "COPY_SELLER_INQUIRY":
            out.append("seller_inquiry")
        elif a["type"] == "COPY_REFUSAL_SCRIPT":
            out.append("refusal_script")
    if script is not None:
        out.append("counter_action_script")
    return out


def build_page_evidence(*, verdict, sec, reviews: dict | None, patterns: list[str], price, market_ref_price,
                        base: Explanation) -> dict:
    genuine = []
    for b in (reviews or {}).get("reviews_breakdown", []):
        if not b["is_seeding"] and b["comment"].strip():
            genuine.append({"rating": b["rating"], "comment": clean_untrusted(b["comment"], 300)})
    findings = [s.reason_vi for s in sorted(sec.signals, key=lambda s: -_SEVERITY[s.severity])][:5]
    return {
        "type": "product_page",
        "overall_status": verdict.status,
        "trust_score": verdict.trust_score,
        "domain": sec.domain,
        "official_domain_of": display_name(sec.official_brand) if sec.official_brand else None,
        "impersonated_brand": display_name(sec.target_brand) if sec.target_brand else None,
        "security_findings": findings,
        "scam": {"category": verdict.scam.category, "risk_score": verdict.scam.risk_score,
                 "patterns": [PATTERN_TITLES_VI[p] for p in patterns if p in PATTERN_TITLES_VI]},
        "seeding": ({"flagged": reviews["seeding_count"], "total": reviews["total_reviews"],
                     "percent": reviews["seeding_percentage"]} if reviews and reviews["total_reviews"] else None),
        "price": {"price": price, "market_ref_price": market_ref_price, "discount_percent": sec.discount_percent},
        "reviews_genuine": genuine[:15],
        "wanted": _wanted(base.actions),
    }


def build_text_evidence(*, status: str, risk_level: str, scam, patterns: list[str], content: str,
                        base: Explanation) -> dict:
    return {
        "type": "message",
        "overall_status": status,
        "risk_score": scam.risk_score,
        "risk_level": risk_level,
        "scam_category": scam.category,
        "patterns": [PATTERN_TITLES_VI[p] for p in patterns if p in PATTERN_TITLES_VI],
        "message_text": clean_untrusted(content, 1500),
        "wanted": _wanted([], base.counter_action_script),
    }


class Explainer:
    def __init__(self, chain: LLMChain, cache: TTLCache) -> None:
        self.chain, self.cache = chain, cache
        self._inflight: dict[str, asyncio.Future] = {}

    def active_provider(self) -> str:
        return self.chain.active_provider()

    async def aclose(self) -> None:
        await self.chain.aclose()

    def _key(self, kind: str, evidence: dict) -> str:
        raw = json.dumps({"k": kind, "e": evidence, "m": [c.model for c in self.chain.clients]},
                         sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def _get(self, kind: str, system: str, evidence: dict, validator):
        """Cache hit -> instant. Concurrent identical requests share one LLM call. Failures are never cached."""
        key = self._key(kind, evidence)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        pending = self._inflight.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        fut = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        value = None
        try:
            res = await self.chain.complete(system, build_user_prompt(evidence), lambda t: validator(t, evidence))
            if res is not None:
                value = res[0]
                self.cache.set(key, value)
        except Exception:                                    # never let the LLM break a request
            log.exception("explainer failed")
        finally:
            self._inflight.pop(key, None)
            fut.set_result(value)
        return value

    async def refine_page(self, evidence: dict, base: Explanation) -> tuple[Explanation, bool]:
        data = await self._get("page", PAGE_SYSTEM, evidence, validate_page)
        if not data:
            return base, False
        actions = []
        for a in base.actions:
            payload = a.get("payload")
            if a["type"] == "COPY_SELLER_INQUIRY" and data["seller_inquiry"]:
                payload = data["seller_inquiry"]
            elif a["type"] == "COPY_REFUSAL_SCRIPT" and data["refusal_script"]:
                payload = data["refusal_script"]
            actions.append({**a, "payload": payload})
        return replace(
            base,
            explanation=data["explanation"],
            authentic_summary=data["authentic_summary"] or base.authentic_summary,
            pros=data["pros"] or base.pros,
            cons=data["cons"] or base.cons,
            actions=actions,
        ), True

    async def refine_text(self, evidence: dict, base: Explanation) -> tuple[Explanation, bool]:
        data = await self._get("text", TEXT_SYSTEM, evidence, validate_text)
        if not data:
            return base, False
        script = data["counter_action_script"] or base.counter_action_script
        if base.counter_action_script is None:
            script = None                                    # no script wanted for this verdict
        return replace(base, explanation=data["explanation"], counter_action_script=script), True
