"""Parse and sanity-check LLM output. Anything suspicious returns None, so the chain moves on / the template is used."""
import json
import re

from app.services.security.text_rules import _negated
from app.utils.textnorm import unaccent

_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_LONG_NUMBER = re.compile(r"\d[\d .\-]{7,}\d")
_BAD_WHEN_SAFE = ("lua dao", "gia mao", "phishing")
_BAD_WHEN_DANGEROUS = ("trang nay an toan", "shop an toan", "dang tin cay", "co the tin tuong", "khong co van de")
DANGEROUS = {"HIGH_RISK_SCAM", "CRITICAL_PHISHING"}
# Field names and enum codes the model sometimes copies from the evidence; users must never see them.
_INTERNAL = re.compile(r"\b(?:SAFE|SUSPICIOUS_SEEDING|HIGH_RISK_SCAM|CRITICAL_PHISHING|overall_status|trust_score|risk_score|reviews_genuine|seeding_percentage)\b")


def parse_json(text: str) -> dict | None:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _leaks(text: str, blob: str, blob_digits: str) -> bool:
    """True if the text contains a URL or a phone/account-like number the model was never given."""
    if any(u.lower().rstrip(".,)") not in blob for u in _URL.findall(text)):
        return True
    for m in _LONG_NUMBER.findall(text):
        digits = re.sub(r"\D", "", m)
        if len(digits) >= 9 and digits not in blob_digits:
            return True
    return False


def _contradicts(explanation: str, status: str) -> bool:
    t = unaccent(explanation)
    needles = _BAD_WHEN_SAFE if status == "SAFE" else _BAD_WHEN_DANGEROUS if status in DANGEROUS else ()
    for n in needles:
        for m in re.finditer(re.escape(n), t):
            if not _negated(t, m.start(), window=6):        # "không phát hiện dấu hiệu lừa đảo" is fine
                return True
    return False


def _str(v, limit: int) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str):
        return None
    v = " ".join(v.split())
    return v[:limit] if v else None


def _str_list(v, n: int, limit: int) -> list[str]:
    if not isinstance(v, list):
        return []
    out = []
    for x in v:
        s = _str(x, limit)
        if s and s not in out:
            out.append(s)
    return out[:n]


def validate_page(text: str, evidence: dict) -> dict | None:
    d = parse_json(text)
    if d is None:
        return None
    explanation = _str(d.get("explanation"), 700)
    if not explanation or _contradicts(explanation, evidence["overall_status"]):
        return None
    has_genuine = bool(evidence.get("reviews_genuine"))
    out = {
        "explanation": explanation,
        "authentic_summary": (_str(d.get("authentic_summary"), 300) or "") if has_genuine else "",
        "pros": _str_list(d.get("pros"), 3, 120) if has_genuine else [],     # never from seeded/unknown reviews
        "cons": _str_list(d.get("cons"), 3, 120) if has_genuine else [],
        "seller_inquiry": _str(d.get("seller_inquiry"), 400),
        "refusal_script": _str(d.get("refusal_script"), 300),
    }
    return None if _any_leak(out, evidence) else out


def validate_text(text: str, evidence: dict) -> dict | None:
    d = parse_json(text)
    if d is None:
        return None
    explanation = _str(d.get("explanation"), 600)
    if not explanation or _contradicts(explanation, evidence["overall_status"]):
        return None
    out = {"explanation": explanation, "counter_action_script": _str(d.get("counter_action_script"), 300)}
    return None if _any_leak(out, evidence) else out


def _any_leak(out: dict, evidence: dict) -> bool:
    if any(isinstance(s, str) and _INTERNAL.search(s) for v in out.values() for s in (v if isinstance(v, list) else [v])):
        return True
    blob = json.dumps(evidence, ensure_ascii=False).lower()
    digits = re.sub(r"\D", "", blob)
    strings = []
    for v in out.values():
        strings.extend(v if isinstance(v, list) else [v])
    return any(isinstance(s, str) and s and _leaks(s, blob, digits) for s in strings)
