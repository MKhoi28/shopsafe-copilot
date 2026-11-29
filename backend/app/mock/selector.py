"""MOCK_MODE: canned responses for the 4 verified scenarios (design spec section 4) so Person 3 can integrate
before the real pipeline exists. Numbers such as trust_score are placeholders until Step 5 fusion."""
import copy
import json
from functools import lru_cache
from pathlib import Path

from app.utils.textnorm import unaccent

DATA = Path(__file__).parent / "data"

# (substring of the URL, file). Order matters.
_PAGE_RULES = [
    ("momo-khuyenmai-tet", "page_3_phishing.json"),
    ("serum-han-quoc", "page_2_seeding.json"),
    ("sony-wh-1000xm5", "page_1_safe.json"),
    ("iphone-16-pro-max", "page_4_deposit_scam.json"),
]


@lru_cache
def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def mock_analyze_page(url: str) -> dict:
    u = url.lower()
    for needle, fname in _PAGE_RULES:
        if needle in u:
            return copy.deepcopy(_load(fname))
    d = copy.deepcopy(_load("page_1_safe.json"))
    d.update(
        explanation="[MOCK] URL này không thuộc 4 kịch bản mẫu nên trả về kết quả an toàn mặc định.",
        trust_score=90,
        reason_codes=[],
    )
    d["review_evaluation"] = {
        "total_reviews": 0, "authentic_count": 0, "seeding_count": 0, "seeding_percentage": 0.0,
        "authentic_summary": "", "pros": [], "cons": [], "reviews_breakdown": [],
    }
    return d


def mock_analyze_text(content: str) -> dict:
    t = unaccent(content)
    if "coc" in t and "truoc" in t:
        return copy.deepcopy(_load("text_4_deposit_scam.json"))
    return {
        "overall_status": "SAFE", "risk_score": 3, "risk_level": "LOW", "scam_category": "clean",
        "llm_fallback": False, "detected_patterns": [],
        "explanation": "[MOCK] Không thấy dấu hiệu lừa đảo trong nội dung này.",
        "counter_action_script": None,
    }
