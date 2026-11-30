"""Vietnamese scam-language rules, accent-insensitive, with negation handling
("không yêu cầu đặt cọc" must NOT count as a deposit demand)."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.services.security.brands import OFFICIAL_BRAND_DOMAINS, keywords_for
from app.utils.textnorm import unaccent

LEXICON_PATH = Path(__file__).parent / "data" / "lexicon_vi.json"
_CLAUSE_BREAK = re.compile(r"[,.;:!?\n()\[\]]")
_NEGATORS = {"khong", "ko", "k", "chua", "chang", "dung", "mien", "khoi"}
PATTERN_ORDER = ["DEPOSIT_REQUIRED", "OFF_PLATFORM_TRANSFER", "FOMO_URGENCY", "BRAND_IMPERSONATION_TEXT"]


def load_lexicon(path: Path = LEXICON_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _negated(t: str, start: int, window: int = 3) -> bool:
    """True if one of the `window` words before `start`, inside the same clause, is a negator."""
    breaks = [m.end() for m in _CLAUSE_BREAK.finditer(t, 0, start)]
    segment = t[(breaks[-1] if breaks else 0):start]
    words = re.findall(r"[a-z0-9]+", segment)[-window:]
    return any(w in _NEGATORS for w in words)


def _hits(t: str, phrases: list[str], regexes: list[str]) -> list[str]:
    found: list[str] = []
    for p in phrases:
        rx = re.compile(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])")
        if any(not _negated(t, m.start()) for m in rx.finditer(t)):
            found.append(p)
    for rx_s in regexes:
        for m in re.finditer(rx_s, t):
            if not _negated(t, m.start()):
                found.append(m.group(0).strip())
                break
    return found


@dataclass
class TextResult:
    patterns: list[str] = field(default_factory=list)          # public codes, stable order
    groups: dict[str, list[str]] = field(default_factory=dict)  # group id -> matched phrases
    points: int = 0
    brand_impersonation: str | None = None                      # brand key if a brand is imitated in the text

    @property
    def has_avoid_verify(self) -> bool:
        return "AVOID_VERIFY" in self.groups


def analyze_text(text: str, lexicon: dict, official_brand: str | None = None) -> TextResult:
    res = TextResult()
    t = unaccent(text or "")
    if not t.strip():
        return res
    pts = 0
    codes: set[str] = set()
    for g in lexicon["groups"]:
        hits = _hits(t, g["phrases"], g.get("regex", []))
        if len(hits) >= g.get("min_hits", 1):
            res.groups[g["id"]] = hits
            pts += g["points"]
            if g.get("public_code"):
                codes.add(g["public_code"])

    lure = lexicon["brand_lures"]
    lure_hits = _hits(t, lure["phrases"], [])
    if len(lure_hits) >= lure["min_hits"]:
        for brand in OFFICIAL_BRAND_DOMAINS:
            if brand == official_brand:
                continue
            if any(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", t) for kw in keywords_for(brand)):
                res.brand_impersonation = brand
                res.groups["BRAND_LURE"] = lure_hits
                pts += lure["points"]
                codes.add("BRAND_IMPERSONATION_TEXT")
                break
    res.patterns = [c for c in PATTERN_ORDER if c in codes]
    res.points = min(100, pts)
    return res
