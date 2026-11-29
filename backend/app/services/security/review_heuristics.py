"""Advisory review signals that do NOT override Person 1's classifier: near-duplicate and generic-praise reviews."""
import re
from dataclasses import dataclass, field

from app.utils.textnorm import unaccent

GENERIC_PRAISE = {"tot", "dep", "ok", "good", "shop tot", "hang dep", "ung ho", "5 sao", "tuyet voi", "hai long",
                  "sieu tot", "rat tot", "hang ok", "ok shop"}


@dataclass
class ReviewHeuristics:
    duplicate_indices: set[int] = field(default_factory=set)
    generic_indices: set[int] = field(default_factory=set)

    def duplicate_ratio(self, total: int) -> float:
        return round(len(self.duplicate_indices) / total, 3) if total else 0.0


def _shingles(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", unaccent(text))
    if len(words) < 3:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}


def analyze_reviews(comments: list[str], jaccard: float = 0.8) -> ReviewHeuristics:
    res = ReviewHeuristics()
    sh = [_shingles(c) for c in comments]
    for i in range(len(comments)):
        for j in range(i + 1, len(comments)):
            if not sh[i] or not sh[j]:
                continue
            if len(sh[i] & sh[j]) / len(sh[i] | sh[j]) >= jaccard:
                res.duplicate_indices.update((i, j))
    for i, c in enumerate(comments):
        if re.sub(r"[^a-z0-9 ]", "", unaccent(c)).strip() in GENERIC_PRAISE:
            res.generic_indices.add(i)
    return res
