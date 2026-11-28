"""Request model for POST /api/analyze-page.

TODO (Step 2): replace with the exact contract from the master design spec
(docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md) and
docs/demo-scenarios-verified.json. extra="allow" keeps us tolerant until it is frozen.
"""
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class AnalyzePageRequest(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    url: str
    title: str = ""
    page_text: str = ""
    content: str = ""                      # scenario #4 (social post) may send "content"
    price: float | None = None
    market_ref_price: float | None = Field(
        default=None,
        validation_alias=AliasChoices("market_ref_price", "market_price_ref"),
    )
    html_snippet: str = ""
    reviews: list[dict] = Field(default_factory=list)   # TODO: exact keys per review (ask Person 1/3)
