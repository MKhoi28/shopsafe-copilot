from fastapi import APIRouter, Request

from app.core.config import get_settings
from app.mock.selector import mock_analyze_page, mock_analyze_text
from app.schemas.request import AnalyzePageRequest, AnalyzeTextRequest
from app.schemas.response import AnalyzePageResponse, AnalyzeTextResponse

router = APIRouter()


@router.post("/api/analyze-page", response_model=AnalyzePageResponse)
async def analyze_page(payload: AnalyzePageRequest, request: Request):
    if get_settings().mock_mode:
        return mock_analyze_page(payload.url)
    return await request.app.state.service.analyze_page_data(
        url=payload.url, title=payload.title, page_text=payload.page_text, price=payload.price,
        market_ref_price=payload.market_ref_price, html_snippet=payload.html_snippet,
        reviews=[r.model_dump() for r in payload.reviews])


@router.post("/api/analyze-text", response_model=AnalyzeTextResponse)
async def analyze_text(payload: AnalyzeTextRequest, request: Request):
    if get_settings().mock_mode:
        return mock_analyze_text(payload.content)
    return await request.app.state.service.analyze_text_data(content=payload.content, context=payload.context)
