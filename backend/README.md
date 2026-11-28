---
title: ShopSafe Backend
sdk: docker
app_port: 7860
---

# ShopSafe Copilot: Backend (FastAPI)

## Run locally
```bash
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
python scripts/download_models.py        # ~1 GB, once
uvicorn app.main:app --reload --port 8000
curl http://localhost:8000/health
pytest
```

## Build order
- [x] Step 1: structure, config, health, CORS, error format, request validation
- [ ] Step 2: contract + mock mode from `docs/demo-scenarios-verified.json`
- [ ] Step 3: load ONNX models, benchmark
- [ ] Step 4: Security Engine
- [ ] Step 5: fusion + soft shield
- [ ] Step 6: orchestrator + `/api/analyze-page`
- [ ] Step 7: LLM chain + cache + fallback
- [ ] Step 8: deploy (HF Space) + keep-alive
