# ShopSafe Copilot — Backend (`backend/`)

FastAPI service that both surfaces call: the **Web Live Sandbox** (Vercel) and the **Chrome Extension** (MV3).
It runs the team's two fine-tuned XLM-RoBERTa ONNX models, a deterministic Security Engine and an open-weights LLM,
and returns one verdict per page or message: status, trust score, evidence, real-buyer pros/cons and ready-to-copy actions.

| | URL |
|---|---|
| Backend API | `https://shopsafe-api.duckdns.org` (`/health`, interactive docs at `/docs`) |
| Web Live Sandbox | `https://shopsafe-copilot-web.vercel.app` |
| API contract | [`docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md`](../docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md) §5 |

---

## 1. How a request is analyzed

```
request ──► Security Engine (URL, form, text, price rules; <10 ms, no network)
        ──► Tier 1 ONNX models, run in parallel off the event loop
              • seeding_detector.onnx  on the reviews   (authentic / seeding)
              • scam_detector.onnx     on page_text     (clean / deposit_scam / off_platform_lure / impersonation)
        ──► Fusion  → overall_status, trust_score, soft_shield_active, reason_codes
        ──► Explanation: LLM (gpt-oss-120b via Groq) rewrites the wording; template if the LLM is slow, down or invalid
        ──► JSON response
```

- **The LLM never decides the verdict.** Status, scores, reason codes and action types come from the models and rules (spec §5.5).
  LLM output is validated (JSON schema, no invented URLs or phone numbers, no contradiction of the verdict) or replaced by the template.
- **Never an HTTP 500 because of the LLM.** 5 s per provider, 8 s total, circuit breaker, then the deterministic Vietnamese template
  with `"llm_fallback": true`.
- **Models down?** The Security Engine's rules still decide, so the API keeps answering.
- **Cache.** Identical evidence is answered from memory (1 h); the 4 demo scenarios are pre-run at startup, so judges clicking
  Tabs #1–#4 get instant answers without using LLM quota.

### Endpoints
| Method & path | Purpose |
|---|---|
| `POST /api/analyze-page` | Shopping / checkout page: URL, title, text, price, HTML form snippet, up to 50 reviews |
| `POST /api/analyze-text` | Social post, listing or chat message |
| `GET /health` | Liveness, which models are loaded, active LLM provider |

Errors always use `{"error": {"code", "message", "request_id"}}` (`422 INVALID_INPUT`, `413 PAYLOAD_TOO_LARGE`, `500 INTERNAL`).

---

## 2. Run locally

Python 3.12. The models (~1.1 GB) are downloaded once from Hugging Face.

**Windows (cmd)**
```
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
python scripts\download_models.py
uvicorn app.main:app --port 8000
```

**macOS / Linux**
```bash
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
python scripts/download_models.py
uvicorn app.main:app --port 8000
```

Open `http://localhost:8000/health` (both models `true` after ~10–40 s) and `http://localhost:8000/docs`.

- **LLM:** put your own Groq key in `.env` (`GROQ_API_KEY=...`). Without a key the backend still works and uses the template wording.
- **No models / frontend work only:** set `MOCK_MODE=true` to return the 4 verified scenario responses instantly.
- **Try a scenario:** `python scripts\send_scenario.py 3` (numbers 1–4).

### Tests
```
pytest
```
Unit tests (Security Engine, fusion, LLM chain and validation, schemas, CORS, error format), API contract tests for the
4 scenarios, resilience tests (LLM timeout / 429 → `200` with `llm_fallback: true`) and a prompt-injection test.
`tests/test_ml_parity.py` also checks the real ONNX models against the ML team's verified outputs
(`docs/demo-scenarios-verified.json`); it runs only when the models are downloaded. Tests never call a real LLM.

---

## 3. Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `MOCK_MODE` | `false` | Canned responses for the 4 scenarios; models not loaded |
| `LOAD_MODELS` | `true` | Load the ONNX models at startup |
| `MODEL_DIR` / `HF_REPO_ID` | `models/shopsafe-xlmr-onnx` / `dfuc1302/shopsafe-copilot-xlmr-onnx` | Where the models live / come from |
| `LLM_PROVIDERS` | `groq,template` | Order of explanation providers (`local,template` for Ollama in development) |
| `GROQ_API_KEY` | — | Groq key (keep it out of Git) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Primary LLM |
| `GROQ_FALLBACK_MODEL` | — | Optional second Groq model (separate rate limits) |
| `PREWARM_CACHE` | `true` | Pre-run the 4 demo scenarios at startup |
| `SEEDING_REVIEW_THRESHOLD` | `0.50` | P(seeding) at which a review is flagged |
| `SEEDING_PAGE_PERCENT_THRESHOLD` | `40` | % flagged reviews at which a page is "seeded" |
| `SCAM_HIGH_SCORE` / `SCAM_MEDIUM_SCORE` | `70` / `40` | Scam risk levels |
| `PRICE_ANOMALY_DISCOUNT` | `0.60` | Discount above which a price is anomalous |
| `RATE_LIMIT_PER_MINUTE` | `60` | Analysis requests per client IP per minute (`0` = off); extra requests get `429 RATE_LIMITED` |

All settings and their defaults are in `app/core/config.py`.

---

## 4. Deployment

Production runs on a **Google Cloud Compute Engine VM (Singapore, 8 GB RAM, static IP)** with Docker Compose:
the backend container plus **Caddy** for automatic HTTPS, behind the DuckDNS hostname. The Docker image downloads the models
at build time, so containers start without network downloads. Containers restart automatically, and an external monitor
checks `/health` every 5 minutes.

Step-by-step guide: [`deploy/DEPLOY.md`](deploy/DEPLOY.md). After every deploy:
```
python scripts\smoke_test.py https://shopsafe-api.duckdns.org
```
It checks health, all 4 scenarios, `/api/analyze-text`, CORS for Vercel and extension origins, and the error formats.

---

## 5. Security boundaries

- **No SSRF:** the backend never fetches user-supplied URLs; URL checks read the URL string only.
- **Untrusted text:** review, page and chat text reaches the LLM only inside a `<data>` block, and only reviews the seeding model
  judged authentic are sent.
- **Input limits:** 50 reviews, 4,000-character text, 20,000-character HTML (clipped, not rejected); request bodies over 1 MB → `413`.
- **CORS:** only the team's `https://shopsafe-*.vercel.app` sites, valid `chrome-extension://` IDs and `localhost`; no cookies.
- **Rate limit:** 60 analysis requests per IP per minute (`429` with `Retry-After`); `/health` is never limited.
- **Headers:** Caddy adds HSTS, `nosniff`, `Referrer-Policy` and `X-Frame-Options`; the web site sends a strict Content-Security-Policy (`web/vercel.json`).
- **Secrets:** `.env` files are git-ignored; only `.env.example` is committed.

---

## 6. Folder layout

```
backend/
├── app/
│   ├── api/                 # routes: /api/analyze-page, /api/analyze-text, /health
│   ├── core/                # settings, error format, reason-code vocabulary
│   ├── schemas/             # request/response models (the API contract)
│   ├── mock/                # MOCK_MODE responses for Scenarios #1–#4
│   └── services/
│       ├── ml/              # vendored ml/src/inference.py, loader, batching
│       ├── security/        # URL, form, text, price, review rules + brand allowlist + lexicon
│       ├── llm/             # Groq client, provider chain, cache, prompts, validation, template fallback
│       ├── fusion.py        # status and trust score rules
│       ├── orchestrator.py  # the pipeline
│       └── prewarm.py       # startup cache of the 4 demo scenarios
├── scripts/                 # download_models, check_ml, send_scenario, smoke_test, test_groq, update_blocklist
├── tests/                   # pytest suite + fixtures/demo-scenarios-verified.json
├── deploy/                  # Docker Compose, Caddyfile, VM setup, DEPLOY.md
├── Dockerfile
├── requirements.txt         # pinned runtime dependencies (no PyTorch)
└── requirements-dev.txt
```

---

## 7. Open-source models, data, libraries and AI tools (Contest Articles 11–12)

### Models
| Model | Role | License |
|---|---|---|
| `FacebookAI/xlm-roberta-base`, fine-tuned by the team into `seeding_detector.onnx` and `scam_detector.onnx` ([`dfuc1302/shopsafe-copilot-xlmr-onnx`](https://huggingface.co/dfuc1302/shopsafe-copilot-xlmr-onnx)) | Tier 1 classifiers | MIT (base model) |
| `openai/gpt-oss-120b` (open weights), served by Groq | Wording of explanations and messages only | Apache-2.0 |

### Data
Training data is documented in [`ml/README.md`](../ml/README.md) §5: UIT-ViSpamReviews (MIT), the Vietnamese SMS phishing
dataset by Tran Nguyen Thai Tuan & Le Hoang Khang (CC-BY-4.0, PII-anonymized) and synthetic examples with no real personal data.
The backend stores no user data and logs no page or review text.

### Backend libraries (`requirements.txt`)
| Library | License |
|---|---|
| FastAPI, Pydantic, pydantic-settings, ONNX Runtime, pytest | MIT |
| Uvicorn, Starlette, HTTPX, NumPy | BSD-3-Clause |
| Transformers, Tokenizers, SentencePiece, huggingface_hub | Apache-2.0 |

Deployment: Docker (Apache-2.0), Caddy (Apache-2.0), DuckDNS (free DNS service).
Optional phishing-domain blocklist: ChongLuaDao-Phishing-Blocklist (BSD-3-Clause); empty by default, see
`app/services/security/data/NOTICE-blocklist.md` if it is filled.

### AI tools used in development
- **Claude (Anthropic)** — coding assistant for the backend code, tests, deployment kit and the minimal web/extension demo;
  all code was run, tested and reviewed by the team.
