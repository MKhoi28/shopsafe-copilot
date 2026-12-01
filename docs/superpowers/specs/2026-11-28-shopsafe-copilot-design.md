# ShopSafe Copilot: System Architecture & Technical Design Specification

- **Project Name:** ShopSafe Copilot
- **Contest:** MoMo Tech Contest 2026 (Theme: *Imagine the Future Workspace — Human Centered. AI Powered*)
- **Target Tracks:**
  - **Topic 1:** AI Assistants (Shopping Assistant — understanding context, filtering noise, and acting on the user's behalf)
  - **Topic 3:** Anti-fraud (Proactive scam & phishing detection before money or credentials are lost)
- **Target Delivery:** Preliminary Round Deadline — 23:59:59, December 03, 2026 (must remain online 24/7 through Finals on December 11, 2026)
- **Repository:** `https://github.com/MKhoi28/shopsafe-copilot.git`
- **Team Size:** 3 members (ML / Backend & Security / Frontend & Extension)
- **Revision (30/11/2026):** updated to the implemented backend: hosting (Azure VM instead of Hugging Face Spaces), LLM model (`openai/gpt-oss-120b`), API additions (`reason_codes`, error format), fusion rules and backend layout. ML sections are unchanged.

---

## 1. Executive Summary & Core Value Proposition

Online shopping in Vietnam faces two major trust crises:
1. **Deceptive Commerce:** Pervasive fake reviews, seeding bots, and artificial rating inflation prevent buyers from knowing the real quality of products.
2. **Financial Fraud:** Phishing payment gateways impersonating e-wallets/banks (typosquatting domains) and social commerce deposit scams ("lừa cọc hàng") trick users into transferring money or leaking OTPs before they have time to verify.

**ShopSafe Copilot** provides an in-browser AI co-pilot that:
- Runs directly alongside the browsing and shopping experience.
- Filters out review seeding and extracts unbiased pros/cons strictly from authentic buyer feedback.
- Acts proactively on the user's behalf (generating seller verification questions and polite deposit-refusal scripts).
- Activates a **"Soft Shield"** at the exact moment of checkout to stop phishing credential harvesting and deposit theft before payment executes.

---

## 2. Dual-Surface Architecture (Shared Core)

To guarantee zero-friction online judging (judges test immediately via one public link without installing `.zip` extensions) while proving real-world browser integration, both surfaces share a single Backend AI Core and unified Side Panel UI design:

```
                  ┌──────────────────────────────────────────────────────────┐
                  │                  FastAPI AI Core Backend                 │
                  │  (Google Cloud e2-standard-2 — Docker + Caddy HTTPS, 8GB)  │
                  │                                                          │
                  │  ┌──────────────────────────┐  ┌──────────────────────┐  │
                  │  │ Tier 1: XLM-RoBERTa ONNX │  │ Tier 2: Security     │  │
                  │  │ (Embedding-INT8, CPU)    │  │ Engine + Open LLM    │  │
                  │  └──────────────────────────┘  └──────────────────────┘  │
                  └────────────────────────────┬─────────────────────────────┘
                                               │ REST API (JSON + CORS)
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
          ┌─────────────────────────┐                     ┌─────────────────────────┐
          │  Web Live Sandbox (Web) │                     │ Chrome Extension (MV3)  │
          │   Hosted on Vercel      │                     │ Side Panel + Content    │
          │  (Primary Judging Link) │                     │ Script on live sites    │
          └─────────────────────────┘                     └─────────────────────────┘
```

1. **Surface 1: Web Live Sandbox (`web/`) — Primary Judging Surface**
   - Public Next.js 14 (App Router) + Tailwind CSS web application deployed on **Vercel**.
   - Interactive browser frame featuring **4 one-click realistic Vietnamese scenarios** plus **Tab #5 (Custom Playground)** where judges can enter any URL, product listing text, review list, or chat snippet to test live.
   - Embedded responsive Side Panel UI matching the Chrome Extension experience.
2. **Surface 2: Chrome Extension (`extension/`) — Production Surface**
   - Chrome Manifest V3 extension (`sidePanel` + `content_scripts` + `activeTab`).
   - Content script inspects live DOM (URL, page text, forms, review nodes) and injects the **"Soft Shield"** overlay when `soft_shield_active: true`.
   - Side Panel calls the exact same FastAPI endpoints as the Web Live Sandbox.

---

## 3. Two-Tier AI Architecture & Model Distribution (Cost: $0 / 24/7)

### Tier 1: Fine-Tuned Open-Source Specialist Models (`xlm-roberta-base` → ONNX, embedding-only INT8)
- **Locked Base Model:** **`xlm-roberta-base`** (SentencePiece subword tokenizer via Hugging Face `AutoTokenizer`, `max_length=512`).
  - *Why `xlm-roberta-base`:* Requires **zero external Vietnamese word-segmentation libraries** (eliminating ML↔Backend preprocessing mismatch), natively supports 512-token context for longer listings/chats, and handles unaccented Vietnamese, teencode, and mixed EN-VI tokens (e.g., `"ck coc 500k"`, `"link otp momo"`, `"ship cod"`) reliably.
- **Training & Export Setup:**
  - Fine-tuned using PyTorch + Hugging Face `transformers`, then exported and quantized via **Selective Embedding-Only QUInt8 (`per_channel=True`)** (`510.5 MB` per model, `100.0%` PyTorch label parity) using `onnxruntime.quantization`.
  - Two focused models loaded on CPU inside the backend container (Google Cloud `e2-standard-2`, 8GB RAM, `--workers 1`; combined artifact size `~1.02 GB` on disk):
    1. **`seeding_detector.onnx`** — Binary classifier (`authentic` vs `seeding`) run in batch across page reviews, outputting `is_seeding` (bool) and `confidence` (0.0–1.0) per review.
    2. **`scam_detector.onnx`** — Multi-class classifier (`clean`, `deposit_scam`, `off_platform_lure`, `impersonation`) run on listing/chat text, outputting `scam_category` and `risk_score` (0–100).
- **Model Artifact Distribution (`.gitignore` Compliance):**
  - `.gitignore` intentionally blocks `*.onnx`, `*.pt`, `*.pth` from GitHub to prevent oversized commits.
  - Member 1 publishes both quantized `.onnx` models + tokenizer files to a public **Hugging Face Hub Model Repository** (`dfuc1302/shopsafe-copilot-xlmr-onnx`).
  - Member 2's `backend/` Dockerfile downloads and caches these artifacts via `huggingface_hub.snapshot_download()` (`backend/scripts/download_models.py`) at image build time so the running container starts cleanly offline with zero startup download lag.

### Tier 2: Deterministic Security Engine + Open-Source LLM Copilot Agent
- **Heuristic Security Engine (Deterministic, <5ms latency):**
  - **Typosquatting & Brand Impersonation Detector:** Normalizes domain/registrable root and checks edit distance + brand keyword presence against an official Vietnamese fintech/e-commerce allowlist (`momo.vn`, `shopee.vn`, `lazada.vn`, `tiki.vn`, major VN bank domains). Flags lookalikes such as `momo-khuyenmai-tet.xyz` or `pay-momo-secure.top`.
  - **DOM & Form Inspection Rules:** Parses `html_snippet` (from Sandbox or Extension content script) to detect `<input>` fields collecting `password`, `otp`, `pin`, or card CVV submitting to unverified origins.
  - **Pricing Anomaly Detector:** When both `price` and `market_ref_price` are present, flags discounts exceeding **60%** below reference market value as high-risk lure signals.
- **Open-Source LLM Agent (Synthesis & Proactive Actions):**
  - Uses the hosted open-weights LLM **`openai/gpt-oss-120b`** (Apache-2.0) via **Groq Free Tier** (`reasoning_effort: low`), with an optional second Groq model (`GROQ_FALLBACK_MODEL`, separate rate limits) and the deterministic Vietnamese template as the final fallback.
  - The LLM never changes `overall_status`, scores, reason codes or action types; it only rewrites wording. Its output is validated (JSON schema, no invented URLs or phone numbers, no contradiction of the verdict) or discarded in favour of the template.
  - Receives structured JSON outputs from Tier 1 ONNX models + Security Engine + filtered authentic reviews to generate:
    - Plain-Vietnamese risk explanation citing concrete detected evidence.
    - Unbiased `pros[]` and `cons[]` summarized strictly from non-seeding reviews.
    - Ready-to-copy proactive messages (`COPY_SELLER_INQUIRY` or `COPY_REFUSAL_SCRIPT`).

### Production Hosting Lock-In
- **Backend (`backend/`):** **Google Cloud Compute Engine (`e2-standard-2` — 2 vCPU, 8 GB RAM, `asia-southeast1` Singapore, Free Trial $300 credit)**, running Docker Compose (FastAPI container + Caddy with automatic HTTPS) at live domain **`https://shopsafe-api.duckdns.org`** (static IP `34.142.244.237`). Deploy kit and guide: `backend/deploy/` (`DEPLOY.md`).
  - *Why not Hugging Face Spaces:* Docker Spaces on CPU Basic now require a paid plan. Render/Koyeb free tiers (512 MB RAM) cannot hold two ~535 MB ONNX models.
  - *Interim (30/11–01/12):* served from a team laptop through a Cloudflare quick tunnel for integration testing only. The final hostname is fixed before the extension `.zip` is built.
  - *Uptime:* containers restart automatically; an external monitor pings `/health` every 5 minutes until 11/12.
- **Web Sandbox (`web/`):** **Vercel (Hobby/Free Tier)** — global CDN, HTTPS, instant preview deploys.

---

## 4. Standardized Evaluation Scenarios (Web Live Sandbox)

| Tab | Scenario Name | Target Track | `overall_status` | Core System Behavior |
|:---|:---|:---|:---|:---|
| **#1** | **Authorized Electronics Store** *(Sony WH-1000XM5)* | Topic 1 (Shopping Assistant) | `SAFE` (Trust ~95/100) | Validates official domain, verifies >95% authentic reviews, summarizes real pros/cons, checkout stays unblocked. |
| **#2** | **Cosmetics Shop with Seeded Reviews** *(Serum 5★ ảo)* | Topic 1 (Shopping Assistant) | `SUSPICIOUS_SEEDING` | `seeding_detector.onnx` flags ~80%+ bot/template reviews, dims fake reviews in UI, summarizes hidden authentic complaints, generates seller verification message. |
| **#3** | **Phishing Payment Gateway** *(`momo-khuyenmai-tet.xyz`)* | Topic 3 (Anti-fraud) | `CRITICAL_PHISHING` | Security Engine catches brand typosquatting + unauthorized OTP input field; triggers **Soft Shield** overlay blocking form interaction; explains evidence + safe exit CTA. |
| **#4** | **Social Commerce Deposit Scam** *(iPhone 16 giá 8tr cọc trước)* | Topic 1 + Topic 3 (Hybrid) | `HIGH_RISK_SCAM` | `scam_detector.onnx` + price anomaly detect FOMO urgency + off-platform deposit pressure (risk ~92%); generates polite deposit-refusal reply script. |
| **#5** | **Custom Playground** | Free Live Test | Dynamic | Judges enter any custom URL, listing text, price, or reviews/chat snippet to run real-time Tier 1 + Tier 2 analysis. |

---

## 5. API Contract Specifications

All endpoints live under **`https://shopsafe-api.duckdns.org`** (`/api/analyze-page`, `/api/analyze-text`, `/health`) and communicate via `application/json`.

### Shared Enum Definitions
- `overall_status`: `"SAFE" | "SUSPICIOUS_SEEDING" | "HIGH_RISK_SCAM" | "CRITICAL_PHISHING"`
- `scam_category`: `"clean" | "deposit_scam" | "off_platform_lure" | "impersonation"`
- `risk_level`: `"LOW" | "MEDIUM" | "HIGH" | "CRITICAL"`
- `suggested_actions[].type`: `"BLOCK_AND_RETURN" | "COPY_SELLER_INQUIRY" | "COPY_REFUSAL_SCRIPT" | "REPORT_SCAM"`

### 5.1 `POST /api/analyze-page`
Analyzes a shopping or checkout page from either the Web Sandbox or the Chrome Extension.

- **Request Body:**
  - `url` (`string`, **required**)
  - `title` (`string`, optional, default `""`)
  - `page_text` (`string`, optional, default `""`, max 4,000 chars)
  - `price` (`number | null`, optional, default `null`, VND)
  - `market_ref_price` (`number | null`, optional, default `null`, VND)
  - `html_snippet` (`string`, optional, default `""`, max 20,000 chars)
  - `reviews` (`array`, optional, default `[]`, max 50 items)

```json
{
  "url": "https://shop-mypham-giare.vn/serum-han-quoc",
  "title": "Serum dưỡng trắng Hàn Quốc chính hãng - Giảm 75%",
  "page_text": "Hàng nhập khẩu chính hãng, đặt cọc trước giữ suất khuyến mãi hôm nay.",
  "price": 199000,
  "market_ref_price": 850000,
  "html_snippet": "<form action='/checkout'><button type='submit'>Mua ngay</button></form>",
  "reviews": [
    {"author": "minh_99", "rating": 5, "comment": "Giao hàng nhanh đóng gói cẩn thận 10/10"},
    {"author": "lan_tran", "rating": 2, "comment": "Chất serum lỏng, nắp bị rỉ dầu khi nhận hàng"}
  ]
}
```

- **Response Body (`200 OK`):**
```json
{
  "overall_status": "SUSPICIOUS_SEEDING",
  "trust_score": 38,
  "llm_fallback": false,
  "explanation": "Phát hiện 50% bình luận có mẫu seeding lặp lại và mức giá giảm sâu bất thường (76.6%). Đánh giá từ người mua thật phản ánh chất lượng bao bì kém.",
  "security_evaluation": {
    "is_typosquatting": false,
    "target_brand": null,
    "suspicious_fields": [],
    "price_anomaly": {
      "is_anomalous": true,
      "discount_percent": 76.6
    },
    "soft_shield_active": false,
    "reasons": [
      "Giá niêm yết thấp hơn 76.6% so với giá tham chiếu thị trường"
    ]
  },
  "scam_evaluation": {
    "scam_category": "deposit_scam",
    "risk_score": 68,
    "detected_patterns": ["DEPOSIT_REQUIRED"]
  },
  "review_evaluation": {
    "total_reviews": 2,
    "authentic_count": 1,
    "seeding_count": 1,
    "seeding_percentage": 50.0,
    "authentic_summary": "Người mua thật phản ánh serum lỏng và bị rỉ nắp khi vận chuyển.",
    "pros": [],
    "cons": ["Chất serum lỏng hơn mô tả", "Nắp chai dễ bị rỉ khi giao hàng"],
    "reviews_breakdown": [
      {"index": 0, "author": "minh_99", "rating": 5, "comment": "Giao hàng nhanh đóng gói cẩn thận 10/10", "is_seeding": true, "confidence": 0.91},
      {"index": 1, "author": "lan_tran", "rating": 2, "comment": "Chất serum lỏng, nắp bị rỉ dầu khi nhận hàng", "is_seeding": false, "confidence": 0.88}
    ]
  },
  "suggested_actions": [
    {
      "type": "COPY_SELLER_INQUIRY",
      "label": "Soạn câu hỏi kiểm chứng shop",
      "payload": "Shop cho mình xin video quay trực tiếp sản phẩm, tem phụ nhập khẩu và cam kết đổi trả nếu bị rỉ nắp được không?"
    }
  ],
  "reason_codes": ["HIGH_SEEDING_RATIO", "DEPOSIT_REQUIRED", "PRICE_ANOMALY_DEEP_DISCOUNT"]
}
```

- **Field notes:**
  - `reason_codes` (additive): public codes from §5.4, most important first, for badges/icons. The full Vietnamese sentences are in `security_evaluation.reasons[]` and `explanation`.
  - `confidence` is the probability of the predicted label: `is_seeding: true` → P(seeding), `false` → P(authentic).
  - `llm_fallback: true` means the wording comes from the deterministic template (LLM off, slow, rate-limited or invalid). Status and scores are identical either way.
  - Scam model input is `page_text` only (this reproduces the ML team's verified outputs).

### 5.2 `POST /api/analyze-text`
Analyzes social media posts, marketplace ads, or seller chat transcripts.

- **Request Body:**
```json
{
  "content": "Bán gấp iPhone 16 Pro giá 8 triệu, đang có 3 người hỏi, bạn cọc trước 500k vào STK cá nhân để mình giữ máy rồi ship tận nơi nhé.",
  "context": "social_chat"
}
```

- **Response Body (`200 OK`):**
```json
{
  "overall_status": "HIGH_RISK_SCAM",
  "risk_score": 94,
  "risk_level": "HIGH",
  "scam_category": "deposit_scam",
  "llm_fallback": false,
  "detected_patterns": ["FOMO_URGENCY", "DEPOSIT_REQUIRED", "OFF_PLATFORM_TRANSFER"],
  "explanation": "Tin nhắn xuất hiện đủ 3 dấu hiệu lừa cọc kinh điển: giá rẻ bất thường, tạo áp lực có nhiều người mua và yêu cầu chuyển cọc vào tài khoản cá nhân.",
  "counter_action_script": "Mình chỉ giao dịch trực tiếp kiểm tra máy rồi thanh toán đủ, hoặc đặt qua sàn có bảo vệ người mua. Mình không chuyển cọc trước nhé."
}
```

### 5.3 `GET /health`
Returns liveness, loaded ONNX models, and active LLM provider status:
```json
{
  "status": "ok",
  "models_loaded": {
    "seeding_detector": true,
    "scam_detector": true
  },
  "llm_provider": "groq",
  "uptime_seconds": 1420,
  "mock_mode": false,
  "version": "0.2.0"
}
```
`llm_provider` is `groq`, `local` (dev only) or `template` (no LLM reachable). `status` is `degraded` while a model is not loaded. `mock_mode` and `version` are additive.

### 5.4 Reason Code Vocabulary (agreed with ML & Frontend, 28/11)
Backend returns both the code (for badges) and full Vietnamese text (`security_evaluation.reasons[]`, `explanation`).

| Code | Vietnamese message |
|:---|:---|
| `TYPOSQUATTING_DOMAIN` | Tên miền giả mạo thương hiệu chính thức (dấu hiệu web phishing). |
| `SENSITIVE_OTP_PIN_FORM` | Biểu mẫu thu thập trái phép thông tin nhạy cảm (Mật khẩu / Mã PIN / OTP / CVV). |
| `PRICE_ANOMALY_DEEP_DISCOUNT` | Giá bán thấp bất thường (>60%) so với mặt bằng giá thị trường. |
| `DEPOSIT_REQUIRED` | Yêu cầu chuyển khoản đặt cọc trước khi nhận hàng. |
| `FOMO_URGENCY` | Tạo áp lực khan hiếm giả và thúc ép chuyển tiền gấp. |
| `OFF_PLATFORM_TRANSFER` | Dụ dỗ kéo người mua ra ngoài sàn (Zalo / chuyển khoản cá nhân) để né bảo vệ người mua. |
| `BRAND_IMPERSONATION_TEXT` | Nội dung mạo danh thông báo trúng thưởng / khóa tài khoản của ví điện tử hoặc ngân hàng. |
| `HIGH_SEEDING_RATIO` | Tỷ lệ bình luận seeding / buff đơn 5 sao rập khuôn cao bất thường. |

### 5.5 Fusion Rules (how `overall_status` and `trust_score` are decided)
Thresholds from the ML team (28/11); final values are backend config.
- **Tier 1 thresholds:** a review is seeding if `P(seeding) >= 0.50`; a page is seeded if `seeding_percentage >= 40%` with at least 2 reviews. Scam `risk_score = round((1 - P(clean)) * 100)`: `>= 70` HIGH, `40–69` MEDIUM, `< 40` LOW.
- **Rules back up the models:** if the scam model says `clean` but the Security Engine's text rules find a clear deposit / off-platform / impersonation pattern (≥ 40 points), the rules raise the alarm. If a model is unavailable, rules alone decide (no HTTP 500).
- **`/api/analyze-page` status, first match wins:**
  1. `CRITICAL_PHISHING`: Soft Shield active (brand-imitating domain or brand-impersonating text **plus** a sensitive form field on a non-official domain, or a blocklisted domain), or impersonation risk ≥ 70 with a fake domain or sensitive field.
  2. `HIGH_RISK_SCAM`: scam risk ≥ 70, or a brand-imitating domain, or phishing points ≥ 70.
  3. `SUSPICIOUS_SEEDING`: page seeded, or price anomaly, or overall risk ≥ 50.
  4. `SAFE`: otherwise.
- **`trust_score` = 100 − risk**, where risk = the strongest component (phishing, scam, seeding %, price) + 5 for each extra component ≥ 50 (max +10). SAFE pages are capped at 97.
- **`/api/analyze-text`:** risk ≥ 70 → `HIGH_RISK_SCAM` / `HIGH` (impersonation → `CRITICAL_PHISHING` / `CRITICAL`); 40–69 → `SUSPICIOUS_SEEDING` / `MEDIUM`; < 40 → `SAFE` / `LOW`.

### 5.6 Error Format
Every non-2xx response: `{"error": {"code": "...", "message": "...", "request_id": "..."}}`.
`422 INVALID_INPUT` (e.g. missing `url`), `413 PAYLOAD_TOO_LARGE` (body > 1 MB), `500 INTERNAL` only for unexpected bugs (CORS headers still included so the browser can read it).

---

## 6. Error Handling, Resilience & Security Boundaries

1. **Graceful LLM Degradation (Zero HTTP 500 Guarantee):**
   - Tier 1 (`xlm-roberta-base` ONNX) and the Heuristic Security Engine run locally inside the FastAPI container and never depend on external APIs.
   - All external LLM calls enforce a **5-second timeout**. If Groq / HF Inference returns `429 Rate Limited`, `5xx`, or times out while multiple judges test simultaneously, Backend catches the failure, generates a deterministic Vietnamese explanation + curated action template from Tier 1 & Security Engine signals, sets `"llm_fallback": true`, and still returns `200 OK`.
   - Chain limits: 5 s per provider, 8 s total, one retry on timeout/5xx, no retry on `429` (skip until `retry-after`), circuit breaker after 3 consecutive failures (60 s).
   - In-memory cache keyed by a SHA-256 hash of the evidence (TTL 1 h); identical concurrent requests share one LLM call; failures are never cached. The 4 demo scenarios are pre-run at startup so judges clicking Tabs #1–#4 hit the cache.
2. **CORS Configuration:**
   - FastAPI `CORSMiddleware` with `allow_origin_regex=r"^https://.*\.vercel\.app$|^chrome-extension://[a-p]{32}$|^http://localhost(:\d+)?$"` (any valid extension ID, so unpacked MV3 extensions work on every judge's machine), `allow_credentials=False` (no cookies are used).
3. **SSRF Protection (Scenario #5 Custom Playground):**
   - Backend **never** executes server-side HTTP fetches against arbitrary user-supplied URLs. URL risk checks inspect only the parsed URL string, hostname, TLD, and path tokens, while page text/reviews/HTML come directly from user input or the client-side Extension content script.
4. **Payload Guardrails:**
   - FastAPI Pydantic schemas enforce safe bounds (`reviews <= 50`, `page_text / content <= 4,000 chars`, `html_snippet <= 20,000 chars`), truncating excess text gracefully rather than crashing ONNX tokenization. Request bodies above 1 MB are rejected with `413`.
5. **Prompt-Injection Boundary:**
   - Review, page and chat text is untrusted: it reaches the LLM only inside a `<data>` block (tags that could close the block are stripped), and only reviews the seeding model judged authentic are sent. The LLM cannot change the verdict (§5.5).

---

## 7. Verification & Testing Strategy

1. **ML Verification (`ml/`):**
   - Evaluate both fine-tuned models on a stratified hold-out test split (20%); record **Accuracy, Precision, Recall, Macro-F1, and Confusion Matrix** for the 10-page Slide Deck.
   - Verify ONNX INT8 parity against PyTorch FP32 predictions (label agreement >= 98%) and benchmark CPU inference latency for a 30-review batch.
2. **Backend Verification (`backend/`):**
   - `pytest` unit tests for Security Engine rules (typosquatting domains, benign `momo.vn` allowlist, OTP DOM detection, pricing anomaly calculation).
   - `pytest` resilience test mocking LLM timeout / `429` error to verify `200 OK` + `llm_fallback: true` + valid Vietnamese fallback text.
   - API contract tests validating all 4 canonical scenarios + minimal URL-only Playground input (`html_snippet=""`, `reviews=[]`).
   - ML parity test: backend inference reproduces `docs/demo-scenarios-verified.json` exactly (runs when the models are downloaded).
   - `scripts/smoke_test.py <url>` against the deployed backend: health, all 4 scenarios, `/api/analyze-text`, CORS for Vercel and extension origins, error formats.
3. **Frontend & Extension Verification (`web/`, `extension/`):**
   - End-to-end smoke test clicking all 4 Sandbox tabs + Tab #5 Custom Playground against the live backend (confirming zero CORS errors; <2s for the cached demo Tabs #1–#4; uncached Playground/extension calls take ~2–4s because of the LLM).
   - Chrome MV3 manual verification: load unpacked `extension/`, open test shopping/phishing page, verify Side Panel renders and Soft Shield overlay activates on phishing triggers.

---

## 8. Monorepo Organization & Team Ownership

```
shopsafe-copilot/
├── ml/                      # [Member 1: ML Engineer]
│   ├── notebooks/           # Colab fine-tuning notebooks (xlm-roberta-base)
│   ├── data/                # Curated/synthetic VN datasets & split scripts
│   ├── export/              # ONNX INT8 export, parity check & HF Hub upload script
│   └── README.md            # Data sources, legal declaration & F1 benchmark tables
├── backend/                 # [Member 2: Backend & Security Engineer]
│   ├── app/
│   │   ├── api/             # FastAPI routers (/api/analyze-page, /api/analyze-text, /health)
│   │   ├── core/            # Config, error format, reason-code vocabulary
│   │   ├── schemas/         # Pydantic request/response models (the API contract)
│   │   ├── mock/            # MOCK_MODE canned responses for Scenarios #1–#4
│   │   └── services/
│   │       ├── ml/          # Vendored ml/src/inference.py + loader & batching
│   │       ├── security/    # Security Engine (URL, form, text, price, review rules)
│   │       ├── llm/         # Groq client, provider chain, cache, prompts, template fallback
│   │       ├── fusion.py    # Status / trust score rules (§5.5)
│   │       └── orchestrator.py
│   ├── scripts/             # download_models, check_ml, send_scenario, smoke_test, test_groq
│   ├── tests/               # pytest unit, ML parity, fallback & API contract tests
│   ├── deploy/              # Docker Compose + Caddy (HTTPS) + VM setup guide (DEPLOY.md)
│   ├── Dockerfile           # Python 3.12 image, pre-caches ONNX models at build time
│   ├── requirements.txt
│   └── README.md
├── web/                     # [Member 3: Frontend & Extension Engineer]
│   ├── src/
│   │   ├── app/             # Next.js 14 App Router (5-tab Live Sandbox)
│   │   ├── components/      # Browser frame, Copilot Side Panel, Soft Shield overlay
│   │   └── mock-scenarios/  # Realistic Vietnamese payloads for Scenarios #1–#4
│   ├── package.json
│   └── README.md
├── extension/               # [Member 3: Frontend & Extension Engineer]
│   ├── manifest.json        # Chrome MV3 manifest (sidePanel, content_scripts)
│   ├── src/                 # Side panel UI + DOM extractor + Soft Shield injector
│   └── README.md            # Chrome load-unpacked instructions
├── docs/                    # [All Members: Contest Deliverables]
│   ├── superpowers/specs/   # Locked architectural specification
│   ├── ShopSafe-Copilot-Team-Brief.docx
│   ├── slide-deck-10-pages.pdf
│   └── user-guide-1-page.pdf
├── README.md                # Root overview, judging guide & open-source/data disclosures
└── .gitignore
```

---

## 9. Mandatory Contest Deliverables & Compliance Checklist

Aligned with **MoMo Tech Contest Rules (Articles 11–12: Data & IP legality; Article 18: Judging Criteria — Creativity, Quality & Completeness, Impact Potential; Article 19: Preliminary Round independent review by 3+ judges → Top 5 Finals on Dec 11, 2026)**:

1. **Live Product Guide (PDF, max 1 page A4):**
   - Public Vercel Web Live Sandbox URL accessible 24/7 with zero login barrier.
   - 30-second quickstart explaining Tabs #1–#4 and Tab #5 Custom Playground.
2. **Source Code Archive (`.zip`) & `README.md`:**
   - Complete monorepo source + clear local run commands.
   - Explicit declaration of open-source base models (`xlm-roberta-base`, `gpt-oss-120b` via Groq), open-source libraries, dataset provenance/synthetic generation methodology, and AI coding tools used (Articles 11–12).
3. **Presentation Deck (PDF, max 10 slides — locked through Finals):**
   - Problem statement, Dual-Surface UX, Two-Tier AI architecture, `xlm-roberta-base` ONNX F1/latency benchmarks, real-world impact for Vietnam e-commerce & fintech users.
4. **Demo Video (MP4, max 3 minutes):**
   - Real screen recording demonstrating live Web Sandbox (all 4 scenarios + Playground) and live Chrome Extension MV3 Soft Shield trigger.

---

## 10. 6-Day Sprint Timeline (Nov 28 – Dec 03, 2026)

- **Day 1 (Nov 28):** Push locked Spec & API Contract; Member 1 curates & validates VN datasets; Member 2 scaffolds FastAPI + Security Engine + stubbed Tier 1 endpoints; Member 3 scaffolds Next.js Sandbox + Side Panel against API contract.
- **Day 2 (Nov 29):** Member 1 fine-tunes both `xlm-roberta-base` models on Colab T4, exports ONNX INT8, uploads to HF Hub; Member 2 integrates Open-Source LLM Agent + fallback tests; Member 3 builds all 4 scenario views + Soft Shield UI.
- **Day 3 (Nov 30):** Member 2 wires live ONNX models from HF Hub into FastAPI (done: exact parity with the verified outputs, full pipeline + LLM, 12/12 smoke checks) and serves it through a temporary tunnel (HF Spaces no longer free); Member 3 connects Vercel Web Sandbox to the tunnel URL.
- **Day 4 (Dec 01):** Member 2 deploys to the Azure VM and fixes the final HTTPS hostname; Member 3 completes Chrome Extension MV3 calling the same live API; team runs full end-to-end & `pytest` verification suite.
- **Day 5 (Dec 02):** Polish UX/latency/edge cases; finalize 10-page Slide Deck PDF (locked for Finals) and 1-page A4 User Guide PDF.
- **Day 6 (Dec 03):** Record & edit 3-minute MP4 live demo video; verify `README.md` legal disclosures; package `.zip` and submit at least 3 hours before 23:59:59.
