# ShopSafe Copilot: System Architecture & Technical Design Specification

- **Project Name:** ShopSafe Copilot
- **Contest:** MoMo Tech Contest 2026 (Theme: *Imagine the Future Workspace — Human Centered. AI Powered*)
- **Target Tracks:**
  - **Topic 1:** AI Assistants (Shopping Assistant — understanding context, filtering noise, and acting on the user's behalf)
  - **Topic 3:** Anti-fraud (Proactive scam & phishing detection before money or credentials are lost)
- **Target Delivery:** Preliminary Round Deadline — 23:59:59, December 03, 2026 (must remain online 24/7 through Finals on December 11, 2026)
- **Repository:** `https://github.com/MKhoi28/shopsafe-copilot.git`
- **Team Size:** 3 members (ML / Backend & Security / Frontend & Extension)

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
                  │     (Hugging Face Spaces — Docker SDK, 16GB RAM CPU)     │
                  │                                                          │
                  │  ┌──────────────────────────┐  ┌──────────────────────┐  │
                  │  │ Tier 1: XLM-RoBERTa ONNX │  │ Tier 2: Security     │  │
                  │  │ (INT8 CPU Inference)     │  │ Engine + Open LLM    │  │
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

### Tier 1: Fine-Tuned Open-Source Specialist Models (`xlm-roberta-base` → ONNX INT8)
- **Locked Base Model:** **`xlm-roberta-base`** (SentencePiece subword tokenizer via Hugging Face `AutoTokenizer`, `max_length=512`).
  - *Why `xlm-roberta-base`:* Requires **zero external Vietnamese word-segmentation libraries** (eliminating ML↔Backend preprocessing mismatch), natively supports 512-token context for longer listings/chats, and handles unaccented Vietnamese, teencode, and mixed EN-VI tokens (e.g., `"ck coc 500k"`, `"link otp momo"`, `"ship cod"`) reliably.
- **Training & Export Setup:**
  - Fine-tuned on Google Colab / Kaggle T4 GPU using PyTorch + Hugging Face `transformers`, then exported and dynamically quantized to **ONNX INT8** (~280MB per model) using `optimum[onnxruntime]`.
  - Two focused models loaded on CPU inside Hugging Face Spaces (16GB RAM total; combined footprint ~650MB RAM):
    1. **`seeding_detector.onnx`** — Binary classifier (`authentic` vs `seeding`) run in batch across page reviews, outputting `is_seeding` (bool) and `confidence` (0.0–1.0) per review.
    2. **`scam_detector.onnx`** — Multi-class classifier (`clean`, `deposit_scam`, `off_platform_lure`, `impersonation`) run on listing/chat text, outputting `scam_category` and `risk_score` (0–100).
- **Model Artifact Distribution (`.gitignore` Compliance):**
  - `.gitignore` intentionally blocks `*.onnx`, `*.pt`, `*.pth` from GitHub to prevent oversized commits.
  - Member 1 publishes both quantized `.onnx` models + tokenizer files to a public **Hugging Face Hub Model Repository** (e.g., `<hf-org>/shopsafe-xlmr-onnx`).
  - Member 2's `backend/` Dockerfile downloads and caches these artifacts via `huggingface_hub.hf_hub_download()` at image build time so the running container starts cleanly offline with zero startup download lag.

### Tier 2: Deterministic Security Engine + Open-Source LLM Copilot Agent
- **Heuristic Security Engine (Deterministic, <5ms latency):**
  - **Typosquatting & Brand Impersonation Detector:** Normalizes domain/registrable root and checks edit distance + brand keyword presence against an official Vietnamese fintech/e-commerce allowlist (`momo.vn`, `shopee.vn`, `lazada.vn`, `tiki.vn`, major VN bank domains). Flags lookalikes such as `momo-khuyenmai-tet.xyz` or `pay-momo-secure.top`.
  - **DOM & Form Inspection Rules:** Parses `html_snippet` (from Sandbox or Extension content script) to detect `<input>` fields collecting `password`, `otp`, `pin`, or card CVV submitting to unverified origins.
  - **Pricing Anomaly Detector:** When both `price` and `market_ref_price` are present, flags discounts exceeding **60%** below reference market value as high-risk lure signals.
- **Open-Source LLM Agent (Synthesis & Proactive Actions):**
  - Uses hosted open-weights LLMs (`llama-3.3-70b-versatile` or `qwen-2.5-32b` via **Groq Free Tier**, with **Hugging Face Inference API** as secondary provider).
  - Receives structured JSON outputs from Tier 1 ONNX models + Security Engine + filtered authentic reviews to generate:
    - Plain-Vietnamese risk explanation citing concrete detected evidence.
    - Unbiased `pros[]` and `cons[]` summarized strictly from non-seeding reviews.
    - Ready-to-copy proactive messages (`COPY_SELLER_INQUIRY` or `COPY_REFUSAL_SCRIPT`).

### Production Hosting Lock-In
- **Backend (`backend/`):** **Hugging Face Spaces (Docker SDK, CPU Basic — 16GB RAM, 2 vCPU, free)** — avoids Render free tier's 512MB RAM OOM limit and aggressive 15-minute cold-start sleep.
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

All endpoints live under `https://<hf-space-host>/api` and communicate via `application/json`.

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
      {"index": 1, "author": "lan_tran", "rating": 2, "comment": "Chất serum lỏng, nắp bị rỉ dầu khi nhận hàng", "is_seeding": false, "confidence": 0.12}
    ]
  },
  "suggested_actions": [
    {
      "type": "COPY_SELLER_INQUIRY",
      "label": "Soạn câu hỏi kiểm chứng shop",
      "payload": "Shop cho mình xin video quay trực tiếp sản phẩm, tem phụ nhập khẩu và cam kết đổi trả nếu bị rỉ nắp được không?"
    }
  ]
}
```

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
  "uptime_seconds": 1420
}
```

---

## 6. Error Handling, Resilience & Security Boundaries

1. **Graceful LLM Degradation (Zero HTTP 500 Guarantee):**
   - Tier 1 (`xlm-roberta-base` ONNX) and the Heuristic Security Engine run locally inside the FastAPI container and never depend on external APIs.
   - All external LLM calls enforce a **5-second timeout**. If Groq / HF Inference returns `429 Rate Limited`, `5xx`, or times out while multiple judges test simultaneously, Backend catches the failure, generates a deterministic Vietnamese explanation + curated action template from Tier 1 & Security Engine signals, sets `"llm_fallback": true`, and still returns `200 OK`.
2. **CORS Configuration:**
   - FastAPI `CORSMiddleware` allows the Vercel production/preview origins (`https://*.vercel.app`) plus Chrome Extension origins (`allow_origin_regex=r"^chrome-extension://.*$"`), ensuring unpacked MV3 extensions work across every team member's and judge's machine.
3. **SSRF Protection (Scenario #5 Custom Playground):**
   - Backend **never** executes server-side HTTP fetches against arbitrary user-supplied URLs. URL risk checks inspect only the parsed URL string, hostname, TLD, and path tokens, while page text/reviews/HTML come directly from user input or the client-side Extension content script.
4. **Payload Guardrails:**
   - FastAPI Pydantic schemas enforce safe bounds (`reviews <= 50`, `page_text / content <= 4,000 chars`, `html_snippet <= 20,000 chars`), truncating excess text gracefully rather than crashing ONNX tokenization.

---

## 7. Verification & Testing Strategy

1. **ML Verification (`ml/`):**
   - Evaluate both fine-tuned models on a stratified hold-out test split (20%); record **Accuracy, Precision, Recall, Macro-F1, and Confusion Matrix** for the 10-page Slide Deck.
   - Verify ONNX INT8 parity against PyTorch FP32 predictions (label agreement >= 98%) and benchmark CPU inference latency for a 30-review batch.
2. **Backend Verification (`backend/`):**
   - `pytest` unit tests for Security Engine rules (typosquatting domains, benign `momo.vn` allowlist, OTP DOM detection, pricing anomaly calculation).
   - `pytest` resilience test mocking LLM timeout / `429` error to verify `200 OK` + `llm_fallback: true` + valid Vietnamese fallback text.
   - API contract tests validating all 4 canonical scenarios + minimal URL-only Playground input (`html_snippet=""`, `reviews=[]`).
3. **Frontend & Extension Verification (`web/`, `extension/`):**
   - End-to-end smoke test clicking all 4 Sandbox tabs + Tab #5 Custom Playground against the live Hugging Face Spaces backend (confirming zero CORS errors and <2s response time).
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
│   │   ├── api/             # FastAPI routers (/analyze-page, /analyze-text, /health)
│   │   ├── core/            # Config, CORS, Security Engine (typosquatting/DOM/price)
│   │   ├── models/          # XLM-RoBERTa ONNX runtime wrappers & batch inference
│   │   └── services/        # Open-Source LLM agent client + deterministic fallback
│   ├── tests/               # pytest unit, fallback & API contract tests
│   ├── Dockerfile           # Hugging Face Spaces Docker deployment (pre-caches ONNX)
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
   - Explicit declaration of open-source base models (`xlm-roberta-base`, `Llama-3.3`/`Qwen2.5`), open-source libraries, dataset provenance/synthetic generation methodology, and AI coding tools used (Articles 11–12).
3. **Presentation Deck (PDF, max 10 slides — locked through Finals):**
   - Problem statement, Dual-Surface UX, Two-Tier AI architecture, `xlm-roberta-base` ONNX F1/latency benchmarks, real-world impact for Vietnam e-commerce & fintech users.
4. **Demo Video (MP4, max 3 minutes):**
   - Real screen recording demonstrating live Web Sandbox (all 4 scenarios + Playground) and live Chrome Extension MV3 Soft Shield trigger.

---

## 10. 6-Day Sprint Timeline (Nov 28 – Dec 03, 2026)

- **Day 1 (Nov 28):** Push locked Spec & API Contract; Member 1 curates & validates VN datasets; Member 2 scaffolds FastAPI + Security Engine + stubbed Tier 1 endpoints; Member 3 scaffolds Next.js Sandbox + Side Panel against API contract.
- **Day 2 (Nov 29):** Member 1 fine-tunes both `xlm-roberta-base` models on Colab T4, exports ONNX INT8, uploads to HF Hub; Member 2 integrates Open-Source LLM Agent + fallback tests; Member 3 builds all 4 scenario views + Soft Shield UI.
- **Day 3 (Nov 30):** Member 2 wires live ONNX models from HF Hub into FastAPI & deploys Docker container to HF Spaces; Member 3 connects Vercel Web Sandbox to live HF Spaces API.
- **Day 4 (Dec 01):** Member 3 completes Chrome Extension MV3 calling the same live API; team runs full end-to-end & `pytest` verification suite.
- **Day 5 (Dec 02):** Polish UX/latency/edge cases; finalize 10-page Slide Deck PDF (locked for Finals) and 1-page A4 User Guide PDF.
- **Day 6 (Dec 03):** Record & edit 3-minute MP4 live demo video; verify `README.md` legal disclosures; package `.zip` and submit at least 3 hours before 23:59:59.
