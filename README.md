# ShopSafe Copilot

> **MoMo Tech Contest 2026** — *Imagine the Future Workspace (Human Centered. AI Powered)*
> **Tracks:** Topic 1 (AI Assistants — Shopping Assistant) + Topic 3 (Anti-Fraud)

**ShopSafe Copilot** is an in-browser AI shopping co-pilot and real-time anti-fraud shield for Vietnamese e-commerce and digital payments. It filters fake/seeding reviews across live marketplaces (Shopee, Tiki, Lazada, and general e-commerce sites), summarizes honest buyer feedback, drafts proactive verification or deposit-refusal messages on the user's behalf, and activates an automatic **Soft Shield** overlay on phishing payment pages before money or OTPs are stolen.

---

## 1. Live Links & Resources

- **Web Live Sandbox (Primary Judging Link — Vercel):** [`https://shopsafe-copilot-web.vercel.app`](https://shopsafe-copilot-web.vercel.app) *(zero login required; desktop & mobile ready)*
- **Live Backend API (Google Cloud `e2-standard-2`, 2 vCPU / 8GB RAM, Singapore — Docker Compose + Caddy HTTPS):** [`https://shopsafe-api.duckdns.org/health`](https://shopsafe-api.duckdns.org/health) · Interactive Swagger Docs: [`/docs`](https://shopsafe-api.duckdns.org/docs)
- **Published ONNX Models (Public Hugging Face Hub):** [`dfuc1302/shopsafe-copilot-xlmr-onnx`](https://huggingface.co/dfuc1302/shopsafe-copilot-xlmr-onnx)
- **System Design Specification:** [`docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md`](docs/superpowers/specs/2026-11-28-shopsafe-copilot-design.md)
- **Dataset Deep Research Report:** [`docs/02-research/2026-11-28-vietnamese-datasets-research.md`](docs/02-research/2026-11-28-vietnamese-datasets-research.md)
- **Documentation Index:** [`docs/README.md`](docs/README.md)

---

## 2. Two-Tier Open-Source AI Architecture

1. **Tier 1 — Fine-Tuned `xlm-roberta-base` Specialist Models (CPU-Only ONNX Runtime, Zero PyTorch at Runtime):**
   - **`seeding_detector.onnx`** (`510.51 MiB` / `~535 MB`, Selective Embedding-Only `QUInt8`): Binary fake/seeding review detector — **91.67% Accuracy · 0.8931 Macro-F1** on **3,974 real UIT-ViSpamReviews**, **100.0% PyTorch parity**, **33.5 ms/review** on CPU.
   - **`scam_detector.onnx`** (`510.52 MiB` / `~535 MB`, Selective Embedding-Only `QUInt8`): 4-class Vietnamese scam & phishing detector (`clean`, `deposit_scam`, `off_platform_lure`, `impersonation`) — **98.31% Accuracy · 0.9869 Macro-F1 · 99.14% overall scam recall**, **100.0% PyTorch parity**, **28.9 ms/text** on CPU.
2. **Tier 2 — Deterministic Security Engine + Open-Source LLM Agent:**
   - Heuristic domain typosquatting detector covering **15 Vietnamese e-wallet, bank, and marketplace brands** (with an extensible local blocklist hook via `backend/scripts/update_blocklist.py`), DOM OTP/password/PIN/card form inspector, Vietnamese scam lexicon, and price anomaly detector (`>60%` below market reference).
   - Open-weights LLM (**`openai/gpt-oss-120b`**, Apache-2.0 via Groq Free Tier; fallback `openai/gpt-oss-20b` + deterministic Vietnamese template) synthesizes plain-Vietnamese explanations, unbiased pros/cons from authentic reviews only, and 1-click reply scripts — with strict output validation and automatic fallback (`llm_fallback: true`) guaranteeing **zero HTTP 500 errors**.
3. **Browser-Native Extraction (Chrome Extension MV3):**
   - **Stratified Review Sampling (`30 newest + 15 low-star 1–2★ + 5 mid-star 3★ = 50 reviews`)** with automatic newest-first backfill and interleaved ordering so rare 1–2★ buyer complaints always reach both the seeding model and LLM summary even on 6,000+-review listings.
   - **Seller-Response Stripping (VN & EN):** Strips shop replies (`Phản hồi của Người Bán`, `Seller's Response`, Lazada `.seller-reply`, etc.) before ML scoring without cutting genuine buyer reviews that mention shop responsiveness.

---

## 3. Repository Structure

```text
shopsafe-copilot/
├── ml/          # Hybrid dataset builder, XLM-R fine-tuning, ONNX export & PyTorch-free inference (see ml/README.md)
├── backend/     # FastAPI service: ONNX Tier 1 + Security Engine + Open LLM + Docker/Caddy deploy (see backend/README.md)
├── web/         # Static Web Live Sandbox: 2 checker modes + 4 verified scenarios, deployed on Vercel (see web/README.md)
├── extension/   # Chrome Extension MV3: Side Panel + stratified Shopee/Tiki/Lazada/generic reader + Soft Shield (see extension/README.md)
└── docs/        # Architecture spec, dataset research, verified demo payloads, benchmark charts (see docs/README.md)
```

---

## 4. Quickstart (Local Run Instructions)

### A. Machine Learning (`ml/`)
```bash
pip install -r ml/requirements.txt
# Run all 31 offline unit & ONNX pipeline tests (CPU)
python -m pytest ml/tests -v

# Rebuild hybrid real + synthetic datasets (saved to gitignored ml/data/processed/)
python -m ml.data.prepare_hybrid_dataset --output-dir ml/data/processed --allow-synthetic-fallback
```
See [`ml/README.md`](ml/README.md) for GPU fine-tuning, ONNX export, and Hugging Face Hub download details.

### B. Backend API (`backend/`)
```bash
cd backend
pip install -r requirements-dev.txt
python scripts/download_models.py        # Downloads ~1.02 GB ONNX models from dfuc1302/shopsafe-copilot-xlmr-onnx
uvicorn app.main:app --reload --port 8000
# Run smoke tests against the live production backend:
python scripts/smoke_test.py https://shopsafe-api.duckdns.org
```
See [`backend/deploy/DEPLOY.md`](backend/deploy/DEPLOY.md) for Docker Compose + Caddy HTTPS VM deployment.

### C. Web Live Sandbox (`web/`) & Chrome Extension (`extension/`)
- **Web Sandbox (zero-build static site, pre-pointed to `https://shopsafe-api.duckdns.org`):**
  ```bash
  cd web
  python -m http.server 3000
  # Open http://localhost:3000 (or deploy `web/` directly to Vercel)
  ```
- **Chrome Extension (Manifest V3, pre-pointed to `https://shopsafe-api.duckdns.org`):**
  1. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/`.
  2. Pin **ShopSafe Copilot**, click the toolbar icon to open the Side Panel, and click **"Phân tích trang này"**.
  3. See [`extension/README.md`](extension/README.md) for supported live marketplaces and the local Soft Shield test page.

---

## 5. Data Provenance, Open-Source Libraries & AI Tools Disclosure (MoMo Tech Contest Articles 11–12)

### A. Datasets & Legal Basis (Zero Real User PII)
1. **UIT-ViSpamReviews / ViSpamDetection v2** (Son T. Luu et al., UIT VNU-HCM; `arXiv:2207.14636`, `arXiv:2405.13292`)
   - **Source & License:** `sonlam1102/vispamdetection2` (**MIT License**) / ungated mirror `visolex/ViSpamReviews` (`19,870` real Vietnamese e-commerce reviews).
   - **Usage:** `15,896` train/dev rows for `seeding_detector.onnx` training; `3,974` official test rows preserved untouched for evaluation.
2. **Quality-Assured Vietnamese SMS Phishing Dataset (Official Release, Aug 2026)** (Tran Nguyen Thai Tuan & Le Hoang Khang)
   - **Source & License:** `trannguyenthaituan/vietnamese_sms_dataset` (**CC-BY-4.0 License**).
   - **Privacy & Usage:** `2,991` real Vietnamese SMS messages collected with donor consent and **100% PII-anonymized** (`[PHONE]`, `[BANK_ACC]`, `[MONEY]`). Mapped to `clean` and filtered financial `impersonation`.
3. **Controlled Synthetic Augmentation (`ml/data/generate_dataset.py`)**
   - **Basis:** Original team-authored generator with **zero real PII** (all phones, bank accounts, and URLs are synthetic masked placeholders) filling open-data gaps for `deposit_scam`, `off_platform_lure`, and modern SPAM-1 seeding, strictly split by `split_by_template_group` to prevent leakage.
4. **Extensible Phishing Blocklist Hook (Optional Production Feed)**
   - **Design:** `backend/app/services/security/data/phishing_domains.txt` is shipped empty by default in the MVP (detection relies on the 15-brand typosquatting detector, DOM OTP inspector, lexicon, and `scam_detector.onnx`), and can optionally ingest open community blocklists such as `elliotwutingfeng/ChongLuaDao-Phishing-Blocklist` (**BSD-3-Clause**) via `backend/scripts/update_blocklist.py`.

### B. Pre-Existing Open-Source Models & Libraries
- **Base Weights:** `FacebookAI/xlm-roberta-base` (**MIT License**); hosted open-weights LLM inference (`openai/gpt-oss-120b` & `openai/gpt-oss-20b`, **Apache-2.0 License**, via Groq).
- **ML & Backend Libraries:** `transformers`, `huggingface_hub`, `sentencepiece`, `onnx`, `caddy` (**Apache-2.0**); `onnxruntime`, `pytest`, `fastapi`, `pydantic`, `uvicorn`, `httpx` (**MIT**); `torch`, `numpy`, `scikit-learn`, `matplotlib` (**BSD-3-Clause**).
- **Frontend & Extension:** Standard HTML5 / CSS3 / ES6 JavaScript & Chrome Extensions Manifest V3 APIs (zero proprietary frontend dependencies).

### C. AI Coding & Productivity Tools Used
- Antigravity AI coding assistant (used for architecture brainstorming, TDD scaffolding, test verification, and documentation review; all code, model training, ONNX quantization tuning, deployment, and evaluation results were verified and owned by the team).
- Claude (Anthropic) AI assistant (used for the backend service, Security Engine rules, LLM explanation layer, tests, Docker/Caddy deployment kit, security hardening, the minimal web/extension demo code and the slide deck layout; all output was run, tested and reviewed by the team).
