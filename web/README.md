# ShopSafe Copilot — Web Live Sandbox (`web/`)

Zero-build static web application (HTML5, CSS3, ES6 JavaScript) deployed on Vercel so judges and everyday shoppers can test **ShopSafe Copilot** immediately in any desktop or mobile browser without installing the extension or logging in.

- **Live Production URL:** [`https://shopsafe-copilot-web.vercel.app`](https://shopsafe-copilot-web.vercel.app)
- **Backend API (default in `config.js`):** [`https://shopsafe-api.duckdns.org`](https://shopsafe-api.duckdns.org/health)

---

## Features

1. **Interactive Checker (`#kiem-tra`)**
   - **Trang bán hàng (`POST /api/analyze-page`):** Paste any shopping/payment URL, with expandable fields for product title, description, price vs. market reference price, buyer reviews (`rating | comment`), and payment form HTML snippet.
   - **Tin nhắn / bài đăng (`POST /api/analyze-text`):** Paste any Vietnamese seller message, SMS, or social listing (including unaccented Vietnamese) for instant scam classification and a 1-click refusal script.
   - **4 One-Click Verified Examples (`scenarios.json`):** Preloaded real-world scenarios (`#1 Shop Uy Tín`, `#2 Shop Seeding Ảo`, `#3 Phishing MoMo`, `#4 Lừa Đặt Cọc iPhone 16`) that populate the form and run live against the production backend.
2. **Trust Report & Soft Shield (`#ket-qua`, `#shield`)**
   - Displays Trust Score / Risk Score gauge, Vietnamese AI explanation, evidence chips, per-review `Thật` / `Ảo` breakdown with confidence scores, authentic-only pros/cons, and 1-click copyable Copilot actions.
   - Triggers the interactive **Soft Shield** warning modal automatically when `soft_shield_active: true` (e.g., Scenario #3).
   - Safe DOM rendering: builds all elements via `textContent` only (never `innerHTML`) to prevent XSS from untrusted page/LLM text.
3. **Live Health Indicator & Architecture Overview**
   - Top navbar pings `/health` on load to display live AI model status (`AI đang hoạt động`).
   - Responsive mobile layout, keyboard-accessible tabs (`ArrowLeft`/`ArrowRight`), and `Escape` to dismiss the Soft Shield.

---

## Run Locally

No Node build step or bundler is required:

```bash
cd web
python -m http.server 3000
```

Open `http://localhost:3000`.

### Override Backend URL (Local Development)

By default, `config.js` points to `https://shopsafe-api.duckdns.org`. To test against a local FastAPI backend (`http://localhost:8000`), append `?api=...` to the URL:

```text
http://localhost:3000/?api=http://localhost:8000
```

---

## Deploy to Vercel

- **Framework Preset:** Other (Static)
- **Root Directory:** `web`
- **Build Command:** *(none)*
- **Output Directory:** `.`

Verify syntax before pushing:

```bash
node --check web/app.js
node --check web/config.js
```
