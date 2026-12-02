# ShopSafe Copilot – Chrome Extension (MV3, minimal demo)

- **Side panel:** click the toolbar icon, then "Phân tích trang này" to analyze the current tab.
- **Stratified review sampling (up to 50 reviews: ~30 newest/default + 15 low-star 1–2★ + 5 mid-star 3★)** with automatic backfill & interleaved ordering so both genuine praise and rare 1–2★ complaints reach the seeding model and LLM summary; the side panel displays the exact star breakdown of the analyzed sample:
  - **Shopee:** scrolls to the reviews, samples `1 Sao`, `2 Sao`, `3 Sao` filters first, then fills the remaining quota from "Có Bình luận" (about 10–15 s).
  - **Tiki:** fetches newest/top reviews plus targeted `1★`, `2★`, `3★` buckets in parallel from Tiki's same-origin review API (about 1–2 s).
  - **Lazada:** scrolls to the reviews and clicks through the review pages (about 4–5 s). Star ratings are not readable on Lazada.
  - **Every other site (general reader):** first schema.org `Review` data (JSON-LD / microdata) if the shop has it;
    otherwise the repeated block on the page that looks like a review list (3+ same-structure blocks with a date,
    stars, or markers like "Đã mua tại" / "Hữu ích"; groups with prices are skipped as product grids), then applies the same 30/15/5 stratified sampler when star ratings are present. It reads what
    is loaded on the page (it does not click "next"). Tested on Thế Giới Di Động and Lazada.
- **Seller-response stripping (VN & EN):** drops shop replies (`Phản hồi của Người Bán`, `Seller's Response`, Lazada `.seller-reply`, etc.) before ML scoring so automated shop thank-you notes never skew seeding scores or summaries, while preserving real buyer reviews that mention shop responsiveness.
- **Auto Soft Shield:** on any page with a password / OTP / PIN / card field, the extension checks the page by itself
  (on load, and when you click into such a field) and covers it with a red overlay if the backend says it is phishing.

## Install (load unpacked)
1. Backend URL in `config.js` defaults to `https://shopsafe-api.duckdns.org` (override for local dev if needed).
2. Chrome -> `chrome://extensions` -> turn on **Developer mode** -> **Load unpacked** -> pick this `extension` folder.
3. Pin the extension, click its icon: the side panel opens.
After changing any file, click **Reload** on the extension card and refresh the tab you test on.

## Unit Tests
```bash
node --check extension/content.js extension/sidepanel.js extension/api.js extension/background.js
node --test extension/test/*.test.js
```

## Test the Soft Shield locally
```
cd extension/test
python -m http.server 5500
```
Open http://localhost:5500/phishing-test.html: the red shield should appear within a few seconds.
The test page is clearly labeled, has no logo and never submits data. Do not publish it.
