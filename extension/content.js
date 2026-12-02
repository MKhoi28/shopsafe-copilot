// Runs on every http(s) page: extracts page data on request, auto-checks pages that ask for passwords/OTP/cards,
// and shows the Soft Shield overlay when the backend says so.
const SKIP_TYPES = new Set(["hidden", "submit", "button", "checkbox", "radio", "image", "reset", "file"]);
const SENSITIVE = /\botp\b|one.?time|\bpin\b|\bcvv\b|\bcvc\b|cc-number|cc-csc|card.?num|so the\b|mat ?khau|ma xac (thuc|nhan)/;

function norm(s) {
  return String(s || "").normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/gi, "d").toLowerCase();
}

function isSensitive(input) {
  if (SKIP_TYPES.has((input.type || "").toLowerCase())) return false;
  if ((input.type || "").toLowerCase() === "password") return true;
  const hay = norm([input.name, input.id, input.placeholder, input.autocomplete, input.ariaLabel].join(" "));
  return SENSITIVE.test(hay);
}

// Official VN e-wallet, bank, and ShopSafe demo hosts are financial/info portals, not product-review pages;
// skipping generic DOM review scraping prevents marketing testimonials/mockups from being flagged as seeding.
const NON_REVIEW_HOSTS = [
  /(^|\.)(momo|vnpay|vnpayqr|zalopay|viettelmoney|vietinbank)\.vn$/i,
  /(^|\.)(vietcombank|mbbank|bidv|acb)\.com\.vn$/i,
  /(^|\.)techcombank\.com$/i,
  /^shopsafe-copilot-web\.vercel\.app$/i,
];
function isNonReviewHost(hostname) {
  const h = String(hostname || "").trim().toLowerCase();
  return NON_REVIEW_HOSTS.some((re) => re.test(h));
}

function extract() {
  const clean = (s) => String(s || "").replace(/\s+/g, " ").trim();
  const forms = document.forms.length
    ? [...document.forms].map((f) => f.outerHTML)
    : [...document.querySelectorAll("input")].map((i) => i.outerHTML); // SPA pages often have inputs outside <form>
  return {
    url: location.href,
    title: clean(document.title).slice(0, 500),
    page_text: clean(document.body?.innerText).slice(0, 4000),
    html_snippet: forms.join("\n").slice(0, 20000),
    reviews: isNonReviewHost(location.hostname) ? [] : stratifiedSampleReviews(grJsonLdReviews(), 50), // fast and exact; full readers run in extractFull()
  };
}

// ---------- Stratified review sampling (30 newest/default + 15 low-star 1-2★ + 5 mid-star 3★ = 50) ----------
const STRATA_DEFAULTS = { newestQuota: 30, lowStarQuota: 15, midStarQuota: 5 };

function reviewKey(r) {
  const author = String(r?.author || "").trim().toLowerCase();
  const comment = String(r?.comment || "").replace(/\s+/g, " ").trim().toLowerCase();
  return author + "|" + comment.slice(0, 200);
}

function normalizeRating(v) {
  const n = Number(v);
  return Number.isFinite(n) && n >= 1 && n <= 5 ? Math.round(n) : null;
}

// Interleave picked strata so any prefix (e.g. backend LLM's top-15 genuine reviews) sees both praise and complaints.
function interleaveStrata(newest, low, mid) {
  const out = [];
  let i = 0, j = 0, k = 0;
  while (i < newest.length || j < low.length || k < mid.length) {
    if (i < newest.length) out.push(newest[i++]);
    if (i < newest.length) out.push(newest[i++]);
    if (j < low.length) out.push(low[j++]);
    if (k < mid.length) out.push(mid[k++]);
  }
  return out;
}

function stratifiedSampleReviews(reviews, max = 50, opts = {}) {
  const limit = Math.max(0, Number(max) || 0);
  if (!limit) return [];
  const scale = limit / 50;
  const lowQuota = opts.lowStarQuota ?? Math.round(STRATA_DEFAULTS.lowStarQuota * scale);
  const midQuota = opts.midStarQuota ?? Math.round(STRATA_DEFAULTS.midStarQuota * scale);
  const newestQuota = opts.newestQuota ?? Math.max(0, limit - lowQuota - midQuota);

  const seen = new Set();
  const unique = [];
  for (const r of reviews || []) {
    if (!r || !String(r.comment || "").trim()) continue;
    const key = reviewKey(r);
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push({ ...r, rating: normalizeRating(r.rating) });
  }
  if (!unique.length) return [];

  const low = [];
  const mid = [];
  const rest = [];
  for (const r of unique) {
    if (r.rating === 1 || r.rating === 2) low.push(r);
    else if (r.rating === 3) mid.push(r);
    else rest.push(r);
  }
  if (unique.length <= limit) {
    return (low.length || mid.length) ? interleaveStrata(rest, low, mid) : unique;
  }

  const pickedLow = low.slice(0, lowQuota);
  const pickedMid = mid.slice(0, midQuota);
  const pickedRest = rest.slice(0, newestQuota);
  let remaining = limit - (pickedLow.length + pickedMid.length + pickedRest.length);
  // Fill any shortfall (e.g. fewer than 5 three-star or 15 low-star reviews) with newest/default reviews first;
  // only spill over into extra 3★ or 1-2★ reviews if newest/default runs out.
  for (const [src, dst, start] of [
    [rest, pickedRest, newestQuota],
    [mid, pickedMid, midQuota],
    [low, pickedLow, lowQuota],
  ]) {
    if (remaining <= 0) break;
    const extra = src.slice(start, start + remaining);
    dst.push(...extra);
    remaining -= extra.length;
  }
  return interleaveStrata(pickedRest, pickedLow, pickedMid).slice(0, limit);
}

// ---------- Seller-reply stripping (Shopee/Lazada/Tiki/generic, VN & EN) ----------
// Unambiguous headers cut anywhere (line or inline); shorter labels ("Shop phản hồi:") only cut when standalone or followed by ":"/"-".
const SELLER_REPLY_STRICT = /(?:phản hồi (?:của|từ) (?:người bán|shop|cửa hàng|gian hàng|nhà bán hàng|nhà cung cấp|thương hiệu|quản trị viên|tiki|lazada|shopee)|seller(?:'s|’s)?\s*(?:response|reply)|response from (?:the )?(?:seller|shop|store|merchant)|trả lời (?:của|từ) (?:người bán|shop|cửa hàng|nhà bán hàng|quản trị viên))/i;
const SELLER_REPLY_LINE = new RegExp(
  `^(?:${SELLER_REPLY_STRICT.source}|(?:shop|cửa hàng|người bán|nhà bán hàng|quản trị viên|qtv|store|merchant)\\s*(?:phản hồi|trả lời|response|reply)\\s*(?:[:\\-–—]|$))`,
  "i"
);
const SELLER_REPLY_INLINE = new RegExp(`(?:^|[\\s.\\n])(?:${SELLER_REPLY_STRICT.source})\\s*(?:[:\\-–—]|\\s|$)`, "i");

function stripSellerReply(text) {
  const s = String(text || "");
  const m = s.match(SELLER_REPLY_INLINE);
  return (m ? s.slice(0, m.index) : s).replace(/\s+/g, " ").trim();
}

// ---------- Shopee: stratified review reader (verified on shopee.vn product pages, 01/12/2026) ----------
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const REVIEW_DATE = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}/;
const REVIEW_NOISE = /^(\d+|\d+:\d{2}|báo cáo|hữu ích\??|report|helpful\??)$/i; // like counts, video lengths, menu text

// One review card's visible lines -> { author, comment }. The seller's reply (VN/EN) is dropped.
function parseShopeeCard(lines) {
  const d = lines.findIndex((l) => REVIEW_DATE.test(l));
  if (d < 0) return null;
  const out = [];
  for (const l of lines.slice(d + 1)) {
    if (SELLER_REPLY_LINE.test(l)) break;
    if (REVIEW_NOISE.test(l)) continue;
    const cleaned = stripSellerReply(l);
    if (cleaned) out.push(cleaned);
    if (cleaned !== l.replace(/\s+/g, " ").trim()) break; // inline seller response started on this line
  }
  const comment = out.join(". ").trim();
  return comment ? { author: lines[0], comment } : null;
}

function readShopeePage() {
  const list = document.querySelector(".shopee-product-comment-list");
  if (!list) return [];
  return [...list.children].map((card) => {
    const r = parseShopeeCard(card.innerText.split("\n").map((s) => s.trim()).filter(Boolean));
    return r && { ...r, rating: card.querySelectorAll(".icon-rating-solid").length || null };
  }).filter(Boolean);
}

async function waitForShopeeListChange(before, maxTicks = 12, intervalMs = 200) {
  for (let t = 0; t < maxTicks; t++) {
    await sleep(intervalMs);
    const cur = document.querySelector(".shopee-product-comment-list")?.innerText || "";
    if (cur && cur !== before) return true;
  }
  return false;
}

async function collectShopeeFilterBucket(filterRegex, limit, maxPages, seen) {
  if (limit <= 0) return [];
  const pills = [...document.querySelectorAll(".product-rating-overview__filter")];
  const btn = pills.find((f) => filterRegex.test((f.textContent || "").trim()));
  if (!btn || /\(\s*0\s*\)/.test(btn.textContent || "")) return [];
  if (!btn.className.includes("--active")) {
    const before = document.querySelector(".shopee-product-comment-list")?.innerText || "";
    btn.click();
    await waitForShopeeListChange(before, 12, 200);
  }
  const out = [];
  for (let p = 0; p < maxPages && out.length < limit; p++) {
    for (const r of readShopeePage()) {
      const key = reviewKey(r);
      if (!seen.has(key)) { seen.add(key); out.push(r); }
      if (out.length >= limit) break;
    }
    const next = document.querySelector(".product-ratings__page-controller .shopee-icon-button--right");
    if (!next || next.disabled || next.className.includes("disabled") || out.length >= limit) break;
    const before = document.querySelector(".shopee-product-comment-list")?.innerText || "";
    next.click();
    const changed = await waitForShopeeListChange(before, 15, 200);
    if (!changed) break;
  }
  return out;
}

async function collectShopeeReviews(max = 50, maxPages = 12) {
  // Reviews load only when scrolled into view.
  for (let i = 0; i < 40 && !document.querySelector(".shopee-product-comment-list"); i++) { window.scrollBy(0, 700); await sleep(350); }
  document.querySelector(".product-ratings__list")?.scrollIntoView({ block: "start" });

  const scale = max / 50;
  const lowQuota = Math.round(STRATA_DEFAULTS.lowStarQuota * scale);
  const midQuota = Math.round(STRATA_DEFAULTS.midStarQuota * scale);
  const seen = new Set();

  // Pull low-star (1★ & 2★) and mid-star (3★) first with small page caps so rare complaints are never missed,
  // then finish on "Có Bình luận" (or default list) to fill the remaining slots up to `max`.
  const star1 = await collectShopeeFilterBucket(/^1\s*(sao|stars?)\b/i, Math.ceil(lowQuota / 2), 3, seen);
  const star2 = await collectShopeeFilterBucket(/^2\s*(sao|stars?)\b/i, Math.max(0, lowQuota - star1.length), 3, seen);
  const star3 = await collectShopeeFilterBucket(/^3\s*(sao|stars?)\b/i, midQuota, 2, seen);
  const remaining = Math.max(0, max - (star1.length + star2.length + star3.length));
  let main = await collectShopeeFilterBucket(/bình luận|with comments/i, remaining, maxPages, seen);
  if (!main.length && remaining > 0) {
    main = await collectShopeeFilterBucket(/^(tất cả|all)\b/i, remaining, maxPages, seen);
  }
  const combined = [...main, ...star1, ...star2, ...star3];
  if (!combined.length) {
    // Fallback if Shopee changed filter pill selectors: read whatever is currently rendered.
    for (let p = 0; p < maxPages && combined.length < max; p++) {
      for (const r of readShopeePage()) {
        const key = reviewKey(r);
        if (!seen.has(key)) { seen.add(key); combined.push(r); }
        if (combined.length >= max) break;
      }
      const next = document.querySelector(".product-ratings__page-controller .shopee-icon-button--right");
      if (!next || next.disabled || combined.length >= max) break;
      const before = document.querySelector(".shopee-product-comment-list")?.innerText || "";
      next.click();
      if (!(await waitForShopeeListChange(before, 15, 200))) break;
    }
  }
  return stratifiedSampleReviews(combined, max);
}

// ---------- General review reader for any site ----------
// 1) schema.org Review data (JSON-LD or microdata), exact when present.
// 2) Otherwise: the best group of >=3 same-structure sibling blocks that carry review hints (date, stars, rating).
const GR_DATE = /\b\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}\b|\b\d+\s*(giây|phút|giờ|ngày|tuần|tháng|năm)\s*trước\b|\b\d+\s*(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\s*ago\b/i;
const GR_REPLY = SELLER_REPLY_LINE;
const GR_NOISE = /^(\d+|\(\d+\)|\d+:\d{2}|helpful\s*\(\d+\)|hữu ích(\s*\(\d+\))?\??|báo cáo|report|trả lời|reply|thích|like|xem thêm|see more|đã mua hàng|verified purchase|đã mua tại .{1,40}|đã dùng khoảng .{1,30}|đánh giá này đã được .*)$/i;
// Common Vietnamese/English review-card markers (Thế Giới Di Động, Điện Máy Xanh, many shops) when there is no date or star markup.
const GR_HINT = /đã mua (tại|hàng)|đã dùng khoảng|hữu ích|helpful|verified purchase/i;
// Product tiles carry prices; review cards almost never do. Groups of priced tiles are product grids, not reviews.
const GR_PRICE = /\d[\d.,]*\s?(₫|đ|vnđ|vnd)(?![a-zà-ỹ])/i;
const GR_VARIANT = /^phân loại( hàng| sản phẩm)?\s*:/i; // product variant line, not an opinion

function grJsonLdReviews() {
  const out = [];
  const visit = (o) => {
    if (!o || typeof o !== "object") return;
    if (Array.isArray(o)) return o.forEach(visit);
    const type = [].concat(o["@type"] || []).join(" ");
    if (/\bReview\b/.test(type) && (o.reviewBody || o.description)) {
      const a = o.author;
      out.push({
        author: String((a && (a.name || a)) || "anonymous").slice(0, 80),
        rating: Number(o.reviewRating?.ratingValue) || null,
        comment: stripSellerReply(o.reviewBody || o.description),
      });
    }
    Object.values(o).forEach(visit);
  };
  for (const s of document.querySelectorAll('script[type="application/ld+json"]')) {
    try { visit(JSON.parse(s.textContent)); } catch { /* broken JSON-LD on the page: ignore */ }
  }
  for (const n of document.querySelectorAll('[itemprop="review"]')) {
    const body = n.querySelector('[itemprop="reviewBody"], [itemprop="description"]');
    if (!body) continue;
    out.push({
      author: (n.querySelector('[itemprop="author"]')?.textContent || "anonymous").trim().slice(0, 80),
      rating: Number(n.querySelector('[itemprop="ratingValue"]')?.getAttribute("content") || n.querySelector('[itemprop="ratingValue"]')?.textContent) || null,
      comment: stripSellerReply(body.textContent),
    });
  }
  return out.filter((r) => r.comment.length >= 3);
}

// Star count from common patterns: aria-label "4 sao"/"4 out of 5", or filled star icons.
function grRating(card) {
  const label = [...card.querySelectorAll("[aria-label], [title]")].map((n) => n.getAttribute("aria-label") || n.getAttribute("title")).join(" ");
  const m = label.match(/(\d(?:[.,]\d)?)\s*(?:\/\s*5|sao|stars?|out of 5|trên 5)/i);
  if (m) return Math.round(Number(m[1].replace(",", ".")));
  const filled = card.querySelectorAll('[class*="star"][class*="full" i], [class*="star"][class*="active" i], [class*="star"][class*="fill" i], [class*="rating-solid"], [class*="star-on" i]').length;
  return filled >= 1 && filled <= 5 ? filled : null;
}

// One card's visible lines -> review, or null. Pure so it can be tested without a browser.
function grParseLines(lines) {
  const kept = [];
  let author = null;
  lines.forEach((l, i) => {
    if (l.length === 1 && i < 2) return; // avatar initial before the name
    if (author === null && i < 2 && l.length <= 40 && !GR_DATE.test(l)) { author = l; return; }
    kept.push(l);
  });
  const text = [];
  for (const l of kept) {
    if (GR_REPLY.test(l)) break;
    if (GR_NOISE.test(l) || GR_VARIANT.test(l) || (GR_DATE.test(l) && l.length <= 60)) continue;
    if (l.length === 1) continue; // avatar initials
    const cleaned = stripSellerReply(l);
    if (cleaned) text.push(cleaned);
    if (cleaned !== l.replace(/\s+/g, " ").trim()) break;
  }
  const comment = text.join(". ").trim();
  return comment.length >= 5 ? { author: author || "anonymous", comment } : null;
}

function grLines(el) {
  return (el.innerText || "").split("\n").map((s) => s.replace(/\s+/g, " ").trim()).filter(Boolean);
}

function grSignature(el) {
  return el.tagName + "." + [...el.classList].sort().join(".");
}

function grDomReviews(max = 50) {
  let best = null;
  for (const parent of document.querySelectorAll("body *")) {
    if (parent.childElementCount < 3 || parent.closest("nav, header, footer, aside, [role=navigation]")) continue;
    const groups = new Map();
    for (const c of parent.children) {
      const sig = grSignature(c);
      if (!groups.has(sig)) groups.set(sig, []);
      groups.get(sig).push(c);
    }
    for (const cards of groups.values()) {
      if (cards.length < 3) continue;
      let hinted = 0, sized = 0, priced = 0;
      for (const c of cards) {
        const t = c.innerText || "";
        if (t.length >= 15 && t.length <= 3000) sized++;
        if (GR_PRICE.test(t)) priced++;
        if (GR_DATE.test(t) || GR_HINT.test(t) || /★|☆/.test(t) ||
            c.querySelector('[class*="star" i], [class*="rating" i], [aria-label*="sao" i], [aria-label*="star" i]')) hinted++;
      }
      const ok = hinted / cards.length >= 0.6 && sized / cards.length >= 0.6 && priced / cards.length < 0.5;
      const score = ok ? hinted : 0;
      if (score > (best?.score || 0)) best = { score, cards };
    }
  }
  if (!best) return [];
  return best.cards.map((c) => {
    const r = grParseLines(grLines(c));
    return r && { ...r, rating: grRating(c) };
  }).filter(Boolean).slice(0, max);
}

async function collectGenericReviews(max = 50) {
  // Lazy-loaded review sections appear only after scrolling; scroll down once, then come back.
  const startY = window.scrollY;
  for (let i = 0; i < 25 && window.innerHeight + window.scrollY < document.body.scrollHeight - 50; i++) { window.scrollBy(0, 800); await sleep(250); }
  await sleep(800);
  window.scrollTo(0, startY);
  const candidates = [...grJsonLdReviews(), ...grDomReviews(Math.max(max * 4, 200))];
  return stratifiedSampleReviews(candidates, max);
}

// ---------- Tiki: stratified fetch from Tiki's own review API, same origin (verified 01/12/2026) ----------
async function fetchTikiBucket(id, query, limit, maxPages) {
  const out = [];
  for (let page = 1; page <= maxPages && out.length < limit; page++) {
    const res = await fetch(`/api/v2/reviews?product_id=${id}&page=${page}&limit=20&include=comments&${query}`,
      { credentials: "include" });
    if (!res.ok) break;
    const j = await res.json();
    for (const x of j.data || []) {
      const comment = String(x.content || "").replace(/\s+/g, " ").trim();
      if (comment) out.push({ author: x.created_by?.name || "anonymous", rating: x.rating || null, comment });
      if (out.length >= limit) break;
    }
    if (page >= (j.paging?.last_page || 0)) break;
  }
  return out;
}

async function collectTikiReviews(max = 50, maxPages = 10) {
  const id = location.pathname.match(/-p(\d+)\.html/)?.[1];
  if (!id) return [];
  const scale = max / 50;
  const lowQuota = Math.round(STRATA_DEFAULTS.lowStarQuota * scale);
  const midQuota = Math.round(STRATA_DEFAULTS.midStarQuota * scale);
  const halfLow = Math.ceil(lowQuota / 2);

  // Fetch newest reviews plus targeted 1★, 2★, 3★ buckets in parallel; any failed star filter degrades silently.
  const [main, star1, star2, star3] = await Promise.all([
    fetchTikiBucket(id, "sort=id|desc", max, Math.min(maxPages, 6)).catch(() => []),
    fetchTikiBucket(id, "sort=id|desc&stars=1", halfLow, 2).catch(() => []),
    fetchTikiBucket(id, "sort=id|desc&stars=2", halfLow, 2).catch(() => []),
    fetchTikiBucket(id, "sort=id|desc&stars=3", midQuota, 2).catch(() => []),
  ]);
  return stratifiedSampleReviews([...main, ...star1, ...star2, ...star3], max);
}

// ---------- Lazada: read each review page and click "next" (verified 01/12/2026) ----------
// shortcut: Lazada's filled and empty stars are identical in the DOM, so rating is sent as null; read it from a network API if needed.
async function collectLazadaReviews(max = 50, maxPages = 12) {
  const mod = () => document.querySelector("#module_product_review");
  for (let i = 0; i < 40 && !mod()?.querySelector(".item"); i++) { window.scrollBy(0, 700); await sleep(350); }
  mod()?.scrollIntoView({ block: "start" });
  const seen = new Set();
  const reviews = [];
  for (let p = 0; p < maxPages && reviews.length < max; p++) {
    for (const it of mod()?.querySelectorAll(".item") || []) {
      const box = it.querySelector(".item-content-main-content-reviews");
      let rawComment = "";
      if (box) {
        const clone = box.cloneNode(true);
        clone.querySelectorAll('[class*="seller" i], [class*="reply" i], [class*="response" i]').forEach((n) => n.remove());
        rawComment = clone.textContent || "";
      }
      const comment = stripSellerReply(rawComment);
      const author = (it.querySelector(".reviewer")?.innerText || "").trim() || "anonymous";
      const key = author + "|" + comment;
      if (comment && !seen.has(key)) { seen.add(key); reviews.push({ author, rating: null, comment }); }
      if (reviews.length >= max) break;
    }
    const next = mod()?.querySelector(".iweb-pagination-next:not(.iweb-pagination-disabled) button");
    if (!next || reviews.length >= max) break;
    const before = mod().querySelector(".item")?.parentElement?.innerText;
    next.click();
    for (let t = 0; t < 20; t++) { await sleep(250); if (mod().querySelector(".item")?.parentElement?.innerText !== before) break; }
  }
  return stratifiedSampleReviews(reviews, max);
}

const REVIEW_READERS = [
  [/(^|\.)shopee\.vn$/, collectShopeeReviews],
  [/(^|\.)tiki\.vn$/, collectTikiReviews],
  [/(^|\.)lazada\.vn$/, collectLazadaReviews],
];

// Full extraction for the side panel: Shopee, Tiki and Lazada walk every review page (max 50);
// every other site, or a marketplace whose layout changed, uses the general reader.
async function extractFull() {
  const data = extract();
  if (isNonReviewHost(location.hostname)) return data;
  const reader = REVIEW_READERS.find(([host]) => host.test(location.hostname))?.[1];
  let reviews = reader ? await reader().catch(() => []) : [];
  if (!reviews.length) reviews = await collectGenericReviews().catch(() => []);
  if (reviews.length) data.reviews = reviews;
  return data;
}

function showShield(result) {
  if (document.getElementById("shopsafe-shield-host")) return;
  const host = document.createElement("div");
  host.id = "shopsafe-shield-host";
  host.style.cssText = "position:fixed;inset:0;z-index:2147483647;";
  const root = host.attachShadow({ mode: "closed" }); // page CSS can't restyle or hide the shield
  const style = document.createElement("style");
  style.textContent = `
    .w{position:fixed;inset:0;background:rgba(127,17,17,.96);color:#fff;display:flex;align-items:center;justify-content:center;font:16px/1.5 system-ui,sans-serif}
    .c{max-width:560px;padding:28px}
    h2{margin:0 0 10px;font-size:24px}
    ul{padding-left:20px}
    button{font:inherit;font-weight:600;border-radius:8px;padding:10px 16px;margin:6px 8px 0 0;cursor:pointer;border:2px solid #fff}
    .leave{background:#fff;color:#b91c1c}.stay{background:transparent;color:#fff}
    button:focus-visible{outline:3px solid #fde047;outline-offset:2px}`;
  const card = document.createElement("div");
  card.className = "c";
  const h = document.createElement("h2");
  h.textContent = "🛡️ ShopSafe đã tạm chặn trang này";
  const p = document.createElement("p");
  p.textContent = "Trang có dấu hiệu giả mạo và đang đòi thông tin nhạy cảm. Đừng nhập mật khẩu, OTP hay thông tin thẻ.";
  const ul = document.createElement("ul");
  for (const r of result?.security_evaluation?.reasons || []) {
    const li = document.createElement("li");
    li.textContent = r;
    ul.append(li);
  }
  const leave = document.createElement("button");
  leave.className = "leave";
  leave.textContent = "Rời khỏi trang";
  leave.onclick = () => (history.length > 1 ? history.back() : location.replace("about:blank"));
  const stay = document.createElement("button");
  stay.className = "stay";
  stay.textContent = "Tôi hiểu rủi ro, vẫn xem";
  stay.onclick = () => host.remove();
  card.append(h, p, ul, leave, stay);
  const wrap = document.createElement("div");
  wrap.className = "w";
  wrap.setAttribute("role", "alertdialog");
  wrap.setAttribute("aria-modal", "true");
  wrap.setAttribute("aria-label", h.textContent);
  wrap.append(card);
  root.append(style, wrap);
  document.documentElement.append(host);
  leave.focus();
}

let autoChecked = false;
function autoCheck() {
  if (autoChecked || ![...document.querySelectorAll("input")].some(isSensitive)) return;
  autoChecked = true;
  chrome.runtime.sendMessage({ type: "ANALYZE", payload: extract() }, (res) => {
    if (chrome.runtime.lastError) return;
    if (res?.ok && res.data?.security_evaluation?.soft_shield_active) showShield(res.data);
  });
}

if (typeof chrome !== "undefined" && chrome.runtime?.id) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "EXTRACT") { extractFull().then(sendResponse, () => sendResponse(extract())); return true; }
    if (msg?.type === "SHIELD") showShield(msg.result);
  });
  autoCheck();
  setTimeout(autoCheck, 2000); // forms rendered late by JavaScript
  document.addEventListener("focusin", (e) => { if (e.target instanceof HTMLInputElement) autoCheck(); }, true);
}
if (typeof module !== "undefined") module.exports = { isSensitive, norm, parseShopeeCard, REVIEW_READERS, grParseLines, GR_PRICE, stratifiedSampleReviews, STRATA_DEFAULTS, stripSellerReply, isNonReviewHost };
