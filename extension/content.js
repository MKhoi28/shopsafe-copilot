// Runs on every http(s) page: extracts page data on request, auto-checks pages that ask for passwords/OTP/cards,
// and shows the Soft Shield overlay when the backend says so.
const SKIP_TYPES = new Set(["hidden", "submit", "button", "checkbox", "radio", "image", "reset", "file"]);
const SENSITIVE = /\botp\d*\b|one.?time|\bpin\d*\b|\bcvv2?\b|\bcvc\b|cc.?number|cc.?csc|card.?num|so the\b|mat ?khau|ma xac (thuc|nhan)|\bcccd\b|\bcmnd\b|can cuoc|chung minh nhan dan/;

function norm(s) {
  return String(s || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/gi, "d").toLowerCase();
}

function isSensitive(input) {
  if (!input || SKIP_TYPES.has((input.type || "").toLowerCase())) return false;
  if ((input.type || "").toLowerCase() === "password") return true;
  const labelText = input.labels ? [...input.labels].map((l) => l?.textContent || "").join(" ") : "";
  const aria = input.ariaLabel || input.getAttribute?.("aria-label") || "";
  const hay = norm([input.name, input.id, input.placeholder, input.autocomplete, aria, labelText].join(" "))
    .replace(/[_\-.\[\]/]+/g, " ");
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
  const h = String(hostname || "").trim().toLowerCase().replace(/\.+$/, "");
  return NON_REVIEW_HOSTS.some((re) => re.test(h));
}

function extract() {
  const clean = (s) => String(s || "").replace(/\s+/g, " ").trim();
  const forms = [...(document.forms || [])];
  // Always include orphan SPA inputs outside <form>, even when an unrelated <form> (e.g. search bar) exists.
  const orphans = [...document.querySelectorAll("input")].filter((i) => !i.form);
  const sensitiveFirst = (el) => {
    if (el.tagName === "INPUT") return isSensitive(el) ? 0 : 1;
    return [...(el.querySelectorAll?.("input") || [])].some(isSensitive) ? 0 : 1;
  };
  const snippets = [...forms, ...orphans]
    .sort((a, b) => sensitiveFirst(a) - sensitiveFirst(b))
    .map((n) => n.outerHTML || "");
  return {
    url: String(location.href || "").slice(0, 2048),
    title: clean(document.title).slice(0, 500),
    page_text: clean(document.body?.innerText).slice(0, 4000),
    html_snippet: snippets.join("\n").slice(0, 20000),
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
  if (v === null || v === undefined || v === "" || typeof v === "boolean") return null;
  const n = typeof v === "string" ? Number(v.trim().replace(",", ".")) : Number(v);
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
  const limit = Math.floor(Math.max(0, Number(max) || 0));
  if (!limit) return [];
  const scale = limit / 50;
  const lowQuota = Math.min(limit, Math.max(0, Math.floor(opts.lowStarQuota ?? Math.round(STRATA_DEFAULTS.lowStarQuota * scale))));
  const midQuota = Math.min(limit - lowQuota, Math.max(0, Math.floor(opts.midStarQuota ?? Math.round(STRATA_DEFAULTS.midStarQuota * scale))));
  const newestQuota = Math.min(limit - lowQuota - midQuota, Math.max(0, Math.floor(opts.newestQuota ?? (limit - lowQuota - midQuota))));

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
// Require explicit header termination (":" / "-" / end-of-line) so genuine buyer prose like
// "Phản hồi của shop rất nhanh" or "Great seller response" is never truncated.
const SELLER_REPLY_STRICT = /(?:phản hồi (?:của|từ) (?:người bán|shop|cửa hàng|gian hàng|nhà bán hàng|nhà cung cấp|thương hiệu|quản trị viên|tiki|lazada|shopee)|seller(?:'s|’s)?\s*(?:response|reply)|response from (?:the )?(?:seller|shop|store|merchant)|trả lời (?:của|từ) (?:người bán|shop|cửa hàng|nhà bán hàng|quản trị viên))/i;
const SELLER_REPLY_SHORT = /(?:shop|cửa hàng|người bán|nhà bán hàng|quản trị viên|qtv|store|merchant)\s*(?:phản hồi|trả lời|response|reply)/i;
const SELLER_REPLY_LINE = new RegExp(`^(?:${SELLER_REPLY_STRICT.source}|${SELLER_REPLY_SHORT.source})\\s*(?:[:\\-–—]|$)`, "i");
const SELLER_REPLY_INLINE = new RegExp(`(?<=^|[\\s.!?)\\n])(?:${SELLER_REPLY_STRICT.source}|${SELLER_REPLY_SHORT.source})\\s*[:\\-–—]`, "i");
// Case-sensitive fallback for DOM block concatenation with no space (e.g. "Hàng đẹp lắmPhản hồi từ nhà bán hàng: Cảm ơn").
const SELLER_REPLY_GLUED = /(?<=[a-zà-ỹ0-9])(?:Phản [Hh]ồi (?:của|từ) (?:[Nn]gười [Bb]án|[Ss]hop|[Cc]ửa [Hh]àng|[Gg]ian [Hh]àng|[Nn]hà [Bb]án [Hh]àng|[Qq]uản [Tt]rị [Vv]iên)|Seller(?:'s|’s)?\s*(?:Response|Reply)|Response from (?:the )?(?:Seller|Shop|Store|Merchant)|(?:Shop|Người [Bb]án|Nhà [Bb]án [Hh]àng|Cửa [Hh]àng)\s*(?:[Pp]hản [Hh]ồi|[Tt]rả [Ll]ời))\s*[:\-–—]/;

function stripSellerReply(text) {
  const s = String(text || "");
  const trimmed = s.trim();
  if (!trimmed || SELLER_REPLY_LINE.test(trimmed)) return "";
  const m = s.match(SELLER_REPLY_INLINE) || s.match(SELLER_REPLY_GLUED);
  return (m ? s.slice(0, m.index) : s).replace(/\s+/g, " ").trim();
}

// ---------- Shopee: stratified review reader (verified on shopee.vn product pages, 01/12/2026) ----------
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const REVIEW_DATE = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}/;
const REVIEW_NOISE = /^(\d+|\d+:\d{2}|báo cáo|hữu ích(\s*\(\d+\))?\??|report|helpful(\s*\(\d+\))?\??)$/i; // like counts, video lengths, menu text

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
  return comment ? { author: d > 0 ? lines[0] : "anonymous", comment } : null;
}

function readShopeePage() {
  const list = document.querySelector(".shopee-product-comment-list");
  if (!list) return [];
  return [...list.children].map((card) => {
    const r = parseShopeeCard((card.innerText || "").split("\n").map((s) => s.trim()).filter(Boolean));
    return r && { ...r, rating: card.querySelectorAll(".icon-rating-solid").length || null };
  }).filter(Boolean);
}

function isButtonDisabled(btn) {
  if (!btn) return true;
  return Boolean(btn.disabled || String(btn.className || "").includes("disabled") || btn.getAttribute?.("aria-disabled") === "true");
}

async function waitForShopeeListChange(before, maxTicks = 12, intervalMs = 200) {
  for (let t = 0; t < maxTicks; t++) {
    await sleep(intervalMs);
    const cur = document.querySelector(".shopee-product-comment-list")?.innerText || "";
    if (cur && cur !== before) return true;
  }
  return false;
}

const SHOPEE_FILTER_ALL_RE = /^(tất cả|all)(?:\s|\(|$)/i;

function findShopeePill(filterRegex) {
  const pills = [...document.querySelectorAll(".product-rating-overview__filter")];
  const btn = pills.find((f) => filterRegex.test((f.textContent || "").trim()));
  if (!btn || /\(\s*0\s*\)/.test(btn.textContent || "")) return null;
  return btn;
}

async function collectShopeeFilterBucket(filterRegex, limit, maxPages, seen) {
  if (limit <= 0) return [];
  const btn = findShopeePill(filterRegex);
  if (!btn) return [];
  if (!String(btn.className || "").includes("--active")) {
    const before = document.querySelector(".shopee-product-comment-list")?.innerText || "";
    btn.click();
    const changed = await waitForShopeeListChange(before, 12, 200);
    if (!changed && !String(btn.className || "").includes("--active")) return [];
  }
  const out = [];
  for (let p = 0; p < maxPages && out.length < limit; p++) {
    for (const r of readShopeePage()) {
      const key = reviewKey(r);
      if (!seen.has(key)) { seen.add(key); out.push(r); }
      if (out.length >= limit) break;
    }
    const next = document.querySelector(".product-ratings__page-controller .shopee-icon-button--right");
    if (isButtonDisabled(next) || out.length >= limit) break;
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
  // If 2★ pill is absent or "(0)", let 1★ use the full lowQuota instead of losing half the low-star budget.
  const hasStar2 = Boolean(findShopeePill(/^2\s*(sao|stars?)\b/i));
  const star1Cap = hasStar2 ? Math.ceil(lowQuota / 2) : lowQuota;
  const star1 = await collectShopeeFilterBucket(/^1\s*(sao|stars?)\b/i, star1Cap, hasStar2 ? 3 : 4, seen);
  const star2 = await collectShopeeFilterBucket(/^2\s*(sao|stars?)\b/i, Math.max(0, lowQuota - star1.length), 3, seen);
  const star3 = await collectShopeeFilterBucket(/^3\s*(sao|stars?)\b/i, midQuota, 2, seen);
  const remaining = Math.max(0, max - (star1.length + star2.length + star3.length));
  let main = await collectShopeeFilterBucket(/bình luận|with comments/i, remaining, maxPages, seen);
  if (!main.length && remaining > 0) {
    main = await collectShopeeFilterBucket(SHOPEE_FILTER_ALL_RE, remaining, maxPages, seen);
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
      if (isButtonDisabled(next) || combined.length >= max) break;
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
const GR_NOISE = /^(\d+|\(\d+\)|\d+:\d{2}|helpful(\s*\(\d+\))?\??|hữu ích(\s*\(\d+\))?\??|báo cáo|report|trả lời|reply|thích|like|xem thêm|see more|đã mua hàng|verified purchase|đã mua tại .{1,40}|đã dùng khoảng .{1,30}|đánh giá này đã được .*)$/i;
// Common Vietnamese/English review-card markers (Thế Giới Di Động, Điện Máy Xanh, many shops) when there is no date or star markup.
const GR_HINT = /đã mua (tại|hàng)|đã dùng khoảng|hữu ích|helpful|verified purchase/i;
// Product tiles carry prices; review cards almost never do. Groups of priced tiles are product grids, not reviews.
const GR_PRICE = /\d[\d.,]*\s?(₫|đ|vnđ|vnd)(?![a-zà-ỹ])/i;
const GR_VARIANT = /^phân loại( hàng| sản phẩm)?\s*:/i; // product variant line, not an opinion

function extractJsonLdAuthor(a) {
  if (Array.isArray(a)) return extractJsonLdAuthor(a[0]);
  const raw = typeof a === "string" ? a : (a && typeof a === "object" && typeof a.name === "string" ? a.name : "");
  return raw.trim().slice(0, 80) || "anonymous";
}

function extractJsonLdText(v) {
  if (typeof v === "string") return v;
  if (Array.isArray(v)) return v.filter((x) => typeof x === "string").join(" ");
  return "";
}

function grJsonLdReviews() {
  const out = [];
  const visit = (o) => {
    if (!o || typeof o !== "object") return;
    if (Array.isArray(o)) return o.forEach(visit);
    const type = [].concat(o["@type"] || []).join(" ");
    const bodyText = extractJsonLdText(o.reviewBody) || extractJsonLdText(o.description);
    if (/\bReview\b/.test(type) && bodyText) {
      out.push({
        author: extractJsonLdAuthor(o.author),
        rating: normalizeRating(o.reviewRating?.ratingValue),
        comment: stripSellerReply(bodyText),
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
    const rawAuthor = (n.querySelector('[itemprop="author"]')?.textContent || "").trim();
    out.push({
      author: rawAuthor.slice(0, 80) || "anonymous",
      rating: normalizeRating(n.querySelector('[itemprop="ratingValue"]')?.getAttribute("content") || n.querySelector('[itemprop="ratingValue"]')?.textContent),
      comment: stripSellerReply(body.textContent),
    });
  }
  return out.filter((r) => r.comment.length >= 3);
}

// Star count from common patterns: aria-label/title "4 sao"/"4 out of 5", filled star icons, or ★ glyphs.
function grRating(card) {
  const label = [...card.querySelectorAll("[aria-label], [title]")]
    .flatMap((n) => [n.getAttribute("aria-label"), n.getAttribute("title")])
    .filter(Boolean)
    .join(" ");
  const m = label.match(/(?<![\d.,])([1-5](?:[.,]\d)?)\s*(?:\/\s*5|sao|stars?|out of 5|trên 5)/i);
  if (m) {
    const val = normalizeRating(m[1]);
    if (val) return val;
  }
  const filled = card.querySelectorAll('[class*="star" i][class*="full" i], [class*="star" i][class*="active" i], [class*="star" i][class*="fill" i], [class*="rating-solid" i], [class*="star-on" i]').length;
  if (filled >= 1 && filled <= 5) return filled;
  const glyphs = ((card.innerText || card.textContent || "").match(/★/g) || []).length;
  return glyphs >= 1 && glyphs <= 5 ? glyphs : null;
}

function isPureDateLine(l) {
  if (!GR_DATE.test(l) || l.length > 60) return false;
  const leftover = l.replace(new RegExp(GR_DATE.source, "gi"), "").replace(/[\s|•·\-–—,:()]+/g, "");
  return leftover.length <= 4;
}

// One card's visible lines -> review, or null. Pure so it can be tested without a browser.
function grParseLines(lines) {
  const usable = [];
  for (const raw of lines || []) {
    const l = String(raw || "").replace(/\s+/g, " ").trim();
    if (!l) continue;
    if (GR_REPLY.test(l)) break;
    if (l.length === 1 || GR_NOISE.test(l) || GR_VARIANT.test(l) || isPureDateLine(l)) continue;
    const cleaned = stripSellerReply(l);
    if (cleaned) usable.push(cleaned);
    if (cleaned !== l) break;
  }
  if (!usable.length) return null;
  let author = "anonymous";
  let body = usable;
  // Only treat the first line as author when there is at least one other content line AND it looks like a name.
  if (usable.length >= 2 && usable[0].length <= 40 && !GR_DATE.test(usable[0]) && !/[.!?]/.test(usable[0])) {
    author = usable[0];
    body = usable.slice(1);
  }
  const comment = body.join(". ").trim();
  return comment.length >= 5 ? { author, comment } : null;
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
  const scrollHeight = () => document.body?.scrollHeight || document.documentElement?.scrollHeight || 0;
  for (let i = 0; i < 25 && window.innerHeight + window.scrollY < scrollHeight() - 50; i++) { window.scrollBy(0, 800); await sleep(250); }
  await sleep(800);
  window.scrollTo(0, startY);
  const candidates = [...grJsonLdReviews(), ...grDomReviews(Math.max(max * 4, 200))];
  return stratifiedSampleReviews(candidates, max);
}

// ---------- Tiki: stratified fetch from Tiki's own review API, same origin (verified 01/12/2026) ----------
async function fetchTikiBucket(id, query, limit, maxPages) {
  const out = [];
  for (let page = 1; page <= maxPages && out.length < limit; page++) {
    try {
      const opts = { credentials: "include" };
      if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
        opts.signal = AbortSignal.timeout(8000);
      }
      const res = await fetch(`/api/v2/reviews?product_id=${id}&page=${page}&limit=20&include=comments&${query}`, opts);
      if (!res.ok) break;
      const j = await res.json();
      const items = j?.data || [];
      if (!items.length) break;
      for (const x of items) {
        const comment = stripSellerReply(x?.content || "");
        if (comment) out.push({ author: x?.created_by?.name || "anonymous", rating: normalizeRating(x?.rating), comment });
        if (out.length >= limit) break;
      }
      if (page >= (j?.paging?.last_page || 0)) break;
    } catch {
      break; // preserve already-collected pages on transient page-2+ error
    }
  }
  return out;
}

function interleaveTwo(a, b) {
  const out = [];
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    if (i < a.length) out.push(a[i]);
    if (i < b.length) out.push(b[i]);
  }
  return out;
}

async function collectTikiReviews(max = 50, maxPages = 10) {
  const id = location.pathname.match(/-p(\d+)\.html/i)?.[1];
  if (!id) return [];
  const scale = max / 50;
  const lowQuota = Math.round(STRATA_DEFAULTS.lowStarQuota * scale);
  const midQuota = Math.round(STRATA_DEFAULTS.midStarQuota * scale);

  // Fetch newest reviews plus full-budget 1★, 2★, 3★ buckets in parallel (limit=20 per request),
  // so 1★-heavy products with zero 2★ reviews still fill the entire low-star quota.
  const [main, star1, star2, star3] = await Promise.all([
    fetchTikiBucket(id, "sort=id|desc", max, Math.min(maxPages, 6)),
    fetchTikiBucket(id, "sort=id|desc&stars=1", lowQuota, 2),
    fetchTikiBucket(id, "sort=id|desc&stars=2", lowQuota, 2),
    fetchTikiBucket(id, "sort=id|desc&stars=3", midQuota, 2),
  ]);
  return stratifiedSampleReviews([...main, ...interleaveTwo(star1, star2), ...star3], max);
}

// ---------- Lazada: read each review page and click "next" (verified 01/12/2026) ----------
// shortcut: Lazada's filled and empty stars are identical in the DOM, so rating is sent as null; read it from a network API if needed.
function extractLazadaReviewText(box) {
  if (!box) return "";
  const clone = box.cloneNode(true);
  clone.querySelectorAll?.('[class*="seller" i], [class*="reply" i], [class*="response" i]').forEach((n) => n.remove());
  // Preserve separation between adjacent block elements so textContent doesn't glue review text to a reply header.
  clone.querySelectorAll?.("div, p, br, li, span").forEach((n) => {
    if (n.textContent && !/\s$/.test(n.textContent)) n.append?.(" ");
  });
  return stripSellerReply(clone.innerText || clone.textContent || "");
}

async function collectLazadaReviews(max = 50, maxPages = 12) {
  const mod = () => document.querySelector("#module_product_review");
  for (let i = 0; i < 40 && !mod()?.querySelector(".item"); i++) { window.scrollBy(0, 700); await sleep(350); }
  mod()?.scrollIntoView({ block: "start" });
  const seen = new Set();
  const reviews = [];
  for (let p = 0; p < maxPages && reviews.length < max; p++) {
    for (const it of mod()?.querySelectorAll(".item") || []) {
      const comment = extractLazadaReviewText(it.querySelector(".item-content-main-content-reviews"));
      const author = (it.querySelector(".reviewer")?.innerText || "").trim() || "anonymous";
      const rec = { author, rating: null, comment };
      const key = reviewKey(rec);
      if (comment && !seen.has(key)) { seen.add(key); reviews.push(rec); }
      if (reviews.length >= max) break;
    }
    const next = mod()?.querySelector(".iweb-pagination-next:not(.iweb-pagination-disabled) button");
    if (isButtonDisabled(next) || reviews.length >= max) break;
    const before = mod()?.querySelector(".item")?.parentElement?.innerText || "";
    next.click();
    let changed = false;
    for (let t = 0; t < 20; t++) {
      await sleep(250);
      const cur = mod()?.querySelector(".item")?.parentElement?.innerText || "";
      if (cur && cur !== before) { changed = true; break; }
    }
    if (!changed) break;
  }
  return stratifiedSampleReviews(reviews, max);
}

const REVIEW_READERS = [
  [/(^|\.)shopee\.vn$/i, collectShopeeReviews],
  [/(^|\.)tiki\.vn$/i, collectTikiReviews],
  [/(^|\.)lazada\.vn$/i, collectLazadaReviews],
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
  host.style.cssText = "all:initial!important;display:block!important;visibility:visible!important;opacity:1!important;position:fixed!important;inset:0!important;z-index:2147483647!important;pointer-events:auto!important;";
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

let autoCheckedUrl = null;
let autoChecking = false;
function autoCheck() {
  const url = String(location.href || "");
  if (autoChecking || autoCheckedUrl === url || ![...document.querySelectorAll("input")].some(isSensitive)) return;
  autoChecking = true;
  chrome.runtime.sendMessage({ type: "ANALYZE", payload: extract() }, (res) => {
    autoChecking = false;
    if (chrome.runtime.lastError || !res?.ok) return; // allow retry on next focus if SW woke up or network failed
    autoCheckedUrl = url;
    if (res.data?.security_evaluation?.soft_shield_active) showShield(res.data);
  });
}

if (typeof chrome !== "undefined" && chrome.runtime?.id) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "EXTRACT") { extractFull().then(sendResponse, () => sendResponse(extract())); return true; }
    if (msg?.type === "SHIELD") showShield(msg.result);
  });
  autoCheck();
  setTimeout(autoCheck, 2000); // forms rendered late by JavaScript
  document.addEventListener("focusin", (e) => { if (typeof HTMLInputElement !== "undefined" && e.target instanceof HTMLInputElement) autoCheck(); }, true);
}

if (typeof module !== "undefined") {
  module.exports = {
    isSensitive, norm, parseShopeeCard, REVIEW_READERS, grParseLines, GR_PRICE,
    stratifiedSampleReviews, STRATA_DEFAULTS, stripSellerReply, isNonReviewHost,
    normalizeRating, SHOPEE_FILTER_ALL_RE, isButtonDisabled, extractJsonLdAuthor,
    extractJsonLdText, grJsonLdReviews, grRating, collectTikiReviews, fetchTikiBucket,
    collectLazadaReviews, extractLazadaReviewText, collectShopeeReviews, extract,
    extractFull, showShield, autoCheck,
  };
}
