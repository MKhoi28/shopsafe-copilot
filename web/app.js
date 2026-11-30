"use strict";
const API = String(globalThis.SHOPSAFE_API || "").replace(/\/+$/, "");

const STATUS = {
  SAFE: { label: "An toàn", cls: "safe" },
  SUSPICIOUS_SEEDING: { label: "Đáng ngờ – cần kiểm tra", cls: "warn" },
  HIGH_RISK_SCAM: { label: "Rủi ro lừa đảo cao", cls: "danger" },
  CRITICAL_PHISHING: { label: "Nguy hiểm – trang giả mạo", cls: "critical" },
};
const REASONS = {
  TYPOSQUATTING_DOMAIN: "Tên miền giả mạo thương hiệu",
  SENSITIVE_OTP_PIN_FORM: "Đòi mật khẩu / OTP / PIN / CVV",
  PRICE_ANOMALY_DEEP_DISCOUNT: "Giá thấp bất thường (>60%)",
  DEPOSIT_REQUIRED: "Đòi đặt cọc trước",
  FOMO_URGENCY: "Thúc ép mua gấp",
  OFF_PLATFORM_TRANSFER: "Kéo ra ngoài sàn",
  BRAND_IMPERSONATION_TEXT: "Mạo danh ví/ngân hàng",
  HIGH_SEEDING_RATIO: "Nhiều đánh giá ảo",
};
const SCAM_CATEGORY = {
  clean: "Không phát hiện", deposit_scam: "Lừa đặt cọc", off_platform_lure: "Dụ giao dịch ngoài sàn", impersonation: "Mạo danh",
};
const $ = (id) => document.getElementById(id);

// Builds DOM with textContent only: page/review/LLM text is untrusted and is never injected as HTML.
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) n.append(kid instanceof Node ? kid : String(kid));
  return n;
}
const vnd = (n) => (n == null || n === "" ? "" : Number(n).toLocaleString("vi-VN") + "₫");

// ---------- API ----------
async function call(path, body) {
  const t = performance.now();
  const res = await fetch(API + path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data?.error?.message || `HTTP ${res.status}`);
  return { data, ms: Math.round(performance.now() - t) };
}

async function checkHealth() {
  const h = $("health");
  try {
    const { data } = await call("/health");
    const ready = Object.values(data.models_loaded || {}).every(Boolean);
    h.className = "health " + (ready ? "ok" : "bad");
    h.textContent = ready ? `Backend sẵn sàng · AI: ${data.llm_provider}` : "Backend đang tải mô hình…";
  } catch {
    h.className = "health bad";
    h.textContent = "Không kết nối được backend";
  }
}

// ---------- simulated page (left) ----------
function showPage(p) {
  $("url").textContent = p.url || "";
  $("lock").textContent = String(p.url || "").startsWith("https://") ? "🔒" : "⚠️";
  hideShield();
  const page = $("page");
  page.replaceChildren(
    el("h1", {}, p.title || "(không có tiêu đề)"),
    p.price ? el("div", { class: "price" }, vnd(p.price), p.market_ref_price ? el("s", {}, vnd(p.market_ref_price)) : null) : null,
    p.page_text ? el("p", {}, p.page_text) : null,
    p.html_snippet ? el("div", {}, el("h3", {}, "Mã HTML biểu mẫu trên trang"), el("pre", {}, p.html_snippet)) : null,
    p.reviews?.length
      ? el("div", {}, el("h3", {}, `Đánh giá (${p.reviews.length})`),
          el("ul", { class: "reviews" }, p.reviews.map((r, i) =>
            el("li", { class: "review", id: `rv-${i}` },
              el("div", { class: "who" }, `${r.author || "ẩn danh"} · ${"★".repeat(Number(r.rating) || 0)}`),
              el("div", {}, r.comment || "")))))
      : null,
  );
}

function markReviews(breakdown = []) {
  for (const b of breakdown) {
    const li = $(`rv-${b.index}`);
    if (!li) continue;
    li.classList.toggle("seeded", b.is_seeding);
    li.querySelector(".tag")?.remove();
    const pct = Math.round(b.confidence * 100);
    li.querySelector(".who").append(el("span", { class: "tag " + (b.is_seeding ? "seed" : "real") },
      b.is_seeding ? `Seeding ${pct}%` : `Người mua thật ${pct}%`));
  }
}

// ---------- Soft Shield ----------
function showShield(r) {
  const s = $("shield");
  s.replaceChildren(
    el("h2", { id: "shield-title" }, "🛡️ ShopSafe đã tạm chặn trang này"),
    el("p", {}, "Trang có dấu hiệu giả mạo và đang đòi thông tin nhạy cảm. Đừng nhập mật khẩu, OTP hay thông tin thẻ."),
    el("ul", {}, (r.security_evaluation.reasons || []).map((x) => el("li", {}, x))),
    el("div", { class: "btns" },
      el("button", { class: "btn", onclick: () => select(0) }, "Thoát khỏi trang"),
      el("button", { class: "btn ghost", onclick: hideShield }, "Tôi hiểu rủi ro, vẫn xem")),
  );
  s.hidden = false;
  s.querySelector("button").focus();
}
function hideShield() { $("shield").hidden = true; }

// ---------- result panel (right) ----------
function copyButton(text) {
  return el("button", { class: "btn ghost", onclick: async (e) => {
    try { await navigator.clipboard.writeText(text); e.target.textContent = "Đã sao chép ✓"; }
    catch { e.target.textContent = "Không sao chép được"; }
  } }, "Sao chép");
}

function statusBox(status, scoreText) {
  const s = STATUS[status] || { label: status, cls: "warn" };
  return el("div", { class: `status ${s.cls}` }, el("div", { class: "label" }, s.label), el("div", { class: "score" }, scoreText));
}

function list(title, items) {
  return items?.length ? el("div", { class: "block" }, el("h3", {}, title), el("ul", {}, items.map((x) => el("li", {}, x)))) : null;
}

function actionsBlock(actions) {
  if (!actions?.length) return null;
  return el("div", { class: "block" }, el("h3", {}, "Copilot đề xuất"),
    actions.map((a) => el("div", { class: "action" },
      el("strong", {}, a.label),
      a.payload ? el("p", {}, a.payload) : null,
      a.payload ? copyButton(a.payload) : null,
      a.type === "BLOCK_AND_RETURN" ? el("button", { class: "btn", onclick: () => select(0) }, "Thoát") : null)));
}

function renderPageResult(r, ms) {
  const sec = r.security_evaluation, scam = r.scam_evaluation, rev = r.review_evaluation;
  $("result").replaceChildren(
    statusBox(r.overall_status, `Điểm tin cậy: ${r.trust_score}/100`),
    el("p", {}, r.explanation),
    r.reason_codes?.length ? el("div", { class: "chips" }, r.reason_codes.map((c) => el("span", { class: "chip" }, REASONS[c] || c))) : null,
    list("Bằng chứng bảo mật", sec.reasons),
    sec.price_anomaly.discount_percent != null
      ? el("div", { class: "block" }, el("h3", {}, "Giá"), `Thấp hơn giá thị trường ${sec.price_anomaly.discount_percent}%` + (sec.price_anomaly.is_anomalous ? " – bất thường" : ""))
      : null,
    scam.scam_category !== "clean"
      ? el("div", { class: "block" }, el("h3", {}, "Nội dung"), `${SCAM_CATEGORY[scam.scam_category]} · rủi ro ${scam.risk_score}/100`)
      : null,
    rev.total_reviews
      ? el("div", { class: "block" }, el("h3", {}, "Đánh giá"),
          `${rev.seeding_count}/${rev.total_reviews} đánh giá có dấu hiệu seeding (${rev.seeding_percentage}%).`,
          rev.authentic_summary ? el("p", { class: "muted" }, rev.authentic_summary) : null)
      : null,
    list("Ưu điểm (từ người mua thật)", rev.pros),
    list("Nhược điểm (từ người mua thật)", rev.cons),
    actionsBlock(r.suggested_actions),
    el("div", { class: "meta" }, `${ms} ms · ${r.llm_fallback ? "lời giải thích dạng mẫu" : "lời giải thích bởi AI"}`),
  );
  markReviews(rev.reviews_breakdown);
  if (sec.soft_shield_active) showShield(r);
}

function renderTextResult(r, ms) {
  $("result").replaceChildren(
    statusBox(r.overall_status, `Rủi ro: ${r.risk_score}/100 · ${SCAM_CATEGORY[r.scam_category] || r.scam_category}`),
    el("p", {}, r.explanation),
    r.detected_patterns?.length ? el("div", { class: "chips" }, r.detected_patterns.map((c) => el("span", { class: "chip" }, REASONS[c] || c))) : null,
    r.counter_action_script
      ? el("div", { class: "block" }, el("h3", {}, "Tin nhắn trả lời gợi ý"),
          el("div", { class: "action" }, el("p", {}, r.counter_action_script), copyButton(r.counter_action_script)))
      : null,
    el("div", { class: "meta" }, `${ms} ms · ${r.llm_fallback ? "lời giải thích dạng mẫu" : "lời giải thích bởi AI"}`),
  );
}

async function run(path, body, render) {
  $("result").replaceChildren(el("p", {}, el("span", { class: "spinner", "aria-hidden": "true" }), "Đang phân tích…"));
  try {
    const { data, ms } = await call(path, body);
    render(data, ms);
  } catch (e) {
    $("result").replaceChildren(el("p", { class: "error" }, "Không phân tích được: " + e.message),
      el("p", { class: "muted" }, "Kiểm tra backend đang chạy và địa chỉ trong config.js."));
  }
}

// ---------- playground (tab 5) ----------
function parseReviews(text) {
  // One review per line: "5 | comment" or just "comment".
  return text.split("\n").map((l) => l.trim()).filter(Boolean).map((l, i) => {
    const m = l.match(/^([1-5])\s*\|\s*(.+)$/);
    return { author: `user_${i + 1}`, rating: m ? Number(m[1]) : null, comment: m ? m[2] : l };
  });
}
// VND is whole numbers and Vietnamese writes thousands as "8.000.000", so keep digits only.
const num = (v) => Number(String(v).replace(/\D/g, "")) || null;

function showPlayground() {
  hideShield();
  $("url").textContent = "Playground – nhập dữ liệu bất kỳ";
  const f = el("form", { class: "form", onsubmit: (e) => e.preventDefault() },
    el("label", {}, "URL trang", el("input", { name: "url", placeholder: "https://...", required: true })),
    el("label", {}, "Tiêu đề", el("input", { name: "title" })),
    el("label", {}, "Nội dung trang / tin rao / đoạn chat", el("textarea", { name: "page_text" })),
    el("div", { class: "row" },
      el("label", {}, "Giá bán (₫)", el("input", { name: "price", inputmode: "numeric" })),
      el("label", {}, "Giá thị trường (₫)", el("input", { name: "market_ref_price", inputmode: "numeric" }))),
    el("label", {}, "Mã HTML biểu mẫu (tuỳ chọn)", el("textarea", { name: "html_snippet", placeholder: "<form>...</form>" })),
    el("label", {}, "Đánh giá – mỗi dòng một đánh giá (vd: 5 | Hàng đẹp)", el("textarea", { name: "reviews" })),
    el("div", { class: "btns" },
      el("button", { class: "btn", type: "button", onclick: () => {
        if (!f.reportValidity()) return;
        const v = Object.fromEntries(new FormData(f));
        run("/api/analyze-page", {
          url: v.url.trim(), title: v.title, page_text: v.page_text, html_snippet: v.html_snippet,
          price: num(v.price), market_ref_price: num(v.market_ref_price), reviews: parseReviews(v.reviews),
        }, renderPageResult);
      } }, "Phân tích trang"),
      el("button", { class: "btn ghost", type: "button", onclick: () => {
        const content = new FormData(f).get("page_text").trim();
        if (!content) return f.page_text.focus();
        run("/api/analyze-text", { content, context: "social_chat" }, renderTextResult);
      } }, "Chỉ phân tích đoạn chat")));
  $("page").replaceChildren(f);
  $("result").replaceChildren(el("p", { class: "muted" }, "Nhập dữ liệu rồi bấm Phân tích."));
}

// ---------- tabs ----------
let scenarios = [];
function select(i) {
  document.querySelectorAll(".tab").forEach((t, j) => t.setAttribute("aria-selected", String(j === i)));
  if (i < scenarios.length) {
    const p = scenarios[i].request_payload;
    showPage(p);
    run("/api/analyze-page", p, renderPageResult);
  } else {
    showPlayground();
  }
}

async function init() {
  checkHealth();
  try {
    scenarios = (await (await fetch("scenarios.json")).json()).scenarios;
  } catch {
    scenarios = [];
  }
  const labels = [...scenarios.map((s) => s.tab_label), "#5 Playground"];
  $("tabs").replaceChildren(...labels.map((label, i) =>
    el("button", { class: "tab", role: "tab", "aria-selected": "false", onclick: () => select(i) }, label)));
}

if (typeof document !== "undefined") document.addEventListener("DOMContentLoaded", init);
if (typeof module !== "undefined") module.exports = { parseReviews, num };
