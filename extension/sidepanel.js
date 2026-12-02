"use strict";
const STATUS = {
  SAFE: { label: "An toàn", cls: "safe" },
  SUSPICIOUS_SEEDING: { label: "Đáng ngờ – cần kiểm tra", cls: "warn" },
  HIGH_RISK_SCAM: { label: "Rủi ro lừa đảo cao", cls: "danger" },
  CRITICAL_PHISHING: { label: "Nguy hiểm – trang giả mạo", cls: "critical" },
};
const REASONS = {
  TYPOSQUATTING_DOMAIN: "Tên miền giả mạo thương hiệu", SENSITIVE_OTP_PIN_FORM: "Đòi mật khẩu / OTP / PIN / CVV",
  PRICE_ANOMALY_DEEP_DISCOUNT: "Giá thấp bất thường (>60%)", DEPOSIT_REQUIRED: "Đòi đặt cọc trước",
  FOMO_URGENCY: "Thúc ép mua gấp", OFF_PLATFORM_TRANSFER: "Kéo ra ngoài sàn",
  BRAND_IMPERSONATION_TEXT: "Mạo danh ví/ngân hàng", HIGH_SEEDING_RATIO: "Nhiều đánh giá ảo",
};
const $ = (id) => document.getElementById(id);
// replaceChildren() turns null into the text "null", so drop empty optional parts first.
const fill = (node, ...kids) => node.replaceChildren(...kids.filter((k) => k != null && k !== false));

// textContent only: page and LLM text is untrusted.
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v != null) n.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) n.append(typeof Node !== "undefined" && kid instanceof Node ? kid : String(kid));
  return n;
}
const list = (title, items) =>
  items?.length ? el("div", { class: "block" }, el("h3", {}, title), el("ul", {}, items.map((x) => el("li", {}, x)))) : null;

function copyButton(text) {
  return el("button", { class: "btn ghost", onclick: async (e) => {
    try { await navigator.clipboard.writeText(text); e.target.textContent = "Đã sao chép ✓"; }
    catch { e.target.textContent = "Không sao chép được"; }
  } }, "Sao chép");
}

function clampStars(v) {
  if (v === null || v === "" || typeof v === "boolean") return 0;
  const n = Number(v);
  return Number.isFinite(n) ? Math.max(0, Math.min(5, Math.round(n))) : 0;
}

function formatSampleNote(reviews) {
  if (!Array.isArray(reviews) || !reviews.length) return null;
  let low = 0, mid = 0, high = 0, unrated = 0;
  for (const r of reviews) {
    const stars = clampStars(r?.rating);
    if (stars === 1 || stars === 2) low++;
    else if (stars === 3) mid++;
    else if (stars === 4 || stars === 5) high++;
    else unrated++;
  }
  if (low + mid + high === 0) {
    return `Mẫu ${reviews.length} đánh giá gần nhất (trang không hiển thị số sao trong HTML).`;
  }
  const parts = [`${high} đánh giá 4–5★`, `${mid} đánh giá 3★`, `${low} đánh giá 1–2★`];
  if (unrated) parts.push(`${unrated} không rõ sao`);
  return `Mẫu phân tầng (${reviews.length} đánh giá): ${parts.join(" · ")}.`;
}

function render(r, ms, sourceReviews = null) {
  const s = STATUS[r?.overall_status] || { label: r?.overall_status || "Không xác định", cls: "warn" };
  const rev = r?.review_evaluation || {};
  const sec = r?.security_evaluation || {};
  // Prefer original extracted ratings so unrated sites (e.g. Lazada) don't display backend's default 5★ coercion.
  const hasSource = Array.isArray(sourceReviews) && sourceReviews.length > 0;
  const sampleNote = formatSampleNote(hasSource ? sourceReviews : rev.reviews_breakdown);
  const trustScore = Number.isFinite(Number(r?.trust_score)) ? Number(r.trust_score) : 0;

  fill($("result"),
    el("div", { class: `status ${s.cls}` }, el("div", { class: "label" }, s.label), `Điểm tin cậy: ${trustScore}/100`),
    el("p", {}, r?.explanation || ""),
    r?.reason_codes?.length ? el("div", { class: "chips" }, r.reason_codes.map((c) => el("span", { class: "chip" }, REASONS[c] || c))) : null,
    list("Bằng chứng", sec.reasons),
    rev.total_reviews ? el("div", { class: "block" }, el("h3", {}, "Đánh giá"),
      el("div", {}, `${rev.seeding_count ?? 0}/${rev.total_reviews} có dấu hiệu seeding (${rev.seeding_percentage ?? 0}%).`),
      sampleNote ? el("p", { class: "muted sample-note" }, sampleNote) : null) : null,
    rev.reviews_breakdown?.length ? el("details", { class: "block" },
      el("summary", {}, `Xem từng đánh giá (${rev.reviews_breakdown.length})`),
      el("ul", { class: "revs" }, rev.reviews_breakdown.map((b, idx) => {
        const srcIdx = Number.isInteger(b?.index) ? b.index : idx;
        const rawRating = hasSource && srcIdx < sourceReviews.length ? sourceReviews[srcIdx]?.rating : b?.rating;
        const stars = "★".repeat(clampStars(rawRating));
        const conf = Number.isFinite(Number(b?.confidence)) ? ` ${Math.round(Number(b.confidence) * 100)}%` : "";
        return el("li", { class: b?.is_seeding ? "seeded" : "" },
          el("span", { class: "tag " + (b?.is_seeding ? "seed" : "real") }, `${b?.is_seeding ? "Seeding" : "Thật"}${conf}`),
          `${stars ? " " + stars : ""} ${b?.comment || ""}`);
      }))) : null,
    list("Ưu điểm (người mua thật)", rev.pros),
    list("Nhược điểm (người mua thật)", rev.cons),
    r?.suggested_actions?.length ? el("div", { class: "block" }, el("h3", {}, "Copilot đề xuất"),
      r.suggested_actions.map((a) => el("div", { class: "action" }, el("strong", {}, a?.label || ""),
        a?.payload ? el("p", {}, a.payload) : null, a?.payload ? copyButton(a.payload) : null))) : null,
    el("p", { class: "muted" }, `${ms} ms · ${r?.llm_fallback ? "lời giải thích dạng mẫu" : "lời giải thích bởi AI"}`),
  );
}

let activeRunSeq = 0;
let isAnalyzing = false;

async function analyzeActiveTab() {
  if (isAnalyzing) return;
  const mySeq = ++activeRunSeq;
  isAnalyzing = true;
  const btn = $("analyze");
  if (btn) btn.disabled = true;

  $("result").replaceChildren(el("p", {}, el("span", { class: "spinner", "aria-hidden": "true" }),
    "Đang lấy mẫu phân tầng tối đa 50 đánh giá (mới nhất + 1–3★, có thể mất 5–15 giây)…"));
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) throw new Error("Không tìm thấy tab đang mở để phân tích.");
    let payload;
    try {
      payload = await chrome.tabs.sendMessage(tab.id, { type: "EXTRACT" });
    } catch {
      throw new Error("Không đọc được trang này. Hãy tải lại trang (F5) rồi thử lại. Trang chrome:// không được hỗ trợ.");
    }
    if (!payload || typeof payload !== "object") {
      throw new Error("Không nhận được dữ liệu từ trang. Hãy tải lại trang (F5) rồi thử lại.");
    }
    const t = performance.now();
    const r = await shopsafeAnalyze(payload);
    if (mySeq !== activeRunSeq) return;
    render(r, Math.round(performance.now() - t), payload.reviews);
    // Shows what the extension could read, so a plain "An toàn" is not mistaken for a full review check.
    const textLen = String(payload.page_text || "").length;
    const revLen = Array.isArray(payload.reviews) ? payload.reviews.length : 0;
    $("result").append(el("p", { class: "muted" },
      `Đã đọc: ${textLen} ký tự · ${revLen} đánh giá có bình luận (chỉ chấm sao thì không có chữ để đọc) · ${payload.html_snippet ? "có" : "không có"} biểu mẫu nhập liệu`));
    if (r?.security_evaluation?.soft_shield_active) {
      chrome.tabs.sendMessage(tab.id, { type: "SHIELD", result: r }).catch(() => {});
    }
  } catch (e) {
    if (mySeq !== activeRunSeq) return;
    const msg = String(e?.message || e || "Đã xảy ra lỗi không xác định.");
    $("result").replaceChildren(el("p", { class: "error" }, msg.startsWith("Failed to fetch")
      ? "Không kết nối được backend. Kiểm tra backend đang chạy và địa chỉ trong config.js." : msg));
  } finally {
    if (mySeq === activeRunSeq) {
      isAnalyzing = false;
      if (btn) btn.disabled = false;
    }
  }
}

if (typeof document !== "undefined" && $("analyze")) {
  $("analyze").addEventListener("click", analyzeActiveTab);
  $("backend").textContent = "Backend: " + (typeof self !== "undefined" ? self.SHOPSAFE_API : "");
}

if (typeof module !== "undefined") module.exports = { clampStars, formatSampleNote, render, analyzeActiveTab, el };
