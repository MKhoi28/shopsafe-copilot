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
  for (const kid of kids.flat()) if (kid != null && kid !== false) n.append(kid instanceof Node ? kid : String(kid));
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

function formatSampleNote(reviews) {
  if (!reviews?.length) return null;
  let low = 0, mid = 0, high = 0, unrated = 0;
  for (const r of reviews) {
    if (r.rating === 1 || r.rating === 2) low++;
    else if (r.rating === 3) mid++;
    else if (r.rating === 4 || r.rating === 5) high++;
    else unrated++;
  }
  if (low + mid + high === 0) {
    return `Mẫu ${reviews.length} đánh giá gần nhất (trang không hiển thị số sao trong HTML).`;
  }
  const parts = [`${high} đánh giá 4–5★`, `${mid} đánh giá 3★`, `${low} đánh giá 1–2★`];
  if (unrated) parts.push(`${unrated} không rõ sao`);
  return `Mẫu phân tầng (${reviews.length} đánh giá): ${parts.join(" · ")}.`;
}

function render(r, ms) {
  const s = STATUS[r.overall_status] || { label: r.overall_status, cls: "warn" };
  const rev = r.review_evaluation;
  const sampleNote = formatSampleNote(rev.reviews_breakdown);
  fill($("result"),
    el("div", { class: `status ${s.cls}` }, el("div", { class: "label" }, s.label), `Điểm tin cậy: ${r.trust_score}/100`),
    el("p", {}, r.explanation),
    r.reason_codes?.length ? el("div", { class: "chips" }, r.reason_codes.map((c) => el("span", { class: "chip" }, REASONS[c] || c))) : null,
    list("Bằng chứng", r.security_evaluation.reasons),
    rev.total_reviews ? el("div", { class: "block" }, el("h3", {}, "Đánh giá"),
      el("div", {}, `${rev.seeding_count}/${rev.total_reviews} có dấu hiệu seeding (${rev.seeding_percentage}%).`),
      sampleNote ? el("p", { class: "muted sample-note" }, sampleNote) : null) : null,
    rev.reviews_breakdown?.length ? el("details", { class: "block" },
      el("summary", {}, `Xem từng đánh giá (${rev.reviews_breakdown.length})`),
      el("ul", { class: "revs" }, rev.reviews_breakdown.map((b) => el("li", { class: b.is_seeding ? "seeded" : "" },
        el("span", { class: "tag " + (b.is_seeding ? "seed" : "real") },
          `${b.is_seeding ? "Seeding" : "Thật"} ${Math.round(b.confidence * 100)}%`),
        ` ${"★".repeat(b.rating || 0)} ${b.comment}`)))) : null,
    list("Ưu điểm (người mua thật)", rev.pros),
    list("Nhược điểm (người mua thật)", rev.cons),
    r.suggested_actions?.length ? el("div", { class: "block" }, el("h3", {}, "Copilot đề xuất"),
      r.suggested_actions.map((a) => el("div", { class: "action" }, el("strong", {}, a.label),
        a.payload ? el("p", {}, a.payload) : null, a.payload ? copyButton(a.payload) : null))) : null,
    el("p", { class: "muted" }, `${ms} ms · ${r.llm_fallback ? "lời giải thích dạng mẫu" : "lời giải thích bởi AI"}`),
  );
}

async function analyzeActiveTab() {
  $("result").replaceChildren(el("p", {}, el("span", { class: "spinner", "aria-hidden": "true" }),
    "Đang lấy mẫu phân tầng tối đa 50 đánh giá (mới nhất + 1–3★, có thể mất 5–15 giây)…"));
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    let payload;
    try {
      payload = await chrome.tabs.sendMessage(tab.id, { type: "EXTRACT" });
    } catch {
      throw new Error("Không đọc được trang này. Hãy tải lại trang (F5) rồi thử lại. Trang chrome:// không được hỗ trợ.");
    }
    const t = performance.now();
    const r = await shopsafeAnalyze(payload);
    render(r, Math.round(performance.now() - t));
    // Shows what the extension could read, so a plain "An toàn" is not mistaken for a full review check.
    $("result").append(el("p", { class: "muted" },
      `Đã đọc: ${payload.page_text.length} ký tự · ${payload.reviews.length} đánh giá có bình luận (chỉ chấm sao thì không có chữ để đọc) · ${payload.html_snippet ? "có" : "không có"} biểu mẫu nhập liệu`));
    if (r.security_evaluation.soft_shield_active) chrome.tabs.sendMessage(tab.id, { type: "SHIELD", result: r }).catch(() => {});
  } catch (e) {
    $("result").replaceChildren(el("p", { class: "error" }, e.message.startsWith("Failed to fetch")
      ? "Không kết nối được backend. Kiểm tra backend đang chạy và địa chỉ trong config.js." : e.message));
  }
}

$("analyze").addEventListener("click", analyzeActiveTab);
$("backend").textContent = "Backend: " + self.SHOPSAFE_API;
