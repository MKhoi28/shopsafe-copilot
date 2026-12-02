"use strict";
const API = String(globalThis.SHOPSAFE_API || "").replace(/\/+$/, "");

const STATUS = {
  SAFE: { label: "An toàn", cls: "safe", icon: "i-shield-check" },
  SUSPICIOUS_SEEDING: { label: "Đáng ngờ – nhiều review ảo", cls: "warn", icon: "i-alert" },
  HIGH_RISK_SCAM: { label: "Rủi ro lừa đảo cao", cls: "danger", icon: "i-shield-alert" },
  CRITICAL_PHISHING: { label: "Nguy hiểm – trang giả mạo", cls: "critical", icon: "i-shield-alert" },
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
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) n.append(kid instanceof Node ? kid : String(kid));
  return n;
}
function icon(id) {
  const ns = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(ns, "svg");
  s.setAttribute("class", "ic");
  s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS(ns, "use");
  u.setAttribute("href", "#" + id);
  s.append(u);
  return s;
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
  const h = $("health"), txt = h.querySelector(".health-text");
  try {
    const { data } = await call("/health");
    const ready = Object.values(data.models_loaded || {}).every(Boolean);
    h.className = "health " + (ready ? "ok" : "bad");
    txt.textContent = ready ? "AI đang hoạt động" : "AI đang khởi động…";
  } catch {
    h.className = "health bad";
    txt.textContent = "Mất kết nối AI";
  }
}

// ---------- input parsing ----------
function parseReviews(text) {
  // One review per line: "5 | comment" or just "comment".
  return text.split("\n").map((l) => l.trim()).filter(Boolean).map((l, i) => {
    const m = l.match(/^([1-5])\s*\|\s*(.+)$/);
    return { author: `user_${i + 1}`, rating: m ? Number(m[1]) : null, comment: m ? m[2] : l };
  });
}
// VND is whole numbers and Vietnamese writes thousands as "8.000.000", so keep digits only.
const num = (v) => Number(String(v ?? "").replace(/\D/g, "")) || null;
// People paste "shopee.vn/abc" without a scheme; the backend's domain checks need one.
const withScheme = (u) => (/^[a-z][a-z0-9+.-]*:\/\//i.test(u) ? u : "https://" + u);

// ---------- report ----------
function copyButton(text) {
  return el("button", { class: "btn btn-sm btn-ghost", type: "button", onclick: async (e) => {
    const b = e.currentTarget;
    try { await navigator.clipboard.writeText(text); b.replaceChildren(icon("i-check"), "Đã sao chép"); }
    catch { b.textContent = "Không sao chép được"; }
  } }, icon("i-copy"), "Sao chép tin nhắn");
}

function verdict(status, score, scoreLabel, heading, explanation, codes) {
  const s = STATUS[status] || { label: status, cls: "warn", icon: "i-alert" };
  return el("article", { class: `card verdict ${s.cls}` },
    el("div", { class: "gauge", style: `--v:${Number(score) || 0}`, role: "img", "aria-label": `${scoreLabel}: ${score}/100` },
      el("div", {}, el("b", {}, score), el("small", {}, scoreLabel))),
    el("div", {},
      el("span", { class: "verdict-badge" }, icon(s.icon), s.label),
      heading ? el("h3", {}, heading) : null,
      el("p", {}, explanation),
      codes?.length ? el("div", { class: "chips" }, codes.map((c) => el("span", { class: "chip" }, REASONS[c] || c))) : null));
}

const panel = (title, iconId, wide, ...body) =>
  el("section", { class: "card panel" + (wide ? " wide" : "") }, el("h4", {}, icon(iconId), title), ...body);

function kvRow(k, v, tone) { return el("div", {}, el("dt", {}, k), el("dd", { class: tone || "" }, v)); }

function actionsPanel(actions) {
  if (!actions?.length) return null;
  return panel("Copilot làm thay bạn", "i-send", true,
    actions.map((a) => el("div", { class: "action" },
      el("strong", {}, a.label),
      a.payload ? el("blockquote", {}, a.payload) : null,
      a.payload ? copyButton(a.payload) : null,
      // These two have no payload, so tell the user what to actually do.
      a.type === "BLOCK_AND_RETURN" ? el("p", { class: "meta", style: "margin:0" }, "Đóng tab trang này ngay. Không nhập mật khẩu, OTP hay số thẻ.") : null,
      a.type === "REPORT_SCAM" ? el("a", { class: "btn btn-sm btn-ghost", href: "https://chongluadao.vn", target: "_blank", rel: "noopener" }, "Báo cáo tại chongluadao.vn") : null)));
}

function reviewsPanel(rev) {
  if (!rev.total_reviews) return null;
  const realPct = 100 - rev.seeding_percentage;
  return panel(`Phân tích ${rev.total_reviews} đánh giá`, "i-star", true,
    el("p", { style: "margin:0" }, el("b", {}, `${rev.seeding_count}/${rev.total_reviews}`), ` đánh giá có dấu hiệu seeding (${rev.seeding_percentage}%).`),
    el("div", { class: "split-bar", "aria-hidden": "true" },
      el("span", { class: "real", style: `width:${realPct}%` }), el("span", { class: "fake", style: `width:${rev.seeding_percentage}%` })),
    el("div", { class: "legend" },
      el("span", { style: "--c:var(--safe)" }, `Người mua thật: ${rev.authentic_count}`),
      el("span", { style: "--c:var(--critical)" }, `Review ảo: ${rev.seeding_count}`)),
    rev.authentic_summary ? el("p", { class: "meta" }, rev.authentic_summary) : null,
    rev.reviews_breakdown?.length
      ? el("ul", { class: "revs" }, rev.reviews_breakdown.map((b) => el("li", { class: b.is_seeding ? "seeded" : "" },
          el("span", { class: "tag " + (b.is_seeding ? "seed" : "real") },
            `${b.is_seeding ? "Ảo" : "Thật"} ${Math.round(b.confidence * 100)}%`),
          b.rating ? el("span", { class: "stars", "aria-label": `${b.rating} sao` }, "★".repeat(b.rating)) : null,
          el("span", { class: "rv-text" }, b.comment))))
      : null);
}

function pcPanel(title, items, kind, wide) {
  if (!items?.length) return null;
  return panel(title, kind === "pros" ? "i-plus" : "i-minus", wide,
    el("ul", { class: `pc ${kind}` }, items.map((x) => el("li", {}, icon(kind === "pros" ? "i-check" : "i-x"), el("span", {}, x)))));
}

function hostOf(u) { try { return new URL(u).host; } catch { return u; } }

function renderPageResult(r, ms, req) {
  const sec = r.security_evaluation, scam = r.scam_evaluation, rev = r.review_evaluation, pa = sec.price_anomaly;
  $("report").replaceChildren(
    verdict(r.overall_status, r.trust_score, "Điểm tin cậy", req.title || hostOf(req.url), r.explanation, r.reason_codes),
    el("div", { class: "report-grid" },
      panel("Kiểm tra bảo mật", "i-lock", !sec.reasons?.length,
        el("dl", { class: "kv" },
          kvRow("Tên miền", sec.is_typosquatting ? `Nhái ${sec.target_brand || "thương hiệu"}` : "Không thấy dấu hiệu nhái", sec.is_typosquatting ? "bad" : "good"),
          kvRow("Biểu mẫu nhạy cảm", sec.suspicious_fields?.length ? sec.suspicious_fields.join(", ") : "Không có", sec.suspicious_fields?.length ? "bad" : "good"),
          kvRow("Nội dung", scam.scam_category === "clean" ? "Không phát hiện lừa đảo" : `${SCAM_CATEGORY[scam.scam_category] || scam.scam_category} · ${scam.risk_score}/100`, scam.scam_category === "clean" ? "good" : "bad"),
          pa.discount_percent != null ? kvRow("Giá so với thị trường", `Thấp hơn ${pa.discount_percent}%`, pa.is_anomalous ? "bad" : "") : null)),
      sec.reasons?.length ? panel("Bằng chứng cụ thể", "i-alert", false, el("ul", {}, sec.reasons.map((x) => el("li", {}, x)))) : null,
      reviewsPanel(rev),
      // A lone pros or cons list spans the full row instead of leaving half of it empty.
      pcPanel("Ưu điểm (từ người mua thật)", rev.pros, "pros", !rev.cons?.length),
      pcPanel("Nhược điểm (từ người mua thật)", rev.cons, "cons", !rev.pros?.length),
      actionsPanel(r.suggested_actions)),
    el("p", { class: "meta" }, `Phân tích trong ${ms} ms · ${r.llm_fallback ? "giải thích theo mẫu (LLM tạm bận)" : "giải thích bởi AI"}`),
  );
  if (sec.soft_shield_active) showShield(sec.reasons);
}

function renderTextResult(r, ms) {
  $("report").replaceChildren(
    verdict(r.overall_status, r.risk_score, "Mức rủi ro",
      r.scam_category === "clean" ? null : `Dạng lừa đảo: ${SCAM_CATEGORY[r.scam_category] || r.scam_category}`, r.explanation, r.detected_patterns),
    r.counter_action_script
      ? actionsPanel([{ label: "Tin nhắn trả lời gợi ý", payload: r.counter_action_script }])
      : null,
    el("p", { class: "meta" }, `Phân tích trong ${ms} ms · ${r.llm_fallback ? "giải thích theo mẫu (LLM tạm bận)" : "giải thích bởi AI"}`),
  );
}

let busy = false;
async function run(path, body, render) {
  if (busy) return;
  busy = true;
  document.querySelectorAll(".checker button[type=submit], .example").forEach((b) => (b.disabled = true));
  const sec = $("ket-qua");
  sec.hidden = false;
  $("report").replaceChildren(el("div", { class: "card loading" }, el("span", { class: "spinner", "aria-hidden": "true" }),
    "AI đang đọc trang, chấm từng đánh giá và kiểm tra bảo mật…"));
  sec.scrollIntoView({ block: "start" });
  try {
    const { data, ms } = await call(path, body);
    render(data, ms, body);
  } catch (e) {
    $("report").replaceChildren(el("div", { class: "card error-box" },
      el("h3", {}, "Chưa phân tích được"),
      el("p", {}, e.message === "Failed to fetch" ? "Không kết nối được máy chủ AI. Vui lòng thử lại sau ít phút." : e.message)));
  } finally {
    busy = false;
    document.querySelectorAll(".checker button[type=submit], .example").forEach((b) => (b.disabled = false));
  }
}

// ---------- Soft Shield ----------
let shieldReturn = null;
function showShield(reasons) {
  shieldReturn = document.activeElement;
  $("shield-reasons").replaceChildren(...(reasons || []).map((x) => el("li", {}, x)));
  $("shield").hidden = false;
  $("shield-close").focus();
}
function hideShield() {
  $("shield").hidden = true;
  (shieldReturn && document.contains(shieldReturn) ? shieldReturn : $("report")).focus?.();
}

// ---------- checker forms ----------
function setMode(mode) {
  for (const [tab, form] of [["tab-page", "form-page"], ["tab-text", "form-text"]]) {
    const on = form === "form-" + mode;
    $(tab).setAttribute("aria-selected", String(on));
    $(tab).tabIndex = on ? 0 : -1;
    $(form).hidden = !on;
  }
}

function submitPage(e) {
  e?.preventDefault();
  const f = $("form-page"), url = f.url.value.trim();
  f.url.setAttribute("aria-invalid", String(!url));
  if (!url) return f.url.focus();
  const v = Object.fromEntries(new FormData(f));
  run("/api/analyze-page", {
    url: withScheme(url), title: v.title.trim(), page_text: v.page_text, html_snippet: v.html_snippet,
    price: num(v.price), market_ref_price: num(v.market_ref_price), reviews: parseReviews(v.reviews),
  }, renderPageResult);
}

function submitText(e) {
  e.preventDefault();
  const t = $("form-text").content, content = t.value.trim();
  t.setAttribute("aria-invalid", String(!content));
  if (!content) return t.focus();
  run("/api/analyze-text", { content, context: "social_chat" }, renderTextResult);
}

function loadExample(s) {
  const p = s.request_payload, f = $("form-page");
  setMode("page");
  f.url.value = p.url || "";
  f.title.value = p.title || "";
  f.page_text.value = p.page_text || "";
  f.price.value = p.price ? Number(p.price).toLocaleString("vi-VN") : "";
  f.market_ref_price.value = p.market_ref_price ? Number(p.market_ref_price).toLocaleString("vi-VN") : "";
  f.html_snippet.value = p.html_snippet || "";
  f.reviews.value = (p.reviews || []).map((r) => (r.rating ? `${r.rating} | ${r.comment}` : r.comment)).join("\n");
  $("more").open = true;
  submitPage();
}

const EXAMPLE_TONE = { SAFE: "var(--safe)", SUSPICIOUS_SEEDING: "var(--warn)", HIGH_RISK_SCAM: "var(--danger)", CRITICAL_PHISHING: "var(--critical)" };

async function init() {
  checkHealth();
  $("api-link").href = API + "/health";
  $("form-page").addEventListener("submit", submitPage);
  $("form-text").addEventListener("submit", submitText);
  $("tab-page").addEventListener("click", () => setMode("page"));
  $("tab-text").addEventListener("click", () => setMode("text"));
  $("tab-page").parentElement.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const next = $("tab-page").getAttribute("aria-selected") === "true" ? "text" : "page";
    setMode(next);
    $("tab-" + next).focus();
  });
  $("shield-close").addEventListener("click", hideShield);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("shield").hidden) hideShield(); });

  const menu = $("menu-btn"), links = $("nav-links");
  menu.addEventListener("click", () => {
    const open = links.classList.toggle("open");
    menu.setAttribute("aria-expanded", String(open));
  });
  links.addEventListener("click", (e) => {
    if (e.target.closest("a")) { links.classList.remove("open"); menu.setAttribute("aria-expanded", "false"); }
  });

  try {
    const { scenarios } = await (await fetch("scenarios.json")).json();
    $("examples").replaceChildren(...scenarios.map((s) =>
      el("button", { class: "example", type: "button", onclick: () => loadExample(s) },
        el("span", { class: "dot", style: `background:${EXAMPLE_TONE[s.expected_overall_status] || "var(--muted)"}` }),
        s.tab_label.replace(/^#\d+\s*/, ""))));
  } catch {
    $("examples").closest(".examples").hidden = true;
  }
}

if (typeof document !== "undefined") document.addEventListener("DOMContentLoaded", init);
if (typeof module !== "undefined") module.exports = { parseReviews, num, withScheme };
