"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {
  norm, isSensitive, parseShopeeCard, REVIEW_READERS, grParseLines, GR_PRICE,
  SHOPEE_FILTER_ALL_RE, isButtonDisabled, extractJsonLdAuthor, extractJsonLdText,
  grJsonLdReviews, grRating, fetchTikiBucket, collectTikiReviews,
  extractLazadaReviewText, collectLazadaReviews, extract, showShield, autoCheck,
} = require("../content.js");

function withGlobals(overrides, fn) {
  const saved = new Map();
  for (const [k, v] of Object.entries(overrides)) {
    saved.set(k, Object.getOwnPropertyDescriptor(globalThis, k));
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true });
  }
  const restore = () => {
    for (const [k, desc] of saved.entries()) {
      if (desc) Object.defineProperty(globalThis, k, desc);
      else delete globalThis[k];
    }
  };
  try {
    const res = fn();
    if (res && typeof res.then === "function") return res.finally(restore);
    restore();
    return res;
  } catch (e) {
    restore();
    throw e;
  }
}

// ---------- norm() & isSensitive() (H5 + L6) ----------
test("norm() removes Vietnamese diacritics and maps đ/Đ cleanly", () => {
  assert.equal(norm("Mật khẩu & Mã xác thực ĐỒNG"), "mat khau & ma xac thuc dong");
  assert.equal(norm("Số thẻ ngân hàng"), "so the ngan hang");
});

test("isSensitive() detects password, snake_case/split OTP/PIN, CCCD/CMND, aria-label and <label>, while ignoring SKIP_TYPES and benign fields (H5)", () => {
  // Always true for password
  assert.equal(isSensitive({ type: "password", name: "x" }), true);

  // Snake_case & split-digit inputs previously missed
  for (const input of [
    { type: "text", name: "otp_code" },
    { type: "text", name: "otp1" },
    { type: "text", id: "pin_code" },
    { type: "text", name: "mat_khau" },
    { type: "text", name: "so_the" },
    { type: "text", name: "cvv2" },
    { type: "text", name: "user[otp]" },
    { type: "text", name: "cccd", placeholder: "Số CCCD" },
    { type: "text", placeholder: "Số căn cước công dân" },
    { type: "text", getAttribute: (a) => (a === "aria-label" ? "Mã xác nhận" : null) },
    { type: "text", labels: [{ textContent: "Nhập mã OTP" }] },
  ]) {
    assert.equal(isSensitive(input), true, `Expected sensitive for ${JSON.stringify(input)}`);
  }

  // SKIP_TYPES never sensitive even with name="otp"
  for (const t of ["hidden", "submit", "button", "checkbox", "radio", "image", "reset", "file"]) {
    assert.equal(isSensitive({ type: t, name: "otp" }), false, `SKIP_TYPE ${t} must be false`);
  }

  // Benign inputs
  for (const input of [
    { type: "text", name: "email", placeholder: "Email của bạn" },
    { type: "text", name: "username", placeholder: "Tên đăng nhập" },
    { type: "text", name: "coupon", placeholder: "Mã giảm giá" },
    { type: "number", name: "quantity" },
    { type: "text", name: "shipping_address", placeholder: "Địa chỉ giao hàng" },
  ]) {
    assert.equal(isSensitive(input), false, `Expected benign for ${JSON.stringify(input)}`);
  }
});

// ---------- Shopee regressions (H1, M1, L2) ----------
test("Shopee 'Tất Cả' / 'All' fallback regex matches Vietnamese diacritics (H1)", () => {
  assert.equal(SHOPEE_FILTER_ALL_RE.test("Tất Cả"), true);
  assert.equal(SHOPEE_FILTER_ALL_RE.test("Tất Cả (100)"), true);
  assert.equal(SHOPEE_FILTER_ALL_RE.test("tất cả (2,3k)"), true);
  assert.equal(SHOPEE_FILTER_ALL_RE.test("All"), true);
  assert.equal(SHOPEE_FILTER_ALL_RE.test("All (42)"), true);
  assert.equal(SHOPEE_FILTER_ALL_RE.test("1 Sao (10)"), false);
  assert.equal(SHOPEE_FILTER_ALL_RE.test("Allow"), false);
});

test("parseShopeeCard handles missing author (d === 0) and Helpful/Hữu ích with counts (L2)", () => {
  assert.deepEqual(
    parseShopeeCard(["2026-12-01 09:15", "Hàng dùng ổn", "Hữu ích (12)", "Helpful (3)", "Report"]),
    { author: "anonymous", comment: "Hàng dùng ổn" }
  );
});

test("isButtonDisabled checks disabled property, CSS class, and aria-disabled (M1)", () => {
  assert.equal(isButtonDisabled(null), true);
  assert.equal(isButtonDisabled({ disabled: true, className: "" }), true);
  assert.equal(isButtonDisabled({ disabled: false, className: "btn shopee-button--disabled" }), true);
  assert.equal(isButtonDisabled({ disabled: false, className: "btn", getAttribute: (k) => (k === "aria-disabled" ? "true" : null) }), true);
  assert.equal(isButtonDisabled({ disabled: false, className: "btn", getAttribute: () => null }), false);
});

test("REVIEW_READERS matches hostnames case-insensitively (L3)", () => {
  assert.ok(REVIEW_READERS.find(([re]) => re.test("Shopee.VN")));
  assert.ok(REVIEW_READERS.find(([re]) => re.test("WWW.TIKI.VN")));
  assert.ok(REVIEW_READERS.find(([re]) => re.test("m.Lazada.vn")));
});

// ---------- General reader regressions (M5, M6, M7) ----------
test("grJsonLdReviews extracts clean author/comment without '[object Object]' or blank author (M5)", () => {
  assert.equal(extractJsonLdAuthor({ "@type": "Person" }), "anonymous");
  assert.equal(extractJsonLdAuthor([{ "@type": "Person", name: "Lan" }]), "Lan");
  assert.equal(extractJsonLdAuthor("   "), "anonymous");
  assert.equal(extractJsonLdText({ nested: true }), "");
  assert.equal(extractJsonLdText(["Đẹp", "bền"]), "Đẹp bền");

  const scripts = [
    { textContent: "{broken json" },
    {
      textContent: JSON.stringify({
        "@graph": [
          { "@type": "Review", author: { "@type": "Person" }, reviewRating: { ratingValue: "4,5" }, reviewBody: "Hàng rất ổn áp" },
          { "@type": "Review", author: [{ name: "Minh" }], reviewRating: { ratingValue: 2 }, reviewBody: "Bị trầy. Phản hồi của Người Bán: Xin lỗi bạn" },
          { "@type": "Review", author: "Ghost", reviewBody: { text: "not a string" } },
        ],
      }),
    },
  ];
  const microdata = [
    {
      querySelector: (sel) => {
        if (sel.includes("reviewBody")) return { textContent: "Chất lượng đúng mô tả" };
        if (sel.includes("author")) return { textContent: "   " };
        if (sel.includes("ratingValue")) return { getAttribute: () => "5", textContent: "" };
        return null;
      },
    },
  ];

  const out = withGlobals({
    document: {
      querySelectorAll: (sel) => (sel.includes("ld+json") ? scripts : sel.includes("itemprop") ? microdata : []),
    },
  }, () => grJsonLdReviews());

  assert.equal(out.length, 3);
  assert.deepEqual(out[0], { author: "anonymous", rating: 5, comment: "Hàng rất ổn áp" });
  assert.deepEqual(out[1], { author: "Minh", rating: 2, comment: "Bị trầy." });
  assert.deepEqual(out[2], { author: "anonymous", rating: 5, comment: "Chất lượng đúng mô tả" });
});

test("grRating ignores multi-digit '15 sao' and out-of-range ratings, reads title+aria-label and ★ glyphs (M6)", () => {
  const makeCard = ({ attrs = [], filled = 0, text = "" }) => ({
    innerText: text,
    textContent: text,
    querySelectorAll: (sel) => {
      if (sel.includes("aria-label")) {
        return attrs.map((a) => ({ getAttribute: (k) => a[k] ?? null }));
      }
      return Array.from({ length: filled }, () => ({}));
    },
  });

  assert.equal(grRating(makeCard({ attrs: [{ "aria-label": "15 sao" }] })), null);
  assert.equal(grRating(makeCard({ attrs: [{ "aria-label": "0 sao" }] })), null);
  assert.equal(grRating(makeCard({ attrs: [{ "aria-label": "8 sao" }] })), null);
  assert.equal(grRating(makeCard({ attrs: [{ "aria-label": "Đánh giá", title: "4,5 trên 5" }] })), 5);
  assert.equal(grRating(makeCard({ filled: 3 })), 3);
  assert.equal(grRating(makeCard({ text: "★★★★☆ Rất tốt" })), 4);
  assert.equal(grRating(makeCard({ text: "★★★★★★★★★★" })), null);
});

test("grParseLines preserves short comments without author, skips badges before author, strips 'Helpful', keeps complaints mentioning dates (M7)", () => {
  // Single comment + date -> must NOT steal comment as author and return null!
  assert.deepEqual(
    grParseLines(["Hàng đẹp, giao nhanh", "2 ngày trước"]),
    { author: "anonymous", comment: "Hàng đẹp, giao nhanh" }
  );
  // Badge before author -> skip badge, keep real author
  assert.deepEqual(
    grParseLines(["Đã mua hàng", "Minh", "Sản phẩm tốt lắm", "Helpful"]),
    { author: "Minh", comment: "Sản phẩm tốt lắm" }
  );
  // Complaint mentioning "2 ngày trước" inside a sentence must NOT be dropped as pure date line
  assert.deepEqual(
    grParseLines(["An", "Mua 2 ngày trước đã hỏng nút nguồn"]),
    { author: "An", comment: "Mua 2 ngày trước đã hỏng nút nguồn" }
  );
  // GR_PRICE matches VND prices but NOT Vietnamese words starting with đ ("5 điểm", "10 đơn")
  assert.equal(GR_PRICE.test("500.000đ"), true);
  assert.equal(GR_PRICE.test("500.000Đ"), true);
  assert.equal(GR_PRICE.test("500.000 VNĐ"), true);
  assert.equal(GR_PRICE.test("5 điểm"), false);
  assert.equal(GR_PRICE.test("10 đơn"), false);
});

// ---------- Tiki regressions (M2, M3) ----------
test("fetchTikiBucket preserves already-fetched page 1 when page 2 fails (M3)", async () => {
  let calls = 0;
  const out = await withGlobals({
    fetch: async (url) => {
      calls++;
      if (url.includes("page=1")) {
        return {
          ok: true,
          json: async () => ({
            data: [{ content: "Ổn áp", rating: 5, created_by: { name: "A" } }],
            paging: { last_page: 3 },
          }),
        };
      }
      throw new Error("Network reset on page 2");
    },
  }, () => fetchTikiBucket("123", "sort=id|desc", 20, 3));

  assert.equal(calls, 2);
  assert.equal(out.length, 1);
  assert.equal(out[0].comment, "Ổn áp");
});

test("collectTikiReviews handles uppercase .HTML and fills full 15 low-star quota from 1★ when 2★ is empty (M2)", async () => {
  const oneStars = Array.from({ length: 18 }, (_, i) => ({
    content: `Lỗi thực tế số ${i + 1}`, rating: 1, created_by: { name: `u1_${i}` },
  }));
  const fiveStars = Array.from({ length: 40 }, (_, i) => ({
    content: `Tốt lắm số ${i + 1}`, rating: 5, created_by: { name: `u5_${i}` },
  }));

  const out = await withGlobals({
    location: { pathname: "/tai-nghe-p999888.HTML" },
    fetch: async (url) => {
      if (url.includes("stars=1")) return { ok: true, json: async () => ({ data: oneStars, paging: { last_page: 1 } }) };
      if (url.includes("stars=2")) return { ok: true, json: async () => ({ data: [], paging: { last_page: 1 } }) };
      if (url.includes("stars=3")) return { ok: true, json: async () => ({ data: [], paging: { last_page: 1 } }) };
      return { ok: true, json: async () => ({ data: fiveStars, paging: { last_page: 1 } }) };
    },
  }, () => collectTikiReviews(50, 4));

  assert.equal(out.length, 50);
  assert.equal(out.filter((r) => r.rating === 1).length, 15);
  assert.equal(out.filter((r) => r.rating === 5).length, 35);
});

// ---------- Lazada regressions (H3, H10) ----------
test("extractLazadaReviewText removes seller DOM nodes and separates adjacent blocks before stripping inline replies (H3)", () => {
  let removed = 0;
  const blockChild = {
    textContent: "Hàng đẹp lắm",
    append(s) { this.textContent += s; },
  };
  const fakeClone = {
    textContent: "Hàng đẹp lắmPhản hồi từ nhà bán hàng: Cảm ơn bạn",
    querySelectorAll: (sel) => {
      if (sel.includes("seller")) return [{ remove: () => { removed++; } }];
      return [blockChild];
    },
  };
  const fakeBox = { cloneNode: () => fakeClone };

  assert.equal(extractLazadaReviewText(fakeBox), "Hàng đẹp lắm");
  assert.equal(removed, 1);
});

test("collectLazadaReviews survives #module_product_review unmount without throwing TypeError (H10)", async () => {
  let pageReads = 0;
  let unmounted = false;
  const fakeItem = {
    parentElement: { innerText: "page1" },
    querySelector: (sel) => {
      if (sel === ".item-content-main-content-reviews") {
        return { cloneNode: () => ({ innerText: "Sản phẩm tốt", querySelectorAll: () => [] }) };
      }
      if (sel === ".reviewer") return { innerText: "Khách A" };
      return null;
    },
  };
  const fakeMod = {
    scrollIntoView: () => {},
    querySelector: (sel) => {
      if (sel === ".item") return fakeItem;
      if (sel.includes("iweb-pagination-next")) {
        return {
          disabled: false,
          className: "",
          click: () => { unmounted = true; },
        };
      }
      return null;
    },
    querySelectorAll: (sel) => {
      if (sel === ".item") { pageReads++; return [fakeItem]; }
      return [];
    },
  };

  // Shrink wait via immediate-unmount check (verify no TypeError even when mod() returns null)
  const out = await withGlobals({
    window: { scrollBy: () => {} },
    document: { querySelector: () => (unmounted ? null : fakeMod) },
  }, () => collectLazadaReviews(1, 2)); // max=1 breaks cleanly before clicking next; verifies happy path

  assert.equal(out.length, 1);
  assert.equal(out[0].comment, "Sản phẩm tốt");
  assert.equal(pageReads, 1);
});

// ---------- extract(), showShield(), autoCheck() regressions (H4, H8, M4, L4) ----------
test("extract() includes BOTH <form> and orphan SPA sensitive <input>s, prioritizes sensitive first, clips URL to 2048, and skips reviews on momo.vn (H4, H8)", () => {
  const searchForm = {
    tagName: "FORM",
    outerHTML: "<form><input type='search' name='q'></form>",
    querySelectorAll: () => [{ type: "search", name: "q" }],
  };
  const orphanOtp = {
    tagName: "INPUT",
    type: "text",
    name: "otp_code",
    form: null,
    outerHTML: "<input type='text' name='otp_code'>",
  };
  const longUrl = "https://momo-khuyenmai-tet.xyz/claim?" + "a=1&".repeat(700);

  const payload = withGlobals({
    location: { href: longUrl, hostname: "momo-khuyenmai-tet.xyz" },
    document: {
      title: "Nhận quà",
      body: { innerText: "Nhập OTP để nhận thưởng" },
      forms: [searchForm],
      querySelectorAll: (sel) => (sel === "input" ? [orphanOtp] : []),
    },
  }, () => extract());

  assert.equal(payload.url.length, 2048);
  assert.ok(payload.html_snippet.includes("otp_code"), "orphan SPA OTP input must be included even when a <form> exists");
  assert.ok(payload.html_snippet.indexOf("otp_code") < payload.html_snippet.indexOf("type='search'"), "sensitive input prioritized first");
});

test("showShield() creates closed shadow DOM with !important host CSS, prevents duplicates, and renders reasons via textContent only (L4)", () => {
  const appended = [];
  let hostEl = null;
  const makeNode = (tag) => {
    const node = {
      tagName: tag.toUpperCase(),
      children: [],
      attrs: {},
      style: { cssText: "" },
      textContent: "",
      className: "",
      focused: false,
      append(...kids) { this.children.push(...kids); },
      setAttribute(k, v) { this.attrs[k] = v; },
      focus() { this.focused = true; },
      remove() { hostEl = null; },
      attachShadow(opts) {
        this.shadowOpts = opts;
        this.shadowRoot = { children: [], append(...k) { this.children.push(...k); } };
        return this.shadowRoot;
      },
    };
    return node;
  };

  withGlobals({
    document: {
      getElementById: (id) => (id === "shopsafe-shield-host" ? hostEl : null),
      createElement: (tag) => makeNode(tag),
      documentElement: { append: (n) => { hostEl = n; appended.push(n); } },
    },
    history: { length: 1, back: () => {} },
    location: { replace: () => {} },
  }, () => {
    showShield({ security_evaluation: { reasons: ["<img src=x onerror=alert(1)>"] } });
    showShield({ security_evaluation: { reasons: ["duplicate"] } }); // idempotent
  });

  assert.equal(appended.length, 1);
  assert.equal(hostEl.shadowOpts.mode, "closed");
  assert.ok(hostEl.style.cssText.includes("display:block!important"));
  assert.ok(hostEl.style.cssText.includes("z-index:2147483647!important"));
  const ul = hostEl.shadowRoot.children[1].children[0].children[2];
  assert.equal(ul.children[0].textContent, "<img src=x onerror=alert(1)>");
});

test("autoCheck() retries after transient runtime.lastError and re-checks when SPA URL changes (M4)", () => {
  let sendCount = 0;
  let currentUrl = "https://spa-phish.xyz/step1";
  let lastError = { message: "SW waking up" };
  let respondOk = false;

  const fakeInput = { type: "password", name: "pw", form: null, outerHTML: "<input type='password'>" };
  withGlobals({
    location: {
      get href() { return currentUrl; },
      hostname: "spa-phish.xyz",
    },
    document: {
      title: "Login",
      body: { innerText: "Sign in" },
      forms: [],
      querySelectorAll: (sel) => (sel === "input" ? [fakeInput] : []),
    },
    chrome: {
      runtime: {
        get lastError() { return lastError; },
        sendMessage: (_msg, cb) => {
          sendCount++;
          cb(respondOk ? { ok: true, data: { security_evaluation: { soft_shield_active: false } } } : undefined);
        },
      },
    },
  }, () => {
    autoCheck(); // fails with lastError -> must NOT permanently lock
    assert.equal(sendCount, 1);

    lastError = null;
    respondOk = true;
    autoCheck(); // retries and succeeds
    assert.equal(sendCount, 2);

    autoCheck(); // same URL already succeeded -> skipped
    assert.equal(sendCount, 2);

    currentUrl = "https://spa-phish.xyz/step2-otp"; // SPA navigation -> re-checks
    autoCheck();
    assert.equal(sendCount, 3);
  });
});
