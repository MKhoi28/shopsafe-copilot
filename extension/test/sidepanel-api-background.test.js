"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { shopsafeAnalyze } = require("../api.js");
const { handleBackgroundMessage } = require("../background.js");
const { clampStars, formatSampleNote, render, analyzeActiveTab } = require("../sidepanel.js");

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

class FakeNode {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.className = "";
    this.attrs = {};
    this.children = [];
    this.disabled = false;
  }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener() {}
  append(...kids) { this.children.push(...kids); }
  replaceChildren(...kids) { this.children = [...kids]; }
  text() {
    return this.children.map((c) => (c instanceof FakeNode ? c.text() : String(c))).join("");
  }
}

// ---------- api.js regressions (H9) ----------
test("shopsafeAnalyze returns JSON on 200, surfaces backend error message on 4xx/5xx, rejects HTML captive portal 200, handles timeout and empty config (H9)", async () => {
  // 1. Happy path
  const ok = await withGlobals({
    self: { SHOPSAFE_API: "https://shopsafe-api.duckdns.org/" },
    fetch: async (url) => {
      assert.equal(url, "https://shopsafe-api.duckdns.org/api/analyze-page");
      return { ok: true, status: 200, json: async () => ({ overall_status: "SAFE", trust_score: 97 }) };
    },
  }, () => shopsafeAnalyze({ url: "https://tiki.vn" }));
  assert.equal(ok.overall_status, "SAFE");

  // 2. Backend structured JSON error
  await assert.rejects(() => withGlobals({
    self: { SHOPSAFE_API: "https://shopsafe-api.duckdns.org" },
    fetch: async () => ({ ok: false, status: 422, json: async () => ({ error: { message: "URL too long" } }) }),
  }, () => shopsafeAnalyze({})), /URL too long/);

  // 3. HTTP 502 plain text
  await assert.rejects(() => withGlobals({
    self: { SHOPSAFE_API: "https://shopsafe-api.duckdns.org" },
    fetch: async () => ({ ok: false, status: 502, json: async () => { throw new SyntaxError("Unexpected token <"); } }),
  }, () => shopsafeAnalyze({})), /HTTP 502/);

  // 4. HTTP 200 captive portal HTML (non-JSON) must throw instead of returning {}
  await assert.rejects(() => withGlobals({
    self: { SHOPSAFE_API: "https://shopsafe-api.duckdns.org" },
    fetch: async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError("Unexpected token <"); } }),
  }, () => shopsafeAnalyze({})), /không hợp lệ/);

  // 5. Fetch timeout aborts cleanly
  await assert.rejects(() => withGlobals({
    self: { SHOPSAFE_API: "https://shopsafe-api.duckdns.org" },
    fetch: (_url, opts) => new Promise((_resolve, reject) => {
      opts.signal.addEventListener("abort", () => {
        const err = new Error("Aborted");
        err.name = "AbortError";
        reject(err);
      });
    }),
  }, () => shopsafeAnalyze({}, { timeoutMs: 25 })), /Quá thời gian chờ/);

  // 6. Missing SHOPSAFE_API
  await assert.rejects(() => withGlobals({
    self: { SHOPSAFE_API: "" },
  }, () => shopsafeAnalyze({})), /Thiếu địa chỉ backend/);
});

// ---------- background.js regressions (L5) ----------
test("handleBackgroundMessage handles ANALYZE success, Error/non-Error failures, and ignores unrelated messages (L5)", async () => {
  // Unrelated message
  assert.equal(handleBackgroundMessage({ type: "PING" }, null, () => { throw new Error("should not reply"); }), false);

  // Success
  const res1 = await new Promise((resolve) => {
    const keepOpen = handleBackgroundMessage({ type: "ANALYZE", payload: { url: "https://a.vn" } }, null, resolve, async () => ({ ok: 1 }));
    assert.equal(keepOpen, true);
  });
  assert.deepEqual(res1, { ok: true, data: { ok: 1 } });

  // Non-Error rejection string
  const res2 = await new Promise((resolve) => {
    handleBackgroundMessage({ type: "ANALYZE", payload: {} }, null, resolve, async () => { throw "network down"; });
  });
  assert.deepEqual(res2, { ok: false, error: "network down" });
});

// ---------- sidepanel.js regressions (H2, H6, H7) ----------
test("clampStars and formatSampleNote handle Lazada unrated reviews and invalid ratings (H2, H7)", () => {
  assert.equal(clampStars(-3), 0);
  assert.equal(clampStars(Infinity), 0);
  assert.equal(clampStars(NaN), 0);
  assert.equal(clampStars(true), 0);
  assert.equal(clampStars(null), 0);
  assert.equal(clampStars(9), 5);
  assert.equal(clampStars(4), 4);

  assert.equal(
    formatSampleNote([{ rating: null }, { rating: null }]),
    "Mẫu 2 đánh giá gần nhất (trang không hiển thị số sao trong HTML)."
  );
  assert.equal(
    formatSampleNote([{ rating: 5 }, { rating: 4 }, { rating: 3 }, { rating: 1 }, { rating: null }]),
    "Mẫu phân tầng (5 đánh giá): 2 đánh giá 4–5★ · 1 đánh giá 3★ · 1 đánh giá 1–2★ · 1 không rõ sao."
  );
});

test("render() uses original Lazada unrated sourceReviews instead of backend coerced 5★ and survives malformed/XSS payloads (H2, H7)", () => {
  const resultEl = new FakeNode("div");
  const backendResp = {
    overall_status: "SAFE",
    trust_score: 95,
    explanation: "<script>alert(1)</script>An toàn",
    reason_codes: [],
    security_evaluation: { reasons: [] },
    review_evaluation: {
      total_reviews: 2,
      seeding_count: 0,
      seeding_percentage: 0,
      reviews_breakdown: [
        { index: 0, rating: 5, is_seeding: false, confidence: 0.99, comment: "Giao nhanh" },
        { index: 1, rating: 5, is_seeding: false, confidence: undefined, comment: "Ổn áp" },
      ],
    },
  };
  const lazadaSourceReviews = [{ rating: null, comment: "Giao nhanh" }, { rating: null, comment: "Ổn áp" }];

  withGlobals({
    Node: FakeNode,
    document: {
      getElementById: (id) => (id === "result" ? resultEl : null),
      createElement: (tag) => new FakeNode(tag),
    },
  }, () => {
    render(backendResp, 420, lazadaSourceReviews);
    const renderedText = resultEl.text();
    assert.ok(renderedText.includes("trang không hiển thị số sao trong HTML"), "Lazada must show unrated sample note");
    assert.ok(!renderedText.includes("★★★★★"), "Lazada must NOT render fake 5★ stars");
    assert.ok(!renderedText.includes("NaN%"), "Missing confidence must NOT render NaN%");
    assert.ok(renderedText.includes("<script>alert(1)</script>"), "XSS text stays plain text");

    // Malformed / empty backend object with negative rating must NOT throw TypeError or RangeError
    render({
      overall_status: "UNKNOWN",
      review_evaluation: {
        total_reviews: 1,
        reviews_breakdown: [{ rating: -5, is_seeding: true, confidence: 0.8, comment: "Bad" }],
      },
    }, 10);
    assert.ok(resultEl.text().includes("Điểm tin cậy: 0/100"));
  });
});

test("analyzeActiveTab() guards against double-click races, undefined payload, and non-Error rejections (H6, H7)", async () => {
  const resultEl = new FakeNode("div");
  const analyzeBtn = new FakeNode("button");
  let extractCalls = 0;
  let releaseExtract;

  await withGlobals({
    Node: FakeNode,
    document: {
      getElementById: (id) => (id === "result" ? resultEl : id === "analyze" ? analyzeBtn : null),
      createElement: (tag) => new FakeNode(tag),
    },
    chrome: {
      tabs: {
        query: async () => [{ id: 7 }],
        sendMessage: () => {
          extractCalls++;
          return new Promise((resolve) => { releaseExtract = resolve; });
        },
      },
    },
    shopsafeAnalyze: async () => { throw "string rejection without .message"; },
  }, async () => {
    const p1 = analyzeActiveTab();
    assert.equal(analyzeBtn.disabled, true);
    const p2 = analyzeActiveTab(); // double-click while p1 is running -> ignored
    await p2;
    assert.equal(extractCalls, 1);

    releaseExtract({ page_text: "hello", reviews: [], html_snippet: "" });
    await p1;
    assert.equal(analyzeBtn.disabled, false);
    assert.ok(resultEl.text().includes("string rejection without .message"));
  });

  // Undefined payload from sendMessage -> clean Vietnamese error instead of TypeError
  await withGlobals({
    Node: FakeNode,
    document: {
      getElementById: (id) => (id === "result" ? resultEl : id === "analyze" ? analyzeBtn : null),
      createElement: (tag) => new FakeNode(tag),
    },
    chrome: {
      tabs: {
        query: async () => [{ id: 8 }],
        sendMessage: async () => undefined,
      },
    },
  }, async () => {
    await analyzeActiveTab();
    assert.ok(resultEl.text().includes("Không nhận được dữ liệu từ trang"));
    assert.equal(analyzeBtn.disabled, false);
  });
});
