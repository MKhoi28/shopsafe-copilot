"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {
  stratifiedSampleReviews, STRATA_DEFAULTS, normalizeRating,
  parseShopeeCard, grParseLines, stripSellerReply, isNonReviewHost,
} = require("../content.js");

function makeReviews(counts) {
  const out = [];
  let idx = 0;
  for (const [rating, n] of counts) {
    for (let i = 0; i < n; i++) {
      idx++;
      out.push({
        author: `user_${idx}`,
        rating,
        comment: `Review number ${idx} with rating ${rating}`,
      });
    }
  }
  return out;
}

test("stratifiedSampleReviews hits exact 30/15/5 quota on large 6000-review style pool", () => {
  const pool = makeReviews([[5, 120], [4, 30], [3, 12], [2, 10], [1, 15]]);
  const sample = stratifiedSampleReviews(pool, 50);

  assert.equal(sample.length, 50);
  const low = sample.filter((r) => r.rating === 1 || r.rating === 2);
  const mid = sample.filter((r) => r.rating === 3);
  const high = sample.filter((r) => r.rating === 4 || r.rating === 5);

  assert.equal(low.length, STRATA_DEFAULTS.lowStarQuota);
  assert.equal(mid.length, STRATA_DEFAULTS.midStarQuota);
  assert.equal(high.length, STRATA_DEFAULTS.newestQuota);

  // First 15 items (fed to backend LLM as genuine[:15]) must include both high-star and low-star reviews.
  const first15 = sample.slice(0, 15);
  assert.ok(first15.some((r) => r.rating >= 4), "first 15 should include high-star reviews");
  assert.ok(first15.some((r) => r.rating <= 2), "first 15 should include 1-2 star complaints");
  assert.ok(first15.some((r) => r.rating === 3), "first 15 should include 3 star reviews");
});

test("stratifiedSampleReviews backfills missing 3-star slots with newest reviews first even when extra 1-2 star exist", () => {
  // Put 1-2★ first in input to verify backfill explicitly prefers newest/default over surplus 1-2★.
  const pool = makeReviews([[1, 25], [3, 2], [5, 45]]);
  const sample = stratifiedSampleReviews(pool, 50);

  assert.equal(sample.length, 50);
  assert.equal(sample.filter((r) => r.rating === 1).length, 15);
  assert.equal(sample.filter((r) => r.rating === 3).length, 2);
  assert.equal(sample.filter((r) => r.rating === 5).length, 33); // 30 base + 3 missing from 3★
});

test("stratifiedSampleReviews spills backfill to 3-star and 1-2 star only when newest reviews run out", () => {
  const pool = makeReviews([[5, 10], [3, 10], [1, 40]]);
  const sample = stratifiedSampleReviews(pool, 50);

  assert.equal(sample.length, 50);
  assert.equal(sample.filter((r) => r.rating === 5).length, 10);
  assert.equal(sample.filter((r) => r.rating === 3).length, 10);
  assert.equal(sample.filter((r) => r.rating === 1).length, 30);
});

test("stratifiedSampleReviews backfills unused low/mid quota up to 50", () => {
  const pool = makeReviews([[5, 70], [1, 3], [3, 2]]);
  const sample = stratifiedSampleReviews(pool, 50);

  assert.equal(sample.length, 50);
  assert.equal(sample.filter((r) => r.rating === 1).length, 3);
  assert.equal(sample.filter((r) => r.rating === 3).length, 2);
  assert.equal(sample.filter((r) => r.rating === 5).length, 45);
});

test("stratifiedSampleReviews handles unrated reviews (Lazada style) and deduplicates case/whitespace variants", () => {
  const pool = [
    ...makeReviews([[null, 60]]),
    { author: "USER_1", rating: null, comment: "  review   number 1 with rating null " }, // case/space duplicate
    { author: "empty", rating: 5, comment: "   " }, // blank comment dropped
  ];
  const sample = stratifiedSampleReviews(pool, 50);
  assert.equal(sample.length, 50);
  assert.equal(sample[0].author, "user_1");
  assert.equal(sample[49].author, "user_50");
});

test("stratifiedSampleReviews handles empty/null/zero/float max and oversubscribed custom opts (M9)", () => {
  assert.deepEqual(stratifiedSampleReviews([], 50), []);
  assert.deepEqual(stratifiedSampleReviews(null, 50), []);
  assert.deepEqual(stratifiedSampleReviews(makeReviews([[5, 5]]), 0), []);
  assert.deepEqual(stratifiedSampleReviews(makeReviews([[5, 5]]), -3), []);

  const pool = makeReviews([[5, 20], [3, 10], [1, 20]]);
  const floatMax = stratifiedSampleReviews(pool, 10.7);
  assert.equal(floatMax.length, 10);

  const clamped = stratifiedSampleReviews(pool, 10, { lowStarQuota: 8, midStarQuota: 5, newestQuota: 5 });
  assert.equal(clamped.length, 10);
  assert.equal(clamped.filter((r) => r.rating === 1).length, 8);
  assert.equal(clamped.filter((r) => r.rating === 3).length, 2);
});

test("normalizeRating handles decimals/commas and rejects booleans, blanks, and out-of-range values (M9)", () => {
  assert.equal(normalizeRating(5), 5);
  assert.equal(normalizeRating("4.6"), 5);
  assert.equal(normalizeRating("4,5"), 5);
  assert.equal(normalizeRating("1"), 1);
  assert.equal(normalizeRating(true), null);
  assert.equal(normalizeRating(false), null);
  assert.equal(normalizeRating(""), null);
  assert.equal(normalizeRating(null), null);
  assert.equal(normalizeRating(undefined), null);
  assert.equal(normalizeRating(0), null);
  assert.equal(normalizeRating(6), null);
  assert.equal(normalizeRating(NaN), null);
});

test("stratifiedSampleReviews keeps all unique reviews when total <= max", () => {
  const pool = makeReviews([[5, 8], [1, 4], [3, 2]]);
  const sample = stratifiedSampleReviews(pool, 50);
  assert.equal(sample.length, 14);
  assert.equal(sample.filter((r) => r.rating === 1).length, 4);
});

test("existing pure parsers remain intact", () => {
  const parsed = parseShopeeCard(["buyer_a", "2026-11-28 10:20 | Phân loại: Đen", "Hàng dùng ổn", "Phản hồi của người bán", "Cảm ơn bạn"]);
  assert.deepEqual(parsed, { author: "buyer_a", comment: "Hàng dùng ổn" });

  const generic = grParseLines(["Minh", "2 ngày trước", "Sản phẩm tốt nhưng giao hơi chậm", "Hữu ích"]);
  assert.deepEqual(generic, { author: "Minh", comment: "Sản phẩm tốt nhưng giao hơi chậm" });
});

test("seller responses (VN, EN, colon, inline, glued DOM) stripped without hurting real buyer reviews (H3)", () => {
  // Shopee English UI
  const en = parseShopeeCard(["buyer_en", "2026-12-01 09:15 | Variation: Black", "Good quality", "Seller's Response", "Thank you for your support!"]);
  assert.deepEqual(en, { author: "buyer_en", comment: "Good quality" });

  // Curly apostrophe + colon
  const curly = parseShopeeCard(["buyer_en2", "2026-12-01 09:15", "Works fine", "Seller’s Reply: Thank you!"]);
  assert.deepEqual(curly, { author: "buyer_en2", comment: "Works fine" });

  // Shopee VN with colon and inline reply
  const vnColon = parseShopeeCard(["buyer_vn", "2026-12-01 09:15", "Hàng bị móp hộp", "Phản hồi của Người Bán: Shop xin lỗi bạn nhiều ạ"]);
  assert.deepEqual(vnColon, { author: "buyer_vn", comment: "Hàng bị móp hộp" });

  // Star-only review that ONLY had a seller response -> must be dropped (null)
  const replyOnly = parseShopeeCard(["buyer_empty", "2026-12-01 09:15", "Seller's Response:", "Cảm ơn bạn đã ủng hộ shop"]);
  assert.equal(replyOnly, null);

  // Inline Lazada / generic seller responses (including short label with colon & no-space glued textContent)
  assert.equal(
    stripSellerReply("Giao hàng hơi chậm nhưng sản phẩm ổn. Phản hồi từ Nhà bán hàng: Cảm ơn bạn đã góp ý!"),
    "Giao hàng hơi chậm nhưng sản phẩm ổn."
  );
  assert.equal(
    stripSellerReply("Decent item. Seller's Response: Thanks for shopping with us!"),
    "Decent item."
  );
  assert.equal(
    stripSellerReply("Hàng ổn. Shop phản hồi: Cảm ơn quý khách đã ủng hộ!"),
    "Hàng ổn."
  );
  assert.equal(
    stripSellerReply("Hàng đẹp lắmPhản hồi từ nhà bán hàng: Cảm ơn bạn"),
    "Hàng đẹp lắm"
  );

  // Real buyer reviews mentioning shop/seller responsiveness must NEVER be truncated or dropped (H3 regression)
  assert.deepEqual(
    parseShopeeCard(["buyer_real1", "2026-12-01 10:00", "Shop phản hồi rất nhanh, hàng đẹp lắm"]),
    { author: "buyer_real1", comment: "Shop phản hồi rất nhanh, hàng đẹp lắm" }
  );
  assert.deepEqual(
    parseShopeeCard(["buyer_real2", "2026-12-01 10:00", "Phản hồi của shop rất nhanh, hàng đẹp"]),
    { author: "buyer_real2", comment: "Phản hồi của shop rất nhanh, hàng đẹp" }
  );
  assert.equal(
    stripSellerReply("Đánh giá 1 sao vì phản hồi của cửa hàng quá tệ"),
    "Đánh giá 1 sao vì phản hồi của cửa hàng quá tệ"
  );
  assert.equal(
    stripSellerReply("Great seller response and fast shipping!"),
    "Great seller response and fast shipping!"
  );
  assert.equal(
    stripSellerReply("Hàng bị vỡ. Seller's response was rude"),
    "Hàng bị vỡ. Seller's response was rude"
  );
  assert.equal(
    stripSellerReply("Mình nhắn tin nhưng người bán trả lời rất chậm và thô lỗ"),
    "Mình nhắn tin nhưng người bán trả lời rất chậm và thô lỗ"
  );
});

test("isNonReviewHost skips official VN wallets/banks (including uppercase & trailing dot) while keeping shops and phishing lookalikes (752342d + L3)", () => {
  for (const h of [
    "momo.vn", "www.momo.vn", "MOMO.VN", "momo.vn.",
    "vnpay.vn", "vnpayqr.vn", "zalopay.vn", "viettelmoney.vn",
    "vietcombank.com.vn", "portal.vietcombank.com.vn", "techcombank.com",
    "mbbank.com.vn", "bidv.com.vn", "vietinbank.vn", "acb.com.vn",
    "shopsafe-copilot-web.vercel.app",
  ]) {
    assert.equal(isNonReviewHost(h), true, `${h} should skip review scraping`);
  }
  for (const h of [
    "shopee.vn", "tiki.vn", "lazada.vn", "www.thegioididong.com",
    "momo-khuyenmai-tet.xyz", "fake-momo.vn", "momo.vn.evil.com",
  ]) {
    assert.equal(isNonReviewHost(h), false, `${h} should NOT skip review scraping`);
  }
});
