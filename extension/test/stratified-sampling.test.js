"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { stratifiedSampleReviews, STRATA_DEFAULTS, parseShopeeCard, grParseLines, stripSellerReply, isNonReviewHost } = require("../content.js");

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

test("stratifiedSampleReviews handles unrated reviews (Lazada style) and deduplicates", () => {
  const pool = [
    ...makeReviews([[null, 60]]),
    { author: "user_1", rating: null, comment: "Review number 1 with rating null" }, // duplicate
    { author: "empty", rating: 5, comment: "   " }, // blank comment dropped
  ];
  const sample = stratifiedSampleReviews(pool, 50);
  assert.equal(sample.length, 50);
  assert.equal(sample[0].author, "user_1");
  assert.equal(sample[49].author, "user_50");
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

test("seller responses (VN, EN, colon, inline) are stripped without hurting buyer reviews about shop response", () => {
  // Shopee English UI
  const en = parseShopeeCard(["buyer_en", "2026-12-01 09:15 | Variation: Black", "Good quality", "Seller's Response", "Thank you for your support!"]);
  assert.deepEqual(en, { author: "buyer_en", comment: "Good quality" });

  // Shopee VN with colon and inline reply
  const vnColon = parseShopeeCard(["buyer_vn", "2026-12-01 09:15", "Hàng bị móp hộp", "Phản hồi của Người Bán: Shop xin lỗi bạn nhiều ạ"]);
  assert.deepEqual(vnColon, { author: "buyer_vn", comment: "Hàng bị móp hộp" });

  // Star-only review that ONLY had a seller response -> must be dropped (null)
  const replyOnly = parseShopeeCard(["buyer_empty", "2026-12-01 09:15", "Seller's Response:", "Cảm ơn bạn đã ủng hộ shop"]);
  assert.equal(replyOnly, null);

  // Inline Lazada / generic seller response
  assert.equal(
    stripSellerReply("Giao hàng hơi chậm nhưng sản phẩm ổn. Phản hồi từ Nhà bán hàng: Cảm ơn bạn đã góp ý!"),
    "Giao hàng hơi chậm nhưng sản phẩm ổn."
  );
  assert.equal(
    stripSellerReply("Decent item. Seller's Response: Thanks for shopping with us!"),
    "Decent item."
  );

  // Real buyer review mentioning shop response speed must NOT be stripped
  const buyerMentionsShop = parseShopeeCard(["buyer_real", "2026-12-01 10:00", "Shop phản hồi rất nhanh, hàng đẹp lắm"]);
  assert.deepEqual(buyerMentionsShop, { author: "buyer_real", comment: "Shop phản hồi rất nhanh, hàng đẹp lắm" });

  assert.equal(
    stripSellerReply("Mình nhắn tin nhưng người bán trả lời rất chậm và thô lỗ"),
    "Mình nhắn tin nhưng người bán trả lời rất chậm và thô lỗ"
  );
});

test("isNonReviewHost skips official VN wallets/banks and ShopSafe demo while keeping shops and phishing lookalikes", () => {
  for (const h of ["momo.vn", "www.momo.vn", "vnpay.vn", "vietcombank.com.vn", "techcombank.com", "shopsafe-copilot-web.vercel.app"]) {
    assert.equal(isNonReviewHost(h), true, `${h} should skip review scraping`);
  }
  for (const h of ["shopee.vn", "tiki.vn", "www.thegioididong.com", "momo-khuyenmai-tet.xyz", "fake-momo.vn"]) {
    assert.equal(isNonReviewHost(h), false, `${h} should NOT skip review scraping`);
  }
});
