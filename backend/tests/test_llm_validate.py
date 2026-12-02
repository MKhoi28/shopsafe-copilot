import json

from app.services.llm.validate import parse_json, validate_page, validate_text

EV = {"overall_status": "SUSPICIOUS_SEEDING", "domain": "shop.vn", "price": {"price": 199000, "discount_percent": 76.6},
      "reviews_genuine": [{"rating": 2, "comment": "Serum lỏng như nước"}], "wanted": ["seller_inquiry"]}


def good(**over):
    d = {"explanation": "Có 7/9 bình luận có dấu hiệu seeding và giá thấp hơn 76.6%. Hãy hỏi shop thêm.",
         "authentic_summary": "Người mua thật chê serum lỏng.", "pros": [], "cons": ["Serum lỏng như nước"],
         "seller_inquiry": "Shop gửi giúp mình video thực tế sản phẩm được không?", "refusal_script": None}
    d.update(over)
    return json.dumps(d, ensure_ascii=False)


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Đây là kết quả: {"a": 1} hết') == {"a": 1}
    assert parse_json("no json") is None and parse_json("[1, 2]") is None and parse_json('{"a": }') is None
    assert parse_json("") is None and parse_json(None) is None


def test_valid_page_output_is_normalised():
    out = validate_page(good(cons=["a" * 500, "a" * 500, "b", "c", 5, None]), EV)
    assert out["explanation"] and out["refusal_script"] is None
    assert len(out["cons"]) == 3 and all(len(c) <= 120 for c in out["cons"])
    assert out["seller_inquiry"].startswith("Shop gửi")


def test_missing_or_bad_fields_are_rejected():
    assert validate_page(json.dumps({"pros": []}), EV) is None
    assert validate_page(good(explanation=""), EV) is None
    assert validate_page(good(explanation=123), EV) is None
    assert validate_page("nonsense", EV) is None


def test_pros_cons_are_dropped_without_genuine_reviews():
    ev = {**EV, "reviews_genuine": []}
    out = validate_page(good(pros=["Giao nhanh"], cons=["Lỏng"], authentic_summary="x"), ev)
    assert out["pros"] == [] and out["cons"] == [] and out["authentic_summary"] == ""


def test_invented_urls_and_phone_numbers_are_rejected():
    assert validate_page(good(explanation="Hãy vào https://shopee.vn/report để báo cáo shop này nhé."), EV) is None
    assert validate_page(good(seller_inquiry="Gọi mình theo số 0912 345 678 nhé"), EV) is None
    assert validate_page(good(explanation="Giá 199000 đồng, thấp hơn 76.6% so với thị trường."), EV) is not None   # numbers from data
    ev = {**EV, "security_findings": ["Liên hệ 0912345678 và https://x.vn/a"]}
    assert validate_page(good(explanation="Shop để lại số 0912345678 và https://x.vn/a đáng ngờ."), ev) is not None


def test_contradicting_the_verdict_is_rejected():
    safe = {**EV, "overall_status": "SAFE"}
    assert validate_page(good(explanation="Đây rõ ràng là trang lừa đảo."), safe) is None
    assert validate_page(good(explanation="Không phát hiện dấu hiệu lừa đảo nào ở trang này."), safe) is not None
    crit = {**EV, "overall_status": "CRITICAL_PHISHING"}
    assert validate_page(good(explanation="Trang này an toàn, bạn cứ nhập OTP."), crit) is None
    assert validate_page(good(explanation="Trang này không an toàn, đừng nhập OTP."), crit) is not None


def test_text_output():
    ev = {"overall_status": "HIGH_RISK_SCAM", "message_text": "cọc trước 500k", "wanted": ["counter_action_script"]}
    ok = json.dumps({"explanation": "Có dấu hiệu đòi cọc trước.", "counter_action_script": "Mình chỉ giao dịch qua sàn nhé."},
                    ensure_ascii=False)
    assert validate_text(ok, ev)["counter_action_script"].startswith("Mình")
    assert validate_text(json.dumps({"explanation": "", "counter_action_script": None}), ev) is None
    leaked = json.dumps({"explanation": "Nhắn Zalo 0987654321 để hỏi.", "counter_action_script": None}, ensure_ascii=False)
    assert validate_text(leaked, ev) is None


def test_internal_field_names_fall_back_to_template():
    ev = {**EV, "overall_status": "SAFE"}
    assert validate_page(good(explanation="Trang này được đánh dấu SAFE với trust_score 97."), ev) is None
    assert validate_page(good(cons=["reviews_genuine có 1 ý"]), EV) is None
    assert validate_page(good(explanation="Trang an toàn, điểm tin cậy 97/100."), ev) is not None
    assert validate_text(json.dumps({"explanation": "overall_status là HIGH_RISK_SCAM."}), {**EV, "overall_status": "HIGH_RISK_SCAM"}) is None
