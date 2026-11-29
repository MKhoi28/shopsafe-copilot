from app.services.security.text_rules import analyze_text, load_lexicon

LEX = load_lexicon()


def run(text, **kw):
    return analyze_text(text, LEX, **kw)


def test_deposit_with_and_without_accents():
    for t in ["Bạn chuyển cọc trước 500k nhé", "ban coc truoc 500k", "ĐẶT CỌC giữ máy", "ck trước giữ hàng"]:
        assert "DEPOSIT_REQUIRED" in run(t).patterns, t


def test_negation_does_not_count():
    for t in ["Không yêu cầu đặt cọc", "shop không cần cọc trước", "miễn đặt cọc, thanh toán khi nhận hàng",
              "Đừng chuyển cọc trước cho ai"]:
        assert "DEPOSIT_REQUIRED" not in run(t).patterns, t


def test_negation_stays_inside_its_clause():
    assert "DEPOSIT_REQUIRED" in run("Không giảm giá, đặt cọc trước nhé").patterns


def test_off_platform_and_fomo_threshold():
    r = run("Bạn kết bạn Zalo 0912345678 hoặc chuyển vào STK cá nhân")
    assert "OFF_PLATFORM_TRANSFER" in r.patterns
    assert "FOMO_URGENCY" not in run("Giảm giá sốc hôm nay").patterns          # one weak hit is not enough
    assert "FOMO_URGENCY" in run("Bán gấp, đang có 3 người hỏi mua").patterns   # two hits


def test_avoid_verify_adds_points_but_no_public_code():
    r = run("Hàng không cho kiểm hàng, không đổi trả")
    assert r.has_avoid_verify and r.points >= 25 and r.patterns == []


def test_brand_impersonation_text():
    t = "Chúc mừng tài khoản MoMo của bạn trúng thưởng, nhập mật khẩu và OTP trong 15 phút"
    r = run(t)
    assert r.brand_impersonation == "momo" and "BRAND_IMPERSONATION_TEXT" in r.patterns
    assert run(t, official_brand="momo").brand_impersonation is None            # we are on momo.vn itself
    assert run("Thanh toán bằng ví MoMo chính thức hoặc COD").brand_impersonation is None


def test_clean_and_empty_text():
    assert run("Áo thun cotton 100%, giao hàng toàn quốc").patterns == []
    assert run("").points == 0 and run(None).points == 0
