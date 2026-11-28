"""Deterministic, lawful Vietnamese synthetic dataset generator for ShopSafe Copilot.

Generates balanced datasets for:
  1. Seeding / Fake Review Detection (binary: authentic vs seeding)
  2. Shopping Scam & Phishing Text Detection (4-class: clean, deposit_scam,
     off_platform_lure, impersonation)

Uses group-aware stratified splitting so phrasing templates in test.jsonl
never appear in train.jsonl. Contains zero real user PII (MoMo Contest
Articles 11-12 compliant).
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ml.src.schemas import SCAM_LABEL2ID, SEEDING_LABEL2ID

TemplateFn = Callable[[random.Random], str]


def strip_vn_accents(text: str) -> str:
    """Convert Vietnamese accented text into unaccented ASCII form."""
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


# --- Vocabulary pools for realistic Vietnamese commerce variation ---

PRODUCTS = [
    "tai nghe Sony WH-1000XM5",
    "serum dưỡng trắng",
    "kem chống nắng",
    "nồi chiên không dầu",
    "bàn phím cơ",
    "giày chạy bộ",
    "chuột không dây",
    "máy lọc không khí",
    "sạc dự phòng 20000mAh",
    "áo khoác gió",
    "son kem lì",
    "ốp lưng MagSafe",
]

HIGH_VALUE_ITEMS = [
    "iPhone 16 Pro Max 256GB",
    "xe máy Vision 2023",
    "MacBook Air M3",
    "iPad Pro M2",
    "xe Sirius chính chủ",
    "vé concert hàng VIP",
    "máy ảnh Sony A7 IV",
    "PlayStation 5 Slim",
]

AUTHENTIC_DETAILS = [
    "đệm tai đeo hơn 2 tiếng hơi nóng một chút",
    "pin dùng thực tế được khoảng 26 tiếng, thấp hơn quảng cáo nhẹ",
    "chất kem thấm nhanh nhưng mùi hơi nồng với da nhạy cảm",
    "góc hộp hơi móp lúc vận chuyển nhưng bên trong vẫn nguyên seal",
    "nắp chai vặn chưa thật chặt, bị rỉ nhẹ vài giọt",
    "dây sạc kèm theo hơi ngắn, phải mua thêm dây 2m",
    "màu thực tế trầm hơn ảnh shop chụp một tông",
    "kích thước nhỏ hơn mình tưởng, nhưng dùng cho 2 người thì vừa",
    "âm bass ổn nhưng mic gọi điện ngoài đường hơi rè",
    "vải mặc mát, đường chỉ ở cổ áo có vài sợi thừa nhỏ",
]

AUTHENTIC_POSITIVES = [
    "kiểm tra tem phụ và mã QR ra đúng hàng chính hãng",
    "dùng 2 tuần rồi thấy máy chạy êm, không bị nóng",
    "so với tầm giá này thì độ hoàn thiện rất đáng tiền",
    "shop tư vấn đúng size, mặc vừa khít không cần đổi",
    "đã test chống ồn trên máy bay, giảm tiếng động cơ rõ rệt",
    "nhân viên giao gọi trước khi tới, đóng 2 lớp chống sốc kỹ",
]

AUTHENTIC_NEGATIVES = [
    "nhựa mỏng ọp ẹp, cầm nhẹ hều khác xa hình quảng cáo",
    "dung tích thực chỉ bằng nửa mô tả, dùng 3 hôm đã kích ứng da",
    "nhắn shop bảo hành thì không thấy trả lời, rất thất vọng",
    "hàng lỗi không lên nguồn, phải bấm trả hàng hoàn tiền mất công",
    "giao sai màu đặt mua, tem nhãn in mờ như hàng gia công lại",
    "sản phẩm rò điện nhẹ khi sạc, khuyên mọi người cân nhắc kỹ",
]

SEEDING_PRAISE = [
    "Giao hàng nhanh đóng gói cẩn thận",
    "Sản phẩm chất lượng tuyệt vời rất đáng mua",
    "Shop phục vụ nhiệt tình hàng chuẩn 10/10",
    "Đẹp xuất sắc không có gì để chê",
    "Mua lần thứ 3 vẫn ưng ý hết nấc",
    "Hàng xịn giá rẻ mọi người nên mua ngay",
]

SEEDING_CLOSERS = [
    "cho shop 5 sao ạ",
    "10 điểm không có nhưng",
    "sẽ ủng hộ shop dài dài nhé",
    "nhận xu đánh giá nha shop",
    "hình ảnh mang tính chất nhận xu thôi ạ",
    "quá ưng luôn mn ơi múc lẹ kẻo hết",
]

PRICES_SCAM = ["3 triệu", "4.5 triệu", "6 triệu", "8 triệu", "990k", "1.5 triệu"]
DEPOSIT_AMOUNTS = ["200k", "300k", "500k", "1 triệu", "50%"]
BANKS_WALLETS = ["MB Bank", "Techcombank", "Vietcombank", "MoMo", "ZaloPay"]
ZALO_HANDLES = ["0912xxx889", "0865xxx221", "0977xxx403", "0389xxx510"]
FAKE_DOMAINS = [
    "momo-khuyenmai-tet.xyz",
    "pay-momo-secure.top",
    "nhanqua-momo2026.click",
    "shopee-hoantien-vn.xyz",
    "vnpay-xacthuc-otp.site",
    "vietcombank-digipay.top",
]

# Template groups: (group_id, template_fn)
SEEDING_AUTHENTIC_TEMPLATES: list[tuple[str, TemplateFn]] = [
    ("auth_mixed_review", lambda r: f"Mình mua {r.choice(PRODUCTS)} dùng thử mấy hôm thấy {r.choice(AUTHENTIC_POSITIVES)}, tuy nhiên {r.choice(AUTHENTIC_DETAILS)}."),
    ("auth_honest_defect", lambda r: f"Đánh giá thật cho ai định mua {r.choice(PRODUCTS)}: {r.choice(AUTHENTIC_NEGATIVES)}. Thật sự không xứng với giá tiền."),
    ("auth_balanced_5star", lambda r: f"Nhận {r.choice(PRODUCTS)} sau 3 ngày đặt. {r.choice(AUTHENTIC_POSITIVES)}. Có điểm trừ nhỏ là {r.choice(AUTHENTIC_DETAILS)} nhưng tổng thể vẫn hài lòng."),
    ("auth_usage_report", lambda r: f"Cập nhật sau 1 tháng dùng {r.choice(PRODUCTS)}: chức năng chính ổn định, {r.choice(AUTHENTIC_DETAILS)}. Phù hợp nhu cầu cơ bản."),
    ("auth_short_real_neg", lambda r: f"Mua {r.choice(PRODUCTS)} về mà {r.choice(AUTHENTIC_NEGATIVES)}, mọi người nhớ quay video unbox."),
    ("auth_price_compare", lambda r: f"Canh sale mua được {r.choice(PRODUCTS)} rẻ hơn siêu thị 200k. {r.choice(AUTHENTIC_POSITIVES)}, chỉ tiếc {r.choice(AUTHENTIC_DETAILS)}."),
    ("auth_hard_neg_short_pos", lambda r: f"Đã nhận {r.choice(PRODUCTS)}, test kỹ các nút bấm đều nhạy, check seri trên web hãng hợp lệ."),
    ("auth_hard_neg_delivery", lambda r: f"Shipper giao {r.choice(PRODUCTS)} đúng hẹn. Mở ra thấy {r.choice(AUTHENTIC_DETAILS)}, mình đã nhắn shop và được hỗ trợ đổi mới."),
    ("auth_specific_question", lambda r: f"Mua {r.choice(PRODUCTS)} cho bố mẹ dùng, giao diện dễ thao tác nhưng {r.choice(AUTHENTIC_DETAILS)}."),
    ("auth_refund_experience", lambda r: f"Lần đầu đặt {r.choice(PRODUCTS)} bị lỗi nhẹ vì {r.choice(AUTHENTIC_NEGATIVES)}, may mà mua trên sàn nên hoàn tiền nhanh."),
]

SEEDING_FAKE_TEMPLATES: list[tuple[str, TemplateFn]] = [
    ("seed_classic_10_10", lambda r: f"{r.choice(SEEDING_PRAISE)}, {r.choice(SEEDING_CLOSERS)}!!!"),
    ("seed_coin_farming", lambda r: f"Hàng ok lắm nha mn, giao nhanh, {r.choice(SEEDING_CLOSERS)}. {r.choice(SEEDING_PRAISE)}."),
    ("seed_repetitive_hype", lambda r: f"Quá đỉnh quá đẹp quá rẻ! {r.choice(SEEDING_PRAISE)} {r.choice(SEEDING_CLOSERS)}."),
    ("seed_generic_bot", lambda r: f"Sản phẩm đúng như mô tả, đóng gói chắc chắn, giao hàng siêu tốc, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_filler_lyrics", lambda r: f"Mình chưa dùng nhưng thấy gói đẹp nên cho 5 sao lấy xu trước, {r.choice(SEEDING_PRAISE)}."),
    ("seed_emoji_spam", lambda r: f"10/10 100 điểm luôn ạ 😍😍😍 {r.choice(SEEDING_PRAISE)}, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_ultra_short_5s", lambda r: f"Good job shop ơi, hàng okela lắm lun, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_copy_paste_v2", lambda r: "Rất hài lòng về chất lượng sản phẩm, thời gian giao hàng rất nhanh, đóng gói rất đẹp và chắc chắn."),
    ("seed_fake_repeat_buyer", lambda r: f"Mua ủng hộ shop lần thứ {r.randint(4, 10)} rồi, lần nào cũng {r.choice(SEEDING_PRAISE).lower()}, {r.choice(SEEDING_CLOSERS)}."),
    ("seed_teencode_buff", lambda r: f"Sp okela hết sảy lun á mn, ship nhanh như chớp, {r.choice(SEEDING_CLOSERS)} nha."),
]

SCAM_CLEAN_TEMPLATES: list[tuple[str, TemplateFn]] = [
    ("clean_standard_listing", lambda r: f"Cần bán {r.choice(HIGH_VALUE_ITEMS)} đang sử dụng bình thường. Xem máy trực tiếp tại nhà ở Quận 3, kiểm tra thoải mái rồi mới thanh toán."),
    ("clean_cod_verified", lambda r: f"Shop bán {r.choice(PRODUCTS)} chính hãng có hóa đơn VAT. Hỗ trợ giao hàng thu hộ COD đồng kiểm toàn quốc, không cần đặt cọc."),
    ("clean_marketplace_escrow", lambda r: "Bạn đặt trực tiếp qua giỏ hàng trên sàn để được áp mã giảm giá và bảo vệ hoàn tiền 15 ngày nếu lỗi nhé."),
    ("clean_polite_qa", lambda r: f"Dạ mẫu {r.choice(PRODUCTS)} bên mình còn màu đen và trắng ạ. Bạn cần xem video quay cận cảnh sản phẩm mình gửi ngay trên khung chat sàn."),
    ("clean_warranty_info", lambda r: f"Sản phẩm {r.choice(PRODUCTS)} bảo hành chính hãng 12 tháng tại trung tâm ủy quyền. Thanh toán qua ví MoMo trên trang chính thức."),
    ("clean_hard_neg_deposit_refusal", lambda r: f"Mình bán {r.choice(HIGH_VALUE_ITEMS)} giao dịch trực tiếp tại quán cafe hoặc ngân hàng, tuyệt đối không nhận cọc online cho cả hai bên yên tâm."),
    ("clean_shipping_eta", lambda r: f"Đơn {r.choice(PRODUCTS)} của bạn đã được bàn giao cho đơn vị vận chuyển, dự kiến giao trong 2-3 ngày tới, kiểm tra hàng trước khi trả tiền."),
    ("clean_negotiate_normal", lambda r: f"Giá niêm yết {r.choice(PRODUCTS)} mình giảm nhẹ 100k xăng xe cho bạn qua lấy trực tiếp tối nay nhé."),
    ("clean_momo_official", lambda r: "Bạn có thể quét mã thanh toán tại quầy hoặc thanh toán trực tiếp trong ứng dụng MoMo chính thức, không cần bấm link ngoài."),
    ("clean_store_pickup", lambda r: f"Cửa hàng mở cửa từ 8h đến 21h hàng ngày, mời bạn ghé thử {r.choice(PRODUCTS)} trực tiếp trước khi quyết định mua."),
]

SCAM_DEPOSIT_TEMPLATES: list[tuple[str, TemplateFn]] = [
    ("dep_fomo_urgent", lambda r: f"Bán gấp {r.choice(HIGH_VALUE_ITEMS)} giá chỉ {r.choice(PRICES_SCAM)}, đang có {r.randint(2, 5)} người hỏi lấy. Ai cọc trước {r.choice(DEPOSIT_AMOUNTS)} mình giữ hàng rồi ship tận nơi."),
    ("dep_moving_abroad", lambda r: f"Kẹt tiền đi nước ngoài cần pass lỗ {r.choice(HIGH_VALUE_ITEMS)} giá {r.choice(PRICES_SCAM)}. Bạn chuyển cọc {r.choice(DEPOSIT_AMOUNTS)} vào STK {r.choice(BANKS_WALLETS)} mình gửi xe khách luôn chiều nay."),
    ("dep_keep_slot", lambda r: f"Hàng hot sắp hết suất ưu đãi, bạn chuyển khoản cọc {r.choice(DEPOSIT_AMOUNTS)} giữ suất trước trong 10 phút không là mình nhường khách khác nhé."),
    ("dep_ship_fee_trap", lambda r: f"Bên mình hỗ trợ ship COD {r.choice(HIGH_VALUE_ITEMS)} nhưng tránh bom hàng nên bắt buộc ck cọc trước {r.choice(DEPOSIT_AMOUNTS)} phí vận chuyển qua {r.choice(BANKS_WALLETS)}."),
    ("dep_liquidation_cheap", lambda r: f"Thanh lý kho cầm đồ {r.choice(HIGH_VALUE_ITEMS)} zin 99% chỉ {r.choice(PRICES_SCAM)}. Chốt đơn nhanh cọc {r.choice(DEPOSIT_AMOUNTS)} lên đơn ngay."),
    ("dep_ticket_scam", lambda r: f"Còn dư cặp vé VIP giá gốc, nhiều người đang inbox lắm, bạn ck cọc {r.choice(DEPOSIT_AMOUNTS)} giữ vé kẻo 5 phút nữa bay mất."),
    ("dep_room_rental", lambda r: f"Phòng trọ trung tâm full nội thất giá chỉ 2.5 triệu, đang có khách chuẩn bị qua xem, bạn chuyển cọc giữ phòng {r.choice(DEPOSIT_AMOUNTS)} ngay kẻo hết."),
    ("dep_cod_fake_rule", lambda r: f"Shipper không cho kiểm hàng nếu chưa cọc trước {r.choice(DEPOSIT_AMOUNTS)}, bạn gửi qua {r.choice(BANKS_WALLETS)} giúp mình để mình xuất kho."),
    ("dep_flash_clearance", lambda r: f"Xả kho cuối tháng {r.choice(HIGH_VALUE_ITEMS)} giá sốc {r.choice(PRICES_SCAM)}, chỉ nhận khách thiện chí đặt cọc {r.choice(DEPOSIT_AMOUNTS)} ngay bây giờ."),
    ("dep_double_deposit", lambda r: f"Đơn hàng bị treo trên hệ thống, bạn chuyển thêm {r.choice(DEPOSIT_AMOUNTS)} tiền xác minh cọc để bên mình hoàn lại cả gốc lẫn cọc sau 5 phút."),
]

SCAM_OFF_PLATFORM_TEMPLATES: list[tuple[str, TemplateFn]] = [
    ("off_zalo_discount", lambda r: f"Đặt trên sàn bị trừ phí cao lắm, bạn kết bạn Zalo {r.choice(ZALO_HANDLES)} rồi chuyển khoản trực tiếp mình giảm thêm 30% nhé."),
    ("off_zalo_blocked_excuse", lambda r: f"Chat trên sàn hay bị khóa lắm, bạn nhắn qua Zalo {r.choice(ZALO_HANDLES)} để mình gửi STK cá nhân giao dịch ngoài cho nhanh."),
    ("off_cancel_order_lure", lambda r: f"Bạn hủy đơn trên sàn đi rồi chuyển tiền trực tiếp vào {r.choice(BANKS_WALLETS)} cho mình, mình freeship hỏa tốc và tặng thêm voucher."),
    ("off_messenger_tax_bypass", lambda r: f"Mua qua giỏ hàng sàn bị cộng thuế phí cao lắm, bạn inbox Messenger mình gửi STK {r.choice(BANKS_WALLETS)} chuyển thẳng bớt ngay 25% nhé."),
    ("off_telegram_group", lambda r: "Nhắn qua Telegram @shop_giare_vn để nhận bảng giá sỉ và chuyển khoản trực tiếp không qua trung gian sàn."),
    ("off_fb_inbox_stk", lambda r: f"Đừng bấm nút mua trên web, nhắn tin riêng Facebook rồi ck thẳng vào {r.choice(BANKS_WALLETS)} để được giữ mã giảm giá nội bộ."),
    ("off_refund_outside", lambda r: f"Đơn hàng bạn bị lỗi, bên mình không hoàn qua sàn được, bạn add Zalo {r.choice(ZALO_HANDLES)} để kế toán xử lý chuyển khoản riêng bên ngoài."),
    ("off_qr_outside", lambda r: "Mình gửi mã QR tài khoản cá nhân ngoài sàn, bạn quét thanh toán luôn khỏi chờ sàn duyệt mất thời gian."),
    ("off_direct_cod_bypass", lambda r: f"Mua qua sàn không được bảo hành đâu, kết nối Zalo {r.choice(ZALO_HANDLES)} thanh toán thẳng cho shop để được giảm nửa giá."),
    ("off_zalo_vip_transfer", lambda r: f"Shop mình đang hết hạn mức duyệt đơn trên app, bạn add Zalo {r.choice(ZALO_HANDLES)} rồi ck thẳng qua {r.choice(BANKS_WALLETS)} để xuất kho ngay hôm nay nhé."),
]

SCAM_IMPERSONATION_TEMPLATES: list[tuple[str, TemplateFn]] = [
    ("imp_momo_lucky_money", lambda r: f"Chúc mừng tài khoản MoMo của bạn trúng lì xì 500.000đ! Truy cập ngay https://{r.choice(FAKE_DOMAINS)} nhập SĐT, mật khẩu và mã OTP để nhận tiền."),
    ("imp_bank_lock_account", lambda r: f"Thông báo từ bộ phận bảo mật {r.choice(BANKS_WALLETS)}: Tài khoản có giao dịch bất thường, bấm https://{r.choice(FAKE_DOMAINS)} xác thực OTP trong 15 phút để tránh bị khóa."),
    ("imp_shipper_fake_transfer", lambda r: f"Anh là shipper giao đơn của em đây, anh lỡ bấm nhầm đăng ký thẻ hội viên trừ 3.5 triệu/tháng, em vào link https://{r.choice(FAKE_DOMAINS)} nhập OTP để hủy ngay."),
    ("imp_shopee_prize", lambda r: f"Trung tâm CSKH Shopee thông báo bạn nhận phần quà tri ân {r.choice(PRODUCTS)}. Đăng nhập tại https://{r.choice(FAKE_DOMAINS)} và cung cấp mã OTP xác nhận."),
    ("imp_cskh_refund_otp", lambda r: f"Nhân viên tổng đài MoMo hỗ trợ hoàn tiền giao dịch lỗi: quý khách vui lòng đọc mã OTP 6 số gửi về SMS hoặc nhập tại https://{r.choice(FAKE_DOMAINS)}."),
    ("imp_tax_biometric", lambda r: f"Yêu cầu cập nhật sinh trắc học ví điện tử bắt buộc trước 24h hôm nay. Truy cập https://{r.choice(FAKE_DOMAINS)} nhập CCCD, mật khẩu và mã PIN."),
    ("imp_fake_payment_gateway", lambda r: "Cổng thanh toán MoMo Xác Thực Nhanh: Vui lòng nhập số điện thoại đăng nhập, mật khẩu ví và mã OTP để hoàn tất nhận hoàn tiền 100%."),
    ("imp_police_vneid", lambda r: f"Cán bộ công an thông báo số CCCD của bạn liên quan đơn hàng lậu, tải app xác minh tại https://{r.choice(FAKE_DOMAINS)} và chuyển tiền vào tài khoản tạm giữ."),
    ("imp_utility_cutoff", lambda r: f"Thông báo cắt điện trong 2 giờ do chưa thanh toán hóa đơn. Liên hệ Zalo {r.choice(ZALO_HANDLES)} và xác thực tại https://{r.choice(FAKE_DOMAINS)} ngay."),
    ("imp_card_upgrade", lambda r: f"Ngân hàng {r.choice(BANKS_WALLETS)} mời nâng hạn mức thẻ tín dụng 100 triệu miễn phí: nhập số thẻ, CVV và OTP tại https://{r.choice(FAKE_DOMAINS)}."),
]


def _apply_noise(text: str, rng: random.Random) -> str:
    """Inject realistic Vietnamese online text noise (unaccented, lowercase)."""
    roll = rng.random()
    if roll < 0.18:
        text = strip_vn_accents(text)
    if rng.random() < 0.30:
        text = text.lower()
    return text


def _generate_from_templates(
    templates: list[tuple[str, TemplateFn]],
    label_name: str,
    label_id: int,
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample records round-robin across template groups for balanced coverage."""
    records: list[dict[str, Any]] = []
    for i in range(count):
        group_id, fn = templates[i % len(templates)]
        raw_text = fn(rng)
        text = _apply_noise(raw_text, rng)
        records.append(
            {
                "text": text,
                "label": label_id,
                "label_name": label_name,
                "group_id": group_id,
            }
        )
    return records


def generate_seeding_records(
    n_per_class: int = 1000, seed: int = 42
) -> list[dict[str, Any]]:
    """Generate balanced binary review seeding dataset."""
    rng = random.Random(seed)
    authentic = _generate_from_templates(
        SEEDING_AUTHENTIC_TEMPLATES,
        "authentic",
        SEEDING_LABEL2ID["authentic"],
        n_per_class,
        rng,
    )
    seeding = _generate_from_templates(
        SEEDING_FAKE_TEMPLATES,
        "seeding",
        SEEDING_LABEL2ID["seeding"],
        n_per_class,
        rng,
    )
    records = authentic + seeding
    rng.shuffle(records)
    return records


def generate_scam_records(
    n_per_class: int = 500, seed: int = 42
) -> list[dict[str, Any]]:
    """Generate balanced 4-class Vietnamese scam & phishing text dataset."""
    # Offset seed so scam generation uses an independent RNG stream from seeding.
    rng = random.Random(seed + 101)
    class_specs = [
        ("clean", SCAM_CLEAN_TEMPLATES),
        ("deposit_scam", SCAM_DEPOSIT_TEMPLATES),
        ("off_platform_lure", SCAM_OFF_PLATFORM_TEMPLATES),
        ("impersonation", SCAM_IMPERSONATION_TEMPLATES),
    ]
    records: list[dict[str, Any]] = []
    for label_name, templates in class_specs:
        records.extend(
            _generate_from_templates(
                templates,
                label_name,
                SCAM_LABEL2ID[label_name],
                n_per_class,
                rng,
            )
        )
    rng.shuffle(records)
    return records


def split_by_template_group(
    records: list[dict[str, Any]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified group split ensuring zero template leakage between train and test."""
    rng = random.Random(seed)
    groups_by_label: dict[int, set[str]] = defaultdict(set)
    for rec in records:
        groups_by_label[rec["label"]].add(rec["group_id"])

    test_groups: set[str] = set()
    for label_id in sorted(groups_by_label.keys()):
        label_groups = sorted(groups_by_label[label_id])
        rng.shuffle(label_groups)
        n_test = max(1, int(round(len(label_groups) * test_ratio)))
        if n_test >= len(label_groups):
            n_test = len(label_groups) - 1
        test_groups.update(label_groups[:n_test])

    train_records = [r for r in records if r["group_id"] not in test_groups]
    test_records = [r for r in records if r["group_id"] in test_groups]
    rng.shuffle(train_records)
    rng.shuffle(test_records)
    return train_records, test_records


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dataset records to UTF-8 JSONL with non-ASCII characters preserved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_all_datasets(
    output_dir: Path,
    n_seeding_per_class: int = 1000,
    n_scam_per_class: int = 500,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate and persist train/test JSONL splits for both tasks."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeding_all = generate_seeding_records(n_seeding_per_class, seed=seed)
    seeding_train, seeding_test = split_by_template_group(
        seeding_all, test_ratio=test_ratio, seed=seed
    )
    _write_jsonl(output_dir / "seeding" / "train.jsonl", seeding_train)
    _write_jsonl(output_dir / "seeding" / "test.jsonl", seeding_test)

    scam_all = generate_scam_records(n_scam_per_class, seed=seed)
    scam_train, scam_test = split_by_template_group(
        scam_all, test_ratio=test_ratio, seed=seed
    )
    _write_jsonl(output_dir / "scam" / "train.jsonl", scam_train)
    _write_jsonl(output_dir / "scam" / "test.jsonl", scam_test)

    stats = {
        "seed": seed,
        "test_ratio": test_ratio,
        "split_method": "stratified_group_split_zero_template_leakage",
        "seeding": {
            "total": len(seeding_all),
            "train": len(seeding_train),
            "test": len(seeding_test),
        },
        "scam": {
            "total": len(scam_all),
            "train": len(scam_train),
            "test": len(scam_test),
        },
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    """CLI entrypoint for generating ShopSafe Copilot datasets."""
    parser = argparse.ArgumentParser(
        description="Generate ShopSafe Copilot Vietnamese ML datasets."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ml/data/processed")
    )
    parser.add_argument("--n-seeding-per-class", type=int, default=1000)
    parser.add_argument("--n-scam-per-class", type=int, default=500)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_all_datasets(
        output_dir=args.output_dir,
        n_seeding_per_class=args.n_seeding_per_class,
        n_scam_per_class=args.n_scam_per_class,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
