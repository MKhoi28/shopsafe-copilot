"""Deterministic Vietnamese explanation, extractive pros/cons and suggested actions built ONLY from Tier-1 and
Security Engine facts. Used whenever the LLM is unavailable (llm_fallback = true) and as the base the LLM refines."""
import re
from dataclasses import dataclass, field

from app.services.security.brands import OFFICIAL_BRAND_DOMAINS, display_name

PATTERN_TITLES_VI = {
    "DEPOSIT_REQUIRED": "yêu cầu đặt cọc / chuyển khoản trước",
    "OFF_PLATFORM_TRANSFER": "dụ giao dịch ngoài sàn",
    "FOMO_URGENCY": "tạo áp lực mua gấp",
    "BRAND_IMPERSONATION_TEXT": "mạo danh thương hiệu",
}
REFUSAL_SCRIPTS = {
    "deposit_scam": "Mình chỉ giao dịch trực tiếp, kiểm tra máy rồi thanh toán đủ, hoặc đặt qua sàn có bảo vệ người mua. "
                    "Mình không chuyển cọc trước nhé.",
    "off_platform_lure": "Mình chỉ trao đổi và thanh toán qua sàn có bảo vệ người mua, không chuyển khoản hay nhắn tin ngoài sàn nhé.",
    "impersonation": "Mình sẽ tự mở ứng dụng chính thức để kiểm tra, không nhập OTP hay mật khẩu qua đường link này.",
}
SELLER_INQUIRY_BASE = ("Shop cho mình xin video quay trực tiếp sản phẩm đang bán, ảnh tem phụ/mã vạch rõ nét và cam kết "
                       "đổi trả nếu hàng bị lỗi hoặc không đúng mô tả được không?")


@dataclass
class Explanation:
    explanation: str
    authentic_summary: str = ""
    pros: list[str] = field(default_factory=list)
    cons: list[str] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    counter_action_script: str | None = None


def _clip(text: str, limit: int = 140) -> str:
    """First sentence of a review, shortened at a word boundary."""
    t = " ".join((text or "").split())
    t = re.split(r"(?<=[.!?…])\s+", t, maxsplit=1)[0] or t
    if len(t) <= limit:
        return t
    return t[:limit].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def _pct(value) -> str:
    return f"{value:g}"                      # 8.0 -> "8", 76.6 -> "76.6"


def authentic_pros_cons(reviews: dict | None) -> tuple[str, list[str], list[str]]:
    """Extractive summary: real buyers' own words (not flagged as seeding), 4-5 stars -> pros, 1-3 stars -> cons."""
    if not reviews or not reviews.get("total_reviews"):
        return "", [], []
    total = reviews["total_reviews"]
    real = [b for b in reviews["reviews_breakdown"] if not b["is_seeding"] and b["comment"].strip()]
    pros, cons = [], []
    for b in real:
        bucket = pros if b["rating"] >= 4 else cons
        c = _clip(b["comment"])
        if c and c not in bucket and len(bucket) < 3:
            bucket.append(c)
    if not real:
        return "Không có bình luận nào được nhận định là của người mua thật.", [], []
    summary = f"Có {len(real)}/{total} bình luận được nhận định là của người mua thật"
    if cons:
        summary += f", trong đó {len(cons)} bình luận phản ánh vấn đề."
    else:
        summary += "."
    return summary, pros, cons


def _brand_hint(sec) -> tuple[str, str]:
    brand = sec.target_brand
    if not brand:
        return "thương hiệu chính thức", ""
    return display_name(brand), sorted(OFFICIAL_BRAND_DOMAINS[brand])[0]


def build_page_explanation(verdict, sec, reviews: dict | None, patterns: list[str]) -> Explanation:
    summary, pros, cons = authentic_pros_cons(reviews)
    status, scam = verdict.status, verdict.scam
    price = (f"Giá thấp hơn {_pct(sec.discount_percent)}% so với giá tham chiếu thị trường, mức giảm sâu bất thường."
             if sec.price_anomalous else "")
    total = reviews["total_reviews"] if reviews else 0
    titles = [PATTERN_TITLES_VI[p] for p in patterns if p in PATTERN_TITLES_VI]

    if status == "CRITICAL_PHISHING":
        name, official = _brand_hint(sec)
        key = [x.reason_vi for x in sec.signals if x.public_code][:2]         # domain + form evidence first
        evidence = " ".join(key or sec.reasons_vi[:2]) or "Trang có nhiều dấu hiệu giả mạo."
        exit_hint = f" và tự gõ địa chỉ chính thức ({official})" if official else ""
        text = (f"Trang này có dấu hiệu lừa đảo mạo danh {name}. {evidence} "
                f"Đừng nhập mật khẩu, mã OTP hay thông tin thẻ. Hãy thoát khỏi trang{exit_hint}.")
        actions = [{"type": "BLOCK_AND_RETURN", "label": "Thoát khỏi trang này", "payload": None},
                   {"type": "REPORT_SCAM", "label": "Báo cáo trang lừa đảo", "payload": None}]
        return Explanation(text, summary, pros, cons, actions)

    if status == "HIGH_RISK_SCAM":
        parts = []
        if titles:
            parts.append("Phát hiện dấu hiệu lừa đảo: " + ", ".join(titles) + ".")
        if sec.is_typosquatting:
            name, official = _brand_hint(sec)
            parts.append(f"Tên miền {sec.domain} giả mạo {name} (chính thức: {official}).")
        if price:
            parts.append(price)
        if not parts:
            parts.append("Phát hiện nhiều dấu hiệu lừa đảo trong nội dung trang.")
        parts.append("Không chuyển tiền hoặc đặt cọc trước khi nhận và kiểm tra hàng; nên giao dịch qua sàn có bảo vệ người mua.")
        script = REFUSAL_SCRIPTS.get(scam.category, REFUSAL_SCRIPTS["deposit_scam"])
        actions = []
        if sec.is_typosquatting:
            actions.append({"type": "BLOCK_AND_RETURN", "label": "Thoát khỏi trang này", "payload": None})
        actions.append({"type": "COPY_REFUSAL_SCRIPT", "label": "Soạn tin nhắn từ chối đặt cọc", "payload": script})
        actions.append({"type": "REPORT_SCAM", "label": "Báo cáo tin rao lừa đảo", "payload": None})
        return Explanation(" ".join(parts), summary, pros, cons, actions)

    if status == "SUSPICIOUS_SEEDING":
        parts = []
        if verdict.seeding_flagged and reviews:
            parts.append(f"Phát hiện {reviews['seeding_count']}/{total} bình luận ({_pct(reviews['seeding_percentage'])}%) "
                         "có mẫu seeding (khen rập khuôn, lấy xu, nội dung lặp lại).")
        if price:
            parts.append(price)
        if cons:
            parts.append(f"Người mua thật phản ánh: {cons[0]}")
        if not parts:
            parts.append("Có một số dấu hiệu bất thường, bạn nên thận trọng.")
        parts.append("Hãy hỏi shop thêm thông tin trước khi mua.")
        inquiry = SELLER_INQUIRY_BASE + (f" Mình thấy có người mua phản ánh: {_clip(cons[0], 100)}. Shop giải thích giúp mình nhé." if cons else "")
        actions = [{"type": "COPY_SELLER_INQUIRY", "label": "Soạn câu hỏi kiểm chứng shop", "payload": inquiry}]
        return Explanation(" ".join(parts), summary, pros, cons, actions)

    parts = ["Không phát hiện dấu hiệu lừa đảo rõ ràng."]
    if sec.official_brand:
        parts.append(f"Tên miền {sec.domain} là tên miền chính thức của {display_name(sec.official_brand)}.")
    if total:
        real = total - reviews["seeding_count"]
        parts.append(f"{real}/{total} đánh giá có vẻ là của người mua thật.")
    if sec.discount_percent:
        parts.append(f"Giá chỉ thấp hơn thị trường khoảng {_pct(sec.discount_percent)}%.")
    parts.append("Bạn vẫn nên kiểm tra thông tin người bán trước khi thanh toán.")
    return Explanation(" ".join(parts), summary, pros, cons, [])


def build_text_explanation(status: str, scam, patterns: list[str]) -> Explanation:
    titles = [PATTERN_TITLES_VI[p] for p in patterns if p in PATTERN_TITLES_VI]
    if status in ("HIGH_RISK_SCAM", "CRITICAL_PHISHING"):
        what = ", ".join(titles) if titles else "nhiều dấu hiệu lừa đảo"
        text = (f"Nội dung có các dấu hiệu lừa đảo: {what}. "
                "Đừng chuyển tiền hay cung cấp OTP/mật khẩu; chỉ giao dịch qua kênh chính thức có bảo vệ người mua.")
        return Explanation(text, counter_action_script=REFUSAL_SCRIPTS.get(scam.category, REFUSAL_SCRIPTS["deposit_scam"]))
    if status == "SUSPICIOUS_SEEDING":
        what = ", ".join(titles) if titles else "một vài dấu hiệu đáng ngờ"
        return Explanation(f"Nội dung có {what}. Hãy kiểm tra kỹ người bán và tránh chuyển tiền trước.")
    return Explanation("Không thấy dấu hiệu lừa đảo rõ ràng trong nội dung này, nhưng vẫn nên giao dịch qua kênh có bảo vệ người mua.")
