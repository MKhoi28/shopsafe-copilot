"""Public reason-code vocabulary (agreed with Person 1 and Person 3).
Backend returns the CODE (for badges/icons) AND the Vietnamese sentence (for direct display)."""

REASON_CODE_MESSAGES_VI: dict[str, str] = {
    "TYPOSQUATTING_DOMAIN": "Tên miền giả mạo thương hiệu chính thức (dấu hiệu web phishing).",
    "SENSITIVE_OTP_PIN_FORM": "Biểu mẫu thu thập trái phép thông tin nhạy cảm (Mật khẩu / Mã PIN / OTP / CVV).",
    "PRICE_ANOMALY_DEEP_DISCOUNT": "Giá bán thấp bất thường (>60%) so với mặt bằng giá thị trường.",
    "DEPOSIT_REQUIRED": "Yêu cầu chuyển khoản đặt cọc trước khi nhận hàng.",
    "FOMO_URGENCY": "Tạo áp lực khan hiếm giả và thúc ép chuyển tiền gấp.",
    "OFF_PLATFORM_TRANSFER": "Dụ dỗ kéo người mua ra ngoài sàn (Zalo / chuyển khoản cá nhân) để né bảo vệ người mua.",
    "BRAND_IMPERSONATION_TEXT": "Nội dung mạo danh thông báo trúng thưởng / khóa tài khoản của ví điện tử hoặc ngân hàng.",
    "HIGH_SEEDING_RATIO": "Tỷ lệ bình luận seeding / buff đơn 5 sao rập khuôn cao bất thường.",
}
