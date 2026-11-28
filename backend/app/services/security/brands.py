"""Brand allowlist agreed with Person 1. VERIFY every domain on the real website before the demo."""

OFFICIAL_BRAND_DOMAINS: dict[str, set[str]] = {
    # E-wallets & payment gateways
    "momo": {"momo.vn"},
    "vnpay": {"vnpay.vn", "vnpayqr.vn"},
    "zalopay": {"zalopay.vn"},
    "viettelmoney": {"viettelmoney.vn"},
    # Marketplaces & classifieds
    "shopee": {"shopee.vn"},
    "lazada": {"lazada.vn"},
    "tiki": {"tiki.vn"},
    "tiktok": {"tiktok.com"},
    "chotot": {"chotot.com"},
    # Major banks
    "vietcombank": {"vietcombank.com.vn"},
    "techcombank": {"techcombank.com"},
    "mbbank": {"mbbank.com.vn"},
    "bidv": {"bidv.com.vn"},
    "vietinbank": {"vietinbank.vn"},
    "acb": {"acb.com.vn"},
}
