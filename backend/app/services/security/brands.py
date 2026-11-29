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

# Extra words that identify a brand (the dictionary key is always a keyword too).
EXTRA_KEYWORDS: dict[str, list[str]] = {
    "vietcombank": ["vcb"],
}

DISPLAY_NAMES: dict[str, str] = {
    "momo": "MoMo", "vnpay": "VNPAY", "zalopay": "ZaloPay", "viettelmoney": "Viettel Money",
    "shopee": "Shopee", "lazada": "Lazada", "tiki": "Tiki", "tiktok": "TikTok", "chotot": "Chợ Tốt",
    "vietcombank": "Vietcombank", "techcombank": "Techcombank", "mbbank": "MB Bank",
    "bidv": "BIDV", "vietinbank": "VietinBank", "acb": "ACB",
}


def keywords_for(brand: str) -> list[str]:
    return [brand, *EXTRA_KEYWORDS.get(brand, [])]


def display_name(brand: str) -> str:
    return DISPLAY_NAMES.get(brand, brand)
