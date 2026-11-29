"""URL checks: official allowlist, brand in domain / typosquat / subdomain, risky TLD, HTTP, IP, punycode,
shorteners, known-phishing blocklist. Pure functions, no network."""
import re
from dataclasses import dataclass, field

from app.core.reason_codes import REASON_CODE_MESSAGES_VI  # noqa: F401  (vocabulary lives there)
from app.services.security.blocklist import Blocklist
from app.services.security.brands import OFFICIAL_BRAND_DOMAINS, display_name, keywords_for
from app.services.security.domain import ParsedUrl, parse_url
from app.services.security.types import Signal

RISKY_TLDS = {"xyz", "top", "click", "icu", "site", "online", "live", "buzz", "cfd", "sbs", "vip", "cc", "tk", "ml", "ga"}
SHORTENERS = {"bit.ly", "tinyurl.com", "s.id", "cutt.ly", "t.co", "rebrand.ly", "shorturl.at"}
_HOMO = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "$": "s", "@": "a"})


@dataclass
class UrlResult:
    parsed: ParsedUrl | None
    signals: list[Signal] = field(default_factory=list)
    official_brand: str | None = None      # brand whose official domain this page is on
    brand_hit: str | None = None           # brand being impersonated through the domain / subdomain
    blocklisted: bool = False

    @property
    def points(self) -> int:
        return min(100, sum(s.points for s in self.signals))


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 3:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _hn(s: str) -> str:
    return s.lower().translate(_HOMO).replace("rn", "m")


def _tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[-_./]", _hn(s)) if t]


def official_brand_of(registrable: str) -> str | None:
    for brand, domains in OFFICIAL_BRAND_DOMAINS.items():
        if registrable in domains:
            return brand
    return None


def _find_brand(p: ParsedUrl) -> tuple[str, str, str] | None:
    """Returns (brand, code, strength) for the first brand hit, else None. strength: strong | weak."""
    label_t, sub_t, path_t = _tokens(p.label), _tokens(p.subdomain), _tokens(p.path)
    for brand in OFFICIAL_BRAND_DOMAINS:
        for kw in keywords_for(brand):
            short = len(kw) <= 4                         # short keywords: whole-token match only
            if (kw in label_t) if short else any(kw in t for t in label_t):
                return brand, "BRAND_IN_DOMAIN", "strong"
            if len(kw) >= 6 and any(0 < levenshtein(t, kw) <= (1 if len(kw) < 8 else 2) for t in label_t):
                return brand, "BRAND_TYPOSQUAT", "strong"
            if (kw in sub_t) if short else any(kw in t for t in sub_t):
                return brand, "BRAND_IN_SUBDOMAIN", "strong"
            if (kw in path_t) if short else any(kw in t for t in path_t):
                return brand, "BRAND_IN_PATH", "weak"
    return None


def analyze_url(raw: str, blocklist: Blocklist | None = None) -> UrlResult:
    p = parse_url(raw)
    res = UrlResult(parsed=p)
    if p is None or p.reserved:                 # unparsable or non-internet host (.local ...): nothing to judge
        return res

    official = official_brand_of(p.registrable)
    if official:
        res.official_brand = official
        return res

    sigs = res.signals
    if blocklist and (hit := blocklist.match(p.host)):
        res.blocklisted = True
        sigs.append(Signal("BLOCKLIST_MATCH", "critical", 90,
                           f"Tên miền {hit} nằm trong danh sách trang lừa đảo đã được cộng đồng báo cáo.",
                           evidence={"listed": hit}))

    if not p.is_ip:
        found = _find_brand(p)
        if found:
            brand, code, strength = found
            name, official_dom = display_name(brand), sorted(OFFICIAL_BRAND_DOMAINS[brand])[0]
            if strength == "strong":
                res.brand_hit = brand
                sigs.append(Signal(code, "critical", 50,
                                   f"Tên miền {p.registrable} giả mạo thương hiệu {name} (tên miền chính thức: {official_dom}).",
                                   public_code="TYPOSQUATTING_DOMAIN",
                                   evidence={"domain": p.registrable, "brand": brand, "official": official_dom}))
            else:
                sigs.append(Signal(code, "medium", 10,
                                   f"Đường dẫn nhắc đến {name} nhưng trang không thuộc tên miền chính thức {official_dom}.",
                                   evidence={"brand": brand}))

    if p.suffix.split(".")[-1] in RISKY_TLDS:
        sigs.append(Signal("RISKY_TLD", "medium", 15,
                           f"Đuôi tên miền .{p.suffix} thường bị lạm dụng cho trang lừa đảo.", evidence={"tld": p.suffix}))
    if p.has_scheme and p.scheme == "http":
        sigs.append(Signal("NO_HTTPS", "medium", 15, "Trang không mã hóa (HTTP), không nên nhập thông tin thanh toán."))
    if p.is_ip or p.is_punycode or p.has_userinfo:
        sigs.append(Signal("IP_PUNYCODE_OR_AT", "high", 25, "Địa chỉ trang bất thường (dùng IP, ký tự lạ hoặc ký tự @)."))
    if p.label.count("-") >= 3 or len(p.host.split(".")) >= 5:
        sigs.append(Signal("EXCESSIVE_STRUCTURE", "low", 10, "Tên miền quá dài hoặc có nhiều tầng bất thường."))
    if p.registrable in SHORTENERS:
        sigs.append(Signal("URL_SHORTENER", "low", 10, "Link rút gọn, không thể biết đích đến thật."))
    return res
