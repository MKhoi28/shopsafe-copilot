from app.services.security.blocklist import Blocklist
from app.services.security.domain import parse_url
from app.services.security.url_rules import analyze_url, levenshtein


def codes(url, bl=None):
    return {s.code for s in analyze_url(url, bl).signals}


def test_parse_basic_and_multipart_suffix():
    p = parse_url("https://pay.momo.vn/x?y=1")
    assert (p.registrable, p.subdomain, p.label) == ("momo.vn", "pay", "momo")
    p = parse_url("https://www.vietcombank.com.vn/")
    assert (p.registrable, p.suffix) == ("vietcombank.com.vn", "com.vn")


def test_parse_without_scheme_ip_reserved_and_garbage():
    assert parse_url("momo-pay-vn.xyz/login").registrable == "momo-pay-vn.xyz"
    assert parse_url("momo-pay-vn.xyz/login").has_scheme is False
    assert parse_url("http://1.2.3.4/pay").is_ip is True
    assert parse_url("https://chotot-demo.local/a").reserved is True
    assert parse_url("") is None and parse_url("   ") is None
    assert parse_url("http://[bad") is None
    assert parse_url("https://user@evil.com/").has_userinfo is True
    assert parse_url("https://xn--mmo-abc.vn").is_punycode is True


def test_official_domains_are_clean():
    for url in ["https://momo.vn", "https://www.momo.vn/x", "https://pay.shopee.vn/checkout",
                "https://www.vietcombank.com.vn/"]:
        r = analyze_url(url)
        assert r.official_brand and r.signals == [], url


def test_brand_impersonation_detected():
    for url in ["https://momo-pay-vn.xyz", "https://momo.vn.evil.com/x", "https://vietcombamk.com",
                "https://m0m0-vn.com", "https://shopee-sale.top", "https://momo.vercel.app"]:
        r = analyze_url(url)
        assert r.brand_hit, url
        assert any(s.public_code == "TYPOSQUATTING_DOMAIN" for s in r.signals), url


def test_no_false_positives_on_lookalike_words():
    for url in ["https://momoland.com", "https://moto-shop.vn", "https://tikitaka.com", "https://example.com",
                "https://mypham-xachtay-sieure.vn/serum-han-quoc-50ml"]:
        assert analyze_url(url).brand_hit is None, url


def test_path_mention_is_only_a_weak_signal():
    r = analyze_url("https://news.example.com/momo-review")
    assert r.brand_hit is None and "BRAND_IN_PATH" in {s.code for s in r.signals}
    assert not any(s.public_code for s in r.signals)


def test_technical_signals():
    assert "NO_HTTPS" in codes("http://shop.example.com")
    assert "NO_HTTPS" not in codes("shop.example.com")             # no scheme given: unknown, not HTTP
    assert "IP_PUNYCODE_OR_AT" in codes("http://1.2.3.4/pay")
    assert "IP_PUNYCODE_OR_AT" in codes("https://momo.vn@evil.com/")
    assert "RISKY_TLD" in codes("https://shop-abc.xyz")
    assert "URL_SHORTENER" in codes("https://bit.ly/abc")
    assert "EXCESSIVE_STRUCTURE" in codes("https://my-cheap-iphone-shop.com")


def test_reserved_hosts_are_skipped():
    r = analyze_url("https://chotot-demo.local/listing/iphone-16-pro-max-pass-gap")
    assert r.signals == [] and r.brand_hit is None                # scenario 4 domain: demo placeholder


def test_blocklist_matches_domain_and_parents():
    bl = Blocklist({"evil-bank.com"})
    r = analyze_url("https://login.evil-bank.com/x", bl)
    assert r.blocklisted and any(s.code == "BLOCKLIST_MATCH" for s in r.signals)
    assert not analyze_url("https://good.com", bl).blocklisted
    assert bl.match("com") is None
    assert Blocklist().match("evil-bank.com") is None             # empty list = feature off


def test_levenshtein():
    assert levenshtein("vietcombank", "vietcombamk") == 1
    assert levenshtein("momo", "momo") == 0
    assert levenshtein("momo", "x" * 20) == 99
