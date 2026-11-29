"""Stdlib-only URL parsing. No network, no external suffix list (so .local / .xyz never surprise us)."""
import ipaddress
from dataclasses import dataclass
from urllib.parse import urlsplit

# Common multi-part public suffixes. Anything else is treated as a single-label TLD.
MULTI_PART_SUFFIXES = {
    "com.vn", "net.vn", "org.vn", "gov.vn", "edu.vn", "ac.vn", "biz.vn", "info.vn", "name.vn", "pro.vn",
    "health.vn", "int.vn", "co.uk", "org.uk", "com.au", "co.jp", "com.cn", "co.kr", "com.sg", "com.my",
    "co.th", "co.id", "com.br", "com.hk", "com.tw", "co.in", "co.nz", "com.ph",
}
# Names that can never exist on the public internet: skip domain-based checks for them.
RESERVED_SUFFIXES = {"local", "localhost", "test", "example", "invalid", "internal", "lan", "home", "corp"}


@dataclass(frozen=True)
class ParsedUrl:
    raw: str
    scheme: str
    has_scheme: bool
    host: str
    netloc: str
    path: str
    registrable: str
    subdomain: str
    label: str
    suffix: str
    is_ip: bool
    is_punycode: bool
    has_userinfo: bool
    reserved: bool


def parse_url(raw: str) -> ParsedUrl | None:
    s = (raw or "").strip()
    if not s:
        return None
    has_scheme = "://" in s
    try:
        parts = urlsplit(s if has_scheme else "http://" + s.lstrip("/"))
        host = (parts.hostname or "").lower().rstrip(".")
    except ValueError:
        return None
    if not host:
        return None

    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False

    labels = [x for x in host.split(".") if x]
    if is_ip:
        label, suffix, sub, registrable = host, "", "", host
    else:
        n = 2 if (len(labels) >= 3 and ".".join(labels[-2:]) in MULTI_PART_SUFFIXES) else (1 if len(labels) >= 2 else 0)
        suffix = ".".join(labels[-n:]) if n else ""
        rest = labels[:-n] if n else labels
        label = rest[-1] if rest else labels[0]
        sub = ".".join(rest[:-1]) if len(rest) > 1 else ""
        registrable = f"{label}.{suffix}" if suffix and rest else host

    return ParsedUrl(
        raw=s,
        scheme=parts.scheme.lower() if has_scheme else "",
        has_scheme=has_scheme,
        host=host,
        netloc=parts.netloc,
        path=parts.path or "",
        registrable=registrable,
        subdomain=sub,
        label=label,
        suffix=suffix,
        is_ip=is_ip,
        is_punycode=any(x.startswith("xn--") for x in labels),
        has_userinfo="@" in parts.netloc,
        reserved=(not is_ip) and (len(labels) == 1 or labels[-1] in RESERVED_SUFFIXES),
    )
