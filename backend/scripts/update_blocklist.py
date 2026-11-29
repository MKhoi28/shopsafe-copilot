"""Build app/services/security/data/phishing_domains.txt from a list of domains/URLs.
Usage (needs internet only if you pass a URL):
    python scripts\\update_blocklist.py <path-or-raw-URL-of-the-list>
Accepts one entry per line: domains or full URLs. Lines starting with # are ignored."""
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

OUT = Path(__file__).resolve().parents[1] / "app" / "services" / "security" / "data" / "phishing_domains.txt"
DOMAIN = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")


def read_source(src: str) -> str:
    if src.startswith(("http://", "https://")):
        with urllib.request.urlopen(src, timeout=60) as r:       # noqa: S310 (explicit user-provided URL)
            return r.read().decode("utf-8", "ignore")
    return Path(src).read_text(encoding="utf-8", errors="ignore")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    domains: set[str] = set()
    for line in read_source(sys.argv[1]).splitlines():
        line = line.strip().lower()
        if not line or line.startswith("#"):
            continue
        host = (urlsplit(line).hostname if "://" in line else line.split("/")[0].split(":")[0]) or ""
        host = host.rstrip(".")
        if DOMAIN.match(host):
            domains.add(host)
    header = [ln for ln in OUT.read_text(encoding="utf-8").splitlines() if ln.startswith("#")] if OUT.exists() else []
    OUT.write_text("\n".join([*header, *sorted(domains)]) + "\n", encoding="utf-8")
    print(f"{len(domains)} domains written to {OUT}")


if __name__ == "__main__":
    main()
