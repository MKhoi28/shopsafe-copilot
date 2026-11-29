"""Known-phishing domain list (e.g. ChongLuaDao, BSD-3-Clause). Loaded once, offline. Empty file = feature off."""
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "data" / "phishing_domains.txt"


class Blocklist:
    def __init__(self, domains: set[str] | None = None) -> None:
        self.domains: frozenset[str] = frozenset(domains or ())

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Blocklist":
        if not path.exists():
            return cls()
        out = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().lower()
            if line and not line.startswith("#"):
                out.add(line)
        return cls(out)

    def __len__(self) -> int:
        return len(self.domains)

    def match(self, host: str) -> str | None:
        """Returns the listed domain that matches host or one of its parent domains (never a bare TLD)."""
        if not self.domains:
            return None
        labels = host.lower().rstrip(".").split(".")
        for i in range(len(labels) - 1):
            cand = ".".join(labels[i:])
            if cand in self.domains:
                return cand
        return None
