"""Per-IP sliding-window rate limit for the analysis endpoints. In memory: fine for the single uvicorn worker we run."""
import time
from collections import deque


class RateLimiter:
    def __init__(self, per_minute: int, max_clients: int = 10_000) -> None:
        self.per_minute = per_minute
        self.max_clients = max_clients
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, now: float | None = None) -> float | None:
        """None if allowed (and counted), else seconds until the next request is allowed."""
        now = time.monotonic() if now is None else now
        q = self._hits.get(key)
        if q is None:
            if len(self._hits) >= self.max_clients:       # memory bound: forget idle clients first
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - 60}
            q = self._hits[key] = deque()
        while q and q[0] <= now - 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return max(1.0, 60 - (now - q[0]))
        q.append(now)
        return None
