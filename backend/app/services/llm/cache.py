import time
from collections import OrderedDict


class TTLCache:
    """Small in-memory LRU with expiry. Not shared between processes (we run one worker)."""

    def __init__(self, maxsize: int = 256, ttl_s: float = 3600, clock=time.monotonic) -> None:
        self.maxsize, self.ttl, self._clock = maxsize, ttl_s, clock
        self._data: OrderedDict[str, tuple[float, object]] = OrderedDict()

    def get(self, key: str):
        item = self._data.get(key)
        if item is None:
            return None
        if self._clock() >= item[0]:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return item[1]

    def set(self, key: str, value) -> None:
        self._data[key] = (self._clock() + self.ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
