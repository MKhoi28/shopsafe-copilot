"""Provider chain with per-provider timeout, total budget, one retry and a circuit breaker.
Never raises: returns None when nobody produced a usable answer (the caller then uses the template)."""
import asyncio
import logging
import time

from app.services.llm.errors import LLMError

log = logging.getLogger("shopsafe.llm")


class LLMChain:
    def __init__(self, clients, cfg, clock=time.monotonic) -> None:
        self.clients = list(clients)
        self.cfg = cfg
        self._clock = clock
        self._state: dict[str, dict] = {self._key(c): {"fails": 0, "open_until": 0.0} for c in self.clients}

    @staticmethod
    def _key(c) -> str:
        return f"{c.name}:{c.model}"

    def is_open(self, c) -> bool:
        return self._clock() < self._state[self._key(c)]["open_until"]

    def active_provider(self) -> str:
        for c in self.clients:
            if not self.is_open(c):
                return c.name
        return "template"

    def _success(self, c) -> None:
        self._state[self._key(c)].update(fails=0, open_until=0.0)

    def _failure(self, c, err: LLMError) -> None:
        st = self._state[self._key(c)]
        now = self._clock()
        if err.kind == "auth":
            st["open_until"] = now + 600                       # bad key: stop hammering
        elif err.kind == "rate_limit":
            st["open_until"] = now + min(err.retry_after or self.cfg.llm_breaker_cooldown_s, 60.0)
        elif err.kind in ("timeout", "network", "server"):
            st["fails"] += 1
            if st["fails"] >= self.cfg.llm_breaker_failures:
                st["open_until"] = now + self.cfg.llm_breaker_cooldown_s
                st["fails"] = 0
        # bad_output / bad_request: provider is up, just move on without opening the breaker

    async def complete(self, system: str, user: str, parse):
        """parse(text) -> value | None. Returns (value, client) or None."""
        deadline = self._clock() + self.cfg.llm_total_budget_s
        for c in self.clients:
            if self.is_open(c):
                continue
            retried = False
            while True:
                remaining = deadline - self._clock()
                if remaining < 1.0:
                    return None
                timeout = min(self.cfg.llm_provider_timeout_s, remaining)
                try:
                    text = await asyncio.wait_for(c.chat(system, user, timeout), timeout + 0.5)   # hard cap
                    value = parse(text)
                    if value is None:
                        raise LLMError("bad_output", "failed validation")
                    self._success(c)
                    return value, c
                except asyncio.TimeoutError:
                    err = LLMError("timeout", "hard timeout")
                except LLMError as exc:
                    err = exc
                except Exception as exc:                                  # defensive: never break the request
                    err = LLMError("network", repr(exc))
                log.warning("LLM %s failed: %s", self._key(c), err)
                self._failure(c, err)
                if (err.kind in ("timeout", "network", "server") and not retried and not self.is_open(c)
                        and deadline - self._clock() > 2.0):
                    retried = True
                    continue
                break
        return None

    async def aclose(self) -> None:
        for c in self.clients:
            close = getattr(c, "aclose", None)
            if close:
                await close()
