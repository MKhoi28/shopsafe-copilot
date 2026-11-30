"""Fakes for LLM tests: scripted clients and a controllable clock."""
import asyncio
from types import SimpleNamespace

from app.services.llm.errors import LLMError

CHAIN_CFG = SimpleNamespace(llm_total_budget_s=8.0, llm_provider_timeout_s=0.2, llm_breaker_failures=3,
                            llm_breaker_cooldown_s=60.0)


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeClient:
    """script items: a str (returned), an LLMError (raised), "hang" (sleeps past the timeout), or ("delay", s, str)."""

    def __init__(self, script, name="groq", model="m1", clock: FakeClock | None = None, advance: float = 0.0):
        self.script, self.name, self.model = list(script), name, model
        self.calls, self.prompts, self.clock, self.advance = 0, [], clock, advance

    async def chat(self, system: str, user: str, timeout: float) -> str:
        step = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        self.prompts.append(user)
        if self.clock and self.advance:
            self.clock.t += self.advance
        if step == "hang":
            await asyncio.sleep(10)
        if isinstance(step, tuple):
            await asyncio.sleep(step[1])
            return step[2]
        if isinstance(step, Exception):
            raise step
        return step

    async def aclose(self) -> None:
        pass


def rate_limit(retry_after=None) -> LLMError:
    return LLMError("rate_limit", "429", retry_after)


def server_error() -> LLMError:
    return LLMError("server", "HTTP 503")
