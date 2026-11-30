import asyncio

from app.services.llm.chain import LLMChain
from app.services.llm.errors import LLMError
from tests.fakes import CHAIN_CFG, FakeClient, FakeClock, rate_limit, server_error


def run(chain, parse=lambda t: t):
    return asyncio.run(chain.complete("sys", "user", parse))


def test_first_provider_wins():
    a, b = FakeClient(["ok-a"], "groq", "m1"), FakeClient(["ok-b"], "groq", "m2")
    value, client = run(LLMChain([a, b], CHAIN_CFG, clock=FakeClock()))
    assert value == "ok-a" and client is a and b.calls == 0


def test_rate_limit_moves_on_and_breaker_skips_until_retry_after():
    clock = FakeClock()
    a, b = FakeClient([rate_limit(30), "from-a-again"], "groq", "m1"), FakeClient(["ok-b"], "groq", "m2")
    chain = LLMChain([a, b], CHAIN_CFG, clock=clock)
    assert run(chain)[0] == "ok-b" and a.calls == 1 and chain.is_open(a)
    assert run(chain)[0] == "ok-b" and a.calls == 1                       # skipped while open
    clock.t += 31
    assert run(chain)[0] == "from-a-again" and a.calls == 2               # healthy again


def test_server_errors_open_the_breaker_after_three_failures():
    a, b = FakeClient([server_error()], "groq", "m1"), FakeClient(["ok-b"], "groq", "m2")
    chain = LLMChain([a, b], CHAIN_CFG, clock=FakeClock())
    run(chain)                          # attempt + 1 retry = 2 failures
    assert not chain.is_open(a)
    run(chain)                          # 3rd failure opens it, no retry after that
    assert chain.is_open(a) and a.calls == 3
    run(chain)
    assert a.calls == 3                 # skipped now


def test_bad_output_moves_on_without_opening_the_breaker():
    a, b = FakeClient(["garbage"], "groq", "m1"), FakeClient(['{"x": 1}'], "groq", "m2")
    chain = LLMChain([a, b], CHAIN_CFG, clock=FakeClock())
    import json
    value, client = run(chain, parse=lambda t: json.loads(t) if t.startswith("{") else None)
    assert client is b and value == {"x": 1} and not chain.is_open(a)


def test_everything_fails_returns_none_never_raises():
    chain = LLMChain([FakeClient([rate_limit()], "groq", "m1"), FakeClient([LLMError("network", "x")], "groq", "m2")],
                     CHAIN_CFG, clock=FakeClock())
    assert run(chain) is None
    assert LLMChain([], CHAIN_CFG).active_provider() == "template"


def test_auth_error_opens_for_ten_minutes():
    clock = FakeClock()
    a = FakeClient([LLMError("auth", "bad key")], "groq", "m1")
    chain = LLMChain([a], CHAIN_CFG, clock=clock)
    run(chain)
    clock.t += 300
    assert chain.is_open(a)
    clock.t += 400
    assert not chain.is_open(a)


def test_hard_timeout_falls_through_to_the_next_provider():
    a, b = FakeClient(["hang"], "groq", "m1"), FakeClient(["ok-b"], "groq", "m2")
    chain = LLMChain([a, b], CHAIN_CFG, clock=FakeClock())
    value, client = run(chain)
    assert value == "ok-b" and a.calls >= 1


def test_total_budget_stops_the_chain():
    clock = FakeClock()
    a = FakeClient([server_error()], "groq", "m1", clock=clock, advance=4.5)     # each failing call "takes" 4.5 s
    b = FakeClient(["ok-b"], "groq", "m2")
    assert run(LLMChain([a, b], CHAIN_CFG, clock=clock)) is None
    assert b.calls == 0                                                          # budget (8 s) was gone


def test_active_provider_reports_first_healthy():
    clock = FakeClock()
    a, b = FakeClient([rate_limit(30)], "groq", "m1"), FakeClient(["ok"], "local", "m2")
    chain = LLMChain([a, b], CHAIN_CFG, clock=clock)
    assert chain.active_provider() == "groq"
    run(chain)
    assert chain.active_provider() == "local"
