"""Needs httpx (installed with the project). Uses httpx.MockTransport: no network."""
import asyncio
import json

import httpx
import pytest

from app.services.llm.client import LLMError, OpenAICompatClient


def make(handler, model="openai/gpt-oss-120b", **kw):
    return OpenAICompatClient("groq", "https://api.test/v1/", "secret-key", model,
                              http=httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kw)


def ok(content='{"explanation": "x"}'):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def chat(client):
    return asyncio.run(client.chat("sys", "user", 5.0))


def test_request_shape_for_gpt_oss():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"], seen["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
        return ok()

    assert chat(make(handler, reasoning_effort="low", max_tokens=900)) == '{"explanation": "x"}'
    b = seen["body"]
    assert seen["url"] == "https://api.test/v1/chat/completions" and seen["auth"] == "Bearer secret-key"
    assert b["model"] == "openai/gpt-oss-120b" and b["response_format"] == {"type": "json_object"}
    assert b["reasoning_effort"] == "low" and b["max_tokens"] == 900
    assert [m["role"] for m in b["messages"]] == ["system", "user"]


def test_no_reasoning_effort_for_other_models():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return ok()

    chat(make(handler, model="llama-3.3-70b-versatile", reasoning_effort="low"))
    assert "reasoning_effort" not in seen["body"]


@pytest.mark.parametrize("status,kind", [(429, "rate_limit"), (500, "server"), (503, "server"), (401, "auth"),
                                         (403, "auth"), (404, "bad_request")])
def test_http_errors_map_to_kinds(status, kind):
    with pytest.raises(LLMError) as e:
        chat(make(lambda r: httpx.Response(status, text="nope")))
    assert e.value.kind == kind


def test_retry_after_is_parsed():
    with pytest.raises(LLMError) as e:
        chat(make(lambda r: httpx.Response(429, headers={"retry-after": "12"}, text="slow down")))
    assert e.value.retry_after == 12.0


def test_empty_or_odd_bodies_are_bad_output():
    for resp in (ok(""), httpx.Response(200, json={"oops": 1}), httpx.Response(200, text="<html>")):
        with pytest.raises(LLMError) as e:
            chat(make(lambda r, resp=resp: resp))
        assert e.value.kind == "bad_output"


def test_timeout_and_network_errors():
    def slow(request):
        raise httpx.ReadTimeout("too slow")

    def down(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(LLMError) as e:
        chat(make(slow))
    assert e.value.kind == "timeout"
    with pytest.raises(LLMError) as e:
        chat(make(down))
    assert e.value.kind == "network"


def test_drops_response_format_once_if_the_provider_rejects_it():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, text='{"error": "response_format is not supported for this model"}')
        return ok()

    client = make(handler)
    assert chat(client)
    assert "response_format" in bodies[0] and "response_format" not in bodies[1]
    chat(client)                                                       # remembered: no JSON mode from now on
    assert "response_format" not in bodies[2]
