import pytest

EXT = "chrome-extension://" + "abcdefghijklmnop" * 2     # 32 chars in a-p


def _preflight(client, origin):
    return client.options(
        "/api/analyze-page",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


@pytest.mark.parametrize("origin", [EXT, "https://shopsafe-demo.vercel.app", "https://shopsafe-copilot-web.vercel.app", "http://localhost:3000"])
def test_allowed_origins(client, origin):
    r = _preflight(client, origin)
    assert r.headers.get("access-control-allow-origin") == origin


@pytest.mark.parametrize("origin", ["https://evil.com", "https://evil.vercel.app", "chrome-extension://tooshort"])
def test_blocked_origins(client, origin):
    r = _preflight(client, origin)
    assert "access-control-allow-origin" not in r.headers
