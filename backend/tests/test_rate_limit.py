from app.core.rate_limit import RateLimiter

BODY = {"content": "Chuyển cọc 500k giữ máy nha"}
ORIGIN = {"Origin": "https://shopsafe-copilot-web.vercel.app"}


def test_window_slides_and_clients_are_separate():
    rl = RateLimiter(2)
    assert rl.check("a", 0) is None and rl.check("a", 1) is None
    assert rl.check("a", 2) == 58                # third call in the same minute waits for the first to expire
    assert rl.check("b", 2) is None              # other visitors unaffected
    assert rl.check("a", 60.5) is None           # first hit has left the window


def test_api_returns_429_with_error_format_cors_and_retry_after(limited_client):
    for _ in range(3):
        assert limited_client.post("/api/analyze-text", json=BODY, headers=ORIGIN).status_code == 200
    r = limited_client.post("/api/analyze-text", json=BODY, headers=ORIGIN)
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "RATE_LIMITED"
    assert int(r.headers["retry-after"]) >= 1
    assert r.headers["access-control-allow-origin"] == ORIGIN["Origin"]       # the browser can read the error
    assert limited_client.get("/health").status_code == 200                    # health checks never limited
