def test_health_shape(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")
    assert set(body["models_loaded"]) == {"seeding_detector", "scam_detector"}
    assert {"llm_provider", "uptime_seconds"} <= body.keys()
    assert "x-request-id" in r.headers


def test_health_mock_mode_is_ok(mock_client):
    body = mock_client.get("/health").json()
    assert body["status"] == "ok" and body["mock_mode"] is True
