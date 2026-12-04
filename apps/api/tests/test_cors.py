def test_cors_allows_console_origin(client):
    r = client.options(
        "/v1/moderate/text",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
