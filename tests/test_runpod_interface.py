"""Offline security and protocol checks; never calls Runpod or AWS."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "runpod_interface", Path(__file__).parents[1] / "services/runpod_interface/app.py"
)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("PUBLIC_URL", "https://interface.example")
    monkeypatch.setenv("COGNITO_DOMAIN", "https://login.example")
    monkeypatch.setenv("COGNITO_ISSUER", "https://issuer.example/pool")
    monkeypatch.setenv("ALLOWED_PODS", "pod1")
    monkeypatch.setenv("ALLOWED_ENDPOINTS", "endpoint1")
    monkeypatch.setenv("ENABLE_WRITES", "false")


def event(message=None, path="/mcp", method="POST"):
    return {
        "rawPath": path,
        "requestContext": {"http": {"method": method}},
        "headers": {},
        "body": json.dumps(message),
    }


def test_discovery_without_authentication():
    out = app.handler(event(path="/.well-known/oauth-protected-resource/mcp", method="GET"), None)
    assert json.loads(out["body"])["resource"] == "https://interface.example/mcp"
    out = app.handler(event(path="/.well-known/oauth-authorization-server", method="GET"), None)
    assert json.loads(out["body"])["code_challenge_methods_supported"] == ["S256"]


def test_unauthorized_never_calls_runpod(monkeypatch):
    def denied(headers):
        raise ValueError("secret error must not escape")

    monkeypatch.setattr(app, "authenticate", denied)
    out = app.handler(event({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}), None)
    assert out["statusCode"] == 401
    assert "secret error" not in out["body"]
    assert "resource_metadata=" in out["headers"]["WWW-Authenticate"]


def test_writes_require_scope_and_switch(monkeypatch):
    for switch, scope in [("false", "runpod/read runpod/write"), ("true", "runpod/read")]:
        monkeypatch.setenv("ENABLE_WRITES", switch)
        with pytest.raises(ValueError, match="Writes"):
            app.execute("stop_pod", {"pod_id": "pod1"}, {"scope": scope})


@pytest.mark.parametrize("resource", ["other", "../pods", "endpoint1/status/x", "", 42])
def test_cannot_escape_endpoint_allowlist(resource):
    with pytest.raises(ValueError):
        app.execute("endpoint_health", {"endpoint_id": resource}, {})


def test_pod_list_removes_credentials_and_other_resources(monkeypatch):
    monkeypatch.setattr(
        app,
        "runpod",
        lambda *a, **kw: [
            {"id": "pod1", "name": "research", "env": {"TOKEN": "secret"}, "costPerHr": 0.5},
            {"id": "other", "name": "private"},
        ],
    )
    assert app.execute("list_pods", {}, {}) == [
        {"id": "pod1", "name": "research", "costPerHr": 0.5}
    ]


def test_job_policy_and_no_retry(monkeypatch):
    monkeypatch.setenv("ENABLE_WRITES", "true")
    calls = []

    def upstream(*args, **kwargs):
        calls.append((args, kwargs))
        return {"id": "job1", "status": "IN_QUEUE"}

    monkeypatch.setattr(app, "runpod", upstream)
    app.execute(
        "submit_job",
        {"endpoint_id": "endpoint1", "input": {"limit": 100}, "timeout_seconds": 20},
        {"scope": "runpod/write"},
    )
    assert len(calls) == 1
    assert calls[0][0][2]["policy"] == {"executionTimeout": 20000, "ttl": 3620000}
    for timeout in [True, 0, 901, "100"]:
        with pytest.raises(ValueError):
            app.execute(
                "submit_job",
                {"endpoint_id": "endpoint1", "input": {}, "timeout_seconds": timeout},
                {"scope": "runpod/write"},
            )
    assert len(calls) == 1


def test_notifications_never_execute_tools(monkeypatch):
    monkeypatch.setattr(app, "authenticate", lambda h: {})
    monkeypatch.setattr(app, "execute", lambda *a: pytest.fail("notification ran a tool"))
    out = app.handler(
        event({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "stop_pod"}}), None
    )
    assert out["statusCode"] == 202


def test_initialize_and_malformed_requests(monkeypatch):
    monkeypatch.setattr(app, "authenticate", lambda h: {})
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-03-26"},
    }
    result = json.loads(app.handler(event(request), None)["body"])["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["capabilities"] == {"tools": {}}
    assert app.handler(event([]), None)["statusCode"] == 400
    request["params"] = []
    assert json.loads(app.handler(event(request), None)["body"])["error"]["code"] == -32602


def test_cross_origin_rejected(monkeypatch):
    monkeypatch.setattr(app, "authenticate", lambda h: pytest.fail("origin not checked first"))
    request = event()
    request["headers"]["origin"] = "https://attacker.example"
    assert app.handler(request, None)["statusCode"] == 403


def test_no_redirects():
    assert (
        app.NoRedirect().redirect_request(None, None, 302, "", {}, "https://attacker.example")
        is None
    )
