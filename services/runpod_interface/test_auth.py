"""Run with the interface requirements installed, separately from the ML environment."""

import json
import time
from types import SimpleNamespace

import app
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa


@pytest.fixture
def signing(monkeypatch):
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv("PUBLIC_URL", "https://interface.example")
    monkeypatch.setenv("COGNITO_ISSUER", "https://issuer.example/pool")
    monkeypatch.setenv("COGNITO_CLIENT_ID", "client")
    monkeypatch.setenv("ALLOWED_SUBJECTS", "owner")
    monkeypatch.setattr(
        app,
        "jwks",
        lambda: SimpleNamespace(
            get_signing_key_from_jwt=lambda token: SimpleNamespace(key=private.public_key())
        ),
    )
    claims = {
        "iss": "https://issuer.example/pool",
        "aud": "https://interface.example/mcp",
        "sub": "owner",
        "client_id": "client",
        "token_use": "access",
        "iat": int(time.time()),
        "exp": int(time.time()) + 60,
        "scope": "runpod/read",
    }
    return private, claims


def test_valid_signature(signing):
    key, claims = signing
    token = jwt.encode(claims, key, algorithm="RS256")
    assert app.authenticate({"authorization": "Bearer " + token})["sub"] == "owner"


@pytest.mark.parametrize(
    "field,value",
    [
        ("iss", "https://attacker.example"),
        ("aud", "https://other.example/mcp"),
        ("sub", "another-user"),
        ("client_id", "other-client"),
        ("token_use", "id"),
        ("scope", "openid"),
        ("exp", 1),
    ],
)
def test_invalid_claims(signing, field, value):
    key, claims = signing
    claims[field] = value
    token = jwt.encode(claims, key, algorithm="RS256")
    with pytest.raises((ValueError, jwt.PyJWTError)):
        app.authenticate({"authorization": "Bearer " + token})


def test_forgery(signing):
    _, claims = signing
    impostor = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = jwt.encode(claims, impostor, algorithm="RS256")
    with pytest.raises(jwt.InvalidSignatureError):
        app.authenticate({"authorization": "Bearer " + token})


def test_missing_audience(signing):
    key, claims = signing
    del claims["aud"]
    token = jwt.encode(claims, key, algorithm="RS256")
    with pytest.raises(jwt.MissingRequiredClaimError):
        app.authenticate({"authorization": "Bearer " + token})


def test_jwks_round_trip(signing, monkeypatch):
    key, claims = signing
    client = jwt.PyJWKClient("https://issuer.example/pool/.well-known/jwks.json")
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    public_jwk.update(kid="test-key", use="sig", alg="RS256")
    monkeypatch.setattr(client, "fetch_data", lambda: {"keys": [public_jwk]})
    monkeypatch.setattr(app, "jwks", lambda: client)
    token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test-key"})
    assert app.authenticate({"authorization": "Bearer " + token})["sub"] == "owner"
