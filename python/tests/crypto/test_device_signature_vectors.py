"""The device form of the request signature, against the shared vectors in
`test-fixtures/agent-device/sign-in-vectors.json`. The TypeScript SDK runs the same
file (`typescript/tests/unit/crypto/device-signature-vectors.test.ts`): a
signer is correct when, given a case's key, request, `created`, `expires` and
nonce, it produces the signature base and the three headers byte for byte
(Ed25519 is deterministic)."""

import json
import re
from pathlib import Path

import httpx
import pytest

from webagents.crypto.device_identity import (
    DeviceIdentity,
    device_fingerprint,
    device_thumbprint,
    normalize_user_code,
)
from webagents.crypto.http_signature import (
    DeviceAuth,
    SigningError,
    SigningKey,
    sign_device_request,
    sign_request,
)

VECTORS = json.loads(
    (Path(__file__).resolve().parents[3] / "test-fixtures" / "agent-device" / "sign-in-vectors.json").read_text(encoding="utf-8")
)
KEYS = {key["name"]: key for key in VECTORS["keys"]}
EMPTY_OBJECT_DIGEST = "sha-256=:RBNvo1WzZ4oRRq0W9+hknpT7T8If536DEMBg9hyq/4o=:"


def key_named(name: str) -> DeviceIdentity:
    return DeviceIdentity.from_private_jwk(KEYS[name]["private_jwk"])


@pytest.mark.parametrize("key", VECTORS["keys"], ids=lambda k: k["name"])
def test_thumbprint_and_fingerprint(key):
    assert device_thumbprint(key["public_jwk"]) == key["thumbprint"]
    identity = DeviceIdentity.from_private_jwk(key["private_jwk"])
    assert identity.thumbprint == key["thumbprint"]
    assert identity.fingerprint == key["fingerprint"]
    assert device_fingerprint(key["thumbprint"]) == key["fingerprint"]
    assert identity.public_jwk() == {"kty": "OKP", "crv": "Ed25519", "x": key["public_jwk"]["x"]}
    assert identity.private_jwk() == key["private_jwk"]
    # The private JWK's `d` is the seed.
    import base64

    assert base64.urlsafe_b64decode(key["private_jwk"]["d"] + "=").hex() == key["private_seed_hex"]


def test_a_new_key_is_ed25519_with_a_43_character_thumbprint_and_no_two_are_alike():
    a, b = DeviceIdentity.generate(), DeviceIdentity.generate()
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", a.thumbprint)
    assert a.thumbprint != b.thumbprint
    assert re.fullmatch(r"[BCDFGHJKLMNPQRSTVWXZ]{4}(-[BCDFGHJKLMNPQRSTVWXZ]{4}){3}", a.fingerprint)
    assert DeviceIdentity.from_private_jwk(a.private_jwk()).thumbprint == a.thumbprint


def test_refuses_anything_that_is_not_an_ed25519_private_key():
    for bad in (VECTORS["keys"][0]["public_jwk"], {"kty": "EC", "crv": "P-256", "x": "a", "d": "b"}, None, "x"):
        with pytest.raises(ValueError):
            DeviceIdentity.from_private_jwk(bad)
    # An `x` that is not the public half of `d`.
    mixed = dict(KEYS["device-1"]["private_jwk"], x=KEYS["device-2"]["public_jwk"]["x"])
    with pytest.raises(ValueError):
        DeviceIdentity.from_private_jwk(mixed)
    with pytest.raises(ValueError):
        device_fingerprint("short")


def test_user_codes():
    codes = VECTORS["user_codes"]
    for spelling in codes["accepted_as_the_same"]:
        assert normalize_user_code(spelling) == codes["shown"]
    for not_a_code in codes["not_codes"]:
        assert normalize_user_code(not_a_code) is None
    assert normalize_user_code(None) is None


def test_carries_the_five_cases():
    assert [case["name"] for case in VECTORS["cases"]] == [
        "authorize",
        "token poll",
        "refresh",
        "signed call, no token",
        "signed call with a token",
    ]


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: c["name"])
def test_vector(case):
    key = key_named(case["key"])
    assert key.thumbprint == case["keyid"]
    request = case["request"]
    body = b"" if request["body"] is None else request["body"].encode("utf-8")
    signed = sign_device_request(
        key.signing_key,
        request["method"],
        request["url"],
        body,
        created=case["created"],
        lifetime=case["expires"] - case["created"],
        nonce=case["nonce"],
        headers=request["headers"],
    )
    record = signed.signatures[0]
    assert len(signed.signatures) == 1
    assert record.base == case["signature_base"]
    assert record.label == VECTORS["profile"]["label"]
    assert signed.headers["Signature-Input"] == case["expected"]["signature-input"]
    assert signed.headers["Signature"] == case["expected"]["signature"]
    assert signed.headers.get("Content-Digest") == case["expected"]["content-digest"]
    assert (record.created, record.expires) == (case["created"], case["expires"])
    # The device form: no Signature-Agent header, and the component is not covered.
    assert "Signature-Agent" not in signed.headers
    assert "signature-agent" not in signed.headers["Signature-Input"]
    covered = signed.headers["Signature-Input"].split("(", 1)[1].split(")", 1)[0]
    assert [item.strip('"') for item in covered.split(" ")] == case["covered"]


def test_covers_content_digest_for_the_two_bytes_and_not_without_a_body():
    key = key_named("device-1").signing_key
    with_body = sign_device_request(key, "POST", "https://portal.test/x", b"{}")
    assert with_body.headers["Content-Digest"] == EMPTY_OBJECT_DIGEST
    assert '"@query" "content-digest")' in with_body.headers["Signature-Input"]
    without = sign_device_request(key, "DELETE", "https://portal.test/x")
    assert "Content-Digest" not in without.headers
    assert '"@query")' in without.headers["Signature-Input"]


def test_covers_authorization_whenever_one_is_sent_after_content_digest():
    key = key_named("device-1").signing_key
    signed = sign_device_request(
        key, "POST", "https://portal.test/x", b'{"a":1}', headers={"Authorization": "  Bearer abc  "}
    )
    assert '("@method" "@authority" "@path" "@query" "content-digest" "authorization")' in signed.headers["Signature-Input"]
    assert '\n"authorization": Bearer abc\n' in signed.signatures[0].base


def test_one_label_a_fresh_nonce_each_time_sixty_seconds_by_default():
    key = key_named("device-1").signing_key
    a = sign_device_request(key, "GET", "https://portal.test/api/user")
    b = sign_device_request(key, "GET", "https://portal.test/api/user")
    assert a.headers["Signature-Input"].startswith("sig1=(")
    assert "sig2" not in a.headers["Signature-Input"]
    assert a.signatures[0].nonce != b.signatures[0].nonce
    assert a.signatures[0].expires - a.signatures[0].created == 60
    assert ';tag="web-bot-auth"' in a.headers["Signature-Input"]
    with pytest.raises(SigningError):
        sign_device_request(key, "GET", "https://portal.test/", lifetime=3601)
    with pytest.raises(SigningError):
        sign_device_request([key], "GET", "https://portal.test/")  # type: ignore[arg-type]


def test_lowercases_the_authority_and_drops_a_default_port():
    signed = sign_device_request(key_named("device-1").signing_key, "GET", "https://Portal.Test:443/api/user")
    assert '"@authority": portal.test\n' in signed.signatures[0].base


def test_device_auth_signs_an_httpx_request_and_removes_a_signature_agent():
    identity = key_named("device-2")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = request.headers
        seen["body"] = request.content
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler), auth=DeviceAuth(identity.signing_key, clock=lambda: 1795651200)) as client:
        client.post(
            "https://portal.test/api/agents/device/refresh",
            content=b"{}",
            headers={"content-type": "application/json", "signature-agent": 'sig1="https://x.example/.well-known/jwks.json"'},
        )
    assert "signature-agent" not in seen["headers"]
    assert f'keyid="{identity.thumbprint}"' in seen["headers"]["signature-input"]
    assert ";created=1795651200;expires=1795651260;" in seen["headers"]["signature-input"]
    assert seen["headers"]["content-digest"] == EMPTY_OBJECT_DIGEST
    assert seen["body"] == b"{}"


def test_the_published_key_form_is_as_it_was():
    key = SigningKey.from_private_key(key_named("device-1").signing_key.private_key)
    signed = sign_request([key], "https://agent.example/agents/mini", "GET", "https://portal.test/api/user")
    assert "https://agent.example/agents/mini/.well-known/jwks.json" in signed.headers["Signature-Agent"]
    assert '"signature-agent";key="sig1")' in signed.headers["Signature-Input"]
