"""
A device identity: the one Ed25519 key a device holds after
`robutler agent login`.

An agent that runs on a device (a single-board computer, a gateway, a laptop)
has no public URL to publish a key set at, so it cannot sign the way a served
agent does, with a `Signature-Agent` header naming where its keys are. A
device identity has no URL at all. Its key is made on the device, the agent's
owner approves it once in a browser, and from then on the platform knows the
key by its RFC 7638 thumbprint, which is the `keyid` of every signature
(`sign_device_request` in `http_signature.py`).

A KEY IS BOUND ONCE. After a sign-out, or to sign in as another agent, the
device makes a new key; the platform refuses a key it has seen before.

The private key leaves this object only through `private_jwk()`, which exists
so the caller can put it in the secret store.
"""

from __future__ import annotations

import base64
import re
from typing import Any, Dict, Mapping, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from .http_signature import SigningKey, ed25519_public_jwk, jwk_thumbprint

#: The letters of a user code and of a fingerprint: no vowels, no digits,
#: nothing that reads as another letter.
DEVICE_CODE_ALPHABET = "BCDFGHJKLMNPQRSTVWXZ"

_B64URL_32_BYTES = re.compile(r"^[A-Za-z0-9_-]{43}$")


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def device_fingerprint(thumbprint: str) -> str:
    """The fingerprint a person compares: the first 16 bytes of the
    thumbprint, each mapped to `DEVICE_CODE_ALPHABET[byte % 20]`, in groups of
    four: `XXXX-XXXX-XXXX-XXXX`. The approval page shows the same string."""
    if not isinstance(thumbprint, str) or not _B64URL_32_BYTES.match(thumbprint):
        raise ValueError("not an RFC 7638 SHA-256 thumbprint")
    raw = _b64url_decode(thumbprint)
    letters = "".join(DEVICE_CODE_ALPHABET[b % len(DEVICE_CODE_ALPHABET)] for b in raw[:16])
    return "-".join(letters[i : i + 4] for i in range(0, 16, 4))


def normalize_user_code(value: Any) -> Optional[str]:
    """A user code as the platform compares it: without case, dashes or
    spaces. The eight letters as `XXXX-XXXX`, or `None` when the input is not
    a code (wrong length, or a character outside the alphabet)."""
    if not isinstance(value, str):
        return None
    letters = re.sub(r"[\s-]", "", value).upper()
    if len(letters) != 8 or any(letter not in DEVICE_CODE_ALPHABET for letter in letters):
        return None
    return f"{letters[:4]}-{letters[4:]}"


class DeviceIdentity:
    """One Ed25519 key and nothing else: no agent URL, no key set."""

    def __init__(self, private_key: ed25519.Ed25519PrivateKey) -> None:
        if not isinstance(private_key, ed25519.Ed25519PrivateKey):
            raise ValueError("not an Ed25519 private key")
        self._key = SigningKey.from_private_key(private_key)

    @classmethod
    def generate(cls) -> "DeviceIdentity":
        """A new key. Every sign-in starts with one."""
        return cls(ed25519.Ed25519PrivateKey.generate())

    @classmethod
    def from_private_jwk(cls, jwk: Any) -> "DeviceIdentity":
        """The identity a stored private JWK holds. Anything but an Ed25519
        private key, or one whose `x` is not the public half of its `d`, is
        refused."""
        if (
            not isinstance(jwk, Mapping)
            or jwk.get("kty") != "OKP"
            or jwk.get("crv") != "Ed25519"
            or not isinstance(jwk.get("x"), str)
            or not isinstance(jwk.get("d"), str)
            or not _B64URL_32_BYTES.match(jwk["x"])
            or not _B64URL_32_BYTES.match(jwk["d"])
        ):
            raise ValueError("not an Ed25519 private key")
        identity = cls(ed25519.Ed25519PrivateKey.from_private_bytes(_b64url_decode(jwk["d"])))
        if identity.public_jwk()["x"] != jwk["x"]:
            raise ValueError("not an Ed25519 private key: x is not the public half of d")
        return identity

    @property
    def signing_key(self) -> SigningKey:
        """The key as the request signer takes it."""
        return self._key

    @property
    def thumbprint(self) -> str:
        """The RFC 7638 thumbprint: the `keyid` on the wire."""
        return self._key.thumbprint

    @property
    def fingerprint(self) -> str:
        """What a person compares with the approval page."""
        return device_fingerprint(self._key.thumbprint)

    def public_jwk(self) -> Dict[str, str]:
        """The public key as the platform takes it: exactly `kty`, `crv`, `x`."""
        return ed25519_public_jwk(self._key.private_key.public_key())

    def private_jwk(self) -> Dict[str, str]:
        """The private key, for the secret store and nowhere else."""
        raw = self._key.private_key.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
        )
        jwk = self.public_jwk()
        jwk["d"] = _b64url(raw)
        return jwk


def device_thumbprint(jwk: Mapping[str, str]) -> str:
    """The RFC 7638 SHA-256 thumbprint of an Ed25519 public JWK."""
    return jwk_thumbprint({"kty": "OKP", "crv": "Ed25519", "x": jwk["x"]})


__all__ = [
    "DEVICE_CODE_ALPHABET",
    "DeviceIdentity",
    "device_fingerprint",
    "device_thumbprint",
    "normalize_user_code",
]
