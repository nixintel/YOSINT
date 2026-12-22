"""Encrypt small secrets (camera passwords, tokens, headers) before they are stored in the database.

They are encrypted, not hashed, because they have to be read back to log in to the camera. The key is
derived with HKDF from YOSINT_FIELD_KEY, or from DJANGO_SECRET_KEY when that is not set. Changing the key
makes every stored secret unreadable: decrypt() then raises SecretError and the user has to enter it again.
"""

from __future__ import annotations

import base64
import json

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from django.conf import settings


class SecretError(Exception):
    pass


def _fernet() -> Fernet:
    material = (getattr(settings, "YOSINT_FIELD_KEY", "") or settings.SECRET_KEY).encode()
    raw = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"yosint-field-key-v1", info=b"stored-secrets").derive(material)
    return Fernet(base64.urlsafe_b64encode(raw))


def encrypt(data: dict) -> str:
    """{} -> "" so an empty secret takes no space and needs no key."""
    data = {k: v for k, v in (data or {}).items() if v}
    if not data:
        return ""
    return _fernet().encrypt(json.dumps(data).encode()).decode()


def decrypt(token: str) -> dict:
    if not token:
        return {}
    try:
        return json.loads(_fernet().decrypt(token.encode()))
    except (InvalidToken, ValueError):
        raise SecretError("The saved password or token can't be decrypted (the server's encryption key changed). "
                          "Enter it again.")
