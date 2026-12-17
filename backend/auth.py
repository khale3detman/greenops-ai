import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

AUTH_SECRET_ENV = "GREENOPS_AUTH_SECRET"
MIN_SECRET_LENGTH = 32
TOKEN_TTL_SECONDS = 8 * 60 * 60  # 8 hours
CLOCK_SKEW_SECONDS = 30
TOKEN_TYPE = "access"
TOKEN_VERSION = 1

USER_ID_PATTERN = re.compile(r"^[a-z0-9_.-]{3,40}$")
RESERVED_USER_IDS = frozenset({"guest", "demo"})
_B64URL_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class TokenValidationError(ValueError):
    """يُرفع عند وجود Token تالف أو مزيف أو منتهي الصلاحية."""


def get_auth_secret() -> bytes:
    """قراءة المفتاح السري من متغيرات البيئة فقط بدون أي قيمة افتراضية."""
    secret = os.environ.get(AUTH_SECRET_ENV, "")
    secret_bytes = secret.encode("utf-8")
    if len(secret_bytes) < MIN_SECRET_LENGTH:
        raise RuntimeError(
            f"{AUTH_SECRET_ENV} must be set to a random secret of at least {MIN_SECRET_LENGTH} bytes."
        )
    return secret_bytes


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    if not _B64URL_PATTERN.fullmatch(segment) or len(segment) % 4 == 1:
        raise TokenValidationError("Invalid base64url segment")
    padded = segment + ("=" * (-len(segment) % 4))
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError) as exc:
        raise TokenValidationError("Malformed base64url encoding") from exc


def _sign(payload_segment: str, secret: bytes) -> str:
    digest = hmac.new(
        secret,
        payload_segment.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return _b64url_encode(digest)


def create_access_token(user_id: str, now: Optional[int] = None) -> Tuple[str, int]:
    """إصدار Token موقّع بـ HMAC-SHA256 وصالح لمدة 8 ساعات."""
    if not isinstance(user_id, str):
        raise ValueError("user_id must be a string")
    clean_id = user_id.strip().lower()
    if clean_id in RESERVED_USER_IDS or not USER_ID_PATTERN.fullmatch(clean_id):
        raise ValueError("Invalid user_id for token generation")

    secret = get_auth_secret()
    issued_at = int(time.time()) if now is None else int(now)
    expires_at = issued_at + TOKEN_TTL_SECONDS

    payload = {
        "user_id": clean_id,
        "iat": issued_at,
        "exp": expires_at,
        "typ": TOKEN_TYPE,
        "ver": TOKEN_VERSION,
    }
    raw_payload = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_segment = _b64url_encode(raw_payload)
    sig_segment = _sign(payload_segment, secret)
    return f"{payload_segment}.{sig_segment}", expires_at


def verify_access_token(token: str, now: Optional[int] = None) -> Dict[str, Any]:
    """التحقق من التوقيع ووقت الإصدار والانتهاء والنوع والإصدار والـ user_id."""
    secret = get_auth_secret()
    if not isinstance(token, str) or not token:
        raise TokenValidationError("Missing token")

    parts = token.split(".")
    if len(parts) != 2:
        raise TokenValidationError("Malformed token format")

    payload_segment, sig_segment = parts
    if not _B64URL_PATTERN.fullmatch(payload_segment) or not _B64URL_PATTERN.fullmatch(sig_segment):
        raise TokenValidationError("Invalid characters in token")

    expected_sig = _sign(payload_segment, secret)
    if not hmac.compare_digest(sig_segment, expected_sig):
        raise TokenValidationError("Invalid token signature")

    raw_payload = _b64url_decode(payload_segment)
    try:
        payload = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TokenValidationError("Invalid token payload JSON") from exc

    if not isinstance(payload, dict):
        raise TokenValidationError("Token payload must be an object")

    if payload.get("typ") != TOKEN_TYPE:
        raise TokenValidationError("Invalid token type")

    ver = payload.get("ver")
    if type(ver) is not int or ver != TOKEN_VERSION:
        raise TokenValidationError("Unsupported token version")

    uid = payload.get("user_id")
    if (
        not isinstance(uid, str)
        or uid != uid.strip().lower()
        or uid in RESERVED_USER_IDS
        or not USER_ID_PATTERN.fullmatch(uid)
    ):
        raise TokenValidationError("Invalid user_id claim")

    iat = payload.get("iat")
    exp = payload.get("exp")
    if type(iat) is not int or type(exp) is not int:
        raise TokenValidationError("Invalid timestamp claims")

    current = int(time.time()) if now is None else int(now)
    if exp <= iat or (exp - iat) > TOKEN_TTL_SECONDS:
        raise TokenValidationError("Invalid token lifetime")
    if iat > current + CLOCK_SKEW_SECONDS:
        raise TokenValidationError("Token issued in the future")
    if exp <= current:
        raise TokenValidationError("Token has expired")

    return payload