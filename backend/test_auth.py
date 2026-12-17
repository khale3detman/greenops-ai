import json
import sqlite3
from pathlib import Path

import pytest

from backend import auth, db_tools

TEST_SECRET = "test-only-greenops-hmac-secret-key-minimum-32-bytes"
VALID_PASSPHRASE = "campus energy savings test"  # 26 chars, no forced symbols/uppercase


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    test_db = tmp_path / "test_greenops.db"
    monkeypatch.setattr(db_tools, "DB_PATH", test_db)
    monkeypatch.setenv(auth.AUTH_SECRET_ENV, TEST_SECRET)
    return test_db


def test_missing_or_short_secret_fails_closed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(auth.AUTH_SECRET_ENV, raising=False)
    with pytest.raises(RuntimeError):
        auth.create_access_token("alice")

    monkeypatch.setenv(auth.AUTH_SECRET_ENV, "too-short")
    with pytest.raises(RuntimeError):
        auth.create_access_token("alice")


def test_token_roundtrip_and_claims(isolated_env: Path):
    fixed_now = 1_765_000_000
    token, expires_at = auth.create_access_token("Alice_01", now=fixed_now)
    assert expires_at == fixed_now + auth.TOKEN_TTL_SECONDS
    assert "alice_01" not in token  # payload is base64url encoded JSON, not plain text

    claims = auth.verify_access_token(token, now=fixed_now + 60)
    assert claims["user_id"] == "alice_01"
    assert claims["iat"] == fixed_now
    assert claims["exp"] == expires_at
    assert claims["typ"] == "access"
    assert claims["ver"] == 1


def test_tampered_payload_or_signature_rejected(isolated_env: Path):
    fixed_now = 1_765_000_000
    token, _ = auth.create_access_token("alice", now=fixed_now)
    payload_seg, sig_seg = token.split(".")

    # Tamper payload to impersonate another user
    forged_payload = auth._b64url_encode(
        json.dumps(
            {
                "user_id": "bob",
                "iat": fixed_now,
                "exp": fixed_now + auth.TOKEN_TTL_SECONDS,
                "typ": "access",
                "ver": 1,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )
    with pytest.raises(auth.TokenValidationError):
        auth.verify_access_token(f"{forged_payload}.{sig_seg}", now=fixed_now)

    # Tamper signature
    replacement = "A" if sig_seg[-1] != "A" else "B"
    tampered_sig = sig_seg[:-1] + replacement
    with pytest.raises(auth.TokenValidationError):
        auth.verify_access_token(f"{payload_seg}.{tampered_sig}", now=fixed_now)


def test_expired_and_future_token_rejected(isolated_env: Path):
    fixed_now = 1_765_000_000
    token, expires_at = auth.create_access_token("alice", now=fixed_now)

    # At exact expiration or later -> rejected
    with pytest.raises(auth.TokenValidationError):
        auth.verify_access_token(token, now=expires_at)
    with pytest.raises(auth.TokenValidationError):
        auth.verify_access_token(token, now=expires_at + 10)

    # Issued too far in the future -> rejected
    with pytest.raises(auth.TokenValidationError):
        auth.verify_access_token(token, now=fixed_now - 120)


def test_malformed_and_invalid_claims_rejected(isolated_env: Path):
    fixed_now = 1_765_000_000
    secret = auth.get_auth_secret()

    for bad_token in ["", "onlyonepart", "a.b.c", "bad!char.sig"]:
        with pytest.raises(auth.TokenValidationError):
            auth.verify_access_token(bad_token, now=fixed_now)

    invalid_payloads = [
        {"user_id": "alice", "iat": fixed_now, "exp": fixed_now + 60, "typ": "refresh", "ver": 1},
        {"user_id": "alice", "iat": fixed_now, "exp": fixed_now + 60, "typ": "access", "ver": True},
        {"user_id": "alice", "iat": fixed_now, "exp": fixed_now + 60, "typ": "access", "ver": 2},
        {"user_id": "guest", "iat": fixed_now, "exp": fixed_now + 60, "typ": "access", "ver": 1},
        {"user_id": "Alice", "iat": fixed_now, "exp": fixed_now + 60, "typ": "access", "ver": 1},
        {"user_id": "alice", "iat": fixed_now, "exp": fixed_now, "typ": "access", "ver": 1},
        {"user_id": "alice", "iat": fixed_now, "exp": fixed_now + auth.TOKEN_TTL_SECONDS + 10, "typ": "access", "ver": 1},
    ]
    for payload in invalid_payloads:
        seg = auth._b64url_encode(json.dumps(payload).encode("utf-8"))
        sig = auth._sign(seg, secret)
        with pytest.raises(auth.TokenValidationError):
            auth.verify_access_token(f"{seg}.{sig}", now=fixed_now)


def test_password_policy_and_600k_hash_and_backend_role(isolated_env: Path):
    db_tools.init_auth_and_history_tables()

    assert "error" in db_tools.register_user("user1", "User One", "a" * 14)
    assert "error" in db_tools.register_user("user1", "User One", "a" * 129)

    simple_15 = "a" * 15  # lowercase only, no forced complexity rules
    r1 = db_tools.register_user("user1", "User One", simple_15)
    r2 = db_tools.register_user("user2", "User Two", simple_15)
    assert r1["role"] == "Facility Manager"
    assert r2["role"] == "Facility Manager"

    conn = sqlite3.connect(isolated_env)
    conn.row_factory = sqlite3.Row
    rows = {r["user_id"]: r for r in conn.execute("SELECT * FROM users").fetchall()}
    conn.close()

    assert rows["user1"]["hash_iterations"] == 600_000
    assert rows["user1"]["password_hash"] != simple_15
    assert rows["user1"]["salt"] != rows["user2"]["salt"]
    assert rows["user1"]["password_hash"] != rows["user2"]["password_hash"]


def test_no_default_hardcoded_accounts(isolated_env: Path):
    db_tools.init_auth_and_history_tables()
    conn = sqlite3.connect(isolated_env)
    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    assert count == 0


def test_authenticate_and_duplicate_and_reserved_ids(isolated_env: Path):
    db_tools.init_auth_and_history_tables()

    assert "error" in db_tools.register_user("guest", "Guest User", VALID_PASSPHRASE)
    assert "error" in db_tools.register_user("demo", "Demo User", VALID_PASSPHRASE)
    assert "error" in db_tools.register_user("bad id!", "Bad User", VALID_PASSPHRASE)

    created = db_tools.register_user("mgr_01", "Manager One", VALID_PASSPHRASE)
    assert created["user_id"] == "mgr_01"
    assert "error" in db_tools.register_user("mgr_01", "Duplicate", VALID_PASSPHRASE)

    assert db_tools.authenticate_user("mgr_01", "wrong passphrase value") is None
    assert db_tools.authenticate_user("unknown", VALID_PASSPHRASE) is None
    ok = db_tools.authenticate_user("MGR_01", VALID_PASSPHRASE)
    assert ok is not None and ok["user_id"] == "mgr_01" and ok["is_guest"] is False


def test_legacy_100k_migration_and_rehash_on_login(isolated_env: Path):
    # Create legacy schema without hash_iterations column
    conn = sqlite3.connect(isolated_env)
    conn.execute(
        """
        CREATE TABLE users (
            user_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT DEFAULT 'Facility Manager',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    old_hash, old_salt, _ = db_tools._hash_password(VALID_PASSPHRASE, iterations=100_000)
    conn.execute(
        "INSERT INTO users (user_id, full_name, password_hash, salt, role) VALUES (?, ?, ?, ?, ?)",
        ("legacy_mgr", "Legacy Manager", old_hash, old_salt, "Facility Manager"),
    )
    conn.commit()
    conn.close()

    # Run migration
    db_tools.init_auth_and_history_tables()

    conn = sqlite3.connect(isolated_env)
    conn.row_factory = sqlite3.Row
    before = conn.execute("SELECT * FROM users WHERE user_id = 'legacy_mgr'").fetchone()
    conn.close()
    assert before["hash_iterations"] == 100_000

    # Failed login must not alter legacy row
    assert db_tools.authenticate_user("legacy_mgr", "incorrect password here") is None
    conn = sqlite3.connect(isolated_env)
    conn.row_factory = sqlite3.Row
    still_old = conn.execute("SELECT * FROM users WHERE user_id = 'legacy_mgr'").fetchone()
    conn.close()
    assert still_old["hash_iterations"] == 100_000

    # Successful login upgrades hash to 600,000 iterations with a new salt
    logged_in = db_tools.authenticate_user("legacy_mgr", VALID_PASSPHRASE)
    assert logged_in is not None and logged_in["user_id"] == "legacy_mgr"

    conn = sqlite3.connect(isolated_env)
    conn.row_factory = sqlite3.Row
    after = conn.execute("SELECT * FROM users WHERE user_id = 'legacy_mgr'").fetchone()
    conn.close()
    assert after["hash_iterations"] == 600_000
    assert after["salt"] != old_salt
    assert after["password_hash"] != old_hash

    # Re-login with upgraded hash works
    assert db_tools.authenticate_user("legacy_mgr", VALID_PASSPHRASE) is not None


def test_test_db_is_isolated_from_real_db(isolated_env: Path):
    real_db = (Path(__file__).resolve().parent.parent / "shared" / "greenops.db").resolve()
    assert db_tools.DB_PATH.resolve() != real_db
    assert db_tools.DB_PATH.resolve() == isolated_env.resolve()