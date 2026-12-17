import shutil
import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import auth, db_tools, main

REAL_DB_PATH = (Path(__file__).resolve().parent.parent / "shared" / "greenops.db").resolve()
TEST_SECRET = "test-only-api-greenops-hmac-secret-key-min-32-bytes"
VALID_PASSPHRASE = "secure campus energy passphrase"


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_greenops.db"
    shutil.copy2(REAL_DB_PATH, test_db)

    monkeypatch.setattr(db_tools, "DB_PATH", test_db)
    monkeypatch.setattr(main, "ANALYSIS_CACHE", {})
    monkeypatch.setenv(auth.AUTH_SECRET_ENV, TEST_SECRET)

    with TestClient(main.app) as client:
        yield client, test_db


def _register_and_get_token(client: TestClient, user_id: str, full_name: str) -> str:
    res = client.post(
        "/auth/register",
        json={"user_id": user_id, "full_name": full_name, "password": VALID_PASSPHRASE},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["role"] == "Facility Manager"
    return body["access_token"]


def test_api_uses_isolated_db_copy(api_env):
    _, test_db = api_env
    assert db_tools.DB_PATH.resolve() == test_db.resolve()
    assert db_tools.DB_PATH.resolve() != REAL_DB_PATH


def test_startup_fails_without_secret(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(auth.AUTH_SECRET_ENV, raising=False)
    with pytest.raises(RuntimeError):
        with TestClient(main.app):
            pass


def test_health_scenarios_and_timeseries(api_env):
    client, _ = api_env

    res_health = client.get("/health")
    assert res_health.status_code == 200 and res_health.json()["status"] == "ok"

    res_scenarios = client.get("/scenarios")
    assert res_scenarios.status_code == 200 and len(res_scenarios.json()["scenarios"]) == 4

    res_ts = client.get("/buildings/Rat_education_Denise/timeseries")
    assert res_ts.status_code == 200 and len(res_ts.json()["readings"]) > 0


def test_scenario_04_preliminary_schema(api_env):
    client, _ = api_env
    res = client.post("/analyze", json={"scenario_id": "scenario_04"})
    assert res.status_code == 200
    body = res.json()
    assert body["assessment_status"] == "PRELIMINARY"
    assert body["anomaly_type"] is None


def test_register_policy_role_lock_and_duplicate(api_env):
    client, _ = api_env

    # Short password rejected
    assert client.post(
        "/auth/register",
        json={"user_id": "alice", "full_name": "Alice Test", "password": "too short"},
    ).status_code == 422

    # Client-supplied role rejected (backend owns roles)
    assert client.post(
        "/auth/register",
        json={
            "user_id": "alice",
            "full_name": "Alice Test",
            "password": VALID_PASSPHRASE,
            "role": "Admin",
        },
    ).status_code == 422

    token = _register_and_get_token(client, "alice", "Alice Test")
    assert auth.verify_access_token(token)["user_id"] == "alice"

    # Duplicate user_id rejected
    assert client.post(
        "/auth/register",
        json={"user_id": "alice", "full_name": "Alice Dup", "password": VALID_PASSPHRASE},
    ).status_code == 409


def test_login_issues_token_and_rejects_invalid_credentials(api_env):
    client, _ = api_env
    _register_and_get_token(client, "alice", "Alice Test")

    assert client.post(
        "/auth/login",
        json={"user_id": "alice", "password": "wrong passphrase text"},
    ).status_code == 401
    assert client.post(
        "/auth/login",
        json={"user_id": "ghost_user", "password": VALID_PASSPHRASE},
    ).status_code == 401

    res = client.post(
        "/auth/login",
        json={"user_id": "ALICE", "password": VALID_PASSPHRASE},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["user"]["user_id"] == "alice"
    assert auth.verify_access_token(body["access_token"])["user_id"] == "alice"


def test_guest_analyze_skips_db_and_forbids_spoofed_user_id(api_env):
    client, test_db = api_env

    # Spoofed user_id in request body rejected
    assert client.post(
        "/analyze",
        json={"scenario_id": "scenario_01", "user_id": "alice"},
    ).status_code == 422

    # No Authorization header -> Guest mode, no DB write
    res = client.post("/analyze", json={"scenario_id": "scenario_01"})
    assert res.status_code == 200

    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM user_incidents").fetchone()[0]
    conn.close()
    assert count == 0


def test_invalid_and_expired_tokens_return_401_not_guest(api_env):
    client, test_db = api_env
    expired_token, _ = auth.create_access_token(
        "alice",
        now=int(time.time()) - auth.TOKEN_TTL_SECONDS - 60,
    )

    bad_headers = [
        {"Authorization": ""},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer tampered.token"},
        {"Authorization": f"Bearer {expired_token}"},
    ]
    for headers in bad_headers:
        assert client.post("/analyze", json={"scenario_id": "scenario_01"}, headers=headers).status_code == 401
        assert client.get("/users/me/incidents", headers=headers).status_code == 401
        assert client.patch(
            "/users/me/incidents/1",
            json={"status": "FALSE_ALARM"},
            headers=headers,
        ).status_code == 401

    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM user_incidents").fetchone()[0]
    conn.close()
    assert count == 0


def test_protected_endpoints_require_token_and_old_routes_removed(api_env):
    client, _ = api_env

    assert client.get("/users/me/incidents").status_code == 401
    assert client.patch("/users/me/incidents/1", json={"status": "FALSE_ALARM"}).status_code == 401

    # Old IDOR-prone routes no longer exist
    assert client.get("/users/alice/incidents").status_code == 404
    assert client.patch("/users/alice/incidents/1", json={"status": "FALSE_ALARM"}).status_code == 404


def test_idor_isolation_between_users(api_env):
    client, test_db = api_env
    alice_token = _register_and_get_token(client, "alice", "Alice Owner")
    bob_token = _register_and_get_token(client, "bob", "Bob Other")

    alice_headers = {"Authorization": f"Bearer {alice_token}"}
    bob_headers = {"Authorization": f"Bearer {bob_token}"}

    assert client.post("/analyze", json={"scenario_id": "scenario_01"}, headers=alice_headers).status_code == 200
    assert client.post("/analyze", json={"scenario_id": "scenario_02"}, headers=bob_headers).status_code == 200

    alice_incidents = client.get("/users/me/incidents", headers=alice_headers).json()["incidents"]
    bob_incidents = client.get("/users/me/incidents", headers=bob_headers).json()["incidents"]

    assert len(alice_incidents) == 1 and alice_incidents[0]["scenario_id"] == "scenario_01"
    assert len(bob_incidents) == 1 and bob_incidents[0]["scenario_id"] == "scenario_02"
    alice_inc_id = alice_incidents[0]["incident_id"]

    # Bob cannot modify Alice's incident (404)
    assert client.patch(
        f"/users/me/incidents/{alice_inc_id}",
        json={"status": "FALSE_ALARM"},
        headers=bob_headers,
    ).status_code == 404

    conn = sqlite3.connect(test_db)
    still_open = conn.execute(
        "SELECT status FROM user_incidents WHERE incident_id = ?", (alice_inc_id,)
    ).fetchone()[0]
    conn.close()
    assert still_open == "OPEN"

    # Alice cannot send user_id in PATCH body (422)
    assert client.patch(
        f"/users/me/incidents/{alice_inc_id}",
        json={"user_id": "bob", "status": "CONFIRMED_WASTE"},
        headers=alice_headers,
    ).status_code == 422

    # Alice can update her own incident
    res_ok = client.patch(
        f"/users/me/incidents/{alice_inc_id}",
        json={"status": "CONFIRMED_WASTE"},
        headers=alice_headers,
    )
    assert res_ok.status_code == 200 and res_ok.json()["status"] == "CONFIRMED_WASTE"


def test_analyze_ml_data_cache_and_invalid_payloads(api_env):
    client, _ = api_env
    sample_ml = {
        "building_id": "Rat_education_Denise",
        "site_id": "Rat",
        "sub_primaryspaceusage": "College Laboratory",
        "sqm": 4500.0,
        "timestamp": "2017-07-15 02:00:00",
        "actual_kwh": 450.0,
        "expected_kwh": 280.0,
        "excess_kwh": 170.0,
        "deviation_percentage": 60.7,
        "severity": "High",
    }

    r1 = client.post("/analyze", json={"ml_data": sample_ml})
    assert r1.status_code == 200 and r1.json()["from_cache"] is False

    r2 = client.post("/analyze", json={"ml_data": sample_ml})
    assert r2.status_code == 200 and r2.json()["from_cache"] is True

    assert client.post("/analyze", json={"scenario_id": "scenario_01", "ml_data": sample_ml}).status_code == 400
    assert client.post("/analyze", json={}).status_code == 400


def test_cors_restricts_origins_and_disables_credentials(api_env):
    client, _ = api_env

    allowed = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert allowed.headers.get("access-control-allow-credentials") != "true"

    blocked = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in blocked.headers