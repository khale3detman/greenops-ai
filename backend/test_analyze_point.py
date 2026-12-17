import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_system import workflow
from backend import auth, db_tools, main
from ml_pipeline import config as ml_config
from shared.schemas import (
    ActionRecommendation,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
)

REAL_DB_PATH = (Path(__file__).resolve().parent.parent / "shared" / "greenops.db").resolve()
TEST_SECRET = "test-only-analyze-point-greenops-hmac-secret-32b"
VALID_PASSPHRASE = "secure campus point analysis pass"


def _make_fake_response(ml_data: MLAnomalyOutput) -> GreenOpsAnalysisResponse:
    return GreenOpsAnalysisResponse(
        scenario_id="point_analysis",
        from_cache=False,
        assessment_status="CONFIRMED",
        anomaly_type="TRUE_OPERATIONAL_OUTLIER",
        ml_detection=ml_data,
        investigation_steps=[
            InvestigationStep(
                step_number=1,
                step_name="Anomaly Evaluated",
                tool_used="ml_anomaly_detector",
                summary_en=f"Recorded {ml_data.actual_kwh} kWh vs {ml_data.expected_kwh} kWh.",
                summary_ar=f"استهلاك {ml_data.actual_kwh} مقابل {ml_data.expected_kwh}.",
            )
        ],
        peer_benchmark=PeerBenchmarkResult(
            site_id=ml_data.site_id,
            building_type=ml_data.sub_primaryspaceusage,
            compared_buildings_count=2,
            target_deviation_pct=ml_data.deviation_percentage,
            peers_avg_deviation_pct=5.0,
            evidence_strength="HIGH",
            summary_en="Mocked peer comparison.",
            summary_ar="مقارنة تجريبية.",
        ),
        evidence=EvidenceReport(
            confirmed_findings_en=["Mocked verified finding."],
            confirmed_findings_ar=["نتيجة موثقة تجريبية."],
            possible_explanations_en=["Mocked possible cause."],
            possible_explanations_ar=["سبب محتمل تجريبي."],
        ),
        executive_summary_en="Mocked confirmed operational outlier.",
        executive_summary_ar="ملخص تجريبي لشذوذ تشغيلي.",
        recommendations=[
            ActionRecommendation(
                priority=1,
                action_en="Inspect HVAC schedule.",
                action_ar="فحص جدول التكييف.",
                expected_impact_en="Reduce excess load.",
                expected_impact_ar="تقليل الحمل الزائد.",
            )
        ],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=ml_data.excess_kwh,
            potential_energy_savings_kwh=round(ml_data.excess_kwh * 0.2, 2),
            potential_cost_savings=round(ml_data.excess_kwh * 0.2 * 0.15, 2),
            potential_co2_reduction_kg=round(ml_data.excess_kwh * 0.2 * 0.42, 2),
        ),
    )


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_analyze_point.db"
    shutil.copy2(REAL_DB_PATH, test_db)
    monkeypatch.setattr(db_tools, "DB_PATH", test_db)
    monkeypatch.setenv(auth.AUTH_SECRET_ENV, TEST_SECRET)
    monkeypatch.setattr(main, "ANALYSIS_CACHE", {})

    calls = []

    def fake_pipeline(ml_data: MLAnomalyOutput):
        calls.append(ml_data.model_dump())
        return _make_fake_response(ml_data)

    monkeypatch.setattr(workflow, "run_greenops_pipeline", fake_pipeline)
    with TestClient(main.app) as client:
        yield client, test_db, calls


def _register_and_get_token(client: TestClient, user_id: str, full_name: str) -> str:
    res = client.post(
        "/auth/register",
        json={"user_id": user_id, "full_name": full_name, "password": VALID_PASSPHRASE},
    )
    assert res.status_code == 200
    return res.json()["access_token"]


def test_candidates_severity_matches_team_thresholds(api_env):
    client, _, _ = api_env
    assert db_tools.SEV_HIGH_PCT == ml_config.SEV_HIGH_PCT
    assert db_tools.SEV_MEDIUM_PCT == ml_config.SEV_MEDIUM_PCT
    assert db_tools.compute_severity(50.0) == "High"
    assert db_tools.compute_severity(49.99) == "Medium"
    assert db_tools.compute_severity(30.0) == "Medium"
    assert db_tools.compute_severity(29.99) == "Low"

    res = client.get("/buildings/Rat_education_Lee/candidate-readings?limit=10")
    assert res.status_code == 200
    cands = res.json()["candidates"]
    assert len(cands) == 10
    for c in cands:
        assert c["severity"] == db_tools.compute_severity(c["deviation_percentage"])


def test_analyze_point_guest_does_not_persist(api_env):
    client, test_db, calls = api_env
    res = client.post(
        "/analyze-point",
        json={"building_id": "Rat_education_Theo", "timestamp": "2016-09-08 12:00:00"},
    )
    assert res.status_code == 200
    body = res.json()
    ml = body["ml_detection"]
    assert body["from_cache"] is False
    assert ml["building_id"] == "Rat_education_Theo"
    assert ml["site_id"] == "Rat"
    assert ml["timestamp"] == "2016-09-08 12:00:00"
    assert ml["actual_kwh"] > ml["expected_kwh"]
    assert ml["excess_kwh"] == round(ml["actual_kwh"] - ml["expected_kwh"], 2)
    assert ml["severity"] == "High"
    assert len(calls) == 1

    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM user_incidents").fetchone()[0]
    conn.close()
    assert count == 0


def test_analyze_point_dedup_and_preserves_review(api_env):
    client, _, calls = api_env
    token = _register_and_get_token(client, "alice", "Alice Owner")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"building_id": "Rat_education_Theo", "timestamp": "2016-09-08 12:00:00"}

    r1 = client.post("/analyze-point", json=payload, headers=headers)
    assert r1.status_code == 200 and r1.json()["from_cache"] is False
    assert len(calls) == 1

    incidents = client.get("/users/me/incidents", headers=headers).json()["incidents"]
    assert len(incidents) == 1
    inc_id = incidents[0]["incident_id"]
    assert incidents[0]["source_id"] == db_tools.BDG2_SOURCE_ID
    assert incidents[0]["status"] == "OPEN"

    assert client.patch(
        f"/users/me/incidents/{inc_id}",
        json={"status": "FALSE_ALARM"},
        headers=headers,
    ).status_code == 200

    # Cache hit: preserves review state and skips LLM
    r2 = client.post("/analyze-point", json=payload, headers=headers)
    assert r2.status_code == 200 and r2.json()["from_cache"] is True
    assert len(calls) == 1

    # Forced fresh run: still single row, still FALSE_ALARM
    r3 = client.post("/analyze-point", json={**payload, "use_cache": False}, headers=headers)
    assert r3.status_code == 200 and r3.json()["from_cache"] is False
    assert len(calls) == 2

    incidents_after = client.get("/users/me/incidents", headers=headers).json()["incidents"]
    assert len(incidents_after) == 1
    assert incidents_after[0]["status"] == "FALSE_ALARM"
    assert incidents_after[0]["reviewed_by"] == "alice"
    assert incidents_after[0]["reviewed_at"] is not None


def test_analyze_point_shares_bdg2_identity_with_scenario(api_env):
    client, _, _ = api_env
    token = _register_and_get_token(client, "alice", "Alice Owner")
    headers = {"Authorization": f"Bearer {token}"}

    sc_res = client.post("/analyze", json={"scenario_id": "scenario_01"}, headers=headers)
    assert sc_res.status_code == 200
    sc_ml = sc_res.json()["ml_detection"]

    pt_res = client.post(
        "/analyze-point",
        json={"building_id": sc_ml["building_id"], "timestamp": sc_ml["timestamp"]},
        headers=headers,
    )
    assert pt_res.status_code == 200

    incidents = client.get("/users/me/incidents", headers=headers).json()["incidents"]
    assert len(incidents) == 1
    assert incidents[0]["source_id"] == db_tools.BDG2_SOURCE_ID


def test_analyze_point_two_users_isolated_and_invalid_token_401(api_env):
    client, _, calls = api_env
    alice_headers = {"Authorization": f"Bearer {_register_and_get_token(client, 'alice', 'Alice Owner')}"}
    bob_headers = {"Authorization": f"Bearer {_register_and_get_token(client, 'bob', 'Bob Other')}"}
    payload = {"building_id": "Rat_education_Kathryn", "timestamp": "2016-09-08 12:00:00"}

    assert client.post(
        "/analyze-point",
        json=payload,
        headers={"Authorization": "Bearer invalid.token.value"},
    ).status_code == 401
    assert len(calls) == 0

    assert client.post("/analyze-point", json=payload, headers=alice_headers).status_code == 200
    assert client.post("/analyze-point", json=payload, headers=bob_headers).status_code == 200

    alice_inc = client.get("/users/me/incidents", headers=alice_headers).json()["incidents"]
    bob_inc = client.get("/users/me/incidents", headers=bob_headers).json()["incidents"]
    assert len(alice_inc) == 1 and len(bob_inc) == 1
    assert alice_inc[0]["incident_id"] != bob_inc[0]["incident_id"]


def test_analyze_point_normal_reading_returns_422(api_env):
    client, test_db, calls = api_env
    res = client.post(
        "/analyze-point",
        json={"building_id": "Rat_education_Theo", "timestamp": "2016-01-01 04:00:00"},
    )
    assert res.status_code == 422
    assert "not an anomaly" in res.json()["detail"].lower()
    assert len(calls) == 0

    conn = sqlite3.connect(test_db)
    count = conn.execute("SELECT COUNT(*) FROM user_incidents").fetchone()[0]
    conn.close()
    assert count == 0


def test_analyze_point_not_found_and_forbids_spoofed_fields(api_env):
    client, _, calls = api_env
    assert client.post(
        "/analyze-point",
        json={"building_id": "No_Such_Building", "timestamp": "2016-09-08 12:00:00"},
    ).status_code == 404
    assert client.post(
        "/analyze-point",
        json={"building_id": "Rat_education_Theo", "timestamp": "1999-01-01 00:00:00"},
    ).status_code == 404

    for extra_key, extra_val in (
        ("actual_kwh", 9999.0),
        ("expected_kwh", 10.0),
        ("severity", "Low"),
        ("source_id", "custom"),
        ("user_id", "admin"),
    ):
        assert client.post(
            "/analyze-point",
            json={
                "building_id": "Rat_education_Theo",
                "timestamp": "2016-09-08 12:00:00",
                extra_key: extra_val,
            },
        ).status_code == 422
    assert len(calls) == 0


def test_analyze_point_edge_db_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    edge_db = tmp_path / "edge_point.db"
    conn = sqlite3.connect(edge_db)
    conn.execute(
        """
        CREATE TABLE buildings_meta (
            building_id TEXT PRIMARY KEY,
            site_id TEXT NOT NULL,
            industry TEXT NOT NULL,
            sub_primaryspaceusage TEXT NOT NULL,
            sqm REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE meter_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            building_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            actual_kwh REAL NOT NULL,
            expected_kwh REAL NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO buildings_meta VALUES ('ZeroExp_B', 'Rat', 'Education', 'College Laboratory', 1000.0)"
    )
    conn.execute(
        "INSERT INTO buildings_meta VALUES ('Equal_B', 'Rat', 'Education', 'College Laboratory', 1000.0)"
    )
    conn.executemany(
        "INSERT INTO meter_readings (building_id, timestamp, actual_kwh, expected_kwh) VALUES (?, ?, ?, ?)",
        [
            ("ZeroExp_B", "2016-09-08 12:00:00", 120.0, 0.0),
            ("Equal_B", "2016-09-08 12:00:00", 100.0, 100.0),
            ("NoMeta_B", "2016-09-08 12:00:00", 200.0, 100.0),
        ],
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(db_tools, "DB_PATH", edge_db)
    monkeypatch.setenv(auth.AUTH_SECRET_ENV, TEST_SECRET)
    monkeypatch.setattr(main, "ANALYSIS_CACHE", {})
    with TestClient(main.app) as client:
        assert client.post(
            "/analyze-point",
            json={"building_id": "ZeroExp_B", "timestamp": "2016-09-08 12:00:00"},
        ).status_code == 422
        assert client.post(
            "/analyze-point",
            json={"building_id": "Equal_B", "timestamp": "2016-09-08 12:00:00"},
        ).status_code == 422
        assert client.post(
            "/analyze-point",
            json={"building_id": "NoMeta_B", "timestamp": "2016-09-08 12:00:00"},
        ).status_code == 404


def test_analyze_point_fallback_when_pipeline_fails(api_env, monkeypatch: pytest.MonkeyPatch):
    client, _, _ = api_env
    token = _register_and_get_token(client, "alice", "Alice Owner")
    headers = {"Authorization": f"Bearer {token}"}

    def boom(_ml):
        raise RuntimeError("LLM offline")

    monkeypatch.setattr(workflow, "run_greenops_pipeline", boom)

    res = client.post(
        "/analyze-point",
        json={"building_id": "Rat_education_Theo", "timestamp": "2016-09-08 12:00:00"},
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert body["from_cache"] is False
    assert body["ml_detection"]["building_id"] == "Rat_education_Theo"

    incidents = client.get("/users/me/incidents", headers=headers).json()["incidents"]
    assert len(incidents) == 1
    assert incidents[0]["source_id"] == db_tools.BDG2_SOURCE_ID


def test_analyze_point_uses_isolated_db(api_env):
    assert db_tools.DB_PATH.resolve() != REAL_DB_PATH
