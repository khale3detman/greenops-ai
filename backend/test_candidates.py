import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import auth, db_tools, main

REAL_DB_PATH = (Path(__file__).resolve().parent.parent / "shared" / "greenops.db").resolve()
TEST_SECRET = "test-only-candidates-greenops-hmac-secret-32-bytes"


@pytest.fixture
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_candidates.db"
    shutil.copy2(REAL_DB_PATH, test_db)
    monkeypatch.setattr(db_tools, "DB_PATH", test_db)
    monkeypatch.setenv(auth.AUTH_SECRET_ENV, TEST_SECRET)
    with TestClient(main.app) as client:
        yield client, test_db


def test_candidates_real_db_theo_diverse_and_scored(api_env):
    client, _ = api_env
    res = client.get("/buildings/Rat_education_Theo/candidate-readings?limit=10")
    assert res.status_code == 200
    body = res.json()

    assert body["building_id"] == "Rat_education_Theo"
    assert body["site_id"] == "Rat"
    assert body["total_readings"] == 17541
    assert body["total_above_expected"] == 8245
    assert body["total_qualified"] >= 10
    assert body["selection_rules"]["min_gap_hours"] == 24

    cands = body["candidates"]
    assert len(cands) == 10
    assert [c["rank"] for c in cands] == list(range(1, 11))

    scores = [c["score"] for c in cands]
    assert scores == sorted(scores, reverse=True)

    dts = [datetime.fromisoformat(c["timestamp"]) for c in cands]
    for i in range(len(dts)):
        c = cands[i]
        assert c["actual_kwh"] > c["expected_kwh"]
        assert c["excess_kwh"] >= 10.0
        assert c["deviation_percentage"] >= 15.0
        assert isinstance(c["has_weather"], bool)
        assert isinstance(c["peer_count"], int) and c["peer_count"] >= 0
        for j in range(i + 1, len(dts)):
            assert abs((dts[i] - dts[j]).total_seconds()) >= 24 * 3600


def test_candidates_smaller_building_lee_works(api_env):
    client, _ = api_env
    res = client.get("/buildings/Rat_education_Lee/candidate-readings?limit=10")
    assert res.status_code == 200
    body = res.json()
    cands = body["candidates"]
    assert len(cands) == 10

    dts = [datetime.fromisoformat(c["timestamp"]) for c in cands]
    for i in range(len(dts)):
        assert cands[i]["excess_kwh"] >= 10.0
        assert cands[i]["deviation_percentage"] >= 15.0
        for j in range(i + 1, len(dts)):
            assert abs((dts[i] - dts[j]).total_seconds()) >= 24 * 3600


def test_candidates_min_gap_zero_allows_consecutive_hours(api_env):
    client, _ = api_env
    res = client.get("/buildings/Rat_education_Theo/candidate-readings?limit=10&min_gap_hours=0")
    assert res.status_code == 200
    cands = res.json()["candidates"]
    assert len(cands) == 10

    dts = [datetime.fromisoformat(c["timestamp"]) for c in cands]
    min_pair_gap_hours = min(
        abs((dts[i] - dts[j]).total_seconds()) / 3600
        for i in range(len(dts))
        for j in range(i + 1, len(dts))
    )
    assert min_pair_gap_hours < 24


def test_candidates_tiny_building_returns_empty_not_noise(api_env):
    client, _ = api_env
    res = client.get("/buildings/Rat_education_Eileen/candidate-readings")
    assert res.status_code == 200
    body = res.json()
    assert body["building_id"] == "Rat_education_Eileen"
    assert body["total_readings"] == 1
    assert body["candidates"] == []


def test_candidates_unknown_building_returns_404(api_env):
    client, _ = api_env
    assert client.get("/buildings/No_Such_Building/candidate-readings").status_code == 404


def test_candidates_query_param_validation(api_env):
    client, _ = api_env
    base = "/buildings/Rat_education_Theo/candidate-readings"
    for qs in (
        "limit=0",
        "limit=51",
        "min_dev_pct=-1",
        "min_excess_kwh=-5",
        "min_gap_hours=-1",
        "min_gap_hours=200",
    ):
        assert client.get(f"{base}?{qs}").status_code == 422


def test_candidates_edge_cases_missing_weather_zero_expected_midnight_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    edge_db = tmp_path / "edge.db"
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
        """
        CREATE TABLE weather_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            site_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            air_temperature REAL NOT NULL
        )
        """
    )
    # Test_B intentionally has NO buildings_meta row, zero expected row, below-expected row,
    # and two spike rows 2 hours apart across midnight (23:00 -> 01:00).
    conn.executemany(
        "INSERT INTO meter_readings (building_id, timestamp, actual_kwh, expected_kwh) VALUES (?, ?, ?, ?)",
        [
            ("Test_B", "2016-09-08 23:00:00", 200.0, 100.0),
            ("Test_B", "2016-09-09 01:00:00", 220.0, 100.0),
            ("Test_B", "2016-09-11 05:00:00", 150.0, 0.0),
            ("Test_B", "2016-09-12 05:00:00", 90.0, 100.0),
        ],
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(db_tools, "DB_PATH", edge_db)
    result = db_tools.get_candidate_readings("Test_B", limit=10, min_dev_pct=15.0, min_excess_kwh=10.0, min_gap_hours=24)
    assert result is not None
    assert result["site_id"] is None
    assert result["total_readings"] == 4
    assert result["total_above_expected"] == 2
    assert result["total_qualified"] == 2
    assert len(result["candidates"]) == 1

    top = result["candidates"][0]
    assert top["timestamp"] == "2016-09-09 01:00:00"
    assert top["score"] == 100.0
    assert top["has_weather"] is False
    assert top["air_temperature"] is None
    assert top["peer_count"] == 0


def test_candidates_does_not_touch_real_db(api_env):
    assert db_tools.DB_PATH.resolve() != REAL_DB_PATH
