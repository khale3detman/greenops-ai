import json
import sqlite3
from pathlib import Path

import pytest

from backend import db_tools

REAL_DB_PATH = (Path(__file__).resolve().parent.parent / "shared" / "greenops.db").resolve()
VALID_PASSPHRASE = "secure campus incident passphrase"


def _make_response(
    building_id: str = "Rat_education_Denise",
    timestamp: str = "2017-07-15 02:00:00",
    actual_kwh: float = 450.0,
    expected_kwh: float = 280.0,
    scenario_id: str = "scenario_01",
    summary_en: str = "Initial summary",
) -> dict:
    excess = round(actual_kwh - expected_kwh, 2)
    dev = round((excess / expected_kwh) * 100, 2)
    return {
        "scenario_id": scenario_id,
        "ml_detection": {
            "building_id": building_id,
            "site_id": "Rat",
            "sub_primaryspaceusage": "College Laboratory",
            "sqm": 4500.0,
            "timestamp": timestamp,
            "actual_kwh": actual_kwh,
            "expected_kwh": expected_kwh,
            "excess_kwh": excess,
            "deviation_percentage": dev,
            "severity": "High",
        },
        "assessment_status": "CONFIRMED",
        "anomaly_type": "TRUE_OPERATIONAL_OUTLIER",
        "executive_summary_en": summary_en,
        "executive_summary_ar": "ملخص تجريبي",
    }


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    test_db = tmp_path / "test_incidents.db"
    monkeypatch.setattr(db_tools, "DB_PATH", test_db)
    db_tools.init_auth_and_history_tables()
    db_tools.register_user("alice", "Alice Owner", VALID_PASSPHRASE)
    db_tools.register_user("bob", "Bob Other", VALID_PASSPHRASE)
    return test_db


def test_same_bdg2_reading_creates_single_incident(isolated_db: Path):
    id1 = db_tools.save_user_incident(
        "alice",
        _make_response(actual_kwh=450.0),
        source_id=db_tools.BDG2_SOURCE_ID,
    )
    id2 = db_tools.save_user_incident(
        "alice",
        _make_response(actual_kwh=465.0, summary_en="Updated summary"),
        source_id=db_tools.BDG2_SOURCE_ID,
    )
    assert id1 is not None and id1 == id2

    incidents = db_tools.get_user_incidents("alice")
    assert len(incidents) == 1
    assert incidents[0]["source_id"] == db_tools.BDG2_SOURCE_ID
    assert incidents[0]["actual_kwh"] == 465.0
    assert incidents[0]["executive_summary_en"] == "Updated summary"


def test_same_csv_uploaded_twice_creates_single_incident(isolated_db: Path):
    csv_bytes = b"timestamp,building_id,actual_kwh,expected_kwh\n2017-07-15 02:00:00,Rat_education_Denise,450,280\n"
    src_first = db_tools.build_csv_source_id(csv_bytes)
    src_second = db_tools.build_csv_source_id(bytes(csv_bytes))
    assert src_first == src_second
    assert src_first.startswith("csv:sha256:")

    id1 = db_tools.save_user_incident("alice", _make_response(), source_id=src_first)
    id2 = db_tools.save_user_incident("alice", _make_response(), source_id=src_second)
    assert id1 == id2
    assert len(db_tools.get_user_incidents("alice")) == 1


def test_different_csv_remains_separate_source(isolated_db: Path):
    src_a = db_tools.build_csv_source_id(b"timestamp,actual_kwh\n2017-07-15 02:00:00,450\n")
    src_b = db_tools.build_csv_source_id(b"timestamp,actual_kwh\n2017-07-15 02:00:00,490\n")
    assert src_a != src_b

    id_a = db_tools.save_user_incident("alice", _make_response(actual_kwh=450.0), source_id=src_a)
    id_b = db_tools.save_user_incident("alice", _make_response(actual_kwh=490.0), source_id=src_b)
    assert id_a != id_b

    incidents = db_tools.get_user_incidents("alice")
    assert len(incidents) == 2
    assert {inc["source_id"] for inc in incidents} == {src_a, src_b}


def test_custom_ml_hash_is_canonical_and_isolated_from_bdg2(isolated_db: Path):
    resp_int = _make_response(actual_kwh=450, expected_kwh=280)
    resp_float = _make_response(actual_kwh=450.0, expected_kwh=280.0)
    # Reorder dict keys to verify canonical hashing
    resp_float["ml_detection"] = dict(reversed(list(resp_float["ml_detection"].items())))

    src_1 = db_tools.build_custom_ml_source_id(resp_int["ml_detection"])
    src_2 = db_tools.build_custom_ml_source_id(resp_float["ml_detection"])
    assert src_1 == src_2
    assert src_1.startswith("custom_ml:sha256:")

    resp_diff = _make_response(actual_kwh=475.0, expected_kwh=280.0)
    src_diff = db_tools.build_custom_ml_source_id(resp_diff["ml_detection"])
    assert src_diff != src_1

    id_bdg2 = db_tools.save_user_incident("alice", resp_float, source_id=db_tools.BDG2_SOURCE_ID)
    id_custom_1 = db_tools.save_user_incident("alice", resp_int, source_id=src_1)
    id_custom_1_dup = db_tools.save_user_incident("alice", resp_float, source_id=src_2)
    id_custom_2 = db_tools.save_user_incident("alice", resp_diff, source_id=src_diff)

    assert id_custom_1 == id_custom_1_dup
    assert len({id_bdg2, id_custom_1, id_custom_2}) == 3
    assert len(db_tools.get_user_incidents("alice")) == 3


def test_reanalyze_preserves_false_alarm_and_metadata(isolated_db: Path):
    inc_id = db_tools.save_user_incident(
        "alice",
        _make_response(actual_kwh=450.0),
        source_id=db_tools.BDG2_SOURCE_ID,
    )
    assert db_tools.update_incident_status(inc_id, "alice", "FALSE_ALARM") is True

    conn = sqlite3.connect(isolated_db)
    conn.execute(
        """
        UPDATE user_incidents
        SET created_at = '2020-01-01 00:00:00',
            updated_at = '2020-01-01 00:00:00',
            reviewed_at = '2021-02-03 04:05:06'
        WHERE incident_id = ?
        """,
        (inc_id,),
    )
    conn.commit()
    conn.close()

    re_id = db_tools.save_user_incident(
        "alice",
        _make_response(actual_kwh=470.0, summary_en="Refreshed analysis"),
        source_id=db_tools.BDG2_SOURCE_ID,
    )
    assert re_id == inc_id

    inc = db_tools.get_user_incidents("alice")[0]
    assert inc["status"] == "FALSE_ALARM"
    assert inc["reviewed_at"] == "2021-02-03 04:05:06"
    assert inc["reviewed_by"] == "alice"
    assert inc["created_at"] == "2020-01-01 00:00:00"
    assert inc["updated_at"] != "2020-01-01 00:00:00"
    assert inc["actual_kwh"] == 470.0
    assert inc["executive_summary_en"] == "Refreshed analysis"

    conn = sqlite3.connect(isolated_db)
    stored_json = json.loads(
        conn.execute("SELECT response_json FROM user_incidents WHERE incident_id = ?", (inc_id,)).fetchone()[0]
    )
    conn.close()
    assert stored_json["executive_summary_en"] == "Refreshed analysis"


def test_reanalyze_preserves_confirmed_waste(isolated_db: Path):
    inc_id = db_tools.save_user_incident(
        "alice",
        _make_response(actual_kwh=460.0),
        source_id=db_tools.BDG2_SOURCE_ID,
    )
    assert db_tools.update_incident_status(inc_id, "alice", "CONFIRMED_WASTE") is True

    re_id = db_tools.save_user_incident(
        "alice",
        _make_response(actual_kwh=480.0),
        source_id=db_tools.BDG2_SOURCE_ID,
    )
    assert re_id == inc_id

    inc = db_tools.get_user_incidents("alice")[0]
    assert inc["status"] == "CONFIRMED_WASTE"
    assert inc["reviewed_by"] == "alice"
    assert inc["reviewed_at"] is not None
    assert inc["actual_kwh"] == 480.0


def test_reopen_to_open_clears_review_metadata(isolated_db: Path):
    inc_id = db_tools.save_user_incident("alice", _make_response(), source_id=db_tools.BDG2_SOURCE_ID)
    assert db_tools.update_incident_status(inc_id, "alice", "FALSE_ALARM") is True
    reviewed = db_tools.get_user_incidents("alice")[0]
    assert reviewed["reviewed_at"] is not None and reviewed["reviewed_by"] == "alice"

    assert db_tools.update_incident_status(inc_id, "alice", "OPEN") is True
    reopened = db_tools.get_user_incidents("alice")[0]
    assert reopened["status"] == "OPEN"
    assert reopened["reviewed_at"] is None
    assert reopened["reviewed_by"] is None


def test_two_users_have_independent_records_for_same_reading(isolated_db: Path):
    id_alice = db_tools.save_user_incident("alice", _make_response(), source_id=db_tools.BDG2_SOURCE_ID)
    id_bob = db_tools.save_user_incident("bob", _make_response(), source_id=db_tools.BDG2_SOURCE_ID)
    assert id_alice != id_bob

    # Bob reviewing his copy must not touch Alice's copy
    assert db_tools.update_incident_status(id_bob, "bob", "FALSE_ALARM") is True
    assert db_tools.get_user_incidents("alice")[0]["status"] == "OPEN"
    assert db_tools.get_user_incidents("bob")[0]["status"] == "FALSE_ALARM"


def test_guest_and_reserved_users_are_not_persisted(isolated_db: Path):
    assert db_tools.save_user_incident(None, _make_response(), source_id=db_tools.BDG2_SOURCE_ID) is None
    assert db_tools.save_user_incident("guest", _make_response(), source_id=db_tools.BDG2_SOURCE_ID) is None
    assert db_tools.save_user_incident("demo", _make_response(), source_id=db_tools.BDG2_SOURCE_ID) is None

    conn = sqlite3.connect(isolated_db)
    count = conn.execute("SELECT COUNT(*) FROM user_incidents").fetchone()[0]
    conn.close()
    assert count == 0


def test_legacy_migration_assigns_legacy_ids_without_data_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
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
    conn.execute(
        """
        CREATE TABLE user_incidents (
            incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            created_at TEXT DEFAULT '2026-12-10 10:00:00',
            scenario_id TEXT,
            building_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            actual_kwh REAL NOT NULL,
            expected_kwh REAL NOT NULL,
            excess_kwh REAL NOT NULL,
            deviation_percentage REAL NOT NULL,
            assessment_status TEXT NOT NULL,
            anomaly_type TEXT,
            executive_summary_en TEXT NOT NULL,
            executive_summary_ar TEXT NOT NULL,
            status TEXT DEFAULT 'OPEN',
            response_json TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
        """
    )
    old_hash, old_salt, _ = db_tools._hash_password(VALID_PASSPHRASE, iterations=100_000)
    conn.execute(
        "INSERT INTO users (user_id, full_name, password_hash, salt) VALUES (?, ?, ?, ?)",
        ("alice", "Alice Legacy", old_hash, old_salt),
    )
    # Two legacy rows for the same building/timestamp must BOTH survive with legacy:<incident_id>
    conn.execute(
        """
        INSERT INTO user_incidents (
            incident_id, user_id, scenario_id, building_id, timestamp,
            actual_kwh, expected_kwh, excess_kwh, deviation_percentage,
            assessment_status, anomaly_type, executive_summary_en, executive_summary_ar, status
        ) VALUES
        (1, 'alice', 'scenario_01', 'Rat_education_Denise', '2017-07-15 02:00:00', 450, 280, 170, 60.7, 'CONFIRMED', 'TRUE_OPERATIONAL_OUTLIER', 'old', 'قديم', 'FALSE_ALARM'),
        (2, 'alice', 'scenario_01', 'Rat_education_Denise', '2017-07-15 02:00:00', 455, 280, 175, 62.5, 'CONFIRMED', 'TRUE_OPERATIONAL_OUTLIER', 'new', 'جديد', 'OPEN')
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(db_tools, "DB_PATH", legacy_db)
    db_tools.init_auth_and_history_tables()

    incidents = db_tools.get_user_incidents("alice")
    assert len(incidents) == 2
    by_id = {row["incident_id"]: row for row in incidents}

    assert by_id[1]["source_id"] == "legacy:1"
    assert by_id[1]["status"] == "FALSE_ALARM"
    assert by_id[1]["updated_at"] == "2026-12-10 10:00:00"
    assert by_id[1]["reviewed_at"] is None
    assert by_id[1]["reviewed_by"] is None

    assert by_id[2]["source_id"] == "legacy:2"
    assert by_id[2]["status"] == "OPEN"

    # Fresh bdg2:v1 analysis coexists cleanly without touching legacy rows
    new_id = db_tools.save_user_incident("alice", _make_response(), source_id=db_tools.BDG2_SOURCE_ID)
    assert new_id not in {1, 2}
    assert len(db_tools.get_user_incidents("alice")) == 3


def test_legacy_migration_fails_closed_on_real_duplicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dup_db = tmp_path / "dup.db"
    conn = sqlite3.connect(dup_db)
    conn.execute(
        """
        CREATE TABLE users (
            user_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            hash_iterations INTEGER NOT NULL DEFAULT 600000,
            role TEXT NOT NULL DEFAULT 'Facility Manager',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE user_incidents (
            incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            created_at TEXT DEFAULT '2026-12-10 10:00:00',
            updated_at TEXT DEFAULT '2026-12-10 10:00:00',
            scenario_id TEXT,
            building_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            actual_kwh REAL NOT NULL,
            expected_kwh REAL NOT NULL,
            excess_kwh REAL NOT NULL,
            deviation_percentage REAL NOT NULL,
            assessment_status TEXT NOT NULL,
            anomaly_type TEXT,
            executive_summary_en TEXT NOT NULL,
            executive_summary_ar TEXT NOT NULL,
            status TEXT DEFAULT 'OPEN',
            reviewed_at TEXT,
            reviewed_by TEXT,
            response_json TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO user_incidents (
            user_id, source_id, scenario_id, building_id, timestamp,
            actual_kwh, expected_kwh, excess_kwh, deviation_percentage,
            assessment_status, anomaly_type, executive_summary_en, executive_summary_ar
        ) VALUES
        ('alice', 'bdg2:v1', 'scenario_01', 'Rat_education_Denise', '2017-07-15 02:00:00', 450, 280, 170, 60.7, 'CONFIRMED', 'TRUE_OPERATIONAL_OUTLIER', 'a', 'أ'),
        ('alice', 'bdg2:v1', 'scenario_01', 'Rat_education_Denise', '2017-07-15 02:00:00', 455, 280, 175, 62.5, 'CONFIRMED', 'TRUE_OPERATIONAL_OUTLIER', 'b', 'ب')
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(db_tools, "DB_PATH", dup_db)
    with pytest.raises(RuntimeError, match="duplicate rows found"):
        db_tools.init_auth_and_history_tables()

    conn = sqlite3.connect(dup_db)
    count = conn.execute("SELECT COUNT(*) FROM user_incidents").fetchone()[0]
    indexes = {r[1] for r in conn.execute("PRAGMA index_list('user_incidents')").fetchall()}
    conn.close()
    assert count == 2
    assert "idx_user_incidents_identity" not in indexes


def test_invalid_source_id_and_status_rejected_and_db_isolated(isolated_db: Path):
    assert db_tools.DB_PATH.resolve() != REAL_DB_PATH
    with pytest.raises(ValueError):
        db_tools.save_user_incident("alice", _make_response(), source_id="   ")
    with pytest.raises(ValueError):
        db_tools.build_csv_source_id(b"")
    with pytest.raises(ValueError):
        db_tools.build_custom_ml_source_id({"actual_kwh": float("nan")})

    inc_id = db_tools.save_user_incident("alice", _make_response(), source_id=db_tools.BDG2_SOURCE_ID)
    with pytest.raises(ValueError):
        db_tools.update_incident_status(inc_id, "alice", "HACKED_STATUS")
