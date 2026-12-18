import hashlib
import hmac
import json
import os
import secrets
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.auth import RESERVED_USER_IDS, USER_ID_PATTERN
import math
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "shared" / "greenops.db"
DB_PATH = Path(os.getenv("GREENOPS_DB_PATH", str(BASE_DIR / "shared" / "greenops.db")))

PBKDF2_ALGORITHM = "sha256"
PBKDF2_ITERATIONS = 600_000
LEGACY_ITERATIONS_DEFAULT = 100_000
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
DEFAULT_USER_ROLE = "Facility Manager"


def _get_connection() -> sqlite3.Connection:
    ensure_db_seeded()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_db_seeded() -> bool:
    """Copy bundled BDG2 seed DB into a configured external path (e.g. Railway Volume) once."""
    env_db_path = os.getenv("GREENOPS_DB_PATH", "").strip()
    if not env_db_path:
        return False
    target_path = DB_PATH.resolve()
    if Path(env_db_path).resolve() != target_path:
        return False
    seed_path = DEFAULT_DB_PATH.resolve()
    if target_path == seed_path:
        return False
    if target_path.exists() and target_path.stat().st_size > 0:
        return False
    if not seed_path.exists() or seed_path.stat().st_size == 0:
        return False
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = DB_PATH.with_name(f".{DB_PATH.name}.seed.tmp")
    try:
        shutil.copy2(seed_path, tmp_path)
        os.replace(tmp_path, DB_PATH)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return True


# ==========================================
# 1. أدوات التحقيق في المباني والطقس (Agent Tools)
# ==========================================
def get_building_profile(building_id: str) -> Dict[str, Any]:
    """جلب البيانات الوصفية للمبنى (الموقع، التصنيف، المساحة)."""
    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM buildings_meta WHERE building_id = ?", (building_id,)
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return {"error": f"Building {building_id} not found"}
    return dict(row)


def get_meter_history(building_id: str, timestamp: str, limit: int = 12) -> List[Dict[str, Any]]:
    """جلب قراءات الاستهلاك التاريخية للمبنى قبل وأثناء وقت الشذوذ."""
    conn = _get_connection()
    try:
        rows = conn.execute(
            """
            SELECT timestamp, actual_kwh, expected_kwh,
                   ROUND(actual_kwh - expected_kwh, 2) AS excess_kwh
            FROM meter_readings
            WHERE building_id = ? AND timestamp <= ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (building_id, timestamp, limit),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in reversed(rows)]


def get_weather_context(site_id: str, timestamp: str) -> Dict[str, Any]:
    """جلب درجة الحرارة وحالة الطقس في نفس الموقع والتوقيت."""
    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT site_id, timestamp, air_temperature FROM weather_data WHERE site_id = ? AND timestamp = ?",
            (site_id, timestamp),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return {"site_id": site_id, "timestamp": timestamp, "air_temperature": None, "note": "No weather record"}
    return dict(row)


def compare_peer_buildings(building_id: str, timestamp: str) -> Dict[str, Any]:
    """مقارنة انحراف المبنى المستهدف بالمباني المثيلة في نفس الموقع ونفس النوع."""
    conn = _get_connection()
    try:
        target_meta = conn.execute(
            "SELECT site_id, sub_primaryspaceusage, sqm FROM buildings_meta WHERE building_id = ?",
            (building_id,),
        ).fetchone()

        if not target_meta:
            return {"error": "Target building metadata not found"}

        site_id = target_meta["site_id"]
        space_type = target_meta["sub_primaryspaceusage"]

        target_reading = conn.execute(
            "SELECT actual_kwh, expected_kwh FROM meter_readings WHERE building_id = ? AND timestamp = ?",
            (building_id, timestamp),
        ).fetchone()

        if not target_reading or target_reading["expected_kwh"] == 0:
            return {"error": "Target reading not found for timestamp"}

        target_dev = ((target_reading["actual_kwh"] - target_reading["expected_kwh"]) / target_reading["expected_kwh"]) * 100

        peer_rows = conn.execute(
            """
            SELECT m.building_id, r.actual_kwh, r.expected_kwh
            FROM buildings_meta m
            JOIN meter_readings r ON m.building_id = r.building_id
            WHERE m.site_id = ?
              AND m.sub_primaryspaceusage = ?
              AND m.building_id != ?
              AND r.timestamp = ?
            """,
            (site_id, space_type, building_id, timestamp),
        ).fetchall()
    finally:
        conn.close()

    if not peer_rows:
        return {
            "site_id": site_id,
            "building_type": space_type,
            "compared_buildings_count": 0,
            "target_deviation_pct": round(target_dev, 2),
            "peers_avg_deviation_pct": 0.0,
            "evidence_strength": "LOW",
        }

    peer_devs = [
        ((r["actual_kwh"] - r["expected_kwh"]) / r["expected_kwh"]) * 100
        for r in peer_rows
        if r["expected_kwh"] > 0
    ]
    peers_avg = sum(peer_devs) / len(peer_devs) if peer_devs else 0.0
    gap = target_dev - peers_avg

    if len(peer_devs) >= 2 and gap >= 25.0:
        strength = "HIGH"
    elif len(peer_devs) >= 1 and gap >= 15.0:
        strength = "MODERATE"
    else:
        strength = "LOW"

    return {
        "site_id": site_id,
        "building_type": space_type,
        "compared_buildings_count": len(peer_devs),
        "target_deviation_pct": round(target_dev, 2),
        "peers_avg_deviation_pct": round(peers_avg, 2),
        "evidence_strength": strength,
    }


def get_building_timeseries(building_id: str) -> List[Dict[str, Any]]:
    """جلب السلسلة الزمنية الكاملة للمبنى لرسمها في الواجهة."""
    conn = _get_connection()
    try:
        rows = conn.execute(
            """
            SELECT timestamp, actual_kwh, expected_kwh
            FROM meter_readings
            WHERE building_id = ?
            ORDER BY timestamp ASC
            """,
            (building_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def get_candidate_readings(
    building_id: str,
    limit: int = 10,
    min_dev_pct: float = 15.0,
    min_excess_kwh: float = 10.0,
    min_gap_hours: int = 24,
) -> Optional[Dict[str, Any]]:
    """
    ?????? ?????? ????? ??????? (Candidate Readings) ????? ???? ????????:
    - ????? ???????? ???? ?????? ??????? ????? ????? ?????? (dev_pct) ???????? ??????? (excess_kwh).
    - ????? ???? ???? ??????: 50% ???? ????? ?????? + 50% ????? kWh ?????? (score ?? 0 ??? 100).
    - ????? ???? ????? min_gap_hours ???? ??? ????? ??? ?? ????? ??????? ?????? ??????? ???? ?????.
    - ????? ???? ???? ?????? ????? ???? ??????? ??????? ??????? ???????? ???.
    ????? None ??? ?? ???? ?? ?????? ?????? ?? meter_readings.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= 50):
        raise ValueError("limit must be an integer between 1 and 50")
    if not math.isfinite(min_dev_pct) or min_dev_pct < 0:
        raise ValueError("min_dev_pct must be a finite number >= 0")
    if not math.isfinite(min_excess_kwh) or min_excess_kwh < 0:
        raise ValueError("min_excess_kwh must be a finite number >= 0")
    if not isinstance(min_gap_hours, int) or isinstance(min_gap_hours, bool) or min_gap_hours < 0:
        raise ValueError("min_gap_hours must be a non-negative integer")

    conn = _get_connection()
    try:
        exists = conn.execute(
            "SELECT 1 FROM meter_readings WHERE building_id = ? LIMIT 1",
            (building_id,),
        ).fetchone()
        if not exists:
            return None

        meta = conn.execute(
            "SELECT site_id, sub_primaryspaceusage, sqm FROM buildings_meta WHERE building_id = ?",
            (building_id,),
        ).fetchone()
        site_id = meta["site_id"] if meta else None
        space_type = meta["sub_primaryspaceusage"] if meta else None
        sqm = meta["sqm"] if meta else None

        total_readings = conn.execute(
            "SELECT COUNT(*) FROM meter_readings WHERE building_id = ?",
            (building_id,),
        ).fetchone()[0]

        above_rows = conn.execute(
            """
            SELECT timestamp, actual_kwh, expected_kwh
            FROM meter_readings
            WHERE building_id = ?
              AND expected_kwh > 0
              AND actual_kwh > expected_kwh
            """,
            (building_id,),
        ).fetchall()

        total_above = 0
        qualified = []
        for row in above_rows:
            actual = row["actual_kwh"]
            expected = row["expected_kwh"]
            if actual is None or expected is None:
                continue
            actual = float(actual)
            expected = float(expected)
            if not (math.isfinite(actual) and math.isfinite(expected)) or expected <= 0 or actual <= expected:
                continue
            total_above += 1
            excess = actual - expected
            dev_pct = (excess / expected) * 100.0
            if not (math.isfinite(excess) and math.isfinite(dev_pct)):
                continue
            if excess >= min_excess_kwh and dev_pct >= min_dev_pct:
                ts_str = row["timestamp"]
                try:
                    ts_dt = datetime.fromisoformat(ts_str)
                except (TypeError, ValueError):
                    continue
                qualified.append(
                    {
                        "timestamp": ts_str,
                        "_dt": ts_dt,
                        "actual_kwh": actual,
                        "expected_kwh": expected,
                        "excess_kwh": excess,
                        "deviation_percentage": dev_pct,
                    }
                )

        selected = []
        if qualified:
            max_excess = max(item["excess_kwh"] for item in qualified)
            max_dev = max(item["deviation_percentage"] for item in qualified)
            for item in qualified:
                ex_norm = item["excess_kwh"] / max_excess if max_excess > 0 else 0.0
                dv_norm = item["deviation_percentage"] / max_dev if max_dev > 0 else 0.0
                item["score"] = (0.5 * ex_norm + 0.5 * dv_norm) * 100.0

            qualified.sort(
                key=lambda x: (-x["score"], -x["excess_kwh"], -x["deviation_percentage"], x["timestamp"])
            )

            gap_seconds = min_gap_hours * 3600
            selected_dts = []
            for item in qualified:
                if min_gap_hours > 0 and any(
                    abs((item["_dt"] - prev_dt).total_seconds()) < gap_seconds
                    for prev_dt in selected_dts
                ):
                    continue
                selected.append(item)
                selected_dts.append(item["_dt"])
                if len(selected) >= limit:
                    break

        weather_map: Dict[str, Optional[float]] = {}
        peer_map: Dict[str, int] = {}
        if selected:
            sel_ts = [item["timestamp"] for item in selected]
            placeholders = ",".join("?" for _ in sel_ts)

            if site_id:
                w_rows = conn.execute(
                    f"""
                    SELECT timestamp, air_temperature
                    FROM weather_data
                    WHERE site_id = ? AND timestamp IN ({placeholders})
                    """,
                    (site_id, *sel_ts),
                ).fetchall()
                weather_map = {r["timestamp"]: r["air_temperature"] for r in w_rows}

            if site_id and space_type:
                p_rows = conn.execute(
                    f"""
                    SELECT r.timestamp, COUNT(*) AS cnt
                    FROM buildings_meta m
                    JOIN meter_readings r ON m.building_id = r.building_id
                    WHERE m.site_id = ?
                      AND m.sub_primaryspaceusage = ?
                      AND m.building_id != ?
                      AND r.expected_kwh > 0
                      AND r.timestamp IN ({placeholders})
                    GROUP BY r.timestamp
                    """,
                    (site_id, space_type, building_id, *sel_ts),
                ).fetchall()
                peer_map = {r["timestamp"]: int(r["cnt"]) for r in p_rows}

        candidates = []
        for idx, item in enumerate(selected, start=1):
            ts_str = item["timestamp"]
            temp = weather_map.get(ts_str)
            candidates.append(
                {
                    "rank": idx,
                    "timestamp": ts_str,
                    "actual_kwh": round(item["actual_kwh"], 2),
                    "expected_kwh": round(item["expected_kwh"], 2),
                    "excess_kwh": round(item["excess_kwh"], 2),
                    "deviation_percentage": round(item["deviation_percentage"], 2),
                    "severity": compute_severity(round(item["deviation_percentage"], 2)),
                    "score": round(item["score"], 2),
                    "has_weather": temp is not None,
                    "air_temperature": round(float(temp), 2) if temp is not None else None,
                    "peer_count": peer_map.get(ts_str, 0),
                }
            )

        return {
            "building_id": building_id,
            "site_id": site_id,
            "sub_primaryspaceusage": space_type,
            "sqm": sqm,
            "total_readings": int(total_readings),
            "total_above_expected": total_above,
            "total_qualified": len(qualified),
            "selection_rules": {
                "limit": limit,
                "min_dev_pct": float(min_dev_pct),
                "min_excess_kwh": float(min_excess_kwh),
                "min_gap_hours": min_gap_hours,
                "scoring": "50% normalized excess_kwh + 50% normalized deviation_percentage",
            },
            "candidates": candidates,
        }
    finally:
        conn.close()


# ????? severity ??????? ?????? (?????? ?? ml_pipeline/config.py ? ml_pipeline/anomaly.py)
SEV_HIGH_PCT = 50.0
SEV_MEDIUM_PCT = 30.0


def compute_severity(deviation_percentage: float) -> str:
    """????? ??? ???????? ??? ???? ?????? (High >= 50? Medium >= 30? Low < 30)."""
    dev = float(deviation_percentage)
    if not math.isfinite(dev):
        raise ValueError("deviation_percentage must be finite")
    if dev >= SEV_HIGH_PCT:
        return "High"
    if dev >= SEV_MEDIUM_PCT:
        return "Medium"
    return "Low"


def get_point_reading(building_id: str, timestamp: str) -> Optional[Dict[str, Any]]:
    """??? ????? ????? ????? ?? meter_readings ?? ???????? ??????? ?????? ?? buildings_meta."""
    clean_building = building_id.strip()
    clean_ts = timestamp.strip()
    conn = _get_connection()
    try:
        row = conn.execute(
            """
            SELECT r.building_id,
                   r.timestamp,
                   r.actual_kwh,
                   r.expected_kwh,
                   m.site_id,
                   m.sub_primaryspaceusage,
                   m.sqm
            FROM meter_readings r
            LEFT JOIN buildings_meta m ON r.building_id = m.building_id
            WHERE r.building_id = ? AND r.timestamp = ?
            LIMIT 1
            """,
            (clean_building, clean_ts),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return dict(row)


# ==========================================
# 2. إدارة المستخدمين والسجل التاريخي (PBKDF2-HMAC-SHA256 + Migration)
# ==========================================
def _hash_password(
    password: str,
    salt: Optional[str] = None,
    iterations: int = PBKDF2_ITERATIONS,
) -> Tuple[str, str, int]:
    """توليد Password Hash باستخدام PBKDF2-HMAC-SHA256 مع Salt عشوائي مستقل."""
    if salt is None:
        salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        PBKDF2_ALGORITHM,
        password.encode("utf-8"),
        bytes.fromhex(salt),
        iterations,
    ).hex()
    return pwd_hash, salt, iterations


BDG2_SOURCE_ID = "bdg2:v1"
VALID_INCIDENT_STATUSES = frozenset({"OPEN", "CONFIRMED_WASTE", "FALSE_ALARM", "RESOLVED"})
_ML_FLOAT_FIELDS = frozenset({
    "sqm",
    "actual_kwh",
    "expected_kwh",
    "excess_kwh",
    "deviation_percentage",
})


def build_csv_source_id(raw_bytes: bytes) -> str:
    """????? ???? ???? ???? ???? CSV ????? ??? SHA-256 ?????? ????????."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise ValueError("CSV content must be non-empty bytes")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return f"csv:sha256:{digest}"


def build_custom_ml_source_id(ml_data: Dict[str, Any]) -> str:
    """????? ???? ???? ???? ??????? ML ???????? ??? ??????? ??? JSON ?????."""
    if not isinstance(ml_data, dict) or not ml_data:
        raise ValueError("ml_data must be a non-empty dict")

    normalized: Dict[str, Any] = {}
    for key, value in ml_data.items():
        if key in _ML_FLOAT_FIELDS and isinstance(value, int) and not isinstance(value, bool):
            normalized[key] = float(value)
        else:
            normalized[key] = value

    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return f"custom_ml:sha256:{digest}"


def init_auth_and_history_tables() -> None:
    """
    ????? ?????? ????? users ? user_incidents ?????:
    - ????? ?????: ????? ?????? ???????? ??????? ???? Unique Index ??????.
    - ????? ?????: ????? ??????? ???????? ????? ?????? ?????? ?????? legacy:<incident_id>?
      ???? ????????? ??? ????? ?????? ??? ??? ?? ?? ????????.
    """
    ensure_db_seeded()
    conn = _get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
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

        # Migration ??? ?? ???? users ??? ????? ?????? ???? ???? hash_iterations
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "hash_iterations" not in cols:
            conn.execute(
                f"ALTER TABLE users ADD COLUMN hash_iterations INTEGER NOT NULL DEFAULT {LEGACY_ITERATIONS_DEFAULT}"
            )

        incidents_exists = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_incidents'"
            ).fetchone()
            is not None
        )

        if not incidents_exists:
            conn.execute(
                """
                CREATE TABLE user_incidents (
                    incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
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
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    reviewed_at TEXT,
                    reviewed_by TEXT,
                    response_json TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
                """
            )
        else:
            incident_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(user_incidents)").fetchall()
            }
            if "source_id" not in incident_cols:
                conn.execute("ALTER TABLE user_incidents ADD COLUMN source_id TEXT NOT NULL DEFAULT ''")

            # ??? ?????? ???? ??????? ???????? ????? ???? legacy:<incident_id> ?????? ????? ???? ??? ??????
            conn.execute(
                """
                UPDATE user_incidents
                SET source_id = 'legacy:' || incident_id
                WHERE source_id IS NULL OR TRIM(source_id) = ''
                """
            )

            if "updated_at" not in incident_cols:
                # SQLite ?? ???? DEFAULT CURRENT_TIMESTAMP ?? ALTER TABLE ADD COLUMN
                conn.execute("ALTER TABLE user_incidents ADD COLUMN updated_at TEXT")
            conn.execute(
                """
                UPDATE user_incidents
                SET updated_at = COALESCE(created_at, CURRENT_TIMESTAMP)
                WHERE updated_at IS NULL OR TRIM(updated_at) = ''
                """
            )

            if "reviewed_at" not in incident_cols:
                conn.execute("ALTER TABLE user_incidents ADD COLUMN reviewed_at TEXT")

            if "reviewed_by" not in incident_cols:
                conn.execute("ALTER TABLE user_incidents ADD COLUMN reviewed_by TEXT")

            dup_row = conn.execute(
                """
                SELECT user_id, source_id, building_id, timestamp, COUNT(*) AS cnt
                FROM user_incidents
                GROUP BY user_id, source_id, building_id, timestamp
                HAVING COUNT(*) > 1
                LIMIT 1
                """
            ).fetchone()
            if dup_row:
                raise RuntimeError(
                    "Cannot create unique index on user_incidents: duplicate rows found for "
                    f"(user_id={dup_row['user_id']!r}, source_id={dup_row['source_id']!r}, "
                    f"building_id={dup_row['building_id']!r}, timestamp={dup_row['timestamp']!r}, "
                    f"count={dup_row['cnt']}). Backup and resolve duplicates manually before migrating."
                )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_user_incidents_identity
            ON user_incidents (user_id, source_id, building_id, timestamp)
            """
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()



def register_user(user_id: str, full_name: str, password: str) -> Dict[str, Any]:
    """تسجيل مستخدم جديد بكلمة مرور 15-128 حرف وصلاحية يحددها الـ Backend فقط."""
    if not isinstance(user_id, str):
        return {"error": "Invalid user_id"}
    clean_id = user_id.strip().lower()
    if clean_id in RESERVED_USER_IDS:
        return {"error": "Reserved user_id"}
    if not USER_ID_PATTERN.fullmatch(clean_id):
        return {"error": "User ID must be 3-40 chars (lowercase letters, digits, _, ., -)"}

    if not isinstance(full_name, str) or not (2 <= len(full_name.strip()) <= 80):
        return {"error": "Full name must be between 2 and 80 characters"}
    clean_name = full_name.strip()

    if not isinstance(password, str) or not (MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH):
        return {"error": f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters"}

    pwd_hash, salt, iterations = _hash_password(password, iterations=PBKDF2_ITERATIONS)

    conn = _get_connection()
    try:
        conn.execute(
            """
            INSERT INTO users (user_id, full_name, password_hash, salt, hash_iterations, role)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_id, clean_name, pwd_hash, salt, iterations, DEFAULT_USER_ROLE),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        return {"error": "User ID already exists"}
    finally:
        conn.close()

    return {
        "user_id": clean_id,
        "full_name": clean_name,
        "role": DEFAULT_USER_ROLE,
        "is_guest": False,
    }


def authenticate_user(user_id: str, password: str) -> Optional[Dict[str, Any]]:
    """التحقق من كلمة المرور مع ترقية تلقائية (Rehash) للحسابات ذات عدد التكرارات القديم."""
    if not isinstance(user_id, str) or not isinstance(password, str) or not password:
        return None
    clean_id = user_id.strip().lower()
    if not clean_id or clean_id in RESERVED_USER_IDS:
        return None

    conn = _get_connection()
    try:
        row = conn.execute(
            "SELECT user_id, full_name, password_hash, salt, hash_iterations, role FROM users WHERE user_id = ?",
            (clean_id,),
        ).fetchone()
        if not row:
            return None

        stored_iterations = int(row["hash_iterations"])
        computed_hash, _, _ = _hash_password(password, salt=row["salt"], iterations=stored_iterations)
        if not hmac.compare_digest(computed_hash, row["password_hash"]):
            return None

        if stored_iterations < PBKDF2_ITERATIONS:
            new_hash, new_salt, new_iterations = _hash_password(password, salt=None, iterations=PBKDF2_ITERATIONS)
            conn.execute(
                "UPDATE users SET password_hash = ?, salt = ?, hash_iterations = ? WHERE user_id = ?",
                (new_hash, new_salt, new_iterations, row["user_id"]),
            )
            conn.commit()

        return {
            "user_id": row["user_id"],
            "full_name": row["full_name"],
            "role": row["role"],
            "is_guest": False,
        }
    finally:
        conn.close()


def save_user_incident(
    user_id: Optional[str],
    response_dict: Dict[str, Any],
    source_id: Optional[str] = None,
) -> Optional[int]:
    """
    ??? ?? ????? ????? ??????? (UPSERT) ???????? ?????? ???.
    - ?? ??? Guest (user_id=None ?? 'guest' ?? 'demo') ?? ??? ??????? ?? ????? ????????.
    - ??? ????? ????? ??? (user_id, source_id, building_id, timestamp) ??? ????? ????? ???????
      ? updated_at ?? ?????? ??? status ? reviewed_at ? reviewed_by ? created_at.
    - source_id ??????? ?????? ???? ??? backend/main.py ?? ?????? ??????? (????? ????? ?? custom_ml).
    """
    if not user_id or user_id.strip().lower() in RESERVED_USER_IDS:
        return None

    ml = response_dict["ml_detection"]
    if source_id is None:
        clean_source = build_custom_ml_source_id(ml)
    elif isinstance(source_id, str) and source_id.strip():
        clean_source = source_id.strip()
    else:
        raise ValueError("source_id must be a non-empty string")

    clean_id = user_id.strip().lower()
    conn = _get_connection()
    try:
        user_exists = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (clean_id,)).fetchone()
        if not user_exists:
            return None

        row = conn.execute(
            """
            INSERT INTO user_incidents (
                user_id, source_id, scenario_id, building_id, timestamp,
                actual_kwh, expected_kwh, excess_kwh, deviation_percentage,
                assessment_status, anomaly_type, executive_summary_en, executive_summary_ar,
                status, reviewed_at, reviewed_by, updated_at, response_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', NULL, NULL, CURRENT_TIMESTAMP, ?)
            ON CONFLICT(user_id, source_id, building_id, timestamp) DO UPDATE SET
                scenario_id = excluded.scenario_id,
                actual_kwh = excluded.actual_kwh,
                expected_kwh = excluded.expected_kwh,
                excess_kwh = excluded.excess_kwh,
                deviation_percentage = excluded.deviation_percentage,
                assessment_status = excluded.assessment_status,
                anomaly_type = excluded.anomaly_type,
                executive_summary_en = excluded.executive_summary_en,
                executive_summary_ar = excluded.executive_summary_ar,
                response_json = excluded.response_json,
                updated_at = CURRENT_TIMESTAMP
            RETURNING incident_id
            """,
            (
                clean_id,
                clean_source,
                response_dict.get("scenario_id"),
                ml["building_id"],
                ml["timestamp"],
                ml["actual_kwh"],
                ml["expected_kwh"],
                ml["excess_kwh"],
                ml["deviation_percentage"],
                response_dict.get("assessment_status", "CONFIRMED"),
                response_dict.get("anomaly_type"),
                response_dict["executive_summary_en"],
                response_dict["executive_summary_ar"],
                json.dumps(response_dict, ensure_ascii=False),
            ),
        ).fetchone()
        conn.commit()
        return int(row["incident_id"]) if row else None
    finally:
        conn.close()



def get_user_incidents(user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """??????? ??????? ????????? ?????? ????????? ??? (??? ???? ?? user_id)."""
    clean_id = user_id.strip().lower()
    conn = _get_connection()
    try:
        rows = conn.execute(
            """
            SELECT incident_id, user_id, source_id, created_at, updated_at,
                   scenario_id, building_id, timestamp,
                   actual_kwh, expected_kwh, excess_kwh, deviation_percentage,
                   assessment_status, anomaly_type, executive_summary_en, executive_summary_ar,
                   status, reviewed_at, reviewed_by
            FROM user_incidents
            WHERE user_id = ?
            ORDER BY incident_id DESC
            LIMIT ?
            """,
            (clean_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()



def update_incident_status(incident_id: int, user_id: str, new_status: str) -> bool:
    """????? ???? ??????? ??? ?????? ?? ????? ???????? ???? ??????? ?? ????? ?? ????? ?????? ????????."""
    if new_status not in VALID_INCIDENT_STATUSES:
        raise ValueError(f"Invalid incident status: {new_status!r}")

    clean_id = user_id.strip().lower()
    conn = _get_connection()
    try:
        if new_status == "OPEN":
            cursor = conn.execute(
                """
                UPDATE user_incidents
                SET status = ?, reviewed_at = NULL, reviewed_by = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE incident_id = ? AND user_id = ?
                """,
                (new_status, incident_id, clean_id),
            )
        else:
            cursor = conn.execute(
                """
                UPDATE user_incidents
                SET status = ?, reviewed_at = CURRENT_TIMESTAMP, reviewed_by = ?, updated_at = CURRENT_TIMESTAMP
                WHERE incident_id = ? AND user_id = ?
                """,
                (new_status, clean_id, incident_id, clean_id),
            )
        updated = cursor.rowcount > 0
        conn.commit()
        return updated
    finally:
        conn.close()
