import hashlib
import hmac
import json
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "shared" / "greenops.db"


def _get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ==========================================
# 1. أدوات التحقيق في المباني والطقس (Agent Tools)
# ==========================================
def get_building_profile(building_id: str) -> Dict[str, Any]:
    """جلب البيانات الوصفية للمبنى (الموقع، التصنيف، المساحة)."""
    conn = _get_connection()
    row = conn.execute(
        "SELECT * FROM buildings_meta WHERE building_id = ?", (building_id,)
    ).fetchone()
    conn.close()
    if not row:
        return {"error": f"Building {building_id} not found"}
    return dict(row)


def get_meter_history(building_id: str, timestamp: str, limit: int = 12) -> List[Dict[str, Any]]:
    """جلب قراءات الاستهلاك التاريخية للمبنى قبل وأثناء وقت الشذوذ."""
    conn = _get_connection()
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
    conn.close()
    return [dict(r) for r in reversed(rows)]


def get_weather_context(site_id: str, timestamp: str) -> Dict[str, Any]:
    """جلب درجة الحرارة وحالة الطقس في نفس الموقع والتوقيت."""
    conn = _get_connection()
    row = conn.execute(
        "SELECT site_id, timestamp, air_temperature FROM weather_data WHERE site_id = ? AND timestamp = ?",
        (site_id, timestamp),
    ).fetchone()
    conn.close()
    if not row:
        return {"site_id": site_id, "timestamp": timestamp, "air_temperature": None, "note": "No weather record"}
    return dict(row)


def compare_peer_buildings(building_id: str, timestamp: str) -> Dict[str, Any]:
    """مقارنة انحراف المبنى المستهدف بالمباني المثيلة في نفس الموقع ونفس النوع."""
    conn = _get_connection()
    target_meta = conn.execute(
        "SELECT site_id, sub_primaryspaceusage, sqm FROM buildings_meta WHERE building_id = ?",
        (building_id,),
    ).fetchone()

    if not target_meta:
        conn.close()
        return {"error": "Target building metadata not found"}

    site_id = target_meta["site_id"]
    space_type = target_meta["sub_primaryspaceusage"]

    target_reading = conn.execute(
        "SELECT actual_kwh, expected_kwh FROM meter_readings WHERE building_id = ? AND timestamp = ?",
        (building_id, timestamp),
    ).fetchone()

    if not target_reading or target_reading["expected_kwh"] == 0:
        conn.close()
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
    rows = conn.execute(
        """
        SELECT timestamp, actual_kwh, expected_kwh
        FROM meter_readings
        WHERE building_id = ?
        ORDER BY timestamp ASC
        """,
        (building_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ==========================================
# 2. إدارة المستخدمين والسجل التاريخي الدائم (Users & Persistent Incidents)
# ==========================================
def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """تشفير كلمة المرور باستخدام PBKDF2-SHA256 مع Salt عشوائي."""
    if salt is None:
        salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        100_000,
    ).hex()
    return pwd_hash, salt


def init_auth_and_history_tables() -> None:
    """إنشاء جداول users و user_incidents وتجهيز حسابات تجريبية افتراضية."""
    conn = _get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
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
        CREATE TABLE IF NOT EXISTS user_incidents (
            incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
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

    default_accounts = [
        ("khaled", "Khaled Medhat (Team Lead)", "voltix123", "Campus Energy Lead"),
        ("voltix", "Voltix Operations Team", "greenops2026", "Facility Manager"),
    ]
    for uid, name, raw_pwd, role in default_accounts:
        exists = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (uid,)).fetchone()
        if not exists:
            pwd_hash, salt = _hash_password(raw_pwd)
            conn.execute(
                "INSERT INTO users (user_id, full_name, password_hash, salt, role) VALUES (?, ?, ?, ?, ?)",
                (uid, name, pwd_hash, salt, role),
            )

    conn.commit()
    conn.close()


def register_user(user_id: str, full_name: str, password: str, role: str = "Facility Manager") -> Dict[str, Any]:
    """تسجيل مستخدم جديد بكلمة مرور مشفرة."""
    clean_id = user_id.strip().lower()
    if clean_id in {"guest", "demo"}:
        return {"error": "Reserved user_id"}

    conn = _get_connection()
    exists = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (clean_id,)).fetchone()
    if exists:
        conn.close()
        return {"error": "User ID already exists"}

    pwd_hash, salt = _hash_password(password)
    conn.execute(
        "INSERT INTO users (user_id, full_name, password_hash, salt, role) VALUES (?, ?, ?, ?, ?)",
        (clean_id, full_name.strip(), pwd_hash, salt, role.strip()),
    )
    conn.commit()
    conn.close()
    return {"user_id": clean_id, "full_name": full_name.strip(), "role": role.strip(), "is_guest": False}


def authenticate_user(user_id: str, password: str) -> Optional[Dict[str, Any]]:
    """التحقق من بيانات الدخول ومطابقة الـ Hash بأمان."""
    clean_id = user_id.strip().lower()
    conn = _get_connection()
    row = conn.execute(
        "SELECT user_id, full_name, password_hash, salt, role FROM users WHERE user_id = ?",
        (clean_id,),
    ).fetchone()
    conn.close()

    if not row:
        return None

    computed_hash, _ = _hash_password(password, salt=row["salt"])
    if not hmac.compare_digest(computed_hash, row["password_hash"]):
        return None

    return {
        "user_id": row["user_id"],
        "full_name": row["full_name"],
        "role": row["role"],
        "is_guest": False,
    }


def save_user_incident(user_id: Optional[str], response_dict: Dict[str, Any]) -> Optional[int]:
    """
    حفظ نتيجة التحقيق في السجل الدائم للمستخدم المسجل فقط.
    في وضع Guest (user_id=None أو 'guest') لا يتم الكتابة في قاعدة البيانات.
    """
    if not user_id or user_id.strip().lower() in {"guest", "demo"}:
        return None

    clean_id = user_id.strip().lower()
    conn = _get_connection()
    user_exists = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (clean_id,)).fetchone()
    if not user_exists:
        conn.close()
        return None

    ml = response_dict["ml_detection"]
    cursor = conn.execute(
        """
        INSERT INTO user_incidents (
            user_id, scenario_id, building_id, timestamp,
            actual_kwh, expected_kwh, excess_kwh, deviation_percentage,
            assessment_status, anomaly_type, executive_summary_en, executive_summary_ar,
            status, response_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
        """,
        (
            clean_id,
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
    )
    incident_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return incident_id


def get_user_incidents(user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """استرجاع الحوادث التاريخية الخاصة بالمستخدم فقط (عزل كامل بـ user_id)."""
    clean_id = user_id.strip().lower()
    conn = _get_connection()
    rows = conn.execute(
        """
        SELECT incident_id, user_id, created_at, scenario_id, building_id, timestamp,
               actual_kwh, expected_kwh, excess_kwh, deviation_percentage,
               assessment_status, anomaly_type, executive_summary_en, executive_summary_ar, status
        FROM user_incidents
        WHERE user_id = ?
        ORDER BY incident_id DESC
        LIMIT ?
        """,
        (clean_id, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_incident_status(incident_id: int, user_id: str, new_status: str) -> bool:
    """تحديث حالة الحادثة (مثل CONFIRMED_WASTE أو FALSE_ALARM) بعد التحقق من ملكية المستخدم."""
    clean_id = user_id.strip().lower()
    conn = _get_connection()
    cursor = conn.execute(
        "UPDATE user_incidents SET status = ? WHERE incident_id = ? AND user_id = ?",
        (new_status, incident_id, clean_id),
    )
    updated = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return updated


init_auth_and_history_tables()