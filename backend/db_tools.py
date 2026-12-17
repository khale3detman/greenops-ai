import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.auth import RESERVED_USER_IDS, USER_ID_PATTERN

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("GREENOPS_DB_PATH", str(BASE_DIR / "shared" / "greenops.db")))

PBKDF2_ALGORITHM = "sha256"
PBKDF2_ITERATIONS = 600_000
LEGACY_ITERATIONS_DEFAULT = 100_000
MIN_PASSWORD_LENGTH = 15
MAX_PASSWORD_LENGTH = 128
DEFAULT_USER_ROLE = "Facility Manager"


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


def init_auth_and_history_tables() -> None:
    """إنشاء جداول users و user_incidents وترقية عمود hash_iterations دون إضافة حسابات ثابتة."""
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

        # Migration آمن لو جدول users كان موجود سابقاً بدون عمود hash_iterations
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "hash_iterations" not in cols:
            conn.execute(
                f"ALTER TABLE users ADD COLUMN hash_iterations INTEGER NOT NULL DEFAULT {LEGACY_ITERATIONS_DEFAULT}"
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
        conn.commit()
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


def save_user_incident(user_id: Optional[str], response_dict: Dict[str, Any]) -> Optional[int]:
    """
    حفظ نتيجة التحقيق في السجل الدائم للمستخدم المسجل فقط.
    في وضع Guest (user_id=None أو 'guest') لا يتم الكتابة في قاعدة البيانات.
    """
    if not user_id or user_id.strip().lower() in RESERVED_USER_IDS:
        return None

    clean_id = user_id.strip().lower()
    conn = _get_connection()
    try:
        user_exists = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (clean_id,)).fetchone()
        if not user_exists:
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
        return incident_id
    finally:
        conn.close()


def get_user_incidents(user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """استرجاع الحوادث التاريخية الخاصة بالمستخدم فقط (عزل كامل بـ user_id)."""
    clean_id = user_id.strip().lower()
    conn = _get_connection()
    try:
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
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_incident_status(incident_id: int, user_id: str, new_status: str) -> bool:
    """تحديث حالة الحادثة بعد التحقق من ملكية المستخدم."""
    clean_id = user_id.strip().lower()
    conn = _get_connection()
    try:
        cursor = conn.execute(
            "UPDATE user_incidents SET status = ? WHERE incident_id = ? AND user_id = ?",
            (new_status, incident_id, clean_id),
        )
        updated = cursor.rowcount > 0
        conn.commit()
        return updated
    finally:
        conn.close()