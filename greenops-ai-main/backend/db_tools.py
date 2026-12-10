import sqlite3
from pathlib import Path
from typing import Dict, List, Any

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "shared" / "greenops.db"


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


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