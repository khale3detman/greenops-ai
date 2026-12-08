import json
import sqlite3
import sys
import pandas as pd
from . import config as C

if str(C.ROOT) not in sys.path:
    sys.path.append(str(C.ROOT))
from shared.schemas import MLAnomalyOutput          # العقد مع الفريق


def anomalies_to_records(res, building_id, meta_row):
    """كل ساعة مرفوعة (flag) تتحول لـ MLAnomalyOutput متحقَّق منه بـ pydantic."""
    c = C.COL
    from .anomaly import severity
    sqm = meta_row[c["sqm"]]
    sqm = 0.0 if pd.isna(sqm) else float(sqm)
    recs = []
    for ts, r in res[res["flag"]].iterrows():
        dev = float(r["rel_resid"] * 100)
        rec = MLAnomalyOutput(
            building_id=building_id, site_id=str(meta_row[c["site"]]),
            sub_primaryspaceusage=str(meta_row[c["subusage"]]), sqm=sqm,
            timestamp=ts.strftime("%Y-%m-%d %H:%M:%S"),
            actual_kwh=round(float(r["y"]), 2), expected_kwh=round(float(r["expected"]), 2),
            excess_kwh=round(float(r["y"] - r["expected"]), 2),
            deviation_percentage=round(dev, 1), severity=severity(dev),
        )
        recs.append(rec)
    return recs


def write_json_csv(records, name="anomalies"):
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = [r.model_dump() for r in records]
    (C.OUT_DIR / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(data).to_csv(C.OUT_DIR / f"{name}.csv", index=False)


def write_db(all_results, meta, weather_by_site, db_name="greenops_ml.db"):
    """
    بيعمل DB منفصلة بنفس شكل جداول الـ backend (buildings_meta / meter_readings / weather_data).
    مش بنكتب فوق shared/greenops.db - الدمج يتم بعد اتفاق الفريق.
    """
    c = C.COL
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = C.OUT_DIR / db_name
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE buildings_meta (building_id TEXT PRIMARY KEY, site_id TEXT NOT NULL, "
                "industry TEXT NOT NULL, sub_primaryspaceusage TEXT NOT NULL, sqm REAL NOT NULL)")
    cur.execute("CREATE TABLE meter_readings (id INTEGER PRIMARY KEY AUTOINCREMENT, building_id TEXT NOT NULL, "
                "timestamp TEXT NOT NULL, actual_kwh REAL NOT NULL, expected_kwh REAL NOT NULL)")
    cur.execute("CREATE TABLE weather_data (id INTEGER PRIMARY KEY AUTOINCREMENT, site_id TEXT NOT NULL, "
                "timestamp TEXT NOT NULL, air_temperature REAL NOT NULL)")
    m = meta.set_index(c["building"])
    for bid, res in all_results.items():
        row = m.loc[bid]
        sqm = 0.0 if pd.isna(row[c["sqm"]]) else float(row[c["sqm"]])
        cur.execute("INSERT INTO buildings_meta VALUES (?,?,?,?,?)",
                    (bid, str(row[c["site"]]), str(row[c["usage"]]), str(row[c["subusage"]]), sqm))
        r = res.dropna(subset=["y", "expected"])
        cur.executemany("INSERT INTO meter_readings (building_id,timestamp,actual_kwh,expected_kwh) VALUES (?,?,?,?)",
                        [(bid, ts.strftime("%Y-%m-%d %H:%M:%S"), float(a), float(e))
                         for ts, a, e in zip(r.index, r["y"], r["expected"])])
    for site, w in weather_by_site.items():
        w = w.dropna(subset=["temp"])
        cur.executemany("INSERT INTO weather_data (site_id,timestamp,air_temperature) VALUES (?,?,?)",
                        [(site, ts.strftime("%Y-%m-%d %H:%M:%S"), float(t)) for ts, t in zip(w.index, w["temp"])])
    conn.commit()
    conn.close()
    return path
