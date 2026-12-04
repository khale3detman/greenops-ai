import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def run_all_tests():
    # 1. اختبار /health
    res_health = client.get("/health")
    assert res_health.status_code == 200 and res_health.json()["status"] == "ok"
    print("[PASS] GET /health")

    # 2. اختبار /scenarios
    res_scenarios = client.get("/scenarios")
    assert res_scenarios.status_code == 200 and len(res_scenarios.json()["scenarios"]) == 4
    print("[PASS] GET /scenarios (4 scenarios found)")

    # 3. اختبار /timeseries
    res_ts = client.get("/buildings/Rat_education_Denise/timeseries")
    assert res_ts.status_code == 200 and len(res_ts.json()["readings"]) > 0
    print("[PASS] GET /buildings/Rat_education_Denise/timeseries")

    # 4. اختبار /analyze — الحالة 1: scenario_id فقط
    res_s4 = client.post("/analyze", json={"scenario_id": "scenario_04"})
    assert res_s4.status_code == 200 and res_s4.json()["anomaly_type"] == "SEASONAL_PEAK"
    print("[PASS] POST /analyze (scenario_id only -> SEASONAL_PEAK)")

    # 5. اختبار /analyze — الحالة 2: ml_data فقط + Cache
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
    res_ml_1 = client.post("/analyze", json={"ml_data": sample_ml})
    assert res_ml_1.status_code == 200 and res_ml_1.json()["from_cache"] is False
    res_ml_2 = client.post("/analyze", json={"ml_data": sample_ml})
    assert res_ml_2.status_code == 200 and res_ml_2.json()["from_cache"] is True
    print("[PASS] POST /analyze (ml_data only + In-Memory Cache hit)")

    # 6. اختبار /analyze — الحالة 3: إرسال الاتنين معاً (لازم يرفض بـ 400)
    res_both = client.post("/analyze", json={"scenario_id": "scenario_01", "ml_data": sample_ml})
    assert res_both.status_code == 400
    print("[PASS] POST /analyze (both inputs -> 400 rejected)")

    # 7. اختبار /analyze — الحالة 4: عدم إرسال أي واحد (لازم يرفض بـ 400)
    res_none = client.post("/analyze", json={})
    assert res_none.status_code == 400
    print("[PASS] POST /analyze (empty body -> 400 rejected)")

    print("\nALL BACKEND TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_all_tests()