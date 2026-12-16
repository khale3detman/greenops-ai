import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from fastapi.testclient import TestClient
from backend.db_tools import _get_connection
from backend.main import app

client = TestClient(app)


def _cleanup_test_user(uid: str = "tmp_test_user"):
    conn = _get_connection()
    conn.execute("DELETE FROM user_incidents WHERE user_id = ?", (uid,))
    conn.execute("DELETE FROM users WHERE user_id = ?", (uid,))
    conn.commit()
    conn.close()


def run_all_tests():
    _cleanup_test_user()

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

    # 4. اختبار /analyze — scenario_04 (PRELIMINARY & anomaly_type=None)
    res_s4 = client.post("/analyze", json={"scenario_id": "scenario_04"})
    assert res_s4.status_code == 200
    assert res_s4.json()["assessment_status"] == "PRELIMINARY"
    assert res_s4.json()["anomaly_type"] is None
    print("[PASS] POST /analyze (scenario_04 -> PRELIMINARY & anomaly_type=None)")

    # 5. اختبار /analyze — ml_data فقط + Cache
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

    # 6. اختبار المدخلات الخاطئة (400)
    assert client.post("/analyze", json={"scenario_id": "scenario_01", "ml_data": sample_ml}).status_code == 400
    assert client.post("/analyze", json={}).status_code == 400
    print("[PASS] POST /analyze (invalid payloads -> 400 rejected)")

    # 7. اختبار تسجيل الدخول (Login)
    assert client.post("/auth/login", json={"user_id": "khaled", "password": "wrong"}).status_code == 401
    r_login = client.post("/auth/login", json={"user_id": "khaled", "password": "voltix123"})
    assert r_login.status_code == 200 and r_login.json()["user_id"] == "khaled"
    print("[PASS] POST /auth/login (401 invalid, 200 valid)")

    # 8. اختبار تسجيل حساب وحفظ الحوادث والعزل بين المستخدمين ووضع Guest
    r_reg = client.post("/auth/register", json={
        "user_id": "tmp_test_user",
        "full_name": "Temp Test",
        "password": "pass123",
    })
    assert r_reg.status_code == 200

    client.post("/analyze", json={"scenario_id": "scenario_01", "user_id": "tmp_test_user"})
    inc_tmp = client.get("/users/tmp_test_user/incidents").json()["incidents"]
    assert len(inc_tmp) == 1
    inc_id = inc_tmp[0]["incident_id"]

    # Guest لا يخزن في الداتابيز
    client.post("/analyze", json={"scenario_id": "scenario_02", "user_id": "guest"})
    assert len(client.get("/users/guest/incidents").json()["incidents"]) == 0

    # مستخدم آخر لا يملك تعديل حادثة غيره (404)
    assert client.patch(
        f"/users/voltix/incidents/{inc_id}",
        json={"user_id": "voltix", "status": "FALSE_ALARM"},
    ).status_code == 404

    r_patch = client.patch(
        f"/users/tmp_test_user/incidents/{inc_id}",
        json={"user_id": "tmp_test_user", "status": "CONFIRMED_WASTE"},
    )
    assert r_patch.status_code == 200 and r_patch.json()["status"] == "CONFIRMED_WASTE"
    print("[PASS] Register, Persistent History, Guest isolation & Cross-user protection")

    _cleanup_test_user()
    print("\nALL BACKEND TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_all_tests()