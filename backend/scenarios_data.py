"""
السيناريوهات الأربعة محسوبة من shared/greenops.db (قراءات BDG2) وقت تشغيل السيرفر.
المكتوب باليد هنا هو التواريخ المختارة والنصوص فقط، وكل الأرقام جاية من الداتابيز.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from backend.db_tools import (
    compare_peer_buildings,
    get_building_profile,
    get_meter_history,
    get_weather_context,
)
from shared.schemas import (
    ActionRecommendation,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
)

TARIFF, CO2, RATE = 0.15, 0.42, 0.20

# (id, building, timestamp, type, title_en, title_ar, explanations[(en, ar)], action (en, ar))
CASES = [
    ("scenario_01", "Rat_education_Lee", "2017-04-29 01:00:00", "TRUE_OPERATIONAL_OUTLIER",
     "Scenario 01: Nighttime consumption above expected",
     "السيناريو 01: استهلاك أعلى من المتوقع أثناء الليل",
     [("HVAC or equipment possibly left running overnight.",
       "احتمال استمرار تشغيل التكييف أو المعدات أثناء الليل.")],
     ("Review night shutdown schedules for HVAC, lighting and equipment.",
      "مراجعة جداول الإيقاف الليلي للتكييف والإضاءة والمعدات.")),
    ("scenario_02", "Rat_education_Lee", "2017-09-02 08:00:00", "TRUE_OPERATIONAL_OUTLIER",
     "Scenario 02: High consumption on a weekend",
     "السيناريو 02: استهلاك مرتفع في عطلة نهاية الأسبوع",
     [("Weekday operating schedule possibly active on a weekend.",
       "احتمال تشغيل جدول أيام الدراسة خلال العطلة."),
      ("A weekend event not recorded in the data.",
       "نشاط في العطلة غير مسجل في البيانات.")],
     ("Check the building calendar and weekend operating schedules.",
      "مراجعة جدول أنشطة المبنى وإعدادات التشغيل في العطلات.")),
    ("scenario_03", "Rat_education_Lee", "2017-07-24 18:00:00", "TRUE_OPERATIONAL_OUTLIER",
     "Scenario 03: Large jump above expected in the evening",
     "السيناريو 03: قفزة كبيرة عن المتوقع في المساء",
     [("Cooling or equipment possibly running past normal hours.",
       "احتمال استمرار التبريد أو المعدات بعد المواعيد المعتادة.")],
     ("Inspect evening HVAC schedules and active loads.",
      "فحص جداول التكييف المسائية والأحمال النشطة.")),
    ("scenario_04", "Rat_education_Lee", "2017-04-16 14:00:00", "SEASONAL_PEAK",
     "Scenario 04: High load on a warm day (no false alarm)",
     "السيناريو 04: حمل مرتفع في يوم حار (بدون إنذار كاذب)",
     [("Normal cooling demand on a warm day.", "طلب تبريد طبيعي في يوم حار.")],
     ("No corrective action needed; keep monitoring.", "لا حاجة لإجراء تصحيحي؛ استمرار المراقبة.")),
]


def _severity(deviation):
    return "High" if deviation >= 50 else "Medium" if deviation >= 30 else "Low"


def _reading(building_id, timestamp):
    history = get_meter_history(building_id, timestamp, limit=1)
    if not history or history[-1]["timestamp"] != timestamp:
        raise RuntimeError(f"No reading for {building_id} at {timestamp}")
    return history[-1]


def _same_hour_average(building_id, timestamp, days=30):
    moment = datetime.fromisoformat(timestamp)
    start = str(moment - timedelta(days=days))
    rows = get_meter_history(building_id, timestamp, limit=24 * days + 1)
    values = [r["actual_kwh"] for r in rows
              if start <= r["timestamp"] < timestamp and r["timestamp"][11:] == timestamp[11:]]
    return round(sum(values) / len(values), 1), len(values)


def _build(case):
    sid, bid, ts, kind, _, _, explanations, action = case
    profile = get_building_profile(bid)
    reading = _reading(bid, ts)
    weather = get_weather_context(profile["site_id"], ts)
    peers = compare_peer_buildings(bid, ts)

    actual = round(reading["actual_kwh"], 1)
    expected = round(reading["expected_kwh"], 1)
    excess = round(actual - expected, 1)
    dev = round((reading["actual_kwh"] / reading["expected_kwh"] - 1) * 100, 1)
    temp = weather["air_temperature"]
    count = peers["compared_buildings_count"]
    avg = round(peers["peers_avg_deviation_pct"], 1)
    average, samples = _same_hour_average(bid, ts)
    waste = kind == "TRUE_OPERATIONAL_OUTLIER"

    ml = MLAnomalyOutput(
        building_id=bid, site_id=profile["site_id"],
        sub_primaryspaceusage=profile["sub_primaryspaceusage"], sqm=profile["sqm"],
        timestamp=ts, actual_kwh=actual, expected_kwh=expected, excess_kwh=excess,
        deviation_percentage=dev, severity=_severity(dev),
    )

    raw_steps = [
        ("Reading Evaluated", "ml_anomaly_detector",
         f"{actual} kWh actual vs {expected} kWh expected ({dev:+}%).",
         f"الاستهلاك الفعلي {actual} كيلوواط/ساعة مقابل {expected} متوقع ({dev:+}%)."),
        ("Historical Data Retrieved", "get_meter_history",
         f"Average at the same hour over {samples} previous days: {average} kWh.",
         f"متوسط نفس الساعة خلال {samples} يوم سابق: {average} كيلوواط/ساعة."),
        ("Weather Conditions Analyzed", "get_weather_context",
         f"Outdoor temperature was {temp}°C.",
         f"درجة الحرارة الخارجية كانت {temp}°م."),
        ("Peer Building Benchmarking", "compare_peer_buildings",
         f"{count} peer buildings averaged {avg:+}% from their expected load.",
         f"متوسط انحراف {count} مبانٍ مثيلة عن المتوقع: {avg:+}%."),
    ]
    steps = [InvestigationStep(step_number=i, step_name=n, tool_used=t, summary_en=en, summary_ar=ar)
             for i, (n, t, en, ar) in enumerate(raw_steps, start=1)]

    findings_en = [raw_steps[0][2], raw_steps[2][2], raw_steps[3][2]]
    findings_ar = [raw_steps[0][3], raw_steps[2][3], raw_steps[3][3]]

    if waste:
        summary_en = (f"OPERATIONAL OUTLIER: {bid} used {excess} kWh above expected ({dev:+}%), "
                      f"while peers averaged {avg:+}%.")
        summary_ar = (f"هدر تشغيلي شاذ: مبنى {bid} استهلك {excess} كيلوواط/ساعة فوق المتوقع ({dev:+}%) "
                      f"بينما متوسط المباني المثيلة {avg:+}%.")
        saved = round(excess * RATE, 2)
        impact_en = f"A 20% cut of the excess would save {saved} kWh in this hour."
        impact_ar = f"تقليل 20% من الزيادة يوفر {saved} كيلوواط/ساعة في هذه الساعة."
    else:
        summary_en = (f"JUSTIFIED PEAK: {bid} used {actual} kWh at {temp}°C, close to the expected "
                      f"{expected} kWh ({dev:+}%). No alarm raised.")
        summary_ar = (f"ذروة مبررة: مبنى {bid} استهلك {actual} كيلوواط/ساعة عند {temp}°م، وهو قريب من "
                      f"المتوقع {expected} ({dev:+}%). لا يوجد إنذار.")
        saved = 0.0
        impact_en = "Avoids an unnecessary maintenance visit."
        impact_ar = "يمنع زيارة صيانة غير ضرورية."

    return GreenOpsAnalysisResponse(
        scenario_id=sid, from_cache=True, anomaly_type=kind, ml_detection=ml,
        investigation_steps=steps,
        peer_benchmark=PeerBenchmarkResult(
            site_id=profile["site_id"], building_type=profile["sub_primaryspaceusage"],
            compared_buildings_count=count, target_deviation_pct=dev,
            peers_avg_deviation_pct=avg, evidence_strength=peers["evidence_strength"],
            summary_en=f"This building: {dev:+}%. Peer average: {avg:+}%.",
            summary_ar=f"هذا المبنى: {dev:+}%. متوسط المثائل: {avg:+}%.",
        ),
        evidence=EvidenceReport(
            confirmed_findings_en=findings_en, confirmed_findings_ar=findings_ar,
            possible_explanations_en=[en for en, _ in explanations],
            possible_explanations_ar=[ar for _, ar in explanations],
        ),
        executive_summary_en=summary_en, executive_summary_ar=summary_ar,
        recommendations=[ActionRecommendation(
            priority=1, action_en=action[0], action_ar=action[1],
            expected_impact_en=impact_en, expected_impact_ar=impact_ar)],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=excess if waste else 0.0, tariff_rate=TARIFF, co2_factor=CO2,
            default_reduction_rate=RATE, potential_energy_savings_kwh=saved,
            potential_cost_savings=round(saved * TARIFF, 2),
            potential_co2_reduction_kg=round(saved * CO2, 2),
        ),
    )


PRECOMPUTED_RESPONSES: dict[str, GreenOpsAnalysisResponse] = {case[0]: _build(case) for case in CASES}


def _catalog_entry(case):
    result = PRECOMPUTED_RESPONSES[case[0]]
    d = result.ml_detection
    return {
        "scenario_id": case[0], "title_en": case[4], "title_ar": case[5],
        "description_en": f"{d.actual_kwh} kWh vs {d.expected_kwh} expected ({d.deviation_percentage:+}%) "
                          f"at {d.timestamp[:16]}.",
        "description_ar": f"{d.actual_kwh} كيلوواط/ساعة مقابل {d.expected_kwh} متوقع "
                          f"({d.deviation_percentage:+}%) بتاريخ {d.timestamp[:16]}.",
    }


SCENARIOS_CATALOG = [_catalog_entry(case) for case in CASES]
