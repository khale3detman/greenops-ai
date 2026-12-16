"""
السيناريوهات الأربعة محسوبة من shared/greenops.db (قراءات BDG2 الحقيقية) وقت تشغيل السيرفر.
تغطي 4 حالات مختلفة: هدر ليلي، ذروة موسمية مبررة، قفزة نهارية في مبنى آخر، وحالة أدلة ناقصة (تقييم مبدئي).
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

# (id, building, timestamp, type, is_preliminary, title_en, title_ar, explanations[(en, ar)], action (en, ar))
CASES = [
    (
        "scenario_01",
        "Rat_education_Lee",
        "2017-05-24 02:00:00",
        "TRUE_OPERATIONAL_OUTLIER",
        False,
        "Scenario 01: Nighttime operational waste (Lee)",
        "السيناريو 01: هدر تشغيلي ليلي (مبنى Lee)",
        [
            ("HVAC or lab equipment likely left running after closing hours.",
             "احتمال ترك التكييف المركزي أو أجهزة المعامل تعمل بعد انتهاء مواعيد الدراسة."),
            ("Nighttime shutdown timers may be disabled or misconfigured.",
             "احتمال تعطل أو عدم ضبط مؤقتات الإيقاف الليلي التلقائي."),
        ],
        ("Inspect night shutdown schedules for HVAC, lighting, and lab equipment.",
         "مراجعة جداول الإيقاف الليلي للتكييف والإضاءة وأجهزة المعامل."),
    ),
    (
        "scenario_02",
        "Rat_education_Lee",
        "2017-06-12 14:00:00",
        "SEASONAL_PEAK",
        False,
        "Scenario 02: Justified hot-day peak — no false alarm (Lee)",
        "السيناريو 02: ذروة حر مبررة — بدون إنذار كاذب (مبنى Lee)",
        [
            ("High afternoon heat drove expected cooling demand across the campus.",
             "ارتفاع حرارة الجو وقت الظهيرة تسبب في زيادة طبيعية لأحمال التكييف في الحرم الجامعي."),
        ],
        ("No maintenance action required; continue normal monitoring.",
         "لا حاجة لأي تدخل أو صيانة؛ استمرار المراقبة الطبيعية."),
    ),
    (
        "scenario_03",
        "Rat_education_Theo",
        "2016-09-25 14:00:00",
        "TRUE_OPERATIONAL_OUTLIER",
        False,
        "Scenario 03: Sudden daytime load spike (Theo)",
        "السيناريو 03: قفزة استهلاك نهارية مفاجئة (مبنى Theo)",
        [
            ("Heavy equipment or auxiliary HVAC units turned on simultaneously during mild weather.",
             "تشغيل أحمال ثقيلة أو وحدات تكييف إضافية بشكل مفاجئ رغم اعتدال الجو."),
            ("Unscheduled facility activity or faulty control valve in this building.",
             "وجود نشاط غير مجدول أو عطل في صمامات التحكم داخل هذا المبنى تحديداً."),
        ],
        ("Audit active daytime loads and HVAC zone controls in Rat_education_Theo.",
         "فحص الأحمال النشطة وأنظمة التحكم في التكييف داخل مبنى Rat_education_Theo."),
    ),
    (
        "scenario_04",
        "Rat_education_Kathryn",
        "2016-07-09 15:00:00",
        None,
        True,
        "Scenario 04: Preliminary assessment — missing weather data (Kathryn)",
        "السيناريو 04: تقييم مبدئي — بيانات الطقس ناقصة (مبنى Kathryn)",
        [
            ("Consumption jumped significantly, and peer buildings also rose, suggesting possible hot weather.",
             "الاستهلاك ارتفع بشكل ملحوظ والمباني المثيلة ارتفعت أيضاً، مما قد يشير لارتفاع الحرارة."),
            ("Missing outdoor weather record prevents confirming whether this peak is weather-driven or waste.",
             "غياب سجل الطقس الخارجي يمنع الجزم هل الزيادة بسبب الحر أم هدر تشغيلي."),
        ],
        ("Verify local weather logs for 2016-07-09 15:00 before dispatching maintenance.",
         "التحقق من سجلات الطقس ليوم 2016-07-09 الساعة 15:00 قبل إرسال فريق الصيانة."),
    ),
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
    sid, bid, ts, kind, is_prelim, _, _, explanations, action = case
    profile = get_building_profile(bid)
    reading = _reading(bid, ts)
    weather = get_weather_context(profile["site_id"], ts)
    peers = compare_peer_buildings(bid, ts)

    actual = round(reading["actual_kwh"], 1)
    expected = round(reading["expected_kwh"], 1)
    excess = round(actual - expected, 1)
    dev = round((reading["actual_kwh"] / reading["expected_kwh"] - 1) * 100, 1)
    temp = weather.get("air_temperature")
    count = peers["compared_buildings_count"]
    avg = round(peers["peers_avg_deviation_pct"], 1)
    average, samples = _same_hour_average(bid, ts)
    waste = (kind == "TRUE_OPERATIONAL_OUTLIER") or is_prelim

    ml = MLAnomalyOutput(
        building_id=bid, site_id=profile["site_id"],
        sub_primaryspaceusage=profile["sub_primaryspaceusage"], sqm=profile["sqm"],
        timestamp=ts, actual_kwh=actual, expected_kwh=expected, excess_kwh=excess,
        deviation_percentage=dev, severity=_severity(dev),
    )

    if temp is not None:
        weather_en = (
            f"Outdoor temperature was {temp}°C (mild weather does not explain this jump)."
            if waste else f"Outdoor temperature reached {temp}°C, explaining higher cooling demand."
        )
        weather_ar = (
            f"درجة الحرارة بالخارج كانت {temp}°م (جو معتدل لا يبرر هذه القفزة)."
            if waste else f"درجة الحرارة بالخارج وصلت إلى {temp}°م، مما يفسر زيادة التكييف."
        )
    else:
        weather_en = "Weather record is missing for this hour; temperature impact cannot be verified."
        weather_ar = "سجل الطقس غير متاح لهذه الساعة؛ لا يمكن التحقق من تأثير حرارة الجو."

    raw_steps = [
        ("Reading Evaluated", "ml_anomaly_detector",
         f"Building used {actual} kWh vs {expected} kWh expected ({dev:+}%).",
         f"المبنى استهلك {actual} ك.و.س مقابل {expected} ك.و.س متوقع ({dev:+}%)."),
        ("Historical Data Retrieved", "get_meter_history",
         f"Typical consumption at this hour over the past {samples} days: {average} kWh.",
         f"الاستهلاك المعتاد في نفس الساعة خلال آخر {samples} يوم: {average} ك.و.س."),
        ("Weather Conditions Analyzed", "get_weather_context", weather_en, weather_ar),
        ("Peer Building Benchmarking", "compare_peer_buildings",
         f"{count} similar campus buildings averaged {avg:+}% from their expected load.",
         f"متوسط انحراف {count} مبانٍ جامعية مثيلة عن المتوقع: {avg:+}%."),
    ]
    steps = [InvestigationStep(step_number=i, step_name=n, tool_used=t, summary_en=en, summary_ar=ar)
             for i, (n, t, en, ar) in enumerate(raw_steps, start=1)]

    findings_en = [raw_steps[0][2], raw_steps[2][2], raw_steps[3][2]]
    findings_ar = [raw_steps[0][3], raw_steps[2][3], raw_steps[3][3]]

    if is_prelim:
        summary_en = (
            f"PRELIMINARY ASSESSMENT (incomplete evidence): {bid} used {excess} kWh above expected ({dev:+}%), "
            f"but weather data is missing. Verify local weather conditions before taking action."
        )
        summary_ar = (
            f"تقييم مبدئي (أدلة غير مكتملة): مبنى {bid} استهلك {excess} ك.و.س زيادة عن المتوقع ({dev:+}%)، "
            f"لكن بيانات الطقس ناقصة. يرجى التحقق من حالة الجو أولاً قبل أي إجراء."
        )
        saved = round(excess * RATE, 2)
        impact_en = f"If waste is confirmed after checking weather, a 20% cut saves {saved} kWh/hr."
        impact_ar = f"في حال تأكيد الهدر بعد فحص الطقس، تقليل 20% من الزيادة يوفر {saved} ك.و.س/ساعة."
    elif waste:
        summary_en = (
            f"OPERATIONAL WASTE CONFIRMED: {bid} used {excess} kWh above normal ({dev:+}%), "
            f"while similar campus buildings averaged {avg:+}%. Review active equipment and HVAC."
        )
        summary_ar = (
            f"هدر تشغيلي مؤكد: مبنى {bid} استهلك {excess} ك.و.س زيادة عن الطبيعي ({dev:+}%) "
            f"بينما المباني المثيلة في الجامعة سجلت {avg:+}%. يرجى مراجعة الأجهزة والتكييف."
        )
        saved = round(excess * RATE, 2)
        impact_en = f"Cutting 20% of this excess saves {saved} kWh (${round(saved * TARIFF, 2)}/hr)."
        impact_ar = f"تقليل 20% من هذه الزيادة يوفر {saved} ك.و.س (حوالي ${round(saved * TARIFF, 2)}/ساعة)."
    else:
        summary_en = (
            f"NO WASTE (JUSTIFIED SEASONAL PEAK): {bid} used {actual} kWh at {temp}°C ({dev:+}%), "
            f"aligned with peer buildings ({avg:+}%). False alarm avoided."
        )
        summary_ar = (
            f"لا يوجد هدر (ذروة موسمية مبررة): مبنى {bid} استهلك {actual} ك.و.س عند حرارة {temp}°م ({dev:+}%)، "
            f"بالتوازي مع المباني المثيلة ({avg:+}%). تم منع إنذار كاذب."
        )
        saved = 0.0
        impact_en = "Avoids an unnecessary maintenance dispatch."
        impact_ar = "يمنع إرسال فريق صيانة بدون داعي."

    return GreenOpsAnalysisResponse(
        scenario_id=sid,
        from_cache=True,
        assessment_status="PRELIMINARY" if is_prelim else "CONFIRMED",
        anomaly_type=None if is_prelim else kind,
        ml_detection=ml,
        investigation_steps=steps,
        peer_benchmark=PeerBenchmarkResult(
            site_id=profile["site_id"], building_type=profile["sub_primaryspaceusage"],
            compared_buildings_count=count, target_deviation_pct=dev,
            peers_avg_deviation_pct=avg, evidence_strength=peers["evidence_strength"],
            summary_en=f"This building: {dev:+}% vs peer buildings average: {avg:+}%.",
            summary_ar=f"هذا المبنى: {dev:+}% مقابل متوسط المباني المثيلة: {avg:+}%.",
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
        "scenario_id": case[0], "title_en": case[5], "title_ar": case[6],
        "description_en": f"{d.actual_kwh} kWh vs {d.expected_kwh} expected ({d.deviation_percentage:+}%) "
                          f"at {d.timestamp[:16]}.",
        "description_ar": f"{d.actual_kwh} ك.و.س مقابل {d.expected_kwh} متوقع "
                          f"({d.deviation_percentage:+}%) بتاريخ {d.timestamp[:16]}.",
    }


SCENARIOS_CATALOG = [_catalog_entry(case) for case in CASES]