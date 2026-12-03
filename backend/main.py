import sys
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from backend.db_tools import (
    compare_peer_buildings,
    get_building_profile,
    get_building_timeseries,
    get_meter_history,
    get_weather_context,
)
from backend.scenarios_data import PRECOMPUTED_RESPONSES, SCENARIOS_CATALOG
from shared.schemas import (
    ActionRecommendation,
    AnalysisRequest,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
)

app = FastAPI(
    title="GreenOps AI — Backend API",
    description="Evidence-Based Autonomous Building Intelligence Backend",
    version="1.0.0",
)

# تفعيل CORS للسماح لواجهة Streamlit بالاتصال بالسيرفر
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ذاكرة مؤقتة سريعة (In-Memory Cache) لتجنب تكرار استهلاك API Tokens
ANALYSIS_CACHE: Dict[str, GreenOpsAnalysisResponse] = {}


@app.get("/")
def root():
    return {"message": "GreenOps AI Backend is running. Visit /docs for API documentation."}


@app.get("/health")
def health_check():
    """يستخدم لتصحية السيرفر على Render ومراقبته عبر UptimeRobot."""
    return {"status": "ok", "service": "GreenOps AI Backend"}


@app.get("/scenarios")
def list_scenarios():
    """إرجاع قائمة السيناريوهات الثلاثة الجاهزة للمحكمين."""
    return {"scenarios": SCENARIOS_CATALOG}


@app.get("/buildings/{building_id}/timeseries")
def building_timeseries(building_id: str):
    """إرجاع السلسلة الزمنية للاستهلاك الفعلي والمتوقع لرسمها في Streamlit."""
    data = get_building_timeseries(building_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"No readings found for building '{building_id}'")
    return {"building_id": building_id, "readings": data}


def _build_dynamic_fallback_analysis(ml_data: MLAnomalyOutput) -> GreenOpsAnalysisResponse:
    """
    تحليل احتياطي يعتمد على أدوات SQLite الحقيقية في حال عدم ربط الـ LLM بعد
    أو حدوث Rate Limit من مزود الذكاء الاصطناعي.
    """
    profile = get_building_profile(ml_data.building_id)
    history = get_meter_history(ml_data.building_id, ml_data.timestamp, limit=6)
    weather = get_weather_context(ml_data.site_id, ml_data.timestamp)
    peers = compare_peer_buildings(ml_data.building_id, ml_data.timestamp)

    temp = weather.get("air_temperature")
    temp_str_en = f"{temp}°C" if temp is not None else "unavailable"
    temp_str_ar = f"{temp}°م" if temp is not None else "غير متوفرة"

    steps = [
        InvestigationStep(
            step_number=1,
            step_name="Anomaly Detected",
            tool_used="ml_anomaly_detector",
            summary_en=f"Detected {ml_data.actual_kwh} kWh vs {ml_data.expected_kwh} kWh expected (+{ml_data.deviation_percentage}%).",
            summary_ar=f"تم رصد استهلاك {ml_data.actual_kwh} كيلوواط/ساعة مقابل {ml_data.expected_kwh} متوقع (+{ml_data.deviation_percentage}%).",
        ),
        InvestigationStep(
            step_number=2,
            step_name="Historical Data Retrieved",
            tool_used="get_meter_history",
            summary_en=f"Retrieved {len(history)} recent hourly meter records for {ml_data.building_id}.",
            summary_ar=f"تمت مراجعة آخر {len(history)} قراءات ساعية للمبنى {ml_data.building_id}.",
        ),
        InvestigationStep(
            step_number=3,
            step_name="Weather Conditions Analyzed",
            tool_used="get_weather_context",
            summary_en=f"Outdoor temperature at site '{ml_data.site_id}' was {temp_str_en}.",
            summary_ar=f"درجة الحرارة الخارجية في الموقع '{ml_data.site_id}' كانت {temp_str_ar}.",
        ),
        InvestigationStep(
            step_number=4,
            step_name="Peer Building Benchmarking",
            tool_used="compare_peer_buildings",
            summary_en=f"Compared against {peers.get('compared_buildings_count', 0)} peer buildings (Evidence: {peers.get('evidence_strength', 'LOW')}).",
            summary_ar=f"تمت المقارنة مع {peers.get('compared_buildings_count', 0)} مبانٍ مثيلة (قوة الدليل: {peers.get('evidence_strength', 'LOW')}).",
        ),
    ]

    peer_result = PeerBenchmarkResult(
        site_id=ml_data.site_id,
        building_type=ml_data.sub_primaryspaceusage,
        compared_buildings_count=peers.get("compared_buildings_count", 0),
        target_deviation_pct=ml_data.deviation_percentage,
        peers_avg_deviation_pct=peers.get("peers_avg_deviation_pct", 0.0),
        evidence_strength=peers.get("evidence_strength", "LOW"),
        summary_en=f"Target deviation is {ml_data.deviation_percentage}% vs {peers.get('peers_avg_deviation_pct', 0.0)}% for peer buildings.",
        summary_ar=f"انحراف المبنى المستهدف {ml_data.deviation_percentage}% مقابل {peers.get('peers_avg_deviation_pct', 0.0)}% للمباني المثيلة.",
    )

    tariff = 0.15
    co2 = 0.42
    default_rate = 0.20
    saved_kwh = round(ml_data.excess_kwh * default_rate, 2)

    return GreenOpsAnalysisResponse(
        scenario_id=f"custom_{ml_data.building_id}_{ml_data.timestamp}",
        from_cache=False,
        ml_detection=ml_data,
        investigation_steps=steps,
        peer_benchmark=peer_result,
        evidence=EvidenceReport(
            confirmed_findings_en=[
                f"Actual consumption exceeded baseline by {ml_data.excess_kwh} kWh (+{ml_data.deviation_percentage}%).",
                f"Building space type confirmed as {profile.get('sub_primaryspaceusage', ml_data.sub_primaryspaceusage)}.",
            ],
            confirmed_findings_ar=[
                f"تجاوز الاستهلاك الفعلي المعدل الطبيعي بمقدار {ml_data.excess_kwh} كيلوواط/ساعة (+{ml_data.deviation_percentage}%).",
                f"تصنيف المبنى المؤكد هو {profile.get('sub_primaryspaceusage', ml_data.sub_primaryspaceusage)}.",
            ],
            possible_explanations_en=[
                "Unscheduled HVAC or equipment operation outside normal occupancy patterns.",
                "Control setpoint drift requiring facility inspection.",
            ],
            possible_explanations_ar=[
                "تشغيل غير مجدول لأنظمة التكييف أو المعدات خارج أوقات الإشغال المعتادة.",
                "انحراف في إعدادات التحكم الحراري يتطلب فحص فريق الصيانة.",
            ],
        ),
        executive_summary_en=f"Anomaly detected in {ml_data.building_id} with {ml_data.excess_kwh} kWh excess usage.",
        executive_summary_ar=f"تم اكتشاف استهلاك غير طبيعي في مبنى {ml_data.building_id} بزيادة قدرها {ml_data.excess_kwh} كيلوواط/ساعة.",
        recommendations=[
            ActionRecommendation(
                priority=1,
                action_en="Inspect HVAC schedules and active equipment loads during the flagged window.",
                action_ar="فحص جداول تشغيل التكييف والأحمال النشطة خلال الفترة المرصودة.",
                expected_impact_en=f"Targeting 20% reduction saves {saved_kwh} kWh per occurrence.",
                expected_impact_ar=f"استهداف خفض 20% يوفر {saved_kwh} كيلوواط/ساعة في كل مرة.",
            )
        ],
        simulator_params=ImpactSimulatorParams(
            excess_kwh=ml_data.excess_kwh,
            tariff_rate=tariff,
            co2_factor=co2,
            default_reduction_rate=default_rate,
            potential_energy_savings_kwh=saved_kwh,
            potential_cost_savings=round(saved_kwh * tariff, 2),
            potential_co2_reduction_kg=round(saved_kwh * co2, 2),
        ),
    )


@app.post("/analyze", response_model=GreenOpsAnalysisResponse)
def analyze_anomaly(request: AnalysisRequest):
    """
    نقطة الاتصال الرئيسية للتحليل:
    1. إذا تم طلب سيناريو جاهز، يرجع فوراً.
    2. إذا تم إرسال بيانات ML جديدة، يفحص الـ In-Memory Cache أولاً.
    3. يشغّل مسار التحقيق (ويرتبط لاحقاً بدالة LangGraph من agentic_system).
    """
    # 1. التحقق من السيناريوهات الجاهزة
    if request.scenario_id:
        if request.scenario_id in PRECOMPUTED_RESPONSES:
            return PRECOMPUTED_RESPONSES[request.scenario_id]
        raise HTTPException(status_code=404, detail=f"Unknown scenario_id: {request.scenario_id}")

    # 2. التحقق من وجود بيانات ML مرسلة
    if not request.ml_data:
        raise HTTPException(status_code=400, detail="Provide either 'scenario_id' or 'ml_data'.")

    cache_key = f"{request.ml_data.building_id}_{request.ml_data.timestamp}"

    # 3. التحقق من الـ In-Memory Cache
    if request.use_cache and cache_key in ANALYSIS_CACHE:
        cached_item = ANALYSIS_CACHE[cache_key].model_copy()
        cached_item.from_cache = True
        return cached_item

    # 4. تشغيل التحليل (هنا زميلك بتاع Agents هيربط دالة run_greenops_pipeline لاحقاً)
    result = _build_dynamic_fallback_analysis(request.ml_data)

    # تخزين النتيجة في الذاكرة المؤقتة
    ANALYSIS_CACHE[cache_key] = result
    return result