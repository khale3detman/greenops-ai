import hashlib
import inspect
import logging
import sys
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from backend.db_tools import (
    authenticate_user,
    compare_peer_buildings,
    get_building_profile,
    get_building_timeseries,
    get_meter_history,
    get_user_incidents,
    get_weather_context,
    register_user,
    save_user_incident,
    update_incident_status,
)
from backend.scenarios_data import PRECOMPUTED_RESPONSES, SCENARIOS_CATALOG
from shared.schemas import (
    ActionRecommendation,
    AnalysisRequest,
    EvidenceReport,
    GreenOpsAnalysisResponse,
    ImpactSimulatorParams,
    IncidentStatusUpdate,
    InvestigationStep,
    MLAnomalyOutput,
    PeerBenchmarkResult,
    UserLoginRequest,
    UserProfileResponse,
    UserRegisterRequest,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("greenops_backend")

HEURISTIC_EXTREME_HEAT_C = 33.0
HEURISTIC_EXTREME_COLD_C = 5.0
HEURISTIC_PEER_TOLERANCE_PCT = 12.0
HEURISTIC_MINOR_DEVIATION_PCT = 15.0

app = FastAPI(
    title="GreenOps AI — Backend API",
    description="Evidence-Based Autonomous Building Intelligence Backend",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ANALYSIS_CACHE: Dict[str, GreenOpsAnalysisResponse] = {}


@app.get("/")
def root():
    return {"message": "GreenOps AI Backend is running. Visit /docs for API documentation."}


@app.get("/health")
def health_check():
    """فحص جاهزية السيرفر."""
    return {"status": "ok", "service": "GreenOps AI Backend"}


# ==========================================
# 1. مسارات المصادقة والسجل التاريخي (Auth & User Incidents)
# ==========================================
@app.post("/auth/register", response_model=UserProfileResponse)
def api_register_user(payload: UserRegisterRequest):
    """إنشاء حساب مستخدم جديد بكلمة مرور مشفرة."""
    result = register_user(
        user_id=payload.user_id,
        full_name=payload.full_name,
        password=payload.password,
        role=payload.role,
    )
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return UserProfileResponse(**result)


@app.post("/auth/login", response_model=UserProfileResponse)
def api_login_user(payload: UserLoginRequest):
    """التحقق من ID وكلمة المرور وإرجاع بيانات الحساب."""
    user = authenticate_user(user_id=payload.user_id, password=payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid user ID or password")
    return UserProfileResponse(**user)


@app.get("/users/{user_id}/incidents")
def api_list_user_incidents(user_id: str, limit: int = 50):
    """استرجاع السجل التاريخي للحوادث الخاصة بالمستخدم فقط."""
    if user_id.strip().lower() in {"guest", "demo"}:
        return {"user_id": user_id, "incidents": []}
    return {"user_id": user_id.strip().lower(), "incidents": get_user_incidents(user_id, limit=limit)}


@app.patch("/users/{user_id}/incidents/{incident_id}")
def api_update_user_incident(user_id: str, incident_id: int, payload: IncidentStatusUpdate):
    """تحديث حالة حادثة مسجلة بعد التحقق من ملكية user_id."""
    if user_id.strip().lower() != payload.user_id.strip().lower():
        raise HTTPException(status_code=403, detail="User ID mismatch")
    updated = update_incident_status(incident_id=incident_id, user_id=user_id, new_status=payload.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Incident not found for this user")
    return {"updated": True, "incident_id": incident_id, "status": payload.status}


# ==========================================
# 2. مسارات السيناريوهات والسلاسل الزمنية
# ==========================================
@app.get("/scenarios")
def list_scenarios():
    """إرجاع قائمة السيناريوهات الجاهزة."""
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
    تحليل احتياطي حتمي يعتمد على قواعد الطقس والمباني المثيلة في SQLite
    مع التعامل الآمن مع نقص الأدلة دون إصدار أحكام قاطعة غير مدعومة بالبيانات.
    """
    profile = get_building_profile(ml_data.building_id)
    weather = get_weather_context(ml_data.site_id, ml_data.timestamp)
    peers = compare_peer_buildings(ml_data.building_id, ml_data.timestamp)

    temp = weather.get("air_temperature")
    temp_str_en = f"{temp}°C" if temp is not None else "unavailable"
    temp_str_ar = f"{temp}°م" if temp is not None else "غير متوفرة"

    peers_count = peers.get("compared_buildings_count", 0)
    peers_avg = peers.get("peers_avg_deviation_pct", 0.0)
    target_dev = ml_data.deviation_percentage

    missing_en = []
    missing_ar = []
    if temp is None:
        missing_en.append("outdoor weather data")
        missing_ar.append("بيانات الطقس الخارجية")
    if "error" in peers or peers_count == 0:
        missing_en.append("peer building comparison")
        missing_ar.append("بيانات المباني المثيلة")

    is_extreme_weather = (temp is not None) and (
        temp >= HEURISTIC_EXTREME_HEAT_C or temp <= HEURISTIC_EXTREME_COLD_C
    )
    peers_aligned = (peers_count >= 1) and (abs(target_dev - peers_avg) <= HEURISTIC_PEER_TOLERANCE_PCT)

    is_seasonal = (is_extreme_weather and peers_aligned) or (
        (temp is not None) and peers_aligned and target_dev < HEURISTIC_MINOR_DEVIATION_PCT
    )
    is_confirmed_outlier = (
        (peers_count >= 1)
        and (not peers_aligned)
        and (target_dev > peers_avg)
        and (temp is not None)
        and (not is_extreme_weather)
    )

    steps = [
        InvestigationStep(
            step_number=1,
            step_name="Anomaly Evaluated",
            tool_used="ml_anomaly_detector",
            summary_en=f"Recorded {ml_data.actual_kwh} kWh vs {ml_data.expected_kwh} kWh expected (+{target_dev}%).",
            summary_ar=f"تم تسجيل استهلاك {ml_data.actual_kwh} كيلوواط/ساعة مقابل {ml_data.expected_kwh} متوقع (+{target_dev}%).",
        ),
        InvestigationStep(
            step_number=2,
            step_name="Building Profile Retrieved",
            tool_used="get_building_profile",
            summary_en=f"Space usage: {profile.get('sub_primaryspaceusage', ml_data.sub_primaryspaceusage)} ({profile.get('sqm', ml_data.sqm)} sqm).",
            summary_ar=f"تصنيف المبنى: {profile.get('sub_primaryspaceusage', ml_data.sub_primaryspaceusage)} بمساحة {profile.get('sqm', ml_data.sqm)} م².",
        ),
        InvestigationStep(
            step_number=3,
            step_name="Weather Conditions Analyzed",
            tool_used="get_weather_context",
            summary_en=f"Outdoor temperature at {ml_data.timestamp}: {temp_str_en}.",
            summary_ar=f"درجة الحرارة الخارجية عند {ml_data.timestamp}: {temp_str_ar}.",
        ),
        InvestigationStep(
            step_number=4,
            step_name="Peer Building Benchmarking",
            tool_used="compare_peer_buildings",
            summary_en=f"Compared against {peers_count} peer buildings (avg peer deviation: {peers_avg}%, Evidence: {peers.get('evidence_strength', 'LOW')}).",
            summary_ar=f"تمت المقارنة مع {peers_count} مبانٍ مثيلة (متوسط انحراف المثائل: {peers_avg}%، قوة الدليل: {peers.get('evidence_strength', 'LOW')}).",
        ),
    ]

    peer_result = PeerBenchmarkResult(
        site_id=ml_data.site_id,
        building_type=ml_data.sub_primaryspaceusage,
        compared_buildings_count=peers_count,
        target_deviation_pct=target_dev,
        peers_avg_deviation_pct=peers_avg,
        evidence_strength=peers.get("evidence_strength", "LOW"),
        summary_en=f"Target deviation is {target_dev}% vs {peers_avg}% average across {peers_count} peer buildings.",
        summary_ar=f"انحراف المبنى المستهدف {target_dev}% مقابل متوسط {peers_avg}% لـ {peers_count} مبانٍ مثيلة.",
    )

    tariff = 0.15
    co2 = 0.42
    default_rate = 0.20

    if is_seasonal:
        assessment_status = "CONFIRMED"
        anomaly_type = "SEASONAL_PEAK"
        weather_fact_en = (
            f"Outdoor temperature ({temp_str_en}) reflects extreme conditions supporting higher campus demand."
            if is_extreme_weather
            else f"Outdoor temperature was {temp_str_en} while deviation remained minor (+{target_dev}%) and aligned with peers."
        )
        weather_fact_ar = (
            f"درجة الحرارة الخارجية ({temp_str_ar}) تعكس ظروفاً مناخية متطرفة تفسر ارتفاع الحمل."
            if is_extreme_weather
            else f"درجة الحرارة الخارجية كانت {temp_str_ar} مع بقاء الانحراف طفيفاً (+{target_dev}%) ومتوافقاً مع المباني المثيلة."
        )
        evidence = EvidenceReport(
            confirmed_findings_en=[
                f"Consumption ({ml_data.actual_kwh} kWh) tracked peer building trends ({peers_avg}% avg deviation across {peers_count} peers).",
                weather_fact_en,
            ],
            confirmed_findings_ar=[
                f"استهلاك المبنى ({ml_data.actual_kwh} كيلوواط/ساعة) متوافق مع اتجاه {peers_count} مبانٍ مثيلة (متوسط انحراف {peers_avg}%).",
                weather_fact_ar,
            ],
            possible_explanations_en=[
                "Normal seasonal cooling or heating demand shared across similar campus buildings.",
            ],
            possible_explanations_ar=[
                "طلب تبريد أو تدفئة موسمي طبيعي مشترك بين المباني المثيلة في الحرم الجامعي.",
            ],
        )
        summary_en = f"JUSTIFIED SEASONAL PEAK: {ml_data.building_id} aligns with peer baselines ({peers_avg}% avg); no false alarm triggered."
        summary_ar = f"ذروة موسمية مبررة: استهلاك مبنى {ml_data.building_id} متوافق مع المباني المثيلة (متوسط {peers_avg}%) دون إنذار كاذب."
        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="No corrective intervention needed; maintain standard seasonal monitoring.",
                action_ar="لا حاجة لأي إجراء تصحيحي؛ الاستمرار في المراقبة الموسمية القياسية.",
                expected_impact_en="Eliminates false-positive maintenance alerts.",
                expected_impact_ar="يمنع الإنذارات الكاذبة وتدخلات الصيانة غير الضرورية.",
            )
        ]
        sim_params = ImpactSimulatorParams(
            excess_kwh=0.0,
            tariff_rate=tariff,
            co2_factor=co2,
            default_reduction_rate=default_rate,
            potential_energy_savings_kwh=0.0,
            potential_cost_savings=0.0,
            potential_co2_reduction_kg=0.0,
        )

    elif is_confirmed_outlier:
        assessment_status = "CONFIRMED"
        anomaly_type = "TRUE_OPERATIONAL_OUTLIER"
        saved_kwh = round(ml_data.excess_kwh * default_rate, 2)
        evidence = EvidenceReport(
            confirmed_findings_en=[
                f"Actual consumption exceeded baseline by {ml_data.excess_kwh} kWh (+{target_dev}%).",
                f"Isolated spike compared to {peers_count} peer buildings ({peers_avg}% avg deviation) under mild weather ({temp_str_en}).",
            ],
            confirmed_findings_ar=[
                f"تجاوز الاستهلاك الفعلي المعدل الطبيعي بمقدار {ml_data.excess_kwh} كيلوواط/ساعة (+{target_dev}%).",
                f"ارتفاع معزول مقارنة بـ {peers_count} مبانٍ مثيلة (متوسط انحراف {peers_avg}%) في ظل طقس معتدل ({temp_str_ar}).",
            ],
            possible_explanations_en=[
                "Unscheduled HVAC or equipment operation outside normal occupancy patterns.",
                "Thermostat setpoint drift or control schedule override requiring inspection.",
            ],
            possible_explanations_ar=[
                "تشغيل غير مجدول لأنظمة التكييف أو المعدات خارج أوقات الإشغال المعتادة.",
                "انحراف في إعدادات التحكم الحراري يتطلب فحص فريق الصيانة.",
            ],
        )
        summary_en = f"TRUE OPERATIONAL OUTLIER: Isolated {ml_data.excess_kwh} kWh excess (+{target_dev}%) detected in {ml_data.building_id}."
        summary_ar = f"هدر تشغيلي شاذ: تم رصد زيادة معزولة بمقدار {ml_data.excess_kwh} كيلوواط/ساعة (+{target_dev}%) في مبنى {ml_data.building_id}."
        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="Inspect HVAC schedules and active equipment loads during the flagged window.",
                action_ar="فحص جداول تشغيل التكييف والأحمال النشطة خلال الفترة الزمنية المرصودة.",
                expected_impact_en=f"Targeting 20% reduction saves {saved_kwh} kWh per occurrence.",
                expected_impact_ar=f"استهداف خفض 20% يوفر {saved_kwh} كيلوواط/ساعة في كل مرة.",
            )
        ]
        sim_params = ImpactSimulatorParams(
            excess_kwh=ml_data.excess_kwh,
            tariff_rate=tariff,
            co2_factor=co2,
            default_reduction_rate=default_rate,
            potential_energy_savings_kwh=saved_kwh,
            potential_cost_savings=round(saved_kwh * tariff, 2),
            potential_co2_reduction_kg=round(saved_kwh * co2, 2),
        )

    else:
        assessment_status = "PRELIMINARY"
        anomaly_type = None
        saved_kwh = round(ml_data.excess_kwh * default_rate, 2)
        missing_note_en = ", ".join(missing_en) if missing_en else "conclusive contextual alignment"
        missing_note_ar = " و".join(missing_ar) if missing_ar else "تطابق السياق الكامل"
        evidence = EvidenceReport(
            confirmed_findings_en=[
                f"Actual consumption exceeded baseline by {ml_data.excess_kwh} kWh (+{target_dev}%).",
                f"Preliminary assessment only: missing {missing_note_en} prevents conclusive classification.",
            ],
            confirmed_findings_ar=[
                f"تجاوز الاستهلاك الفعلي المعدل الطبيعي بمقدار {ml_data.excess_kwh} كيلوواط/ساعة (+{target_dev}%).",
                f"تقييم مبدئي فقط: نقص {missing_note_ar} يمنع الحسم القاطع لسبب الزيادة ولا يُعد غياب البيانات دليلاً مؤكداً على الهدر.",
            ],
            possible_explanations_en=[
                "Possible unscheduled equipment/HVAC load, or an unrecorded weather/operational event.",
            ],
            possible_explanations_ar=[
                "احتمال وجود تشغيل غير مجدول للمعدات أو التكييف، أو ظرف تشغيلي/مناخي غير مسجل في البيانات.",
            ],
        )
        summary_en = f"PRELIMINARY ASSESSMENT (INSUFFICIENT EVIDENCE): {ml_data.building_id} recorded +{target_dev}% excess ({ml_data.excess_kwh} kWh); verify missing context before intervention."
        summary_ar = f"تقييم مبدئي (أدلة غير كافية): سجل مبنى {ml_data.building_id} زيادة +{target_dev}% ({ml_data.excess_kwh} ك.و.س)؛ يُرجى التحقق من البيانات الناقصة قبل التدخل."
        recommendations = [
            ActionRecommendation(
                priority=1,
                action_en="Verify missing weather/building logs and inspect HVAC schedules before dispatching maintenance.",
                action_ar="التحقق من سجلات الطقس والمبنى الناقصة ومراجعة جداول التكييف قبل إرسال فريق الصيانة.",
                expected_impact_en=f"If confirmed as operational waste, a 20% reduction saves ~{saved_kwh} kWh.",
                expected_impact_ar=f"في حال تأكيد الهدر التشغيلي، خفض 20% يوفر حوالي {saved_kwh} كيلوواط/ساعة.",
            )
        ]
        sim_params = ImpactSimulatorParams(
            excess_kwh=ml_data.excess_kwh,
            tariff_rate=tariff,
            co2_factor=co2,
            default_reduction_rate=default_rate,
            potential_energy_savings_kwh=saved_kwh,
            potential_cost_savings=round(saved_kwh * tariff, 2),
            potential_co2_reduction_kg=round(saved_kwh * co2, 2),
        )

    return GreenOpsAnalysisResponse(
        scenario_id=f"custom_{ml_data.building_id}_{ml_data.timestamp}",
        from_cache=False,
        assessment_status=assessment_status,
        anomaly_type=anomaly_type,
        ml_detection=ml_data,
        investigation_steps=steps,
        peer_benchmark=peer_result,
        evidence=evidence,
        executive_summary_en=summary_en,
        executive_summary_ar=summary_ar,
        recommendations=recommendations,
        simulator_params=sim_params,
    )


@app.post("/analyze", response_model=GreenOpsAnalysisResponse)
async def analyze_anomaly(request: AnalysisRequest):
    """
    نقطة الاتصال الرئيسية للتحليل:
    1. تتحقق من وجود مدخل واحد فقط (إما scenario_id أو ml_data).
    2. تعيد السيناريوهات الجاهزة أو النتائج المخزنة في الـ Cache.
    3. تشغّل LangGraph مع مسار Fallback حتمي وتحفظ النتيجة في سجل user_id إن كان المستخدم مسجلاً.
    """
    if bool(request.scenario_id) == bool(request.ml_data):
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of 'scenario_id' or 'ml_data' (not both and not neither).",
        )

    if request.scenario_id:
        if request.scenario_id in PRECOMPUTED_RESPONSES:
            result = PRECOMPUTED_RESPONSES[request.scenario_id]
            save_user_incident(request.user_id, result.model_dump())
            return result
        raise HTTPException(status_code=404, detail=f"Unknown scenario_id: {request.scenario_id}")

    if request.ml_data is None:
        raise HTTPException(status_code=400, detail="ml_data is required.")

    payload_hash = hashlib.sha256(request.ml_data.model_dump_json().encode("utf-8")).hexdigest()[:16]
    cache_key = f"{request.ml_data.building_id}_{payload_hash}"

    if request.use_cache and cache_key in ANALYSIS_CACHE:
        cached_item = ANALYSIS_CACHE[cache_key].model_copy()
        cached_item.from_cache = True
        save_user_incident(request.user_id, cached_item.model_dump())
        return cached_item

    try:
        from agentic_system.workflow import run_greenops_pipeline

        if inspect.iscoroutinefunction(run_greenops_pipeline):
            raw_result = await run_greenops_pipeline(request.ml_data)
        else:
            raw_result = await run_in_threadpool(run_greenops_pipeline, request.ml_data)
            if inspect.isawaitable(raw_result):
                raw_result = await raw_result

        result = (
            raw_result
            if isinstance(raw_result, GreenOpsAnalysisResponse)
            else GreenOpsAnalysisResponse.model_validate(raw_result)
        )
    except ImportError:
        logger.warning("agentic_system.workflow not integrated yet; using deterministic SQLite fallback.")
        result = _build_dynamic_fallback_analysis(request.ml_data)
    except Exception as exc:
        logger.error(f"Agentic pipeline error ({exc}); using deterministic SQLite fallback.")
        result = _build_dynamic_fallback_analysis(request.ml_data)

    if result.executive_summary_en.startswith("PRELIMINARY ASSESSMENT"):
        result.assessment_status = "PRELIMINARY"
        result.anomaly_type = None

    ANALYSIS_CACHE[cache_key] = result
    save_user_incident(request.user_id, result.model_dump())
    return result