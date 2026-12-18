import hashlib
import inspect
import logging
import math
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from backend.auth import (
    TokenValidationError,
    create_access_token,
    get_auth_secret,
    verify_access_token,
)
from backend.db_tools import (
    BDG2_SOURCE_ID,
    compute_severity,
    get_candidate_readings,
    get_point_reading,
    authenticate_user,
    build_custom_ml_source_id,
    compare_peer_buildings,
    get_building_profile,
    get_building_timeseries,
    get_meter_history,
    get_user_incidents,
    get_weather_context,
    init_auth_and_history_tables,
    register_user,
    save_user_incident,
    update_incident_status,
)
from backend.scenarios_data import PRECOMPUTED_RESPONSES, SCENARIOS_CATALOG
from shared.schemas import (
    ActionRecommendation,
    AnalysisRequest,
    AnalyzePointRequest,
    AuthTokenResponse,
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


def _get_cors_origins() -> List[str]:
    raw = os.getenv("GREENOPS_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
    return [origin.strip() for origin in raw.split(",") if origin.strip() and origin.strip() != "*"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    # يوقف تشغيل السيرفر فوراً إذا لم يُضبط GREENOPS_AUTH_SECRET
    get_auth_secret()
    init_auth_and_history_tables()
    yield


app = FastAPI(
    title="GreenOps AI — Backend API",
    description="Evidence-Based Autonomous Building Intelligence Backend",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

ANALYSIS_CACHE: Dict[str, GreenOpsAnalysisResponse] = {}


# ==========================================
# أدوات التحقق من الهوية عبر Bearer Token فقط
# ==========================================
def _extract_bearer_token(authorization: str) -> str:
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise HTTPException(
            status_code=401,
            detail="Invalid Authorization header. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1]


def get_optional_user_id(authorization: Optional[str] = Header(default=None)) -> Optional[str]:
    """
    - لا يوجد Authorization header: وضع Guest (يرجع None).
    - Token صحيح: يرجع user_id من التوكن الموقّع.
    - Header فاضي أو Token مزيف أو منتهي: 401 (لا يوجد تحويل صامت لـ Guest).
    """
    if authorization is None:
        return None
    token = _extract_bearer_token(authorization)
    try:
        claims = verify_access_token(token)
    except TokenValidationError as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    return claims["user_id"]


def require_current_user_id(authorization: Optional[str] = Header(default=None)) -> str:
    """للمسارات المحمية: Token صالح إجباري وإلا 401."""
    if authorization is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = _extract_bearer_token(authorization)
    try:
        claims = verify_access_token(token)
    except TokenValidationError as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    return claims["user_id"]


@app.get("/")
def root():
    return {"message": "GreenOps AI Backend is running. Visit /docs for API documentation."}


@app.get("/health")
def health_check():
    """فحص جاهزية السيرفر."""
    return {"status": "ok", "service": "GreenOps AI Backend"}


# ==========================================
# 1. مسارات المصادقة والسجل التاريخي (Auth & /users/me/incidents)
# ==========================================
@app.post("/auth/register", response_model=AuthTokenResponse)
def api_register_user(payload: UserRegisterRequest):
    """إنشاء حساب مستخدم جديد (صلاحية يحددها Backend) وإصدار Access Token صالح 8 ساعات."""
    result = register_user(
        user_id=payload.user_id,
        full_name=payload.full_name,
        password=payload.password,
    )
    if "error" in result:
        status_code = 409 if "already exists" in result["error"].lower() else 400
        raise HTTPException(status_code=status_code, detail=result["error"])

    token, expires_at = create_access_token(result["user_id"])
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        expires_at=expires_at,
        user=UserProfileResponse(**result),
    )


@app.post("/auth/login", response_model=AuthTokenResponse)
def api_login_user(payload: UserLoginRequest):
    """التحقق من الهوية وإصدار Access Token موقّع بـ HMAC-SHA256."""
    user = authenticate_user(user_id=payload.user_id, password=payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid user ID or password")

    token, expires_at = create_access_token(user["user_id"])
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        expires_at=expires_at,
        user=UserProfileResponse(**user),
    )


@app.get("/users/me/incidents")
def api_list_my_incidents(
    limit: int = Query(default=50, ge=1, le=200),
    current_user_id: str = Depends(require_current_user_id),
):
    """استرجاع السجل التاريخي للحوادث الخاصة بالمستخدم الموثّق فقط."""
    return {
        "user_id": current_user_id,
        "incidents": get_user_incidents(current_user_id, limit=limit),
    }


@app.patch("/users/me/incidents/{incident_id}")
def api_update_my_incident(
    incident_id: int,
    payload: IncidentStatusUpdate,
    current_user_id: str = Depends(require_current_user_id),
):
    """تحديث حالة حادثة مملوكة للمستخدم الموثّق فقط (غير المملوكة تعيد 404)."""
    updated = update_incident_status(
        incident_id=incident_id,
        user_id=current_user_id,
        new_status=payload.status,
    )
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


@app.get("/buildings/{building_id}/candidate-readings")
def building_candidate_readings(
    building_id: str,
    limit: int = Query(default=10, ge=1, le=50),
    min_dev_pct: float = Query(default=15.0, ge=0.0, le=1000.0),
    min_excess_kwh: float = Query(default=10.0, ge=0.0, le=100000.0),
    min_gap_hours: int = Query(default=24, ge=0, le=168),
):
    """????? ?????? ????? ?????? ?????? ??????? (Feature 2: Choose a Reading)."""
    result = get_candidate_readings(
        building_id=building_id,
        limit=limit,
        min_dev_pct=min_dev_pct,
        min_excess_kwh=min_excess_kwh,
        min_gap_hours=min_gap_hours,
    )
    if result is None:
        raise HTTPException(status_code=404, detail=f"No readings found for building '{building_id}'")
    return result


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


async def _execute_ml_analysis(
    ml_data: MLAnomalyOutput,
    source_id: str,
    current_user_id: Optional[str],
    use_cache: bool = True,
) -> GreenOpsAnalysisResponse:
    """????? ????? ML ?? Cache ?Pipeline ?Fallback ???? ??????? ??? source_id ????? ???????."""
    payload_hash = hashlib.sha256(ml_data.model_dump_json().encode("utf-8")).hexdigest()[:16]
    cache_key = f"{ml_data.building_id}_{payload_hash}"

    if use_cache and cache_key in ANALYSIS_CACHE:
        cached_item = ANALYSIS_CACHE[cache_key].model_copy()
        cached_item.from_cache = True
        save_user_incident(current_user_id, cached_item.model_dump(), source_id=source_id)
        return cached_item

    try:
        from agentic_system.workflow import run_greenops_pipeline

        if inspect.iscoroutinefunction(run_greenops_pipeline):
            raw_result = await run_greenops_pipeline(ml_data)
        else:
            raw_result = await run_in_threadpool(run_greenops_pipeline, ml_data)
            if inspect.isawaitable(raw_result):
                raw_result = await raw_result

        result = (
            raw_result
            if isinstance(raw_result, GreenOpsAnalysisResponse)
            else GreenOpsAnalysisResponse.model_validate(raw_result)
        )
    except ImportError:
        logger.warning("agentic_system.workflow not integrated yet; using deterministic SQLite fallback.")
        result = _build_dynamic_fallback_analysis(ml_data)
    except Exception as exc:
        logger.error(f"Agentic pipeline error ({exc}); using deterministic SQLite fallback.")
        result = _build_dynamic_fallback_analysis(ml_data)

    if result.anomaly_type == "UNCERTAIN" or result.executive_summary_en.startswith("PRELIMINARY ASSESSMENT"):
        result.assessment_status = "PRELIMINARY"
        result.anomaly_type = None

    ANALYSIS_CACHE[cache_key] = result
    save_user_incident(current_user_id, result.model_dump(), source_id=source_id)
    return result


@app.post("/analyze", response_model=GreenOpsAnalysisResponse)
async def analyze_anomaly(
    request: AnalysisRequest,
    current_user_id: Optional[str] = Depends(get_optional_user_id),
):
    """
    ???? ??????? ???????? ???????:
    - ???? Token: ??? Guest (?? ??? ??? ???????).
    - Token ????: ??? ??????? user_id ??? ???? ??????? ?? ????.
    - Token ??? ???? ?? ?????: 401 Unauthorized.
    """
    if bool(request.scenario_id) == bool(request.ml_data):
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of 'scenario_id' or 'ml_data' (not both and not neither).",
        )

    if request.scenario_id:
        if request.scenario_id in PRECOMPUTED_RESPONSES:
            result = PRECOMPUTED_RESPONSES[request.scenario_id]
            save_user_incident(current_user_id, result.model_dump(), source_id=BDG2_SOURCE_ID)
            return result
        raise HTTPException(status_code=404, detail=f"Unknown scenario_id: {request.scenario_id}")

    if request.ml_data is None:
        raise HTTPException(status_code=400, detail="ml_data is required.")

    custom_source_id = build_custom_ml_source_id(request.ml_data.model_dump())
    return await _execute_ml_analysis(
        ml_data=request.ml_data,
        source_id=custom_source_id,
        current_user_id=current_user_id,
        use_cache=request.use_cache,
    )


@app.post("/analyze-point", response_model=GreenOpsAnalysisResponse)
async def analyze_point(
    request: AnalyzePointRequest,
    current_user_id: Optional[str] = Depends(get_optional_user_id),
):
    """
    ????? ???? ?????? ?? ????? ??????? ?? ????? ???????? ??????? (Feature 3):
    - ?????? building_id ? timestamp ???? ??????? ???? ??????? ?metadata ?? SQLite.
    - ???? ??????? ???????? ?????? ??? source_id='bdg2:v1' ???? ??????? ?? ?????? BDG2.
    - ???? ???????? ??????? (actual_kwh <= expected_kwh) ?? 422.
    """
    building_id = request.building_id.strip()
    timestamp = request.timestamp.strip()
    if not building_id or not timestamp:
        raise HTTPException(status_code=422, detail="building_id and timestamp must be non-empty.")

    row = get_point_reading(building_id, timestamp)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"No reading found for building '{building_id}' at '{timestamp}'.",
        )
    if row.get("site_id") is None or row.get("sub_primaryspaceusage") is None or row.get("sqm") is None:
        raise HTTPException(
            status_code=404,
            detail=f"Building metadata not found for '{building_id}'.",
        )

    actual_raw = row.get("actual_kwh")
    expected_raw = row.get("expected_kwh")
    if actual_raw is None or expected_raw is None:
        raise HTTPException(status_code=422, detail="Selected reading has missing consumption values.")

    actual_val = float(actual_raw)
    expected_val = float(expected_raw)
    if not (math.isfinite(actual_val) and math.isfinite(expected_val)):
        raise HTTPException(status_code=422, detail="Selected reading has non-finite consumption values.")
    if expected_val <= 0:
        raise HTTPException(status_code=422, detail="Selected reading has non-positive expected_kwh.")
    if actual_val <= expected_val:
        raise HTTPException(
            status_code=422,
            detail="Selected reading is not an anomaly (actual_kwh <= expected_kwh); choose a point above expected consumption.",
        )

    excess_kwh = round(actual_val - expected_val, 2)
    deviation_pct = round(((actual_val - expected_val) / expected_val) * 100.0, 2)
    ml_data = MLAnomalyOutput(
        building_id=row["building_id"],
        site_id=row["site_id"],
        sub_primaryspaceusage=row["sub_primaryspaceusage"],
        sqm=float(row["sqm"]),
        timestamp=row["timestamp"],
        actual_kwh=round(actual_val, 2),
        expected_kwh=round(expected_val, 2),
        excess_kwh=excess_kwh,
        deviation_percentage=deviation_pct,
        severity=compute_severity(deviation_pct),
    )

    return await _execute_ml_analysis(
        ml_data=ml_data,
        source_id=BDG2_SOURCE_ID,
        current_user_id=current_user_id,
        use_cache=request.use_cache,
    )
