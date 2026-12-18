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


def _normalize_api_response(response: GreenOpsAnalysisResponse) -> GreenOpsAnalysisResponse:
    """Normalize internal pipeline UNCERTAIN outcome to the public API PRELIMINARY contract."""
    if response.anomaly_type == "UNCERTAIN" or response.executive_summary_en.startswith("PRELIMINARY ASSESSMENT"):
        response.assessment_status = "PRELIMINARY"
        response.anomaly_type = None
    return response


def _build_dynamic_fallback_analysis(ml_data: MLAnomalyOutput) -> GreenOpsAnalysisResponse:
    """
    ????? ??????? ???? ???? LLM ???? ??????? ??? ?? ??????? ??????? ???????
    ?????? ?? agentic_system (??? ?? ??? ??????? ??????? ????? ????????)?
    ????? ????? ???????? ??????? ????????? ?? ???? ??? Agent.
    """
    from agentic_system import config as agent_config
    from agentic_system.analysis import final_decision_node
    from agentic_system.investigation import (
        conditional_investigation_node,
        initial_investigation_node,
    )
    from agentic_system.reporting import finalize, output_validation_node
    from agentic_system.validation import evidence_validation_node

    state: Dict = {"ml_data": ml_data}
    state.update(initial_investigation_node(state))
    state.update(evidence_validation_node(state))

    max_rounds = max(0, int(agent_config.MAX_INVESTIGATION_ROUNDS))
    for _ in range(max_rounds):
        if not state.get("pending_actions"):
            break
        state.update(conditional_investigation_node(state))
        state.update(evidence_validation_node(state))

    state.update(final_decision_node(state))

    response = finalize(
        None,
        ml_data,
        state["investigation_steps"],
        state["peer_benchmark"],
        state["analysis"],
    )
    state["final_response"] = response
    out_check = output_validation_node(state)
    if out_check.get("final_response") is not None:
        response = out_check["final_response"]

    return _normalize_api_response(response)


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

    result = _normalize_api_response(result)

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
