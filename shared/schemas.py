from typing import List, Literal, Optional
from pydantic import BaseModel, Field

# ==========================================
# 1. مخرجات موديل تعلم الآلة (ML Engineer Output)
# ==========================================
class MLAnomalyOutput(BaseModel):
    building_id: str = Field(..., example="Rat_education_Denise")
    site_id: str = Field(..., example="Rat")
    sub_primaryspaceusage: str = Field(..., example="College Laboratory")
    sqm: float = Field(..., example=4500.0)
    timestamp: str = Field(..., example="2017-07-15 02:00:00")
    actual_kwh: float = Field(..., example=450.0)
    expected_kwh: float = Field(..., example=280.0)
    excess_kwh: float = Field(..., example=170.0)
    deviation_percentage: float = Field(..., example=60.7)
    severity: Literal["Low", "Medium", "High"] = Field(..., example="High")

# ==========================================
# 2. خطوات التحقيق (لإظهار الاستدلال للمحكمين)
# ==========================================
class InvestigationStep(BaseModel):
    step_number: int
    step_name: str = Field(..., example="Weather Conditions Analyzed")
    tool_used: str = Field(..., example="get_weather_context")
    summary_en: str
    summary_ar: str

# ==========================================
# 3. المقارنة بالمباني المثيلة (Peer Benchmarking)
# ==========================================
class PeerBenchmarkResult(BaseModel):
    site_id: str
    building_type: str
    compared_buildings_count: int
    target_deviation_pct: float
    peers_avg_deviation_pct: float
    evidence_strength: Literal["LOW", "MODERATE", "HIGH"]
    summary_en: str
    summary_ar: str

# ==========================================
# 4. الأدلة والتفسيرات (فصل المؤكد عن المحتمل)
# ==========================================
class EvidenceReport(BaseModel):
    confirmed_findings_en: List[str]
    confirmed_findings_ar: List[str]
    possible_explanations_en: List[str]
    possible_explanations_ar: List[str]
    # Optional, aligned with possible_explanations_*: the evidence categories each
    # hypothesis relies on (e.g. ["weather", "peers"]). An empty list means the
    # hypothesis is not directly supported by the collected evidence.
    explanation_sources: List[List[str]] = Field(default_factory=list)

class EvidenceQuality(BaseModel):
    """Outcome of the deterministic Evidence Validation Layer (explainability only)."""
    completeness: Literal["COMPLETE", "PARTIAL", "INSUFFICIENT"]
    reliability: Literal["HIGH", "MEDIUM", "LOW"]
    consistency: Literal["CONSISTENT", "CONFLICTING", "NOT_ASSESSABLE"]
    can_classify: bool
    missing_evidence: List[str] = Field(default_factory=list)
    warnings_en: List[str] = Field(default_factory=list)
    warnings_ar: List[str] = Field(default_factory=list)

# ==========================================
# 5. التوصيات المرتبة بالأولوية
# ==========================================
class ActionRecommendation(BaseModel):
    priority: int = Field(..., ge=1, le=5)
    action_en: str
    action_ar: str
    expected_impact_en: str
    expected_impact_ar: str

# ==========================================
# 6. معاملات الحاسبة ومحاكاة القرارات (What-If Simulator)
# ==========================================
class ImpactSimulatorParams(BaseModel):
    excess_kwh: float
    tariff_rate: float = Field(default=0.15, description="Cost per kWh")
    co2_factor: float = Field(default=0.42, description="kg CO2 per kWh")
    default_reduction_rate: float = Field(default=0.20, description="20% default slider")
    potential_energy_savings_kwh: float
    potential_cost_savings: float
    potential_co2_reduction_kg: float
    disclaimer_en: str = "Estimated potential savings based on scenario simulation, not actual realized savings."
    disclaimer_ar: str = "توفير افتراضي متوقع بناءً على محاكاة السيناريو، وليس توفيراً تحقق فعلياً."

# ==========================================
# 7. الطلب والرد النهائي للـ API (Backend <-> Frontend)
# ==========================================
class AnalysisRequest(BaseModel):
    model_config = {"extra": "forbid"}

    scenario_id: Optional[str] = Field(default=None, json_schema_extra={"example": "scenario_01"})
    ml_data: Optional[MLAnomalyOutput] = None
    use_cache: bool = True

class AnalyzePointRequest(BaseModel):
    model_config = {"extra": "forbid"}

    building_id: str = Field(..., min_length=1, max_length=120, json_schema_extra={"example": "Rat_education_Theo"})
    timestamp: str = Field(..., min_length=1, max_length=64, json_schema_extra={"example": "2016-09-08 12:00:00"})
    use_cache: bool = True

class GreenOpsAnalysisResponse(BaseModel):
    scenario_id: str
    from_cache: bool = False
    assessment_status: Literal["CONFIRMED", "PRELIMINARY"] = Field(
        default="CONFIRMED",
        description="CONFIRMED when contextual evidence is sufficient; PRELIMINARY when weather/peer data is missing",
    )
    anomaly_type: Optional[Literal["TRUE_OPERATIONAL_OUTLIER", "SEASONAL_PEAK", "UNCERTAIN"]] = Field(
        default="UNCERTAIN",
        description="Operational outlier, seasonal peak, UNCERTAIN (internal pipeline), or None when PRELIMINARY at API boundary",
    )
    ml_detection: MLAnomalyOutput
    investigation_steps: List[InvestigationStep]
    peer_benchmark: PeerBenchmarkResult
    evidence: EvidenceReport
    executive_summary_en: str
    executive_summary_ar: str
    recommendations: List[ActionRecommendation]
    simulator_params: ImpactSimulatorParams
    # Optional explainability fields (older clients simply ignore them).
    decision_rule: Optional[str] = Field(
        default=None, description="Id of the deterministic rule that produced anomaly_type"
    )
    evidence_quality: Optional[EvidenceQuality] = None

# ==========================================
# 8. عقود حسابات المستخدمين والسجل التاريخي (Phase 2)
# ==========================================
class UserRegisterRequest(BaseModel):
    model_config = {"extra": "forbid"}

    user_id: str = Field(..., min_length=3, max_length=40, json_schema_extra={"example": "khaled_24511914"})
    full_name: str = Field(..., min_length=2, max_length=80, json_schema_extra={"example": "Khaled Medhat Ahmed"})
    password: str = Field(..., min_length=8, max_length=128)

class UserLoginRequest(BaseModel):
    model_config = {"extra": "forbid"}

    user_id: str = Field(..., min_length=1, max_length=40, json_schema_extra={"example": "khaled_24511914"})
    password: str = Field(..., min_length=1, max_length=128)

class UserProfileResponse(BaseModel):
    user_id: str
    full_name: str
    role: str
    is_guest: bool = False

class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: int
    user: UserProfileResponse

class IncidentRecord(BaseModel):
    incident_id: int
    user_id: str
    created_at: str
    scenario_id: Optional[str] = None
    building_id: str
    timestamp: str
    actual_kwh: float
    expected_kwh: float
    excess_kwh: float
    deviation_percentage: float
    assessment_status: Literal["CONFIRMED", "PRELIMINARY"]
    anomaly_type: Optional[Literal["TRUE_OPERATIONAL_OUTLIER", "SEASONAL_PEAK"]] = None
    executive_summary_en: str
    executive_summary_ar: str
    status: Literal["OPEN", "CONFIRMED_WASTE", "FALSE_ALARM", "RESOLVED"] = "OPEN"
    source_id: Optional[str] = None
    updated_at: Optional[str] = None
    reviewed_at: Optional[str] = None
    reviewed_by: Optional[str] = None

class IncidentStatusUpdate(BaseModel):
    model_config = {"extra": "forbid"}

    status: Literal["OPEN", "CONFIRMED_WASTE", "FALSE_ALARM", "RESOLVED"]
