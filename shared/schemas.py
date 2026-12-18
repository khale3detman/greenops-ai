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
# 6. معاملات الحاسبة ومحاكي القرارات (What-If Simulator)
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
    scenario_id: Optional[str] = Field(default=None, example="scenario_01")
    ml_data: Optional[MLAnomalyOutput] = None
    use_cache: bool = True


class GreenOpsAnalysisResponse(BaseModel):
    scenario_id: str
    from_cache: bool = False
    anomaly_type: Literal["TRUE_OPERATIONAL_OUTLIER", "SEASONAL_PEAK", "UNCERTAIN"] = Field(
        default="UNCERTAIN",
        description=(
            "Distinguishes true operational waste from justified seasonal/exam peaks. "
            "UNCERTAIN means the evidence was insufficient, unreliable or conflicting; "
            "it is also the safe default so a missing value is never read as a confirmed anomaly."
        ),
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
