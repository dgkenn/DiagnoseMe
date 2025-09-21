from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Demographics(BaseModel):
    age: Optional[int] = None
    sex: Optional[str] = None


class PainFeatures(BaseModel):
    onset: Optional[str] = None
    character: List[str] = Field(default_factory=list)
    radiation: List[str] = Field(default_factory=list)
    severity: Optional[str] = None
    exertional: Optional[bool] = None
    positional: Optional[str] = None
    reproducible: Optional[bool] = None
    relief_with_nitro: Optional[bool] = None


class AssociatedSymptoms(BaseModel):
    dyspnea: Optional[bool] = None
    diaphoresis: Optional[bool] = None
    syncope: Optional[bool] = None
    palpitations: Optional[bool] = None
    cough: Optional[bool] = None
    fever: Optional[bool] = None
    hemoptysis: Optional[bool] = None
    gi: List[str] = Field(default_factory=list)


class RiskFactors(BaseModel):
    hypertension: Optional[bool] = None
    diabetes: Optional[bool] = None
    hyperlipidemia: Optional[bool] = None
    smoking: Optional[bool] = None
    cad_history: Optional[bool] = None
    recent_surgery: Optional[bool] = None
    immobilization: Optional[bool] = None
    cancer: Optional[bool] = None
    ocp_use: Optional[bool] = None
    connective_tissue: Optional[bool] = None
    dvt_pe_history: Optional[bool] = None


class Vitals(BaseModel):
    heart_rate: Optional[float] = None
    systolic_bp: Optional[float] = None
    diastolic_bp: Optional[float] = None
    respiratory_rate: Optional[float] = None
    spo2: Optional[float] = None
    temperature_c: Optional[float] = None


class Labs(BaseModel):
    troponin: Optional[str] = None
    d_dimer: Optional[str] = Field(default=None, alias="d_dimer")
    bnp: Optional[str] = None
    crp: Optional[str] = None
    wbc: Optional[str] = None

    model_config = {
        "populate_by_name": True,
    }


class ImagingFinding(BaseModel):
    modality: str
    impression: str


class Tests(BaseModel):
    ecg: Optional[str] = None
    labs: Labs = Field(default_factory=Labs)
    imaging: List[ImagingFinding] = Field(default_factory=list)


class ParsedInput(BaseModel):
    demographics: Demographics = Field(default_factory=Demographics)
    pain: PainFeatures = Field(default_factory=PainFeatures)
    associated: AssociatedSymptoms = Field(default_factory=AssociatedSymptoms)
    risk_factors: RiskFactors = Field(default_factory=RiskFactors)
    vitals: Vitals = Field(default_factory=Vitals)
    tests: Tests = Field(default_factory=Tests)
    recognized_features: List[str] = Field(default_factory=list)
    negated_features: List[str] = Field(default_factory=list)


class ParseRequest(BaseModel):
    input_text: str
    ecg_summary: Optional[str] = None
    labs_text: Optional[str] = None
    imaging_text: Optional[str] = None


class ParseResponse(BaseModel):
    parsed: ParsedInput


class Citation(BaseModel):
    pmid: str
    title: str
    year: Optional[int] = None
    snippet: str
    journal: Optional[str] = None
    url: Optional[str] = None


class FeatureMatch(BaseModel):
    """Individual feature that matches or doesn't match this diagnosis"""
    feature: str
    patient_value: Optional[str] = None
    expected_for_dx: Optional[str] = None
    match_strength: float  # 0.0 to 1.0
    reasoning: str


class ScoringBreakdown(BaseModel):
    """Detailed breakdown of how the probability was calculated"""
    base_prevalence: float
    symptom_score: float
    risk_factor_score: float
    test_alignment_score: float
    red_flag_bonus: float
    final_raw_score: float
    calibrated_probability: float
    confidence_adjustments: List[str] = []


class DiagnosticReasoning(BaseModel):
    """Step-by-step diagnostic reasoning for transparency"""
    step1_pattern_recognition: str
    step2_feature_analysis: List[FeatureMatch]
    step3_scoring_breakdown: ScoringBreakdown
    step4_differential_ranking: str
    step5_uncertainty_analysis: str
    key_decision_points: List[str]
    potential_biases: List[str] = []
    recommended_next_steps: List[str] = []


class DiagnosisResult(BaseModel):
    dx: str
    prob: float
    why: List[str]
    why_not: List[str]
    citations: List[Citation]
    reasoning: Optional[DiagnosticReasoning] = None  # Detailed audit trail


class ConfidenceSummary(BaseModel):
    top1: float
    delta12: float
    explained: Optional[str] = None


class SystemReasoning(BaseModel):
    """System-level reasoning and decision process"""
    parsing_summary: str
    search_strategy: str
    ranking_methodology: str
    confidence_calculation: str
    red_flag_triggers: List[str] = []
    limitation_notes: List[str] = []
    data_quality_assessment: str
    alternative_approaches: List[str] = []


class DdxResponse(BaseModel):
    ddx: List[DiagnosisResult]
    confidence_summary: ConfidenceSummary
    red_flags: List[str]
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    system_reasoning: Optional[SystemReasoning] = None  # High-level system audit trail


class DdxRequest(BaseModel):
    parsed: ParsedInput | None = None
    text: str | None = None
    ecg_summary: str | None = None
    labs_text: str | None = None
    imaging_text: str | None = None
    max_results: int = 5
    include_reasoning: bool = False  # Whether to include detailed audit trail


class ClarifyQuestion(BaseModel):
    id: str
    text: str
    options: List[str]
    rationale: Optional[str] = None


class ClarifyResponse(BaseModel):
    questions: List[ClarifyQuestion]
    reason: str


class ClarifyState(BaseModel):
    parsed: ParsedInput
    ddx: DdxResponse
    asked: List[str] = Field(default_factory=list)


class ClarifyRequest(BaseModel):
    state: ClarifyState


class RerankAnswer(BaseModel):
    question_id: str
    answer: str


class RerankRequest(BaseModel):
    state: ClarifyState
    answers: List[RerankAnswer]


class ExplainRequest(BaseModel):
    dx: str
    parsed: ParsedInput


class ExplainResponse(BaseModel):
    dx: str
    detail: DiagnosisResult


# ===== COMPREHENSIVE AUDIT SYSTEM MODELS =====

class FeatureScore(BaseModel):
    """Individual feature scoring with detailed audit trail"""
    feature_name: str
    raw_match: bool
    confidence: float  # 0.0 to 1.0
    weight: float
    contribution: float  # weight * confidence
    reasoning: str
    evidence_source: str  # "NLP_parse", "pattern_match", "knowledge_base", etc.
    potential_issues: List[str] = []


class BiasDetection(BaseModel):
    """Detection of potential scoring biases"""
    bias_type: str  # "prevalence_bias", "anchoring", "availability", etc.
    severity: float  # 0.0 to 1.0
    description: str
    affected_features: List[str]
    mitigation_applied: Optional[str] = None


class ConfidenceCalibration(BaseModel):
    """Confidence calibration details"""
    raw_confidence: float
    calibrated_confidence: float
    calibration_method: str
    uncertainty_sources: List[str]
    reliability_score: float  # Meta-confidence about the confidence


class ReasoningAudit(BaseModel):
    """Complete audit trail for diagnostic reasoning"""
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    input_hash: str  # Anonymized hash of input for correlation
    nlp_extraction: Dict[str, Any]  # What the NLP extracted
    feature_scores: List[FeatureScore]
    bias_detections: List[BiasDetection]
    confidence_calibration: ConfidenceCalibration
    ranking_explanation: str
    alternative_interpretations: List[str]
    system_confidence: float  # Overall system confidence in this result
    processing_time_ms: float
    model_version: str


class LearningEvent(BaseModel):
    """Capture events that can inform recursive learning"""
    event_type: str  # "precision_failure", "false_positive", "bias_detected", etc.
    diagnosis_affected: str
    case_features: Dict[str, Any]  # Anonymized case features
    failure_mode: str
    suggested_fix: str
    confidence_in_fix: float
    safety_assessment: str  # "safe", "needs_review", "unsafe"
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AutoTuneRule(BaseModel):
    """Rules for automatic system improvement"""
    rule_id: str
    trigger_condition: str  # When to apply this rule
    target_component: str  # "nlp_patterns", "scoring_weights", "knowledge_base", etc.
    adjustment_type: str  # "weight_increase", "pattern_add", "threshold_adjust", etc.
    adjustment_value: float
    expected_impact: str
    rollback_condition: str
    max_applications: int = 3  # Safety limit
    applications_count: int = 0
    last_applied: Optional[datetime] = None
    effectiveness_score: Optional[float] = None


class SystemPerformanceMetrics(BaseModel):
    """Track system performance over time"""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    precision_by_diagnosis: Dict[str, float]
    recall_by_diagnosis: Dict[str, float]
    average_confidence: float
    calibration_error: float  # How well-calibrated are the confidence scores
    processing_latency_p95: float
    bias_detection_rate: float
    auto_tune_application_count: int
    safety_violations: int


class AuditLog(BaseModel):
    """Privacy-safe audit logging"""
    log_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    event_type: str  # "inference", "learning_event", "auto_tune", "bias_detection"
    session_id: str
    component: str  # "nlp", "ranking", "retrieval", etc.
    action: str
    outcome: str
    performance_impact: Optional[float] = None
    safety_flag: bool = False
    anonymized_context: Dict[str, Any] = {}  # No PHI


# Enhanced existing models with audit integration

class EnhancedDiagnosisResult(BaseModel):
    """Extended diagnosis result with full audit trail"""
    dx: str
    prob: float
    why: List[str]
    why_not: List[str]
    citations: List[Citation]
    reasoning: Optional[DiagnosticReasoning] = None
    audit: Optional[ReasoningAudit] = None  # Full audit trail
    confidence_explanation: Optional[str] = None
    bias_warnings: List[str] = []


class EnhancedDdxResponse(BaseModel):
    """Enhanced DDx response with audit capabilities"""
    ddx: List[EnhancedDiagnosisResult]
    confidence_summary: ConfidenceSummary
    red_flags: List[str]
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    system_reasoning: Optional[SystemReasoning] = None
    session_audit: Optional[ReasoningAudit] = None  # Session-level audit
    learning_events: List[LearningEvent] = []  # Events captured for learning
    auto_tune_applied: List[str] = []  # Rules applied this session
