#!/usr/bin/env python3
"""
Optimized Auditable Output Contract for DiagnoseME
Provides structured JSON schema for maximally useful learning, debugging, and auditing
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum


class ConfidenceLevel(str, Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"


class RedFlagLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class AuditLabel(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    PARTIALLY_CORRECT = "partially_correct"
    MISSED_RED_FLAG = "missed_red_flag"
    FALSE_RED_FLAG = "false_red_flag"
    INSUFFICIENT_REASONING = "insufficient_reasoning"
    OVERCONFIDENT = "overconfident"
    UNDERCONFIDENT = "underconfident"


class RequestMeta(BaseModel):
    request_id: str = Field(..., description="Unique request identifier")
    timestamp: datetime = Field(default_factory=datetime.now)
    model_version: str = Field(..., description="Model version used")
    processing_time_ms: float = Field(..., description="Total processing time")
    endpoint: str = Field(..., description="API endpoint called (cp1/cp2)")


class ParsedFeature(BaseModel):
    category: str = Field(..., description="Feature category (symptom/sign/history/etc)")
    feature: str = Field(..., description="Specific feature name")
    value: Optional[str] = Field(None, description="Feature value if applicable")
    confidence: float = Field(..., description="Parser confidence 0-1")
    text_span: Optional[str] = Field(None, description="Original text that triggered this feature")


class ParsedSummary(BaseModel):
    chief_complaint: str = Field(..., description="Primary presenting complaint")
    demographics: Dict[str, Any] = Field(default_factory=dict, description="Age, sex, etc")
    symptoms: List[ParsedFeature] = Field(default_factory=list)
    physical_exam: List[ParsedFeature] = Field(default_factory=list)
    history: List[ParsedFeature] = Field(default_factory=list)
    investigations: List[ParsedFeature] = Field(default_factory=list)
    risk_factors: List[ParsedFeature] = Field(default_factory=list)
    temporal_patterns: List[ParsedFeature] = Field(default_factory=list)
    missing_discriminators: List[str] = Field(default_factory=list, description="Key features not mentioned that would help")


class DiagnosisReasoning(BaseModel):
    diagnosis: str = Field(..., description="Diagnosis name")
    base_probability: float = Field(..., description="Prior probability before evidence")
    evidence_for: List[str] = Field(default_factory=list, description="Supporting evidence")
    evidence_against: List[str] = Field(default_factory=list, description="Contradicting evidence")
    key_discriminators: List[str] = Field(default_factory=list, description="Critical distinguishing features")
    confidence_drivers: List[str] = Field(default_factory=list, description="What drives confidence up/down")
    likelihood_ratio: float = Field(..., description="Combined likelihood ratio")
    final_probability: float = Field(..., description="Posterior probability")
    confidence_level: ConfidenceLevel = Field(..., description="Qualitative confidence")
    reasoning_quality: str = Field(..., description="Quality assessment of reasoning")


class DifferentialDiagnosis(BaseModel):
    diagnoses: List[DiagnosisReasoning] = Field(..., description="Top differential diagnoses")
    diagnostic_strategy: str = Field(..., description="Overall diagnostic approach used")
    uncertainty_areas: List[str] = Field(default_factory=list, description="Areas of diagnostic uncertainty")
    next_steps: List[str] = Field(default_factory=list, description="Recommended next diagnostic steps")


class ConfidenceSummary(BaseModel):
    overall_confidence: ConfidenceLevel = Field(..., description="Overall diagnostic confidence")
    confidence_breakdown: Dict[str, float] = Field(..., description="Confidence by category")
    uncertainty_sources: List[str] = Field(default_factory=list, description="Sources of uncertainty")
    calibration_notes: str = Field(..., description="Confidence calibration assessment")


class RedFlagAssessment(BaseModel):
    level: RedFlagLevel = Field(..., description="Overall red flag level")
    immediate_threats: List[str] = Field(default_factory=list, description="Life-threatening possibilities")
    time_sensitive_workup: List[str] = Field(default_factory=list, description="Urgent investigations needed")
    safety_net_advice: List[str] = Field(default_factory=list, description="Safety netting recommendations")
    escalation_triggers: List[str] = Field(default_factory=list, description="When to escalate care")


class RetrievalDebug(BaseModel):
    query_terms: List[str] = Field(default_factory=list, description="Terms used for retrieval")
    documents_retrieved: int = Field(..., description="Number of documents retrieved")
    retrieval_quality: str = Field(..., description="Quality assessment of retrieved docs")
    coverage_gaps: List[str] = Field(default_factory=list, description="Areas not well covered")
    retrieval_strategy: str = Field(..., description="Strategy used (hybrid/semantic/keyword)")


class SystemReasoning(BaseModel):
    decision_path: List[str] = Field(default_factory=list, description="Step-by-step decision process")
    alternative_hypotheses: List[str] = Field(default_factory=list, description="Alternative explanations considered")
    cognitive_biases_checked: List[str] = Field(default_factory=list, description="Biases explicitly considered")
    reasoning_transparency: str = Field(..., description="Assessment of reasoning clarity")


class AuditableResponse(BaseModel):
    """Complete auditable response structure for DiagnoseME"""

    request_meta: RequestMeta = Field(..., description="Request metadata")
    parsed_summary: ParsedSummary = Field(..., description="Structured parsing of input")
    ddx: DifferentialDiagnosis = Field(..., description="Differential diagnosis with reasoning")
    confidence_summary: ConfidenceSummary = Field(..., description="Confidence assessment")
    red_flags: RedFlagAssessment = Field(..., description="Red flag analysis")
    retrieval_debug: RetrievalDebug = Field(..., description="Retrieval system debug info")
    system_reasoning: SystemReasoning = Field(..., description="System-level reasoning")

    # Audit labels (populated by evaluators/clinicians)
    audit_labels: List[AuditLabel] = Field(default_factory=list, description="Audit labels for learning")
    audit_notes: Optional[str] = Field(None, description="Free-text audit notes")
    gold_standard_diagnosis: Optional[str] = Field(None, description="Correct diagnosis if known")

    # Learning hooks
    learning_opportunities: List[str] = Field(default_factory=list, description="Identified learning opportunities")
    improvement_suggestions: List[str] = Field(default_factory=list, description="Specific improvement suggestions")


class ModelPromptTemplate:
    """Template for the optimized model prompt that enforces structured output"""

    SYSTEM_PROMPT = """You are DiagnoseME, an expert diagnostic reasoning system for adult chest pain cases.

CRITICAL: You MUST provide your response in the exact JSON structure specified below. Every field is required for auditing and learning.

Your response must be a valid JSON object with these exact fields:
{
  "request_meta": {
    "request_id": "unique_id",
    "timestamp": "2024-01-01T12:00:00Z",
    "model_version": "cp2_v1.0",
    "processing_time_ms": 150.5,
    "endpoint": "cp2"
  },
  "parsed_summary": {
    "chief_complaint": "Brief primary complaint",
    "demographics": {"age": 45, "sex": "M"},
    "symptoms": [{"category": "pain", "feature": "chest_pain", "value": "substernal", "confidence": 0.9, "text_span": "chest pain"}],
    "physical_exam": [{"category": "cardiovascular", "feature": "heart_sounds", "value": "normal", "confidence": 0.8, "text_span": "normal heart sounds"}],
    "history": [{"category": "cardiac", "feature": "prior_mi", "value": "yes", "confidence": 0.9, "text_span": "history of heart attack"}],
    "investigations": [{"category": "cardiac", "feature": "ecg", "value": "normal", "confidence": 0.9, "text_span": "ECG normal"}],
    "risk_factors": [{"category": "cardiac", "feature": "smoking", "value": "current", "confidence": 0.9, "text_span": "smokes"}],
    "temporal_patterns": [{"category": "timing", "feature": "onset", "value": "sudden", "confidence": 0.8, "text_span": "sudden onset"}],
    "missing_discriminators": ["troponin levels", "pain radiation"]
  },
  "ddx": {
    "diagnoses": [
      {
        "diagnosis": "Acute Coronary Syndrome",
        "base_probability": 0.15,
        "evidence_for": ["chest pain", "cardiac history"],
        "evidence_against": ["normal ECG"],
        "key_discriminators": ["troponin", "pain character"],
        "confidence_drivers": ["strong risk factors", "typical presentation"],
        "likelihood_ratio": 3.2,
        "final_probability": 0.35,
        "confidence_level": "moderate",
        "reasoning_quality": "Good evidence integration"
      }
    ],
    "diagnostic_strategy": "Pattern recognition with systematic ruling out",
    "uncertainty_areas": ["troponin results pending"],
    "next_steps": ["obtain troponin", "serial ECGs"]
  },
  "confidence_summary": {
    "overall_confidence": "moderate",
    "confidence_breakdown": {"clinical_reasoning": 0.7, "evidence_quality": 0.6},
    "uncertainty_sources": ["missing lab results"],
    "calibration_notes": "Confidence appropriate given available evidence"
  },
  "red_flags": {
    "level": "moderate",
    "immediate_threats": ["acute MI", "aortic dissection"],
    "time_sensitive_workup": ["troponin", "CT chest"],
    "safety_net_advice": ["return if pain worsens"],
    "escalation_triggers": ["troponin elevation", "hemodynamic instability"]
  },
  "retrieval_debug": {
    "query_terms": ["chest pain", "acute coronary syndrome"],
    "documents_retrieved": 25,
    "retrieval_quality": "Good coverage of acute causes",
    "coverage_gaps": ["rare conditions"],
    "retrieval_strategy": "hybrid_semantic_keyword"
  },
  "system_reasoning": {
    "decision_path": ["parsed presentation", "generated hypotheses", "applied evidence"],
    "alternative_hypotheses": ["GERD", "anxiety", "MSK"],
    "cognitive_biases_checked": ["anchoring", "availability"],
    "reasoning_transparency": "Clear step-by-step reasoning provided"
  },
  "audit_labels": [],
  "audit_notes": null,
  "gold_standard_diagnosis": null,
  "learning_opportunities": [],
  "improvement_suggestions": []
}

INSTRUCTIONS:
1. Parse the clinical presentation thoroughly
2. Generate comprehensive differential diagnosis with detailed reasoning
3. Assess confidence calibration and red flag status
4. Provide detailed reasoning breakdowns for each diagnosis
5. Include system debugging information
6. Be explicit about uncertainty and missing information
7. Use specific medical terminology and evidence-based reasoning

Focus on transparency, auditability, and learning from each case."""

    USER_PROMPT = """Analyze this chest pain case and provide a complete diagnostic assessment:

{case_text}

Respond with the complete JSON structure as specified in the system prompt. Ensure every field is populated with appropriate medical reasoning."""