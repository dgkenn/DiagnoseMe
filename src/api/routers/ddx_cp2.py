#!/usr/bin/env python3
"""
CP-2 Enhanced DDX Router with Red-Flag Safety System
Provides detailed feature-based reasoning and calibrated red-flag alerts
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel

# Audit models not needed for basic CP-2 functionality
from src.ddx.pipeline import DdxPipeline
from src.nlp.parse_input import parse_case
from src.scoring.feature_scorer import get_feature_scorer
from src.safety.red_flag_calibrator import get_red_flag_calibrator
from src.knowledge.comprehensive_kb import ComprehensiveKnowledgeBase
from src.knowledge.enhanced_scoring import ENHANCED_SCORER

router = APIRouter(prefix="/cp2", tags=["CP-2 Enhanced DDX"])


class DdxCP2Request(BaseModel):
    text: str


class FeatureAnalysis(BaseModel):
    feature_type: str
    feature_name: str
    expected: bool
    found: bool
    weight: float
    contribution: float


class ConfidenceBreakdown(BaseModel):
    overall_confidence: float
    evidence_quality: float
    red_flag_boost: float
    reasoning: list[str]
    uncertainty_factors: list[str]
    feature_matches: list[FeatureAnalysis]


class RedFlagAlert(BaseModel):
    diagnosis: str
    probability: float
    alert_level: str
    clinical_justification: list[str]
    recommended_workup: list[str]
    time_sensitivity: str
    risk_factors: list[str]


class DdxCP2Response(BaseModel):
    ddx: list[dict[str, Any]]
    confidence_analysis: list[ConfidenceBreakdown]
    red_flag_alerts: dict[str, Any]
    parsing_quality: dict[str, Any]
    system_version: str


@router.post("/ddx", response_model=DdxCP2Response)
async def cp2_differential_diagnosis(request: DdxCP2Request, fastapi_request: Request) -> DdxCP2Response:
    """
    CP-2 Enhanced differential diagnosis with detailed feature analysis and red-flag safety

    Features:
    - Feature-based confidence scoring with detailed reasoning
    - Calibrated red-flag alerts for life-threatening conditions
    - Clinical justification for all recommendations
    - Enhanced parsing quality assessment
    """

    # Get pipeline from app state
    pipeline: DdxPipeline = fastapi_request.app.state.ddx_pipeline

    # Initialize feature scorer, red-flag calibrator, and knowledge base
    feature_scorer = get_feature_scorer()
    red_flag_calibrator = get_red_flag_calibrator()
    knowledge_base = ComprehensiveKnowledgeBase()

    # Parse the input first
    parsed_input = parse_case(request.text)

    # Use enhanced scoring system as primary method for CP-2
    print("CP-2: Using enhanced scoring system as primary diagnosis method")
    print(f"CP-2: Processing request with {len(request.text)} characters")
    print(f"CP-2: Input text: {request.text[:100]}...")

    # DEBUG: Test enhanced scorer directly
    audits = ENHANCED_SCORER.score_all_diagnoses(request.text)
    print(f"CP-2: Enhanced scorer returned {len(audits)} results")

    if audits:
        print(f"CP-2: Top 3 enhanced results:")
        for i, audit in enumerate(audits[:3]):
            print(f"  {i+1}. {audit.diagnosis} (score: {audit.total_score:.2f})")
    else:
        print("CP-2: ERROR - No results from enhanced scorer!")

    kb_diagnoses = []
    kb_confidence_scores = []
    enhanced_explanations = []

    # Convert audits to diagnoses with scores and detailed reasoning
    # First, find the score range to preserve relative rankings
    if audits:
        max_score = max(audit.total_score for audit in audits)
        min_score = min(audit.total_score for audit in audits)
        score_range = max_score - min_score if max_score > min_score else 1.0

    for audit in audits:
        kb_diagnoses.append(audit.diagnosis)

        # Preserve relative ranking by normalizing based on actual score distribution
        if audits and score_range > 0:
            # Map the top score to 0.95, others proportionally down to 0.1
            relative_position = (audit.total_score - min_score) / score_range
            normalized_score = 0.1 + (relative_position * 0.85)  # Scale 0.1 to 0.95
        else:
            # Fallback for edge cases
            normalized_score = max(0.1, min(0.95, (audit.total_score + 2.0) / 6.0))

        kb_confidence_scores.append(normalized_score)
        enhanced_explanations.append(audit.final_rationale)

    # Create result using enhanced scoring directly (bypass old pipeline)
    # Build DDX list from enhanced scoring results
    enhanced_ddx_list = []
    for i, audit in enumerate(audits):
        enhanced_ddx_list.append({
            "dx": audit.diagnosis,
            "prob": kb_confidence_scores[i],
            "why": [audit.final_rationale],
            "why_not": []
        })

    # Generate detailed confidence analysis for each diagnosis using enhanced scoring
    confidence_analysis = []
    for i, enhanced_result in enumerate(enhanced_ddx_list):
        diagnosis = enhanced_result["dx"]

        # Use enhanced audit data for confidence analysis
        if i < len(audits):
            audit = audits[i]
            # Create confidence analysis from enhanced scoring
            feature_matches = []
            for feature in audit.features_matched:
                feature_matches.append(FeatureAnalysis(
                    feature_type="enhanced",
                    feature_name=feature.feature_id,
                    expected=True,
                    found=True,
                    weight=float(feature.strength.value),
                    contribution=float(feature.strength.value)
                ))

            confidence_breakdown = ConfidenceBreakdown(
                overall_confidence=min(enhanced_result["prob"] * 2.0, 0.95),  # Scale probability for confidence
                evidence_quality=min(audit.total_score / 3.0, 1.0),  # Convert score to evidence quality
                red_flag_boost=0.1 if audit.total_score > 2.0 else 0.0,
                reasoning=[audit.final_rationale],
                uncertainty_factors=[] if audit.total_score > 1.5 else ["Low confidence due to limited evidence"],
                feature_matches=feature_matches
            )
        else:
            # Fallback - shouldn't happen since we have 1:1 mapping
            confidence_breakdown = ConfidenceBreakdown(
                overall_confidence=enhanced_result["prob"],
                evidence_quality=0.5,
                red_flag_boost=0.0,
                reasoning=["Enhanced scoring result"],
                uncertainty_factors=["Limited confidence analysis"],
                feature_matches=[]
            )

        confidence_analysis.append(confidence_breakdown)

    # Convert DDX results to expected format for red-flag calibrator
    ddx_for_calibrator = [
        {"dx": enhanced_result["dx"], "prob": enhanced_result["prob"]}
        for enhanced_result in enhanced_ddx_list
    ]

    # Generate calibrated red-flag alerts
    red_flag_alerts_data = red_flag_calibrator.calibrate_red_flag_alerts(
        ddx_for_calibrator, parsed_input
    )

    # Convert alerts to response format and generate summary
    red_flag_summary = red_flag_calibrator.generate_alert_summary(red_flag_alerts_data)

    # Assess parsing quality
    parsing_quality = _assess_parsing_quality(parsed_input)

    # Add confidence breakdown to enhanced DDX results
    for i, enhanced_result in enumerate(enhanced_ddx_list):
        # Add confidence breakdown if available
        if i < len(confidence_analysis):
            confidence = confidence_analysis[i]
            enhanced_result["confidence_breakdown"] = {
                "overall": confidence.overall_confidence,
                "evidence_quality": confidence.evidence_quality,
                "red_flag_boost": confidence.red_flag_boost,
                "uncertainty_factors": confidence.uncertainty_factors
            }

    # Store audit data
    audit_data = {
        "endpoint": "cp2_ddx",
        "input_length": len(request.text),
        "parsing_quality": parsing_quality,
        "red_flag_count": len(red_flag_alerts_data),
        "max_alert_level": red_flag_summary.get("max_alert_level"),
        "feature_analysis_count": len(confidence_analysis)
    }

    # Store basic audit data for middleware
    fastapi_request.state.audit_data = audit_data

    return DdxCP2Response(
        ddx=enhanced_ddx_list,
        confidence_analysis=confidence_analysis,
        red_flag_alerts=red_flag_summary,
        parsing_quality=parsing_quality,
        system_version="CP-2.0"
    )


def _assess_parsing_quality(parsed_input) -> dict[str, Any]:
    """Assess quality of input parsing for clinical feedback"""

    quality_score = 0.0
    parsed_elements = []
    missing_elements = []

    # Check pain characteristics
    if parsed_input.pain:
        if parsed_input.pain.character:
            quality_score += 0.2
            parsed_elements.append("pain_character")
        else:
            missing_elements.append("pain_character")

        if parsed_input.pain.onset:
            quality_score += 0.15
            parsed_elements.append("pain_onset")
        else:
            missing_elements.append("pain_onset")

        if parsed_input.pain.radiation:
            quality_score += 0.1
            parsed_elements.append("pain_radiation")
        else:
            missing_elements.append("pain_radiation")
    else:
        missing_elements.extend(["pain_character", "pain_onset", "pain_radiation"])

    # Check associated symptoms
    if parsed_input.associated:
        symptom_count = sum(1 for v in parsed_input.associated.model_dump().values() if v)
        if symptom_count > 0:
            quality_score += 0.2
            parsed_elements.append("associated_symptoms")
        else:
            missing_elements.append("associated_symptoms")
    else:
        missing_elements.append("associated_symptoms")

    # Check risk factors
    if parsed_input.risk_factors:
        risk_count = sum(1 for v in parsed_input.risk_factors.model_dump().values() if v)
        if risk_count > 0:
            quality_score += 0.15
            parsed_elements.append("risk_factors")
        else:
            missing_elements.append("risk_factors")
    else:
        missing_elements.append("risk_factors")

    # Check demographics
    if parsed_input.demographics:
        if parsed_input.demographics.age and parsed_input.demographics.sex:
            quality_score += 0.1
            parsed_elements.append("demographics")
        else:
            missing_elements.append("demographics")
    else:
        missing_elements.append("demographics")

    # Check tests/labs
    if parsed_input.tests:
        test_count = 0
        if parsed_input.tests.labs:
            test_count += sum(1 for v in parsed_input.tests.labs.model_dump().values() if v)
        if parsed_input.tests.ecg:
            test_count += 1
        if parsed_input.tests.imaging:
            test_count += len(parsed_input.tests.imaging)

        if test_count > 0:
            quality_score += 0.1
            parsed_elements.append("diagnostic_tests")
        else:
            missing_elements.append("diagnostic_tests")
    else:
        missing_elements.append("diagnostic_tests")

    # Generate recommendations for missing elements
    recommendations = []
    if "pain_character" in missing_elements:
        recommendations.append("Consider documenting pain character (sharp, crushing, burning, etc.)")
    if "pain_onset" in missing_elements:
        recommendations.append("Consider documenting pain onset (sudden, gradual, etc.)")
    if "associated_symptoms" in missing_elements:
        recommendations.append("Consider documenting associated symptoms (SOB, diaphoresis, nausea, etc.)")
    if "risk_factors" in missing_elements:
        recommendations.append("Consider documenting relevant risk factors (CAD, diabetes, smoking, etc.)")
    if "diagnostic_tests" in missing_elements:
        recommendations.append("Consider including available test results (ECG, labs, imaging)")

    return {
        "quality_score": quality_score,
        "parsed_elements": parsed_elements,
        "missing_elements": missing_elements,
        "recommendations": recommendations,
        "completeness": f"{quality_score:.1%}"
    }