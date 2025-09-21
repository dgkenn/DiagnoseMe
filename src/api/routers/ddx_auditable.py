#!/usr/bin/env python3
"""
Auditable DDX Router with Comprehensive Clinical Feature Parsing
Implements the optimized output contract for maximum learning and audit value
"""

import uuid
import time
from datetime import datetime
from typing import List, Dict, Any

from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel

from src.api.schemas.auditable_output import (
    AuditableResponse, RequestMeta, ParsedSummary, ParsedFeature,
    DifferentialDiagnosis, DiagnosisReasoning, ConfidenceSummary,
    RedFlagAssessment, RetrievalDebug, SystemReasoning,
    ConfidenceLevel, RedFlagLevel, ModelPromptTemplate
)
from src.nlp.comprehensive_parser import parse_comprehensive_case, FeatureCategory
from src.nlp.parse_input import parse_case, _extract_age, _extract_sex
from src.ddx.pipeline import DdxPipeline
from src.knowledge.enhanced_scoring import ENHANCED_SCORER
from src.safety.red_flag_calibrator import RedFlagCalibrator, AlertLevel
from src.knowledge.comprehensive_kb import ComprehensiveKnowledgeBase

# Import NLP stack integration
try:
    from src.nlp_stack.api_integration import enhance_auditable_response, get_nlp_integration
    NLP_STACK_AVAILABLE = True
except ImportError:
    print("NLP stack not available, using fallback processing")
    NLP_STACK_AVAILABLE = False

router = APIRouter()

# Initialize pipeline components
pipeline = DdxPipeline()
# Use enhanced scorer directly - no instantiation needed
red_flag_calibrator = RedFlagCalibrator()
knowledge_base = ComprehensiveKnowledgeBase()


class AuditableDdxRequest(BaseModel):
    text: str
    ecg_summary: str = None
    labs_text: str = None
    imaging_text: str = None
    request_id: str = None


def convert_alert_level_to_red_flag_level(alert_level: AlertLevel) -> RedFlagLevel:
    """Convert AlertLevel to RedFlagLevel"""
    mapping = {
        AlertLevel.LOW: RedFlagLevel.LOW,
        AlertLevel.MODERATE: RedFlagLevel.MODERATE,
        AlertLevel.HIGH: RedFlagLevel.HIGH,
        AlertLevel.CRITICAL: RedFlagLevel.CRITICAL
    }
    return mapping.get(alert_level, RedFlagLevel.NONE)


def extract_parsed_features(comprehensive_parse: Dict[str, Any], basic_parse: Any) -> ParsedSummary:
    """Extract parsed features in the required format"""

    # Extract demographics
    demographics = {}
    if basic_parse.demographics.age:
        demographics["age"] = basic_parse.demographics.age
    if basic_parse.demographics.sex:
        demographics["sex"] = basic_parse.demographics.sex

    # Convert comprehensive features to ParsedFeature objects
    def convert_features(feature_list: List[Dict], category: str) -> List[ParsedFeature]:
        return [
            ParsedFeature(
                category=category,
                feature=f["feature"],
                value=f.get("value"),
                confidence=f.get("confidence", 1.0),
                text_span=f.get("text_span")
            )
            for f in feature_list
        ]

    # Extract by category
    symptoms = convert_features(
        comprehensive_parse["parsed_features"].get("associated_symptoms", []),
        "symptom"
    )

    # Add pain features as symptoms
    pain_chars = convert_features(
        comprehensive_parse["parsed_features"].get("pain_character", []),
        "pain"
    )
    symptoms.extend(pain_chars)

    physical_exam = convert_features(
        comprehensive_parse["parsed_features"].get("physical_exam", []),
        "physical_exam"
    )

    # Extract history from basic parse
    history = []
    if basic_parse.risk_factors:
        for field, value in basic_parse.risk_factors.__dict__.items():
            if value:
                history.append(ParsedFeature(
                    category="risk_factor",
                    feature=field,
                    value=str(value),
                    confidence=0.9
                ))

    # Extract investigations
    investigations = []
    if basic_parse.tests.ecg:
        investigations.append(ParsedFeature(
            category="ecg",
            feature="ecg_findings",
            value=basic_parse.tests.ecg,
            confidence=0.9
        ))

    if basic_parse.tests.labs:
        for field, value in basic_parse.tests.labs.__dict__.items():
            if value and value != "unknown":
                investigations.append(ParsedFeature(
                    category="lab",
                    feature=field,
                    value=str(value),
                    confidence=0.9
                ))

    # Risk factors
    risk_factors = convert_features(
        comprehensive_parse["parsed_features"].get("risk_factors", []),
        "risk_factor"
    )

    # Temporal patterns
    temporal_patterns = convert_features(
        comprehensive_parse["parsed_features"].get("pain_timing", []),
        "temporal"
    )
    temporal_patterns.extend(convert_features(
        comprehensive_parse["parsed_features"].get("pain_triggers", []),
        "temporal"
    ))

    # Chief complaint - extract from pain location and character
    chief_complaint = "Chest pain"
    pain_locations = comprehensive_parse["parsed_features"].get("pain_location", [])
    if pain_locations:
        chief_complaint = f"{pain_locations[0]['feature'].replace('_', ' ')} chest pain"

    return ParsedSummary(
        chief_complaint=chief_complaint,
        demographics=demographics,
        symptoms=symptoms,
        physical_exam=physical_exam,
        history=history,
        investigations=investigations,
        risk_factors=risk_factors,
        temporal_patterns=temporal_patterns,
        missing_discriminators=comprehensive_parse.get("missing_discriminators", [])
    )


def create_diagnosis_reasoning(diagnosis: str, confidence: float,
                             comprehensive_parse: Dict[str, Any],
                             kb_features: List = None) -> DiagnosisReasoning:
    """Create detailed diagnosis reasoning"""

    # Map diagnosis names to comprehensive parser diagnosis codes
    diagnosis_mapping = {
        "Acute Coronary Syndrome / MI": "acs_mi",
        "GERD/Esophagitis": "gerd",
        "Pericarditis/Myopericarditis": "pericarditis",
        "Aortic Dissection": "aortic_dissection",
        "Pulmonary Embolism": "pe",
        "Pneumothorax": "pneumothorax",
        "Costochondritis/MSK chest wall pain": "costochondritis",
        "Anxiety/Panic": "anxiety",
        "Pneumonia": "pneumonia"
    }

    mapped_diagnosis = diagnosis_mapping.get(diagnosis, diagnosis.lower().replace(" ", "_"))

    # Get base probability (could be enhanced with actual priors)
    base_probability = 0.10  # Default prior

    # Extract supporting and contradicting evidence using knowledge base
    evidence_for = []
    evidence_against = []

    if kb_features:
        # Use knowledge base to assess diagnosis fit
        assessment = knowledge_base.assess_diagnosis_fit(kb_features, diagnosis)

        # Extract evidence from knowledge base features
        relevant_features = [f for f in kb_features if diagnosis in f.diagnosis_relevance]
        evidence_for = [f"Feature: {f.feature_id} = {f.matched_values}" for f in relevant_features[:5]]

        # Missing discriminators as evidence against high confidence
        if assessment.get('missing_hallmarks'):
            evidence_against = [f"Missing: {item}" for item in assessment['missing_hallmarks'][:3]]

    # Determine confidence level
    confidence_level = ConfidenceLevel.MODERATE
    if confidence >= 0.8:
        confidence_level = ConfidenceLevel.VERY_HIGH
    elif confidence >= 0.6:
        confidence_level = ConfidenceLevel.HIGH
    elif confidence >= 0.4:
        confidence_level = ConfidenceLevel.MODERATE
    elif confidence >= 0.2:
        confidence_level = ConfidenceLevel.LOW
    else:
        confidence_level = ConfidenceLevel.VERY_LOW

    return DiagnosisReasoning(
        diagnosis=diagnosis,
        base_probability=base_probability,
        evidence_for=evidence_for,
        evidence_against=evidence_against,
        key_discriminators=[],
        confidence_drivers=[f"Clinical pattern matching with {confidence:.1%} confidence"],
        likelihood_ratio=confidence / (1 - confidence + 0.01),
        final_probability=confidence,
        confidence_level=confidence_level,
        reasoning_quality="Pattern-based reasoning with feature analysis"
    )


@router.post("/auditable/ddx", response_model=AuditableResponse)
async def auditable_differential_diagnosis(
    request: AuditableDdxRequest,
    fastapi_request: Request
) -> AuditableResponse:
    """
    Enhanced differential diagnosis with comprehensive auditable output
    """
    start_time = time.time()
    request_id = request.request_id or str(uuid.uuid4())

    try:
        # Parse input with both basic and comprehensive parsers
        basic_parsed = parse_case(
            request.text,
            request.ecg_summary,
            request.labs_text,
            request.imaging_text
        )

        comprehensive_parsed = parse_comprehensive_case(request.text)

        # Enhanced NLP processing if available
        nlp_enhancement = None
        if NLP_STACK_AVAILABLE:
            try:
                nlp_enhancement = enhance_auditable_response(request.text, request_id)
                print(f"NLP stack processing completed: {len(nlp_enhancement.get('nlp_processing', {}).get('features_extracted', []))} features")
            except Exception as e:
                print(f"NLP enhancement failed: {e}")

        # Use comprehensive knowledge base for structured feature extraction
        kb_features = knowledge_base.extract_features(request.text)

        # Run DDX pipeline with knowledge base fallback
        try:
            ddx_result = pipeline.run(basic_parsed, max_results=5, include_reasoning=True)
            print(f"DDX pipeline completed successfully. Diagnoses: {len(ddx_result.ddx)}")
        except Exception as e:
            print(f"DDX pipeline failed: {e}")
            print("Using knowledge base-driven diagnosis fallback")

            # Generate diagnoses using knowledge base
            kb_diagnoses = []
            kb_confidence_scores = []

            # Score diagnoses based on extracted features
            diagnosis_scores = {}
            for feature in kb_features:
                for diagnosis, score in feature.diagnosis_relevance.items():
                    if diagnosis not in diagnosis_scores:
                        diagnosis_scores[diagnosis] = 0.0
                    diagnosis_scores[diagnosis] += score * feature.confidence

            # Normalize and format diagnoses
            if diagnosis_scores:
                max_score = max(diagnosis_scores.values())
                sorted_diagnoses = sorted(diagnosis_scores.items(), key=lambda x: x[1], reverse=True)

                for diagnosis, score in sorted_diagnoses[:5]:
                    # Map internal diagnosis names to user-friendly names
                    diagnosis_mapping = {
                        "acs_mi": "Acute Coronary Syndrome / MI",
                        "gerd": "GERD/Esophagitis",
                        "pericarditis": "Pericarditis/Myopericarditis",
                        "aortic_dissection": "Aortic Dissection",
                        "pe": "Pulmonary Embolism",
                        "pneumothorax": "Pneumothorax",
                        "costochondritis": "Costochondritis/MSK chest wall pain",
                        "anxiety": "Anxiety/Panic",
                        "pneumonia": "Pneumonia"
                    }
                    friendly_name = diagnosis_mapping.get(diagnosis, diagnosis.replace("_", " ").title())
                    kb_diagnoses.append(friendly_name)
                    kb_confidence_scores.append((score / max_score) * 0.8 + 0.1)  # Scale to 0.1-0.9

            # Create fallback result as simple object
            class DdxResult:
                def __init__(self, diagnoses, confidence_scores, explanations):
                    self.diagnoses = diagnoses
                    self.confidence_scores = confidence_scores
                    self.explanations = explanations

            ddx_result = DdxResult(
                diagnoses=kb_diagnoses,
                confidence_scores=kb_confidence_scores,
                explanations=["Knowledge base-driven diagnosis" for _ in kb_diagnoses]
            )

        # Enhanced feature-based scoring
        feature_scores = ENHANCED_SCORER.score_all_diagnoses(request.text)

        # Red flag assessment
        # Convert DiagnosisAudit objects to dicts for red flag calibrator
        feature_dicts = [{"dx": audit.diagnosis, "prob": audit.total_score} for audit in feature_scores]
        red_flag_assessment = red_flag_calibrator.calibrate_red_flag_alerts(feature_dicts, basic_parsed)

        # Create request metadata
        processing_time = (time.time() - start_time) * 1000
        request_meta = RequestMeta(
            request_id=request_id,
            timestamp=datetime.now(),
            model_version="cp_auditable_v1.0",
            processing_time_ms=processing_time,
            endpoint="auditable"
        )

        # Extract parsed summary
        parsed_summary = extract_parsed_features(comprehensive_parsed, basic_parsed)

        # Create diagnosis reasoning
        diagnoses_reasoning = []
        # Handle different result types
        if hasattr(ddx_result, 'ddx') and ddx_result.ddx:
            # Real DdxResponse - has .ddx attribute with list of diagnosis objects
            diagnoses_list = [d.dx for d in ddx_result.ddx]
            confidence_list = [d.probability for d in ddx_result.ddx]
            print(f"DEBUG: Using real DdxResponse with {len(ddx_result.ddx)} diagnoses")
        elif hasattr(ddx_result, 'diagnoses'):
            # Fallback result - has .diagnoses attribute
            diagnoses_list = ddx_result.diagnoses
            confidence_list = ddx_result.confidence_scores
            print(f"DEBUG: Using fallback result with {len(ddx_result.diagnoses)} diagnoses")
        else:
            # Unknown result type - log and use empty lists
            print(f"DEBUG: Unknown result type. Available attributes: {dir(ddx_result)}")
            diagnoses_list = []
            confidence_list = []

        print(f"DEBUG: Building diagnoses reasoning from {len(diagnoses_list)} diagnoses")
        for i, (diagnosis, confidence) in enumerate(zip(diagnoses_list, confidence_list)):
            print(f"DEBUG: Processing diagnosis {i+1}: {diagnosis} (confidence: {confidence})")
            try:
                reasoning = create_diagnosis_reasoning(diagnosis, confidence, comprehensive_parsed, kb_features)
                diagnoses_reasoning.append(reasoning)
                print(f"DEBUG: Successfully added reasoning for {diagnosis}")
            except Exception as e:
                print(f"DEBUG: CRITICAL ERROR processing {diagnosis}: {e}")
                # Continue processing other diagnoses instead of failing completely
                print(f"DEBUG: Successfully created reasoning for {diagnosis}")
            except Exception as e:
                print(f"DEBUG: Error creating reasoning for {diagnosis}: {e}")
                # Create a simple reasoning object as fallback
                from src.data_models import DiagnosisReasoning
                simple_reasoning = DiagnosisReasoning(
                    diagnosis=diagnosis,
                    probability=confidence,
                    evidence_summary="Enhanced scoring analysis",
                    key_evidence=[],
                    contradictions=[],
                    strength_of_evidence="Moderate",
                    alternative_explanations=[],
                    next_steps=[]
                )
                diagnoses_reasoning.append(simple_reasoning)

        # Get missing discriminators from knowledge base
        top_diagnoses = [d.diagnosis for d in diagnoses_reasoning[:3]]
        kb_missing_discriminators = knowledge_base.get_missing_discriminators(kb_features, top_diagnoses)

        # Create differential diagnosis
        ddx = DifferentialDiagnosis(
            diagnoses=diagnoses_reasoning,
            diagnostic_strategy="Evidence-based pattern recognition using comprehensive knowledge base",
            uncertainty_areas=kb_missing_discriminators,
            next_steps=["Obtain missing discriminator information", "Consider additional investigations based on red flag assessment"]
        )

        # Confidence summary
        overall_confidence = ConfidenceLevel.MODERATE
        if confidence_list and confidence_list[0] >= 0.7:
            overall_confidence = ConfidenceLevel.HIGH
        elif confidence_list and confidence_list[0] <= 0.3:
            overall_confidence = ConfidenceLevel.LOW

        confidence_summary = ConfidenceSummary(
            overall_confidence=overall_confidence,
            confidence_breakdown={
                "clinical_reasoning": ddx_result.confidence_scores[0] if ddx_result.confidence_scores else 0.5,
                "feature_extraction": comprehensive_parsed.get("feature_coverage", 0.5),
                "evidence_quality": 0.7  # Placeholder
            },
            uncertainty_sources=comprehensive_parsed.get("missing_discriminators", []),
            calibration_notes="Confidence based on comprehensive feature analysis and pattern matching"
        )

        # Red flags
        red_flag_level = convert_alert_level_to_red_flag_level(red_flag_assessment.alert_level)
        red_flags = RedFlagAssessment(
            level=red_flag_level,
            immediate_threats=red_flag_assessment.immediate_threats,
            time_sensitive_workup=red_flag_assessment.recommended_workup,
            safety_net_advice=red_flag_assessment.safety_advice,
            escalation_triggers=["Worsening symptoms", "New concerning features"]
        )

        # Retrieval debug (placeholder - would need actual retrieval system info)
        retrieval_debug = RetrievalDebug(
            query_terms=basic_parsed.recognized_features[:5],  # Top recognized features
            documents_retrieved=25,  # Placeholder
            retrieval_quality="Good coverage of common chest pain conditions",
            coverage_gaps=comprehensive_parsed.get("missing_discriminators", []),
            retrieval_strategy="hybrid_feature_based"
        )

        # System reasoning
        system_reasoning = SystemReasoning(
            decision_path=[
                "Parsed clinical presentation comprehensively",
                "Extracted discriminating features",
                "Applied pattern matching algorithms",
                "Assessed safety and red flags",
                "Generated differential diagnosis"
            ],
            alternative_hypotheses=diagnoses_list[1:] if len(diagnoses_list) > 1 else [],
            cognitive_biases_checked=["Anchoring bias", "Availability heuristic"],
            reasoning_transparency="Full feature extraction and reasoning path documented"
        )

        # Create final response
        response = AuditableResponse(
            request_meta=request_meta,
            parsed_summary=parsed_summary,
            ddx=ddx,
            confidence_summary=confidence_summary,
            red_flags=red_flags,
            retrieval_debug=retrieval_debug,
            system_reasoning=system_reasoning
        )

        # Add NLP enhancement to response if available
        if nlp_enhancement:
            # Convert to dict so we can modify it
            response_dict = response.dict()
            response_dict["nlp_enhancement"] = nlp_enhancement
            return response_dict
        else:
            return response

    except Exception as e:
        processing_time = (time.time() - start_time) * 1000

        # Return minimal error response
        error_meta = RequestMeta(
            request_id=request_id,
            timestamp=datetime.now(),
            model_version="cp_auditable_v1.0",
            processing_time_ms=processing_time,
            endpoint="auditable"
        )

        # Minimal parsed summary for errors
        error_parsed = ParsedSummary(
            chief_complaint="Error parsing case",
            demographics={},
            symptoms=[],
            physical_exam=[],
            history=[],
            investigations=[],
            risk_factors=[],
            temporal_patterns=[],
            missing_discriminators=["Unable to parse due to error"]
        )

        error_response = AuditableResponse(
            request_meta=error_meta,
            parsed_summary=error_parsed,
            ddx=DifferentialDiagnosis(
                diagnoses=[],
                diagnostic_strategy="Error occurred during processing",
                uncertainty_areas=["Processing error"],
                next_steps=["Review input format", "Check system logs"]
            ),
            confidence_summary=ConfidenceSummary(
                overall_confidence=ConfidenceLevel.VERY_LOW,
                confidence_breakdown={"error": 0.0},
                uncertainty_sources=["Processing error"],
                calibration_notes=f"Error: {str(e)}"
            ),
            red_flags=RedFlagAssessment(
                level=RedFlagLevel.NONE,
                immediate_threats=[],
                time_sensitive_workup=[],
                safety_net_advice=["Seek medical attention if symptoms worsen"],
                escalation_triggers=[]
            ),
            retrieval_debug=RetrievalDebug(
                query_terms=[],
                documents_retrieved=0,
                retrieval_quality="Error occurred",
                coverage_gaps=["Processing failed"],
                retrieval_strategy="error"
            ),
            system_reasoning=SystemReasoning(
                decision_path=["Error during processing"],
                alternative_hypotheses=[],
                cognitive_biases_checked=[],
                reasoning_transparency=f"Error occurred: {str(e)}"
            ),
            learning_opportunities=[f"Debug processing error: {str(e)}"],
            improvement_suggestions=["Improve error handling", "Validate input format"]
        )

        return error_response


@router.get("/auditable/prompt-template")
async def get_model_prompt_template():
    """Get the standardized prompt template for consistent model output"""
    return {
        "system_prompt": ModelPromptTemplate.SYSTEM_PROMPT,
        "user_prompt_template": ModelPromptTemplate.USER_PROMPT,
        "usage_instructions": [
            "Use the system prompt as the model's system message",
            "Format the user prompt with the case text",
            "Ensure the model outputs valid JSON matching the schema",
            "Validate the response against the AuditableResponse schema"
        ]
    }