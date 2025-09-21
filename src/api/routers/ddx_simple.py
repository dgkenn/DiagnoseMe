#!/usr/bin/env python3
"""
LR-Powered DDX Router - Production Implementation
Provides Bayesian DDX with likelihood ratio evidence cache
Safety-first design with correlation buckets and composite scoring
"""

import time
import uuid
import re
import math
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field
import logging

from fastapi import APIRouter, HTTPException
from src.ddx.lr_cache import LRCache, FeatureMatch
from src.api.contract import build_success_bundle, build_error_bundle

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize LR Cache globally
lr_cache = LRCache()

# Composite scoring weights (bias-corrected)
SCORING_WEIGHTS = {
    "w_lr": 1.3,      # Likelihood ratio evidence (increased)
    "w_test": 1.1,    # Test results/objective findings
    "w_prior": 0.3,   # Prior probability (reduced to limit bias)
    "w_doc": 0.6,     # Documentation quality
    "w_feat": 0.9,    # Feature-based evidence
    "w_rec": 0.2      # Recency/temporal factors
}

# Enhanced regex-based feature extraction with discriminator fixes
FEATURE_PATTERNS = {
    # Red flag patterns - safety first
    "aortic_dissection": [
        r"tearing.*pain.*back",
        r"pulse.*deficit",
        r"blood pressure.*difference",
        r"interarm.*difference"
    ],
    "pe": [
        r"unilateral.*leg.*swelling",
        r"recent.*surgery",
        r"recent.*flight",
        r"hemoptysis",
        r"pleuritic.*pain"
    ],
    "acs_mi": [
        r"exertional.*pain",
        r"radiat\w+.*arm",
        r"diaphoresis",
        r"nausea.*vomiting",
        r"crushing.*pressure"
    ],
    "pneumothorax": [
        r"sudden.*pleuritic",
        r"decreased.*breath.*sounds",
        r"tall.*thin.*sudden"
    ],
    "pericarditis": [
        r"better.*leaning.*forward",
        r"worse.*supine",
        r"pleuritic.*quality",
        r"friction\s+rub",
        r"pericardial\s+rub"
    ],
    "costochondritis": [
        r"reproducible.*palpation",
        r"tender.*touch",
        r"localized.*chest.*wall"
    ],
    # GERD discriminators (high LR for GERD, negative LR for ACS)
    "gerd": [
        r"antacid.*(?:relief|better|help)",
        r"(?:relief|better|help).*antacid",
        r"responds.*antacid",
        r"antacid.*responds",
        r"worse.*(?:lying|supine|flat)",
        r"(?:lying|supine|flat).*worse",
        r"worse.*after.*(?:eating|meal|food)",
        r"after.*(?:eating|meal|food).*worse",
        r"burning.*(?:chest|retrosternal|substernal|epigastric)",
        r"(?:retrosternal|substernal|epigastric).*burning"
    ],
    # Anxiety/panic discriminators
    "anxiety": [
        r"palpitation",
        r"heart.*(?:racing|pounding|fluttering)",
        r"(?:racing|pounding|fluttering).*heart",
        r"(?:stress|anxiety|panic|worried|nervous)",
        r"(?:young|[12][0-9]).*(?:female|woman).*(?:stress|anxiety)",
        r"chest.*(?:tightness|tight)",
        r"feel.*(?:anxious|nervous|panicky)"
    ]
}

# Anti-ACS evidence with principled LR weighting
ANTI_ACS_EVIDENCE = {
    # Strong evidence against ACS (lambda=1.2, LR≈0.30)
    "strong": [
        {"pattern": r"antacid.*(?:relief|better|help)", "bucket": "acid_relief", "lambda": 1.2},
        {"pattern": r"responds.*antacid", "bucket": "acid_relief", "lambda": 1.2},
        {"pattern": r"better.*leaning.*forward", "bucket": "pericardial_positional", "lambda": 1.2},
        {"pattern": r"friction\s+rub", "bucket": "pericardial_positional", "lambda": 1.2},
        {"pattern": r"reproducible.*palpation", "bucket": "chestwall_tenderness", "lambda": 1.2},
        {"pattern": r"chest.*wall.*tender", "bucket": "chestwall_tenderness", "lambda": 1.2}
    ],
    # Moderate evidence against ACS (lambda=0.8, LR≈0.45)
    "moderate": [
        {"pattern": r"worse.*(?:lying|supine|flat)", "bucket": "esophageal_positional", "lambda": 0.8},
        {"pattern": r"worse.*after.*(?:eating|meal)", "bucket": "esophageal_positional", "lambda": 0.8},
        {"pattern": r"acid.*taste", "bucket": "acid_relief", "lambda": 0.8},
        {"pattern": r"regurgitation", "bucket": "acid_relief", "lambda": 0.8},
        {"pattern": r"palpitation", "bucket": "autonomic", "lambda": 0.8},
        {"pattern": r"panic|anxiety.*chest", "bucket": "autonomic", "lambda": 0.8}
    ],
    # Weak evidence against ACS (lambda=0.5, LR≈0.61)
    "weak": [
        {"pattern": r"burning.*(?:chest|retrosternal|substernal)", "bucket": "esophageal_positional", "lambda": 0.5},
        {"pattern": r"chest.*(?:tightness|tight)", "bucket": "autonomic", "lambda": 0.5}
    ]
}

# Negative evidence patterns (features that argue AGAINST diagnoses)
NEGATIVE_PATTERNS = {
    "acs_mi": [
        r"antacid.*(?:relief|better|help)",
        r"better.*leaning.*forward",
        r"reproducible.*palpation",
        r"pleuritic.*quality"
    ],
    "gerd": [
        r"exertional.*pain",
        r"diaphoresis",
        r"radiat\w+.*arm"
    ],
    "anxiety": [
        r"exertional.*pain",
        r"crushing.*pressure",
        r"diaphoresis"
    ]
}

# Bucket caps to prevent over-correction
BUCKET_CAPS = {
    "anti_acs": 2.0,
    "acid_relief": 1.5,
    "esophageal_positional": 1.2,
    "pericardial_positional": 1.5,
    "chestwall_tenderness": 1.2,
    "autonomic": 1.0
}

# Diagnosis priors (bias-corrected)
DIAGNOSIS_PRIORS = {
    "acs_mi": 0.15,  # Reduced from 0.20 to mitigate over-prediction bias
    "costochondritis": 0.15,
    "gerd": 0.12,
    "anxiety": 0.10,
    "pericarditis": 0.08,
    "pe": 0.05,
    "pneumonia": 0.04,
    "pneumothorax": 0.02,
    "aortic_dissection": 0.01
}

# Red flag diagnoses for safety overlay
RED_FLAG_DIAGNOSES = {"acs_mi", "aortic_dissection", "pe", "pneumothorax"}

# Friendly names for display
DIAGNOSIS_NAMES = {
    "acs_mi": "Acute Coronary Syndrome / MI",
    "aortic_dissection": "Aortic Dissection",
    "pe": "Pulmonary Embolism",
    "pneumothorax": "Pneumothorax",
    "pericarditis": "Pericarditis/Myopericarditis",
    "costochondritis": "Costochondritis/MSK chest wall pain",
    "gerd": "GERD/Esophagitis",
    "anxiety": "Anxiety/Panic",
    "pneumonia": "Pneumonia"
}


class DdxRequest(BaseModel):
    """Simple DDX request matching trainer expectations"""
    case_data: Optional[Dict[str, Any]] = Field(None, description="Case data with presentation text (legacy format)")

    # Direct evaluation framework format
    case_id: Optional[str] = Field(None, description="Case identifier")
    presentation: Optional[str] = Field(None, description="Clinical presentation text")
    patient_info: Optional[Dict[str, Any]] = Field(None, description="Patient demographics")
    ground_truth: Optional[Dict[str, Any]] = Field(None, description="Ground truth data (ignored)")


class DiagnosisItem(BaseModel):
    """Single diagnosis with probability"""
    diagnosis: str
    probability: float
    reasoning: Optional[str] = None


class DdxResponse(BaseModel):
    """Simple DDX response for trainer compatibility"""
    request_meta: Dict[str, Any]
    audit: Dict[str, Any]
    parsing_summary: Dict[str, Any]
    retrieval_debug: Dict[str, Any]
    candidate_generation: Dict[str, Any]
    scoring_breakdown: Dict[str, Any]
    calibration_debug: Dict[str, Any]
    red_flag_overlay: Dict[str, Any]
    clarify_loop: Dict[str, Any]
    conformal_uncertainty: Dict[str, Any]
    ood_detection: Dict[str, Any]
    final_output: Dict[str, Any]
    failure_diagnosis: Dict[str, Any]
    timings_ms: Dict[str, Any]
    redaction_log: List[str]


def extract_features_legacy(text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Enhanced feature extraction with positive and negative evidence"""
    text_lower = text.lower()

    extracted_features = []
    matched_diagnoses = set()
    negative_evidence = {}

    # Extract positive features
    for diagnosis, patterns in FEATURE_PATTERNS.items():
        for pattern in patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                extracted_features.append({
                    "name": pattern.replace(".*", " ").replace("\\w+", ""),
                    "matched_span": match.group(),
                    "negated": False,
                    "dx_votes": [diagnosis],
                    "evidence_type": "positive"
                })
                matched_diagnoses.add(diagnosis)

    # Extract negative evidence (features that argue AGAINST diagnoses)
    for diagnosis, patterns in NEGATIVE_PATTERNS.items():
        negative_evidence[diagnosis] = []
        for pattern in patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                negative_evidence[diagnosis].append({
                    "name": f"negative_{pattern.replace('.*', '_').replace('\\w+', '')}",
                    "matched_span": match.group(),
                    "evidence_type": "negative",
                    "against_dx": diagnosis
                })

    return {
        "features": extracted_features,
        "matched_diagnoses": matched_diagnoses,
        "negative_evidence": negative_evidence
    }


def extract_features_lr(text: str) -> List[FeatureMatch]:
    """Extract features using LR cache with canonical mapping"""
    return lr_cache.extract_features(text)


def apply_safety_overlay(scores: Dict[str, float], matched_diagnoses: set) -> Dict[str, Any]:
    """Apply safety-first red flag overlay"""
    overlay_applied = False
    floors_applied = {}
    matched_red_flags = []

    # Check for red flag diagnoses
    for diagnosis in matched_diagnoses:
        if diagnosis in RED_FLAG_DIAGNOSES:
            # Apply probability floor for red flags
            min_prob = 0.25
            if scores.get(diagnosis, 0) < min_prob:
                scores[diagnosis] = min_prob
                floors_applied[diagnosis] = min_prob
                overlay_applied = True
            matched_red_flags.append(diagnosis)

    return {
        "applied": overlay_applied,
        "floors": floors_applied,
        "spans": [{"dx": dx, "text": f"Red flag pattern for {dx}"} for dx in matched_red_flags]
    }


def apply_anti_acs_evidence(text: str) -> Dict[str, float]:
    """Apply principled LR-based anti-ACS evidence with bucket caps"""
    text_lower = text.lower()
    bucket_evidence = {}

    # Process all anti-ACS evidence patterns
    for strength_level, patterns in ANTI_ACS_EVIDENCE.items():
        for pattern_info in patterns:
            pattern = pattern_info["pattern"]
            bucket = pattern_info["bucket"]
            lambda_val = pattern_info["lambda"]

            matches = re.finditer(pattern, text_lower)
            for match in matches:
                if bucket not in bucket_evidence:
                    bucket_evidence[bucket] = 0.0
                bucket_evidence[bucket] += lambda_val

    # Apply bucket caps
    for bucket, evidence in bucket_evidence.items():
        if bucket in BUCKET_CAPS:
            bucket_evidence[bucket] = min(evidence, BUCKET_CAPS[bucket])

    # Calculate total anti-ACS lambda (capped)
    total_anti_acs = sum(bucket_evidence.values())
    total_anti_acs = min(total_anti_acs, BUCKET_CAPS["anti_acs"])

    return {
        "total_lambda": total_anti_acs,
        "bucket_breakdown": bucket_evidence,
        "lr_equivalent": math.exp(-total_anti_acs) if total_anti_acs > 0 else 1.0
    }

def compute_scores_legacy(text: str, extracted_features: Dict[str, Any]) -> Dict[str, float]:
    """Enhanced scoring with principled LR-based evidence"""
    scores = DIAGNOSIS_PRIORS.copy()

    # Positive feature-based scoring
    for feature in extracted_features["features"]:
        for dx in feature["dx_votes"]:
            if dx in scores:
                # Enhanced boost weighting by feature type
                if dx in ["gerd", "anxiety"]:
                    scores[dx] += 0.4 * SCORING_WEIGHTS["w_feat"]
                else:
                    scores[dx] += 0.2 * SCORING_WEIGHTS["w_feat"]

    # Apply principled anti-ACS evidence
    anti_acs_evidence = apply_anti_acs_evidence(text)

    # Convert to log-odds space
    log_odds = {}
    for dx in scores:
        # Convert probability to log-odds
        prob = scores[dx]
        log_odds[dx] = math.log(prob / (1 - prob + 0.001))

        # Apply anti-ACS evidence to ACS diagnosis
        if dx == "acs_mi" and anti_acs_evidence["total_lambda"] > 0:
            log_odds[dx] -= anti_acs_evidence["total_lambda"]

    # Convert back to probabilities and normalize
    for dx in log_odds:
        scores[dx] = 1 / (1 + math.exp(-log_odds[dx]))

    # Softmax normalization
    total = sum(scores.values())
    if total > 0:
        scores = {dx: score / total for dx, score in scores.items()}

    return scores


def compute_composite_scores(lr_features: List[FeatureMatch], legacy_features: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Compute composite scores using weighted components"""

    # Convert priors to odds
    prior_odds = {dx: prior / (1 - prior) for dx, prior in DIAGNOSIS_PRIORS.items()}

    # Component 1: LR-based Bayesian scoring
    lr_odds, lr_debug = lr_cache.compute_bayesian_scores(lr_features, prior_odds)

    # Component 2: Legacy feature scoring for backward compatibility
    legacy_scores = compute_scores_legacy("", legacy_features)

    # Component 3: Test/objective findings (placeholder for future)
    test_scores = {dx: 1.0 for dx in DIAGNOSIS_PRIORS}  # Neutral for now

    # Component 4: Documentation quality (placeholder)
    doc_scores = {dx: 0.95 for dx in DIAGNOSIS_PRIORS}  # High quality assumed

    # Component 5: Recency/temporal factors (placeholder)
    rec_scores = {dx: 1.0 for dx in DIAGNOSIS_PRIORS}  # Neutral for now

    # Composite scoring with weighted geometric mean
    composite_scores = {}
    for dx in DIAGNOSIS_PRIORS:
        # Convert LR odds back to probabilities for combination
        lr_prob = lr_odds[dx] / (1 + lr_odds[dx])

        # Weighted geometric mean
        components = [
            (lr_prob, SCORING_WEIGHTS["w_lr"]),
            (legacy_scores[dx], SCORING_WEIGHTS["w_prior"]),
            (test_scores[dx], SCORING_WEIGHTS["w_test"]),
            (doc_scores[dx], SCORING_WEIGHTS["w_doc"]),
            (rec_scores[dx], SCORING_WEIGHTS["w_rec"])
        ]

        # Geometric mean with weights
        product = 1.0
        total_weight = 0.0
        for score, weight in components:
            if score > 0:  # Avoid log(0)
                product *= score ** weight
                total_weight += weight

        if total_weight > 0:
            composite_scores[dx] = product ** (1 / total_weight)
        else:
            composite_scores[dx] = DIAGNOSIS_PRIORS[dx]

    # Normalize to probabilities
    total = sum(composite_scores.values())
    if total > 0:
        composite_scores = {dx: score / total for dx, score in composite_scores.items()}

    debug_info = {
        "lr_debug": lr_debug,
        "component_scores": {
            "lr_probs": {dx: lr_odds[dx] / (1 + lr_odds[dx]) for dx in lr_odds},
            "legacy_scores": legacy_scores,
            "test_scores": test_scores,
            "doc_scores": doc_scores,
            "rec_scores": rec_scores
        },
        "weights": SCORING_WEIGHTS,
        "cache_coverage": lr_cache.get_cache_coverage()
    }

    return composite_scores, debug_info


def should_trigger_clarify(scores: Dict[str, float]) -> Dict[str, Any]:
    """Determine if clarification is needed"""
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    if len(sorted_scores) < 2:
        return {"triggered": False, "reason": "insufficient_candidates"}

    top1_prob = sorted_scores[0][1]
    top2_prob = sorted_scores[1][1]
    margin = top1_prob - top2_prob

    triggered = top1_prob < 0.60 or margin < 0.15
    reason = "top1<0.60" if top1_prob < 0.60 else "margin<0.15" if margin < 0.15 else "confident"

    # Generate simple clarifying questions for top differential
    questions = []
    if triggered and len(sorted_scores) >= 2:
        dx1, dx2 = sorted_scores[0][0], sorted_scores[1][0]

        # Simple question templates
        if dx1 == "acs_mi" and dx2 == "costochondritis":
            questions.append({
                "qid": "q1",
                "text": "Is the chest pain reproducible with firm palpation?",
                "bucket": "physical_exam",
                "choices": ["Yes", "No", "Not sure"]
            })
        elif dx1 == "acs_mi" and dx2 == "pe":
            questions.append({
                "qid": "q2",
                "text": "Do you have any unilateral leg swelling or recent immobilization?",
                "bucket": "history",
                "choices": ["Yes", "No", "Not sure"]
            })
        elif dx1 == "aortic_dissection" and dx2 == "acs_mi":
            questions.append({
                "qid": "q3",
                "text": "Does the pain have a tearing quality and radiate to your back?",
                "bucket": "symptom_character",
                "choices": ["Yes", "No", "Not sure"]
            })

    return {
        "triggered": triggered,
        "reason": reason,
        "suggested_questions": questions[:3]  # Max 3 questions
    }


@router.post("/ddx")
async def differential_diagnosis(request: DdxRequest) -> DdxResponse:
    """
    MVP Differential Diagnosis Endpoint

    Provides minimal but safe diagnosis with full audit trail.
    Safety-first approach with red flag overlay.
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())

    try:
        # Extract presentation text from either format
        if request.case_data and "presentation" in request.case_data:
            # Legacy format: {"case_data": {"presentation": "...", "age": 55, "sex": "M"}}
            presentation = request.case_data.get("presentation", "")
        elif request.presentation:
            # Evaluation framework format: {"presentation": "...", "patient_info": {"age": 55, "sex": "M"}}
            presentation = request.presentation
        else:
            raise HTTPException(status_code=400, detail="Missing presentation text")

        # Step 1: Parse features using both LR cache and legacy methods
        parse_start = time.time()
        lr_features = extract_features_lr(presentation)
        legacy_features = extract_features_legacy(presentation)
        parse_time = (time.time() - parse_start) * 1000

        # Step 2: Compute composite scores
        score_start = time.time()
        scores, composite_debug = compute_composite_scores(lr_features, legacy_features)
        score_time = (time.time() - score_start) * 1000

        # Step 3: Apply safety overlay FIRST
        # Combine matched diagnoses from both methods
        all_matched_diagnoses = set(legacy_features["matched_diagnoses"])
        for feature in lr_features:
            if not feature.negated:
                # Find diagnoses that have evidence for this feature
                for dx in DIAGNOSIS_PRIORS:
                    if lr_cache.get_evidence_for_feature(feature.canonical_key, dx):
                        all_matched_diagnoses.add(dx)

        red_flag_overlay = apply_safety_overlay(scores, all_matched_diagnoses)

        # Step 4: Check clarify trigger
        clarify_result = should_trigger_clarify(scores)

        # Step 5: Generate final DDX
        sorted_diagnoses = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:5]

        ddx_list = []
        for diagnosis_code, probability in sorted_diagnoses:
            ddx_list.append({
                "diagnosis": diagnosis_code,
                "prob": probability,
                "why": f"Composite scoring: LR evidence + pattern matching. {len([f for f in lr_features if lr_cache.get_evidence_for_feature(f.canonical_key, diagnosis_code)])} LR features.",
                "why_not": "Alternative patterns not strongly present" if probability < 0.3 else "",
                "citations": []
            })

        # Build comprehensive audit response
        total_time = (time.time() - start_time) * 1000

        request_meta = {
            "request_id": request_id,
            "timestamp": datetime.now().isoformat(),
            "model_version": "mvp_v1.0",
            "processing_time_ms": total_time
        }

        audit = {
            "parsing_summary": {
                "lr_features": [{
                    "canonical_key": f.canonical_key,
                    "original_text": f.original_text,
                    "negated": f.negated,
                    "confidence": f.confidence
                } for f in lr_features],
                "legacy_features": legacy_features["features"],
                "total_lr_features": len(lr_features),
                "total_legacy_features": len(legacy_features["features"]),
                "matched_diagnoses": list(all_matched_diagnoses),
                "features_extracted": len(lr_features) + len(legacy_features["features"]),
                "input_length": len(presentation),
                "discriminators_fired": len([f for f in lr_features if not f.negated])
            },
            "retrieval_debug": {
                "used": False,
                "notes": "MVP heuristic baseline - no retrieval implemented"
            },
            "candidate_generation": {
                "candidates": list(DIAGNOSIS_PRIORS.keys()),
                "why_included": "Adult chest pain differential scope",
                "generation_method": "prior_based"
            },
            "scoring_breakdown": {
                "priors": DIAGNOSIS_PRIORS,
                "composite_debug": composite_debug,
                "final_scores": scores,
                "scoring_method": "composite_lr_bayesian",
                "evidence_pieces_used": len([f for f in lr_features if not f.negated]),
                "retrieval_results": len(legacy_features["features"])
            },
            "calibration_debug": {
                "method": "none",
                "ece_estimate": None,
                "notes": "No calibration applied in MVP"
            },
            "red_flag_overlay": {
                "applied": red_flag_overlay.get("applied", False),
                "floors": red_flag_overlay.get("floors", {}),
                "spans": red_flag_overlay.get("spans", []),
                "expected_flags": []
            },
            "clarify_loop": clarify_result,
            "conformal_uncertainty": {
                "set_size": min(3, len([d for d in ddx_list if d["prob"] > 0.1])),
                "target_coverage": 0.95,
                "method": "score_based"
            },
            "ood_detection": {
                "score": 0.0,
                "threshold": 1.0,
                "notes": "No OOD detection in MVP"
            },
            "timings_ms": {
                "parse": parse_time,
                "score": score_time,
                "total": total_time
            },
            "redaction_log": []
        }

        # Generate conformal set (top 3 diagnoses)
        conformal_set = [item["diagnosis"] for item in ddx_list[:3]]

        # Use contract shim for normalized response
        return build_success_bundle(request_meta, ddx_list, conformal_set, audit)

    except Exception as e:
        # Error response with audit structure
        total_time = (time.time() - start_time) * 1000

        request_meta = {
            "request_id": request_id,
            "timestamp": datetime.now().isoformat(),
            "model_version": "mvp_v1.0",
            "processing_time_ms": total_time
        }

        audit = {
            "parsing_summary": {"features": [], "error": str(e)},
            "scoring_breakdown": {"error": str(e)},
            "red_flag_overlay": {"applied": False, "error": str(e)},
            "timings_ms": {"total": total_time}
        }

        # Use contract shim for structured error response
        return build_error_bundle(request_meta, "ddx", "PROCESSING_ERROR", str(e), True, audit)


@router.post("/clarify")
async def clarify_diagnosis(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    MVP Clarify endpoint - returns questions when confidence is low
    """
    # For MVP: return empty list or simple questions
    # Real implementation would use the clarify_loop logic from /ddx

    return {
        "clarifications": [],
        "notes": "MVP implementation - clarify logic integrated in /ddx endpoint"
    }


@router.post("/rerank")
async def rerank_with_answers(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    MVP Rerank endpoint - accepts answers but no-ops until LR cache is ready
    """
    # For MVP: log answers and return unchanged DDX
    answers = request.get("answers", [])
    ddx = request.get("ddx", [])

    return {
        "ddx": ddx,  # Return unchanged for now
        "notes": f"MVP implementation - logged {len(answers)} answers, no reranking applied",
        "answers_applied": answers
    }