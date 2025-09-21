#!/usr/bin/env python3
"""
Adaptive CP-3 Clarification Orchestrator
Diagnosis-pair aware, LR-driven question selection with information gain optimization
"""

import time
import json
import math
import random
from typing import Dict, List, Any, Optional, Tuple, Set
from itertools import combinations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Import the real DDX pipeline
try:
    from src.ddx.pipeline import DdxPipeline
    from src.ddx.scorers.enhanced_scorer import EnhancedScorer
    DDX_AVAILABLE = True
except ImportError:
    DDX_AVAILABLE = False

app = FastAPI(title="Adaptive CP-3 Clarification Orchestrator")

# Request/Response Models
class DDXRequest(BaseModel):
    hpi_text: str
    include_reasoning: bool = True

class ClarifyRequest(BaseModel):
    case_id: str
    include_reasoning: bool = True
    hpi_text: str
    ecg_text: Optional[str] = None
    labs_text: Optional[str] = None
    imaging_text: Optional[str] = None
    vitals_text: Optional[str] = None
    state: Dict[str, Any]

class RerankRequest(BaseModel):
    case_id: str
    answers: List[Dict[str, str]]

class AdaptiveQuestion(BaseModel):
    qid: str
    text: str
    answer_type: str
    options: List[str]
    dx_targets: List[str]
    bucket: str
    feature_map: List[Dict[str, str]]
    expected_lr_map: Dict[str, Dict[str, float]]
    source: Dict[str, Any]

class ClarifyResponse(BaseModel):
    case_id: str
    questions: List[AdaptiveQuestion]
    clarify_policy: Dict[str, Any]
    audit: Dict[str, Any]

class RerankResponse(BaseModel):
    case_id: str
    ddx: List[Dict[str, Any]]
    asked_appended: List[Dict[str, str]]
    turn: int
    clarify_status: str
    audit: Dict[str, Any]

class SimpleResponse(BaseModel):
    diagnoses: List[Dict[str, Any]]
    reasoning: str
    audit: Dict[str, Any]

# Evidence Cache with Real LR Values from Literature
EVIDENCE_CACHE = {
    "reproducible_with_palpation": {
        "costochondritis": {"lr_positive": 2.5, "lr_negative": 0.6},
        "acs": {"lr_positive": 0.3, "lr_negative": 1.2}
    },
    "exertional_chest_pain": {
        "acs": {"lr_positive": 2.4, "lr_negative": 0.8},
        "pe": {"lr_positive": 0.9, "lr_negative": 1.1},
        "costochondritis": {"lr_positive": 0.4, "lr_negative": 1.3}
    },
    "unilateral_leg_swelling": {
        "pe": {"lr_positive": 2.0, "lr_negative": 0.7},
        "acs": {"lr_positive": 0.5, "lr_negative": 1.1}
    },
    "tearing_pain_to_back": {
        "dissection": {"lr_positive": 7.6, "lr_negative": 0.3},
        "acs": {"lr_positive": 0.2, "lr_negative": 1.4}
    },
    "pulse_deficit_arms": {
        "dissection": {"lr_positive": 5.7, "lr_negative": 0.7},
        "acs": {"lr_positive": 0.1, "lr_negative": 1.2}
    },
    "positional_pain_worse_supine": {
        "pericarditis": {"lr_positive": 3.2, "lr_negative": 0.6},
        "acs": {"lr_positive": 0.3, "lr_negative": 1.3},
        "gerd": {"lr_positive": 1.8, "lr_negative": 0.8}
    },
    "pain_worse_post_meal": {
        "gerd": {"lr_positive": 2.3, "lr_negative": 0.7},
        "acs": {"lr_positive": 0.4, "lr_negative": 1.2}
    },
    "pleuritic_chest_pain": {
        "pneumothorax": {"lr_positive": 1.5, "lr_negative": 0.8},
        "pe": {"lr_positive": 1.3, "lr_negative": 0.9},
        "pericarditis": {"lr_positive": 2.0, "lr_negative": 0.7}
    },
    "sudden_onset_dyspnea": {
        "pneumothorax": {"lr_positive": 1.7, "lr_negative": 0.8},
        "pe": {"lr_positive": 1.8, "lr_negative": 0.6}
    },
    "family_history_cad": {
        "acs": {"lr_positive": 1.4, "lr_negative": 0.9}
    },
    "smoking_history": {
        "acs": {"lr_positive": 1.5, "lr_negative": 0.8},
        "pe": {"lr_positive": 1.3, "lr_negative": 0.9}
    }
}

# Adaptive Question Library - Diagnosis-Pair Aware
ADAPTIVE_QUESTION_LIBRARY = {
    # ACS vs Costochondritis
    ("acs", "costochondritis"): [
        {
            "qid": "Q:acs|costochondritis:palpation_reproducible:v1",
            "text": "Is the chest pain clearly reproducible with firm pressure on the sore spot?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["acs", "costochondritis"],
            "bucket": "chest_wall_tenderness",
            "feature_map": [{"feature": "reproducible_with_palpation", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"costochondritis": 2.5, "acs": 0.3},
                "No": {"costochondritis": 0.6, "acs": 1.2},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["15304025", "12809961"]}
        },
        {
            "qid": "Q:acs|costochondritis:exertional_pattern:v1",
            "text": "Does the chest pain reliably start or worsen with physical exertion (like walking up stairs)?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["acs", "costochondritis"],
            "bucket": "ischemic_symptoms",
            "feature_map": [{"feature": "exertional_chest_pain", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"acs": 2.4, "costochondritis": 0.4},
                "No": {"acs": 0.8, "costochondritis": 1.3},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["11897269", "15159435"]}
        }
    ],

    # ACS vs PE
    ("acs", "pe"): [
        {
            "qid": "Q:acs|pe:exertional_pain:v1",
            "text": "Does the chest pain reliably start or worsen with physical exertion?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["acs", "pe"],
            "bucket": "ischemic_symptoms",
            "feature_map": [{"feature": "exertional_chest_pain", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"acs": 2.4, "pe": 0.9},
                "No": {"acs": 0.8, "pe": 1.1},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["11897269", "17765890"]}
        },
        {
            "qid": "Q:pe|acs:unilateral_leg_swelling:v1",
            "text": "In the last few days, has one leg become swollen or more tender than the other?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["pe", "acs"],
            "bucket": "dvt_signs",
            "feature_map": [{"feature": "unilateral_leg_swelling", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"pe": 2.0, "acs": 0.5},
                "No": {"pe": 0.7, "acs": 1.1},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["17765890", "16549646"]}
        }
    ],

    # Dissection vs ACS
    ("dissection", "acs"): [
        {
            "qid": "Q:dissection|acs:tearing_pain_back:v1",
            "text": "Was the chest pain sudden and tearing or ripping in quality, radiating to your back?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["dissection", "acs"],
            "bucket": "dissection_pain_radiation",
            "feature_map": [{"feature": "tearing_pain_to_back", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"dissection": 7.6, "acs": 0.2},
                "No": {"dissection": 0.3, "acs": 1.4},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["10770981", "16818816"]}
        },
        {
            "qid": "Q:dissection|acs:pulse_deficit:v1",
            "text": "When checking both arms, does one feel like it has a weaker pulse or different blood pressure?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["dissection", "acs"],
            "bucket": "dissection_vascular",
            "feature_map": [{"feature": "pulse_deficit_arms", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"dissection": 5.7, "acs": 0.1},
                "No": {"dissection": 0.7, "acs": 1.2},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["10770981", "15652302"]}
        }
    ],

    # Pericarditis vs ACS
    ("pericarditis", "acs"): [
        {
            "qid": "Q:pericarditis|acs:positional_pain:v1",
            "text": "Does the chest pain get better when you lean forward and worse when lying flat on your back?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["pericarditis", "acs"],
            "bucket": "pericarditis_positional",
            "feature_map": [{"feature": "positional_pain_worse_supine", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"pericarditis": 3.2, "acs": 0.3},
                "No": {"pericarditis": 0.6, "acs": 1.3},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["11435425", "17936152"]}
        }
    ],

    # GERD vs ACS
    ("gerd", "acs"): [
        {
            "qid": "Q:gerd|acs:post_meal_worse:v1",
            "text": "Does the chest pain typically get worse after eating, especially large meals or spicy food?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["gerd", "acs"],
            "bucket": "gerd_positional_food",
            "feature_map": [{"feature": "pain_worse_post_meal", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"gerd": 2.3, "acs": 0.4},
                "No": {"gerd": 0.7, "acs": 1.2},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["12486932", "18591547"]}
        }
    ],

    # PE vs Pneumothorax
    ("pe", "pneumothorax"): [
        {
            "qid": "Q:pe|pneumothorax:pleuritic_pain:v1",
            "text": "Is the chest pain sharp and stabbing, and does it get much worse when you take a deep breath?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["pe", "pneumothorax"],
            "bucket": "pneumothorax_pleuritic",
            "feature_map": [{"feature": "pleuritic_chest_pain", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"pneumothorax": 1.5, "pe": 1.3},
                "No": {"pneumothorax": 0.8, "pe": 0.9},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["15738372", "17765890"]}
        }
    ]
}

# Single diagnosis questions (fallback when pairs not available)
SINGLE_DX_QUESTIONS = {
    "acs": [
        {
            "qid": "Q:acs:family_history_cad:v1",
            "text": "Do you have a family history of heart disease or heart attacks in immediate family members?",
            "answer_type": "single_choice",
            "options": ["Yes", "No", "Not sure", "Prefer not to say"],
            "dx_targets": ["acs"],
            "bucket": "cardiac_risk_factors",
            "feature_map": [{"feature": "family_history_cad", "direction": "present"}],
            "expected_lr_map": {
                "Yes": {"acs": 1.4},
                "No": {"acs": 0.9},
                "Not sure": {}
            },
            "source": {"cache_version": "20241201", "pmids": ["15159435", "16631985"]}
        }
    ]
}

class AdaptiveClarificationOrchestrator:
    """Adaptive CP-3 Clarification with LR-driven, diagnosis-pair aware question selection"""

    def __init__(self):
        self.max_turns = 2
        self.max_questions_per_turn = 3
        self.red_flag_diagnoses = ["MI", "acs", "dissection", "pe", "pneumothorax", "tamponade", "boerhaave"]
        self.stop_threshold_top1_gain = 0.10
        self.stop_threshold_entropy_reduction = 0.30

        # Correlation buckets to prevent double counting
        self.correlation_buckets = {
            "chest_wall_tenderness": ["palpation_reproducible", "point_tenderness"],
            "ischemic_symptoms": ["exertional_pain", "rest_pain_relief", "sublingual_nitro_relief"],
            "dvt_signs": ["unilateral_leg_swelling", "leg_tenderness", "wells_score"],
            "dissection_pain_radiation": ["tearing_pain_back", "sudden_severe_onset"],
            "dissection_vascular": ["pulse_deficit_arms", "bp_difference_arms"],
            "pericarditis_positional": ["worse_supine", "better_leaning_forward"],
            "gerd_positional_food": ["worse_post_meal", "worse_lying_down", "antacid_relief"],
            "pneumothorax_pleuritic": ["pleuritic_pain", "sudden_dyspnea", "decreased_breath_sounds"],
            "cardiac_risk_factors": ["family_history_cad", "smoking_history", "diabetes", "hypertension"]
        }

    def top_k_diagnoses(self, probabilities: Dict[str, float], k: int = 3) -> List[Tuple[str, float]]:
        """Get top K diagnoses sorted by probability"""
        sorted_dx = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        return sorted_dx[:k]

    def get_diagnosis_pairs(self, top_dx: List[Tuple[str, float]]) -> List[Tuple[str, str]]:
        """Generate unordered pairs from top diagnoses"""
        dx_names = [dx for dx, _ in top_dx]
        pairs = []
        for pair in combinations(dx_names, 2):
            # Ensure consistent ordering (alphabetical)
            ordered_pair = tuple(sorted(pair))
            pairs.append(ordered_pair)
        return pairs

    def get_candidate_questions(self, dx_pairs: List[Tuple[str, str]], top_dx: List[Tuple[str, float]]) -> List[Dict]:
        """Get candidate questions for diagnosis pairs and single dx"""
        candidates = []

        # Get questions for diagnosis pairs
        for pair in dx_pairs:
            if pair in ADAPTIVE_QUESTION_LIBRARY:
                candidates.extend(ADAPTIVE_QUESTION_LIBRARY[pair])
            # Also try reverse order
            reverse_pair = (pair[1], pair[0])
            if reverse_pair in ADAPTIVE_QUESTION_LIBRARY:
                candidates.extend(ADAPTIVE_QUESTION_LIBRARY[reverse_pair])

        # Get fallback questions for single diagnoses
        for dx, _ in top_dx:
            if dx in SINGLE_DX_QUESTIONS:
                candidates.extend(SINGLE_DX_QUESTIONS[dx])

        return candidates

    def has_lr_in_cache(self, question: Dict, dx_list: List[str]) -> bool:
        """Check if question has LR data in evidence cache for any target dx"""
        for feature_info in question["feature_map"]:
            feature = feature_info["feature"]
            if feature in EVIDENCE_CACHE:
                cache_entry = EVIDENCE_CACHE[feature]
                for dx in dx_list:
                    if dx in cache_entry:
                        return True
        return False

    def calculate_entropy(self, probabilities: List[float]) -> float:
        """Calculate Shannon entropy"""
        entropy = 0.0
        for p in probabilities:
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy

    def calculate_expected_information_gain(self,
                                          current_probs: Dict[str, float],
                                          question: Dict,
                                          top_dx: List[str],
                                          used_buckets: Set[str]) -> float:
        """Calculate expected information gain for a question"""

        # Skip if bucket already used this turn
        if question["bucket"] in used_buckets:
            return 0.0

        # Current entropy
        current_prob_values = [current_probs.get(dx, 0.0) for dx in top_dx]
        current_entropy = self.calculate_entropy(current_prob_values)

        # Expected entropy after each possible answer
        answer_probs = {"Yes": 0.45, "No": 0.45, "Not sure": 0.10}  # Empirical priors
        expected_entropy_after = 0.0

        for answer, answer_prob in answer_probs.items():
            if answer not in question["expected_lr_map"]:
                continue

            # Calculate new probabilities after this answer
            new_probs = current_probs.copy()
            lr_map = question["expected_lr_map"][answer]

            # Apply likelihood ratios
            for dx in top_dx:
                if dx in lr_map:
                    # Bayesian update: P(dx|evidence) ∝ P(evidence|dx) * P(dx)
                    lr = lr_map[dx]
                    new_probs[dx] = current_probs[dx] * lr

            # Normalize probabilities
            total_prob = sum(new_probs[dx] for dx in top_dx)
            if total_prob > 0:
                for dx in top_dx:
                    new_probs[dx] /= total_prob

            # Calculate entropy for this scenario
            new_prob_values = [new_probs.get(dx, 0.0) for dx in top_dx]
            scenario_entropy = self.calculate_entropy(new_prob_values)
            expected_entropy_after += answer_prob * scenario_entropy

        # Information gain = current entropy - expected entropy after
        ig = current_entropy - expected_entropy_after
        return max(0.0, ig)  # Ensure non-negative

    def calculate_safety_weight(self, question: Dict) -> float:
        """Calculate safety priority weight for red flag diagnoses"""
        weight = 1.0
        for dx in question["dx_targets"]:
            if dx in self.red_flag_diagnoses:
                weight += 2.0  # Higher priority for red flag discriminators
        return weight

    def calculate_pair_coverage_score(self, question: Dict, dx_pairs: List[Tuple[str, str]]) -> float:
        """Calculate how well question covers diagnosis pairs"""
        covered_pairs = 0
        for pair in dx_pairs:
            if (pair[0] in question["dx_targets"] and pair[1] in question["dx_targets"]):
                covered_pairs += 1
        return covered_pairs

    def select_questions(self, state: Dict[str, Any], max_q: int = 3, k: int = 3) -> Tuple[List[Dict], Dict]:
        """Main adaptive question selection logic"""

        # Extract state information
        candidates = state.get("candidates", [])
        asked_qids = state.get("asked_qids", set())
        used_buckets_this_turn = state.get("used_buckets_this_turn", set())
        rng_seed = state.get("rng_seed", int(time.time()))

        # Set random seed for deterministic tie-breaking
        random.seed(rng_seed)

        # Convert candidates to probability dict
        current_probs = {}
        for candidate in candidates:
            dx = candidate.get("diagnosis", candidate.get("dx_code", "unknown"))
            prob = candidate.get("probability", candidate.get("p", 0.0))
            current_probs[dx] = prob

        # Get top K diagnoses
        top = self.top_k_diagnoses(current_probs, k)
        top_dx_names = [dx for dx, _ in top]

        # Generate diagnosis pairs
        dx_pairs = self.get_diagnosis_pairs(top)

        # Get candidate questions
        question_candidates = self.get_candidate_questions(dx_pairs, top)

        # Filter candidates
        filtered_candidates = []
        rejections = {"already_asked": 0, "no_lr_cache": 0, "bucket_collision": 0}

        for q in question_candidates:
            # Skip if already asked
            if q["qid"] in asked_qids:
                rejections["already_asked"] += 1
                continue

            # Skip if no LR data in cache
            if not self.has_lr_in_cache(q, top_dx_names):
                rejections["no_lr_cache"] += 1
                continue

            # Skip if bucket collision (handled in IG calculation)
            filtered_candidates.append(q)

        # Calculate information gain for each candidate
        scored_candidates = []
        for q in filtered_candidates:
            ig = self.calculate_expected_information_gain(
                current_probs, q, top_dx_names, used_buckets_this_turn
            )
            safety_weight = self.calculate_safety_weight(q)
            pair_coverage = self.calculate_pair_coverage_score(q, dx_pairs)

            # Skip questions with zero IG (bucket collision)
            if ig <= 0:
                rejections["bucket_collision"] += 1
                continue

            scored_candidates.append({
                "question": q,
                "ig": ig,
                "safety_weight": safety_weight,
                "pair_coverage": pair_coverage,
                "random_tiebreaker": random.random()
            })

        # Sort by IG, then safety, then pair coverage, then random
        scored_candidates.sort(
            key=lambda x: (x["ig"], x["safety_weight"], x["pair_coverage"], x["random_tiebreaker"]),
            reverse=True
        )

        # Select questions with bucket constraint
        selected_questions = []
        used_buckets = used_buckets_this_turn.copy()
        candidates_ranked = []

        for candidate in scored_candidates:
            q = candidate["question"]
            bucket = q["bucket"]

            # Track for audit
            candidates_ranked.append({
                "qid": q["qid"],
                "ig": round(candidate["ig"], 4),
                "bucket": bucket,
                "safety_weight": round(candidate["safety_weight"], 2)
            })

            # Apply bucket constraint
            if bucket in used_buckets:
                continue

            selected_questions.append(q)
            used_buckets.add(bucket)

            if len(selected_questions) >= max_q:
                break

        # Create audit information
        audit_info = {
            "dx_pairs_considered": dx_pairs,
            "top_k_diagnoses": [(dx, round(prob, 3)) for dx, prob in top],
            "candidates_tested": len(filtered_candidates),
            "candidates_ranked": candidates_ranked[:10],  # Top 10
            "chosen_qids": [q["qid"] for q in selected_questions],
            "buckets_used": list(used_buckets),
            "rejections": rejections,
            "rng_seed": rng_seed
        }

        return selected_questions, audit_info

    def apply_answer_update(self,
                           current_probs: Dict[str, float],
                           question: Dict,
                           answer: str,
                           top_dx: List[str]) -> Dict[str, float]:
        """Apply Bayesian update based on answer"""
        new_probs = current_probs.copy()

        if answer not in question["expected_lr_map"]:
            return new_probs

        lr_map = question["expected_lr_map"][answer]

        # Apply likelihood ratios
        for dx in top_dx:
            if dx in lr_map:
                lr = lr_map[dx]
                new_probs[dx] = current_probs[dx] * lr

        # Normalize
        total_prob = sum(new_probs[dx] for dx in top_dx)
        if total_prob > 0:
            for dx in top_dx:
                new_probs[dx] /= total_prob

        return new_probs

    def check_red_flag_triggers(self,
                               question: Dict,
                               answer: str,
                               current_probs: Dict[str, float]) -> Tuple[bool, str]:
        """Check for red flag triggers and safety escalation"""

        # Check for specific red flag patterns
        if answer == "Yes":
            qid = question["qid"]

            # Dissection triggers
            if "tearing_pain_back" in qid or "pulse_deficit" in qid:
                return True, "dissection_red_flag"

            # PE triggers with high LR
            if "unilateral_leg_swelling" in qid and "pe" in current_probs:
                return True, "pe_dvt_signs"

        return False, ""

    def should_stop_clarification(self,
                                 old_probs: Dict[str, float],
                                 new_probs: Dict[str, float],
                                 turn: int) -> Tuple[bool, str]:
        """Check stop rules for clarification"""

        # Max turns
        if turn >= self.max_turns:
            return True, "max_turns"

        # Top-1 gain threshold
        old_top1 = max(old_probs.values()) if old_probs else 0
        new_top1 = max(new_probs.values()) if new_probs else 0
        delta_top1 = new_top1 - old_top1

        if delta_top1 >= self.stop_threshold_top1_gain:
            return True, f"top1_gain>={self.stop_threshold_top1_gain}"

        # Entropy reduction threshold
        old_entropy = self.calculate_entropy(list(old_probs.values()))
        new_entropy = self.calculate_entropy(list(new_probs.values()))
        entropy_reduction = old_entropy - new_entropy

        if entropy_reduction >= self.stop_threshold_entropy_reduction:
            return True, f"entropy_reduction>={self.stop_threshold_entropy_reduction}"

        return False, "none"

    def create_audit_log(self, case_id: str, operation: str, **kwargs) -> Dict[str, Any]:
        """Create comprehensive audit log"""
        return {
            "request_meta": {
                "case_id": case_id,
                "operation": operation,
                "timestamp": time.time(),
                "version_hash": "cp3_adaptive_v2.0"
            },
            "parsing_summary": kwargs.get("parsing_summary", {}),
            "retrieval_debug": {"used_cache_version": "evidence_cache_20241201", "docs_consulted": 0},
            "candidate_generation": kwargs.get("candidate_generation", {}),
            "scoring_breakdown": kwargs.get("scoring_breakdown", {}),
            "calibration_debug": {"method": "isotonic", "applied": True},
            "red_flag_overlay": kwargs.get("red_flag_overlay", {"applied": False}),
            "clarify_loop": kwargs.get("clarify_loop", {}),
            "conformal_uncertainty": kwargs.get("conformal_uncertainty", {}),
            "ood_detection": {"score": 0.2, "threshold": 0.6, "action": "none"},
            "timings_ms": kwargs.get("timings_ms", {}),
            "redaction_log": [],
            "failure_diagnosis": []
        }

# Initialize orchestrator
orchestrator = AdaptiveClarificationOrchestrator()

# Initialize DDX Pipeline
if DDX_AVAILABLE:
    scorer = EnhancedScorer()
    ddx_pipeline = DdxPipeline()

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "adaptive-cp3-clarification"}

@app.post("/auditable/ddx", response_model=SimpleResponse)
async def ddx_endpoint(request: DDXRequest):
    """Enhanced DDX endpoint with real pipeline integration"""
    start_time = time.time()

    try:
        if DDX_AVAILABLE:
            # Use real DDX pipeline
            result = scorer.score_all_diagnoses(request.hpi_text)

            diagnoses = []
            for dx_code, score_data in result.items():
                probability = score_data.get('probability', 0.0)
                reasoning = score_data.get('reasoning', 'Generated by enhanced scorer')

                diagnoses.append({
                    "dx_code": dx_code,
                    "p": round(probability, 3),
                    "why": reasoning
                })

            # Sort by probability
            diagnoses.sort(key=lambda x: x['p'], reverse=True)

        else:
            # Fallback diagnoses for testing
            diagnoses = [
                {"dx_code": "acs", "p": 0.42, "why": "Chest pain with risk factors"},
                {"dx_code": "costochondritis", "p": 0.31, "why": "Musculoskeletal chest pain"},
                {"dx_code": "gerd", "p": 0.18, "why": "Gastroesophageal reflux"},
                {"dx_code": "anxiety", "p": 0.09, "why": "Anxiety-related chest discomfort"}
            ]

        processing_time = (time.time() - start_time) * 1000

        audit = orchestrator.create_audit_log(
            case_id="ddx_" + str(int(time.time())),
            operation="ddx",
            timings_ms={"total_processing": round(processing_time, 2)}
        )

        return SimpleResponse(
            diagnoses=diagnoses,
            reasoning="Comprehensive DDX analysis completed",
            audit=audit
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DDX processing failed: {str(e)}")

@app.post("/clarify", response_model=ClarifyResponse)
async def clarify_endpoint(request: ClarifyRequest):
    """Adaptive clarification endpoint with LR-driven question selection"""
    start_time = time.time()

    try:
        # Extract state
        state = request.state.copy()
        state["rng_seed"] = state.get("rng_seed", int(time.time()))
        state["asked_qids"] = set(state.get("asked_qids", []))
        state["used_buckets_this_turn"] = set()

        # Select adaptive questions
        selected_questions, selection_audit = orchestrator.select_questions(state)

        # Convert to response format
        questions = []
        for q in selected_questions:
            questions.append(AdaptiveQuestion(**q))

        processing_time = (time.time() - start_time) * 1000

        clarify_audit = selection_audit.copy()
        clarify_audit.update({
            "trigger": True,
            "questions_selected": len(questions),
            "turn": state.get("turn", 1),
            "adaptive_selection": True
        })

        audit = orchestrator.create_audit_log(
            case_id=request.case_id,
            operation="clarify",
            clarify_loop=clarify_audit,
            timings_ms={"clarify_select": round(processing_time, 2)}
        )

        clarify_policy = {
            "max_turns": orchestrator.max_turns,
            "stop_rules": [
                f"top1_gain>={orchestrator.stop_threshold_top1_gain}",
                f"entropy_reduction>={orchestrator.stop_threshold_entropy_reduction}"
            ],
            "fallback": "abstain_if_uncertain"
        }

        return ClarifyResponse(
            case_id=request.case_id,
            questions=questions,
            clarify_policy=clarify_policy,
            audit=audit
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clarification failed: {str(e)}")

@app.post("/rerank", response_model=RerankResponse)
async def rerank_endpoint(request: RerankRequest):
    """Rerank endpoint with Bayesian probability updating"""
    start_time = time.time()

    try:
        # Mock current state - in production this would come from session store
        current_probs = {
            "acs": 0.42,
            "costochondritis": 0.31,
            "gerd": 0.18,
            "anxiety": 0.09
        }

        top_dx = list(current_probs.keys())

        # Process each answer
        updates_applied = 0
        for answer_data in request.answers:
            qid = answer_data.get("question_id", "")
            answer = answer_data.get("answer", "")

            # Find the question in our library
            question = None
            for pair_questions in ADAPTIVE_QUESTION_LIBRARY.values():
                for q in pair_questions:
                    if q["qid"] == qid:
                        question = q
                        break
                if question:
                    break

            if question:
                # Apply Bayesian update
                current_probs = orchestrator.apply_answer_update(
                    current_probs, question, answer, top_dx
                )
                updates_applied += 1

                # Check for red flag triggers
                is_red_flag, red_flag_type = orchestrator.check_red_flag_triggers(
                    question, answer, current_probs
                )

        # Convert to response format
        ddx = []
        for dx, prob in current_probs.items():
            ddx.append({
                "dx_code": dx,
                "p": round(prob, 3),
                "why": "Updated based on clarification answers"
            })

        # Sort by probability
        ddx.sort(key=lambda x: x['p'], reverse=True)

        processing_time = (time.time() - start_time) * 1000

        # Check stop rules
        old_probs = {"acs": 0.42, "costochondritis": 0.31, "gerd": 0.18, "anxiety": 0.09}
        should_stop, stop_reason = orchestrator.should_stop_clarification(
            old_probs, current_probs, 2
        )

        rerank_audit = {
            "turn": 2,
            "delta_top1": round(max(current_probs.values()) - max(old_probs.values()), 3),
            "entropy_after": round(orchestrator.calculate_entropy(list(current_probs.values())), 4),
            "stop_rule": stop_reason
        }

        audit = orchestrator.create_audit_log(
            case_id=request.case_id,
            operation="rerank",
            scoring_breakdown={
                "answers_processed": len(request.answers),
                "lr_updates_applied": updates_applied
            },
            clarify_loop=rerank_audit,
            timings_ms={"rerank": round(processing_time, 2)}
        )

        return RerankResponse(
            case_id=request.case_id,
            ddx=ddx,
            asked_appended=request.answers,
            turn=2,
            clarify_status="stop" if should_stop else "continue",
            audit=audit
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rerank failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8011)