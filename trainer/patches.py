"""
Lever controller for DiagnoseMe recursive trainer
Generates minimal parameter adjustments based on failure analysis
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import copy
from .audit_digest import FailureTaxonomy
from .failures import analyze_failure_taxonomy


class LeverType(Enum):
    """Types of allowed parameter adjustments"""
    RETRIEVAL_ALPHA = "retrieval_alpha"
    RETRIEVAL_NPROBE = "retrieval_nprobe"
    RETRIEVAL_TOPK = "retrieval_topk"
    EVIDENCE_WEIGHT = "evidence_weight"
    PRIOR_WEIGHT = "prior_weight"
    PARSER_DISCRIMINATOR = "parser_discriminator"
    PARSER_NEGATION = "parser_negation"


@dataclass
class LeverAction:
    """Specification for a single lever adjustment"""
    lever_type: LeverType
    parameter_path: str  # Dot notation path to parameter
    current_value: Any
    new_value: Any
    delta: float
    justification: str
    failure_codes_addressed: List[str]
    safety_check_passed: bool
    estimated_impact: str  # "low", "medium", "high"


class LeverController:
    """Controls parameter adjustments based on failure analysis"""

    def __init__(self, config):
        self.config = config
        self.lever_caps = config.lever_caps

        # Priority order for lever selection (safety first)
        self.lever_priority = [
            LeverType.PARSER_DISCRIMINATOR,    # Fix parser issues first
            LeverType.PARSER_NEGATION,         # Fix negation issues
            LeverType.RETRIEVAL_ALPHA,         # Core retrieval tuning
            LeverType.RETRIEVAL_TOPK,          # Retrieval coverage
            LeverType.RETRIEVAL_NPROBE,        # Retrieval speed/accuracy
            LeverType.EVIDENCE_WEIGHT,         # Evidence weighting
            LeverType.PRIOR_WEIGHT,            # Prior adjustments (most conservative)
        ]

        # Failure code to lever mapping
        self.failure_to_lever_map = {
            # Parser failures (highest priority)
            "overlay:EXPECTED_FLAG_MISSED": [LeverType.PARSER_DISCRIMINATOR],
            "overlay:FLOOR_NOT_APPLIED": [LeverType.PARSER_DISCRIMINATOR],
            "parse:NEGATION_MISFIRE": [LeverType.PARSER_NEGATION],
            "parse:EMPTY_FEATURES": [LeverType.PARSER_DISCRIMINATOR],

            # Clarification failures
            "clarify:NO_QUESTIONS": [LeverType.RETRIEVAL_TOPK, LeverType.EVIDENCE_WEIGHT],
            "clarify:DELTA_TOO_SMALL": [LeverType.EVIDENCE_WEIGHT, LeverType.RETRIEVAL_ALPHA],
            "clarify:ANSWER_NOT_MAPPED": [LeverType.PARSER_DISCRIMINATOR],

            # Ranking failures
            "rank:EVIDENCE_ZEROED": [LeverType.EVIDENCE_WEIGHT, LeverType.RETRIEVAL_ALPHA],
            "rank:PRIORS_DOMINATE": [LeverType.PRIOR_WEIGHT, LeverType.EVIDENCE_WEIGHT],

            # Retrieval failures
            "retrieve:NO_RESULTS": [LeverType.RETRIEVAL_ALPHA, LeverType.RETRIEVAL_TOPK],
            "retrieve:QUERY_TOO_NARROW": [LeverType.RETRIEVAL_ALPHA],
            "retrieve:RETRACTED_DOMINATED": [LeverType.RETRIEVAL_TOPK],

            # Calibration failures
            "calibrate:CALIBRATOR_STALE": [],  # Handled by calibration refit
            "calibrate:S_OUT_OF_RANGE": [],   # Handled by calibration refit
        }

    def pick_lever(self, failure_taxonomy: FailureTaxonomy, current_metrics,
                   current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Pick the best lever to address dominant failures"""

        if not failure_taxonomy.failure_counts:
            return None

        # Check if infrastructure issues are dominant - refuse tuning if so
        infra_analysis = analyze_failure_taxonomy(failure_taxonomy.failure_counts)
        if infra_analysis["is_infra_dominant"]:
            # Log structured message about infrastructure dominance
            print(f"LEVER_CONTROLLER: Infrastructure failures dominant ({infra_analysis['infra_percentage']}%), "
                  f"refusing parameter tuning. Dominant codes: {[code for code, _ in infra_analysis['infra_failures'][:3]]}")
            return None

        # Get most frequent failures
        dominant_failures = failure_taxonomy.get_dominant_failures(top_k=3)

        # Find applicable levers
        applicable_levers = []
        for failure_code, count in dominant_failures:
            lever_types = self.failure_to_lever_map.get(failure_code, [])
            for lever_type in lever_types:
                applicable_levers.append((lever_type, failure_code, count))

        if not applicable_levers:
            return None

        # Sort by priority and failure frequency
        applicable_levers.sort(key=lambda x: (
            self.lever_priority.index(x[0]),  # Priority order
            -x[2]  # Failure frequency (descending)
        ))

        # Try each lever in order until we find a safe one
        for lever_type, failure_code, count in applicable_levers:
            action = self._generate_lever_action(
                lever_type, failure_code, current_config, current_metrics
            )

            if action and action.safety_check_passed:
                return action

        return None

    def _generate_lever_action(self, lever_type: LeverType, failure_code: str,
                              current_config: Dict[str, Any], current_metrics) -> Optional[LeverAction]:
        """Generate a specific lever action"""

        if lever_type == LeverType.RETRIEVAL_ALPHA:
            return self._generate_alpha_adjustment(failure_code, current_config)

        elif lever_type == LeverType.RETRIEVAL_NPROBE:
            return self._generate_nprobe_adjustment(failure_code, current_config)

        elif lever_type == LeverType.RETRIEVAL_TOPK:
            return self._generate_topk_adjustment(failure_code, current_config)

        elif lever_type == LeverType.EVIDENCE_WEIGHT:
            return self._generate_evidence_weight_adjustment(failure_code, current_config)

        elif lever_type == LeverType.PRIOR_WEIGHT:
            return self._generate_prior_weight_adjustment(failure_code, current_config)

        elif lever_type == LeverType.PARSER_DISCRIMINATOR:
            return self._generate_parser_discriminator_adjustment(failure_code, current_config)

        elif lever_type == LeverType.PARSER_NEGATION:
            return self._generate_parser_negation_adjustment(failure_code, current_config)

        return None

    def _generate_alpha_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate retrieval alpha adjustment"""

        current_alpha = current_config.get("model_config", {}).get("retrieval", {}).get("alpha", 0.5)

        # Determine adjustment direction based on failure type
        if failure_code in ["retrieve:NO_RESULTS", "retrieve:QUERY_TOO_NARROW"]:
            # Increase alpha to be more lenient in retrieval
            delta = self.lever_caps.alpha_delta
            new_alpha = min(current_alpha + delta, self.lever_caps.alpha_max)
            justification = "Increase alpha to improve retrieval coverage"

        elif failure_code in ["rank:EVIDENCE_ZEROED", "clarify:DELTA_TOO_SMALL"]:
            # Decrease alpha to be more selective
            delta = -self.lever_caps.alpha_delta
            new_alpha = max(current_alpha + delta, self.lever_caps.alpha_min)
            justification = "Decrease alpha to improve evidence quality"

        else:
            return None

        if abs(new_alpha - current_alpha) < 0.001:
            return None  # No meaningful change possible

        return LeverAction(
            lever_type=LeverType.RETRIEVAL_ALPHA,
            parameter_path="model_config.retrieval.alpha",
            current_value=current_alpha,
            new_value=new_alpha,
            delta=new_alpha - current_alpha,
            justification=justification,
            failure_codes_addressed=[failure_code],
            safety_check_passed=True,  # Alpha adjustments are generally safe
            estimated_impact="medium"
        )

    def _generate_nprobe_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate FAISS nprobe adjustment"""

        current_nprobe = current_config.get("model_config", {}).get("retrieval", {}).get("nprobe", 32)

        # Increase nprobe for better recall (at cost of speed)
        if failure_code in ["retrieve:NO_RESULTS", "clarify:NO_QUESTIONS"]:
            new_nprobe = min(current_nprobe + self.lever_caps.nprobe_delta, self.lever_caps.nprobe_max)
            justification = "Increase nprobe for better retrieval recall"

        else:
            return None

        if new_nprobe == current_nprobe:
            return None

        return LeverAction(
            lever_type=LeverType.RETRIEVAL_NPROBE,
            parameter_path="model_config.retrieval.nprobe",
            current_value=current_nprobe,
            new_value=new_nprobe,
            delta=new_nprobe - current_nprobe,
            justification=justification,
            failure_codes_addressed=[failure_code],
            safety_check_passed=True,
            estimated_impact="low"
        )

    def _generate_topk_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate retrieval topK adjustment"""

        current_topk = current_config.get("model_config", {}).get("retrieval", {}).get("topk", 200)

        if failure_code in ["retrieve:NO_RESULTS", "retrieve:RETRACTED_DOMINATED", "clarify:NO_QUESTIONS"]:
            # Increase topK for better coverage
            new_topk = min(current_topk + self.lever_caps.topk_delta, self.lever_caps.topk_max)
            justification = "Increase topK for better retrieval coverage"

        else:
            return None

        if new_topk == current_topk:
            return None

        return LeverAction(
            lever_type=LeverType.RETRIEVAL_TOPK,
            parameter_path="model_config.retrieval.topk",
            current_value=current_topk,
            new_value=new_topk,
            delta=new_topk - current_topk,
            justification=justification,
            failure_codes_addressed=[failure_code],
            safety_check_passed=True,
            estimated_impact="medium"
        )

    def _generate_evidence_weight_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate evidence weight adjustment"""

        evidence_weights = current_config.get("model_config", {}).get("scoring", {}).get("evidence_weights", {})

        # Identify which evidence weight to adjust based on failure
        if failure_code in ["rank:EVIDENCE_ZEROED"]:
            # Increase evidence weight
            weight_key = "w_lr"  # Likelihood ratio weight
            current_weight = evidence_weights.get(weight_key, 1.0)
            delta = self.lever_caps.evidence_weight_delta_max
            new_weight = current_weight + delta
            justification = "Increase likelihood ratio weight to use more evidence"

        elif failure_code in ["rank:PRIORS_DOMINATE"]:
            # Decrease prior influence by increasing evidence weight
            weight_key = "w_lr"
            current_weight = evidence_weights.get(weight_key, 1.0)
            delta = self.lever_caps.evidence_weight_delta_max
            new_weight = current_weight + delta
            justification = "Increase evidence weight to reduce prior dominance"

        else:
            return None

        # Safety check: don't make extreme adjustments
        if new_weight > 2.0 or new_weight < 0.1:
            return None

        return LeverAction(
            lever_type=LeverType.EVIDENCE_WEIGHT,
            parameter_path=f"model_config.scoring.evidence_weights.{weight_key}",
            current_value=current_weight,
            new_value=new_weight,
            delta=delta,
            justification=justification,
            failure_codes_addressed=[failure_code],
            safety_check_passed=True,
            estimated_impact="medium"
        )

    def _generate_prior_weight_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate prior weight adjustment (most conservative)"""

        prior_weights = current_config.get("model_config", {}).get("scoring", {}).get("prior_weights", {})

        if failure_code == "rank:PRIORS_DOMINATE":
            # Very conservative adjustment to reduce prior dominance
            weight_key = "w_prior"
            current_weight = prior_weights.get(weight_key, 1.0)
            delta = -self.lever_caps.prior_delta_max  # Small reduction
            new_weight = max(current_weight + delta, 0.5)  # Don't go below 0.5
            justification = "Slightly reduce prior weight to increase evidence influence"

        else:
            return None

        return LeverAction(
            lever_type=LeverType.PRIOR_WEIGHT,
            parameter_path=f"model_config.scoring.prior_weights.{weight_key}",
            current_value=current_weight,
            new_value=new_weight,
            delta=delta,
            justification=justification,
            failure_codes_addressed=[failure_code],
            safety_check_passed=True,
            estimated_impact="low"
        )

    def _generate_parser_discriminator_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate parser discriminator adjustment"""

        # Parser adjustments require careful analysis
        # For now, return a placeholder that indicates manual review needed
        return LeverAction(
            lever_type=LeverType.PARSER_DISCRIMINATOR,
            parameter_path="model_config.parser.discriminators",
            current_value="<requires_manual_review>",
            new_value="<requires_manual_review>",
            delta=0.0,
            justification=f"Parser discriminator needs manual review for {failure_code}",
            failure_codes_addressed=[failure_code],
            safety_check_passed=False,  # Requires manual intervention
            estimated_impact="high"
        )

    def _generate_parser_negation_adjustment(self, failure_code: str, current_config: Dict[str, Any]) -> Optional[LeverAction]:
        """Generate parser negation rule adjustment"""

        # Negation adjustments require careful analysis
        return LeverAction(
            lever_type=LeverType.PARSER_NEGATION,
            parameter_path="model_config.parser.negation_rules",
            current_value="<requires_manual_review>",
            new_value="<requires_manual_review>",
            delta=0.0,
            justification=f"Negation rules need manual review for {failure_code}",
            failure_codes_addressed=[failure_code],
            safety_check_passed=False,  # Requires manual intervention
            estimated_impact="high"
        )

    def apply_lever_action(self, action: LeverAction, config: Dict[str, Any]) -> Dict[str, Any]:
        """Apply lever action to configuration"""

        if not action.safety_check_passed:
            raise ValueError(f"Cannot apply unsafe lever action: {action.justification}")

        # Deep copy config to avoid mutations
        new_config = copy.deepcopy(config)

        # Apply the change using dot notation path
        self._set_nested_value(new_config, action.parameter_path, action.new_value)

        return new_config

    def _set_nested_value(self, config: Dict[str, Any], path: str, value: Any):
        """Set nested dictionary value using dot notation"""

        keys = path.split('.')
        current = config

        # Navigate to the parent of the target key
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]

        # Set the final value
        current[keys[-1]] = value

    def generate_diff_patch(self, action: LeverAction, old_config: Dict[str, Any],
                           new_config: Dict[str, Any]) -> str:
        """Generate a diff patch description for the change"""

        patch_lines = [
            f"--- Lever Action: {action.lever_type.value}",
            f"+++ {action.justification}",
            f"",
            f"@@ Parameter: {action.parameter_path} @@",
            f"-{action.parameter_path}: {action.current_value}",
            f"+{action.parameter_path}: {action.new_value}",
            f"",
            f"Delta: {action.delta:+.6f}",
            f"Addresses failures: {', '.join(action.failure_codes_addressed)}",
            f"Estimated impact: {action.estimated_impact}",
        ]

        return "\n".join(patch_lines)

    def validate_lever_action(self, action: LeverAction) -> Tuple[bool, List[str]]:
        """Validate that a lever action is safe and within bounds"""

        errors = []

        # Check lever-specific bounds
        if action.lever_type == LeverType.RETRIEVAL_ALPHA:
            if not (self.lever_caps.alpha_min <= action.new_value <= self.lever_caps.alpha_max):
                errors.append(f"Alpha value {action.new_value} outside bounds [{self.lever_caps.alpha_min}, {self.lever_caps.alpha_max}]")

            if abs(action.delta) > self.lever_caps.alpha_delta:
                errors.append(f"Alpha delta {abs(action.delta)} exceeds maximum {self.lever_caps.alpha_delta}")

        elif action.lever_type == LeverType.RETRIEVAL_NPROBE:
            if action.new_value > self.lever_caps.nprobe_max or action.new_value < 4:
                errors.append(f"Nprobe value {action.new_value} outside bounds [4, {self.lever_caps.nprobe_max}]")

        elif action.lever_type == LeverType.RETRIEVAL_TOPK:
            if not (self.lever_caps.topk_min <= action.new_value <= self.lever_caps.topk_max):
                errors.append(f"TopK value {action.new_value} outside bounds [{self.lever_caps.topk_min}, {self.lever_caps.topk_max}]")

        elif action.lever_type in [LeverType.EVIDENCE_WEIGHT, LeverType.PRIOR_WEIGHT]:
            if abs(action.delta) > self.lever_caps.evidence_weight_delta_max:
                errors.append(f"Weight delta {abs(action.delta)} exceeds maximum {self.lever_caps.evidence_weight_delta_max}")

        # Safety checks
        if action.lever_type in [LeverType.PARSER_DISCRIMINATOR, LeverType.PARSER_NEGATION]:
            if action.safety_check_passed:
                errors.append("Parser modifications require manual review and cannot be automatically applied")

        return len(errors) == 0, errors