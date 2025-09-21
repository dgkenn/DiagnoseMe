#!/usr/bin/env python3
"""
Entropy-based Uncertainty Detection for CP-3 Clarification Loop
Implements policy-compliant uncertainty triggers and entropy calculation
"""

import math
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum

class UncertaintyLevel(Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class UncertaintyAnalysis:
    uncertainty_level: UncertaintyLevel
    entropy: float
    top1_prob: float
    top1_top2_margin: float
    conformal_set_size: int
    should_clarify: bool
    reasoning: List[str]
    trigger_conditions: List[str]

class EntropyDetector:
    """Detects uncertainty and triggers clarification based on policy thresholds"""

    def __init__(self):
        # Policy thresholds from CP-3 specification
        self.LOW_CONFIDENCE_THRESHOLD = 0.60
        self.LOW_MARGIN_THRESHOLD = 0.15
        self.MAX_CONFORMAL_SET_SIZE = 3

        # Entropy thresholds
        self.HIGH_ENTROPY_THRESHOLD = 2.0
        self.CRITICAL_ENTROPY_THRESHOLD = 2.5

    def calculate_entropy(self, probabilities: List[float]) -> float:
        """Calculate Shannon entropy of probability distribution"""

        if not probabilities or sum(probabilities) == 0:
            return 0.0

        # Normalize probabilities
        total = sum(probabilities)
        normalized_probs = [p / total for p in probabilities]

        entropy = 0.0
        for prob in normalized_probs:
            if prob > 0:
                entropy -= prob * math.log2(prob)

        return entropy

    def analyze_uncertainty(self, ddx_results: List[Dict[str, Any]]) -> UncertaintyAnalysis:
        """Analyze uncertainty in DDX results and determine if clarification is needed"""

        if not ddx_results:
            return UncertaintyAnalysis(
                uncertainty_level=UncertaintyLevel.CRITICAL,
                entropy=float('inf'),
                top1_prob=0.0,
                top1_top2_margin=0.0,
                conformal_set_size=0,
                should_clarify=True,
                reasoning=["No diagnostic results available"],
                trigger_conditions=["no_results"]
            )

        # Extract probabilities
        probabilities = [result.get("prob", 0.0) for result in ddx_results]
        entropy = self.calculate_entropy(probabilities)

        # Get top 2 probabilities for margin calculation
        sorted_probs = sorted(probabilities, reverse=True)
        top1_prob = sorted_probs[0] if sorted_probs else 0.0
        top2_prob = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        top1_top2_margin = top1_prob - top2_prob

        # Calculate conformal prediction set size (diagnoses with significant probability)
        conformal_threshold = 0.05  # 5% minimum probability for inclusion
        conformal_set_size = sum(1 for prob in probabilities if prob >= conformal_threshold)

        # Apply policy trigger conditions
        trigger_conditions = []
        reasoning = []

        # Condition 1: Top probability too low
        if top1_prob < self.LOW_CONFIDENCE_THRESHOLD:
            trigger_conditions.append("low_top1_confidence")
            reasoning.append(f"Top diagnosis confidence ({top1_prob:.3f}) below threshold ({self.LOW_CONFIDENCE_THRESHOLD})")

        # Condition 2: Margin between top 2 too small
        if top1_top2_margin < self.LOW_MARGIN_THRESHOLD:
            trigger_conditions.append("low_margin")
            reasoning.append(f"Margin between top 2 diagnoses ({top1_top2_margin:.3f}) below threshold ({self.LOW_MARGIN_THRESHOLD})")

        # Condition 3: Too many plausible diagnoses
        if conformal_set_size > self.MAX_CONFORMAL_SET_SIZE:
            trigger_conditions.append("large_conformal_set")
            reasoning.append(f"Conformal prediction set size ({conformal_set_size}) exceeds threshold ({self.MAX_CONFORMAL_SET_SIZE})")

        # Determine uncertainty level based on entropy and triggers
        should_clarify = len(trigger_conditions) > 0

        if entropy >= self.CRITICAL_ENTROPY_THRESHOLD or len(trigger_conditions) >= 3:
            uncertainty_level = UncertaintyLevel.CRITICAL
        elif entropy >= self.HIGH_ENTROPY_THRESHOLD or len(trigger_conditions) >= 2:
            uncertainty_level = UncertaintyLevel.HIGH
        elif entropy >= 1.0 or len(trigger_conditions) >= 1:
            uncertainty_level = UncertaintyLevel.MODERATE
        else:
            uncertainty_level = UncertaintyLevel.LOW

        if not should_clarify:
            reasoning.append("All confidence thresholds met - no clarification needed")

        return UncertaintyAnalysis(
            uncertainty_level=uncertainty_level,
            entropy=entropy,
            top1_prob=top1_prob,
            top1_top2_margin=top1_top2_margin,
            conformal_set_size=conformal_set_size,
            should_clarify=should_clarify,
            reasoning=reasoning,
            trigger_conditions=trigger_conditions
        )

    def calculate_information_gain_potential(self, ddx_results: List[Dict[str, Any]],
                                           question_candidates: List[str]) -> Dict[str, float]:
        """Calculate potential information gain for each question candidate"""

        if not ddx_results or not question_candidates:
            return {}

        # Simple heuristic: questions that could distinguish between top diagnoses
        # have higher information gain potential
        probabilities = [result.get("prob", 0.0) for result in ddx_results]
        current_entropy = self.calculate_entropy(probabilities)

        information_gains = {}

        for question in question_candidates:
            # Estimate potential information gain
            # This is a simplified heuristic - in practice would use more sophisticated methods
            estimated_gain = self._estimate_question_value(question, ddx_results, current_entropy)
            information_gains[question] = estimated_gain

        return information_gains

    def _estimate_question_value(self, question: str, ddx_results: List[Dict[str, Any]],
                                current_entropy: float) -> float:
        """Estimate the information gain value of a question"""

        # Heuristic scoring based on question type and current uncertainty
        base_score = 1.0

        # Questions about specific symptoms get higher scores when diagnoses differ on them
        if any(keyword in question.lower() for keyword in ["pain", "chest", "radiation", "crushing"]):
            base_score *= 1.5

        # Questions about timing get moderate scores
        if any(keyword in question.lower() for keyword in ["when", "onset", "duration", "hours"]):
            base_score *= 1.2

        # Questions about associated symptoms get high scores for disambiguation
        if any(keyword in question.lower() for keyword in ["nausea", "diaphoresis", "dyspnea", "fever"]):
            base_score *= 1.4

        # Scale by current entropy (higher entropy = more valuable questions)
        entropy_multiplier = min(current_entropy / 2.0, 2.0)

        return base_score * entropy_multiplier

    def should_stop_clarification(self, before_analysis: UncertaintyAnalysis,
                                 after_analysis: UncertaintyAnalysis,
                                 turn_count: int) -> Tuple[bool, str]:
        """Determine if clarification should stop based on policy criteria"""

        # Policy stopping conditions:
        # 1. +10 pts top-1 improvement
        # 2. 30% entropy reduction
        # 3. After 2 turns maximum

        if turn_count >= 2:
            return True, "Maximum turns reached (2)"

        # Check for significant confidence improvement
        confidence_gain = after_analysis.top1_prob - before_analysis.top1_prob
        if confidence_gain >= 0.10:  # +10 pts = +0.10 probability
            return True, f"Significant confidence improvement (+{confidence_gain:.3f})"

        # Check for entropy reduction
        if before_analysis.entropy > 0:
            entropy_reduction = (before_analysis.entropy - after_analysis.entropy) / before_analysis.entropy
            if entropy_reduction >= 0.30:  # 30% reduction
                return True, f"Significant entropy reduction ({entropy_reduction:.1%})"

        # Check if uncertainty has been resolved
        if not after_analysis.should_clarify:
            return True, "Uncertainty resolved - all thresholds met"

        return False, "Continue clarification"