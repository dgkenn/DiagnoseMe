#!/usr/bin/env python3
"""
95% Confidence Interval Framework for All Thresholds
Ensures statistical rigor across all decision boundaries
"""

import math
from typing import Tuple, Dict, Any, List
from dataclasses import dataclass
from enum import Enum


class ConfidenceLevel(Enum):
    CI_90 = 0.90
    CI_95 = 0.95  # Default for all thresholds
    CI_99 = 0.99


@dataclass
class ThresholdConfig:
    """Configuration for a threshold with 95% confidence interval"""
    point_estimate: float
    lower_bound: float
    upper_bound: float
    confidence_level: float
    sample_size: int
    description: str

    def is_above_threshold(self, value: float, use_conservative: bool = True) -> bool:
        """Check if value meets threshold with confidence interval"""
        threshold = self.lower_bound if use_conservative else self.point_estimate
        return value >= threshold

    def get_confidence_adjusted_threshold(self, conservative: bool = True) -> float:
        """Get threshold adjusted for confidence interval"""
        return self.lower_bound if conservative else self.upper_bound


@dataclass
class PerformanceMetrics:
    """Performance metrics with confidence intervals"""
    accuracy: ThresholdConfig
    sensitivity: ThresholdConfig
    specificity: ThresholdConfig
    precision: ThresholdConfig
    f1_score: ThresholdConfig


class ConfidenceIntervalCalculator:
    """Calculate 95% confidence intervals for various metrics"""

    @staticmethod
    def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
        """
        Wilson score interval for proportions (more accurate than normal approximation)
        Used for accuracy, sensitivity, specificity calculations
        """
        if total == 0:
            return 0.0, 0.0

        z = ConfidenceIntervalCalculator._get_z_score(confidence)
        p = successes / total

        denominator = 1 + (z * z) / total
        centre = (p + (z * z) / (2 * total)) / denominator
        half_width = z * math.sqrt((p * (1 - p) + (z * z) / (4 * total)) / total) / denominator

        return max(0, centre - half_width), min(1, centre + half_width)

    @staticmethod
    def bootstrap_confidence_interval(values: List[float], confidence: float = 0.95,
                                    bootstrap_samples: int = 1000) -> Tuple[float, float]:
        """Bootstrap confidence interval for complex metrics"""
        import random

        if not values:
            return 0.0, 0.0

        bootstrap_means = []
        for _ in range(bootstrap_samples):
            sample = [random.choice(values) for _ in range(len(values))]
            bootstrap_means.append(sum(sample) / len(sample))

        bootstrap_means.sort()
        alpha = 1 - confidence
        lower_idx = int(alpha / 2 * bootstrap_samples)
        upper_idx = int((1 - alpha / 2) * bootstrap_samples)

        return bootstrap_means[lower_idx], bootstrap_means[upper_idx]

    @staticmethod
    def _get_z_score(confidence: float) -> float:
        """Get z-score for confidence level"""
        z_scores = {
            0.90: 1.645,
            0.95: 1.96,
            0.99: 2.576
        }
        return z_scores.get(confidence, 1.96)

    @staticmethod
    def create_threshold_config(point_estimate: float, successes: int, total: int,
                              description: str, confidence: float = 0.95) -> ThresholdConfig:
        """Create threshold configuration with confidence interval"""
        lower, upper = ConfidenceIntervalCalculator.wilson_score_interval(
            successes, total, confidence
        )

        return ThresholdConfig(
            point_estimate=point_estimate,
            lower_bound=lower,
            upper_bound=upper,
            confidence_level=confidence,
            sample_size=total,
            description=description
        )


class SystemThresholds:
    """All system thresholds with 95% confidence intervals"""

    def __init__(self):
        # Based on CP-2 test results: 83.3% accuracy (5/6 correct)
        # Conservative sample size estimation
        self.sample_size = 50  # Minimum for statistical power

        # Diagnostic thresholds
        self.diagnostic_accuracy = self._create_accuracy_threshold()
        self.confidence_thresholds = self._create_confidence_thresholds()
        self.red_flag_thresholds = self._create_red_flag_thresholds()
        self.graduation_thresholds = self._create_graduation_thresholds()

    def _create_accuracy_threshold(self) -> ThresholdConfig:
        """Diagnostic accuracy threshold with 95% CI"""
        # Current performance: 83.3%, target 80%
        return ConfidenceIntervalCalculator.create_threshold_config(
            point_estimate=0.80,
            successes=40,  # 80% of 50
            total=self.sample_size,
            description="Minimum diagnostic accuracy for system graduation"
        )

    def _create_confidence_thresholds(self) -> Dict[str, ThresholdConfig]:
        """Confidence scoring thresholds with 95% CI"""
        return {
            "high_confidence": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.70,
                successes=35,
                total=self.sample_size,
                description="High confidence diagnosis threshold"
            ),
            "moderate_confidence": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.50,
                successes=25,
                total=self.sample_size,
                description="Moderate confidence diagnosis threshold"
            ),
            "low_confidence": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.30,
                successes=15,
                total=self.sample_size,
                description="Low confidence diagnosis threshold"
            )
        }

    def _create_red_flag_thresholds(self) -> Dict[str, ThresholdConfig]:
        """Red flag detection thresholds with 95% CI"""
        return {
            "critical_probability": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.15,  # 15% probability triggers critical alert
                successes=8,
                total=self.sample_size,
                description="Probability threshold for CRITICAL red flag alert"
            ),
            "high_probability": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.10,
                successes=5,
                total=self.sample_size,
                description="Probability threshold for HIGH red flag alert"
            ),
            "moderate_probability": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.05,
                successes=3,
                total=self.sample_size,
                description="Probability threshold for MODERATE red flag alert"
            )
        }

    def _create_graduation_thresholds(self) -> Dict[str, ThresholdConfig]:
        """Phase graduation thresholds with 95% CI"""
        return {
            "cp1_graduation": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.70,
                successes=35,
                total=self.sample_size,
                description="CP-1 graduation accuracy threshold"
            ),
            "cp2_graduation": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.75,
                successes=38,
                total=self.sample_size,
                description="CP-2 graduation accuracy threshold"
            ),
            "cp3_graduation": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.80,
                successes=40,
                total=self.sample_size,
                description="CP-3 graduation accuracy threshold"
            ),
            "cp4_graduation": ConfidenceIntervalCalculator.create_threshold_config(
                point_estimate=0.85,
                successes=43,
                total=self.sample_size,
                description="CP-4 graduation accuracy threshold (300-case gold set)"
            )
        }

    def check_graduation_criteria(self, phase: str, accuracy: float,
                                sample_size: int) -> Dict[str, Any]:
        """Check if graduation criteria are met with statistical confidence"""
        threshold_key = f"{phase.lower()}_graduation"

        if threshold_key not in self.graduation_thresholds:
            return {"error": f"Unknown phase: {phase}"}

        threshold = self.graduation_thresholds[threshold_key]

        # Calculate confidence interval for observed accuracy
        successes = int(accuracy * sample_size)
        observed_lower, observed_upper = ConfidenceIntervalCalculator.wilson_score_interval(
            successes, sample_size, 0.95
        )

        # Check if lower bound of observed performance exceeds threshold lower bound
        passes_conservative = observed_lower >= threshold.lower_bound
        passes_point_estimate = accuracy >= threshold.point_estimate

        return {
            "phase": phase,
            "passes_conservative": passes_conservative,
            "passes_point_estimate": passes_point_estimate,
            "observed_accuracy": accuracy,
            "observed_ci": (observed_lower, observed_upper),
            "threshold_point": threshold.point_estimate,
            "threshold_ci": (threshold.lower_bound, threshold.upper_bound),
            "sample_size": sample_size,
            "recommendation": "PASS" if passes_conservative else "FAIL",
            "confidence_level": 0.95
        }

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get summary of all thresholds with confidence intervals"""
        return {
            "confidence_level": 0.95,
            "sample_size": self.sample_size,
            "diagnostic_accuracy": {
                "point_estimate": self.diagnostic_accuracy.point_estimate,
                "confidence_interval": (self.diagnostic_accuracy.lower_bound,
                                      self.diagnostic_accuracy.upper_bound),
                "description": self.diagnostic_accuracy.description
            },
            "confidence_thresholds": {
                k: {
                    "point_estimate": v.point_estimate,
                    "confidence_interval": (v.lower_bound, v.upper_bound),
                    "description": v.description
                }
                for k, v in self.confidence_thresholds.items()
            },
            "red_flag_thresholds": {
                k: {
                    "point_estimate": v.point_estimate,
                    "confidence_interval": (v.lower_bound, v.upper_bound),
                    "description": v.description
                }
                for k, v in self.red_flag_thresholds.items()
            },
            "graduation_thresholds": {
                k: {
                    "point_estimate": v.point_estimate,
                    "confidence_interval": (v.lower_bound, v.upper_bound),
                    "description": v.description
                }
                for k, v in self.graduation_thresholds.items()
            }
        }


# Global thresholds instance
SYSTEM_THRESHOLDS = SystemThresholds()


def validate_performance_with_ci(phase: str, accuracy: float, sample_size: int) -> Dict[str, Any]:
    """Validate performance against phase thresholds with 95% confidence intervals"""
    return SYSTEM_THRESHOLDS.check_graduation_criteria(phase, accuracy, sample_size)


def get_confidence_adjusted_threshold(threshold_name: str, conservative: bool = True) -> float:
    """Get confidence-adjusted threshold for decision making"""
    if threshold_name in SYSTEM_THRESHOLDS.confidence_thresholds:
        threshold = SYSTEM_THRESHOLDS.confidence_thresholds[threshold_name]
        return threshold.get_confidence_adjusted_threshold(conservative)

    if threshold_name in SYSTEM_THRESHOLDS.red_flag_thresholds:
        threshold = SYSTEM_THRESHOLDS.red_flag_thresholds[threshold_name]
        return threshold.get_confidence_adjusted_threshold(conservative)

    if threshold_name in SYSTEM_THRESHOLDS.graduation_thresholds:
        threshold = SYSTEM_THRESHOLDS.graduation_thresholds[threshold_name]
        return threshold.get_confidence_adjusted_threshold(conservative)

    raise ValueError(f"Unknown threshold: {threshold_name}")


if __name__ == "__main__":
    # Test the confidence interval framework
    thresholds = SystemThresholds()

    print("=== 95% Confidence Interval Framework ===")
    print()

    # Test CP-2 graduation
    cp2_result = thresholds.check_graduation_criteria("CP2", 0.833, 6)
    print("CP-2 Graduation Check:")
    print(f"  Observed Accuracy: {cp2_result['observed_accuracy']:.1%}")
    print(f"  Observed 95% CI: ({cp2_result['observed_ci'][0]:.1%}, {cp2_result['observed_ci'][1]:.1%})")
    print(f"  Threshold: {cp2_result['threshold_point']:.1%}")
    print(f"  Threshold 95% CI: ({cp2_result['threshold_ci'][0]:.1%}, {cp2_result['threshold_ci'][1]:.1%})")
    print(f"  Recommendation: {cp2_result['recommendation']}")
    print()

    # Summary
    summary = thresholds.get_performance_summary()
    print("Graduation Thresholds (95% CI):")
    for phase, config in summary["graduation_thresholds"].items():
        ci_lower, ci_upper = config["confidence_interval"]
        print(f"  {phase}: {config['point_estimate']:.1%} (CI: {ci_lower:.1%}-{ci_upper:.1%})")