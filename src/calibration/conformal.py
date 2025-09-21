#!/usr/bin/env python3
"""
Conformal Prediction for DiagnoseME
Inductive conformal prediction with coverage controls
"""

import numpy as np
import logging
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass
from pathlib import Path
import pickle

logger = logging.getLogger(__name__)

@dataclass
class ConformalResult:
    """Result of conformal prediction"""
    prediction_set: Set[str]
    set_size: int
    coverage_probability: float
    nonconformity_scores: Dict[str, float]
    threshold: float

@dataclass
class CoverageReport:
    """Coverage validation report"""
    empirical_coverage: float
    target_coverage: float
    avg_set_size: float
    coverage_gap: float
    n_samples: int
    meets_target: bool

class ConformalPredictor:
    """
    Inductive conformal prediction for diagnostic uncertainty quantification
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha  # Miscoverage level (0.05 for 95% coverage)
        self.target_coverage = 1 - alpha
        self.calibration_scores = {}
        self.threshold = None
        self.is_fitted = False

    def calculate_nonconformity_score(self, y_true: str, probabilities: Dict[str, float]) -> float:
        """
        Calculate nonconformity score for a prediction

        Args:
            y_true: True diagnosis
            probabilities: Dictionary of diagnosis -> probability

        Returns:
            Nonconformity score (higher = less conforming)
        """

        if y_true not in probabilities:
            # True diagnosis not in prediction - maximum nonconformity
            return 1.0

        # Use 1 - probability as nonconformity score
        true_prob = probabilities[y_true]
        return 1.0 - true_prob

    def fit(self, calibration_data: List[Dict[str, Any]]):
        """
        Fit conformal predictor on calibration data

        Args:
            calibration_data: List of cases with 'y_true' and 'probabilities'
        """

        if not calibration_data:
            logger.error("No calibration data provided")
            return

        # Calculate nonconformity scores for calibration set
        scores = []
        for case in calibration_data:
            y_true = case['y_true']
            probabilities = case['probabilities']

            score = self.calculate_nonconformity_score(y_true, probabilities)
            scores.append(score)

        scores = np.array(scores)

        # Calculate threshold for desired coverage
        # Use (1-alpha)(n+1)/n quantile for finite sample correction
        n = len(scores)
        quantile_level = (self.target_coverage * (n + 1)) / n
        quantile_level = min(quantile_level, 1.0)  # Cap at 1.0

        self.threshold = np.quantile(scores, quantile_level)
        self.calibration_scores = scores
        self.is_fitted = True

        logger.info(f"Fitted conformal predictor: threshold={self.threshold:.4f}, n_cal={n}")

    def predict(self, probabilities: Dict[str, float]) -> ConformalResult:
        """
        Generate conformal prediction set

        Args:
            probabilities: Dictionary of diagnosis -> probability

        Returns:
            ConformalResult with prediction set and metadata
        """

        if not self.is_fitted:
            logger.error("Conformal predictor not fitted")
            return ConformalResult(
                prediction_set=set(probabilities.keys()),
                set_size=len(probabilities),
                coverage_probability=0.0,
                nonconformity_scores={},
                threshold=0.0
            )

        # Calculate nonconformity scores for each diagnosis
        nonconformity_scores = {}
        prediction_set = set()

        for diagnosis, prob in probabilities.items():
            # Nonconformity score if this were the true diagnosis
            score = 1.0 - prob
            nonconformity_scores[diagnosis] = score

            # Include in prediction set if score <= threshold
            if score <= self.threshold:
                prediction_set.add(diagnosis)

        # Ensure prediction set is not empty
        if not prediction_set:
            # Include the most probable diagnosis
            best_diagnosis = max(probabilities.keys(), key=lambda dx: probabilities[dx])
            prediction_set.add(best_diagnosis)
            logger.warning(f"Empty prediction set, added most probable: {best_diagnosis}")

        return ConformalResult(
            prediction_set=prediction_set,
            set_size=len(prediction_set),
            coverage_probability=self.target_coverage,
            nonconformity_scores=nonconformity_scores,
            threshold=self.threshold
        )

    def validate_coverage(self, test_data: List[Dict[str, Any]]) -> CoverageReport:
        """
        Validate coverage on test data

        Args:
            test_data: List of test cases with 'y_true' and 'probabilities'

        Returns:
            CoverageReport with empirical coverage statistics
        """

        if not self.is_fitted:
            logger.error("Conformal predictor not fitted")
            return None

        if not test_data:
            logger.error("No test data provided")
            return None

        # Generate predictions for test data
        covered_count = 0
        total_set_size = 0

        for case in test_data:
            y_true = case['y_true']
            probabilities = case['probabilities']

            # Generate conformal prediction
            result = self.predict(probabilities)

            # Check if true diagnosis is covered
            if y_true in result.prediction_set:
                covered_count += 1

            total_set_size += result.set_size

        # Calculate metrics
        n_samples = len(test_data)
        empirical_coverage = covered_count / n_samples
        avg_set_size = total_set_size / n_samples
        coverage_gap = abs(empirical_coverage - self.target_coverage)

        # Check if meets target (within reasonable tolerance)
        meets_target = (0.95 <= empirical_coverage <= 0.99) and avg_set_size <= 3.0

        return CoverageReport(
            empirical_coverage=empirical_coverage,
            target_coverage=self.target_coverage,
            avg_set_size=avg_set_size,
            coverage_gap=coverage_gap,
            n_samples=n_samples,
            meets_target=meets_target
        )

    def adaptive_threshold_adjustment(self, recent_results: List[Dict[str, Any]],
                                    target_set_size: float = 2.5) -> float:
        """
        Adaptively adjust threshold based on recent results

        Args:
            recent_results: Recent prediction results
            target_set_size: Target average set size

        Returns:
            New threshold value
        """

        if not recent_results:
            return self.threshold

        # Calculate current average set size
        current_avg_size = np.mean([r['set_size'] for r in recent_results])

        # Adjust threshold
        if current_avg_size > target_set_size:
            # Sets too large - increase threshold (more restrictive)
            adjustment = 0.02
            new_threshold = min(self.threshold + adjustment, 0.95)
        elif current_avg_size < target_set_size * 0.8:
            # Sets too small - decrease threshold (less restrictive)
            adjustment = 0.02
            new_threshold = max(self.threshold - adjustment, 0.05)
        else:
            # Set size is acceptable
            new_threshold = self.threshold

        if new_threshold != self.threshold:
            logger.info(f"Adjusted conformal threshold: {self.threshold:.4f} → {new_threshold:.4f}")
            self.threshold = new_threshold

        return new_threshold

    def save_model(self, save_path: str):
        """Save conformal predictor to disk"""

        model_data = {
            'alpha': self.alpha,
            'target_coverage': self.target_coverage,
            'threshold': self.threshold,
            'calibration_scores': self.calibration_scores,
            'is_fitted': self.is_fitted
        }

        with open(save_path, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"Saved conformal predictor to {save_path}")

    def load_model(self, save_path: str):
        """Load conformal predictor from disk"""

        try:
            with open(save_path, 'rb') as f:
                model_data = pickle.load(f)

            self.alpha = model_data['alpha']
            self.target_coverage = model_data['target_coverage']
            self.threshold = model_data['threshold']
            self.calibration_scores = model_data['calibration_scores']
            self.is_fitted = model_data['is_fitted']

            logger.info(f"Loaded conformal predictor from {save_path}")

        except Exception as e:
            logger.error(f"Failed to load conformal predictor: {e}")

    def get_uncertainty_explanation(self, result: ConformalResult) -> Dict[str, Any]:
        """
        Generate explanation for uncertainty quantification

        Args:
            result: ConformalResult from prediction

        Returns:
            Dictionary with uncertainty explanations
        """

        explanation = {
            'set_size_interpretation': self._interpret_set_size(result.set_size),
            'confidence_level': f"{self.target_coverage:.1%}",
            'most_likely_in_set': [],
            'excluded_diagnoses': [],
            'uncertainty_level': self._assess_uncertainty_level(result)
        }

        # Find most likely diagnoses in the set
        # Note: we need the original probabilities for this
        # This would typically be passed in or stored

        # For now, provide general guidance
        if result.set_size == 1:
            explanation['interpretation'] = "High confidence - single diagnosis predicted"
        elif result.set_size <= 3:
            explanation['interpretation'] = "Moderate uncertainty - small differential"
        else:
            explanation['interpretation'] = "High uncertainty - broad differential required"

        return explanation

    def _interpret_set_size(self, set_size: int) -> str:
        """Interpret prediction set size"""

        if set_size == 1:
            return "Single diagnosis with high confidence"
        elif set_size == 2:
            return "Two diagnoses require consideration"
        elif set_size == 3:
            return "Three diagnoses in differential"
        else:
            return f"Broad differential with {set_size} possibilities"

    def _assess_uncertainty_level(self, result: ConformalResult) -> str:
        """Assess overall uncertainty level"""

        if result.set_size == 1:
            return "Low"
        elif result.set_size <= 3:
            return "Moderate"
        else:
            return "High"

class ConformalEvaluator:
    """Evaluation utilities for conformal prediction"""

    @staticmethod
    def evaluate_multiple_alphas(calibration_data: List[Dict[str, Any]],
                                test_data: List[Dict[str, Any]],
                                alpha_values: List[float] = None) -> Dict[float, CoverageReport]:
        """
        Evaluate conformal prediction at multiple miscoverage levels

        Args:
            calibration_data: Calibration set
            test_data: Test set
            alpha_values: List of alpha values to test

        Returns:
            Dictionary mapping alpha to CoverageReport
        """

        if alpha_values is None:
            alpha_values = [0.01, 0.05, 0.10, 0.15, 0.20]

        results = {}

        for alpha in alpha_values:
            predictor = ConformalPredictor(alpha=alpha)
            predictor.fit(calibration_data)
            coverage_report = predictor.validate_coverage(test_data)

            results[alpha] = coverage_report

            logger.info(f"Alpha={alpha:.2f}: Coverage={coverage_report.empirical_coverage:.3f}, "
                       f"Avg Set Size={coverage_report.avg_set_size:.2f}")

        return results

    @staticmethod
    def generate_coverage_summary(reports: Dict[float, CoverageReport]) -> Dict[str, Any]:
        """Generate summary of coverage evaluation"""

        summary = {
            'results_by_alpha': {},
            'recommended_alpha': None,
            'best_coverage_alpha': None,
            'best_efficiency_alpha': None
        }

        best_coverage_gap = float('inf')
        best_efficiency_score = float('inf')
        recommended_alpha = 0.05

        for alpha, report in reports.items():
            summary['results_by_alpha'][alpha] = {
                'empirical_coverage': report.empirical_coverage,
                'target_coverage': report.target_coverage,
                'avg_set_size': report.avg_set_size,
                'coverage_gap': report.coverage_gap,
                'meets_target': report.meets_target
            }

            # Find best coverage (closest to target)
            if report.coverage_gap < best_coverage_gap:
                best_coverage_gap = report.coverage_gap
                summary['best_coverage_alpha'] = alpha

            # Find best efficiency (good coverage + small sets)
            efficiency_score = report.coverage_gap + 0.1 * max(0, report.avg_set_size - 2.5)
            if efficiency_score < best_efficiency_score:
                best_efficiency_score = efficiency_score
                summary['best_efficiency_alpha'] = alpha

        # Recommend alpha=0.05 if it meets targets, otherwise best efficiency
        if 0.05 in reports and reports[0.05].meets_target:
            summary['recommended_alpha'] = 0.05
        else:
            summary['recommended_alpha'] = summary['best_efficiency_alpha']

        return summary