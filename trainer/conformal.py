#!/usr/bin/env python3
"""
Conformal Prediction Module for DiagnoseMe

Implements inductive conformal prediction for uncertainty quantification
in medical diagnosis with guaranteed coverage properties.
"""

import json
import numpy as np
import pickle
from typing import Dict, List, Tuple, Optional, Any, Set
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ConformalPredictor:
    """
    Inductive Conformal Predictor for multi-class classification.

    Uses nonconformity scores to create prediction sets with
    theoretical coverage guarantees.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize conformal predictor.

        Args:
            alpha: Miscoverage level (1-alpha = target coverage)
        """
        self.alpha = alpha
        self.target_coverage = 1 - alpha
        self.threshold = None
        self.nonconformity_scores = None

    def fit(self, y_true: np.ndarray, p_cal: np.ndarray,
            diagnosis_names: List[str]) -> None:
        """
        Fit conformal predictor on calibration data.

        Args:
            y_true: True diagnosis indices
            p_cal: Calibrated probabilities [n_samples, n_classes]
            diagnosis_names: List of diagnosis names
        """
        logger.info(f"Fitting conformal predictor with α={self.alpha}")

        n_samples, n_classes = p_cal.shape
        self.diagnosis_names = diagnosis_names

        # Compute nonconformity scores: 1 - p_cal(true_class)
        nonconformity_scores = []
        for i in range(n_samples):
            true_class = y_true[i]
            score = 1 - p_cal[i, true_class]
            nonconformity_scores.append(score)

        self.nonconformity_scores = np.array(nonconformity_scores)

        # Compute threshold at (1-α)(1+1/n) quantile
        n = len(self.nonconformity_scores)
        quantile = (1 - self.alpha) * (1 + 1/n)
        self.threshold = np.quantile(self.nonconformity_scores, quantile)

        logger.info(f"Conformal threshold: {self.threshold:.4f}")
        logger.info(f"Target coverage: {self.target_coverage:.1%}")

    def predict_set(self, p_cal: np.ndarray) -> List[Set[str]]:
        """
        Create prediction sets with coverage guarantee.

        Args:
            p_cal: Calibrated probabilities [n_samples, n_classes]

        Returns:
            List of prediction sets (diagnosis names)
        """
        if self.threshold is None:
            raise ValueError("Must fit conformal predictor first")

        prediction_sets = []
        for i in range(len(p_cal)):
            # Include diagnosis if 1 - p_cal(diagnosis) <= threshold
            pred_set = set()
            for j, prob in enumerate(p_cal[i]):
                nonconformity = 1 - prob
                if nonconformity <= self.threshold:
                    pred_set.add(self.diagnosis_names[j])
            prediction_sets.append(pred_set)

        return prediction_sets

    def evaluate_coverage(self, y_true: np.ndarray, p_cal: np.ndarray) -> Dict[str, float]:
        """
        Evaluate empirical coverage on test data.

        Args:
            y_true: True diagnosis indices
            p_cal: Calibrated probabilities

        Returns:
            Coverage metrics
        """
        prediction_sets = self.predict_set(p_cal)
        n_samples = len(y_true)

        # Count how many times true diagnosis is in prediction set
        covered = 0
        set_sizes = []

        for i in range(n_samples):
            true_diagnosis = self.diagnosis_names[y_true[i]]
            pred_set = prediction_sets[i]

            if true_diagnosis in pred_set:
                covered += 1

            set_sizes.append(len(pred_set))

        empirical_coverage = covered / n_samples
        mean_set_size = np.mean(set_sizes)
        median_set_size = np.median(set_sizes)

        metrics = {
            "empirical_coverage": empirical_coverage,
            "target_coverage": self.target_coverage,
            "coverage_gap": empirical_coverage - self.target_coverage,
            "mean_set_size": mean_set_size,
            "median_set_size": median_set_size,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "n_samples": n_samples
        }

        logger.info(f"Empirical coverage: {empirical_coverage:.1%}")
        logger.info(f"Mean set size: {mean_set_size:.2f}")

        return metrics

    def save(self, output_path: str):
        """Save fitted conformal predictor."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        predictor_data = {
            "alpha": self.alpha,
            "threshold": self.threshold,
            "diagnosis_names": self.diagnosis_names,
            "nonconformity_scores": self.nonconformity_scores.tolist() if self.nonconformity_scores is not None else None
        }

        with open(output_path, 'wb') as f:
            pickle.dump(predictor_data, f)

        logger.info(f"Conformal predictor saved to {output_path}")

    @classmethod
    def load(cls, input_path: str) -> 'ConformalPredictor':
        """Load fitted conformal predictor."""
        with open(input_path, 'rb') as f:
            predictor_data = pickle.load(f)

        predictor = cls(alpha=predictor_data["alpha"])
        predictor.threshold = predictor_data["threshold"]
        predictor.diagnosis_names = predictor_data["diagnosis_names"]
        predictor.nonconformity_scores = np.array(predictor_data["nonconformity_scores"]) if predictor_data["nonconformity_scores"] else None

        return predictor


def create_mock_multiclass_data(n_samples: int = 1000, n_classes: int = 5,
                               seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Create mock multiclass data for testing."""
    np.random.seed(seed)

    # Diagnosis names
    diagnosis_names = [f"diagnosis_{i}" for i in range(n_classes)]

    # Generate probabilities (somewhat calibrated)
    p_cal = np.random.dirichlet(np.ones(n_classes), n_samples)

    # Generate true labels based on probabilities with some noise
    y_true = []
    for i in range(n_samples):
        # Add noise to make prediction harder
        noisy_probs = p_cal[i] + np.random.normal(0, 0.1, n_classes)
        noisy_probs = np.clip(noisy_probs, 0, 1)
        noisy_probs /= noisy_probs.sum()

        y_true.append(np.random.choice(n_classes, p=noisy_probs))

    return np.array(y_true), p_cal, diagnosis_names


def main():
    """Example usage of conformal prediction."""
    # Create mock data
    y_true, p_cal, diagnosis_names = create_mock_multiclass_data()

    # Split into calibration and test
    split = len(y_true) // 2
    y_cal, y_test = y_true[:split], y_true[split:]
    p_cal_cal, p_cal_test = p_cal[:split], p_cal[split:]

    # Fit conformal predictor
    cp = ConformalPredictor(alpha=0.05)
    cp.fit(y_cal, p_cal_cal, diagnosis_names)

    # Evaluate on test set
    metrics = cp.evaluate_coverage(y_test, p_cal_test)

    # Save results
    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "conformal_summary.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save predictor
    cp.save("artifacts/conformal_predictor.pkl")

    print("Conformal prediction test completed successfully!")
    print(f"Empirical coverage: {metrics['empirical_coverage']:.1%}")
    print(f"Target coverage: {metrics['target_coverage']:.1%}")
    print(f"Mean set size: {metrics['mean_set_size']:.2f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()