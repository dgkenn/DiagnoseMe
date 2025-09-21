#!/usr/bin/env python3
"""
Calibration Module for DiagnoseMe

Implements isotonic regression calibration for probability calibration
and Expected Calibration Error (ECE) / Brier score evaluation.
"""

import json
import numpy as np
import pickle
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

logger = logging.getLogger(__name__)


def fit_isotonic(y_true: np.ndarray, p_uncal: np.ndarray,
                output_path: str = "artifacts/calibrator_isotonic.pkl") -> str:
    """
    Fit isotonic regression calibrator on validation data only.

    Args:
        y_true: True binary labels (0/1)
        p_uncal: Uncalibrated probabilities
        output_path: Path to save calibrator

    Returns:
        Path to saved calibrator
    """
    logger.info(f"Fitting isotonic calibrator on {len(y_true)} validation samples")

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Fit isotonic regression
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(p_uncal, y_true)

    # Save calibrator
    with open(output_path, 'wb') as f:
        pickle.dump(calibrator, f)

    logger.info(f"Isotonic calibrator saved to {output_path}")
    return output_path


def load_calibrator(calibrator_path: str) -> IsotonicRegression:
    """Load trained calibrator from file."""
    with open(calibrator_path, 'rb') as f:
        calibrator = pickle.load(f)
    return calibrator


def apply_calibration(p_uncal: np.ndarray, calibrator: IsotonicRegression) -> np.ndarray:
    """Apply calibration to uncalibrated probabilities."""
    return calibrator.predict(p_uncal)


def evaluate_calibration(y_true: np.ndarray, p_cal: np.ndarray,
                        n_bins: int = 10) -> Dict[str, float]:
    """
    Evaluate calibration quality using ECE and Brier score.

    Args:
        y_true: True binary labels
        p_cal: Calibrated probabilities
        n_bins: Number of bins for ECE calculation

    Returns:
        Dictionary with ECE and Brier score
    """
    logger.info(f"Evaluating calibration on {len(y_true)} samples")

    # Expected Calibration Error (ECE)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (p_cal > bin_lower) & (p_cal <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            # Average confidence and accuracy in this bin
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = p_cal[in_bin].mean()

            # Add to ECE
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    # Brier Score
    brier_score = np.mean((p_cal - y_true) ** 2)

    # Reliability diagram data for analysis
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, p_cal, n_bins=n_bins, strategy='uniform'
    )

    result = {
        "ece": float(ece),
        "brier": float(brier_score),
        "n_samples": len(y_true),
        "reliability_data": {
            "fraction_of_positives": fraction_of_positives.tolist(),
            "mean_predicted_value": mean_predicted_value.tolist()
        }
    }

    logger.info(f"Calibration metrics - ECE: {ece:.4f}, Brier: {brier_score:.4f}")
    return result


def compare_calibrations(y_true: np.ndarray, p_uncal: np.ndarray,
                        p_cal: np.ndarray) -> Dict[str, Any]:
    """Compare uncalibrated vs calibrated probabilities."""
    uncal_metrics = evaluate_calibration(y_true, p_uncal)
    cal_metrics = evaluate_calibration(y_true, p_cal)

    return {
        "uncalibrated": uncal_metrics,
        "calibrated": cal_metrics,
        "improvement": {
            "ece_reduction": uncal_metrics["ece"] - cal_metrics["ece"],
            "brier_reduction": uncal_metrics["brier"] - cal_metrics["brier"]
        }
    }


def save_calibration_summary(metrics: Dict[str, Any],
                           output_path: str = "reports/calibration_summary.json"):
    """Save calibration evaluation results."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Calibration summary saved to {output_path}")


def main():
    """Example usage of calibration functions."""
    # Generate synthetic data for testing
    np.random.seed(42)
    n_samples = 1000

    # Simulate uncalibrated probabilities (overly confident)
    p_uncal = np.random.beta(2, 2, n_samples)
    p_uncal = np.clip(p_uncal * 1.2 - 0.1, 0.01, 0.99)  # Make overconfident

    # Generate true labels based on probabilities with some noise
    y_true = np.random.binomial(1, p_uncal * 0.8 + 0.1)

    # Split into train/val
    split = len(y_true) // 2
    y_train, y_val = y_true[:split], y_true[split:]
    p_train, p_val = p_uncal[:split], p_uncal[split:]

    # Fit calibrator on train
    calibrator_path = fit_isotonic(y_train, p_train)

    # Load and apply to validation
    calibrator = load_calibrator(calibrator_path)
    p_cal_val = apply_calibration(p_val, calibrator)

    # Evaluate
    metrics = compare_calibrations(y_val, p_val, p_cal_val)
    save_calibration_summary(metrics)

    print("Calibration test completed successfully!")
    print(f"ECE improvement: {metrics['improvement']['ece_reduction']:.4f}")
    print(f"Brier improvement: {metrics['improvement']['brier_reduction']:.4f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()