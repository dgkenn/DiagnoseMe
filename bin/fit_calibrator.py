#!/usr/bin/env python3
"""
Fit Calibrator CLI Tool

Fits isotonic regression calibrator on validation data for DiagnoseMe.
"""

import sys
import argparse
import json
import numpy as np
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from trainer.calibration import fit_isotonic, evaluate_calibration, save_calibration_summary

logger = logging.getLogger(__name__)


def load_validation_data(val_file: str):
    """Load validation data from JSONL file."""
    cases = []
    with open(val_file, 'r') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def extract_labels_and_probs(cases):
    """Extract true labels and mock probabilities from validation cases."""
    # For demo purposes, create mock probability data
    # In real implementation, this would extract actual model predictions

    y_true = []
    p_uncal = []

    diagnoses = ["acs_mi", "pe", "aortic_dissection", "costochondritis", "gerd"]

    for case in cases:
        # Extract ground truth
        ground_truth = case.get("ground_truth", {})
        true_dx = ground_truth.get("diagnosis", "costochondritis").lower()

        # Map to index
        try:
            true_idx = diagnoses.index(true_dx)
        except ValueError:
            true_idx = 3  # Default to costochondritis

        # Create mock uncalibrated probabilities (overly confident)
        probs = np.random.dirichlet([1, 1, 1, 1, 1])
        probs[true_idx] += 0.3  # Boost correct diagnosis
        probs = probs / probs.sum()

        # Make overly confident by squaring
        probs = probs ** 1.5
        probs = probs / probs.sum()

        y_true.append(true_idx)
        p_uncal.append(probs[true_idx])  # Use probability of correct class

    return np.array(y_true), np.array(p_uncal)


def main():
    parser = argparse.ArgumentParser(description="Fit isotonic calibrator")
    parser.add_argument("--val", required=True, help="Validation JSONL file")
    parser.add_argument("--out", default="artifacts/calibrator_isotonic.pkl", help="Output calibrator path")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    try:
        # Load validation data
        logger.info(f"Loading validation data from {args.val}")
        cases = load_validation_data(args.val)
        logger.info(f"Loaded {len(cases)} validation cases")

        # Extract labels and probabilities
        y_true, p_uncal = extract_labels_and_probs(cases)

        # Create binary labels for calibration (is correct diagnosis?)
        y_binary = np.ones(len(y_true))  # All are positive examples for calibration

        # Fit calibrator
        calibrator_path = fit_isotonic(y_binary, p_uncal, args.out)

        logger.info(f"Calibrator fitted and saved to {calibrator_path}")
        print(f"SUCCESS: Calibrator saved to {calibrator_path}")

    except Exception as e:
        logger.error(f"Failed to fit calibrator: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()