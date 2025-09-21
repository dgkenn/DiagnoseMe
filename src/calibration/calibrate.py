#!/usr/bin/env python3
"""
Enhanced Calibration System
Isotonic + class-conditional + subgroup calibration for adult chest pain
"""

import numpy as np
import logging
from typing import Dict, List, Any, Tuple, Optional, Union
from dataclasses import dataclass
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class CalibrationResult:
    """Result of calibration process"""
    method: str
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    n_samples: int
    improvement_pct: float

@dataclass
class SubgroupReport:
    """Calibration report for a demographic subgroup"""
    subgroup: str
    ece: float
    brier: float
    n_samples: int
    meets_target: bool

class EnhancedCalibrator:
    """
    Enhanced calibration system for DiagnoseME
    Supports isotonic, class-conditional, and subgroup calibration
    """

    def __init__(self):
        self.global_calibrator = None
        self.class_calibrators = {}  # For ischemic vs non-ischemic
        self.subgroup_calibrators = {}
        self.ece_target = 0.05
        self.brier_target = 0.10

    def expected_calibration_error(self, y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error"""

        if len(y_true) == 0:
            return 0.0

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0.0

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece

    def fit_isotonic_calibrator(self, y_true: np.ndarray, y_prob: np.ndarray) -> IsotonicRegression:
        """Fit isotonic regression calibrator"""

        if len(y_true) < 5:
            logger.warning("Insufficient data for isotonic calibration")
            return None

        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(y_prob, y_true)

        return calibrator

    def fit_global_calibration(self, validation_data: List[Dict[str, Any]]) -> CalibrationResult:
        """
        Fit global isotonic calibration

        Args:
            validation_data: List of validation cases with 'y_true' and 'y_prob'

        Returns:
            CalibrationResult with before/after metrics
        """

        if not validation_data:
            logger.error("No validation data provided")
            return None

        # Extract arrays
        y_true = np.array([case['y_true'] for case in validation_data])
        y_prob = np.array([case['y_prob'] for case in validation_data])

        # Calculate before metrics
        ece_before = self.expected_calibration_error(y_true, y_prob)
        brier_before = brier_score_loss(y_true, y_prob)

        # Fit isotonic calibrator
        self.global_calibrator = self.fit_isotonic_calibrator(y_true, y_prob)

        if self.global_calibrator is None:
            return CalibrationResult(
                method="isotonic",
                ece_before=ece_before,
                ece_after=ece_before,
                brier_before=brier_before,
                brier_after=brier_before,
                n_samples=len(y_true),
                improvement_pct=0.0
            )

        # Calculate after metrics
        y_prob_calibrated = self.global_calibrator.transform(y_prob)
        ece_after = self.expected_calibration_error(y_true, y_prob_calibrated)
        brier_after = brier_score_loss(y_true, y_prob_calibrated)

        # Calculate improvement
        improvement_pct = ((ece_before - ece_after) / ece_before * 100) if ece_before > 0 else 0

        logger.info(f"Global calibration: ECE {ece_before:.4f} → {ece_after:.4f}, Brier {brier_before:.4f} → {brier_after:.4f}")

        return CalibrationResult(
            method="isotonic",
            ece_before=ece_before,
            ece_after=ece_after,
            brier_before=brier_before,
            brier_after=brier_after,
            n_samples=len(y_true),
            improvement_pct=improvement_pct
        )

    def fit_class_conditional_calibration(self, validation_data: List[Dict[str, Any]]) -> Dict[str, CalibrationResult]:
        """
        Fit class-conditional calibration (ischemic vs non-ischemic)

        Args:
            validation_data: Validation cases with 'y_true', 'y_prob', 'dx_class'

        Returns:
            Dictionary of calibration results by class
        """

        results = {}

        # Group by diagnosis class
        ischemic_classes = {'acs_mi', 'unstable_angina', 'stable_angina'}
        class_data = {'ischemic': [], 'non_ischemic': []}

        for case in validation_data:
            dx_class = 'ischemic' if case.get('diagnosis', '') in ischemic_classes else 'non_ischemic'
            class_data[dx_class].append(case)

        # Fit calibrator for each class
        for class_name, cases in class_data.items():
            if len(cases) < 5:
                logger.warning(f"Insufficient data for {class_name} calibration")
                continue

            y_true = np.array([case['y_true'] for case in cases])
            y_prob = np.array([case['y_prob'] for case in cases])

            # Calculate before metrics
            ece_before = self.expected_calibration_error(y_true, y_prob)
            brier_before = brier_score_loss(y_true, y_prob)

            # Fit calibrator
            calibrator = self.fit_isotonic_calibrator(y_true, y_prob)

            if calibrator is not None:
                self.class_calibrators[class_name] = calibrator

                # Calculate after metrics
                y_prob_calibrated = calibrator.transform(y_prob)
                ece_after = self.expected_calibration_error(y_true, y_prob_calibrated)
                brier_after = brier_score_loss(y_true, y_prob_calibrated)

                improvement_pct = ((ece_before - ece_after) / ece_before * 100) if ece_before > 0 else 0

                results[class_name] = CalibrationResult(
                    method="class_conditional_isotonic",
                    ece_before=ece_before,
                    ece_after=ece_after,
                    brier_before=brier_before,
                    brier_after=brier_after,
                    n_samples=len(y_true),
                    improvement_pct=improvement_pct
                )

                logger.info(f"{class_name} calibration: ECE {ece_before:.4f} → {ece_after:.4f}")

        return results

    def generate_subgroup_reports(self, validation_data: List[Dict[str, Any]]) -> List[SubgroupReport]:
        """
        Generate calibration reports for demographic subgroups

        Args:
            validation_data: Validation cases with demographics

        Returns:
            List of SubgroupReport objects
        """

        reports = []

        # Define subgroups
        subgroups = {
            'age_young': lambda case: case.get('age', 50) < 40,
            'age_middle': lambda case: 40 <= case.get('age', 50) < 65,
            'age_older': lambda case: case.get('age', 50) >= 65,
            'sex_male': lambda case: case.get('sex', '').lower() == 'male',
            'sex_female': lambda case: case.get('sex', '').lower() == 'female'
        }

        for subgroup_name, filter_func in subgroups.items():
            # Filter cases for this subgroup
            subgroup_cases = [case for case in validation_data if filter_func(case)]

            if len(subgroup_cases) < 5:
                continue

            y_true = np.array([case['y_true'] for case in subgroup_cases])
            y_prob = np.array([case['y_prob'] for case in subgroup_cases])

            # Calculate metrics
            ece = self.expected_calibration_error(y_true, y_prob)
            brier = brier_score_loss(y_true, y_prob)

            # Check if meets target
            meets_target = ece <= self.ece_target and brier <= self.brier_target

            reports.append(SubgroupReport(
                subgroup=subgroup_name,
                ece=ece,
                brier=brier,
                n_samples=len(y_true),
                meets_target=meets_target
            ))

        return reports

    def calibrate_probabilities(self, probabilities: np.ndarray,
                              diagnosis_class: Optional[str] = None) -> np.ndarray:
        """
        Apply calibration to new probabilities

        Args:
            probabilities: Raw probabilities to calibrate
            diagnosis_class: Optional class for class-conditional calibration

        Returns:
            Calibrated probabilities
        """

        # Try class-conditional calibration first
        if diagnosis_class and diagnosis_class in self.class_calibrators:
            return self.class_calibrators[diagnosis_class].transform(probabilities)

        # Fall back to global calibration
        elif self.global_calibrator is not None:
            return self.global_calibrator.transform(probabilities)

        # No calibration available
        else:
            logger.warning("No calibration available, returning original probabilities")
            return probabilities

    def save_calibrators(self, save_dir: str):
        """Save calibrators to disk"""

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save global calibrator
        if self.global_calibrator is not None:
            with open(save_path / "global_calibrator.pkl", 'wb') as f:
                pickle.dump(self.global_calibrator, f)

        # Save class calibrators
        if self.class_calibrators:
            with open(save_path / "class_calibrators.pkl", 'wb') as f:
                pickle.dump(self.class_calibrators, f)

        logger.info(f"Saved calibrators to {save_dir}")

    def load_calibrators(self, save_dir: str):
        """Load calibrators from disk"""

        save_path = Path(save_dir)

        # Load global calibrator
        global_path = save_path / "global_calibrator.pkl"
        if global_path.exists():
            with open(global_path, 'rb') as f:
                self.global_calibrator = pickle.load(f)

        # Load class calibrators
        class_path = save_path / "class_calibrators.pkl"
        if class_path.exists():
            with open(class_path, 'rb') as f:
                self.class_calibrators = pickle.load(f)

        logger.info(f"Loaded calibrators from {save_dir}")

    def generate_calibration_summary(self, global_result: CalibrationResult,
                                   class_results: Dict[str, CalibrationResult],
                                   subgroup_reports: List[SubgroupReport]) -> Dict[str, Any]:
        """Generate comprehensive calibration summary"""

        summary = {
            'global_calibration': {
                'method': global_result.method,
                'ece_before': global_result.ece_before,
                'ece_after': global_result.ece_after,
                'brier_before': global_result.brier_before,
                'brier_after': global_result.brier_after,
                'improvement_pct': global_result.improvement_pct,
                'meets_ece_target': global_result.ece_after <= self.ece_target,
                'meets_brier_target': global_result.brier_after <= self.brier_target
            },
            'class_conditional': {},
            'subgroup_reports': [],
            'overall_assessment': {}
        }

        # Class-conditional results
        for class_name, result in class_results.items():
            summary['class_conditional'][class_name] = {
                'ece_after': result.ece_after,
                'brier_after': result.brier_after,
                'improvement_pct': result.improvement_pct,
                'n_samples': result.n_samples
            }

        # Subgroup reports
        for report in subgroup_reports:
            summary['subgroup_reports'].append({
                'subgroup': report.subgroup,
                'ece': report.ece,
                'brier': report.brier,
                'n_samples': report.n_samples,
                'meets_target': report.meets_target
            })

        # Overall assessment
        all_subgroups_pass = all(report.meets_target for report in subgroup_reports if report.n_samples >= 10)
        global_passes = (global_result.ece_after <= self.ece_target and
                        global_result.brier_after <= self.brier_target)

        summary['overall_assessment'] = {
            'global_meets_targets': global_passes,
            'subgroups_equalized': all_subgroups_pass,
            'ready_for_production': global_passes and len(subgroup_reports) > 0,
            'max_subgroup_ece_gap': max((report.ece for report in subgroup_reports), default=0) - min((report.ece for report in subgroup_reports), default=0)
        }

        return summary