#!/usr/bin/env python3
"""
Test coverage targets validation
"""

import unittest
import json
import os
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestCoverageTargets(unittest.TestCase):
    """Test that coverage targets are met"""

    def setUp(self):
        """Load coverage report if available"""
        self.coverage_file = '/c/Users/Dean/artifacts/coverage_report.json'
        self.coverage_data = {}

        if os.path.exists(self.coverage_file):
            with open(self.coverage_file, 'r') as f:
                self.coverage_data = json.load(f)

    def test_tier0_coverage_gates(self):
        """Test Tier-0 diagnoses meet ≥0.80 coverage"""
        tier0_diagnoses = ['acs_mi', 'pe', 'aortic_dissection', 'pneumothorax']
        target_coverage = 0.80

        for dx in tier0_diagnoses:
            with self.subTest(dx=dx):
                if dx in self.coverage_data:
                    coverage = self.coverage_data[dx]
                    self.assertGreaterEqual(
                        coverage, target_coverage,
                        f"{dx} coverage {coverage} < target {target_coverage}"
                    )
                else:
                    self.fail(f"No coverage data found for Tier-0 diagnosis: {dx}")

    def test_confusion_pair_coverage_gates(self):
        """Test confusion pair diagnoses meet coverage targets"""
        confusion_targets = {
            'gerd': 0.60,  # vs ACS
            'costochondritis': 0.70  # vs ACS
        }

        for dx, target_coverage in confusion_targets.items():
            with self.subTest(dx=dx):
                if dx in self.coverage_data:
                    coverage = self.coverage_data[dx]
                    self.assertGreaterEqual(
                        coverage, target_coverage,
                        f"{dx} coverage {coverage} < target {target_coverage}"
                    )
                else:
                    self.fail(f"No coverage data found for confusion pair diagnosis: {dx}")

    def test_other_diagnoses_coverage(self):
        """Test other diagnoses meet ≥0.50 coverage"""
        other_diagnoses = [
            'vasospastic_angina', 'stimulant_ischemia', 'pericarditis',
            'myocarditis', 'takotsubo', 'outflow_obstruction',
            'pneumonia', 'anxiety'
        ]
        target_coverage = 0.50

        for dx in other_diagnoses:
            with self.subTest(dx=dx):
                if dx in self.coverage_data:
                    coverage = self.coverage_data[dx]
                    self.assertGreaterEqual(
                        coverage, target_coverage,
                        f"{dx} coverage {coverage} < target {target_coverage}"
                    )
                # Note: These are not required to exist, so we don't fail if missing

    def test_overall_coverage_distribution(self):
        """Test overall coverage distribution is reasonable"""
        if not self.coverage_data:
            self.skipTest("No coverage data available")

        coverages = list(self.coverage_data.values())

        # Should have reasonable number of diagnoses with some coverage
        non_zero_coverage = [c for c in coverages if c > 0]
        self.assertGreater(len(non_zero_coverage), 5,
                          "Should have coverage for at least 6 diagnoses")

        # Average coverage should be reasonable
        avg_coverage = sum(coverages) / len(coverages)
        self.assertGreater(avg_coverage, 0.30,
                          f"Average coverage {avg_coverage} too low")

    def test_coverage_values_valid(self):
        """Test that all coverage values are valid percentages"""
        for dx, coverage in self.coverage_data.items():
            with self.subTest(dx=dx):
                self.assertGreaterEqual(coverage, 0.0,
                                      f"{dx} has negative coverage: {coverage}")
                self.assertLessEqual(coverage, 1.0,
                                   f"{dx} has coverage > 100%: {coverage}")

if __name__ == '__main__':
    unittest.main(verbosity=2)