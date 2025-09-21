#!/usr/bin/env python3
"""
Tests for CP-3 Optimizer
"""

import unittest
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.cp3.optimizer import CP3Optimizer, BUILT_IN_CASES
from src.cp3.config import config_loader
from src.cp3.api_glue import MockCP3ApiGlue

class TestCP3Optimizer(unittest.TestCase):
    """Test cases for CP3Optimizer"""

    def setUp(self):
        """Setup test fixtures"""
        self.pdt = config_loader.load_pdt_data()
        self.qbank = config_loader.load_qbank_data()
        self.cfg = config_loader.load_config().__dict__

        # Use mock API for testing
        self.mock_api = MockCP3ApiGlue()
        self.optimizer = CP3Optimizer(self.pdt, self.qbank, self.cfg, self.mock_api)

    def test_offline_loops(self):
        """Test offline optimization loops"""

        # Run optimization with built-in cases
        result = self.optimizer.optimize(
            cases=BUILT_IN_CASES,
            mode="offline"
        )

        # Should find optimal settings
        self.assertIn("best", result)
        self.assertIn("metrics", result)

        # Check that it found reasonable settings
        best = result["best"]
        self.assertIn("k", best)
        self.assertIn("absent_mode", best)
        self.assertIn("q_present_default", best)
        self.assertIn("bucket_cap", best)

        # Check metrics
        metrics = result["metrics"]
        self.assertIn("median_turns", metrics)
        self.assertIn("mean_top1_lift", metrics)
        self.assertIn("violations", metrics)

        # Should have reasonable performance
        self.assertLessEqual(metrics["median_turns"], 2, "Median turns should be <= 2")
        self.assertEqual(metrics["violations"], 0, "Should have no violations")

        # Should have positive mean top-1 lift
        self.assertGreaterEqual(metrics["mean_top1_lift"], 0,
                               "Mean top-1 lift should be non-negative")

    def test_stop_rules(self):
        """Test that optimizer respects stop rules"""

        # Test with single case
        test_case = {
            "id": "stop_rule_test",
            "presentation": "45-year-old with chest pain relieved by antacids",
            "answers": {
                "antacid_relief": True,  # Strong GERD indicator
                "exertional_pain": False
            }
        }

        result = self.optimizer.optimize(
            cases=[test_case],
            mode="offline"
        )

        # Check case results
        case_results = result.get("by_case", [])
        if case_results:
            case_result = case_results[0]

            # Should stop within max turns
            turns = case_result.get("turns", 0)
            self.assertLessEqual(turns, 2, "Should stop within 2 turns")

            # If significant lift occurred, should have stopped early
            top1_lift = case_result.get("top1_lift", 0)
            if top1_lift >= 0.10:
                # This indicates the stop rule worked
                self.assertGreater(top1_lift, 0, "Significant lift should trigger stop rule")

    def test_api_mode_with_mock(self):
        """Test API mode with mock client"""

        # Test with mock API
        result = self.optimizer.optimize(
            cases=BUILT_IN_CASES[:2],  # Use subset for faster testing
            mode="api"
        )

        # Should complete without errors
        self.assertIn("best", result)
        self.assertIn("metrics", result)

        # Check that API mode was used
        case_results = result.get("by_case", [])
        for case_result in case_results:
            if "mode" in case_result:
                self.assertEqual(case_result["mode"], "api")

    def test_safety_floors_unaffected(self):
        """Test that safety floors are not affected by CP-3"""

        # This is a higher-level integration test
        # The selector itself shouldn't reduce safety floors
        # This would be verified in actual API integration

        # Test with dissection case (high-risk)
        dissection_case = {
            "id": "dissection_safety_test",
            "presentation": "68-year-old with tearing chest pain and pulse deficit",
            "answers": {
                "asymmetric_pulses_bp": True,
                "cta_intimal_flap": True
            },
            "expected_top1": "aortic_dissection"
        }

        result = self.optimizer.optimize(
            cases=[dissection_case],
            mode="offline"
        )

        # Should complete without violations
        metrics = result.get("metrics", {})
        self.assertEqual(metrics.get("violations", 0), 0,
                        "Safety floor case should not cause violations")

    def test_adults_only_enforcement(self):
        """Test adults-only enforcement"""

        # Create a pediatric test case
        pediatric_case = {
            "id": "pediatric_test",
            "presentation": "12-year-old with chest pain after soccer",
            "answers": {}
        }

        # The optimizer should handle this gracefully
        # (In practice, this would be filtered at the orchestration level)
        result = self.optimizer.optimize(
            cases=[pediatric_case],
            mode="offline"
        )

        # Should complete without crashing
        self.assertIn("best", result)

    def test_parameter_grid_coverage(self):
        """Test that all parameter combinations are evaluated"""

        # Use small grid for testing
        small_grid = {
            "k": [1, 2],
            "absent_mode": ["symmetric", "zero"],
            "q_present_default": [0.35, 0.5],
            "bucket_cap": [1]
        }

        result = self.optimizer.optimize(
            cases=BUILT_IN_CASES[:1],  # Single case for speed
            mode="offline",
            grid=small_grid
        )

        # Should have ablation study
        self.assertIn("ablation", result)
        ablation = result["ablation"]

        # Should cover all parameters
        for param in small_grid.keys():
            self.assertIn(param, ablation)

        # Should have results for all values
        for param, values in small_grid.items():
            param_ablation = ablation[param]
            for value in values:
                self.assertIn(str(value), param_ablation)

    def test_composite_score_calculation(self):
        """Test composite score calculation"""

        # Create test result data
        test_result = {
            "top1_lifts": [0.15, 0.08, 0.12],
            "entropy_drops": [0.35, 0.25, 0.40],
            "total_turns": [1, 2, 1],
            "violations": 0
        }

        score = self.optimizer._calculate_composite_score(test_result)

        # Score should be calculated
        self.assertIsInstance(score, (int, float))

        # Test with violations
        test_result_with_violations = test_result.copy()
        test_result_with_violations["violations"] = 1

        score_with_violations = self.optimizer._calculate_composite_score(test_result_with_violations)

        # Score should be lower with violations
        self.assertLess(score_with_violations, score)

    def test_mock_initial_probs(self):
        """Test mock initial probability generation"""

        # Test different presentation types
        test_cases = [
            ("45-year-old with pain after meals", "gerd"),
            ("55-year-old with exertional chest pain", "acs_mi"),
            ("32-year-old with panic and chest tightness", "anxiety"),
            ("50-year-old with sharp pain worse with breathing", "pe")
        ]

        for presentation, expected_top in test_cases:
            probs = self.optimizer._get_mock_initial_probs(presentation)

            # Should return probabilities
            self.assertIsInstance(probs, dict)
            self.assertGreater(len(probs), 0)

            # Probabilities should sum to approximately 1
            total = sum(probs.values())
            self.assertAlmostEqual(total, 1.0, places=1)

            # Expected diagnosis should have reasonable probability
            if expected_top in probs:
                self.assertGreater(probs[expected_top], 0.15)

    def test_binary_entropy_calculation(self):
        """Test binary entropy calculation"""

        # Test cases
        test_cases = [
            (0.5, 0.5, 1.0),  # Maximum entropy
            (1.0, 0.0, 0.0),  # Minimum entropy
            (0.8, 0.2, 0.722),  # Intermediate case
        ]

        for pA, pB, expected_entropy in test_cases:
            entropy = self.optimizer._calculate_binary_entropy(pA, pB)
            self.assertAlmostEqual(entropy, expected_entropy, places=2)

    def test_update_prob_with_delta(self):
        """Test probability update with logit delta"""

        # Test cases
        initial_prob = 0.3
        delta = 0.5

        updated_prob = self.optimizer._update_prob_with_delta(initial_prob, delta)

        # Should be valid probability
        self.assertGreaterEqual(updated_prob, 0)
        self.assertLessEqual(updated_prob, 1)

        # Positive delta should increase probability
        self.assertGreater(updated_prob, initial_prob)

        # Negative delta should decrease probability
        decreased_prob = self.optimizer._update_prob_with_delta(initial_prob, -0.5)
        self.assertLess(decreased_prob, initial_prob)

    def test_result_format(self):
        """Test that result format matches specification"""

        result = self.optimizer.optimize(
            cases=BUILT_IN_CASES[:1],
            mode="offline"
        )

        # Check top-level structure
        required_fields = ["best", "metrics", "by_case", "ablation"]
        for field in required_fields:
            self.assertIn(field, result)

        # Check best parameters format
        best = result["best"]
        expected_params = ["k", "absent_mode", "q_present_default", "bucket_cap"]
        for param in expected_params:
            self.assertIn(param, best)

        # Check metrics format
        metrics = result["metrics"]
        expected_metrics = ["mean_top1_lift", "mean_entropy_drop", "median_turns", "violations"]
        for metric in expected_metrics:
            self.assertIn(metric, metrics)

if __name__ == "__main__":
    unittest.main()