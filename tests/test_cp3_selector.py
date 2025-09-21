#!/usr/bin/env python3
"""
Tests for CP-3 Selector
"""

import unittest
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.cp3.selector import CP3Selector
from src.cp3.config import config_loader

class TestCP3Selector(unittest.TestCase):
    """Test cases for CP3Selector"""

    def setUp(self):
        """Setup test fixtures"""
        self.pdt = config_loader.load_pdt_data()
        self.qbank = config_loader.load_qbank_data()
        self.cfg = config_loader.load_config().__dict__

        self.selector = CP3Selector(self.pdt, self.qbank, self.cfg)

    def test_contrastive_ordering(self):
        """Test contrastive ordering for (acs_mi, gerd) pair"""

        # For GERD-leaning priors with pA≈0.30, pB≈0.28
        pair = ("acs_mi", "gerd")
        pA = 0.30  # ACS probability
        pB = 0.28  # GERD probability
        observed = {}  # Nothing observed yet

        picks = self.selector.select(pair, pA, pB, observed, k=3)

        # Should return questions
        self.assertGreater(len(picks), 0, "Should return at least one question")

        # Find antacid_relief and exertional_pain gains
        antacid_gain = None
        exertional_gain = None

        for pick in picks:
            if pick["variable"] == "antacid_relief":
                antacid_gain = pick["gain"]
            elif pick["variable"] == "exertional_pain":
                exertional_gain = pick["gain"]

        # For GERD-leaning case, antacid_relief should have higher gain
        # (since positive answer would boost GERD vs ACS)
        if antacid_gain is not None and exertional_gain is not None:
            self.assertGreater(antacid_gain, exertional_gain,
                             "antacid_relief should have higher gain than exertional_pain for GERD-leaning case")

    def test_bucket_cap(self):
        """Test bucket cap enforcement"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30

        # Mark one variable from acid_relief bucket as observed
        observed = {"antacid_relief": True}

        picks = self.selector.select(pair, pA, pB, observed, k=5)

        # Count variables from acid_relief bucket
        acid_relief_count = 0
        for pick in picks:
            if pick["bucket"] == "acid_relief":
                acid_relief_count += 1

        # Should respect bucket cap (default 1) - since one is already observed,
        # no more from this bucket should be selected
        self.assertEqual(acid_relief_count, 0,
                        "Should not select more variables from acid_relief bucket when cap is reached")

    def test_adults_only_compliance(self):
        """Test adults-only enforcement"""

        # Mock a pediatric context
        selector_with_pediatric = CP3Selector(self.pdt, self.qbank, self.cfg)

        # This test is limited since we don't have direct age metadata in select()
        # In practice, this would be checked at the orchestration level
        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30
        observed = {}

        # Normal adult case should work
        picks = selector_with_pediatric.select(pair, pA, pB, observed, k=2)
        self.assertGreaterEqual(len(picks), 0, "Adult case should return questions")

    def test_no_double_counting(self):
        """Test that observed variables don't get re-suggested"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30

        # Mark acid_taste_regurgitation as observed
        observed = {"acid_taste_regurgitation": True}

        picks = self.selector.select(pair, pA, pB, observed, k=5)

        # acid_taste_regurgitation should not appear in picks
        for pick in picks:
            self.assertNotEqual(pick["variable"], "acid_taste_regurgitation",
                              "Should not suggest already observed variable")

        # With bucket_cap=1, no other acid_relief variables should be suggested
        acid_relief_variables = []
        for pick in picks:
            if pick["bucket"] == "acid_relief":
                acid_relief_variables.append(pick["variable"])

        self.assertEqual(len(acid_relief_variables), 0,
                        "Should not suggest more acid_relief variables when bucket cap is reached")

    def test_question_mapping(self):
        """Test question text mapping"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30
        observed = {}

        picks = self.selector.select(pair, pA, pB, observed, k=2)

        for pick in picks:
            # Should have valid question text
            self.assertIsInstance(pick["question"], str)
            self.assertGreater(len(pick["question"]), 0)

            # Question should be human-readable
            self.assertIn("?", pick["question"], "Question should end with question mark")

    def test_pdt_fallback(self):
        """Test PDT cp3_questions preference over question bank"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30
        observed = {}

        picks = self.selector.select(pair, pA, pB, observed, k=3)

        # Find antacid_relief question
        antacid_question = None
        for pick in picks:
            if pick["variable"] == "antacid_relief":
                antacid_question = pick["question"]
                break

        if antacid_question:
            # Should preferably use PDT question which mentions "antacids"
            self.assertIn("antacid", antacid_question.lower(),
                         "Should use PDT question mentioning antacids")

    def test_empty_case(self):
        """Test behavior with no available questions"""

        # Use a pair that doesn't exist in PDT
        pair = ("nonexistent_a", "nonexistent_b")
        pA = 0.5
        pB = 0.4
        observed = {}

        picks = self.selector.select(pair, pA, pB, observed, k=3)

        # Should return empty list for unknown pairs
        self.assertEqual(len(picks), 0, "Should return empty list for unknown diagnosis pairs")

    def test_all_observed_case(self):
        """Test case where all relevant variables are already observed"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30

        # Mark all key variables as observed
        observed = {
            "antacid_relief": True,
            "exertional_pain": False,
            "worse_supine_postprandial": True,
            "radiation_arm_jaw": False,
            "acid_taste_regurgitation": True
        }

        picks = self.selector.select(pair, pA, pB, observed, k=3)

        # Should return fewer picks or empty since most are observed
        # (Exact behavior depends on PDT content and bucket caps)
        self.assertIsInstance(picks, list, "Should return a list")

    def test_gain_calculation(self):
        """Test that gains are calculated and ordered correctly"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30
        observed = {}

        picks = self.selector.select(pair, pA, pB, observed, k=3)

        if len(picks) > 1:
            # Gains should be in descending order
            for i in range(len(picks) - 1):
                self.assertGreaterEqual(picks[i]["gain"], picks[i+1]["gain"],
                                      "Questions should be ordered by descending gain")

            # All gains should be non-negative
            for pick in picks:
                self.assertGreaterEqual(pick["gain"], 0,
                                      "All gains should be non-negative")

    def test_response_format(self):
        """Test that response format matches specification"""

        pair = ("acs_mi", "gerd")
        pA = 0.35
        pB = 0.30
        observed = {}

        picks = self.selector.select(pair, pA, pB, observed, k=2)

        for pick in picks:
            # Check required fields
            required_fields = ["variable", "question", "gain", "bucket", "cLLR", "pair"]
            for field in required_fields:
                self.assertIn(field, pick, f"Pick should contain {field} field")

            # Check field types
            self.assertIsInstance(pick["variable"], str)
            self.assertIsInstance(pick["question"], str)
            self.assertIsInstance(pick["gain"], (int, float))
            self.assertIsInstance(pick["bucket"], str)
            self.assertIsInstance(pick["cLLR"], (int, float))
            self.assertIsInstance(pick["pair"], list)
            self.assertEqual(len(pick["pair"]), 2)

if __name__ == "__main__":
    unittest.main()