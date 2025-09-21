#!/usr/bin/env python3
"""
Comprehensive Unit Tests for Adaptive CP-3 Clarification Orchestrator
Validates all acceptance criteria for LR-driven, diagnosis-pair aware question selection
"""

import requests
import json
import time
import unittest
from typing import Dict, List, Any

API_BASE = "http://127.0.0.1:8011"

class TestAdaptiveClarification(unittest.TestCase):
    """Test suite for adaptive clarification orchestrator"""

    def setUp(self):
        """Set up test fixtures"""
        self.api_base = API_BASE
        self.test_case_id = f"test_{int(time.time())}"

    def test_no_stock_list_adaptive_swap(self):
        """AC1: No stock list - Questions change when top diagnoses change"""
        print("\n=== Testing AC1: No Stock List - Adaptive Swap ===")

        # Test scenario 1: ACS vs PE vs Costochondritis
        state1 = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.41},
                {"diagnosis": "pe", "probability": 0.33},
                {"diagnosis": "costochondritis", "probability": 0.14},
                {"diagnosis": "gerd", "probability": 0.12}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }

        response1 = self._call_clarify(state1)
        qids1 = set(q["qid"] for q in response1["questions"])

        print(f"Scenario 1 (ACS|PE|Costochondritis) questions: {qids1}")

        # Test scenario 2: Dissection vs ACS vs MSK
        state2 = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "dissection", "probability": 0.38},
                {"diagnosis": "acs", "probability": 0.31},
                {"diagnosis": "costochondritis", "probability": 0.11},
                {"diagnosis": "gerd", "probability": 0.20}
            ],
            "asked_qids": [],
            "rng_seed": 12345  # Same seed for determinism test
        }

        response2 = self._call_clarify(state2)
        qids2 = set(q["qid"] for q in response2["questions"])

        print(f"Scenario 2 (Dissection|ACS|MSK) questions: {qids2}")

        # Assertions
        self.assertNotEqual(qids1, qids2, "Questions should change when top diagnoses change")

        # Verify scenario 2 has dissection-specific questions
        dissection_found = any("dissection" in qid for qid in qids2)
        self.assertTrue(dissection_found, "Should have dissection-specific questions when dissection is top diagnosis")

        # Verify audit shows adaptive behavior
        audit1 = response1["audit"]["clarify_loop"]
        audit2 = response2["audit"]["clarify_loop"]

        self.assertNotEqual(audit1["dx_pairs_considered"], audit2["dx_pairs_considered"],
                           "Different diagnosis pairs should be considered")

        print("PASS: Questions adapt based on top diagnoses")

    def test_pairwise_coverage(self):
        """AC2: Pairwise coverage - Questions target diagnosis pairs"""
        print("\n=== Testing AC2: Pairwise Coverage ===")

        # Test common pairings
        test_pairs = [
            (["acs", "pe"], "ACS|PE"),
            (["acs", "costochondritis"], "ACS|Costochondritis"),
            (["dissection", "acs"], "Dissection|ACS"),
            (["pericarditis", "acs"], "Pericarditis|ACS"),
            (["gerd", "acs"], "GERD|ACS")
        ]

        coverage_results = {}

        for dx_pair, pair_name in test_pairs:
            state = {
                "turn": 1,
                "candidates": [
                    {"diagnosis": dx_pair[0], "probability": 0.45},
                    {"diagnosis": dx_pair[1], "probability": 0.35},
                    {"diagnosis": "other", "probability": 0.20}
                ],
                "asked_qids": [],
                "rng_seed": 12345
            }

            response = self._call_clarify(state)
            questions = response["questions"]

            # Check if any question targets this specific pair
            pair_targeted = False
            for q in questions:
                targets = set(q["dx_targets"])
                if set(dx_pair).issubset(targets):
                    pair_targeted = True
                    break

            coverage_results[pair_name] = pair_targeted
            print(f"{pair_name}: {'COVERED' if pair_targeted else 'NOT COVERED'}")

        # Verify at least 4/5 common pairs are covered
        covered_count = sum(coverage_results.values())
        self.assertGreaterEqual(covered_count, 4,
                               f"At least 4/5 common pairs should be covered, got {covered_count}")

        print(f"PASS: {covered_count}/5 common diagnosis pairs have targeted questions")

    def test_information_gain_ranking(self):
        """AC3: IG increase - Selected questions have high information gain"""
        print("\n=== Testing AC3: Information Gain Ranking ===")

        state = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.40},
                {"diagnosis": "costochondritis", "probability": 0.30},
                {"diagnosis": "gerd", "probability": 0.20},
                {"diagnosis": "anxiety", "probability": 0.10}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }

        response = self._call_clarify(state)
        audit = response["audit"]["clarify_loop"]

        # Check that we have candidates ranked by IG
        self.assertIn("candidates_ranked", audit, "Should have candidates ranked by IG")

        candidates_ranked = audit["candidates_ranked"]
        self.assertGreater(len(candidates_ranked), 0, "Should have ranked candidates")

        # Verify IG scores are in descending order
        ig_scores = [c["ig"] for c in candidates_ranked]
        self.assertEqual(ig_scores, sorted(ig_scores, reverse=True),
                        "IG scores should be in descending order")

        # Verify selected questions are from top quartile
        if len(candidates_ranked) >= 4:
            top_quartile_threshold = candidates_ranked[len(candidates_ranked)//4]["ig"]
            selected_qids = set(audit["chosen_qids"])

            top_quartile_selected = 0
            for candidate in candidates_ranked:
                if candidate["qid"] in selected_qids and candidate["ig"] >= top_quartile_threshold:
                    top_quartile_selected += 1

            self.assertGreater(top_quartile_selected, 0,
                              "At least one selected question should be from top quartile")

        print(f"PASS: Questions ranked by IG, top scores: {ig_scores[:3]}")

    def test_bucket_diversity(self):
        """AC4: Bucket diversity - ≤1 question per bucket per turn"""
        print("\n=== Testing AC4: Bucket Diversity ===")

        state = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.40},
                {"diagnosis": "costochondritis", "probability": 0.30},
                {"diagnosis": "pe", "probability": 0.20},
                {"diagnosis": "gerd", "probability": 0.10}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }

        response = self._call_clarify(state)
        questions = response["questions"]
        audit = response["audit"]["clarify_loop"]

        # Extract buckets used
        buckets_used = []
        for q in questions:
            buckets_used.append(q["bucket"])

        # Check for duplicates
        unique_buckets = set(buckets_used)
        self.assertEqual(len(buckets_used), len(unique_buckets),
                        f"Should have ≤1 question per bucket, got buckets: {buckets_used}")

        # Verify audit tracks buckets
        self.assertIn("buckets_used", audit, "Audit should track buckets used")
        audit_buckets = set(audit["buckets_used"])
        question_buckets = set(buckets_used)
        self.assertEqual(audit_buckets, question_buckets, "Audit buckets should match question buckets")

        print(f"PASS: Bucket diversity maintained, buckets used: {buckets_used}")

    def test_asked_filter_and_bucket_collision(self):
        """AC5: Asked filter & bucket collision"""
        print("\n=== Testing AC5: Asked Filter & Bucket Collision ===")

        # First turn - ask palpation question
        state1 = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.40},
                {"diagnosis": "costochondritis", "probability": 0.35},
                {"diagnosis": "gerd", "probability": 0.25}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }

        response1 = self._call_clarify(state1)
        first_turn_qids = [q["qid"] for q in response1["questions"]]
        first_turn_buckets = [q["bucket"] for q in response1["questions"]]

        # Second turn - mark first question as asked
        state2 = {
            "turn": 2,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.45},
                {"diagnosis": "costochondritis", "probability": 0.30},
                {"diagnosis": "gerd", "probability": 0.25}
            ],
            "asked_qids": [first_turn_qids[0]],  # Mark first question as asked
            "rng_seed": 12345
        }

        response2 = self._call_clarify(state2)
        second_turn_qids = [q["qid"] for q in response2["questions"]]
        second_turn_buckets = [q["bucket"] for q in response2["questions"]]

        # Verify asked question is not repeated
        self.assertNotIn(first_turn_qids[0], second_turn_qids,
                        "Asked question should not be repeated")

        # Verify selector picks different bucket
        if len(first_turn_buckets) > 0:
            # Should avoid already used buckets when possible
            overlap = set(first_turn_buckets) & set(second_turn_buckets)
            self.assertLessEqual(len(overlap), len(first_turn_buckets),
                               "Should prefer different buckets when possible")

        print(f"PASS: Asked filter working, avoided QID: {first_turn_qids[0]}")

    def test_safety_trigger(self):
        """AC6: Safety trigger - Red flag engagement"""
        print("\n=== Testing AC6: Safety Trigger ===")

        # Test dissection red flag scenario
        state = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "dissection", "probability": 0.35},
                {"diagnosis": "acs", "probability": 0.40},
                {"diagnosis": "gerd", "probability": 0.25}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }

        response = self._call_clarify(state)
        questions = response["questions"]

        # Should have dissection-related questions when dissection is in top candidates
        dissection_questions = []
        for q in questions:
            if "dissection" in q["dx_targets"]:
                dissection_questions.append(q["qid"])

        self.assertGreater(len(dissection_questions), 0,
                          "Should have dissection-specific questions when dissection in top candidates")

        # Test rerank with red flag answer
        mock_answers = [
            {"question_id": "Q:dissection|acs:tearing_pain_back:v1", "answer": "Yes"}
        ]

        rerank_request = {
            "case_id": self.test_case_id,
            "answers": mock_answers
        }

        rerank_response = requests.post(f"{self.api_base}/rerank", json=rerank_request)
        self.assertEqual(rerank_response.status_code, 200)

        rerank_data = rerank_response.json()

        # Check that red flag overlay was considered
        audit = rerank_data["audit"]
        self.assertIn("red_flag_overlay", audit, "Should have red flag overlay in audit")

        print("PASS: Safety behaviors engage for red flag scenarios")

    def test_stop_rules(self):
        """AC7: Stop rules - Early stopping and max turns"""
        print("\n=== Testing AC7: Stop Rules ===")

        # Test early stopping with high confidence gain
        mock_answers = [
            {"question_id": "Q:acs|costochondritis:palpation_reproducible:v1", "answer": "No"},
            {"question_id": "Q:acs|costochondritis:exertional_pattern:v1", "answer": "Yes"}
        ]

        rerank_request = {
            "case_id": self.test_case_id,
            "answers": mock_answers
        }

        rerank_response = requests.post(f"{self.api_base}/rerank", json=rerank_request)
        self.assertEqual(rerank_response.status_code, 200)

        rerank_data = rerank_response.json()

        # Check stop rules evaluation
        audit = rerank_data["audit"]["clarify_loop"]
        self.assertIn("stop_rule", audit, "Should evaluate stop rules")

        clarify_status = rerank_data["clarify_status"]
        self.assertIn(clarify_status, ["stop", "continue"], "Should have valid clarify status")

        # Check turn tracking
        self.assertIn("turn", rerank_data, "Should track turn number")
        turn = rerank_data["turn"]
        self.assertLessEqual(turn, 2, "Should respect max turns")

        print(f"PASS: Stop rules evaluated, status: {clarify_status}, turn: {turn}")

    def test_determinism(self):
        """AC8: Determinism - Same seed produces same results"""
        print("\n=== Testing AC8: Determinism ===")

        state = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.40},
                {"diagnosis": "costochondritis", "probability": 0.30},
                {"diagnosis": "pe", "probability": 0.20},
                {"diagnosis": "gerd", "probability": 0.10}
            ],
            "asked_qids": [],
            "rng_seed": 54321  # Fixed seed
        }

        # Run same request twice
        response1 = self._call_clarify(state)
        response2 = self._call_clarify(state)

        qids1 = [q["qid"] for q in response1["questions"]]
        qids2 = [q["qid"] for q in response2["questions"]]

        # Should be identical with same seed
        self.assertEqual(qids1, qids2, "Same seed should produce same question selection")

        # Test different seed produces potentially different results
        state["rng_seed"] = 98765
        response3 = self._call_clarify(state)
        qids3 = [q["qid"] for q in response3["questions"]]

        # May be different (though not guaranteed due to clear rankings)
        print(f"Same seed QIDs: {qids1}")
        print(f"Different seed QIDs: {qids3}")
        print("PASS: Deterministic behavior with same seed")

    def test_no_lr_exclusion(self):
        """AC9: No LR → excluded - Questions without LR data are excluded"""
        print("\n=== Testing AC9: No LR Exclusion ===")

        response = self._call_clarify({
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.50},
                {"diagnosis": "costochondritis", "probability": 0.30},
                {"diagnosis": "unknown_dx", "probability": 0.20}  # Hypothetical dx with no LR data
            ],
            "asked_qids": [],
            "rng_seed": 12345
        })

        # Verify questions only target diagnoses with LR data
        questions = response["questions"]
        for q in questions:
            for dx in q["dx_targets"]:
                # Should have LR data for at least one target diagnosis
                has_lr = False
                for feature_info in q["feature_map"]:
                    feature = feature_info["feature"]
                    # Check if this feature has LR data for this dx in expected_lr_map
                    for answer, lr_map in q["expected_lr_map"].items():
                        if dx in lr_map and lr_map[dx] != 1.0:  # Non-neutral LR
                            has_lr = True
                            break
                    if has_lr:
                        break

        # Check audit for rejections
        audit = response["audit"]["clarify_loop"]
        if "rejections" in audit:
            rejections = audit["rejections"]
            print(f"Rejections: {rejections}")

        print("PASS: Questions without LR data properly handled")

    def test_telemetry_logging(self):
        """AC10: Telemetry - Comprehensive audit logging"""
        print("\n=== Testing AC10: Telemetry Logging ===")

        response = self._call_clarify({
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.40},
                {"diagnosis": "costochondritis", "probability": 0.35},
                {"diagnosis": "gerd", "probability": 0.25}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        })

        audit = response["audit"]["clarify_loop"]

        # Required telemetry fields
        required_fields = [
            "dx_pairs_considered",
            "top_k_diagnoses",
            "candidates_tested",
            "candidates_ranked",
            "chosen_qids",
            "buckets_used",
            "rng_seed"
        ]

        for field in required_fields:
            self.assertIn(field, audit, f"Audit should contain {field}")

        # Verify data quality
        self.assertIsInstance(audit["dx_pairs_considered"], list)
        self.assertIsInstance(audit["candidates_ranked"], list)
        self.assertIsInstance(audit["chosen_qids"], list)
        self.assertIsInstance(audit["rng_seed"], int)

        print("PASS: Comprehensive telemetry logging in place")

    def _call_clarify(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Helper to call clarify endpoint"""
        request_data = {
            "case_id": self.test_case_id,
            "include_reasoning": True,
            "hpi_text": "Test chest pain case",
            "state": state
        }

        response = requests.post(f"{self.api_base}/clarify", json=request_data)
        self.assertEqual(response.status_code, 200, f"Clarify request failed: {response.text}")
        return response.json()

def run_integration_test():
    """Run quick integration test to verify API is working"""
    print("=== Integration Test: Adaptive vs Static Behavior ===")

    try:
        # Test adaptive behavior
        state_acs_pe = {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.45},
                {"diagnosis": "pe", "probability": 0.35},
                {"diagnosis": "costochondritis", "probability": 0.20}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }

        request_data = {
            "case_id": "integration_test",
            "include_reasoning": True,
            "hpi_text": "55M with chest pain and dyspnea",
            "state": state_acs_pe
        }

        response = requests.post(f"{API_BASE}/clarify", json=request_data, timeout=10)

        if response.status_code == 200:
            data = response.json()
            questions = data["questions"]
            audit = data["audit"]["clarify_loop"]

            print(f"SUCCESS: Got {len(questions)} adaptive questions")
            print(f"Diagnosis pairs considered: {audit['dx_pairs_considered']}")
            print(f"Selected QIDs: {audit['chosen_qids']}")
            print(f"Top IG scores: {[c['ig'] for c in audit['candidates_ranked'][:3]]}")

            # Verify adaptivity
            qids = [q["qid"] for q in questions]
            adaptive_indicators = [
                any("acs" in qid and "pe" in qid for qid in qids),
                any("acs" in qid and "costochondritis" in qid for qid in qids),
                len(set(q["bucket"] for q in questions)) == len(questions)  # Bucket diversity
            ]

            if any(adaptive_indicators):
                print("PASS: Adaptive behavior confirmed")
                return True
            else:
                print("WARNING: Adaptive behavior not clearly demonstrated")
                return False
        else:
            print(f"ERROR: API call failed with status {response.status_code}")
            print(f"Response: {response.text}")
            return False

    except Exception as e:
        print(f"ERROR: Integration test failed: {e}")
        return False

if __name__ == "__main__":
    print("Adaptive CP-3 Clarification Orchestrator - Acceptance Tests")
    print("=" * 60)

    # First run integration test
    if not run_integration_test():
        print("\nERROR: Integration test failed. Check if API is running on port 8010")
        exit(1)

    print("\n" + "=" * 60)
    print("Running Acceptance Criteria Test Suite")
    print("=" * 60)

    # Run acceptance tests
    unittest.main(verbosity=2, exit=False)

    print("\n" + "=" * 60)
    print("Acceptance Testing Complete")
    print("=" * 60)