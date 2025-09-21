#!/usr/bin/env python3

import requests
import json

API_BASE = "http://127.0.0.1:8009"

def test_clarify_endpoint():
    """Test the /clarify endpoint with mock candidate data"""

    clarify_request = {
        "case_id": "test_case_001",
        "include_reasoning": True,
        "hpi_text": "55M with crushing chest pain, diaphoresis, and shortness of breath. Pain started 2 hours ago while resting.",
        "state": {
            "turn": 1,
            "session_id": "session_001",
            "candidates": [
                {
                    "diagnosis": "acs",
                    "probability": 0.45,
                    "reasoning": "Chest pain with crushing quality and diaphoresis"
                },
                {
                    "diagnosis": "costochondritis",
                    "probability": 0.25,
                    "reasoning": "Reproducible chest pain on palpation"
                },
                {
                    "diagnosis": "gerd",
                    "probability": 0.20,
                    "reasoning": "Burning chest pain worse after meals"
                },
                {
                    "diagnosis": "anxiety",
                    "probability": 0.10,
                    "reasoning": "Chest tightness with palpitations"
                }
            ]
        }
    }

    print("Testing /clarify endpoint...")
    print(f"Request: {json.dumps(clarify_request, indent=2)}")

    try:
        response = requests.post(f"{API_BASE}/clarify", json=clarify_request, timeout=30)
        print(f"\nStatus Code: {response.status_code}")

        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")

            # Validate response structure
            assert "questions" in result
            assert "clarify_policy" in result
            assert "audit" in result
            assert len(result["questions"]) <= 3  # Max questions per turn

            for question in result["questions"]:
                assert "qid" in question
                assert "text" in question
                assert "options" in question
                assert "dx_targets" in question
                assert "expected_lr_map" in question

            print("\nPASS /clarify endpoint test PASSED")
            return True

        else:
            print(f"ERROR Error: {response.status_code}")
            print(f"Response: {response.text}")
            return False

    except Exception as e:
        print(f"ERROR Exception: {e}")
        return False

def test_rerank_endpoint():
    """Test the /rerank endpoint with sample answers"""

    # Mock answers to clarifying questions
    mock_answers = [
        {
            "question_id": "palpation_reproducible",
            "answer": "No"
        },
        {
            "question_id": "radiation_pattern",
            "answer": "Yes - radiates to left arm"
        }
    ]

    rerank_request = {
        "case_id": "test_case_001",
        "answers": mock_answers
    }

    print("\nTesting /rerank endpoint...")
    print(f"Request: {json.dumps(rerank_request, indent=2)}")

    try:
        response = requests.post(f"{API_BASE}/rerank", json=rerank_request, timeout=30)
        print(f"\nStatus Code: {response.status_code}")

        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")

            # Validate response structure
            assert "case_id" in result
            assert "ddx" in result
            assert "audit" in result

            # Check that response is well-formed
            ddx = result["ddx"]
            assert isinstance(ddx, list)

            for candidate in ddx:
                assert "dx_code" in candidate
                assert "p" in candidate

            print("\nPASS /rerank endpoint test PASSED")
            return True

        else:
            print(f"ERROR Error: {response.status_code}")
            print(f"Response: {response.text}")
            return False

    except Exception as e:
        print(f"ERROR Exception: {e}")
        return False

if __name__ == "__main__":
    print("CP-3 Clarification Orchestrator Test Suite")
    print("=" * 50)

    clarify_success = test_clarify_endpoint()
    rerank_success = test_rerank_endpoint()

    print("\n" + "=" * 50)
    print("TEST SUMMARY:")
    print(f"PASS /clarify endpoint: {'PASSED' if clarify_success else 'FAILED'}")
    print(f"PASS /rerank endpoint: {'PASSED' if rerank_success else 'FAILED'}")

    if clarify_success and rerank_success:
        print("\nSUCCESS ALL TESTS PASSED - CP-3 Clarification Orchestrator is working!")
    else:
        print("\nERROR Some tests failed - needs investigation")