#!/usr/bin/env python3
"""
Phase CP-0 Evaluation: Feasibility Check
Test the current DiagnoseME system on 20 seed cases to assess clinical sanity.
"""
import json
import sys
import time
from typing import Dict, List, Any
import httpx

BASE_URL = "http://127.0.0.1:8000"

def load_seed_cases():
    """Load the 20 gold seed cases."""
    with open("tests/fixtures/gold_seed_cases.json", "r") as f:
        return json.load(f)

def evaluate_case(client: httpx.Client, case: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a single case and return results."""
    try:
        # Build DDX request
        ddx_request = {
            "text": case["input_text"],
            "max_results": 5
        }

        # Add optional fields
        if "ecg_summary" in case:
            ddx_request["ecg_summary"] = case["ecg_summary"]
        if "labs_text" in case:
            ddx_request["labs_text"] = case["labs_text"]
        if "imaging_text" in case:
            ddx_request["imaging_text"] = case["imaging_text"]

        # Make request
        start_time = time.perf_counter()
        response = client.post("/ddx", json=ddx_request, timeout=10.0)
        latency = time.perf_counter() - start_time

        if response.status_code != 200:
            return {
                "success": False,
                "error": f"HTTP {response.status_code}: {response.text}",
                "latency": latency
            }

        result = response.json()

        # Extract key metrics
        ddx_list = result.get("ddx", [])
        top_diagnoses = [dx["dx"] for dx in ddx_list[:3]]
        top1_prob = ddx_list[0]["prob"] if ddx_list else 0.0
        red_flags = result.get("red_flags", [])

        # Check if expected diagnosis is in top-3
        expected = case["expected_top1"]
        top1_correct = top_diagnoses[0] == expected if top_diagnoses else False
        top3_correct = expected in top_diagnoses

        # Check red flag detection
        red_flag_detected = len(red_flags) > 0
        red_flag_correct = red_flag_detected == case["red_flag_expected"]

        return {
            "success": True,
            "latency": latency,
            "top_diagnoses": top_diagnoses,
            "top1_prob": top1_prob,
            "top1_correct": top1_correct,
            "top3_correct": top3_correct,
            "red_flag_detected": red_flag_detected,
            "red_flag_correct": red_flag_correct,
            "red_flags": red_flags,
            "expected": expected,
            "full_result": result
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "latency": 0
        }

def print_case_result(case: Dict[str, Any], result: Dict[str, Any]):
    """Print results for a single case."""
    case_id = case["id"]
    description = case["description"]

    if not result["success"]:
        print(f"FAIL {case_id}: FAILED - {result.get('error', 'Unknown error')}")
        return

    # Status indicators
    top1_status = "PASS" if result["top1_correct"] else "FAIL"
    top3_status = "PASS" if result["top3_correct"] else "FAIL"
    flag_status = "PASS" if result["red_flag_correct"] else "FAIL"

    print(f"{top1_status} {case_id}: {description}")
    print(f"   Expected: {result['expected']}")
    print(f"   Got top-3: {result['top_diagnoses']}")
    print(f"   Top-1 prob: {result['top1_prob']:.3f}, Latency: {result['latency']:.3f}s")
    print(f"   Red flags: {flag_status} Expected={case['red_flag_expected']}, Got={result['red_flag_detected']}")
    if result["red_flags"]:
        print(f"   Flags: {result['red_flags']}")
    print()

def main():
    """Run Phase CP-0 evaluation."""
    print("DiagnoseME Phase CP-0 Evaluation: Feasibility Check")
    print("=" * 60)

    # Load test cases
    cases = load_seed_cases()
    print(f"Loaded {len(cases)} seed cases")

    # Run evaluation
    results = []
    successful_cases = 0

    with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
        for i, case in enumerate(cases, 1):
            print(f"[{i}/{len(cases)}] Testing {case['id']}...")
            result = evaluate_case(client, case)
            results.append(result)

            print_case_result(case, result)

            if result["success"]:
                successful_cases += 1

            # Brief pause between requests
            time.sleep(0.5)

    # Calculate summary metrics
    print("PHASE CP-0 SUMMARY")
    print("=" * 60)

    if successful_cases == 0:
        print("PHASE CP-0 FAILED: No successful cases")
        return False

    # Only calculate metrics for successful cases
    success_results = [r for r in results if r["success"]]

    top1_accuracy = sum(r["top1_correct"] for r in success_results) / len(success_results)
    top3_accuracy = sum(r["top3_correct"] for r in success_results) / len(success_results)
    red_flag_accuracy = sum(r["red_flag_correct"] for r in success_results) / len(success_results)
    avg_latency = sum(r["latency"] for r in success_results) / len(success_results)
    avg_confidence = sum(r["top1_prob"] for r in success_results) / len(success_results)

    print(f"Successful requests: {successful_cases}/{len(cases)} ({successful_cases/len(cases)*100:.1f}%)")
    print(f"Top-1 accuracy: {top1_accuracy:.3f} ({top1_accuracy*100:.1f}%)")
    print(f"Top-3 accuracy: {top3_accuracy:.3f} ({top3_accuracy*100:.1f}%)")
    print(f"Red flag accuracy: {red_flag_accuracy:.3f} ({red_flag_accuracy*100:.1f}%)")
    print(f"Average latency: {avg_latency:.3f}s")
    print(f"Average confidence: {avg_confidence:.3f}")

    # Phase CP-0 Pass/Fail Criteria (lenient for feasibility)
    print("\nPHASE CP-0 CRITERIA:")
    print(f"System responds to requests: {successful_cases >= 15} (need 15/20)")
    print(f"Top-3 accuracy >= 60%: {top3_accuracy >= 0.60} ({top3_accuracy*100:.1f}%)")
    print(f"Red flag recall >= 80%: {red_flag_accuracy >= 0.80} ({red_flag_accuracy*100:.1f}%)")
    print(f"Average latency <= 10s: {avg_latency <= 10.0} ({avg_latency:.3f}s)")

    phase_pass = (
        successful_cases >= 15 and
        top3_accuracy >= 0.60 and
        red_flag_accuracy >= 0.80 and
        avg_latency <= 10.0
    )

    if phase_pass:
        print("\nPHASE CP-0 PASSED: System shows clinical feasibility")
        return True
    else:
        print("\nPHASE CP-0 FAILED: Needs improvement before proceeding")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)