#!/usr/bin/env python3
"""
Test both CP-1 and CP-2 endpoints to ensure they work correctly
"""

import requests
import json
from typing import Dict, Any


def test_endpoint(endpoint: str, test_case: str, description: str) -> Dict[str, Any]:
    """Test a specific endpoint with a test case"""

    url = f"http://localhost:8001{endpoint}"
    payload = {"text": test_case}

    print(f"\n=== Testing {endpoint} ===")
    print(f"Description: {description}")
    print(f"Test case: {test_case[:100]}...")

    try:
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()

        result = response.json()
        print(f"Status: SUCCESS ({response.status_code})")

        # Basic validation
        if "ddx" not in result:
            print("ERROR: No 'ddx' field in response")
            return {"success": False, "error": "Missing ddx field"}

        ddx_list = result["ddx"]
        if not ddx_list or len(ddx_list) == 0:
            print("ERROR: Empty ddx list")
            return {"success": False, "error": "Empty ddx list"}

        print(f"DDX count: {len(ddx_list)}")

        # Show top 3 diagnoses
        for i, dx in enumerate(ddx_list[:3]):
            dx_name = dx.get("dx", "Unknown")
            prob = dx.get("prob", 0.0)
            print(f"  {i+1}. {dx_name}: {prob:.1%}")

        # CP-2 specific validation
        if endpoint == "/cp2/ddx":
            required_cp2_fields = ["confidence_analysis", "red_flag_alerts", "parsing_quality"]
            for field in required_cp2_fields:
                if field not in result:
                    print(f"ERROR: Missing CP-2 field: {field}")
                    return {"success": False, "error": f"Missing {field} field"}

            print(f"CP-2 Features:")
            print(f"  Confidence analyses: {len(result.get('confidence_analysis', []))}")
            print(f"  Red flag alerts: {result.get('red_flag_alerts', {}).get('has_red_flags', False)}")
            print(f"  Parsing quality: {result.get('parsing_quality', {}).get('completeness', 'N/A')}")

            # Check for detailed reasoning (should not be generic)
            top_dx = ddx_list[0]
            why_reasons = top_dx.get("why", [])
            if why_reasons:
                has_generic = any("Pattern aligns with known presentations" in reason for reason in why_reasons)
                print(f"  Has generic reasoning: {has_generic}")
                print(f"  Reasoning sample: {why_reasons[0][:80]}...")

        return {
            "success": True,
            "ddx_count": len(ddx_list),
            "top_diagnosis": ddx_list[0].get("dx", "Unknown"),
            "top_probability": ddx_list[0].get("prob", 0.0),
            "response_size": len(json.dumps(result))
        }

    except requests.exceptions.RequestException as e:
        print(f"ERROR: Request failed - {e}")
        return {"success": False, "error": str(e)}
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON response - {e}")
        return {"success": False, "error": f"JSON decode error: {e}"}
    except Exception as e:
        print(f"ERROR: Unexpected error - {e}")
        return {"success": False, "error": str(e)}


def main():
    """Run comprehensive tests of both CP-1 and CP-2 endpoints"""

    print("=== CP-1 and CP-2 Endpoint Testing ===")

    # Test cases covering various scenarios
    test_cases = [
        {
            "case": "45-year-old male with crushing chest pain radiating to left arm, diaphoresis, and nausea. Pain started 2 hours ago while mowing the lawn. Has history of hypertension and diabetes.",
            "description": "Classic ACS presentation - should trigger red-flag alerts"
        },
        {
            "case": "22-year-old female with sharp chest pain that worsens with inspiration and movement. Pain is reproducible with palpation. No radiation, no associated symptoms. Recent URI.",
            "description": "MSK/Costochondritis case - low risk"
        },
        {
            "case": "68-year-old male with sudden onset severe tearing chest pain radiating to back. Blood pressure 180/110. History of hypertension.",
            "description": "Aortic dissection presentation - critical red-flag"
        },
        {
            "case": "35-year-old female with chest burning that improves with antacids. Worse after large meals and when lying down.",
            "description": "GERD presentation - should capture antacid response"
        }
    ]

    results = {}

    for i, test_case in enumerate(test_cases):
        case_id = f"case_{i+1}"
        results[case_id] = {
            "description": test_case["description"],
            "cp1_result": test_endpoint("/ddx", test_case["case"], test_case["description"]),
            "cp2_result": test_endpoint("/cp2/ddx", test_case["case"], test_case["description"])
        }

    # Summary report
    print(f"\n{'='*60}")
    print("SUMMARY REPORT")
    print(f"{'='*60}")

    cp1_success = sum(1 for r in results.values() if r["cp1_result"]["success"])
    cp2_success = sum(1 for r in results.values() if r["cp2_result"]["success"])

    print(f"CP-1 Endpoint: {cp1_success}/{len(test_cases)} tests passed")
    print(f"CP-2 Endpoint: {cp2_success}/{len(test_cases)} tests passed")

    # Detailed comparison
    for case_id, result in results.items():
        print(f"\n{case_id.upper()}:")
        print(f"  Description: {result['description']}")

        cp1 = result["cp1_result"]
        cp2 = result["cp2_result"]

        if cp1["success"] and cp2["success"]:
            print(f"  CP-1: {cp1['top_diagnosis']} ({cp1['top_probability']:.1%})")
            print(f"  CP-2: {cp2['top_diagnosis']} ({cp2['top_probability']:.1%})")
            print(f"  Response sizes: CP-1={cp1['response_size']}B, CP-2={cp2['response_size']}B")
        else:
            if not cp1["success"]:
                print(f"  CP-1 FAILED: {cp1['error']}")
            if not cp2["success"]:
                print(f"  CP-2 FAILED: {cp2['error']}")

    # Overall assessment
    print(f"\n{'='*60}")
    print("OVERALL ASSESSMENT")
    print(f"{'='*60}")

    if cp1_success == len(test_cases) and cp2_success == len(test_cases):
        print("SUCCESS: Both CP-1 and CP-2 endpoints are working correctly")
        print("SUCCESS: Ready for graduation to next phase")
    else:
        print("FAILURE: Some endpoints failed - require fixes before proceeding")

    return cp1_success == len(test_cases) and cp2_success == len(test_cases)


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)