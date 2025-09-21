#!/usr/bin/env python3
"""
Debug evaluation format expectations
Tests what the evaluation framework expects vs what we provide
"""

import json
import requests

# Test our API response format
api_url = "http://localhost:8010/ddx"
test_case = {
    "case_data": {
        "presentation": "55-year-old male with crushing chest pain radiating to left arm, diaphoresis, nausea, and shortness of breath. Pain started during exercise and persists at rest.",
        "age": 55,
        "sex": "M"
    }
}

print("=== Testing API Response Format ===")
try:
    response = requests.post(api_url, json=test_case, timeout=10)
    if response.status_code == 200:
        api_result = response.json()
        print("SUCCESS: API call successful")

        # Check if final_output.ddx exists and is a list
        final_output = api_result.get("final_output", {})
        ddx = final_output.get("ddx", [])

        print(f"final_output exists: {bool(final_output)}")
        print(f"ddx exists: {bool(ddx)}")
        print(f"ddx is list: {isinstance(ddx, list)}")
        print(f"ddx length: {len(ddx) if isinstance(ddx, list) else 'N/A'}")

        if isinstance(ddx, list) and ddx:
            print("\nFirst DDX entry:")
            print(json.dumps(ddx[0], indent=2))

            # Check if diagnosis names match expected format
            print("\nDiagnosis names:")
            for i, dx_entry in enumerate(ddx[:3]):
                print(f"{i+1}. {dx_entry.get('diagnosis', 'NO_DIAGNOSIS')} - {dx_entry.get('prob', 0):.3f}")

        print("\n=== Quick sanity check simulation ===")
        # Simulate the quick_eval_sanity logic
        response_obj = {"response": api_result}
        gold_dx = "acs_mi"  # What we expect to find

        # This is the exact logic from quick_eval_sanity.py line 15
        ddx_check = (response_obj.get("response", {}).get("final_output", {}) or {}).get("ddx") or response_obj.get("response", {}).get("ddx")

        print(f"Gold diagnosis: {gold_dx}")
        print(f"DDX check result: {type(ddx_check)} with {len(ddx_check) if isinstance(ddx_check, list) else 'N/A'} items")

        if isinstance(ddx_check, list):
            print("SUCCESS: DDX parsing would succeed")
        else:
            print("FAILED: DDX parsing would fail (api:DDX_FAILED)")

    else:
        print(f"FAILED: API call failed: {response.status_code}")
        print(response.text)

except Exception as e:
    print(f"ERROR: API call exception: {e}")