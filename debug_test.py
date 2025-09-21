#!/usr/bin/env python3
"""Debug test for specific failing cases"""

import requests
import json

def test_case(description, text, expected):
    print(f"\n=== {description} ===")
    print(f"Input: {text}")
    print(f"Expected: {expected}")

    try:
        response = requests.post(
            'http://localhost:8001/ddx',
            json={'text': text},
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()
            print("Top 3 diagnoses:")
            for i, dx in enumerate(result['ddx'][:3]):
                prob = dx.get('prob', 0)
                name = dx.get('dx', 'Unknown')
                status = "CORRECT" if name == expected else "WRONG"
                print(f"  {i+1}. {name} (prob: {prob:.3f}) {status}")

            # Check if expected is in top 3
            top_3 = [dx['dx'] for dx in result['ddx'][:3]]
            found = expected in top_3
            print(f"Result: {'PASS' if found else 'FAIL'}")

        else:
            print(f"Error: HTTP {response.status_code}")

    except Exception as e:
        print(f"Error: {e}")

# Test the failing cases
test_case(
    "PE with risk factors",
    "45-year-old male with sudden chest pain and dyspnea after long flight, elevated D-dimer",
    "Pulmonary Embolism"
)

test_case(
    "Acute pericarditis",
    "30-year-old female with sharp chest pain worse with position change, friction rub on exam",
    "Pericarditis/Myopericarditis"
)

test_case(
    "GERD",
    "25-year-old athlete with chest pain after eating, responds to antacids",
    "GERD/Esophagitis"
)