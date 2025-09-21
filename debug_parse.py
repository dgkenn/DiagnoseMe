#!/usr/bin/env python3
"""Debug NLP parsing for failing cases"""

import requests
import json

def test_parse(description, text):
    print(f"\n=== {description} ===")
    print(f"Input: {text}")

    try:
        response = requests.post(
            'http://localhost:8001/parse',
            json={'input_text': text},
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()
            parsed = result['parsed']

            print("Extracted features:")
            print(f"  Demographics: age={parsed['demographics'].get('age')}, sex={parsed['demographics'].get('sex')}")
            print(f"  Pain character: {parsed['pain'].get('character', [])}")
            print(f"  Pain onset: {parsed['pain'].get('onset')}")
            print(f"  Pain radiation: {parsed['pain'].get('radiation', [])}")
            print(f"  Associated symptoms:")
            for symptom in ['dyspnea', 'diaphoresis', 'palpitations', 'cough', 'fever']:
                value = parsed['associated'].get(symptom)
                if value:
                    print(f"    {symptom}: {value}")
            print(f"  Risk factors:")
            for rf, value in parsed['risk_factors'].items():
                if value:
                    print(f"    {rf}: {value}")
            print(f"  Labs:")
            for lab, value in parsed['tests']['labs'].items():
                if value:
                    print(f"    {lab}: {value}")
            print(f"  Recognized features: {parsed.get('recognized_features', [])}")
            print(f"  Negated features: {parsed.get('negated_features', [])}")

        else:
            print(f"Error: HTTP {response.status_code}")

    except Exception as e:
        print(f"Error: {e}")

# Test the failing cases
test_parse(
    "PE with risk factors",
    "45-year-old male with sudden chest pain and dyspnea after long flight, elevated D-dimer"
)

test_parse(
    "Acute pericarditis",
    "30-year-old female with sharp chest pain worse with position change, friction rub on exam"
)

test_parse(
    "GERD",
    "25-year-old athlete with chest pain after eating, responds to antacids"
)