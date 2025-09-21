#!/usr/bin/env python3
"""
Full Debug: API vs Direct Model Performance
"""

import sys
import os
import requests
import json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.knowledge.enhanced_scoring import ENHANCED_SCORER

def test_cocaine_case():
    """Test the cocaine case that should return Cocaine/Amphetamine Ischemia"""

    case_text = "28M presents with acute onset chest pain 2 hours after using cocaine. Pain is substernal, 8/10 severity. Patient appears anxious and diaphoretic. Vital signs: HR 120, BP 160/95. No prior cardiac history."

    print("="*80)
    print("DEBUGGING: Cocaine Case")
    print("="*80)
    print(f"Input: {case_text}")
    print()

    # Test 1: Direct enhanced scoring
    print("1. DIRECT ENHANCED SCORING:")
    print("-" * 40)
    audits = ENHANCED_SCORER.score_all_diagnoses(case_text)

    if audits:
        print(f"Top 3 direct results:")
        for i, audit in enumerate(audits[:3]):
            print(f"  {i+1}. {audit.diagnosis} (score: {audit.total_score:.2f})")
            print(f"     Rationale: {audit.final_rationale[:100]}...")
    else:
        print("  ERROR: No direct results!")

    print()

    # Test 2: API call to CP-2
    print("2. CP-2 API CALL:")
    print("-" * 40)

    try:
        api_url = "http://localhost:8001/cp2/ddx"  # Using port 8001
        response = requests.post(
            api_url,
            json={"text": case_text},
            headers={"Content-Type": "application/json"},
            timeout=10
        )

        if response.status_code == 200:
            api_result = response.json()
            print(f"API Response Status: {response.status_code}")
            print(f"System Version: {api_result.get('system_version', 'Unknown')}")

            ddx = api_result.get("ddx", [])
            print(f"Top 3 API results:")
            for i, result in enumerate(ddx[:3]):
                print(f"  {i+1}. {result['dx']} (prob: {result['prob']:.3f})")

            # Compare top diagnoses
            direct_top = audits[0].diagnosis if audits else "None"
            api_top = ddx[0]["dx"] if ddx else "None"

            print(f"\nCOMPARISON:")
            print(f"Direct top: {direct_top}")
            print(f"API top:    {api_top}")
            print(f"Match:      {direct_top == api_top}")

        else:
            print(f"API Error: Status {response.status_code}")
            print(f"Response: {response.text}")

    except Exception as e:
        print(f"API Connection Error: {e}")

    print()

def test_vasospastic_case():
    """Test vasospastic angina case"""

    case_text = "45F with recurrent episodes of severe chest pain at rest, typically in early morning hours around 4-5 AM. Pain is described as crushing, 9/10 severity, lasts 10-15 minutes then resolves completely. Episodes occur 2-3 times per week. No exertional symptoms. Normal stress test last year. Smoker."

    print("="*80)
    print("DEBUGGING: Vasospastic Angina Case")
    print("="*80)
    print(f"Input: {case_text}")
    print()

    # Direct test
    print("1. DIRECT ENHANCED SCORING:")
    print("-" * 40)
    audits = ENHANCED_SCORER.score_all_diagnoses(case_text)

    if audits:
        print(f"Top 3 direct results:")
        for i, audit in enumerate(audits[:3]):
            print(f"  {i+1}. {audit.diagnosis} (score: {audit.total_score:.2f})")

    # API test
    print("\n2. CP-2 API CALL:")
    print("-" * 40)

    try:
        api_url = "http://localhost:8001/cp2/ddx"
        response = requests.post(
            api_url,
            json={"text": case_text},
            timeout=10
        )

        if response.status_code == 200:
            api_result = response.json()
            ddx = api_result.get("ddx", [])
            print(f"Top 3 API results:")
            for i, result in enumerate(ddx[:3]):
                print(f"  {i+1}. {result['dx']} (prob: {result['prob']:.3f})")

            # Compare
            direct_top = audits[0].diagnosis if audits else "None"
            api_top = ddx[0]["dx"] if ddx else "None"

            print(f"\nCOMPARISON:")
            print(f"Direct top: {direct_top}")
            print(f"API top:    {api_top}")
            print(f"Match:      {direct_top == api_top}")

    except Exception as e:
        print(f"API Error: {e}")

def debug_api_internals():
    """Debug what's happening inside the API"""

    print("="*80)
    print("DEBUGGING: API INTERNALS")
    print("="*80)

    # Check if enhanced scorer is working
    test_text = "chest pain crushing pressure left arm"

    print("Testing enhanced scorer directly...")
    audits = ENHANCED_SCORER.score_all_diagnoses(test_text)
    print(f"Enhanced scorer working: {len(audits) > 0}")

    if audits:
        print(f"First result: {audits[0].diagnosis} (score: {audits[0].total_score})")

    # Test API availability
    try:
        response = requests.get("http://localhost:8001/docs")
        print(f"API available at port 8001: {response.status_code == 200}")
    except:
        print("API not available at port 8001")

    try:
        response = requests.get("http://localhost:8000/docs")
        print(f"API available at port 8000: {response.status_code == 200}")
    except:
        print("API not available at port 8000")

if __name__ == "__main__":
    print("FULL DEBUG: API vs Direct Model Performance")
    print("Testing cases that showed discrepancies...")
    print()

    debug_api_internals()
    print()

    test_cocaine_case()
    print()

    test_vasospastic_case()
    print()

    print("="*80)
    print("DEBUG COMPLETE")
    print("="*80)