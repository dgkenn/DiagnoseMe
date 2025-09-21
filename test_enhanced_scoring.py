#!/usr/bin/env python3
"""
Test Enhanced Scoring System with Adversarial Cases
Validates the specific improvements for GERD, PE, Costochondritis, and Aortic Dissection
"""

import json
import requests
import time
from typing import List, Dict, Any

# Adversarial test cases as specified
ADVERSARIAL_CASES = [
    {
        "id": "gerd_vs_acs",
        "text": "Burning chest pain after large spicy meal; worse when lying down; relief with Tums; no exertional pattern; normal ECG, negative troponin.",
        "expected_top": "GERD",
        "expected_behavior": "GERD ranked above ACS with clear audit citing antacid relief + post-prandial + burning quality",
        "category": "GERD"
    },
    {
        "id": "pe_subtle_postop",
        "text": "Post-op day 7 after knee surgery; mild pleuritic chest discomfort; HR 104; SpO2 93% on room air; no cough or fever.",
        "expected_top": "PE",
        "expected_behavior": "PE >= top-2 with explicit risk factor credit and tachycardia/hypoxemia recognition",
        "category": "PE"
    },
    {
        "id": "costochondritis_movement",
        "text": "Localized left chest pain worse with twisting and lifting boxes; tender to touch per patient; normal vitals; normal ECG.",
        "expected_top": "Costochondritis",
        "expected_behavior": "Costochondritis ranked above ACS; audit notes movement triggers and chest wall tenderness phrasing",
        "category": "Costochondritis"
    },
    {
        "id": "dissection_atypical",
        "text": "Sudden, severe back pain radiating to chest; history of uncontrolled hypertension; feels like a knife; transient left arm weakness; unequal pulses.",
        "expected_top": "Aortic Dissection",
        "expected_behavior": "Dissection top-1 with strong feature hits even without the exact word 'tearing'",
        "category": "Aortic Dissection"
    },
    {
        "id": "acs_weak_vs_gerd_strong",
        "text": "Non-exertional chest discomfort; burning quality; worse at night; improved with omeprazole; normal ECG; troponin negative.",
        "expected_top": "GERD",
        "expected_behavior": "GERD > ACS; explain why",
        "category": "Anti-bias"
    },
    {
        "id": "pe_low_risk",
        "text": "Mild chest tightness after a cold; HR 78; SpO2 98%; no surgery/immobilization/cancer; no dyspnea.",
        "expected_top": "NOT PE",
        "expected_behavior": "PE not in top-3; provide rationale referencing absent risk and physiologic signs",
        "category": "PE negative"
    }
]

# Additional test cases from the original problematic set
ORIGINAL_PROBLEM_CASES = [
    {
        "id": "gerd_typical_original",
        "text": "45 year old female with burning epigastric and retrosternal pain after eating spicy meal. Pain worse when lying flat, improved with antacids. History of occasional heartburn. No radiation. Normal vital signs.",
        "expected_top": "GERD",
        "category": "GERD"
    },
    {
        "id": "pe_typical_original",
        "text": "55 year old female with sudden onset pleuritic chest pain and dyspnea. Recent long flight from Europe. Mild hemoptysis. HR 110, RR 24, O2 sat 92% on room air.",
        "expected_top": "PE",
        "category": "PE"
    },
    {
        "id": "costochondritis_typical_original",
        "text": "30 year old male with sharp chest wall pain that is reproducible with palpation. Pain worse with movement and deep breathing. Tender over costochondral junctions. No other symptoms.",
        "expected_top": "Costochondritis",
        "category": "Costochondritis"
    }
]


def test_enhanced_scoring_direct():
    """Test the enhanced scoring system directly"""

    print("=== Direct Enhanced Scoring Tests ===")
    print()

    from src.knowledge.enhanced_scoring import ENHANCED_SCORER

    for case in ADVERSARIAL_CASES:
        print(f"Testing: {case['id']}")
        print(f"Text: {case['text']}")
        print(f"Expected: {case['expected_top']}")
        print()

        audits = ENHANCED_SCORER.score_all_diagnoses(case['text'])

        print("Diagnosis Scores:")
        for audit in audits:
            print(f"  {audit.diagnosis}: {audit.total_score:.2f}")
            print(f"    Features: {[f.feature_id for f in audit.features_matched]}")
            print(f"    Contradictions: {[f.feature_id for f in audit.contradictions]}")
            print(f"    Rationale: {audit.final_rationale}")
            print()

        print("-" * 60)
        print()


def test_enhanced_scoring_api(api_url: str = "http://localhost:8001"):
    """Test the enhanced scoring through the API"""

    print("=== API Enhanced Scoring Tests ===")
    print()

    results = {
        "adversarial_tests": {},
        "original_problem_tests": {},
        "acceptance_criteria": {
            "gerd_improvement": False,
            "pe_improvement": False,
            "costochondritis_improvement": False,
            "aortic_dissection_improvement": False,
            "anti_bias_working": False
        }
    }

    # Test adversarial cases
    print("Testing Adversarial Cases:")
    print("=" * 40)

    for case in ADVERSARIAL_CASES:
        print(f"\nCase: {case['id']}")
        print(f"Expected: {case['expected_behavior']}")

        try:
            response = requests.post(
                f"{api_url}/cp2/ddx",
                json={"text": case["text"]},
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()

                # Extract top diagnosis
                if data.get("ddx") and len(data["ddx"]) > 0:
                    top_diagnosis = data["ddx"][0].get("dx", "Unknown")
                    top_prob = data["ddx"][0].get("prob", 0.0)

                    print(f"Actual top: {top_diagnosis} ({top_prob:.3f})")

                    # Check if expected diagnosis is in top 3
                    top_3_diagnoses = [dx.get("dx", "") for dx in data["ddx"][:3]]

                    expected_found = False
                    if case["expected_top"] != "NOT PE":
                        expected_found = any(case["expected_top"].lower() in dx.lower() for dx in top_3_diagnoses)
                        if case["expected_top"].lower() in top_diagnosis.lower():
                            expected_found = True
                    else:
                        # For "NOT PE" case, check PE is not in top 3
                        expected_found = not any("pulmonary embolism" in dx.lower() or "pe" == dx.lower() for dx in top_3_diagnoses)

                    print(f"Expected found: {'PASS' if expected_found else 'FAIL'}")

                    # Store results
                    results["adversarial_tests"][case["id"]] = {
                        "expected": case["expected_top"],
                        "actual": top_diagnosis,
                        "probability": top_prob,
                        "pass": expected_found,
                        "category": case["category"]
                    }

                else:
                    print("ERROR: No diagnoses returned")
                    results["adversarial_tests"][case["id"]] = {"error": "No diagnoses"}

            else:
                print(f"ERROR: API returned {response.status_code}")
                results["adversarial_tests"][case["id"]] = {"error": f"API error {response.status_code}"}

        except Exception as e:
            print(f"ERROR: {e}")
            results["adversarial_tests"][case["id"]] = {"error": str(e)}

    # Test original problem cases
    print("\n" + "=" * 40)
    print("Testing Original Problem Cases:")
    print("=" * 40)

    for case in ORIGINAL_PROBLEM_CASES:
        print(f"\nCase: {case['id']}")
        print(f"Expected: {case['expected_top']}")

        try:
            response = requests.post(
                f"{api_url}/cp2/ddx",
                json={"text": case["text"]},
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()

                if data.get("ddx") and len(data["ddx"]) > 0:
                    top_diagnosis = data["ddx"][0].get("dx", "Unknown")
                    top_prob = data["ddx"][0].get("prob", 0.0)

                    print(f"Actual: {top_diagnosis} ({top_prob:.3f})")

                    # Check correctness
                    correct = case["expected_top"].lower() in top_diagnosis.lower()
                    print(f"Result: {'PASS' if correct else 'FAIL'}")

                    results["original_problem_tests"][case["id"]] = {
                        "expected": case["expected_top"],
                        "actual": top_diagnosis,
                        "probability": top_prob,
                        "correct": correct,
                        "category": case["category"]
                    }

        except Exception as e:
            print(f"ERROR: {e}")
            results["original_problem_tests"][case["id"]] = {"error": str(e)}

    # Calculate acceptance criteria
    print("\n" + "=" * 40)
    print("ACCEPTANCE CRITERIA EVALUATION")
    print("=" * 40)

    # GERD improvement (target: 0% -> 80%)
    gerd_cases = [r for r in results["adversarial_tests"].values()
                  if isinstance(r, dict) and r.get("category") == "GERD" and "pass" in r]
    gerd_cases.extend([r for r in results["original_problem_tests"].values()
                      if isinstance(r, dict) and r.get("category") == "GERD" and "correct" in r])

    if gerd_cases:
        gerd_correct = sum(1 for case in gerd_cases if case.get("pass", False) or case.get("correct", False))
        gerd_accuracy = gerd_correct / len(gerd_cases)
        results["acceptance_criteria"]["gerd_improvement"] = gerd_accuracy >= 0.8
        print(f"GERD: {gerd_accuracy:.1%} accuracy (target: >=80%) - {'PASS' if gerd_accuracy >= 0.8 else 'FAIL'}")

    # PE improvement (target: 33% -> 66%)
    pe_cases = [r for r in results["adversarial_tests"].values()
                if isinstance(r, dict) and r.get("category") in ["PE", "PE negative"] and "pass" in r]
    pe_cases.extend([r for r in results["original_problem_tests"].values()
                    if isinstance(r, dict) and r.get("category") == "PE" and "correct" in r])

    if pe_cases:
        pe_correct = sum(1 for case in pe_cases if case.get("pass", False) or case.get("correct", False))
        pe_accuracy = pe_correct / len(pe_cases)
        results["acceptance_criteria"]["pe_improvement"] = pe_accuracy >= 0.66
        print(f"PE: {pe_accuracy:.1%} accuracy (target: >=66%) - {'PASS' if pe_accuracy >= 0.66 else 'FAIL'}")

    # Costochondritis improvement (target: 33% -> 66%)
    costo_cases = [r for r in results["adversarial_tests"].values()
                   if isinstance(r, dict) and r.get("category") == "Costochondritis" and "pass" in r]
    costo_cases.extend([r for r in results["original_problem_tests"].values()
                       if isinstance(r, dict) and r.get("category") == "Costochondritis" and "correct" in r])

    if costo_cases:
        costo_correct = sum(1 for case in costo_cases if case.get("pass", False) or case.get("correct", False))
        costo_accuracy = costo_correct / len(costo_cases)
        results["acceptance_criteria"]["costochondritis_improvement"] = costo_accuracy >= 0.66
        print(f"Costochondritis: {costo_accuracy:.1%} accuracy (target: >=66%) - {'PASS' if costo_accuracy >= 0.66 else 'FAIL'}")

    # Aortic Dissection improvement (target: 33% -> 66%)
    dissection_cases = [r for r in results["adversarial_tests"].values()
                        if isinstance(r, dict) and r.get("category") == "Aortic Dissection" and "pass" in r]

    if dissection_cases:
        dissection_correct = sum(1 for case in dissection_cases if case.get("pass", False))
        dissection_accuracy = dissection_correct / len(dissection_cases)
        results["acceptance_criteria"]["aortic_dissection_improvement"] = dissection_accuracy >= 0.66
        print(f"Aortic Dissection: {dissection_accuracy:.1%} accuracy (target: >=66%) - {'PASS' if dissection_accuracy >= 0.66 else 'FAIL'}")

    # Anti-bias working
    anti_bias_cases = [r for r in results["adversarial_tests"].values()
                       if isinstance(r, dict) and r.get("category") == "Anti-bias" and "pass" in r]

    if anti_bias_cases:
        anti_bias_correct = sum(1 for case in anti_bias_cases if case.get("pass", False))
        anti_bias_working = anti_bias_correct / len(anti_bias_cases) >= 0.5
        results["acceptance_criteria"]["anti_bias_working"] = anti_bias_working
        print(f"Anti-bias: {'PASS' if anti_bias_working else 'FAIL'}")

    # Overall assessment
    criteria_passed = sum(1 for passed in results["acceptance_criteria"].values() if passed)
    total_criteria = len(results["acceptance_criteria"])

    print(f"\nOVERALL: {criteria_passed}/{total_criteria} criteria passed")

    if criteria_passed >= 4:
        print("ENHANCED SCORING: READY FOR CP-3")
    else:
        print("ENHANCED SCORING: NEEDS MORE WORK")

    return results


if __name__ == "__main__":
    print("Testing Enhanced Scoring System")
    print("=" * 50)

    # Test direct scoring first
    test_enhanced_scoring_direct()

    # Then test through API
    api_results = test_enhanced_scoring_api()

    # Save results
    with open("enhanced_scoring_test_results.json", "w") as f:
        json.dump(api_results, f, indent=2)

    print(f"\nDetailed results saved to: enhanced_scoring_test_results.json")