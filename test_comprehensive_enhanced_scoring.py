#!/usr/bin/env python3
"""
Comprehensive Test Suite for Enhanced Scoring System
Tests all adult chest pain diagnoses with specific validation cases
"""

import json
import requests
import time
from typing import List, Dict, Any

# Test cases for all adult chest pain diagnoses
COMPREHENSIVE_TEST_CASES = [
    # ACS/MI Cases
    {
        "id": "acs_typical",
        "text": "65 year old male with crushing substernal chest pain radiating to left arm and jaw. Exertional pattern with diaphoresis and nausea. Positive troponin.",
        "expected_top": "Acute Coronary Syndrome / MI",
        "category": "ACS",
        "expected_score": ">= 3.0"
    },
    {
        "id": "acs_risk_factors",
        "text": "70 year old diabetic smoker with chest pressure during exertion. Relief with rest. History of hyperlipidemia and family history of MI.",
        "expected_top": "Acute Coronary Syndrome / MI",
        "category": "ACS",
        "expected_score": ">= 2.0"
    },

    # Vasospastic Angina
    {
        "id": "vasospastic_typical",
        "text": "45 year old female with nocturnal chest pain at rest. Transient ST elevation during pain episode. Prompt response to nitroglycerin. History of migraine.",
        "expected_top": "Vasospastic (Prinzmetal) Angina",
        "category": "Vasospastic",
        "expected_score": ">= 2.0"
    },

    # Stimulant-Induced Ischemia
    {
        "id": "cocaine_ischemia",
        "text": "28 year old male with severe chest pain 2 hours after cocaine use. Severe hypertension and tachycardia. Anxiety and agitation. Young without traditional CAD risks.",
        "expected_top": "Cocaine/Amphetamine Ischemia",
        "category": "Stimulant",
        "expected_score": ">= 2.0"
    },

    # Enhanced Pericarditis
    {
        "id": "pericarditis_classic",
        "text": "30 year old male with sharp pleuritic chest pain worse when lying flat, better sitting forward. Recent viral illness. Pericardial friction rub on exam.",
        "expected_top": "Pericarditis/Myopericarditis",
        "category": "Pericarditis",
        "expected_score": ">= 2.0"
    },

    # Myocarditis
    {
        "id": "myocarditis_viral",
        "text": "25 year old athlete with chest pain after recent viral prodrome. Elevated troponin with non-ischemic ECG changes. Reduced EF on echo.",
        "expected_top": "Myocarditis",
        "category": "Myocarditis",
        "expected_score": ">= 2.0"
    },

    # Takotsubo
    {
        "id": "takotsubo_stress",
        "text": "58 year old post-menopausal woman with acute chest pain after emotional stress of family death. Modest troponin rise. Apical ballooning on echo.",
        "expected_top": "Takotsubo Cardiomyopathy",
        "category": "Takotsubo",
        "expected_score": ">= 2.0"
    },

    # Outflow Obstruction
    {
        "id": "aortic_stenosis",
        "text": "72 year old male with exertional chest pain and presyncope. Harsh systolic murmur at RUSB radiating to carotids. LVH on ECG.",
        "expected_top": "Aortic Stenosis / HOCM",
        "category": "Outflow",
        "expected_score": ">= 2.0"
    },

    # Pneumothorax
    {
        "id": "pneumothorax_spontaneous",
        "text": "22 year old tall thin male with acute unilateral pleuritic chest pain and dyspnea. Decreased breath sounds on right side with hyperresonance.",
        "expected_top": "Pneumothorax",
        "category": "Pneumothorax",
        "expected_score": ">= 2.0"
    },

    # Pneumonia
    {
        "id": "pneumonia_typical",
        "text": "45 year old with fever, productive cough, and pleuritic chest pain. Focal crackles on right lower lobe. Focal infiltrate on chest X-ray.",
        "expected_top": "Pneumonia",
        "category": "Pneumonia",
        "expected_score": ">= 2.0"
    },

    # Enhanced Anxiety
    {
        "id": "panic_attack",
        "text": "28 year old female with sudden chest tightness, palpitations, paresthesias, and fear of dying. Normal ECG and troponin. Improves with reassurance.",
        "expected_top": "Anxiety/Panic",
        "category": "Anxiety",
        "expected_score": ">= 2.0"
    },

    # Anti-bias test cases
    {
        "id": "weak_evidence_preference",
        "text": "Young athlete with reproducible chest wall tenderness after workout. No exertional component. Normal ECG and troponin.",
        "expected_behavior": "MSK diagnosis should outrank ACS despite ACS bias",
        "category": "Anti-bias"
    },

    {
        "id": "specific_vs_generic",
        "text": "Middle-aged man with burning chest pain after spicy meal, worse lying down, complete relief with antacids. No exertional pattern.",
        "expected_behavior": "GERD should outrank ACS based on specific features",
        "category": "Anti-bias"
    }
]


def test_comprehensive_enhanced_scoring_direct():
    """Test the enhanced scoring system directly for all diagnoses"""

    print("=== Comprehensive Enhanced Scoring Direct Tests ===")
    print()

    from src.knowledge.enhanced_scoring import ENHANCED_SCORER

    results = {
        "direct_tests": {},
        "category_performance": {},
        "overall_stats": {}
    }

    total_tests = 0
    correct_tests = 0

    for case in COMPREHENSIVE_TEST_CASES:
        print(f"Testing: {case['id']}")
        print(f"Category: {case['category']}")
        print(f"Text: {case['text']}")

        if 'expected_top' in case:
            print(f"Expected: {case['expected_top']}")

        print()

        audits = ENHANCED_SCORER.score_all_diagnoses(case['text'])

        # Show top 3 diagnoses
        print("Top 3 Diagnoses:")
        for i, audit in enumerate(audits[:3], 1):
            print(f"  {i}. {audit.diagnosis}: {audit.total_score:.2f}")
            print(f"     Features: {[f.feature_id + f'({f.strength.value})' for f in audit.features_matched]}")
            if audit.contradictions:
                print(f"     Contradictions: {[f.feature_id for f in audit.contradictions]}")
            print(f"     Rationale: {audit.final_rationale}")

        # Check if test passed
        test_passed = False
        if 'expected_top' in case:
            actual_top = audits[0].diagnosis if audits else "None"
            test_passed = case['expected_top'].lower() in actual_top.lower()
            total_tests += 1
            if test_passed:
                correct_tests += 1

        print(f"Result: {'PASS' if test_passed else 'FAIL'}")
        print("-" * 80)
        print()

        # Store results
        results["direct_tests"][case["id"]] = {
            "passed": test_passed,
            "actual_top": audits[0].diagnosis if audits else "None",
            "actual_score": audits[0].total_score if audits else 0.0,
            "expected": case.get('expected_top', 'N/A'),
            "category": case["category"]
        }

    # Calculate category performance
    category_stats = {}
    for test_id, result in results["direct_tests"].items():
        category = result["category"]
        if category not in category_stats:
            category_stats[category] = {"correct": 0, "total": 0}

        category_stats[category]["total"] += 1
        if result["passed"]:
            category_stats[category]["correct"] += 1

    print("=== CATEGORY PERFORMANCE ===")
    for category, stats in category_stats.items():
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"{category}: {accuracy:.1%} ({stats['correct']}/{stats['total']})")

    # Overall performance
    overall_accuracy = correct_tests / total_tests if total_tests > 0 else 0
    print(f"\nOVERALL ACCURACY: {overall_accuracy:.1%} ({correct_tests}/{total_tests})")

    results["category_performance"] = category_stats
    results["overall_stats"] = {
        "accuracy": overall_accuracy,
        "correct": correct_tests,
        "total": total_tests
    }

    return results


def test_comprehensive_enhanced_scoring_api(api_url: str = "http://localhost:8001"):
    """Test the enhanced scoring through the CP-2 API"""

    print("=== Comprehensive Enhanced Scoring API Tests ===")
    print()

    results = {
        "api_tests": {},
        "category_performance": {},
        "overall_stats": {}
    }

    total_tests = 0
    correct_tests = 0

    for case in COMPREHENSIVE_TEST_CASES:
        print(f"Testing API: {case['id']}")
        if 'expected_top' in case:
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

                    # Check if correct
                    test_passed = False
                    if 'expected_top' in case:
                        test_passed = case['expected_top'].lower() in top_diagnosis.lower()
                        total_tests += 1
                        if test_passed:
                            correct_tests += 1

                    print(f"Result: {'PASS' if test_passed else 'FAIL'}")

                    # Store results
                    results["api_tests"][case["id"]] = {
                        "passed": test_passed,
                        "actual_top": top_diagnosis,
                        "actual_prob": top_prob,
                        "expected": case.get('expected_top', 'N/A'),
                        "category": case["category"]
                    }

                else:
                    print("ERROR: No diagnoses returned")
                    results["api_tests"][case["id"]] = {"error": "No diagnoses"}

            else:
                print(f"ERROR: API returned {response.status_code}")
                results["api_tests"][case["id"]] = {"error": f"API error {response.status_code}"}

        except Exception as e:
            print(f"ERROR: {e}")
            results["api_tests"][case["id"]] = {"error": str(e)}

        print()

    # Calculate category performance for API tests
    category_stats = {}
    for test_id, result in results["api_tests"].items():
        if "error" not in result:
            category = result["category"]
            if category not in category_stats:
                category_stats[category] = {"correct": 0, "total": 0}

            category_stats[category]["total"] += 1
            if result["passed"]:
                category_stats[category]["correct"] += 1

    print("=== API CATEGORY PERFORMANCE ===")
    for category, stats in category_stats.items():
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"{category}: {accuracy:.1%} ({stats['correct']}/{stats['total']})")

    # Overall API performance
    overall_accuracy = correct_tests / total_tests if total_tests > 0 else 0
    print(f"\nOVERALL API ACCURACY: {overall_accuracy:.1%} ({correct_tests}/{total_tests})")

    results["category_performance"] = category_stats
    results["overall_stats"] = {
        "accuracy": overall_accuracy,
        "correct": correct_tests,
        "total": total_tests
    }

    return results


if __name__ == "__main__":
    print("Comprehensive Enhanced Scoring System Tests")
    print("=" * 60)

    # Test direct scoring first
    direct_results = test_comprehensive_enhanced_scoring_direct()

    # Test through API
    api_results = test_comprehensive_enhanced_scoring_api()

    # Save results
    with open("comprehensive_enhanced_scoring_results.json", "w") as f:
        json.dump({
            "direct_results": direct_results,
            "api_results": api_results
        }, f, indent=2)

    print(f"\nDetailed results saved to: comprehensive_enhanced_scoring_results.json")

    # Final summary
    print(f"\n{'='*60}")
    print(f"FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Direct Testing: {direct_results['overall_stats']['accuracy']:.1%}")
    print(f"API Testing: {api_results['overall_stats']['accuracy']:.1%}")

    if direct_results['overall_stats']['accuracy'] >= 0.8:
        print("✓ Enhanced scoring system meets acceptance criteria")
    else:
        print("✗ Enhanced scoring system needs improvement")