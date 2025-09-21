#!/usr/bin/env python3
"""
Comprehensive Test for New Auditable Endpoint
Tests all components: comprehensive parser, auditable output, and evaluation
"""

import json
import requests
import time
from typing import List, Dict, Any

# Test cases covering major chest pain conditions
TEST_CASES = [
    {
        "id": "acs_typical",
        "text": "65 year old male with crushing substernal chest pain radiating to left arm and jaw. Pain started 2 hours ago during exercise. Associated with diaphoresis and nausea. History of diabetes, hypertension, and smoking. HR 95, BP 140/85.",
        "expected": "Acute Coronary Syndrome / MI",
        "key_features": ["crushing pain", "radiation", "exertional", "diaphoresis", "cardiac risk factors"]
    },
    {
        "id": "gerd_typical",
        "text": "45 year old female with burning epigastric and retrosternal pain after eating spicy meal. Pain worse when lying flat, improved with antacids. History of occasional heartburn. No radiation. Normal vital signs.",
        "expected": "GERD/Esophagitis",
        "key_features": ["burning pain", "postprandial", "antacid relief", "positional"]
    },
    {
        "id": "pericarditis_typical",
        "text": "28 year old male with sharp precordial chest pain that is worse with deep breathing and lying flat. Pain relieved when leaning forward. Recent viral illness. Pericardial friction rub heard on exam.",
        "expected": "Pericarditis/Myopericarditis",
        "key_features": ["sharp pain", "pleuritic", "positional", "friction rub"]
    },
    {
        "id": "anxiety_typical",
        "text": "25 year old female with sudden onset sharp chest pain associated with palpitations, sweating, and feeling of impending doom. Pain is atypical and hard to describe. History of anxiety disorder.",
        "expected": "Anxiety/Panic",
        "key_features": ["atypical pain", "palpitations", "anxiety history", "feeling of doom"]
    },
    {
        "id": "pe_typical",
        "text": "55 year old female with sudden onset pleuritic chest pain and dyspnea. Recent long flight from Europe. Mild hemoptysis. HR 110, RR 24, O2 sat 92% on room air.",
        "expected": "Pulmonary Embolism",
        "key_features": ["pleuritic pain", "dyspnea", "travel history", "hemoptysis", "hypoxia"]
    },
    {
        "id": "costochondritis_typical",
        "text": "30 year old male with sharp chest wall pain that is reproducible with palpation. Pain worse with movement and deep breathing. Tender over costochondral junctions. No other symptoms.",
        "expected": "Costochondritis/MSK chest wall pain",
        "key_features": ["reproducible pain", "tender to palpation", "movement related"]
    }
]


def test_auditable_endpoint(api_url: str = "http://localhost:8001") -> Dict[str, Any]:
    """Test the auditable endpoint comprehensively"""

    print("Testing Auditable Endpoint - Comprehensive Clinical Feature Parser")
    print("=" * 80)

    results = {
        "endpoint_tests": {},
        "feature_extraction_tests": {},
        "schema_validation_tests": {},
        "learning_tests": {},
        "summary": {}
    }

    # Test 1: Basic endpoint functionality
    print("\n1. Testing Basic Endpoint Functionality")
    print("-" * 40)

    basic_test = {
        "text": "45 year old male with chest pain",
        "request_id": "test_basic"
    }

    try:
        response = requests.post(f"{api_url}/auditable/ddx", json=basic_test, timeout=30)
        if response.status_code == 200:
            print("+ Endpoint accessible and responding")
            results["endpoint_tests"]["basic_access"] = True
        else:
            print(f"- Endpoint error: {response.status_code}")
            results["endpoint_tests"]["basic_access"] = False
            return results
    except Exception as e:
        print(f"- Connection error: {e}")
        results["endpoint_tests"]["basic_access"] = False
        return results

    # Test 2: Schema validation
    print("\n2. Testing Response Schema Validation")
    print("-" * 40)

    try:
        response_data = response.json()

        # Check required top-level fields
        required_fields = [
            "request_meta", "parsed_summary", "ddx", "confidence_summary",
            "red_flags", "retrieval_debug", "system_reasoning"
        ]

        schema_valid = True
        for field in required_fields:
            if field in response_data:
                print(f"+ Required field '{field}' present")
            else:
                print(f"- Missing required field '{field}'")
                schema_valid = False

        results["schema_validation_tests"]["required_fields"] = schema_valid

        # Check parsed_summary structure
        if "parsed_summary" in response_data:
            parsed_summary = response_data["parsed_summary"]
            summary_fields = ["chief_complaint", "demographics", "symptoms", "physical_exam"]

            for field in summary_fields:
                if field in parsed_summary:
                    print(f"+ Parsed summary field '{field}' present")
                else:
                    print(f"- Missing parsed summary field '{field}'")

    except Exception as e:
        print(f"✗ Schema validation error: {e}")
        results["schema_validation_tests"]["required_fields"] = False

    # Test 3: Comprehensive feature extraction
    print("\n3. Testing Comprehensive Feature Extraction")
    print("-" * 40)

    feature_test_results = []

    for test_case in TEST_CASES:
        print(f"\nTesting case: {test_case['id']}")

        try:
            response = requests.post(
                f"{api_url}/auditable/ddx",
                json={"text": test_case["text"], "request_id": test_case["id"]},
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()

                # Extract features found
                parsed_summary = data.get("parsed_summary", {})
                symptoms = parsed_summary.get("symptoms", [])
                physical_exam = parsed_summary.get("physical_exam", [])

                features_found = [f["feature"] for f in symptoms + physical_exam]
                total_features = len(features_found)

                # Check if key features were captured
                key_features_found = []
                for key_feature in test_case["key_features"]:
                    found = any(key_feature.lower() in feature.lower() for feature in features_found)
                    if found:
                        key_features_found.append(key_feature)

                feature_coverage = len(key_features_found) / len(test_case["key_features"])

                print(f"  Total features extracted: {total_features}")
                print(f"  Key features found: {len(key_features_found)}/{len(test_case['key_features'])}")
                print(f"  Feature coverage: {feature_coverage:.1%}")

                # Check top diagnosis
                top_diagnosis = "Unknown"
                if data.get("ddx", {}).get("diagnoses"):
                    top_diagnosis = data["ddx"]["diagnoses"][0]["diagnosis"]

                correct = test_case["expected"].lower() in top_diagnosis.lower() or \
                         top_diagnosis.lower() in test_case["expected"].lower()

                print(f"  Expected: {test_case['expected']}")
                print(f"  Predicted: {top_diagnosis}")
                print(f"  Correct: {'PASS' if correct else 'FAIL'}")

                feature_test_results.append({
                    "case_id": test_case["id"],
                    "total_features": total_features,
                    "feature_coverage": feature_coverage,
                    "correct_diagnosis": correct,
                    "missing_discriminators": len(parsed_summary.get("missing_discriminators", []))
                })

            else:
                print(f"  FAIL Request failed: {response.status_code}")

        except Exception as e:
            print(f"  FAIL Error testing case: {e}")

    results["feature_extraction_tests"]["cases"] = feature_test_results

    # Test 4: Auditable output quality
    print("\n4. Testing Auditable Output Quality")
    print("-" * 40)

    complex_case = {
        "text": "72 year old male with sudden onset tearing chest pain radiating to back. Blood pressure 180/100 in right arm, 140/80 in left arm. History of hypertension. Pain is 10/10 severity.",
        "request_id": "complex_aortic_dissection"
    }

    try:
        response = requests.post(f"{api_url}/auditable/ddx", json=complex_case, timeout=30)

        if response.status_code == 200:
            data = response.json()

            # Check red flag detection
            red_flags = data.get("red_flags", {})
            red_flag_level = red_flags.get("level", "none")

            print(f"Red flag level: {red_flag_level}")

            if red_flag_level in ["high", "critical"]:
                print("✓ Appropriate red flag detection for aortic dissection")
                results["learning_tests"]["red_flag_detection"] = True
            else:
                print("✗ Missed red flag for aortic dissection")
                results["learning_tests"]["red_flag_detection"] = False

            # Check confidence calibration
            confidence = data.get("confidence_summary", {}).get("overall_confidence", "unknown")
            print(f"Overall confidence: {confidence}")

            # Check system reasoning
            reasoning = data.get("system_reasoning", {})
            decision_path = reasoning.get("decision_path", [])

            print(f"Decision path steps: {len(decision_path)}")
            if len(decision_path) >= 3:
                print("✓ Adequate reasoning transparency")
                results["learning_tests"]["reasoning_transparency"] = True
            else:
                print("✗ Insufficient reasoning detail")
                results["learning_tests"]["reasoning_transparency"] = False

        else:
            print(f"✗ Complex case test failed: {response.status_code}")

    except Exception as e:
        print(f"✗ Error testing complex case: {e}")

    # Test 5: Prompt template endpoint
    print("\n5. Testing Prompt Template Endpoint")
    print("-" * 40)

    try:
        response = requests.get(f"{api_url}/auditable/prompt-template", timeout=10)

        if response.status_code == 200:
            template_data = response.json()

            if "system_prompt" in template_data and "user_prompt_template" in template_data:
                print("✓ Prompt template endpoint working")
                print(f"  System prompt length: {len(template_data['system_prompt'])} chars")

                # Check if system prompt contains required instructions
                system_prompt = template_data["system_prompt"]
                required_elements = ["JSON", "auditable", "reasoning", "confidence"]

                elements_found = sum(1 for elem in required_elements if elem.lower() in system_prompt.lower())
                print(f"  Required elements found: {elements_found}/{len(required_elements)}")

                results["endpoint_tests"]["prompt_template"] = True
            else:
                print("✗ Incomplete prompt template response")
                results["endpoint_tests"]["prompt_template"] = False
        else:
            print(f"✗ Prompt template endpoint failed: {response.status_code}")
            results["endpoint_tests"]["prompt_template"] = False

    except Exception as e:
        print(f"✗ Error testing prompt template: {e}")
        results["endpoint_tests"]["prompt_template"] = False

    # Summary
    print("\n" + "=" * 80)
    print("COMPREHENSIVE TEST SUMMARY")
    print("=" * 80)

    # Calculate overall scores
    correct_diagnoses = sum(1 for case in feature_test_results if case["correct_diagnosis"])
    total_cases = len(feature_test_results)
    diagnostic_accuracy = correct_diagnoses / total_cases if total_cases > 0 else 0

    avg_feature_coverage = sum(case["feature_coverage"] for case in feature_test_results) / total_cases if total_cases > 0 else 0
    avg_features_per_case = sum(case["total_features"] for case in feature_test_results) / total_cases if total_cases > 0 else 0

    print(f"Diagnostic Accuracy: {diagnostic_accuracy:.1%} ({correct_diagnoses}/{total_cases})")
    print(f"Average Feature Coverage: {avg_feature_coverage:.1%}")
    print(f"Average Features per Case: {avg_features_per_case:.1f}")

    # Test results summary
    tests_passed = 0
    tests_total = 0

    for category, tests in results.items():
        if isinstance(tests, dict):
            for test_name, passed in tests.items():
                if isinstance(passed, bool):
                    tests_total += 1
                    if passed:
                        tests_passed += 1

    print(f"Unit Tests Passed: {tests_passed}/{tests_total}")

    # Overall assessment
    if diagnostic_accuracy >= 0.7 and avg_feature_coverage >= 0.6 and tests_passed >= tests_total * 0.8:
        print("\n🎯 OVERALL ASSESSMENT: EXCELLENT")
        print("   Auditable endpoint is working well with comprehensive feature extraction")
    elif diagnostic_accuracy >= 0.5 and avg_feature_coverage >= 0.4:
        print("\n✓ OVERALL ASSESSMENT: GOOD")
        print("   Auditable endpoint is functional with room for improvement")
    else:
        print("\n⚠️  OVERALL ASSESSMENT: NEEDS IMPROVEMENT")
        print("   Auditable endpoint needs significant enhancement")

    results["summary"] = {
        "diagnostic_accuracy": diagnostic_accuracy,
        "feature_coverage": avg_feature_coverage,
        "features_per_case": avg_features_per_case,
        "tests_passed": tests_passed,
        "tests_total": tests_total,
        "overall_score": (diagnostic_accuracy + avg_feature_coverage + (tests_passed/tests_total)) / 3
    }

    return results


if __name__ == "__main__":
    # Run comprehensive test
    test_results = test_auditable_endpoint()

    # Save results
    with open("auditable_endpoint_test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)

    print(f"\nDetailed results saved to: auditable_endpoint_test_results.json")
    print(f"Overall Score: {test_results['summary']['overall_score']:.2f}/1.00")
