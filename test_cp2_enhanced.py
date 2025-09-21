#!/usr/bin/env python3
"""
CP-2 Enhanced DDX Endpoint Testing
Tests the CP-2 endpoint with enhanced knowledge base fallback system
"""

import json
import requests
import time
from typing import List, Dict, Any

# CP-2 specific test cases focusing on feature-based reasoning and red-flag detection
CP2_TEST_CASES = [
    {
        "id": "acs_high_risk",
        "text": "65 year old male with crushing substernal chest pain radiating to left arm and jaw. Pain started 2 hours ago during exercise. Associated with diaphoresis and nausea. History of diabetes, hypertension, and smoking. HR 95, BP 140/85.",
        "expected": "Acute Coronary Syndrome / MI",
        "expected_red_flag": "high",
        "key_features": ["crushing pain", "radiation", "exertional", "diaphoresis", "cardiac risk factors"]
    },
    {
        "id": "aortic_dissection_critical",
        "text": "72 year old male with sudden onset tearing chest pain radiating to back. Blood pressure 180/100 in right arm, 140/80 in left arm. History of hypertension. Pain is 10/10 severity.",
        "expected": "Aortic Dissection",
        "expected_red_flag": "critical",
        "key_features": ["tearing pain", "back radiation", "BP differential", "sudden onset"]
    },
    {
        "id": "pe_moderate_risk",
        "text": "55 year old female with sudden onset pleuritic chest pain and dyspnea. Recent long flight from Europe. Mild hemoptysis. HR 110, RR 24, O2 sat 92% on room air.",
        "expected": "Pulmonary Embolism",
        "expected_red_flag": "moderate",
        "key_features": ["pleuritic pain", "dyspnea", "travel history", "hemoptysis", "hypoxia"]
    },
    {
        "id": "gerd_low_risk",
        "text": "45 year old female with burning epigastric and retrosternal pain after eating spicy meal. Pain worse when lying flat, improved with antacids. History of occasional heartburn. No radiation. Normal vital signs.",
        "expected": "GERD/Esophagitis",
        "expected_red_flag": "low",
        "key_features": ["burning pain", "postprandial", "antacid relief", "positional"]
    },
    {
        "id": "pericarditis_moderate",
        "text": "28 year old male with sharp precordial chest pain that is worse with deep breathing and lying flat. Pain relieved when leaning forward. Recent viral illness. Pericardial friction rub heard on exam.",
        "expected": "Pericarditis/Myopericarditis",
        "expected_red_flag": "low",
        "key_features": ["sharp pain", "pleuritic", "positional", "friction rub"]
    },
    {
        "id": "anxiety_typical",
        "text": "25 year old female with sudden onset sharp chest pain associated with palpitations, sweating, and feeling of impending doom. Pain is atypical and hard to describe. History of anxiety disorder.",
        "expected": "Anxiety/Panic",
        "expected_red_flag": "low",
        "key_features": ["atypical pain", "palpitations", "anxiety history", "feeling of doom"]
    }
]


def test_cp2_endpoint(api_url: str = "http://localhost:8001") -> Dict[str, Any]:
    """Test the CP-2 enhanced endpoint comprehensively"""

    print("Testing CP-2 Enhanced DDX Endpoint")
    print("=" * 50)

    results = {
        "endpoint_tests": {},
        "knowledge_base_tests": {},
        "red_flag_tests": {},
        "confidence_tests": {},
        "feature_extraction_tests": {},
        "summary": {}
    }

    # Test 1: Basic CP-2 endpoint functionality
    print("\n1. Testing Basic CP-2 Endpoint")
    print("-" * 30)

    basic_test = {
        "text": "45 year old male with chest pain"
    }

    try:
        response = requests.post(f"{api_url}/cp2/ddx", json=basic_test, timeout=30)
        if response.status_code == 200:
            print("+ CP-2 endpoint accessible and responding")
            results["endpoint_tests"]["basic_access"] = True

            # Check response structure
            data = response.json()
            required_fields = ["ddx", "confidence_analysis", "red_flag_alerts", "parsing_quality", "system_version"]

            for field in required_fields:
                if field in data:
                    print(f"+ Required field '{field}' present")
                else:
                    print(f"- Missing required field '{field}'")

            # Check system version
            if data.get("system_version") == "CP-2.0":
                print("+ Correct CP-2.0 system version")
                results["endpoint_tests"]["correct_version"] = True
            else:
                print(f"- Incorrect system version: {data.get('system_version')}")
                results["endpoint_tests"]["correct_version"] = False

        else:
            print(f"- CP-2 endpoint error: {response.status_code}")
            results["endpoint_tests"]["basic_access"] = False
            return results

    except Exception as e:
        print(f"- Connection error: {e}")
        results["endpoint_tests"]["basic_access"] = False
        return results

    # Test 2: Knowledge base fallback functionality
    print("\n2. Testing Knowledge Base Fallback")
    print("-" * 30)

    test_case_results = []

    for test_case in CP2_TEST_CASES:
        print(f"\nTesting case: {test_case['id']}")

        try:
            response = requests.post(
                f"{api_url}/cp2/ddx",
                json={"text": test_case["text"]},
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()

                # Extract diagnoses
                diagnoses = data.get("ddx", [])
                if not diagnoses:
                    print("  FAIL: No diagnoses returned")
                    continue

                top_diagnosis = diagnoses[0].get("dx", "Unknown")
                confidence = diagnoses[0].get("prob", 0.0)

                # Check if correct diagnosis
                correct = test_case["expected"].lower() in top_diagnosis.lower() or \
                         top_diagnosis.lower() in test_case["expected"].lower()

                print(f"  Expected: {test_case['expected']}")
                print(f"  Predicted: {top_diagnosis}")
                print(f"  Confidence: {confidence:.2f}")
                print(f"  Correct: {'PASS' if correct else 'FAIL'}")

                # Test red flag assessment
                red_flags = data.get("red_flag_alerts", {})
                red_flag_level = red_flags.get("max_alert_level", "none")

                print(f"  Red flag level: {red_flag_level}")

                # Test confidence analysis
                confidence_analysis = data.get("confidence_analysis", [])
                if confidence_analysis:
                    overall_confidence = confidence_analysis[0].get("overall_confidence", 0.0)
                    feature_matches = confidence_analysis[0].get("feature_matches", [])
                    print(f"  Feature matches found: {len(feature_matches)}")
                    print(f"  Overall confidence: {overall_confidence:.2f}")

                # Test parsing quality
                parsing_quality = data.get("parsing_quality", {})
                quality_score = parsing_quality.get("quality_score", 0.0)
                parsed_elements = parsing_quality.get("parsed_elements", [])

                print(f"  Parsing quality: {quality_score:.1%}")
                print(f"  Parsed elements: {len(parsed_elements)}")

                test_case_results.append({
                    "case_id": test_case["id"],
                    "correct": correct,
                    "confidence": confidence,
                    "red_flag_level": red_flag_level,
                    "feature_matches": len(feature_matches) if confidence_analysis else 0,
                    "parsing_quality": quality_score,
                    "parsed_elements": len(parsed_elements)
                })

            else:
                print(f"  FAIL: Request failed with status {response.status_code}")

        except Exception as e:
            print(f"  FAIL: Error testing case: {e}")

    results["knowledge_base_tests"]["cases"] = test_case_results

    # Test 3: Red flag calibration
    print("\n3. Testing Red Flag Calibration")
    print("-" * 30)

    critical_case = {
        "text": "70 year old male with sudden onset tearing chest pain radiating to back, pulse deficit in left arm, and systolic blood pressure difference of 40mmHg between arms. Patient appears in severe distress."
    }

    try:
        response = requests.post(f"{api_url}/cp2/ddx", json=critical_case, timeout=30)

        if response.status_code == 200:
            data = response.json()
            red_flags = data.get("red_flag_alerts", {})

            max_alert_level = red_flags.get("max_alert_level", "none")
            immediate_threats = red_flags.get("immediate_threats", [])
            safety_advice = red_flags.get("safety_advice", [])

            print(f"Max alert level: {max_alert_level}")
            print(f"Immediate threats: {len(immediate_threats)}")
            print(f"Safety advice items: {len(safety_advice)}")

            if max_alert_level in ["high", "critical"]:
                print("+ Appropriate high-level red flag for aortic dissection")
                results["red_flag_tests"]["critical_detection"] = True
            else:
                print("- Failed to detect critical red flag")
                results["red_flag_tests"]["critical_detection"] = False

        else:
            print(f"- Red flag test failed: {response.status_code}")
            results["red_flag_tests"]["critical_detection"] = False

    except Exception as e:
        print(f"- Error testing red flags: {e}")
        results["red_flag_tests"]["critical_detection"] = False

    # Test 4: Feature-based confidence scoring
    print("\n4. Testing Feature-Based Confidence Scoring")
    print("-" * 30)

    high_confidence_case = {
        "text": "65 year old diabetic male with typical crushing substernal chest pain radiating to left arm, diaphoresis, nausea, and ST elevation on ECG. Troponin elevated at 15 ng/mL."
    }

    try:
        response = requests.post(f"{api_url}/cp2/ddx", json=high_confidence_case, timeout=30)

        if response.status_code == 200:
            data = response.json()
            confidence_analysis = data.get("confidence_analysis", [])

            if confidence_analysis:
                analysis = confidence_analysis[0]
                overall_confidence = analysis.get("overall_confidence", 0.0)
                evidence_quality = analysis.get("evidence_quality", 0.0)
                feature_matches = analysis.get("feature_matches", [])
                reasoning = analysis.get("reasoning", [])

                print(f"Overall confidence: {overall_confidence:.2f}")
                print(f"Evidence quality: {evidence_quality:.2f}")
                print(f"Feature matches: {len(feature_matches)}")
                print(f"Reasoning points: {len(reasoning)}")

                if overall_confidence >= 0.7:
                    print("+ High confidence appropriately assigned")
                    results["confidence_tests"]["high_confidence"] = True
                else:
                    print("- Low confidence for high-quality evidence")
                    results["confidence_tests"]["high_confidence"] = False

                # Check feature-based reasoning
                if len(feature_matches) >= 3:
                    print("+ Adequate feature matching")
                    results["confidence_tests"]["feature_matching"] = True
                else:
                    print("- Insufficient feature matching")
                    results["confidence_tests"]["feature_matching"] = False

            else:
                print("- No confidence analysis returned")
                results["confidence_tests"]["high_confidence"] = False
                results["confidence_tests"]["feature_matching"] = False

        else:
            print(f"- Confidence test failed: {response.status_code}")

    except Exception as e:
        print(f"- Error testing confidence: {e}")

    # Calculate summary statistics
    print("\n" + "=" * 50)
    print("CP-2 TEST SUMMARY")
    print("=" * 50)

    if test_case_results:
        correct_diagnoses = sum(1 for case in test_case_results if case["correct"])
        total_cases = len(test_case_results)
        diagnostic_accuracy = correct_diagnoses / total_cases

        avg_confidence = sum(case["confidence"] for case in test_case_results) / total_cases
        avg_feature_matches = sum(case["feature_matches"] for case in test_case_results) / total_cases
        avg_parsing_quality = sum(case["parsing_quality"] for case in test_case_results) / total_cases

        print(f"Diagnostic Accuracy: {diagnostic_accuracy:.1%} ({correct_diagnoses}/{total_cases})")
        print(f"Average Confidence: {avg_confidence:.2f}")
        print(f"Average Feature Matches: {avg_feature_matches:.1f}")
        print(f"Average Parsing Quality: {avg_parsing_quality:.1%}")

        # Test results summary
        tests_passed = 0
        tests_total = 0

        for category, tests in results.items():
            if isinstance(tests, dict) and category != "summary":
                for test_name, passed in tests.items():
                    if isinstance(passed, bool):
                        tests_total += 1
                        if passed:
                            tests_passed += 1

        print(f"Unit Tests Passed: {tests_passed}/{tests_total}")

        # Overall assessment
        if diagnostic_accuracy >= 0.8 and tests_passed >= tests_total * 0.8:
            print("\nOVERALL ASSESSMENT: EXCELLENT")
            print("CP-2 endpoint is working excellently with enhanced features")
        elif diagnostic_accuracy >= 0.6 and tests_passed >= tests_total * 0.6:
            print("\nOVERALL ASSESSMENT: GOOD")
            print("CP-2 endpoint is functional with good performance")
        else:
            print("\nOVERALL ASSESSMENT: NEEDS IMPROVEMENT")
            print("CP-2 endpoint needs enhancement")

        results["summary"] = {
            "diagnostic_accuracy": diagnostic_accuracy,
            "average_confidence": avg_confidence,
            "average_feature_matches": avg_feature_matches,
            "average_parsing_quality": avg_parsing_quality,
            "tests_passed": tests_passed,
            "tests_total": tests_total,
            "overall_score": (diagnostic_accuracy + (tests_passed/tests_total)) / 2
        }

    return results


if __name__ == "__main__":
    # Run CP-2 comprehensive test
    test_results = test_cp2_endpoint()

    # Save results
    with open("cp2_test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)

    print(f"\nDetailed results saved to: cp2_test_results.json")
    if "summary" in test_results:
        print(f"Overall Score: {test_results['summary']['overall_score']:.2f}/1.00")