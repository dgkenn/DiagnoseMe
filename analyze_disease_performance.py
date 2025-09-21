#!/usr/bin/env python3
"""
Comprehensive Disease Performance Analysis
Identifies which diseases the system struggles with most and why
"""

import json
import requests
import time
from typing import List, Dict, Any
from collections import defaultdict

# Comprehensive test cases for all major chest pain diseases
DISEASE_TEST_CASES = [
    # ACS/MI - High risk conditions
    {
        "disease": "ACS/MI",
        "test_cases": [
            {
                "id": "acs_typical",
                "text": "65 year old male with crushing substernal chest pain radiating to left arm and jaw. Pain started 2 hours ago during exercise. Associated with diaphoresis and nausea. History of diabetes, hypertension, and smoking. HR 95, BP 140/85.",
                "expected_confidence": "high"
            },
            {
                "id": "acs_atypical_elderly",
                "text": "78 year old female diabetic with vague chest discomfort and mild shortness of breath. No classic chest pain. Started 30 minutes ago. History of CAD and prior MI.",
                "expected_confidence": "moderate"
            },
            {
                "id": "acs_young_female",
                "text": "35 year old female with sharp stabbing chest pain, mild diaphoresis. On oral contraceptives, smoker. Pain worse with movement.",
                "expected_confidence": "low"
            }
        ]
    },

    # GERD - Common mimicker
    {
        "disease": "GERD",
        "test_cases": [
            {
                "id": "gerd_typical",
                "text": "45 year old female with burning epigastric and retrosternal pain after eating spicy meal. Pain worse when lying flat, improved with antacids. History of occasional heartburn. No radiation.",
                "expected_confidence": "high"
            },
            {
                "id": "gerd_atypical",
                "text": "55 year old male with chest tightness after large meal. Relief with sitting upright. Previous episodes similar. Takes Prilosec occasionally.",
                "expected_confidence": "moderate"
            },
            {
                "id": "gerd_without_triggers",
                "text": "40 year old woman with burning chest pain, no clear food triggers. Occurs mostly at night. Some relief with water.",
                "expected_confidence": "low"
            }
        ]
    },

    # Anxiety/Panic - Frequently over-diagnosed
    {
        "disease": "Anxiety",
        "test_cases": [
            {
                "id": "anxiety_typical",
                "text": "25 year old female with sudden onset sharp chest pain associated with palpitations, sweating, and feeling of impending doom. Pain is atypical and hard to describe. History of anxiety disorder.",
                "expected_confidence": "high"
            },
            {
                "id": "anxiety_without_psych_history",
                "text": "30 year old male with chest tightness during stressful work situation. Palpitations and trembling. No prior anxiety history.",
                "expected_confidence": "moderate"
            },
            {
                "id": "anxiety_somatic_focus",
                "text": "22 year old college student with chest pain during exams. Describes as 'heavy feeling'. No other symptoms.",
                "expected_confidence": "low"
            }
        ]
    },

    # Pericarditis - Position-dependent
    {
        "disease": "Pericarditis",
        "test_cases": [
            {
                "id": "pericarditis_typical",
                "text": "28 year old male with sharp precordial chest pain that is worse with deep breathing and lying flat. Pain relieved when leaning forward. Recent viral illness. Pericardial friction rub heard on exam.",
                "expected_confidence": "high"
            },
            {
                "id": "pericarditis_without_rub",
                "text": "35 year old female with sharp chest pain, positional, worse with inspiration. Recent upper respiratory infection. No friction rub heard.",
                "expected_confidence": "moderate"
            },
            {
                "id": "pericarditis_chronic",
                "text": "45 year old male with intermittent sharp chest pain over 3 months. Sometimes positional. No clear triggers.",
                "expected_confidence": "low"
            }
        ]
    },

    # Pulmonary Embolism - Life-threatening
    {
        "disease": "PE",
        "test_cases": [
            {
                "id": "pe_typical",
                "text": "55 year old female with sudden onset pleuritic chest pain and dyspnea. Recent long flight from Europe. Mild hemoptysis. HR 110, RR 24, O2 sat 92% on room air.",
                "expected_confidence": "high"
            },
            {
                "id": "pe_postop",
                "text": "65 year old male 5 days post knee replacement surgery with gradual onset chest discomfort and mild shortness of breath. No hemoptysis.",
                "expected_confidence": "moderate"
            },
            {
                "id": "pe_subtle",
                "text": "70 year old female with vague chest discomfort and mild dyspnea on exertion. Recent immobilization for back pain.",
                "expected_confidence": "low"
            }
        ]
    },

    # Costochondritis/MSK - Very common
    {
        "disease": "Costochondritis",
        "test_cases": [
            {
                "id": "costochondritis_typical",
                "text": "30 year old male with sharp chest wall pain that is reproducible with palpation. Pain worse with movement and deep breathing. Tender over costochondral junctions. No other symptoms.",
                "expected_confidence": "high"
            },
            {
                "id": "costochondritis_after_activity",
                "text": "25 year old female with chest wall pain after heavy lifting at gym yesterday. Tender to touch. Pain with arm movements.",
                "expected_confidence": "moderate"
            },
            {
                "id": "costochondritis_chronic",
                "text": "40 year old male with intermittent chest wall discomfort over several weeks. Sometimes tender. No clear trigger.",
                "expected_confidence": "low"
            }
        ]
    },

    # Aortic Dissection - Critical diagnosis
    {
        "disease": "Aortic Dissection",
        "test_cases": [
            {
                "id": "dissection_typical",
                "text": "72 year old male with sudden onset tearing chest pain radiating to back. Blood pressure 180/100 in right arm, 140/80 in left arm. History of hypertension. Pain is 10/10 severity.",
                "expected_confidence": "high"
            },
            {
                "id": "dissection_atypical",
                "text": "65 year old female with severe chest and back pain. Hypertensive. No clear BP differential documented. Pain came on over 30 minutes.",
                "expected_confidence": "moderate"
            },
            {
                "id": "dissection_subtle",
                "text": "60 year old male with chest and abdominal pain. History of hypertension. Pain is severe but character unclear.",
                "expected_confidence": "low"
            }
        ]
    }
]


def analyze_disease_performance(api_url: str = "http://localhost:8001") -> Dict[str, Any]:
    """Comprehensive analysis of disease-specific performance"""

    print("=== Comprehensive Disease Performance Analysis ===")
    print()

    results = {
        "disease_performance": {},
        "overall_stats": {},
        "problem_patterns": [],
        "confidence_issues": [],
        "feature_detection_issues": []
    }

    overall_correct = 0
    overall_total = 0

    for disease_group in DISEASE_TEST_CASES:
        disease = disease_group["disease"]
        test_cases = disease_group["test_cases"]

        print(f"\n{'='*60}")
        print(f"TESTING: {disease}")
        print(f"{'='*60}")

        disease_results = {
            "correct": 0,
            "total": len(test_cases),
            "accuracy": 0.0,
            "confidence_issues": [],
            "feature_issues": [],
            "case_details": []
        }

        for test_case in test_cases:
            print(f"\nCase: {test_case['id']}")
            print(f"Expected confidence: {test_case['expected_confidence']}")

            try:
                # Test CP-2 endpoint
                response = requests.post(
                    f"{api_url}/cp2/ddx",
                    json={"text": test_case["text"]},
                    timeout=30
                )

                if response.status_code == 200:
                    data = response.json()

                    # Extract top diagnosis
                    top_diagnosis = "Unknown"
                    top_confidence = 0.0
                    if data.get("ddx") and len(data["ddx"]) > 0:
                        top_diagnosis = data["ddx"][0].get("dx", "Unknown")
                        top_confidence = data["ddx"][0].get("prob", 0.0)

                    # Check if correct
                    disease_terms = {
                        "ACS/MI": ["acute coronary", "mi", "myocardial"],
                        "GERD": ["gerd", "esophagitis", "reflux"],
                        "Anxiety": ["anxiety", "panic"],
                        "Pericarditis": ["pericarditis", "myopericarditis"],
                        "PE": ["pulmonary embolism", "pe"],
                        "Costochondritis": ["costochondritis", "msk", "musculoskeletal"],
                        "Aortic Dissection": ["aortic dissection", "dissection"]
                    }

                    correct = False
                    if disease in disease_terms:
                        for term in disease_terms[disease]:
                            if term.lower() in top_diagnosis.lower():
                                correct = True
                                break

                    # Extract confidence analysis
                    confidence_analysis = data.get("confidence_analysis", [])
                    overall_confidence = 0.0
                    feature_matches = 0
                    if confidence_analysis:
                        overall_confidence = confidence_analysis[0].get("overall_confidence", 0.0)
                        feature_matches = len(confidence_analysis[0].get("feature_matches", []))

                    # Extract parsing quality
                    parsing_quality = data.get("parsing_quality", {})
                    quality_score = parsing_quality.get("quality_score", 0.0)
                    parsed_elements = parsing_quality.get("parsed_elements", [])

                    print(f"  Predicted: {top_diagnosis}")
                    print(f"  Probability: {top_confidence:.3f}")
                    print(f"  Overall confidence: {overall_confidence:.3f}")
                    print(f"  Feature matches: {feature_matches}")
                    print(f"  Parsing quality: {quality_score:.1%}")
                    print(f"  Result: {'CORRECT' if correct else 'INCORRECT'}")

                    # Analyze confidence appropriateness
                    expected_conf = test_case["expected_confidence"]
                    confidence_appropriate = True
                    confidence_issue = None

                    if expected_conf == "high" and overall_confidence < 0.6:
                        confidence_appropriate = False
                        confidence_issue = f"Expected high confidence, got {overall_confidence:.2f}"
                    elif expected_conf == "moderate" and (overall_confidence < 0.3 or overall_confidence > 0.8):
                        confidence_appropriate = False
                        confidence_issue = f"Expected moderate confidence, got {overall_confidence:.2f}"
                    elif expected_conf == "low" and overall_confidence > 0.5:
                        confidence_appropriate = False
                        confidence_issue = f"Expected low confidence, got {overall_confidence:.2f}"

                    if not confidence_appropriate:
                        print(f"  WARNING Confidence issue: {confidence_issue}")
                        disease_results["confidence_issues"].append(confidence_issue)

                    # Check for feature detection issues
                    if feature_matches < 3 and expected_conf in ["high", "moderate"]:
                        feature_issue = f"Low feature detection: only {feature_matches} features found"
                        print(f"  WARNING Feature issue: {feature_issue}")
                        disease_results["feature_issues"].append(feature_issue)

                    # Store case details
                    case_result = {
                        "case_id": test_case["id"],
                        "correct": correct,
                        "top_diagnosis": top_diagnosis,
                        "probability": top_confidence,
                        "confidence": overall_confidence,
                        "feature_matches": feature_matches,
                        "parsing_quality": quality_score,
                        "confidence_appropriate": confidence_appropriate,
                        "confidence_issue": confidence_issue
                    }
                    disease_results["case_details"].append(case_result)

                    if correct:
                        disease_results["correct"] += 1
                        overall_correct += 1

                    overall_total += 1

                else:
                    print(f"  ERROR API Error: {response.status_code}")

            except Exception as e:
                print(f"  ERROR Error: {e}")

        # Calculate disease accuracy
        disease_results["accuracy"] = disease_results["correct"] / disease_results["total"]
        results["disease_performance"][disease] = disease_results

        print(f"\n{disease} Summary:")
        print(f"  Accuracy: {disease_results['accuracy']:.1%} ({disease_results['correct']}/{disease_results['total']})")
        print(f"  Confidence issues: {len(disease_results['confidence_issues'])}")
        print(f"  Feature issues: {len(disease_results['feature_issues'])}")

    # Overall analysis
    overall_accuracy = overall_correct / overall_total if overall_total > 0 else 0
    results["overall_stats"] = {
        "accuracy": overall_accuracy,
        "correct": overall_correct,
        "total": overall_total
    }

    print(f"\n{'='*60}")
    print(f"OVERALL PERFORMANCE SUMMARY")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {overall_accuracy:.1%} ({overall_correct}/{overall_total})")

    # Identify problem diseases
    problem_diseases = []
    for disease, perf in results["disease_performance"].items():
        if perf["accuracy"] < 0.67:  # Less than 2/3 correct
            problem_diseases.append({
                "disease": disease,
                "accuracy": perf["accuracy"],
                "issues": len(perf["confidence_issues"]) + len(perf["feature_issues"])
            })

    problem_diseases.sort(key=lambda x: x["accuracy"])

    print(f"\nMOST PROBLEMATIC DISEASES:")
    for i, prob in enumerate(problem_diseases[:5], 1):
        print(f"{i}. {prob['disease']}: {prob['accuracy']:.1%} accuracy, {prob['issues']} issues")

    # Identify common patterns
    print(f"\nCOMMON FAILURE PATTERNS:")
    confidence_issues = []
    feature_issues = []

    for disease, perf in results["disease_performance"].items():
        confidence_issues.extend(perf["confidence_issues"])
        feature_issues.extend(perf["feature_issues"])

    print(f"- Confidence calibration issues: {len(confidence_issues)}")
    print(f"- Feature detection issues: {len(feature_issues)}")

    results["problem_patterns"] = problem_diseases
    results["confidence_issues"] = confidence_issues
    results["feature_detection_issues"] = feature_issues

    return results


if __name__ == "__main__":
    # Run comprehensive disease analysis
    analysis_results = analyze_disease_performance()

    # Save detailed results
    with open("disease_performance_analysis.json", "w") as f:
        json.dump(analysis_results, f, indent=2, default=str)

    print(f"\nDetailed analysis saved to: disease_performance_analysis.json")

    # Summary recommendations
    print(f"\n{'='*60}")
    print(f"IMPROVEMENT RECOMMENDATIONS")
    print(f"{'='*60}")

    problem_diseases = analysis_results["problem_patterns"]
    if problem_diseases:
        worst_disease = problem_diseases[0]
        print(f"1. Priority fix: {worst_disease['disease']} ({worst_disease['accuracy']:.1%} accuracy)")

        # Disease-specific recommendations
        disease_fixes = {
            "GERD": "Improve antacid relief and heartburn history detection",
            "Anxiety": "Reduce over-diagnosis bias, improve discriminators",
            "Costochondritis": "Better MSK pain pattern recognition",
            "Pericarditis": "Enhance positional factor detection",
            "PE": "Improve risk factor and clinical probability scoring",
            "Aortic Dissection": "Enhance blood pressure differential detection"
        }

        for disease in [p["disease"] for p in problem_diseases[:3]]:
            if disease in disease_fixes:
                print(f"   - {disease}: {disease_fixes[disease]}")

    conf_issues = len(analysis_results["confidence_issues"])
    feat_issues = len(analysis_results["feature_detection_issues"])

    if conf_issues > feat_issues:
        print(f"2. Priority: Fix confidence calibration ({conf_issues} issues)")
    else:
        print(f"2. Priority: Fix feature detection ({feat_issues} issues)")

    print(f"3. Increase test sample size for statistical confidence")