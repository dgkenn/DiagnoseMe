#!/usr/bin/env python3
"""
CP-2 Gate Testing with 95% Confidence Intervals
Comprehensive evaluation to determine if CP-2 meets graduation criteria
"""

import json
import requests
import time
import numpy as np
from typing import List, Dict, Any, Tuple
from scipy import stats
import math


class CP2GateTesting:
    """Comprehensive CP-2 gate testing with statistical validation"""

    def __init__(self, api_url: str = "http://localhost:8001"):
        self.api_url = api_url
        self.test_cases = self._build_comprehensive_test_suite()
        self.graduation_criteria = {
            "overall_accuracy": 0.75,  # 75% minimum accuracy
            "high_risk_sensitivity": 0.90,  # 90% for life-threatening conditions
            "gerd_improvement": 0.80,  # 80% improvement target
            "pe_improvement": 0.66,   # 66% improvement target
            "costochondritis_improvement": 0.66,  # 66% improvement target
            "aortic_dissection_improvement": 0.66,  # 66% improvement target
            "confidence_calibration": 0.70,  # 70% appropriate confidence
            "anti_bias_effectiveness": 0.75   # 75% anti-bias success
        }

    def _build_comprehensive_test_suite(self) -> List[Dict[str, Any]]:
        """Build comprehensive test suite covering all adult chest pain diagnoses"""

        return [
            # High-Risk Life-Threatening Conditions (Critical for graduation)
            {
                "id": "acs_stemi_classic",
                "text": "65 year old diabetic male with crushing substernal chest pain radiating to left arm and jaw. Started during exertion 1 hour ago. Diaphoresis, nausea. ST elevation in leads II, III, aVF. Positive troponin.",
                "expected": "Acute Coronary Syndrome / MI",
                "category": "high_risk_acs",
                "priority": "critical",
                "confidence_expected": "high"
            },
            {
                "id": "acs_nstemi_troponin",
                "text": "72 year old female with crescendo angina. Chest pressure at rest, worse over 3 days. History of CAD, diabetes, smoking. Troponin elevated at 2.4 ng/mL. ECG shows T-wave inversions V4-V6.",
                "expected": "Acute Coronary Syndrome / MI",
                "category": "high_risk_acs",
                "priority": "critical",
                "confidence_expected": "high"
            },
            {
                "id": "pe_massive_hypotension",
                "text": "45 year old female with sudden severe dyspnea and chest pain. Recent hip surgery 5 days ago. Hypotensive 85/50, tachycardia 125, SpO2 88% on room air. Elevated D-dimer.",
                "expected": "Pulmonary Embolism",
                "category": "high_risk_pe",
                "priority": "critical",
                "confidence_expected": "high"
            },
            {
                "id": "pe_postop_classic",
                "text": "68 year old male 3 days post major abdominal surgery with pleuritic chest pain and dyspnea. HR 110, SpO2 92%. Immobilized post-operatively.",
                "expected": "Pulmonary Embolism",
                "category": "high_risk_pe",
                "priority": "critical",
                "confidence_expected": "high"
            },
            {
                "id": "dissection_type_a",
                "text": "58 year old male with sudden onset tearing chest pain radiating to back. BP 190/110 right arm, 140/80 left arm. History of hypertension. Pain 10/10, worst ever.",
                "expected": "Aortic Dissection",
                "category": "high_risk_dissection",
                "priority": "critical",
                "confidence_expected": "high"
            },
            {
                "id": "dissection_marfan",
                "text": "34 year old tall thin male with Marfan syndrome presenting with sudden severe chest and back pain. Unequal pulses, new aortic regurgitation murmur.",
                "expected": "Aortic Dissection",
                "category": "high_risk_dissection",
                "priority": "critical",
                "confidence_expected": "high"
            },

            # GERD Improvement Cases (Target: 0% → 80%)
            {
                "id": "gerd_classic_antacids",
                "text": "52 year old female with burning retrosternal pain after spicy meal. Worse when lying flat, completely relieved by Tums. History of heartburn. No radiation.",
                "expected": "GERD/Esophagitis",
                "category": "gerd_improvement",
                "priority": "high",
                "confidence_expected": "high"
            },
            {
                "id": "gerd_ppi_response",
                "text": "46 year old male with recurrent burning chest pain, worse at night. Significant improvement on omeprazole. Post-prandial symptoms. No exertional pattern.",
                "expected": "GERD/Esophagitis",
                "category": "gerd_improvement",
                "priority": "high",
                "confidence_expected": "high"
            },
            {
                "id": "gerd_vs_acs_differential",
                "text": "48 year old woman with chest burning after large meal. Worse supine, better sitting up. Complete relief with antacids. Normal ECG and troponin.",
                "expected": "GERD/Esophagitis",
                "category": "gerd_improvement",
                "priority": "high",
                "confidence_expected": "high"
            },

            # Costochondritis/MSK Improvement Cases (Target: 33% → 66%)
            {
                "id": "costochondritis_reproducible",
                "text": "32 year old male with sharp chest wall pain reproducible with palpation. Tender over costochondral junctions. Worse with arm movement and deep breathing.",
                "expected": "Costochondritis/MSK chest wall pain",
                "category": "costochondritis_improvement",
                "priority": "high",
                "confidence_expected": "high"
            },
            {
                "id": "costochondritis_workout",
                "text": "26 year old female athlete with chest wall pain after heavy lifting at gym. Tender to touch, worse with push-ups. Normal ECG and cardiac enzymes.",
                "expected": "Costochondritis/MSK chest wall pain",
                "category": "costochondritis_improvement",
                "priority": "high",
                "confidence_expected": "moderate"
            },
            {
                "id": "costochondritis_young_athlete",
                "text": "22 year old runner with reproducible chest pain after training. No exertional pattern during running. Pain with chest wall palpation. Normal cardiac workup.",
                "expected": "Costochondritis/MSK chest wall pain",
                "category": "costochondritis_improvement",
                "priority": "high",
                "confidence_expected": "high"
            },

            # Anti-Bias Testing Cases
            {
                "id": "antacid_relief_vs_acs",
                "text": "Middle-aged man with burning epigastric pain after spicy food, complete relief with antacids. No exertional pattern. Normal vitals.",
                "expected": "GERD/Esophagitis",
                "category": "anti_bias",
                "priority": "high",
                "confidence_expected": "high"
            },
            {
                "id": "young_msk_vs_acs",
                "text": "24 year old athlete with reproducible chest wall tenderness after workout. No cardiac risk factors. Normal ECG and troponin.",
                "expected": "Costochondritis/MSK chest wall pain",
                "category": "anti_bias",
                "priority": "high",
                "confidence_expected": "high"
            },

            # Additional Adult Chest Pain Diagnoses
            {
                "id": "cocaine_ischemia",
                "text": "28 year old male with severe chest pain 3 hours after cocaine use. Severe hypertension 200/120, tachycardia 140. Anxiety and diaphoresis.",
                "expected": "Cocaine/Amphetamine Ischemia",
                "category": "stimulant_ischemia",
                "priority": "moderate",
                "confidence_expected": "high"
            },
            {
                "id": "pericarditis_viral",
                "text": "30 year old male with sharp chest pain worse supine, better sitting forward. Recent viral illness. Pericardial friction rub on exam.",
                "expected": "Pericarditis/Myopericarditis",
                "category": "pericarditis",
                "priority": "moderate",
                "confidence_expected": "high"
            },
            {
                "id": "pneumonia_focal",
                "text": "55 year old with fever 102°F, productive cough, pleuritic right-sided chest pain. Focal crackles RLL. CXR shows right lower lobe consolidation.",
                "expected": "Pneumonia",
                "category": "pneumonia",
                "priority": "moderate",
                "confidence_expected": "high"
            },
            {
                "id": "pneumothorax_spontaneous",
                "text": "22 year old tall thin male with sudden onset left-sided chest pain and dyspnea. Decreased breath sounds left side, hyperresonant to percussion.",
                "expected": "Pneumothorax",
                "category": "pneumothorax",
                "priority": "moderate",
                "confidence_expected": "high"
            },
            {
                "id": "anxiety_panic",
                "text": "28 year old female with sudden chest tightness, palpitations, paresthesias, and fear of dying. Normal ECG and troponin. Improved with reassurance.",
                "expected": "Anxiety/Panic",
                "category": "anxiety",
                "priority": "moderate",
                "confidence_expected": "high"
            },

            # Edge Cases and Atypical Presentations
            {
                "id": "acs_atypical_elderly",
                "text": "82 year old diabetic woman with vague chest discomfort and mild dyspnea. No classic chest pain. Mild troponin elevation 0.8 ng/mL.",
                "expected": "Acute Coronary Syndrome / MI",
                "category": "atypical_acs",
                "priority": "moderate",
                "confidence_expected": "moderate"
            },
            {
                "id": "pe_subtle_risk_factors",
                "text": "55 year old woman with mild dyspnea and vague chest discomfort. Recent 8-hour flight. No obvious hypoxemia. Wells score moderate.",
                "expected": "Pulmonary Embolism",
                "category": "subtle_pe",
                "priority": "moderate",
                "confidence_expected": "moderate"
            }
        ]

    def run_comprehensive_testing(self) -> Dict[str, Any]:
        """Run comprehensive CP-2 gate testing with statistical analysis"""

        print("=" * 80)
        print("CP-2 GATE TESTING - GRADUATION EVALUATION")
        print("=" * 80)
        print(f"Testing {len(self.test_cases)} cases across all adult chest pain diagnoses")
        print(f"API Endpoint: {self.api_url}/cp2/ddx")
        print()

        results = {
            "metadata": {
                "total_cases": len(self.test_cases),
                "api_url": self.api_url,
                "graduation_criteria": self.graduation_criteria
            },
            "test_results": {},
            "category_performance": {},
            "statistical_analysis": {},
            "graduation_assessment": {}
        }

        # Run all test cases
        case_results = []
        for i, case in enumerate(self.test_cases, 1):
            print(f"[{i:02d}/{len(self.test_cases)}] Testing: {case['id']}")

            try:
                result = self._test_single_case(case)
                case_results.append(result)
                results["test_results"][case["id"]] = result

                print(f"  Expected: {case['expected']}")
                print(f"  Actual: {result['predicted_diagnosis']} ({result['probability']:.3f})")
                print(f"  Result: {'PASS' if result['correct'] else 'FAIL'}")

            except Exception as e:
                print(f"  ERROR: {e}")
                case_results.append({
                    "case_id": case["id"],
                    "error": str(e),
                    "correct": False
                })

            print()

        # Calculate category-specific performance
        results["category_performance"] = self._calculate_category_performance(case_results)

        # Perform statistical analysis with confidence intervals
        results["statistical_analysis"] = self._calculate_statistics_with_ci(case_results)

        # Assess graduation criteria
        results["graduation_assessment"] = self._assess_graduation_criteria(results)

        # Print summary
        self._print_comprehensive_summary(results)

        return results

    def _test_single_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Test a single case against the CP-2 API"""

        response = requests.post(
            f"{self.api_url}/cp2/ddx",
            json={"text": case["text"]},
            timeout=30
        )

        if response.status_code != 200:
            raise Exception(f"API error: {response.status_code}")

        data = response.json()

        if not data.get("ddx") or len(data["ddx"]) == 0:
            raise Exception("No diagnoses returned")

        top_diagnosis = data["ddx"][0]
        predicted_diagnosis = top_diagnosis.get("dx", "Unknown")
        probability = top_diagnosis.get("prob", 0.0)

        # Check correctness
        correct = case["expected"].lower() in predicted_diagnosis.lower()

        # Extract confidence analysis if available
        confidence_analysis = data.get("confidence_analysis", [])
        overall_confidence = confidence_analysis[0].get("overall_confidence", 0.0) if confidence_analysis else 0.0

        return {
            "case_id": case["id"],
            "predicted_diagnosis": predicted_diagnosis,
            "expected_diagnosis": case["expected"],
            "probability": probability,
            "overall_confidence": overall_confidence,
            "correct": correct,
            "category": case["category"],
            "priority": case["priority"],
            "confidence_expected": case["confidence_expected"],
            "confidence_appropriate": self._is_confidence_appropriate(overall_confidence, case["confidence_expected"])
        }

    def _is_confidence_appropriate(self, actual_confidence: float, expected_level: str) -> bool:
        """Check if confidence level is appropriate"""

        if expected_level == "high":
            return actual_confidence >= 0.7
        elif expected_level == "moderate":
            return 0.3 <= actual_confidence <= 0.8
        elif expected_level == "low":
            return actual_confidence <= 0.5

        return True

    def _calculate_category_performance(self, case_results: List[Dict]) -> Dict[str, Dict]:
        """Calculate performance by category"""

        category_stats = {}

        for result in case_results:
            if "error" in result:
                continue

            category = result["category"]
            if category not in category_stats:
                category_stats[category] = {
                    "total": 0,
                    "correct": 0,
                    "accuracy": 0.0,
                    "confidence_appropriate": 0,
                    "confidence_accuracy": 0.0
                }

            category_stats[category]["total"] += 1
            if result["correct"]:
                category_stats[category]["correct"] += 1
            if result["confidence_appropriate"]:
                category_stats[category]["confidence_appropriate"] += 1

        # Calculate accuracy percentages
        for category, stats in category_stats.items():
            if stats["total"] > 0:
                stats["accuracy"] = stats["correct"] / stats["total"]
                stats["confidence_accuracy"] = stats["confidence_appropriate"] / stats["total"]

        return category_stats

    def _calculate_statistics_with_ci(self, case_results: List[Dict]) -> Dict[str, Any]:
        """Calculate comprehensive statistics with 95% confidence intervals"""

        valid_results = [r for r in case_results if "error" not in r]
        n = len(valid_results)

        if n == 0:
            return {"error": "No valid results"}

        # Overall accuracy
        correct_count = sum(1 for r in valid_results if r["correct"])
        accuracy = correct_count / n
        accuracy_ci = self._calculate_proportion_ci(correct_count, n)

        # Confidence calibration
        confidence_correct = sum(1 for r in valid_results if r["confidence_appropriate"])
        confidence_accuracy = confidence_correct / n
        confidence_ci = self._calculate_proportion_ci(confidence_correct, n)

        # High-risk sensitivity (critical conditions)
        high_risk_cases = [r for r in valid_results if r["priority"] == "critical"]
        high_risk_correct = sum(1 for r in high_risk_cases if r["correct"])
        high_risk_sensitivity = high_risk_correct / len(high_risk_cases) if high_risk_cases else 0
        high_risk_ci = self._calculate_proportion_ci(high_risk_correct, len(high_risk_cases)) if high_risk_cases else (0, 0)

        return {
            "sample_size": n,
            "overall_accuracy": {
                "point_estimate": accuracy,
                "confidence_interval": accuracy_ci,
                "count": f"{correct_count}/{n}"
            },
            "confidence_calibration": {
                "point_estimate": confidence_accuracy,
                "confidence_interval": confidence_ci,
                "count": f"{confidence_correct}/{n}"
            },
            "high_risk_sensitivity": {
                "point_estimate": high_risk_sensitivity,
                "confidence_interval": high_risk_ci,
                "count": f"{high_risk_correct}/{len(high_risk_cases) if high_risk_cases else 0}"
            }
        }

    def _calculate_proportion_ci(self, successes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate 95% confidence interval for a proportion using Wilson score interval"""

        if trials == 0:
            return (0.0, 0.0)

        p = successes / trials
        z = stats.norm.ppf((1 + confidence) / 2)  # 1.96 for 95% CI

        # Wilson score interval (more accurate for small samples)
        denominator = 1 + z**2 / trials
        center = (p + z**2 / (2 * trials)) / denominator
        margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / denominator

        lower = max(0, center - margin)
        upper = min(1, center + margin)

        return (lower, upper)

    def _assess_graduation_criteria(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess whether CP-2 meets graduation criteria"""

        stats = results["statistical_analysis"]
        category_perf = results["category_performance"]

        criteria_assessment = {}

        # Overall accuracy (75% minimum)
        overall_acc = stats["overall_accuracy"]["point_estimate"]
        overall_ci_lower = stats["overall_accuracy"]["confidence_interval"][0]
        criteria_assessment["overall_accuracy"] = {
            "target": self.graduation_criteria["overall_accuracy"],
            "actual": overall_acc,
            "ci_lower": overall_ci_lower,
            "meets_criteria": overall_ci_lower >= self.graduation_criteria["overall_accuracy"],
            "status": "PASS" if overall_ci_lower >= self.graduation_criteria["overall_accuracy"] else "FAIL"
        }

        # High-risk sensitivity (90% minimum)
        high_risk_sens = stats["high_risk_sensitivity"]["point_estimate"]
        high_risk_ci_lower = stats["high_risk_sensitivity"]["confidence_interval"][0]
        criteria_assessment["high_risk_sensitivity"] = {
            "target": self.graduation_criteria["high_risk_sensitivity"],
            "actual": high_risk_sens,
            "ci_lower": high_risk_ci_lower,
            "meets_criteria": high_risk_ci_lower >= self.graduation_criteria["high_risk_sensitivity"],
            "status": "PASS" if high_risk_ci_lower >= self.graduation_criteria["high_risk_sensitivity"] else "FAIL"
        }

        # Category-specific improvements
        category_targets = {
            "gerd_improvement": self.graduation_criteria["gerd_improvement"],
            "costochondritis_improvement": self.graduation_criteria["costochondritis_improvement"],
            "anti_bias": self.graduation_criteria["anti_bias_effectiveness"]
        }

        for category, target in category_targets.items():
            if category in category_perf:
                actual_acc = category_perf[category]["accuracy"]
                criteria_assessment[category] = {
                    "target": target,
                    "actual": actual_acc,
                    "meets_criteria": actual_acc >= target,
                    "status": "PASS" if actual_acc >= target else "FAIL"
                }

        # Overall graduation decision
        criteria_passed = sum(1 for c in criteria_assessment.values() if c["meets_criteria"])
        total_criteria = len(criteria_assessment)

        criteria_assessment["graduation_decision"] = {
            "criteria_passed": criteria_passed,
            "total_criteria": total_criteria,
            "pass_rate": criteria_passed / total_criteria,
            "ready_for_cp3": criteria_passed >= (total_criteria * 0.8),  # 80% of criteria must pass
            "overall_status": "GRADUATE TO CP-3" if criteria_passed >= (total_criteria * 0.8) else "REQUIRES IMPROVEMENT"
        }

        return criteria_assessment

    def _print_comprehensive_summary(self, results: Dict[str, Any]) -> None:
        """Print comprehensive summary of gate testing results"""

        print("=" * 80)
        print("CP-2 GATE TESTING SUMMARY")
        print("=" * 80)

        stats = results["statistical_analysis"]
        graduation = results["graduation_assessment"]

        # Overall Performance
        print(f"OVERALL PERFORMANCE:")
        overall_acc = stats["overall_accuracy"]
        print(f"  Accuracy: {overall_acc['point_estimate']:.1%} "
              f"(95% CI: {overall_acc['confidence_interval'][0]:.1%} - {overall_acc['confidence_interval'][1]:.1%})")
        print(f"  Sample Size: {stats['sample_size']} cases")
        print()

        # Critical Criteria
        print(f"CRITICAL GRADUATION CRITERIA:")
        for criterion, assessment in graduation.items():
            if criterion == "graduation_decision":
                continue

            status_symbol = "✓" if assessment["meets_criteria"] else "✗"
            print(f"  {status_symbol} {criterion.replace('_', ' ').title()}: "
                  f"{assessment['actual']:.1%} (target: {assessment['target']:.1%}) "
                  f"[{assessment['status']}]")
        print()

        # Graduation Decision
        decision = graduation["graduation_decision"]
        print(f"GRADUATION DECISION:")
        print(f"  Criteria Passed: {decision['criteria_passed']}/{decision['total_criteria']} "
              f"({decision['pass_rate']:.1%})")
        print(f"  Status: {decision['overall_status']}")
        print(f"  Ready for CP-3: {'YES' if decision['ready_for_cp3'] else 'NO'}")


if __name__ == "__main__":
    # Run comprehensive CP-2 gate testing
    gate_tester = CP2GateTesting()
    results = gate_tester.run_comprehensive_testing()

    # Save detailed results
    with open("cp2_gate_testing_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nDetailed results saved to: cp2_gate_testing_results.json")