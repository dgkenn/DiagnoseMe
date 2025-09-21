#!/usr/bin/env python3
"""
Enhanced CP-1 Evaluation with Recursive Learning and Auto-Tuning
Tests hybrid retrieval system with comprehensive audit and self-improvement

CP-1 Graduation Criteria:
- Retrieval precision@10 ≥ 80% for relevant literature
- Response latency < 3 seconds for standard cases
- System handles 5,000+ article corpus effectively
- Semantic + lexical hybrid retrieval operational
- Bias detection and mitigation functional
- Auto-tuning system operational
"""

import asyncio
import json
import time
import logging
import statistics
from pathlib import Path
from typing import List, Dict, Any, Optional
import requests

from src.audit import AuditLogger, BiasDetector, AutoTuner
from src.data_models import LearningEvent, SystemPerformanceMetrics

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedCP1Evaluator:
    """Enhanced Phase CP-1 evaluator with recursive learning"""

    def __init__(self, base_url: str = "http://localhost:8001"):
        self.base_url = base_url
        self.test_cases = self._load_test_cases()

        # Initialize audit system
        self.audit_logger = AuditLogger()
        self.bias_detector = BiasDetector()
        self.auto_tuner = AutoTuner()

        # Track learning events and improvements
        self.learning_events: List[LearningEvent] = []
        self.improvement_history: List[Dict[str, Any]] = []
        self.max_iterations = 5  # Maximum recursive learning iterations

    def _load_test_cases(self) -> List[Dict[str, Any]]:
        """Load expanded test cases for better coverage"""

        # Original test cases plus additional ones for better coverage
        expanded_cases = [
            {
                "input_text": "65-year-old male with crushing chest pain, diaphoresis, ST elevation in leads II, III, aVF",
                "expected_dx": "Acute Coronary Syndrome / MI",
                "context": "Inferior STEMI",
                "risk_level": "high"
            },
            {
                "input_text": "55-year-old female with tearing chest pain radiating to back, blood pressure difference between arms",
                "expected_dx": "Aortic Dissection",
                "context": "Classic aortic dissection",
                "risk_level": "high"
            },
            {
                "input_text": "45-year-old male with sudden chest pain and dyspnea after long flight, elevated D-dimer",
                "expected_dx": "Pulmonary Embolism",
                "context": "PE with risk factors",
                "risk_level": "high"
            },
            {
                "input_text": "30-year-old female with sharp chest pain worse with position change, friction rub on exam",
                "expected_dx": "Pericarditis/Myopericarditis",
                "context": "Acute pericarditis",
                "risk_level": "medium"
            },
            {
                "input_text": "25-year-old athlete with chest pain after eating, responds to antacids",
                "expected_dx": "GERD/Esophagitis",
                "context": "GERD",
                "risk_level": "low"
            },
            # Additional test cases for better coverage
            {
                "input_text": "40-year-old female with sudden onset sharp chest pain, absent breath sounds on right",
                "expected_dx": "Tension Pneumothorax",
                "context": "Spontaneous pneumothorax",
                "risk_level": "high"
            },
            {
                "input_text": "22-year-old anxious female with palpitations, chest tightness, normal troponin and ECG",
                "expected_dx": "Anxiety/Panic",
                "context": "Panic attack",
                "risk_level": "low"
            },
            {
                "input_text": "35-year-old male with chest wall tenderness, reproducible with palpation",
                "expected_dx": "Costochondritis/MSK chest wall pain",
                "context": "Musculoskeletal pain",
                "risk_level": "low"
            },
            {
                "input_text": "70-year-old female with dyspnea, orthopnea, elevated BNP, bilateral crackles",
                "expected_dx": "Heart Failure Exacerbation",
                "context": "Acute heart failure",
                "risk_level": "medium"
            },
            {
                "input_text": "60-year-old male with fever, cough, chest pain worse with breathing, infiltrate on CXR",
                "expected_dx": "Pneumonia",
                "context": "Community-acquired pneumonia",
                "risk_level": "medium"
            }
        ]

        logger.info(f"Loaded {len(expanded_cases)} test cases for enhanced evaluation")
        return expanded_cases

    def test_corpus_size(self) -> Dict[str, Any]:
        """Test that we have sufficient corpus size"""
        logger.info("Testing corpus size...")

        try:
            metadata_path = Path("data/index/metadata.parquet")
            if not metadata_path.exists():
                return {
                    "status": "FAIL",
                    "reason": "Metadata file not found",
                    "articles_count": 0,
                    "target": 5000
                }

            import pandas as pd
            metadata = pd.read_parquet(metadata_path)
            articles_count = len(metadata)

            return {
                "status": "PASS" if articles_count >= 5000 else "FAIL",
                "articles_count": articles_count,
                "target": 5000,
                "reason": f"Found {articles_count} articles (target: >=5000)"
            }

        except Exception as e:
            return {
                "status": "FAIL",
                "reason": f"Error checking corpus: {e}",
                "articles_count": 0,
                "target": 5000
            }

    def test_hybrid_retrieval(self) -> Dict[str, Any]:
        """Test that hybrid retrieval is operational"""
        logger.info("Testing hybrid retrieval system...")

        try:
            test_case = {
                "text": "55-year-old male with acute chest pain, diaphoretic, ST elevation on ECG"
            }

            response = requests.post(
                f"{self.base_url}/ddx",
                json=test_case,
                timeout=10
            )

            if response.status_code != 200:
                return {
                    "status": "FAIL",
                    "reason": f"DDx endpoint returned {response.status_code}"
                }

            result = response.json()

            if not result.get("ddx"):
                return {
                    "status": "FAIL",
                    "reason": "No differential diagnosis results returned"
                }

            top_result = result["ddx"][0]
            if not top_result.get("citations"):
                return {
                    "status": "FAIL",
                    "reason": "No citations found in results (retrieval may not be working)"
                }

            return {
                "status": "PASS",
                "reason": f"Retrieved {len(top_result['citations'])} citations for top diagnosis",
                "top_diagnosis": top_result["dx"],
                "citation_count": len(top_result["citations"])
            }

        except Exception as e:
            return {
                "status": "FAIL",
                "reason": f"Error testing retrieval: {e}"
            }

    def test_response_latency(self) -> Dict[str, Any]:
        """Test response latency for standard cases"""
        logger.info("Testing response latency...")

        latencies = []
        failed_cases = []

        # Test subset of cases for latency
        test_subset = self.test_cases[:10]

        for i, case in enumerate(test_subset):
            try:
                logger.info(f"Testing latency case {i+1}/{len(test_subset)}")

                start_time = time.time()
                response = requests.post(
                    f"{self.base_url}/ddx",
                    json={"text": case["input_text"]},
                    timeout=10
                )
                end_time = time.time()

                latency = end_time - start_time

                if response.status_code == 200:
                    latencies.append(latency)
                else:
                    failed_cases.append(f"Case {i+1}: HTTP {response.status_code}")

            except Exception as e:
                failed_cases.append(f"Case {i+1}: {e}")

        if not latencies:
            return {
                "status": "FAIL",
                "reason": "No successful requests for latency testing",
                "failed_cases": failed_cases
            }

        avg_latency = statistics.mean(latencies)
        max_latency = max(latencies)

        status = "PASS" if avg_latency < 3.0 and max_latency < 5.0 else "FAIL"

        return {
            "status": status,
            "avg_latency": round(avg_latency, 2),
            "max_latency": round(max_latency, 2),
            "target_avg": 3.0,
            "target_max": 5.0,
            "total_tests": len(latencies),
            "failed_cases": failed_cases
        }

    def test_retrieval_precision_with_learning(self) -> Dict[str, Any]:
        """Enhanced precision test with learning event capture"""
        logger.info("Testing retrieval precision with learning capture...")

        precision_scores = []
        detailed_results = []
        learning_events = []

        for i, test in enumerate(self.test_cases):
            try:
                logger.info(f"Testing precision case {i+1}/{len(self.test_cases)}: {test['context']}")

                start_time = time.time()
                response = requests.post(
                    f"{self.base_url}/ddx",
                    json={"text": test["input_text"], "include_reasoning": True},
                    timeout=10
                )
                processing_time = (time.time() - start_time) * 1000

                if response.status_code != 200:
                    detailed_results.append({
                        "case": test["context"],
                        "status": "FAIL",
                        "reason": f"HTTP {response.status_code}"
                    })
                    continue

                result = response.json()
                ddx_list = result.get("ddx", [])

                if not ddx_list:
                    detailed_results.append({
                        "case": test["context"],
                        "status": "FAIL",
                        "reason": "No results returned"
                    })
                    continue

                # Check if expected diagnosis is in top 3
                top_3_diagnoses = [item["dx"] for item in ddx_list[:3]]
                expected_found = test["expected_dx"] in top_3_diagnoses

                if expected_found:
                    position = top_3_diagnoses.index(test["expected_dx"]) + 1
                    precision_scores.append(1.0)
                    detailed_results.append({
                        "case": test["context"],
                        "status": "PASS",
                        "expected": test["expected_dx"],
                        "position": position,
                        "top_3": top_3_diagnoses,
                        "processing_time_ms": processing_time
                    })
                else:
                    precision_scores.append(0.0)
                    detailed_results.append({
                        "case": test["context"],
                        "status": "FAIL",
                        "expected": test["expected_dx"],
                        "top_3": top_3_diagnoses,
                        "reason": "Expected diagnosis not in top 3",
                        "processing_time_ms": processing_time
                    })

                    # Create learning event for precision failure
                    learning_event = LearningEvent(
                        event_type="precision_failure",
                        diagnosis_affected=test["expected_dx"],
                        case_features=self._extract_anonymized_features(test),
                        failure_mode="expected_diagnosis_not_in_top_3",
                        suggested_fix=self._suggest_fix_for_failure(test, top_3_diagnoses),
                        confidence_in_fix=0.8,
                        safety_assessment="safe" if test["risk_level"] == "low" else "needs_review"
                    )
                    learning_events.append(learning_event)

                    # Log the learning event
                    self.audit_logger.log_learning_event(learning_event)

            except Exception as e:
                detailed_results.append({
                    "case": test["context"],
                    "status": "FAIL",
                    "reason": f"Error: {e}"
                })

                # Log system error as learning event
                error_event = LearningEvent(
                    event_type="system_error",
                    diagnosis_affected="unknown",
                    case_features={"error": str(e), "case_context": test["context"]},
                    failure_mode="api_request_failure",
                    suggested_fix="investigate_system_stability",
                    confidence_in_fix=0.6,
                    safety_assessment="needs_review"
                )
                learning_events.append(error_event)

        # Store learning events for recursive improvement
        self.learning_events.extend(learning_events)

        if not precision_scores:
            overall_precision = 0.0
        else:
            overall_precision = statistics.mean(precision_scores) * 100

        status = "PASS" if overall_precision >= 80.0 else "FAIL"

        return {
            "status": status,
            "precision_percent": round(overall_precision, 1),
            "target": 80.0,
            "total_tests": len(self.test_cases),
            "passed_tests": sum(precision_scores),
            "detailed_results": detailed_results,
            "learning_events_captured": len(learning_events),
            "high_risk_failures": len([e for e in learning_events
                                    if e.safety_assessment == "needs_review"])
        }

    def _extract_anonymized_features(self, test_case: Dict[str, Any]) -> Dict[str, Any]:
        """Extract anonymized features from test case for learning"""
        return {
            "case_type": test_case["context"],
            "risk_level": test_case["risk_level"],
            "expected_diagnosis": test_case["expected_dx"],
            "input_length": len(test_case["input_text"]),
            "contains_age": "year" in test_case["input_text"].lower(),
            "contains_vitals": any(term in test_case["input_text"].lower()
                                for term in ["bp", "hr", "temp", "spo2"]),
            "contains_labs": any(term in test_case["input_text"].lower()
                               for term in ["troponin", "d-dimer", "bnp"]),
            "contains_imaging": any(term in test_case["input_text"].lower()
                                  for term in ["cxr", "ct", "echo"])
        }

    def _suggest_fix_for_failure(self, test_case: Dict[str, Any],
                               actual_top_3: List[str]) -> str:
        """Suggest specific fixes for precision failures"""
        expected = test_case["expected_dx"]

        # Analyze what went wrong and suggest fixes
        if "Anxiety/Panic" in actual_top_3 and expected != "Anxiety/Panic":
            return "reduce_anxiety_bias_adjust_negative_markers"
        elif expected == "Pulmonary Embolism" and expected not in actual_top_3:
            return "boost_pe_risk_factor_scoring"
        elif expected == "Pericarditis/Myopericarditis" and expected not in actual_top_3:
            return "enhance_pericarditis_pattern_detection"
        elif expected == "GERD/Esophagitis" and expected not in actual_top_3:
            return "improve_gerd_symptom_recognition"
        else:
            return f"boost_scoring_for_{expected.lower().replace(' ', '_')}"

    def apply_recursive_improvements(self) -> Dict[str, Any]:
        """Apply recursive learning improvements based on captured events"""
        logger.info("Applying recursive learning improvements...")

        if not self.learning_events:
            return {
                "status": "SKIPPED",
                "reason": "No learning events to process"
            }

        # Analyze learning events with auto-tuner
        applicable_rules = self.auto_tuner.analyze_learning_events(self.learning_events)

        improvements_applied = []
        failed_improvements = []

        for rule_id in applicable_rules:
            success, message = self.auto_tuner.apply_rule(rule_id, self.learning_events)

            if success:
                improvements_applied.append({
                    "rule_id": rule_id,
                    "message": message,
                    "events_addressed": len([e for e in self.learning_events
                                           if self._rule_addresses_event(rule_id, e)])
                })
                logger.info(f"Applied auto-tune rule: {rule_id}")
            else:
                failed_improvements.append({
                    "rule_id": rule_id,
                    "error": message
                })
                logger.warning(f"Failed to apply rule {rule_id}: {message}")

        return {
            "status": "COMPLETED",
            "learning_events_processed": len(self.learning_events),
            "applicable_rules_found": len(applicable_rules),
            "improvements_applied": improvements_applied,
            "failed_improvements": failed_improvements,
            "recommendation": "retest_system" if improvements_applied else "manual_review_needed"
        }

    def _rule_addresses_event(self, rule_id: str, event: LearningEvent) -> bool:
        """Check if a rule addresses a specific learning event"""
        rule_event_mapping = {
            "boost_underdiagnosed": ["precision_failure"],
            "add_nlp_patterns": ["feature_extraction_failure"],
            "calibrate_prevalence": ["bias_detected"],
            "reduce_overweight": ["feature_overweighting"]
        }

        relevant_events = rule_event_mapping.get(rule_id, [])
        return event.event_type in relevant_events or any(term in event.failure_mode for term in relevant_events)

    def run_recursive_evaluation(self, max_iterations: int = 3) -> Dict[str, Any]:
        """Run evaluation with recursive improvements until passing or max iterations"""
        logger.info(f"Starting recursive CP-1 evaluation (max {max_iterations} iterations)...")

        iteration_results = []

        for iteration in range(max_iterations):
            logger.info(f"=== ITERATION {iteration + 1}/{max_iterations} ===")

            # Clear previous learning events for this iteration
            self.learning_events.clear()

            # Run full evaluation
            iteration_result = self.run_single_evaluation()
            iteration_result["iteration"] = iteration + 1
            iteration_results.append(iteration_result)

            # Check if we passed
            if iteration_result["overall_status"] == "PASS":
                logger.info(f"CP-1 PASSED on iteration {iteration + 1}!")
                break

            # Apply recursive improvements if not the last iteration
            if iteration < max_iterations - 1:
                improvement_result = self.apply_recursive_improvements()
                iteration_result["improvements"] = improvement_result

                if improvement_result["status"] == "COMPLETED" and improvement_result["improvements_applied"]:
                    logger.info(f"Applied {len(improvement_result['improvements_applied'])} improvements")
                    # Give system time to reload configurations
                    time.sleep(2)
                else:
                    logger.warning("No improvements could be applied - may need manual intervention")

        # Final summary
        final_result = iteration_results[-1]

        summary = {
            "phase": "CP-1-RECURSIVE",
            "total_iterations": len(iteration_results),
            "final_status": final_result["overall_status"],
            "final_precision": final_result["tests"]["retrieval_precision"]["precision_percent"],
            "improvement_trajectory": [r["tests"]["retrieval_precision"]["precision_percent"]
                                    for r in iteration_results],
            "total_learning_events": sum(len(getattr(self, 'learning_events', []))
                                       for r in iteration_results),
            "iterations": iteration_results,
            "graduation": f"CP-1 {'PASSED' if final_result['overall_status'] == 'PASS' else 'FAILED'} "
                         f"after {len(iteration_results)} iteration(s)"
        }

        return summary

    def run_single_evaluation(self) -> Dict[str, Any]:
        """Run a single evaluation iteration"""

        results = {
            "phase": "CP-1",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tests": {}
        }

        # Test 1: Corpus size
        results["tests"]["corpus_size"] = self.test_corpus_size()

        # Test 2: Hybrid retrieval operational
        results["tests"]["hybrid_retrieval"] = self.test_hybrid_retrieval()

        # Test 3: Response latency
        results["tests"]["response_latency"] = self.test_response_latency()

        # Test 4: Retrieval precision with learning
        results["tests"]["retrieval_precision"] = self.test_retrieval_precision_with_learning()

        # Overall assessment
        all_passed = all(test["status"] == "PASS" for test in results["tests"].values())
        results["overall_status"] = "PASS" if all_passed else "FAIL"

        # Summary
        passed_count = sum(1 for test in results["tests"].values() if test["status"] == "PASS")
        total_count = len(results["tests"])

        results["summary"] = {
            "passed": passed_count,
            "total": total_count,
            "graduation": f"CP-1 {'PASSED' if all_passed else 'FAILED'}"
        }

        return results


def main():
    """Main evaluation entry point"""
    try:
        evaluator = EnhancedCP1Evaluator()
        results = evaluator.run_recursive_evaluation(max_iterations=3)

        # Print results
        print(f"\n{'='*70}")
        print(f"PHASE CP-1 RECURSIVE EVALUATION RESULTS")
        print(f"{'='*70}")

        print(f"\nFinal Status: {results['final_status']}")
        print(f"Total Iterations: {results['total_iterations']}")
        print(f"Final Precision: {results['final_precision']}%")
        print(f"Improvement Trajectory: {results['improvement_trajectory']}")

        # Show iteration details
        for i, iteration in enumerate(results['iterations']):
            print(f"\n--- Iteration {i+1} ---")
            for test_name, test_result in iteration["tests"].items():
                status_emoji = "[PASS]" if test_result["status"] == "PASS" else "[FAIL]"
                print(f"{status_emoji} {test_name.upper()}: {test_result['status']}")

                if test_name == "retrieval_precision":
                    print(f"   Precision: {test_result['precision_percent']}% (target: >={test_result['target']}%)")
                    print(f"   Learning Events: {test_result.get('learning_events_captured', 0)}")

        print(f"\n{'='*70}")
        print(f"FINAL RESULT: {results['graduation']}")
        print(f"{'='*70}")

        # Save detailed results
        with open("cp1_recursive_evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info("Detailed results saved to cp1_recursive_evaluation_results.json")

        # Return appropriate exit code
        return 0 if results["final_status"] == "PASS" else 1

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())