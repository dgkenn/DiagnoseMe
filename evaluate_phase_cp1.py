#!/usr/bin/env python3
"""
Evaluate Phase CP-1: Data & Retrieval Performance
Tests hybrid retrieval system with focused corpus

CP-1 Graduation Criteria:
- Retrieval precision@10 ≥ 80% for relevant literature
- Response latency < 3 seconds for standard cases
- System handles 5,000+ article corpus effectively
- Semantic + lexical hybrid retrieval operational
"""

import asyncio
import json
import time
import logging
import statistics
from pathlib import Path
from typing import List, Dict, Any
import requests

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CP1Evaluator:
    """Evaluate Phase CP-1 performance"""

    def __init__(self, base_url: str = "http://localhost:8001"):
        self.base_url = base_url
        self.test_cases = self._load_test_cases()

    def _load_test_cases(self) -> List[Dict[str, Any]]:
        """Load test cases from CP-0"""
        test_file = Path("tests/fixtures/gold_seed_cases.json")
        if not test_file.exists():
            raise FileNotFoundError("Gold test cases not found")

        with open(test_file) as f:
            cases = json.load(f)

        logger.info(f"Loaded {len(cases)} test cases")
        return cases

    def test_corpus_size(self) -> Dict[str, Any]:
        """Test that we have sufficient corpus size"""
        logger.info("Testing corpus size...")

        try:
            # Check metadata file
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
            # Test with a simple case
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

            # Check if we got results
            if not result.get("ddx"):
                return {
                    "status": "FAIL",
                    "reason": "No differential diagnosis results returned"
                }

            # Check if top result has citations (indicating retrieval worked)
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
        test_subset = self.test_cases[:10]  # Test first 10 cases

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

    def test_retrieval_precision(self) -> Dict[str, Any]:
        """Test retrieval precision for relevant literature"""
        logger.info("Testing retrieval precision...")

        # Test cases with known expected diagnoses
        precision_tests = [
            {
                "text": "65-year-old male with crushing chest pain, diaphoresis, ST elevation in leads II, III, aVF",
                "expected_dx": "Acute Coronary Syndrome / MI",
                "context": "Inferior STEMI"
            },
            {
                "text": "55-year-old female with tearing chest pain radiating to back, blood pressure difference between arms",
                "expected_dx": "Aortic Dissection",
                "context": "Classic aortic dissection"
            },
            {
                "text": "45-year-old male with sudden chest pain and dyspnea after long flight, elevated D-dimer",
                "expected_dx": "Pulmonary Embolism",
                "context": "PE with risk factors"
            },
            {
                "text": "30-year-old female with sharp chest pain worse with position change, friction rub on exam",
                "expected_dx": "Pericarditis/Myopericarditis",
                "context": "Acute pericarditis"
            },
            {
                "text": "25-year-old athlete with chest pain after eating, responds to antacids",
                "expected_dx": "GERD/Esophagitis",
                "context": "GERD"
            }
        ]

        precision_scores = []
        detailed_results = []

        for i, test in enumerate(precision_tests):
            try:
                logger.info(f"Testing precision case {i+1}/{len(precision_tests)}: {test['context']}")

                response = requests.post(
                    f"{self.base_url}/ddx",
                    json={"text": test["text"]},
                    timeout=10
                )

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
                        "top_3": top_3_diagnoses
                    })
                else:
                    precision_scores.append(0.0)
                    detailed_results.append({
                        "case": test["context"],
                        "status": "FAIL",
                        "expected": test["expected_dx"],
                        "top_3": top_3_diagnoses,
                        "reason": "Expected diagnosis not in top 3"
                    })

            except Exception as e:
                detailed_results.append({
                    "case": test["context"],
                    "status": "FAIL",
                    "reason": f"Error: {e}"
                })

        if not precision_scores:
            overall_precision = 0.0
        else:
            overall_precision = statistics.mean(precision_scores) * 100

        status = "PASS" if overall_precision >= 80.0 else "FAIL"

        return {
            "status": status,
            "precision_percent": round(overall_precision, 1),
            "target": 80.0,
            "total_tests": len(precision_tests),
            "passed_tests": sum(precision_scores),
            "detailed_results": detailed_results
        }

    def run_full_evaluation(self) -> Dict[str, Any]:
        """Run complete CP-1 evaluation"""
        logger.info("Starting Phase CP-1 Evaluation...")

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

        # Test 4: Retrieval precision
        results["tests"]["retrieval_precision"] = self.test_retrieval_precision()

        # Overall assessment
        all_passed = all(test["status"] == "PASS" for test in results["tests"].values())
        results["overall_status"] = "PASS" if all_passed else "FAIL"

        # Summary
        passed_count = sum(1 for test in results["tests"].values() if test["status"] == "PASS")
        total_count = len(results["tests"])

        results["summary"] = {
            "passed": passed_count,
            "total": total_count,
            "graduation": "CP-1 PASSED" if all_passed else "CP-1 FAILED"
        }

        return results

def main():
    """Main evaluation entry point"""
    try:
        evaluator = CP1Evaluator()
        results = evaluator.run_full_evaluation()

        # Print results
        print(f"\n{'='*60}")
        print(f"PHASE CP-1 EVALUATION RESULTS")
        print(f"{'='*60}")

        for test_name, test_result in results["tests"].items():
            status_emoji = "[PASS]" if test_result["status"] == "PASS" else "[FAIL]"
            print(f"\n{status_emoji} {test_name.upper()}: {test_result['status']}")

            if test_name == "corpus_size":
                print(f"   Articles: {test_result['articles_count']} (target: >={test_result['target']})")
            elif test_name == "hybrid_retrieval":
                print(f"   {test_result['reason']}")
            elif test_name == "response_latency":
                if test_result["status"] == "PASS":
                    print(f"   Avg: {test_result['avg_latency']}s, Max: {test_result['max_latency']}s")
                    print(f"   Target: <{test_result['target_avg']}s avg, <{test_result['target_max']}s max")
                else:
                    print(f"   Failed cases: {len(test_result.get('failed_cases', []))}")
            elif test_name == "retrieval_precision":
                print(f"   Precision: {test_result['precision_percent']}% (target: >={test_result['target']}%)")
                print(f"   Passed: {test_result['passed_tests']}/{test_result['total_tests']} test cases")

        print(f"\n{'='*60}")
        print(f"OVERALL: {results['summary']['graduation']}")
        print(f"Tests passed: {results['summary']['passed']}/{results['summary']['total']}")
        print(f"{'='*60}")

        # Save detailed results
        with open("cp1_evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info("Detailed results saved to cp1_evaluation_results.json")

        # Return appropriate exit code
        return 0 if results["overall_status"] == "PASS" else 1

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())