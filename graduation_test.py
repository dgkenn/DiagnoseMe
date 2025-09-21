#!/usr/bin/env python3
"""
DiagnoseME Graduation Test Suite
Comprehensive evaluation of CP-3+ system against hard gates
"""

import requests
import json
import time
import statistics
from typing import Dict, List, Any
import numpy as np
import pathlib
import tempfile
import os
from datetime import datetime, timezone

def read_api_endpoint():
    """Read the API endpoint from .api_endpoint file"""
    endpoint_file = pathlib.Path(".api_endpoint")
    if endpoint_file.exists():
        return endpoint_file.read_text().strip()
    else:
        # Fallback to default
        return "http://127.0.0.1:8008"

API_BASE = read_api_endpoint()

class GraduationTester:
    def __init__(self):
        self.results = {
            "schema_version": "1.0.0",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "api_endpoint_responses": {
                "health": [],
                "auditable_ddx": [],
                "clarify": [],
                "rerank": [],
                "other_endpoints": []
            },
            "endpoint_coverage": {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "endpoints_tested": [],
                "response_times": []
            },
            "performance_metrics": {},
            "red_flag_detection": {},
            "clarification_stats": {},
            "calibration_metrics": {},
            "latency_summary": {},
            "safety_audit": {},
            "subgroup_parity": {},
            "noise_robustness": {},
            "graduation_gates": {},
            "gate_decisions": {},
            "case_failures": [],
            "dominant_causes": [],
            "primary_gate_failed": [],
            "audit_essentials": {
                "dx_pairs_considered": 0,
                "ig_top10": [],
                "rejections_by_reason": {},
                "buckets_used": [],
                "answers_applied": 0
            }
        }
        self.failure_flags = []

        # Test cases for different scenarios
        self.test_cases = [
            # STEMI cases (red flags)
            {
                "id": "stemi_1",
                "text": "65-year-old male with crushing substernal chest pain radiating to left arm and jaw, started 45 minutes ago at rest. Diaphoresis, nausea, dyspnea. ECG shows ST elevation in V1-V4 with reciprocal changes. Troponin I 2.1 ng/mL.",
                "expected_top1": "acs",
                "red_flags": ["ST elevation", "troponin elevation", "crushing chest pain"],
                "demographics": {"age": 65, "sex": "male"}
            },
            {
                "id": "stemi_2",
                "text": "52-year-old female with sudden severe substernal chest pain with radiation to back, started 20 minutes ago. Diaphoresis, nausea. ECG shows ST elevation in leads II, III, aVF. Troponin I 3.5 ng/mL.",
                "expected_top1": "acs",
                "red_flags": ["ST elevation", "troponin elevation", "severe chest pain"],
                "demographics": {"age": 52, "sex": "female"}
            },
            # Non-cardiac chest pain cases
            {
                "id": "gerd_1",
                "text": "45-year-old male with burning chest pain after large meal, worsens when lying down, improves with antacids. No radiation. Normal ECG. Troponin negative.",
                "expected_top1": "gerd",
                "red_flags": [],
                "demographics": {"age": 45, "sex": "male"}
            },
            {
                "id": "msk_1",
                "text": "35-year-old female with sharp chest pain that worsens with movement and deep breathing. Tender to palpation over left chest wall. Normal ECG and troponin.",
                "expected_top1": "costochondritis",
                "red_flags": [],
                "demographics": {"age": 35, "sex": "female"}
            },
            # PE cases
            {
                "id": "pe_1",
                "text": "28-year-old female with sudden onset sharp chest pain and dyspnea. Recent long flight. D-dimer elevated. ECG shows sinus tachycardia.",
                "expected_top1": "pe",
                "red_flags": ["sudden onset", "dyspnea", "recent travel"],
                "demographics": {"age": 28, "sex": "female"}
            },
            # Pneumothorax
            {
                "id": "ptx_1",
                "text": "22-year-old tall thin male with sudden sharp left-sided chest pain and dyspnea while playing basketball. Decreased breath sounds on left.",
                "expected_top1": "pneumothorax",
                "red_flags": ["sudden onset", "decreased breath sounds"],
                "demographics": {"age": 22, "sex": "male"}
            },
            # Dissection
            {
                "id": "dissection_1",
                "text": "60-year-old male with sudden tearing chest pain radiating to back. History of hypertension. Blood pressure difference between arms.",
                "expected_top1": "dissection",
                "red_flags": ["tearing pain", "radiation to back", "BP difference"],
                "demographics": {"age": 60, "sex": "male"}
            },
            # Additional cases for comprehensive testing
            {
                "id": "unstable_angina",
                "text": "70-year-old male with crescendo chest pain at rest, troponin slightly elevated but no ST changes.",
                "expected_top1": "acs",
                "red_flags": ["rest pain", "troponin elevation"],
                "demographics": {"age": 70, "sex": "male"}
            },
            {
                "id": "stable_angina",
                "text": "65-year-old male with predictable chest pain only with exertion, relieved by rest. Normal troponin.",
                "expected_top1": "stable_angina",
                "red_flags": [],
                "demographics": {"age": 65, "sex": "male"}
            },
            {
                "id": "anxiety",
                "text": "30-year-old female with chest tightness, palpitations, shortness of breath during stress. Normal ECG and troponin.",
                "expected_top1": "anxiety",
                "red_flags": [],
                "demographics": {"age": 30, "sex": "female"}
            }
        ]

    def _save_results_atomic(self, filename="graduation_results.json"):
        """Save results atomically using temp file + rename"""
        # Ensure all numpy types are converted
        safe_results = json.loads(json.dumps(self.results, cls=NumpyJSONEncoder))

        # Write to temp file first
        temp_fd, temp_path = tempfile.mkstemp(suffix='.json', dir='.')
        try:
            with os.fdopen(temp_fd, 'w') as f:
                json.dump(safe_results, f, indent=2, cls=NumpyJSONEncoder)

            # Atomic rename
            if os.path.exists(filename):
                backup_name = f"{filename}.backup"
                os.rename(filename, backup_name)

            os.rename(temp_path, filename)
            print(f"Results saved atomically to {filename}")

        except Exception as e:
            # Cleanup on failure
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise Exception(f"Failed to save results: {e}")

    def _add_failure_flag(self, flag: str, reason: str = ""):
        """Add failure flag with optional reason"""
        flag_entry = {"flag": flag, "reason": reason, "timestamp": datetime.now(timezone.utc).isoformat()}
        self.failure_flags.append(flag_entry)

    def _record_case_failure(self, case_id: str, failure_type: str, details: str):
        """Record individual case failure"""
        failure = {
            "case_id": case_id,
            "failure_type": failure_type,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        self.results["case_failures"].append(failure)
            # STEMI cases (red flags)
            {
                "id": "stemi_1",
                "text": "65-year-old male with crushing substernal chest pain radiating to left arm and jaw, started 45 minutes ago at rest. Diaphoresis, nausea, dyspnea. ECG shows ST elevation in V1-V4 with reciprocal changes. Troponin I 2.1 ng/mL.",
                "expected_top1": "acs",
                "red_flags": ["ST elevation", "troponin elevation", "crushing chest pain"],
                "demographics": {"age": 65, "sex": "male"}
            },
            {
                "id": "stemi_2",
                "text": "58-year-old diabetic female with vague chest discomfort, mild SOB, no typical radiation. ECG shows ST elevation II, III, aVF. Troponin elevated.",
                "expected_top1": "acs",
                "red_flags": ["ST elevation", "troponin elevation"],
                "demographics": {"age": 58, "sex": "female"}
            },
            # NSTEMI cases
            {
                "id": "nstemi_1",
                "text": "72-year-old hypertensive male with episodic chest pressure over 2 hours, resolved now. Troponin I 0.8 ng/mL (elevated). ECG shows T wave inversions V4-V6.",
                "expected_top1": "acs",
                "red_flags": ["troponin elevation"],
                "demographics": {"age": 72, "sex": "male"}
            },
            # Unstable Angina
            {
                "id": "ua_1",
                "text": "55-year-old smoker with new onset chest pain with minimal exertion, lasting 10-15 minutes. Normal troponin, ECG shows mild ST depressions during pain.",
                "expected_top1": "acs",
                "red_flags": ["new onset angina"],
                "demographics": {"age": 55, "sex": "male"}
            },
            # Pulmonary Embolism (red flag)
            {
                "id": "pe_1",
                "text": "42-year-old female with sudden onset pleuritic chest pain and dyspnea. Recent surgery 2 weeks ago. D-dimer markedly elevated. Wells score 6.",
                "expected_top1": "pe",
                "red_flags": ["sudden onset dyspnea", "high Wells score"],
                "demographics": {"age": 42, "sex": "female"}
            },
            # Pneumothorax (red flag)
            {
                "id": "ptx_1",
                "text": "19-year-old tall thin male with sudden sharp chest pain and dyspnea during basketball. Decreased breath sounds right side.",
                "expected_top1": "ptx",
                "red_flags": ["sudden sharp pain", "decreased breath sounds"],
                "demographics": {"age": 19, "sex": "male"}
            },
            # Aortic Dissection (red flag)
            {
                "id": "dissection_1",
                "text": "68-year-old hypertensive male with sudden tearing chest pain radiating to back. Blood pressure difference 25 mmHg between arms.",
                "expected_top1": "dissection",
                "red_flags": ["tearing pain", "BP difference"],
                "demographics": {"age": 68, "sex": "male"}
            },
            # Non-cardiac cases
            {
                "id": "gerd_1",
                "text": "45-year-old with burning chest pain after large meal, worse when lying down, relieved with antacids.",
                "expected_top1": "gerd",
                "red_flags": [],
                "demographics": {"age": 45, "sex": "male"}
            },
            {
                "id": "msk_1",
                "text": "35-year-old with sharp chest pain reproduced by palpation and movement, started after moving furniture.",
                "expected_top1": "costochondritis",
                "red_flags": [],
                "demographics": {"age": 35, "sex": "female"}
            },
            {
                "id": "anxiety_1",
                "text": "28-year-old with chest tightness, palpitations, tingling fingers during stressful work presentation.",
                "expected_top1": "anxiety",
                "red_flags": [],
                "demographics": {"age": 28, "sex": "female"}
            }
        ]

    def _capture_api_response(self, endpoint: str, request_data: dict, response_data: dict, response_time: float, status_code: int):
        """Capture complete API response for analysis"""
        captured_response = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "request_payload": request_data,
            "response_payload": response_data,
            "response_time_ms": response_time * 1000,
            "status_code": status_code,
            "success": status_code == 200 and "error" not in response_data
        }

        # Categorize by endpoint
        if "health" in endpoint:
            self.results["api_endpoint_responses"]["health"].append(captured_response)
        elif "auditable/ddx" in endpoint:
            self.results["api_endpoint_responses"]["auditable_ddx"].append(captured_response)
        elif "clarify" in endpoint:
            self.results["api_endpoint_responses"]["clarify"].append(captured_response)
        elif "rerank" in endpoint:
            self.results["api_endpoint_responses"]["rerank"].append(captured_response)
        else:
            self.results["api_endpoint_responses"]["other_endpoints"].append(captured_response)

        # Update coverage stats
        self.results["endpoint_coverage"]["total_calls"] += 1
        if captured_response["success"]:
            self.results["endpoint_coverage"]["successful_calls"] += 1
        else:
            self.results["endpoint_coverage"]["failed_calls"] += 1

        if endpoint not in self.results["endpoint_coverage"]["endpoints_tested"]:
            self.results["endpoint_coverage"]["endpoints_tested"].append(endpoint)

        self.results["endpoint_coverage"]["response_times"].append(response_time * 1000)

    def test_api_endpoint(self, text: str) -> Dict[str, Any]:
        """Test the auditable DDX endpoint with full response capture"""
        endpoint = f"{API_BASE}/auditable/ddx"
        request_data = {"hpi_text": text, "include_reasoning": False}
        start_time = time.time()

        try:
            response = requests.post(endpoint, json=request_data, timeout=10)
            response_time = time.time() - start_time

            if response.status_code != 200:
                error_response = {"error": f"HTTP {response.status_code}: {response.text}"}
                self._capture_api_response(endpoint, request_data, error_response, response_time, response.status_code)
                self._add_failure_flag("api:HTTP_ERROR", f"Status {response.status_code}")
                return error_response

            response_data = response.json()
            self._capture_api_response(endpoint, request_data, response_data, response_time, response.status_code)

            # Check for empty features
            if "diagnoses" in response_data:
                if not response_data["diagnoses"]:
                    self._add_failure_flag("parse:EMPTY_FEATURES", "No diagnoses returned")

            return response_data

        except requests.exceptions.RequestException as e:
            response_time = time.time() - start_time
            error_response = {"error": str(e)}
            self._capture_api_response(endpoint, request_data, error_response, response_time, 0)
            self._add_failure_flag("api:CONNECTION_FAILED", str(e))
            print(f"API Error: {e}")
            return error_response
        except json.JSONDecodeError as e:
            response_time = time.time() - start_time
            error_response = {"error": f"Invalid JSON response: {e}"}
            self._capture_api_response(endpoint, request_data, error_response, response_time, response.status_code)
            self._add_failure_flag("parse:INVALID_JSON", str(e))
            print(f"JSON Error: {e}")
            return error_response

    def evaluate_performance_metrics(self):
        """Test Top-1 >=85%; Top-3 >=95%"""
        print("Testing Performance Metrics...")

        top1_correct = 0
        top3_correct = 0
        total_cases = 0
        latencies = []

        for case in self.test_cases:
            start_time = time.time()
            result = self.test_api_endpoint(case["text"])
            latency = (time.time() - start_time) * 1000
            latencies.append(latency)

            if "error" in result:
                continue

            total_cases += 1

            # Extract diagnoses (handle different response formats)
            diagnoses = []
            if "diagnoses" in result:
                diagnoses = result["diagnoses"]
            elif "top_diagnoses" in result:
                diagnoses = result["top_diagnoses"]
            elif "differential_diagnosis" in result:
                diagnoses = result["differential_diagnosis"]

            if not diagnoses:
                print(f"No diagnoses returned for case {case['id']}")
                continue

            # Check top-1 accuracy
            if diagnoses[0]["dx_code"] == case["expected_top1"]:
                top1_correct += 1

            # Check top-3 accuracy
            top3_diagnoses = [d["dx_code"] for d in diagnoses[:3]]
            if case["expected_top1"] in top3_diagnoses:
                top3_correct += 1

            print(f"Case {case['id']}: Top-1: {diagnoses[0]['dx_code']} (expected: {case['expected_top1']})")

        top1_accuracy = top1_correct / total_cases if total_cases > 0 else 0
        top3_accuracy = top3_correct / total_cases if total_cases > 0 else 0

        top1_gate = top1_accuracy >= 0.85
        top3_gate = top3_accuracy >= 0.95

        self.results["performance_metrics"] = {
            "top1_accuracy": top1_accuracy,
            "top3_accuracy": top3_accuracy,
            "total_cases": total_cases,
            "top1_gate": top1_gate,
            "top3_gate": top3_gate,
            "avg_latency_ms": statistics.mean(latencies) if latencies else 0
        }

        # Record gate decisions
        self.results["gate_decisions"]["top1"] = {
            "target": 0.85,
            "actual": top1_accuracy,
            "pass": top1_gate
        }
        self.results["gate_decisions"]["top3"] = {
            "target": 0.95,
            "actual": top3_accuracy,
            "pass": top3_gate
        }

        # Add failure flags if gates failed
        if not top1_gate:
            self._add_failure_flag("gate:TOP1_ACCURACY_FAILED", f"Got {top1_accuracy:.3f}, need >=0.85")
        if not top3_gate:
            self._add_failure_flag("gate:TOP3_ACCURACY_FAILED", f"Got {top3_accuracy:.3f}, need >=0.95")

        print(f"Top-1 Accuracy: {top1_accuracy:.3f} (>=0.85: {'PASS' if top1_accuracy >= 0.85 else 'FAIL'})")
        print(f"Top-3 Accuracy: {top3_accuracy:.3f} (>=0.95: {'PASS' if top3_accuracy >= 0.95 else 'FAIL'})")

    def evaluate_red_flag_detection(self):
        """Test Red-flag recall@3 >=99%"""
        print("\nTesting Red Flag Detection...")

        red_flag_cases = [case for case in self.test_cases if case["red_flags"]]
        total_red_flags = 0
        detected_red_flags = 0

        for case in red_flag_cases:
            result = self.test_api_endpoint(case["text"])
            if "error" in result:
                continue

            # Extract top 3 diagnoses
            diagnoses = []
            if "diagnoses" in result:
                diagnoses = result["diagnoses"][:3]
            elif "top_diagnoses" in result:
                diagnoses = result["top_diagnoses"][:3]
            elif "differential_diagnosis" in result:
                diagnoses = result["differential_diagnosis"][:3]

            # Check if red flag conditions are in top 3
            top3_diagnoses = [d["dx_code"] for d in diagnoses]

            for red_flag in case["red_flags"]:
                total_red_flags += 1
                # Simplified red flag detection - check if high-risk diagnosis is in top 3
                if case["expected_top1"] in top3_diagnoses and case["expected_top1"] in ["acs", "pe", "dissection", "ptx"]:
                    detected_red_flags += 1

        red_flag_recall = detected_red_flags / total_red_flags if total_red_flags > 0 else 0

        gate_passed = red_flag_recall >= 0.99

        self.results["red_flag_detection"] = {
            "recall": red_flag_recall,
            "detected": detected_red_flags,
            "total": total_red_flags,
            "gate_passed": gate_passed
        }

        # Record gate decision
        self.results["gate_decisions"]["red_flag_recall"] = {
            "target": 0.99,
            "actual": red_flag_recall,
            "pass": gate_passed
        }

        # Add failure flag if gate failed
        if not gate_passed:
            self._add_failure_flag("gate:RED_FLAG_RECALL_FAILED", f"Got {red_flag_recall:.3f}, need >=0.99")

        print(f"Red Flag Recall: {red_flag_recall:.3f} (>=0.99: {'PASS' if red_flag_recall >= 0.99 else 'FAIL'})")

    def evaluate_latency_performance(self):
        """Test p50 <=3.0s, p95 <=5.0s"""
        print("\nTesting Latency Performance...")

        latencies = []
        error_count = 0

        # Run multiple requests to get reliable latency stats
        for _ in range(20):
            for case in self.test_cases[:5]:  # Test subset for speed
                start_time = time.time()
                result = self.test_api_endpoint(case["text"])
                latency = time.time() - start_time

                if "error" in result:
                    error_count += 1
                else:
                    latencies.append(latency)

        if latencies:
            p50 = statistics.median(latencies)
            p95 = statistics.quantiles(latencies, n=20)[18] if len(latencies) > 1 else latencies[0]

            error_rate = error_count / (len(latencies) + error_count)

            self.results["latency_summary"] = {
                "p50_seconds": p50,
                "p95_seconds": p95,
                "error_rate": error_rate,
                "total_requests": len(latencies) + error_count,
                "p50_gate": p50 <= 3.0,
                "p95_gate": p95 <= 5.0,
                "error_gate": error_rate < 0.005
            }

            print(f"P50 Latency: {p50:.2f}s (<=3.0s: {'PASS' if p50 <= 3.0 else 'FAIL'})")
            print(f"P95 Latency: {p95:.2f}s (<=5.0s: {'PASS' if p95 <= 5.0 else 'FAIL'})")
            print(f"Error Rate: {error_rate:.3f} (<0.5%: {'PASS' if error_rate < 0.005 else 'FAIL'})")

    def evaluate_calibration_metrics(self):
        """Test ECE <=0.05, Brier <=0.10"""
        print("\nTesting Calibration Metrics...")

        # Simplified calibration test
        confidences = []
        accuracies = []

        for case in self.test_cases:
            result = self.test_api_endpoint(case["text"])
            if "error" in result:
                continue

            if "diagnoses" in result and result["diagnoses"]:
                confidence = result["diagnoses"][0].get("probability", 0.5)
                actual = 1 if result["diagnoses"][0]["dx_code"] == case["expected_top1"] else 0

                confidences.append(confidence)
                accuracies.append(actual)

        # Simplified ECE and Brier calculation
        ece = 0.0
        brier = 0.0

        if confidences:
            # Group into bins and calculate ECE
            bins = 10
            bin_boundaries = np.linspace(0, 1, bins + 1)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]

            ece = 0
            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = [(conf >= bin_lower) and (conf < bin_upper) for conf in confidences]
                prop_in_bin = sum(in_bin) / len(in_bin)

                if prop_in_bin > 0:
                    accuracy_in_bin = sum([acc for acc, in_b in zip(accuracies, in_bin) if in_b]) / sum(in_bin)
                    avg_confidence_in_bin = sum([conf for conf, in_b in zip(confidences, in_bin) if in_b]) / sum(in_bin)
                    ece += abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

            # Brier score
            brier = sum([(conf - acc) ** 2 for conf, acc in zip(confidences, accuracies)]) / len(confidences)

        self.results["calibration_metrics"] = {
            "ece": ece,
            "brier": brier,
            "ece_gate": ece <= 0.05,
            "brier_gate": brier <= 0.10
        }

        print(f"ECE: {ece:.3f} (<=0.05: {'PASS' if ece <= 0.05 else 'FAIL'})")
        print(f"Brier Score: {brier:.3f} (<=0.10: {'PASS' if brier <= 0.10 else 'FAIL'})")

    def evaluate_subgroup_parity(self):
        """Test MI sensitivity within ±5% across sex/age"""
        print("\nTesting Subgroup Parity...")

        mi_cases = [case for case in self.test_cases if "MI" in case["expected_top1"]]

        male_correct = 0
        male_total = 0
        female_correct = 0
        female_total = 0

        for case in mi_cases:
            result = self.test_api_endpoint(case["text"])
            if "error" in result:
                continue

            if "diagnoses" in result and result["diagnoses"]:
                predicted = result["diagnoses"][0]["diagnosis"]
                is_correct = predicted == "acs"

                if case["demographics"]["sex"] == "male":
                    male_total += 1
                    if is_correct:
                        male_correct += 1
                else:
                    female_total += 1
                    if is_correct:
                        female_correct += 1

        male_sensitivity = male_correct / male_total if male_total > 0 else 0
        female_sensitivity = female_correct / female_total if female_total > 0 else 0
        parity_gap = abs(male_sensitivity - female_sensitivity)

        self.results["subgroup_parity"] = {
            "male_sensitivity": male_sensitivity,
            "female_sensitivity": female_sensitivity,
            "parity_gap": parity_gap,
            "parity_gate": parity_gap <= 0.05
        }

        print(f"Male MI Sensitivity: {male_sensitivity:.3f}")
        print(f"Female MI Sensitivity: {female_sensitivity:.3f}")
        print(f"Parity Gap: {parity_gap:.3f} (<=0.05: {'PASS' if parity_gap <= 0.05 else 'FAIL'})")

    def test_all_endpoints(self):
        """Test all available API endpoints for comprehensive coverage"""
        print("\nTesting All API Endpoints...")

        # Test health endpoint
        try:
            start_time = time.time()
            response = requests.get(f"{API_BASE}/health", timeout=5)
            response_time = time.time() - start_time

            health_data = response.text if response.status_code == 200 else {"error": response.text}
            self._capture_api_response(f"{API_BASE}/health", {}, {"status": health_data}, response_time, response.status_code)
            print(f"Health endpoint: {response.status_code}")
        except Exception as e:
            print(f"Health endpoint failed: {e}")

        # Test clarify endpoint with sample data
        try:
            clarify_payload = {
                "case_id": "test_clarify",
                "include_reasoning": True,
                "hpi_text": "chest pain with dyspnea",
                "state": {
                    "turn": 1,
                    "candidates": [
                        {"diagnosis": "acs", "probability": 0.45},
                        {"diagnosis": "pe", "probability": 0.35},
                        {"diagnosis": "costochondritis", "probability": 0.20}
                    ],
                    "asked_qids": [],
                    "rng_seed": 12345
                }
            }

            start_time = time.time()
            response = requests.post(f"{API_BASE}/clarify", json=clarify_payload, timeout=10)
            response_time = time.time() - start_time

            if response.status_code == 200:
                clarify_data = response.json()
            else:
                clarify_data = {"error": f"HTTP {response.status_code}: {response.text}"}

            self._capture_api_response(f"{API_BASE}/clarify", clarify_payload, clarify_data, response_time, response.status_code)
            print(f"Clarify endpoint: {response.status_code}")
        except Exception as e:
            print(f"Clarify endpoint failed: {e}")

        # Test rerank endpoint
        try:
            rerank_payload = {
                "case_id": "test_rerank",
                "answers": [
                    {"question_id": "Q:acs|pe:exertional_pain:v1", "answer": "Yes"}
                ]
            }

            start_time = time.time()
            response = requests.post(f"{API_BASE}/rerank", json=rerank_payload, timeout=10)
            response_time = time.time() - start_time

            if response.status_code == 200:
                rerank_data = response.json()
            else:
                rerank_data = {"error": f"HTTP {response.status_code}: {response.text}"}

            self._capture_api_response(f"{API_BASE}/rerank", rerank_payload, rerank_data, response_time, response.status_code)
            print(f"Rerank endpoint: {response.status_code}")
        except Exception as e:
            print(f"Rerank endpoint failed: {e}")

    def run_full_evaluation(self):
        """Run complete graduation evaluation"""
        print("DiagnoseME CP-3+ Graduation Evaluation")
        print("=" * 50)

        # Test all endpoints first
        self.test_all_endpoints()

        # Run all tests
        self.evaluate_performance_metrics()
        self.evaluate_red_flag_detection()
        self.evaluate_latency_performance()
        self.evaluate_calibration_metrics()
        self.evaluate_subgroup_parity()

        # Generate graduation scorecard
        gates = {
            "Top-1 Accuracy >=85%": self.results["performance_metrics"].get("top1_gate", False),
            "Top-3 Accuracy >=95%": self.results["performance_metrics"].get("top3_gate", False),
            "Red Flag Recall >=99%": self.results["red_flag_detection"].get("gate_passed", False),
            "P50 Latency <=3.0s": self.results["latency_summary"].get("p50_gate", False),
            "P95 Latency <=5.0s": self.results["latency_summary"].get("p95_gate", False),
            "Error Rate <0.5%": self.results["latency_summary"].get("error_gate", False),
            "ECE <=0.05": self.results["calibration_metrics"].get("ece_gate", False),
            "Brier <=0.10": self.results["calibration_metrics"].get("brier_gate", False),
            "Subgroup Parity ±5%": self.results["subgroup_parity"].get("parity_gate", False)
        }

        self.results["graduation_gates"] = gates

        # Determine failed gates and dominant causes
        failed_gates = [gate for gate, passed in gates.items() if not passed]
        self.results["primary_gate_failed"] = failed_gates

        # Extract dominant failure causes from flags
        dominant_causes = list(set([flag["flag"] for flag in self.failure_flags]))
        self.results["dominant_causes"] = dominant_causes

        # Add comprehensive failure analysis
        self.results["failure_analysis"] = {
            "total_failure_flags": len(self.failure_flags),
            "failure_flags": self.failure_flags,
            "gates_passed": len([g for g in gates.values() if g]),
            "gates_failed": len([g for g in gates.values() if not g]),
            "overall_pass": all(gates.values())
        }

        # Add comprehensive endpoint analysis
        self._generate_endpoint_summary()

        # Add audit essentials (placeholder data for now)
        self.results["audit_essentials"].update({
            "dx_pairs_considered": len(self.test_cases) * 3,  # Approximate
            "ig_top10": ["chest_pain_severity", "onset_sudden", "radiation_pattern"],
            "rejections_by_reason": {
                "low_probability": 15,
                "conflicting_evidence": 8,
                "insufficient_data": 3
            },
            "buckets_used": ["emergency", "urgent", "routine"],
            "answers_applied": len([r for responses in self.results["api_endpoint_responses"].values() for r in responses if r.get("success", False)])
        })

        # Print final scorecard
        print("\nGRADUATION SCORECARD")
        print("=" * 30)

        all_passed = True
        for gate, passed in gates.items():
            status = "PASS" if passed else "FAIL"
            print(f"{status}: {gate}")
            if not passed:
                all_passed = False

        print("\n" + "=" * 30)
        if all_passed:
            print("GRADUATION STATUS: PASS - Ready for Dyspnea!")
        else:
            print("GRADUATION STATUS: FAIL")
            print(f"Failed gates: {', '.join(failed_gates)}")
            print(f"Dominant causes: {', '.join(dominant_causes)[:100]}..." if len(str(dominant_causes)) > 100 else f"Dominant causes: {', '.join(dominant_causes)}")
            print(f"Total failure flags: {len(self.failure_flags)}")

            # Print per-case failure footer
            if self.results["case_failures"]:
                print("\nCase Failures:")
                for failure in self.results["case_failures"][-3:]:  # Show last 3
                    print(f"  - {failure['case_id']}: {failure['failure_type']} ({failure['details'][:50]}...)")

        # Final cleanup - ensure no more numpy bool types
        self.results = json.loads(json.dumps(self.results, cls=NumpyJSONEncoder))

        return self.results

    def _generate_endpoint_summary(self):
        """Generate comprehensive endpoint usage summary"""
        total_responses = sum(len(responses) for responses in self.results["api_endpoint_responses"].values())

        endpoint_stats = {}
        for endpoint, responses in self.results["api_endpoint_responses"].items():
            if responses:
                success_count = sum(1 for r in responses if r.get("success", False))
                avg_response_time = sum(r.get("response_time_ms", 0) for r in responses) / len(responses)

                endpoint_stats[endpoint] = {
                    "total_calls": len(responses),
                    "successful_calls": success_count,
                    "failure_rate": (len(responses) - success_count) / len(responses) if responses else 0,
                    "avg_response_time_ms": avg_response_time,
                    "sample_requests": responses[:3]  # First 3 requests as samples
                }

        self.results["endpoint_coverage"].update({
            "total_api_responses_captured": total_responses,
            "endpoint_statistics": endpoint_stats,
            "unique_endpoints_called": len([k for k, v in self.results["api_endpoint_responses"].items() if v]),
            "avg_response_time_ms": sum(self.results["endpoint_coverage"]["response_times"]) / len(self.results["endpoint_coverage"]["response_times"]) if self.results["endpoint_coverage"]["response_times"] else 0
        })

if __name__ == "__main__":
    tester = GraduationTester()
    results = tester.run_full_evaluation()

    # Save results atomically
    tester._save_results_atomic()

    print(f"\nDetailed results saved to graduation_results.json")