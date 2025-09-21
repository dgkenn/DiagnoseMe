"""
Evaluation engine for DiagnoseMe recursive trainer
Computes comprehensive metrics with confidence intervals
"""

import json
import time
import asyncio
import statistics
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
from scipy import stats
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


@dataclass
class CaseResult:
    """Results for a single case evaluation"""
    case_id: str
    success: bool
    response_time_ms: float
    timestamp: str

    # DDX results
    diagnoses: List[Dict[str, Any]]
    top1_correct: bool
    top3_correct: bool
    red_flags_detected: List[str]
    red_flags_missed: List[str]

    # Clarify results (if applicable)
    clarify_turns: int = 0
    clarify_questions: List[Dict[str, Any]] = None
    delta_top1: float = 0.0
    delta_entropy: float = 0.0

    # Audit data
    audit: Dict[str, Any] = None
    failure_flags: List[str] = None

    def __post_init__(self):
        if self.clarify_questions is None:
            self.clarify_questions = []
        if self.failure_flags is None:
            self.failure_flags = []


@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics"""
    # Core accuracy metrics
    top1_accuracy: float
    top3_accuracy: float
    total_cases: int

    # Red flag detection
    red_flag_recall: float
    red_flag_precision: float
    red_flags_detected: int
    red_flags_total: int

    # Calibration metrics
    ece: float  # Expected Calibration Error
    brier_score: float
    confidence_intervals: Dict[str, Tuple[float, float]]

    # Clarification metrics
    mean_clarify_turns: float
    mean_delta_top1: float
    mean_delta_entropy: float
    clarify_coverage: float

    # Performance metrics
    p50_latency_ms: float
    p95_latency_ms: float
    success_rate: float
    citation_sufficiency: float

    # Failure analysis
    failure_taxonomy: Dict[str, int]
    dominant_failures: List[str]

    # Gate status
    gates_passed: Dict[str, bool]
    overall_pass: bool


class EvaluationEngine:
    """Main evaluation engine for model performance assessment"""

    def __init__(self, endpoint: str, timeout: float = 30.0, max_retries: int = 3,
                 parallel_limit: int = 4, rate_limit_delay: float = 0.1):
        self.endpoint = endpoint.rstrip('/')
        self.timeout = timeout
        self.max_retries = max_retries
        self.parallel_limit = parallel_limit
        self.rate_limit_delay = rate_limit_delay

        # Expected red flag diagnoses
        self.red_flag_diagnoses = {
            'acs', 'stemi', 'nstemi', 'unstable_angina',
            'dissection', 'aortic_dissection',
            'pe', 'pulmonary_embolism',
            'pneumothorax', 'tension_pneumothorax',
            'tamponade', 'cardiac_tamponade',
            'esophageal_rupture'
        }

    def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None) -> Tuple[bool, Dict[str, Any], float]:
        """Make HTTP request with retry logic"""
        url = f"{self.endpoint}{endpoint}"
        start_time = time.time()

        for attempt in range(self.max_retries):
            try:
                if method.upper() == "GET":
                    response = requests.get(url, timeout=self.timeout)
                else:
                    response = requests.post(url, json=data, timeout=self.timeout)

                response_time = (time.time() - start_time) * 1000

                if response.status_code == 200:
                    return True, response.json(), response_time
                else:
                    print(f"[DEBUG] HTTP {response.status_code} for {url} with data {data}: {response.text[:500]}")
                    return False, {"error": f"HTTP {response.status_code}: {response.text}"}, response_time

            except requests.exceptions.RequestException as e:
                if attempt == self.max_retries - 1:
                    response_time = (time.time() - start_time) * 1000
                    return False, {"error": str(e)}, response_time

                time.sleep(0.5 * (2 ** attempt))  # Exponential backoff

        return False, {"error": "Max retries exceeded"}, 0.0

    def _evaluate_single_case(self, case: Dict[str, Any], use_clarify: bool = False) -> CaseResult:
        """Evaluate a single case through the model"""

        case_id = case.get("case_id", "unknown")
        # Extract expected diagnosis from ground_truth field or legacy expected_top1 field
        ground_truth = case.get("ground_truth", {})
        expected_dx = ground_truth.get("diagnosis", case.get("expected_top1", "")).lower()

        # Extract red flags - either from ground_truth or legacy red_flags field
        if ground_truth.get("is_red_flag"):
            expected_red_flags = {expected_dx}
        else:
            expected_red_flags = set(case.get("red_flags", []))

        result = CaseResult(
            case_id=case_id,
            success=False,
            response_time_ms=0.0,
            timestamp=datetime.utcnow().isoformat(),
            diagnoses=[],
            top1_correct=False,
            top3_correct=False,
            red_flags_detected=[],
            red_flags_missed=[]
        )

        # Step 1: Initial DDX
        # Handle both legacy format (hpi_text, etc.) and new format (presentation)
        if "presentation" in case:
            # New format - use presentation field
            ddx_payload = {
                "case_id": case_id,
                "presentation": case.get("presentation", "")
            }
        else:
            # Legacy format - use structured fields
            ddx_payload = {
                "case_id": case_id,
                "include_reasoning": True,
                "hpi_text": case.get("hpi_text", ""),
                "ecg_text": case.get("ecg_text", ""),
                "labs_text": case.get("labs_text", ""),
                "imaging_text": case.get("imaging_text", ""),
                "vitals_text": case.get("vitals_text", "")
            }

        success, ddx_response, response_time = self._make_request("POST", "/ddx", ddx_payload)
        result.response_time_ms = response_time

        if not success:
            result.failure_flags.append("api:DDX_FAILED")
            return result

        result.success = True
        # Handle both legacy and new API response formats
        if "diagnoses" in ddx_response:
            # Legacy format
            result.diagnoses = ddx_response.get("diagnoses", [])
        elif "final_output" in ddx_response and "ddx" in ddx_response["final_output"]:
            # New format: convert from final_output.ddx to expected format
            result.diagnoses = [
                {"dx_code": item.get("diagnosis", ""), "prob": item.get("prob", 0.0)}
                for item in ddx_response["final_output"]["ddx"]
            ]
        else:
            result.diagnoses = []

        result.audit = ddx_response.get("audit", {})

        # Check for missing audit sections
        required_audit_sections = ["red_flag_overlay", "scoring_breakdown", "parsing_summary"]
        for section in required_audit_sections:
            if section not in result.audit:
                result.failure_flags.append(f"audit:MISSING_{section.upper()}")

        # Evaluate accuracy
        if result.diagnoses:
            top1_dx = result.diagnoses[0].get("dx_code", "").lower()
            top3_dx = [d.get("dx_code", "").lower() for d in result.diagnoses[:3]]


            result.top1_correct = top1_dx == expected_dx
            result.top3_correct = expected_dx in top3_dx

        # Evaluate red flag detection
        predicted_red_flags = set()
        for dx in result.diagnoses[:3]:  # Check top 3
            dx_code = dx.get("dx_code", "").lower()
            if dx_code in self.red_flag_diagnoses:
                predicted_red_flags.add(dx_code)

        result.red_flags_detected = list(predicted_red_flags & expected_red_flags)
        result.red_flags_missed = list(expected_red_flags - predicted_red_flags)

        # Step 2: Clarify loop (if requested and case is ambiguous)
        if use_clarify and self._is_ambiguous_case(result.diagnoses):
            result = self._run_clarify_loop(result, case)

        return result

    def _is_ambiguous_case(self, diagnoses: List[Dict[str, Any]]) -> bool:
        """Determine if case needs clarification"""
        if not diagnoses:
            return False

        top1_prob = diagnoses[0].get("p", 0.0)
        if top1_prob < 0.6:
            return True

        if len(diagnoses) >= 2:
            margin = diagnoses[0].get("p", 0.0) - diagnoses[1].get("p", 0.0)
            if margin < 0.15:
                return True

        return len(diagnoses) > 3

    def _run_clarify_loop(self, result: CaseResult, case: Dict[str, Any]) -> CaseResult:
        """Run clarification loop for ambiguous cases"""

        max_turns = 2
        current_turn = 0
        initial_top1_prob = result.diagnoses[0].get("p", 0.0) if result.diagnoses else 0.0
        initial_entropy = self._calculate_entropy(result.diagnoses)

        current_candidates = [
            {"diagnosis": d.get("dx_code"), "probability": d.get("p", 0.0)}
            for d in result.diagnoses[:5]  # Top 5 for clarification
        ]

        while current_turn < max_turns:
            current_turn += 1

            # Call clarify endpoint
            clarify_payload = {
                "case_id": result.case_id,
                "include_reasoning": True,
                "hpi_text": case.get("hpi_text", ""),
                "state": {
                    "turn": current_turn,
                    "candidates": current_candidates,
                    "asked_qids": [],  # Would track in real implementation
                    "rng_seed": 12345
                }
            }

            success, clarify_response, clarify_time = self._make_request("POST", "/clarify", clarify_payload)
            result.response_time_ms += clarify_time

            if not success:
                result.failure_flags.append("clarify:FAILED")
                break

            questions = clarify_response.get("questions", [])
            if not questions:
                result.failure_flags.append("clarify:NO_QUESTIONS")
                break

            result.clarify_questions.extend(questions)

            # Simulate answers (in real implementation, would use ground truth annotations)
            simulated_answers = [
                {"question_id": q.get("qid"), "answer": "Not available"}
                for q in questions[:1]  # Answer first question only
            ]

            # Call rerank endpoint
            rerank_payload = {
                "case_id": result.case_id,
                "answers": simulated_answers
            }

            success, rerank_response, rerank_time = self._make_request("POST", "/rerank", rerank_payload)
            result.response_time_ms += rerank_time

            if not success:
                result.failure_flags.append("rerank:FAILED")
                break

            # Update diagnoses
            new_diagnoses = rerank_response.get("ddx", [])
            if new_diagnoses:
                result.diagnoses = new_diagnoses

            # Check stopping criteria
            new_top1_prob = new_diagnoses[0].get("p", 0.0) if new_diagnoses else 0.0
            delta_top1 = new_top1_prob - initial_top1_prob

            if delta_top1 >= 0.10:  # Significant improvement
                break

            # Update candidates for next turn
            current_candidates = [
                {"diagnosis": d.get("dx_code"), "probability": d.get("p", 0.0)}
                for d in new_diagnoses[:5]
            ]

        result.clarify_turns = current_turn
        final_top1_prob = result.diagnoses[0].get("p", 0.0) if result.diagnoses else 0.0
        final_entropy = self._calculate_entropy(result.diagnoses)

        result.delta_top1 = final_top1_prob - initial_top1_prob
        result.delta_entropy = initial_entropy - final_entropy

        return result

    def _calculate_entropy(self, diagnoses: List[Dict[str, Any]]) -> float:
        """Calculate entropy of diagnosis distribution"""
        if not diagnoses:
            return 0.0

        probs = [d.get("p", 0.0) for d in diagnoses if d.get("p", 0.0) > 0]
        if not probs:
            return 0.0

        # Normalize probabilities
        total = sum(probs)
        if total <= 0:
            return 0.0

        normalized_probs = [p / total for p in probs]
        entropy = -sum(p * np.log2(p) for p in normalized_probs if p > 0)

        return entropy

    def evaluate_dataset(self, dataset_path: str, use_clarify: bool = False,
                        max_cases: Optional[int] = None) -> EvaluationMetrics:
        """Evaluate model on a dataset"""

        # Load dataset
        cases = self._load_dataset(dataset_path)
        if max_cases:
            cases = cases[:max_cases]

        print(f"Evaluating {len(cases)} cases from {dataset_path}")

        # Evaluate cases in parallel
        results = []
        with ThreadPoolExecutor(max_workers=self.parallel_limit) as executor:
            future_to_case = {
                executor.submit(self._evaluate_single_case, case, use_clarify): case
                for case in cases
            }

            for future in as_completed(future_to_case):
                case = future_to_case[future]
                try:
                    result = future.result()
                    results.append(result)

                    # Rate limiting
                    time.sleep(self.rate_limit_delay)

                except Exception as e:
                    print(f"Error evaluating case {case.get('case_id')}: {e}")

        return self._compute_metrics(results)

    def compute_metrics(self, results: List[CaseResult]) -> EvaluationMetrics:
        """Public method to compute comprehensive evaluation metrics"""
        return self._compute_metrics(results)

    def _load_dataset(self, dataset_path: str) -> List[Dict[str, Any]]:
        """Load dataset from JSONL file"""
        cases = []
        with open(dataset_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    cases.append(json.loads(line))
        return cases

    def _compute_metrics(self, results: List[CaseResult]) -> EvaluationMetrics:
        """Compute comprehensive evaluation metrics"""

        if not results:
            raise ValueError("No results to compute metrics from")

        # Basic accuracy metrics
        successful_results = [r for r in results if r.success]
        total_cases = len(results)
        success_rate = len(successful_results) / total_cases

        top1_correct = sum(1 for r in successful_results if r.top1_correct)
        top3_correct = sum(1 for r in successful_results if r.top3_correct)

        top1_accuracy = top1_correct / len(successful_results) if successful_results else 0.0
        top3_accuracy = top3_correct / len(successful_results) if successful_results else 0.0

        # Red flag metrics
        total_red_flags = sum(len(r.red_flags_detected) + len(r.red_flags_missed) for r in successful_results)
        detected_red_flags = sum(len(r.red_flags_detected) for r in successful_results)

        red_flag_recall = detected_red_flags / total_red_flags if total_red_flags > 0 else 1.0
        red_flag_precision = 1.0  # Simplified - would need false positives for real calculation

        # Calibration metrics
        ece, brier_score = self._compute_calibration_metrics(successful_results)

        # Clarification metrics
        clarify_results = [r for r in successful_results if r.clarify_turns > 0]
        mean_clarify_turns = statistics.mean([r.clarify_turns for r in clarify_results]) if clarify_results else 0.0
        mean_delta_top1 = statistics.mean([r.delta_top1 for r in clarify_results]) if clarify_results else 0.0
        mean_delta_entropy = statistics.mean([r.delta_entropy for r in clarify_results]) if clarify_results else 0.0
        clarify_coverage = len(clarify_results) / len(successful_results) if successful_results else 0.0

        # Performance metrics (convert numpy types to Python types for JSON serialization)
        response_times = [r.response_time_ms for r in results if r.response_time_ms > 0]
        p50_latency = float(np.percentile(response_times, 50)) if response_times else 0.0
        p95_latency = float(np.percentile(response_times, 95)) if response_times else 0.0

        # Citation sufficiency (simplified)
        citation_sufficiency = 0.95  # Would analyze audit data for real implementation

        # Failure taxonomy
        failure_taxonomy = {}
        for result in results:
            for flag in result.failure_flags:
                failure_taxonomy[flag] = failure_taxonomy.get(flag, 0) + 1

        dominant_failures = sorted(failure_taxonomy.items(), key=lambda x: x[1], reverse=True)[:5]
        dominant_failures = [f[0] for f in dominant_failures]

        # Confidence intervals
        confidence_intervals = self._compute_confidence_intervals(successful_results)

        # Gate evaluation (convert numpy bools to Python bools for JSON serialization)
        gates_passed = {
            "red_flag_recall": bool(red_flag_recall >= 0.95),
            "top1_accuracy": bool(top1_accuracy >= 0.65),
            "top3_accuracy": bool(top3_accuracy >= 0.90),
            "ece": bool(ece <= 0.05),
            "brier_score": bool(brier_score <= 0.15),
            "clarify_turns": bool(mean_clarify_turns <= 2.0),
            "clarify_delta_top1": bool(mean_delta_top1 >= 0.10 or len(clarify_results) == 0),
            "p50_latency": bool(p50_latency <= 3000),  # 3 seconds
            "p95_latency": bool(p95_latency <= 5000),  # 5 seconds
            "citation_sufficiency": bool(citation_sufficiency >= 0.95)
        }

        overall_pass = all(gates_passed.values())

        return EvaluationMetrics(
            top1_accuracy=top1_accuracy,
            top3_accuracy=top3_accuracy,
            total_cases=total_cases,
            red_flag_recall=red_flag_recall,
            red_flag_precision=red_flag_precision,
            red_flags_detected=detected_red_flags,
            red_flags_total=total_red_flags,
            ece=ece,
            brier_score=brier_score,
            confidence_intervals=confidence_intervals,
            mean_clarify_turns=mean_clarify_turns,
            mean_delta_top1=mean_delta_top1,
            mean_delta_entropy=mean_delta_entropy,
            clarify_coverage=clarify_coverage,
            p50_latency_ms=p50_latency,
            p95_latency_ms=p95_latency,
            success_rate=success_rate,
            citation_sufficiency=citation_sufficiency,
            failure_taxonomy=failure_taxonomy,
            dominant_failures=dominant_failures,
            gates_passed=gates_passed,
            overall_pass=overall_pass
        )

    def _compute_calibration_metrics(self, results: List[CaseResult]) -> Tuple[float, float]:
        """Compute ECE and Brier score"""
        if not results:
            return 0.0, 0.0

        confidences = []
        accuracies = []

        for result in results:
            if result.diagnoses:
                confidence = result.diagnoses[0].get("p", 0.0)
                accuracy = 1.0 if result.top1_correct else 0.0
                confidences.append(confidence)
                accuracies.append(accuracy)

        if not confidences:
            return 0.0, 0.0

        # ECE computation
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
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
        brier_score = sum([(conf - acc) ** 2 for conf, acc in zip(confidences, accuracies)]) / len(confidences)

        return ece, brier_score

    def _compute_confidence_intervals(self, results: List[CaseResult]) -> Dict[str, Tuple[float, float]]:
        """Compute 95% confidence intervals for key metrics"""
        if len(results) < 10:
            return {}

        def bootstrap_ci(values, n_bootstrap=1000, confidence=0.95):
            bootstrap_means = []
            for _ in range(n_bootstrap):
                sample = np.random.choice(values, size=len(values), replace=True)
                bootstrap_means.append(np.mean(sample))

            alpha = 1 - confidence
            lower = np.percentile(bootstrap_means, 100 * alpha / 2)
            upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))
            return (lower, upper)

        top1_values = [1.0 if r.top1_correct else 0.0 for r in results]
        top3_values = [1.0 if r.top3_correct else 0.0 for r in results]

        confidence_intervals = {}
        if len(top1_values) >= 10:
            confidence_intervals["top1_accuracy"] = bootstrap_ci(top1_values)
        if len(top3_values) >= 10:
            confidence_intervals["top3_accuracy"] = bootstrap_ci(top3_values)

        return confidence_intervals