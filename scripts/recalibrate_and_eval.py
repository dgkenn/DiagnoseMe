#!/usr/bin/env python3
"""
DiagnoseME Evaluation and Calibration Pipeline
Supports both API mode (server calls) and offline mode (precomputed predictions)
"""

import argparse
import json
import os
import sys
import time
import requests
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import brier_score_loss, log_loss
except ImportError:
    print("Warning: sklearn not available. Calibration features limited.")
    IsotonicRegression = None
    LogisticRegression = None


@dataclass
class CaseResult:
    """Individual case evaluation results"""
    case_id: str
    gold_dx: str
    predicted_ddx: List[Dict[str, Any]]
    top1_correct: bool
    top3_correct: bool
    prob_gold: float
    conformal_contains_gold: bool
    conformal_set_size: int
    calibrated_prob_gold: Optional[float] = None


@dataclass
class CalibrationMetrics:
    """Calibration performance metrics"""
    ece_equal: float
    ece_quantile: float
    brier_score: float
    log_loss: float
    reliability_points: List[Dict[str, float]]


@dataclass
class EvaluationSummary:
    """Overall evaluation summary"""
    top1_accuracy: float
    top3_accuracy: float
    mean_prob_gold: float
    conformal_coverage: float
    mean_conformal_set_size: float
    safety_recall_at_3: float
    calibration: CalibrationMetrics


class DiagnoseMEEvaluator:
    """Main evaluation and calibration class"""

    def __init__(self, base_url: str = "http://127.0.0.1:8010", token: str = None):
        self.base_url = base_url.rstrip('/')
        self.token = token
        self.headers = {}
        if token:
            self.headers['Authorization'] = f'Bearer {token}'

        # Define safety-critical diagnoses (red flags)
        self.safety_diagnoses = {
            'acs_mi', 'aortic_dissection', 'pe', 'pneumothorax',
            'tamponade', 'boerhaave'
        }

        # All valid diagnoses
        self.all_diagnoses = {
            'acs_mi', 'pe', 'aortic_dissection', 'pneumothorax', 'gerd',
            'costochondritis', 'pericarditis', 'myocarditis', 'vasospastic_angina',
            'takotsubo', 'pneumonia', 'anxiety', 'tamponade', 'boerhaave'
        }

    def load_evaluation_set(self, eval_path: str) -> List[Dict]:
        """Load evaluation cases from JSONL file"""
        cases = []
        with open(eval_path, 'r') as f:
            for line in f:
                case = json.loads(line.strip())
                cases.append(case)
        return cases

    def call_api_endpoint(self, endpoint: str, data: Dict) -> Dict:
        """Make API call with error handling"""
        url = f"{self.base_url}{endpoint}"

        try:
            response = requests.post(
                url,
                json=data,
                headers=self.headers,
                timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"API call failed for {endpoint}: {e}")
            return {}

    def evaluate_case_api_mode(self, case: Dict) -> Optional[CaseResult]:
        """Evaluate single case using API calls"""
        case_id = case['case_id']
        gold_dx = case['gold_dx']

        try:
            # Reset case
            reset_response = self.call_api_endpoint('/case/reset', {})
            if not reset_response:
                return None

            # Prepare case data
            case_data = {
                'complaint': 'chest_pain',
                'presentation': case['presentation'],
                'adults_only': True,
                'include_reasoning': True
            }

            # Add optional fields if available
            for field in ['ecg_text', 'labs_text', 'imaging_text', 'vitals_text']:
                if case.get(field):
                    case_data[field] = case[field]

            # Get differential diagnosis
            ddx_response = self.call_api_endpoint('/ddx', case_data)
            if not ddx_response or 'final_output' not in ddx_response:
                return None

            final_output = ddx_response['final_output']
            ddx_list = final_output.get('ddx', [])

            # Check if clarification is needed (simplified logic)
            max_prob = max([dx.get('prob', 0) for dx in ddx_list]) if ddx_list else 0
            if max_prob < 0.7 and len(ddx_list) > 3:  # Low confidence trigger
                # Perform clarification
                clarify_data = {
                    'clarify_request': 'Can you provide more details about the pain characteristics?'
                }
                clarify_response = self.call_api_endpoint('/clarify', clarify_data)

                if clarify_response:
                    rerank_response = self.call_api_endpoint('/rerank', {})
                    if rerank_response and 'final_output' in rerank_response:
                        final_output = rerank_response['final_output']
                        ddx_list = final_output.get('ddx', [])

            # Calculate metrics
            top1_correct = len(ddx_list) > 0 and ddx_list[0].get('dx_code') == gold_dx
            top3_correct = any(dx.get('dx_code') == gold_dx for dx in ddx_list[:3])

            # Find probability assigned to gold diagnosis
            prob_gold = 0.0
            for dx in ddx_list:
                if dx.get('dx_code') == gold_dx:
                    prob_gold = round(dx.get('prob', 0.0), 3)  # 3 d.p. serialization
                    break

            # Conformal prediction (simplified - use top predictions as conformal set)
            conformal_set = ddx_list[:3]  # Assume top 3 as conformal set
            conformal_contains_gold = any(dx.get('dx_code') == gold_dx for dx in conformal_set)

            return CaseResult(
                case_id=case_id,
                gold_dx=gold_dx,
                predicted_ddx=ddx_list,
                top1_correct=top1_correct,
                top3_correct=top3_correct,
                prob_gold=prob_gold,
                conformal_contains_gold=conformal_contains_gold,
                conformal_set_size=len(conformal_set)
            )

        except Exception as e:
            print(f"Error evaluating case {case_id}: {e}")
            return None

    def evaluate_offline_mode(self, cases: List[Dict], predictions_path: str) -> List[CaseResult]:
        """Evaluate using precomputed predictions"""
        with open(predictions_path, 'r') as f:
            predictions = json.load(f)

        results = []
        for i, case in enumerate(cases):
            if i >= len(predictions):
                break

            case_id = case['case_id']
            gold_dx = case['gold_dx']
            ddx_list = predictions[i]

            # Ensure probabilities are rounded to 3 d.p.
            for dx in ddx_list:
                if 'prob' in dx:
                    dx['prob'] = round(dx['prob'], 3)

            top1_correct = len(ddx_list) > 0 and ddx_list[0].get('dx_code') == gold_dx
            top3_correct = any(dx.get('dx_code') == gold_dx for dx in ddx_list[:3])

            prob_gold = 0.0
            for dx in ddx_list:
                if dx.get('dx_code') == gold_dx:
                    prob_gold = dx.get('prob', 0.0)
                    break

            conformal_set = ddx_list[:3]
            conformal_contains_gold = any(dx.get('dx_code') == gold_dx for dx in conformal_set)

            results.append(CaseResult(
                case_id=case_id,
                gold_dx=gold_dx,
                predicted_ddx=ddx_list,
                top1_correct=top1_correct,
                top3_correct=top3_correct,
                prob_gold=prob_gold,
                conformal_contains_gold=conformal_contains_gold,
                conformal_set_size=len(conformal_set)
            ))

        return results

    def calculate_calibration_metrics(self, results: List[CaseResult], n_bins: int = 15) -> CalibrationMetrics:
        """Calculate calibration metrics including ECE"""

        # Extract probabilities and binary outcomes
        probs = []
        outcomes = []
        for result in results:
            probs.append(result.prob_gold)
            outcomes.append(1.0 if result.top1_correct else 0.0)

        probs = np.array(probs)
        outcomes = np.array(outcomes)

        # ECE with equal-width bins
        ece_equal = self._calculate_ece(probs, outcomes, n_bins, method='equal_width')

        # ECE with quantile bins (ensure minimum cases per bin)
        min_cases_per_bin = 20
        if len(results) >= min_cases_per_bin * 5:  # At least 5 meaningful bins
            ece_quantile = self._calculate_ece(probs, outcomes, n_bins, method='quantile')
        else:
            ece_quantile = ece_equal  # Fallback

        # Brier score and log loss
        brier = float(np.mean((probs - outcomes) ** 2))

        # Log loss (handle edge cases)
        epsilon = 1e-15
        probs_clipped = np.clip(probs, epsilon, 1 - epsilon)
        logloss = float(-np.mean(outcomes * np.log(probs_clipped) + (1 - outcomes) * np.log(1 - probs_clipped)))

        # Reliability diagram points
        reliability_points = self._get_reliability_points(probs, outcomes, n_bins)

        return CalibrationMetrics(
            ece_equal=round(ece_equal, 4),
            ece_quantile=round(ece_quantile, 4),
            brier_score=round(brier, 4),
            log_loss=round(logloss, 4),
            reliability_points=reliability_points
        )

    def _calculate_ece(self, probs: np.ndarray, outcomes: np.ndarray, n_bins: int, method: str) -> float:
        """Calculate Expected Calibration Error"""
        if method == 'equal_width':
            bin_edges = np.linspace(0, 1, n_bins + 1)
        else:  # quantile
            bin_edges = np.quantile(probs, np.linspace(0, 1, n_bins + 1))
            bin_edges[0] = 0.0
            bin_edges[-1] = 1.0

        ece = 0.0
        total_samples = len(probs)

        for i in range(n_bins):
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
            if i == n_bins - 1:  # Include right edge for last bin
                mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])

            if np.sum(mask) > 0:
                bin_accuracy = np.mean(outcomes[mask])
                bin_confidence = np.mean(probs[mask])
                bin_weight = np.sum(mask) / total_samples
                ece += bin_weight * abs(bin_accuracy - bin_confidence)

        return ece

    def _get_reliability_points(self, probs: np.ndarray, outcomes: np.ndarray, n_bins: int) -> List[Dict[str, float]]:
        """Get reliability diagram points"""
        bin_edges = np.linspace(0, 1, n_bins + 1)
        points = []

        for i in range(n_bins):
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
            if i == n_bins - 1:
                mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])

            if np.sum(mask) > 0:
                bin_center = (bin_edges[i] + bin_edges[i + 1]) / 2
                mean_predicted = float(np.mean(probs[mask]))
                empirical_accuracy = float(np.mean(outcomes[mask]))
                count = int(np.sum(mask))

                points.append({
                    'bin_center': round(bin_center, 3),
                    'mean_predicted': round(mean_predicted, 3),
                    'empirical_accuracy': round(empirical_accuracy, 3),
                    'count': count
                })

        return points

    def calculate_safety_recall(self, results: List[CaseResult]) -> float:
        """Calculate recall@3 for safety-critical diagnoses"""
        safety_cases = [r for r in results if r.gold_dx in self.safety_diagnoses]
        if not safety_cases:
            return 1.0  # No safety cases to evaluate

        correct_at_3 = sum(1 for r in safety_cases if r.top3_correct)
        return correct_at_3 / len(safety_cases)

    def run_evaluation(self, eval_set_path: str, output_dir: str, mode: str = 'api',
                      predictions_path: str = None) -> EvaluationSummary:
        """Run complete evaluation pipeline"""

        # Load evaluation cases
        cases = self.load_evaluation_set(eval_set_path)
        print(f"Loaded {len(cases)} evaluation cases")

        # Run evaluation
        if mode == 'api':
            print("Running API mode evaluation...")
            results = []
            for i, case in enumerate(cases):
                print(f"Evaluating case {i+1}/{len(cases)}: {case['case_id']}")
                result = self.evaluate_case_api_mode(case)
                if result:
                    results.append(result)
                time.sleep(0.5)  # Rate limiting
        else:
            print("Running offline mode evaluation...")
            if not predictions_path:
                raise ValueError("predictions_path required for offline mode")
            results = self.evaluate_offline_mode(cases, predictions_path)

        print(f"Successfully evaluated {len(results)} cases")

        # Calculate metrics
        top1_accuracy = sum(r.top1_correct for r in results) / len(results)
        top3_accuracy = sum(r.top3_correct for r in results) / len(results)
        mean_prob_gold = sum(r.prob_gold for r in results) / len(results)
        conformal_coverage = sum(r.conformal_contains_gold for r in results) / len(results)
        mean_conformal_set_size = sum(r.conformal_set_size for r in results) / len(results)
        safety_recall = self.calculate_safety_recall(results)

        # Calculate calibration metrics
        calibration = self.calculate_calibration_metrics(results)

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Save detailed results
        final_evaluation = {
            'metadata': {
                'datetime_utc': datetime.utcnow().isoformat(),
                'eval_set': eval_set_path,
                'mode': mode,
                'total_cases': len(results)
            },
            'cases': [asdict(r) for r in results],
            'summary': {
                'top1_accuracy': round(top1_accuracy, 3),
                'top3_accuracy': round(top3_accuracy, 3),
                'mean_prob_gold': round(mean_prob_gold, 3),
                'conformal_coverage': round(conformal_coverage, 3),
                'mean_conformal_set_size': round(mean_conformal_set_size, 3),
                'safety_recall_at_3': round(safety_recall, 3)
            }
        }

        with open(f"{output_dir}/final_evaluation.json", 'w') as f:
            json.dump(final_evaluation, f, indent=2)

        # Save calibration summary
        with open(f"{output_dir}/calibration_summary.json", 'w') as f:
            json.dump(asdict(calibration), f, indent=2)

        print(f"Results saved to {output_dir}/")
        print(f"Top-1 Accuracy: {top1_accuracy:.3f}")
        print(f"Top-3 Accuracy: {top3_accuracy:.3f}")
        print(f"Safety Recall@3: {safety_recall:.3f}")
        print(f"ECE (equal): {calibration.ece_equal:.4f}")
        print(f"Brier Score: {calibration.brier_score:.4f}")

        return EvaluationSummary(
            top1_accuracy=top1_accuracy,
            top3_accuracy=top3_accuracy,
            mean_prob_gold=mean_prob_gold,
            conformal_coverage=conformal_coverage,
            mean_conformal_set_size=mean_conformal_set_size,
            safety_recall_at_3=safety_recall,
            calibration=calibration
        )


def main():
    parser = argparse.ArgumentParser(description='DiagnoseME Evaluation and Calibration')
    parser.add_argument('--eval_set', required=True, help='Path to evaluation JSONL file')
    parser.add_argument('--calibration', default='class_conditional', help='Calibration method')
    parser.add_argument('--conformal', type=float, default=0.05, help='Conformal coverage level')
    parser.add_argument('--complaint', default='chest_pain', help='Medical complaint')
    parser.add_argument('--adults_only', type=bool, default=True, help='Adults only filter')
    parser.add_argument('--out', required=True, help='Output directory')
    parser.add_argument('--mode', default='api', choices=['api', 'offline'], help='Evaluation mode')
    parser.add_argument('--base', default='http://127.0.0.1:8010', help='Base URL for API mode')
    parser.add_argument('--token', help='Authentication token')
    parser.add_argument('--predictions', help='Path to predictions file (offline mode)')

    args = parser.parse_args()

    evaluator = DiagnoseMEEvaluator(base_url=args.base, token=args.token)

    try:
        summary = evaluator.run_evaluation(
            eval_set_path=args.eval_set,
            output_dir=args.out,
            mode=args.mode,
            predictions_path=args.predictions
        )
        print("Evaluation completed successfully!")

    except Exception as e:
        print(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()