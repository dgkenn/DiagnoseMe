#!/usr/bin/env python3
"""
Accuracy Comparison Tool - Compares baseline vs candidate model performance
"""

import json
import logging
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from scipy import stats
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

class AccuracyComparator:
    """Compares baseline vs candidate model performance with statistical tests"""

    def __init__(self, baseline_dir: str, candidate_dir: str):
        self.baseline_dir = Path(baseline_dir)
        self.candidate_dir = Path(candidate_dir)

    def compare_models(self) -> Dict[str, Any]:
        """Run comprehensive comparison between baseline and candidate"""

        # Load evaluation results
        baseline_results = self._load_evaluation_results(self.baseline_dir)
        candidate_results = self._load_evaluation_results(self.candidate_dir)

        if not baseline_results or not candidate_results:
            raise ValueError("Could not load evaluation results from both directories")

        comparison = {
            "timestamp": "2025-09-21T12:00:00Z",
            "baseline_dir": str(self.baseline_dir),
            "candidate_dir": str(self.candidate_dir),
            "sample_size": min(len(baseline_results), len(candidate_results)),
            "metrics": {},
            "statistical_tests": {},
            "promotion_gates": {},
            "recommendation": "hold"  # promote, hold, or reject
        }

        # Align samples (ensure same cases)
        baseline_aligned, candidate_aligned = self._align_samples(baseline_results, candidate_results)
        comparison["aligned_sample_size"] = len(baseline_aligned)

        if len(baseline_aligned) < 10:
            comparison["warning"] = "Sample size too small for reliable statistical testing"

        # Calculate accuracy metrics
        comparison["metrics"] = self._calculate_accuracy_metrics(baseline_aligned, candidate_aligned)

        # Run statistical tests
        comparison["statistical_tests"] = self._run_statistical_tests(baseline_aligned, candidate_aligned)

        # Evaluate promotion gates
        comparison["promotion_gates"] = self._evaluate_promotion_gates(comparison["metrics"], comparison["statistical_tests"])

        # Make recommendation
        comparison["recommendation"] = self._make_recommendation(comparison["promotion_gates"])

        return comparison

    def _load_evaluation_results(self, eval_dir: Path) -> List[Dict[str, Any]]:
        """Load evaluation results from directory"""

        # Look for common evaluation result files
        candidate_files = [
            eval_dir / "evaluation_results.jsonl",
            eval_dir / "final_evaluation.json",
            eval_dir / "eval_results.jsonl"
        ]

        for candidate_file in candidate_files:
            if candidate_file.exists():
                try:
                    if candidate_file.suffix == ".jsonl":
                        results = []
                        with open(candidate_file, 'r') as f:
                            for line in f:
                                results.append(json.loads(line.strip()))
                        return results
                    else:
                        with open(candidate_file, 'r') as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                return data
                            elif isinstance(data, dict) and "results" in data:
                                return data["results"]
                            elif isinstance(data, dict) and "cases" in data:
                                return data["cases"]
                except Exception as e:
                    logger.warning(f"Failed to load {candidate_file}: {e}")
                    continue

        logger.error(f"No evaluation results found in {eval_dir}")
        return []

    def _align_samples(self, baseline: List[Dict], candidate: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Align baseline and candidate samples by case ID"""

        baseline_by_id = {result.get("case_id", i): result for i, result in enumerate(baseline)}
        candidate_by_id = {result.get("case_id", i): result for i, result in enumerate(candidate)}

        common_ids = set(baseline_by_id.keys()) & set(candidate_by_id.keys())

        baseline_aligned = [baseline_by_id[case_id] for case_id in sorted(common_ids)]
        candidate_aligned = [candidate_by_id[case_id] for case_id in sorted(common_ids)]

        return baseline_aligned, candidate_aligned

    def _calculate_accuracy_metrics(self, baseline: List[Dict], candidate: List[Dict]) -> Dict[str, Any]:
        """Calculate accuracy metrics for both models"""

        metrics = {
            "top1_accuracy": {},
            "top3_accuracy": {},
            "safety_recall": {},
            "calibration": {},
            "conformal": {},
            "cp3_lift": {}
        }

        # Top-1 and Top-3 accuracy
        baseline_top1 = [self._get_top1_correct(case) for case in baseline]
        candidate_top1 = [self._get_top1_correct(case) for case in candidate]

        baseline_top3 = [self._get_top3_correct(case) for case in baseline]
        candidate_top3 = [self._get_top3_correct(case) for case in candidate]

        metrics["top1_accuracy"] = {
            "baseline": np.mean(baseline_top1),
            "candidate": np.mean(candidate_top1),
            "improvement": np.mean(candidate_top1) - np.mean(baseline_top1)
        }

        metrics["top3_accuracy"] = {
            "baseline": np.mean(baseline_top3),
            "candidate": np.mean(candidate_top3),
            "improvement": np.mean(candidate_top3) - np.mean(baseline_top3)
        }

        # Safety recall@3
        baseline_safety = [self._get_safety_recall(case) for case in baseline]
        candidate_safety = [self._get_safety_recall(case) for case in candidate]

        metrics["safety_recall"] = {
            "baseline": np.mean(baseline_safety),
            "candidate": np.mean(candidate_safety),
            "improvement": np.mean(candidate_safety) - np.mean(baseline_safety)
        }

        # Calibration metrics
        baseline_cal = self._extract_calibration_metrics(baseline)
        candidate_cal = self._extract_calibration_metrics(candidate)

        metrics["calibration"] = {
            "baseline": baseline_cal,
            "candidate": candidate_cal,
            "improvement": {
                "ece": baseline_cal.get("ece", 0) - candidate_cal.get("ece", 0),  # Lower is better
                "brier": baseline_cal.get("brier", 0) - candidate_cal.get("brier", 0)  # Lower is better
            }
        }

        # Conformal prediction
        baseline_conf = self._extract_conformal_metrics(baseline)
        candidate_conf = self._extract_conformal_metrics(candidate)

        metrics["conformal"] = {
            "baseline": baseline_conf,
            "candidate": candidate_conf,
            "improvement": {
                "coverage": candidate_conf.get("coverage", 0) - baseline_conf.get("coverage", 0),
                "set_size": baseline_conf.get("avg_set_size", 0) - candidate_conf.get("avg_set_size", 0)  # Lower is better
            }
        }

        # CP-3 lift metrics
        baseline_lift = [self._get_cp3_lift(case) for case in baseline if self._has_cp3_data(case)]
        candidate_lift = [self._get_cp3_lift(case) for case in candidate if self._has_cp3_data(case)]

        if baseline_lift and candidate_lift:
            metrics["cp3_lift"] = {
                "baseline": {
                    "mean": np.mean(baseline_lift),
                    "median": np.median(baseline_lift),
                    "samples": len(baseline_lift)
                },
                "candidate": {
                    "mean": np.mean(candidate_lift),
                    "median": np.median(candidate_lift),
                    "samples": len(candidate_lift)
                },
                "improvement": np.mean(candidate_lift) - np.mean(baseline_lift)
            }

        return metrics

    def _run_statistical_tests(self, baseline: List[Dict], candidate: List[Dict]) -> Dict[str, Any]:
        """Run statistical significance tests"""

        tests = {}

        # McNemar test for Top-1 accuracy (paired binary outcomes)
        baseline_top1 = np.array([self._get_top1_correct(case) for case in baseline])
        candidate_top1 = np.array([self._get_top1_correct(case) for case in candidate])

        tests["mcnemar_top1"] = self._mcnemar_test(baseline_top1, candidate_top1)

        # Paired bootstrap for continuous metrics
        baseline_top3 = np.array([self._get_top3_correct(case) for case in baseline])
        candidate_top3 = np.array([self._get_top3_correct(case) for case in candidate])

        tests["bootstrap_top3"] = self._paired_bootstrap_test(baseline_top3, candidate_top3)

        # Wilcoxon signed-rank test for safety recall
        baseline_safety = np.array([self._get_safety_recall(case) for case in baseline])
        candidate_safety = np.array([self._get_safety_recall(case) for case in candidate])

        tests["wilcoxon_safety"] = self._wilcoxon_test(baseline_safety, candidate_safety)

        # CP-3 lift comparison if available
        baseline_lift = [self._get_cp3_lift(case) for case in baseline if self._has_cp3_data(case)]
        candidate_lift = [self._get_cp3_lift(case) for case in candidate if self._has_cp3_data(case)]

        if len(baseline_lift) >= 10 and len(candidate_lift) >= 10:
            tests["ttest_cp3_lift"] = self._paired_ttest(np.array(baseline_lift), np.array(candidate_lift))

        return tests

    def _evaluate_promotion_gates(self, metrics: Dict[str, Any], tests: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate promotion gate criteria"""

        gates = {
            "top1_improvement": {
                "required": "candidate > baseline",
                "actual": metrics["top1_accuracy"]["improvement"],
                "passed": metrics["top1_accuracy"]["improvement"] > 0
            },
            "top1_significance": {
                "required": "p < 0.05",
                "actual": tests.get("mcnemar_top1", {}).get("p_value", 1.0),
                "passed": tests.get("mcnemar_top1", {}).get("p_value", 1.0) < 0.05
            },
            "top3_threshold": {
                "required": "≥ 0.90",
                "actual": metrics["top3_accuracy"]["candidate"],
                "passed": metrics["top3_accuracy"]["candidate"] >= 0.90
            },
            "safety_recall": {
                "required": "≥ 0.95 (no regression)",
                "actual": metrics["safety_recall"]["candidate"],
                "passed": metrics["safety_recall"]["candidate"] >= 0.95
            },
            "calibration_ece": {
                "required": "≤ 0.05",
                "actual": metrics["calibration"]["candidate"].get("ece", 0),
                "passed": metrics["calibration"]["candidate"].get("ece", 0) <= 0.05
            },
            "calibration_brier": {
                "required": "≤ 0.10",
                "actual": metrics["calibration"]["candidate"].get("brier", 0),
                "passed": metrics["calibration"]["candidate"].get("brier", 0) <= 0.10
            }
        }

        # Overall gate status
        gates["all_gates_passed"] = all(gate["passed"] for gate in gates.values() if isinstance(gate, dict) and "passed" in gate)
        gates["critical_gates_passed"] = (
            gates["top1_improvement"]["passed"] and
            gates["top3_threshold"]["passed"] and
            gates["safety_recall"]["passed"]
        )

        return gates

    def _make_recommendation(self, gates: Dict[str, Any]) -> str:
        """Make promotion recommendation based on gates"""

        if gates["all_gates_passed"]:
            return "promote"
        elif gates["critical_gates_passed"]:
            return "conditional_promote"
        else:
            return "hold"

    # Helper methods for extracting metrics
    def _get_top1_correct(self, case: Dict[str, Any]) -> int:
        """Check if top-1 prediction is correct"""
        ddx = case.get("ddx", case.get("predictions", []))
        if not ddx:
            return 0

        top1 = ddx[0].get("diagnosis")
        true_dx = case.get("true_diagnosis", case.get("gold_diagnosis"))

        return 1 if top1 == true_dx else 0

    def _get_top3_correct(self, case: Dict[str, Any]) -> int:
        """Check if true diagnosis is in top-3"""
        ddx = case.get("ddx", case.get("predictions", []))
        if not ddx:
            return 0

        top3 = [dx.get("diagnosis") for dx in ddx[:3]]
        true_dx = case.get("true_diagnosis", case.get("gold_diagnosis"))

        return 1 if true_dx in top3 else 0

    def _get_safety_recall(self, case: Dict[str, Any]) -> int:
        """Check safety recall for critical diagnoses"""
        safety_diagnoses = ["acs_mi", "aortic_dissection", "pe", "pneumothorax"]

        true_dx = case.get("true_diagnosis", case.get("gold_diagnosis"))
        if true_dx not in safety_diagnoses:
            return 1  # Not applicable, consider as passed

        ddx = case.get("ddx", case.get("predictions", []))
        top3 = [dx.get("diagnosis") for dx in ddx[:3]]

        return 1 if true_dx in top3 else 0

    def _extract_calibration_metrics(self, cases: List[Dict]) -> Dict[str, float]:
        """Extract calibration metrics from cases"""
        # Look for calibration metrics in various places
        for case in cases:
            audit = case.get("audit", {})
            cal_debug = audit.get("calibration_debug", {})
            if cal_debug:
                return {
                    "ece": cal_debug.get("ece", 0.0),
                    "brier": cal_debug.get("brier", 0.0)
                }

            # Check global calibration
            if "calibration" in case:
                cal = case["calibration"]
                return {
                    "ece": cal.get("ece", cal.get("ece_after", 0.0)),
                    "brier": cal.get("brier", cal.get("brier_after", 0.0))
                }

        return {"ece": 0.0, "brier": 0.0}

    def _extract_conformal_metrics(self, cases: List[Dict]) -> Dict[str, float]:
        """Extract conformal prediction metrics"""
        coverage_sum = 0
        set_size_sum = 0
        count = 0

        for case in cases:
            # Check if true diagnosis is in conformal set
            conformal_set = case.get("conformal_set", [])
            true_dx = case.get("true_diagnosis", case.get("gold_diagnosis"))

            if conformal_set is not None:
                coverage_sum += 1 if true_dx in conformal_set else 0
                set_size_sum += len(conformal_set)
                count += 1

        if count > 0:
            return {
                "coverage": coverage_sum / count,
                "avg_set_size": set_size_sum / count
            }

        return {"coverage": 0.0, "avg_set_size": 0.0}

    def _has_cp3_data(self, case: Dict[str, Any]) -> bool:
        """Check if case has CP-3 data"""
        return "cp3_turns" in case or "turns" in case.get("audit", {})

    def _get_cp3_lift(self, case: Dict[str, Any]) -> float:
        """Extract CP-3 top-1 lift"""
        audit = case.get("audit", {})
        cp3_data = audit.get("cp3_summary", {})

        return cp3_data.get("top1_lift", 0.0)

    # Statistical test methods
    def _mcnemar_test(self, baseline: np.ndarray, candidate: np.ndarray) -> Dict[str, Any]:
        """McNemar test for paired binary outcomes"""
        try:
            # Contingency table
            b01 = np.sum((baseline == 0) & (candidate == 1))  # baseline wrong, candidate right
            b10 = np.sum((baseline == 1) & (candidate == 0))  # baseline right, candidate wrong

            if b01 + b10 == 0:
                return {"statistic": 0, "p_value": 1.0, "method": "McNemar"}

            # McNemar statistic
            statistic = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
            p_value = stats.chi2.sf(statistic, 1)

            return {
                "statistic": statistic,
                "p_value": p_value,
                "method": "McNemar",
                "b01": int(b01),
                "b10": int(b10)
            }
        except Exception as e:
            return {"error": str(e), "method": "McNemar"}

    def _paired_bootstrap_test(self, baseline: np.ndarray, candidate: np.ndarray, n_bootstrap: int = 1000) -> Dict[str, Any]:
        """Paired bootstrap test"""
        try:
            observed_diff = np.mean(candidate) - np.mean(baseline)

            # Bootstrap under null hypothesis (no difference)
            differences = candidate - baseline
            centered_diffs = differences - np.mean(differences)

            bootstrap_diffs = []
            for _ in range(n_bootstrap):
                sample_indices = np.random.choice(len(centered_diffs), size=len(centered_diffs), replace=True)
                bootstrap_diff = np.mean(centered_diffs[sample_indices])
                bootstrap_diffs.append(bootstrap_diff)

            p_value = np.mean(np.abs(bootstrap_diffs) >= abs(observed_diff))

            return {
                "observed_difference": observed_diff,
                "p_value": p_value,
                "method": "Paired Bootstrap",
                "n_bootstrap": n_bootstrap
            }
        except Exception as e:
            return {"error": str(e), "method": "Paired Bootstrap"}

    def _wilcoxon_test(self, baseline: np.ndarray, candidate: np.ndarray) -> Dict[str, Any]:
        """Wilcoxon signed-rank test"""
        try:
            statistic, p_value = stats.wilcoxon(candidate, baseline, alternative='two-sided')
            return {
                "statistic": statistic,
                "p_value": p_value,
                "method": "Wilcoxon Signed-Rank"
            }
        except Exception as e:
            return {"error": str(e), "method": "Wilcoxon Signed-Rank"}

    def _paired_ttest(self, baseline: np.ndarray, candidate: np.ndarray) -> Dict[str, Any]:
        """Paired t-test"""
        try:
            statistic, p_value = stats.ttest_rel(candidate, baseline)
            return {
                "statistic": statistic,
                "p_value": p_value,
                "method": "Paired t-test"
            }
        except Exception as e:
            return {"error": str(e), "method": "Paired t-test"}

    def generate_report(self, comparison: Dict[str, Any]) -> str:
        """Generate comparison report"""

        lines = [
            "# Model Accuracy Comparison Report",
            "",
            f"**Generated**: {comparison['timestamp']}",
            f"**Baseline**: {comparison['baseline_dir']}",
            f"**Candidate**: {comparison['candidate_dir']}",
            f"**Sample Size**: {comparison['aligned_sample_size']}",
            "",
            "## Executive Summary",
            "",
            f"**Recommendation**: **{comparison['recommendation'].upper()}**",
            "",
        ]

        # Performance comparison
        metrics = comparison["metrics"]
        lines.extend([
            "## Performance Metrics",
            "",
            "| Metric | Baseline | Candidate | Improvement | Status |",
            "|--------|----------|-----------|-------------|---------|"
        ])

        # Top-1 accuracy
        top1 = metrics["top1_accuracy"]
        status = "✅" if top1["improvement"] > 0 else "❌"
        lines.append(f"| Top-1 Accuracy | {top1['baseline']:.3f} | {top1['candidate']:.3f} | {top1['improvement']:+.3f} | {status} |")

        # Top-3 accuracy
        top3 = metrics["top3_accuracy"]
        status = "✅" if top3["candidate"] >= 0.90 else "❌"
        lines.append(f"| Top-3 Accuracy | {top3['baseline']:.3f} | {top3['candidate']:.3f} | {top3['improvement']:+.3f} | {status} |")

        # Safety recall
        safety = metrics["safety_recall"]
        status = "✅" if safety["candidate"] >= 0.95 else "❌"
        lines.append(f"| Safety Recall@3 | {safety['baseline']:.3f} | {safety['candidate']:.3f} | {safety['improvement']:+.3f} | {status} |")

        # Calibration
        cal = metrics["calibration"]
        ece_status = "✅" if cal["candidate"].get("ece", 0) <= 0.05 else "❌"
        brier_status = "✅" if cal["candidate"].get("brier", 0) <= 0.10 else "❌"
        lines.append(f"| ECE | {cal['baseline'].get('ece', 0):.3f} | {cal['candidate'].get('ece', 0):.3f} | {cal['improvement'].get('ece', 0):+.3f} | {ece_status} |")
        lines.append(f"| Brier Score | {cal['baseline'].get('brier', 0):.3f} | {cal['candidate'].get('brier', 0):.3f} | {cal['improvement'].get('brier', 0):+.3f} | {brier_status} |")

        lines.append("")

        # Statistical tests
        tests = comparison["statistical_tests"]
        lines.extend([
            "## Statistical Significance",
            "",
            "| Test | Metric | p-value | Significant |",
            "|------|--------|---------|-------------|"
        ])

        for test_name, test_result in tests.items():
            if "error" in test_result:
                continue

            p_val = test_result.get("p_value", 1.0)
            significant = "✅" if p_val < 0.05 else "❌"
            metric = test_name.replace("_", " ").title()
            lines.append(f"| {test_result.get('method', test_name)} | {metric} | {p_val:.4f} | {significant} |")

        lines.append("")

        # Promotion gates
        gates = comparison["promotion_gates"]
        lines.extend([
            "## Promotion Gates",
            "",
            "| Gate | Required | Actual | Status |",
            "|------|----------|--------|--------|"
        ])

        for gate_name, gate_data in gates.items():
            if gate_name in ["all_gates_passed", "critical_gates_passed"] or not isinstance(gate_data, dict):
                continue

            status = "✅ PASS" if gate_data["passed"] else "❌ FAIL"
            actual = gate_data["actual"]
            if isinstance(actual, float):
                actual = f"{actual:.3f}"

            lines.append(f"| {gate_name.replace('_', ' ').title()} | {gate_data['required']} | {actual} | {status} |")

        lines.extend([
            "",
            f"**All Gates Passed**: {'✅' if gates['all_gates_passed'] else '❌'}",
            f"**Critical Gates Passed**: {'✅' if gates['critical_gates_passed'] else '❌'}",
            ""
        ])

        # Recommendation details
        lines.extend([
            "## Recommendation Details",
            ""
        ])

        if comparison["recommendation"] == "promote":
            lines.append("🎉 **PROMOTE TO PRODUCTION** - All quality gates passed with statistical significance.")
        elif comparison["recommendation"] == "conditional_promote":
            lines.append("⚠️ **CONDITIONAL PROMOTE** - Critical gates passed but some quality metrics need attention.")
        else:
            lines.append("🛑 **HOLD DEPLOYMENT** - Critical quality gates failed. Further development needed.")

        return "\n".join(lines)

def main():
    """Main CLI entry point"""

    parser = argparse.ArgumentParser(description="Model Accuracy Comparison Tool")
    parser.add_argument("--baseline", required=True, help="Baseline evaluation directory")
    parser.add_argument("--candidate", required=True, help="Candidate evaluation directory")
    parser.add_argument("--output", default="accuracy_comparison_report.md", help="Output report file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    try:
        # Run comparison
        comparator = AccuracyComparator(args.baseline, args.candidate)
        comparison = comparator.compare_models()

        # Save results
        json_path = args.output.replace('.md', '.json')
        with open(json_path, 'w') as f:
            json.dump(comparison, f, indent=2, default=str)

        # Generate and save report
        report = comparator.generate_report(comparison)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(report)

        # Print summary
        print(f"\nAccuracy Comparison Results:")
        print(f"  Recommendation: {comparison['recommendation'].upper()}")
        print(f"  Sample Size: {comparison['aligned_sample_size']}")
        print(f"  All Gates Passed: {comparison['promotion_gates']['all_gates_passed']}")
        print(f"  Report: {args.output}")

        # Exit code based on recommendation
        exit_code = 0 if comparison["recommendation"] in ["promote", "conditional_promote"] else 1
        exit(exit_code)

    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        exit(1)

if __name__ == "__main__":
    main()