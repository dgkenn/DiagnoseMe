#!/usr/bin/env python3
"""
Artifact Checks - Validates evidence artifacts and configuration files
"""

import json
import yaml
import pandas as pd
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

try:
    from .validators import ValidationResult, E2EValidators
except ImportError:
    from validators import ValidationResult, E2EValidators

logger = logging.getLogger(__name__)

class ArtifactChecker:
    """Validates DiagnoseME artifacts and configuration files"""

    def __init__(self, artifacts_dir: str, config: Dict[str, Any]):
        self.artifacts_dir = Path(artifacts_dir)
        self.config = config
        self.validators = E2EValidators(config)

    def check_lr_cache(self) -> ValidationResult:
        """Check LR cache artifact"""

        # Try multiple possible paths
        cache_paths = [
            self.artifacts_dir / "lr_cache.json",
            self.artifacts_dir / "lr_cache.parquet",
            Path("artifacts/lr_cache.json"),
            Path("lr_cache.json")
        ]

        cache_data = None
        cache_path = None

        for path in cache_paths:
            if path.exists():
                cache_path = path
                break

        if not cache_path:
            return ValidationResult(
                False,
                "LR cache not found",
                {"searched_paths": [str(p) for p in cache_paths]}
            )

        try:
            if cache_path.suffix == ".json":
                with open(cache_path, 'r') as f:
                    cache_data = json.load(f)
            elif cache_path.suffix == ".parquet":
                df = pd.read_parquet(cache_path)
                cache_data = df.to_dict('records')
            else:
                return ValidationResult(False, f"Unsupported cache format: {cache_path.suffix}")

            # Validate cache data
            return self.validators.validate_lr_cache_sanity(cache_data)

        except Exception as e:
            return ValidationResult(
                False,
                f"Failed to load LR cache from {cache_path}: {e}"
            )

    def check_coverage_report(self) -> ValidationResult:
        """Check evidence coverage report"""

        coverage_paths = [
            self.artifacts_dir / "coverage_report.json",
            Path("artifacts/coverage_report.json"),
            Path("coverage_report.json")
        ]

        coverage_path = None
        for path in coverage_paths:
            if path.exists():
                coverage_path = path
                break

        if not coverage_path:
            return ValidationResult(
                False,
                "Coverage report not found",
                {"searched_paths": [str(p) for p in coverage_paths]}
            )

        try:
            with open(coverage_path, 'r') as f:
                coverage_data = json.load(f)

            # Extract coverage by diagnosis
            coverage_by_dx = {}

            if "coverage_by_dx" in coverage_data:
                coverage_by_dx = coverage_data["coverage_by_dx"]
            elif "diagnoses" in coverage_data:
                # Alternative structure
                for dx, info in coverage_data["diagnoses"].items():
                    if isinstance(info, dict) and "coverage" in info:
                        coverage_by_dx[dx] = info["coverage"]

            if not coverage_by_dx:
                return ValidationResult(
                    False,
                    "No coverage data found in report",
                    {"report_keys": list(coverage_data.keys())}
                )

            # Validate coverage targets
            return self.validators.validate_coverage_targets(coverage_by_dx)

        except Exception as e:
            return ValidationResult(
                False,
                f"Failed to load coverage report from {coverage_path}: {e}"
            )

    def check_calibration_summary(self) -> ValidationResult:
        """Check calibration summary artifact"""

        cal_paths = [
            self.artifacts_dir / "calibration_summary.json",
            Path("artifacts/calibration/calibration_summary.json"),
            Path("calibration_summary.json")
        ]

        cal_path = None
        for path in cal_paths:
            if path.exists():
                cal_path = path
                break

        if not cal_path:
            return ValidationResult(
                False,
                "Calibration summary not found",
                {"searched_paths": [str(p) for p in cal_paths]}
            )

        try:
            with open(cal_path, 'r') as f:
                cal_data = json.load(f)

            # Check for required metrics
            global_cal = cal_data.get("global_calibration", {})

            ece = global_cal.get("ece_after", global_cal.get("ece", 0))
            brier = global_cal.get("brier_after", global_cal.get("brier", 0))

            thresholds = self.config.get("thresholds", {}).get("calibration", {})
            ece_max = thresholds.get("ece_max", 0.05)
            brier_max = thresholds.get("brier_max", 0.10)

            issues = []

            # Check if metrics are zero (instrumentation issue)
            if ece == 0.0:
                issues.append("ECE is exactly 0.0")
            if brier == 0.0:
                issues.append("Brier is exactly 0.0")

            # Check against thresholds
            if ece > ece_max:
                issues.append(f"ECE {ece:.4f} > threshold {ece_max}")
            if brier > brier_max:
                issues.append(f"Brier {brier:.4f} > threshold {brier_max}")

            if issues:
                return ValidationResult(
                    False,
                    f"Calibration issues: {len(issues)}",
                    {"issues": issues, "ece": ece, "brier": brier}
                )

            return ValidationResult(
                True,
                f"Calibration OK: ECE={ece:.4f}, Brier={brier:.4f}",
                {"ece": ece, "brier": brier}
            )

        except Exception as e:
            return ValidationResult(
                False,
                f"Failed to load calibration summary from {cal_path}: {e}"
            )

    def check_conformal_evaluation(self) -> ValidationResult:
        """Check conformal prediction evaluation"""

        eval_paths = [
            self.artifacts_dir / "final_evaluation.json",
            Path("artifacts/evaluation/final_evaluation.json"),
            Path("final_evaluation.json")
        ]

        eval_path = None
        for path in eval_paths:
            if path.exists():
                eval_path = path
                break

        if not eval_path:
            return ValidationResult(
                False,
                "Evaluation report not found",
                {"searched_paths": [str(p) for p in eval_paths]}
            )

        try:
            with open(eval_path, 'r') as f:
                eval_data = json.load(f)

            conformal = eval_data.get("conformal", {})
            coverage_actual = conformal.get("coverage_actual", conformal.get("empirical_coverage", 0))
            avg_set_size = conformal.get("avg_set_size", 0)

            thresholds = self.config.get("thresholds", {}).get("conformal", {})
            coverage_min = thresholds.get("coverage_min", 0.95)
            coverage_max = thresholds.get("coverage_max", 0.99)
            set_size_max = thresholds.get("avg_set_size_max", 3.0)

            issues = []

            # Check coverage band
            if not (coverage_min <= coverage_actual <= coverage_max):
                issues.append(f"Coverage {coverage_actual:.3f} outside [{coverage_min}, {coverage_max}]")

            # Check set size
            if avg_set_size > set_size_max:
                issues.append(f"Avg set size {avg_set_size:.1f} > max {set_size_max}")

            if issues:
                return ValidationResult(
                    False,
                    f"Conformal issues: {len(issues)}",
                    {"issues": issues, "coverage": coverage_actual, "set_size": avg_set_size}
                )

            return ValidationResult(
                True,
                f"Conformal OK: coverage={coverage_actual:.3f}, set_size={avg_set_size:.1f}",
                {"coverage": coverage_actual, "set_size": avg_set_size}
            )

        except Exception as e:
            return ValidationResult(
                False,
                f"Failed to load evaluation from {eval_path}: {e}"
            )

    def check_pdt_and_dependency_graph(self) -> ValidationResult:
        """Check PDT and dependency graph configurations"""

        # Check PDT
        pdt_paths = [
            Path("configs/pdt_seed.json"),
            self.artifacts_dir / "pdt_seed.json",
            Path("pdt_seed.json")
        ]

        pdt_path = None
        for path in pdt_paths:
            if path.exists():
                pdt_path = path
                break

        if not pdt_path:
            return ValidationResult(
                False,
                "PDT file not found",
                {"searched_paths": [str(p) for p in pdt_paths]}
            )

        # Check dependency graph
        dep_paths = [
            Path("configs/variables.yml"),
            Path("configs/dependency_graph.yml"),
            self.artifacts_dir / "dependency_graph.yml"
        ]

        dep_path = None
        for path in dep_paths:
            if path.exists():
                dep_path = path
                break

        try:
            # Load and validate PDT
            with open(pdt_path, 'r') as f:
                pdt_data = json.load(f)

            pairs = pdt_data.get("pairs", [])
            if len(pairs) < 5:
                return ValidationResult(
                    False,
                    f"Insufficient PDT pairs: {len(pairs)} < 5 required",
                    {"pairs_found": len(pairs)}
                )

            # Check for required confusion pairs
            required_pairs = [("acs_mi", "gerd"), ("acs_mi", "anxiety"), ("pe", "pneumonia")]
            found_pairs = []

            for pair_entry in pairs:
                pair = tuple(pair_entry.get("pair", []))
                if pair in required_pairs or tuple(reversed(pair)) in required_pairs:
                    found_pairs.append(pair)

            # Load and validate dependency graph
            dep_data = {}
            if dep_path:
                with open(dep_path, 'r') as f:
                    dep_data = yaml.safe_load(f)

            buckets = dep_data.get("buckets", {})
            required_buckets = ["sx_ischemia", "acid_relief", "pleuritic", "ecg_cluster"]
            found_buckets = [b for b in required_buckets if b in buckets]

            return ValidationResult(
                True,
                f"PDT & Deps OK: {len(pairs)} pairs, {len(found_buckets)} buckets",
                {
                    "pdt_pairs": len(pairs),
                    "found_confusion_pairs": len(found_pairs),
                    "bucket_count": len(buckets),
                    "required_buckets_found": len(found_buckets)
                }
            )

        except Exception as e:
            return ValidationResult(
                False,
                f"Failed to validate PDT/deps: {e}"
            )

    def check_evidence_conflicts(self) -> ValidationResult:
        """Check evidence conflicts artifact"""

        conflict_paths = [
            self.artifacts_dir / "evidence_conflicts.json",
            Path("artifacts/evidence_conflicts.json"),
            Path("evidence_conflicts.json")
        ]

        conflict_path = None
        for path in conflict_paths:
            if path.exists():
                conflict_path = path
                break

        if not conflict_path:
            # This is optional - conflicts might not exist
            return ValidationResult(
                True,
                "No evidence conflicts file (optional)",
                {"searched_paths": [str(p) for p in conflict_paths]}
            )

        try:
            with open(conflict_path, 'r') as f:
                conflict_data = json.load(f)

            conflicts = conflict_data.get("conflicts", [])
            severe_conflicts = [c for c in conflicts if c.get("severity") == "severe"]

            if severe_conflicts:
                return ValidationResult(
                    False,
                    f"Severe evidence conflicts found: {len(severe_conflicts)}",
                    {"severe_count": len(severe_conflicts), "total_conflicts": len(conflicts)}
                )

            return ValidationResult(
                True,
                f"Evidence conflicts OK: {len(conflicts)} total, 0 severe",
                {"total_conflicts": len(conflicts)}
            )

        except Exception as e:
            return ValidationResult(
                False,
                f"Failed to load conflicts from {conflict_path}: {e}"
            )

    def run_all_checks(self) -> Dict[str, ValidationResult]:
        """Run all artifact checks and return results"""

        checks = {
            "lr_cache": self.check_lr_cache,
            "coverage": self.check_coverage_report,
            "calibration": self.check_calibration_summary,
            "conformal": self.check_conformal_evaluation,
            "pdt_deps": self.check_pdt_and_dependency_graph,
            "conflicts": self.check_evidence_conflicts
        }

        results = {}
        for check_name, check_func in checks.items():
            try:
                results[check_name] = check_func()
                logger.info(f"Artifact check {check_name}: {'PASS' if results[check_name].passed else 'FAIL'}")
            except Exception as e:
                results[check_name] = ValidationResult(
                    False,
                    f"Check {check_name} crashed: {e}"
                )
                logger.error(f"Artifact check {check_name} crashed: {e}")

        return results

    def get_summary(self, results: Dict[str, ValidationResult]) -> Dict[str, Any]:
        """Get summary of artifact check results"""

        passed_checks = [name for name, result in results.items() if result.passed]
        failed_checks = [name for name, result in results.items() if not result.passed]

        summary = {
            "total_checks": len(results),
            "passed_checks": len(passed_checks),
            "failed_checks": len(failed_checks),
            "passed": passed_checks,
            "failed": failed_checks,
            "all_passed": len(failed_checks) == 0
        }

        # Include details for failed checks
        if failed_checks:
            summary["failure_details"] = {
                name: {
                    "message": results[name].message,
                    "details": results[name].details
                }
                for name in failed_checks
            }

        return summary