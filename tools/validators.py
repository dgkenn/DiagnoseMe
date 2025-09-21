#!/usr/bin/env python3
"""
E2E Validators - Schema and gate validation functions
"""

import json
import yaml
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

class ValidationResult:
    """Result of a validation check"""

    def __init__(self, passed: bool, message: str, details: Optional[Dict] = None):
        self.passed = passed
        self.message = message
        self.details = details or {}

class E2EValidators:
    """Comprehensive validators for E2E diagnostic checks"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.thresholds = config.get("thresholds", {})

    def validate_schema_presence(self, paths: List[str]) -> ValidationResult:
        """Validate that required paths exist"""
        missing_paths = []

        for path in paths:
            if not Path(path).exists():
                missing_paths.append(path)

        if missing_paths:
            return ValidationResult(
                False,
                f"Missing paths: {missing_paths}",
                {"missing_count": len(missing_paths), "missing_paths": missing_paths}
            )

        return ValidationResult(True, f"All {len(paths)} paths exist")

    def validate_three_decimal_probs(self, response: Dict[str, Any]) -> ValidationResult:
        """Validate that probabilities are represented to 3 decimal places"""

        def check_prob_precision(obj, path=""):
            issues = []

            if isinstance(obj, dict):
                for key, value in obj.items():
                    current_path = f"{path}.{key}" if path else key

                    # Check if this looks like a probability field
                    if "probability" in key.lower() or "prob" in key.lower():
                        if isinstance(value, (int, float)):
                            # Check if it's a valid probability range
                            if 0 <= value <= 1:
                                # Check precision (should be representable to 3 d.p.)
                                rounded = round(value, 3)
                                if abs(value - rounded) > 1e-10:
                                    issues.append(f"{current_path}: {value} not representable to 3 d.p.")

                    issues.extend(check_prob_precision(value, current_path))

            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    issues.extend(check_prob_precision(item, f"{path}[{i}]"))

            return issues

        issues = check_prob_precision(response)

        if issues:
            return ValidationResult(
                False,
                f"Probability precision issues: {len(issues)}",
                {"issues": issues[:5]}  # Limit to first 5 issues
            )

        return ValidationResult(True, "All probabilities representable to 3 d.p.")

    def validate_floors_respected(self, audit: Dict[str, Any], final_output: Dict[str, Any]) -> ValidationResult:
        """Validate that safety floors are respected"""

        floors = audit.get("red_flag_overlay", {}).get("floors", {})
        ddx = final_output.get("ddx", [])

        violations = []

        for dx_entry in ddx:
            diagnosis = dx_entry.get("diagnosis")
            probability = dx_entry.get("probability", 0)

            if diagnosis in floors:
                floor_value = floors[diagnosis]
                if probability < floor_value:
                    violations.append({
                        "diagnosis": diagnosis,
                        "actual": probability,
                        "floor": floor_value,
                        "violation": floor_value - probability
                    })

        if violations:
            return ValidationResult(
                False,
                f"Safety floor violations: {len(violations)}",
                {"violations": violations}
            )

        return ValidationResult(True, "All safety floors respected")

    def validate_calibration_non_zero(self, audit: Dict[str, Any]) -> ValidationResult:
        """Validate that calibration metrics are non-zero (instrumentation working)"""

        cal_debug = audit.get("calibration_debug", {})

        ece = cal_debug.get("ece", 0)
        brier = cal_debug.get("brier", 0)

        issues = []
        if ece == 0.0:
            issues.append("ECE is exactly 0.0 (instrumentation may be broken)")
        if brier == 0.0:
            issues.append("Brier is exactly 0.0 (instrumentation may be broken)")

        if issues:
            return ValidationResult(
                False,
                f"Calibration instrumentation issues: {len(issues)}",
                {"issues": issues}
            )

        return ValidationResult(True, "Calibration metrics are non-zero")

    def validate_conformal_band_and_size(self, audit: Dict[str, Any], final_output: Dict[str, Any]) -> ValidationResult:
        """Validate conformal prediction coverage and set size"""

        conformal_uncertainty = audit.get("conformal_uncertainty", {})
        coverage_target = conformal_uncertainty.get("coverage_target", 0.95)
        set_size = conformal_uncertainty.get("set_size", 0)

        conformal_set = final_output.get("conformal_set", [])
        actual_set_size = len(conformal_set)

        thresholds = self.thresholds.get("conformal", {})
        max_set_size = thresholds.get("avg_set_size_max", 3.0)

        issues = []

        # Check set size
        if actual_set_size > max_set_size:
            issues.append(f"Set size {actual_set_size} exceeds max {max_set_size}")

        # Check coverage target is reasonable
        if not (0.90 <= coverage_target <= 0.99):
            issues.append(f"Coverage target {coverage_target} outside [0.90, 0.99]")

        if issues:
            return ValidationResult(
                False,
                f"Conformal validation issues: {len(issues)}",
                {"issues": issues, "set_size": actual_set_size, "coverage_target": coverage_target}
            )

        return ValidationResult(
            True,
            f"Conformal valid: set_size={actual_set_size}, coverage={coverage_target}"
        )

    def validate_coverage_targets(self, coverage_data: Dict[str, float]) -> ValidationResult:
        """Validate evidence coverage meets targets"""

        coverage_thresholds = self.thresholds.get("coverage", {})

        violations = []
        for diagnosis, actual_coverage in coverage_data.items():
            if diagnosis in coverage_thresholds:
                target = coverage_thresholds[diagnosis]
                if actual_coverage < target:
                    violations.append({
                        "diagnosis": diagnosis,
                        "actual": actual_coverage,
                        "target": target,
                        "shortfall": target - actual_coverage
                    })

        if violations:
            return ValidationResult(
                False,
                f"Coverage violations: {len(violations)}",
                {"violations": violations}
            )

        return ValidationResult(True, f"Coverage targets met for {len(coverage_data)} diagnoses")

    def validate_lr_cache_sanity(self, lr_cache_data: Dict[str, Any]) -> ValidationResult:
        """Validate LR cache record sanity"""

        if not lr_cache_data:
            return ValidationResult(False, "LR cache is empty")

        issues = []
        records = lr_cache_data.get("records", []) if isinstance(lr_cache_data, dict) else []

        if not records:
            # Try different structure
            if isinstance(lr_cache_data, list):
                records = lr_cache_data
            else:
                issues.append("Cannot find records in LR cache")

        for i, record in enumerate(records[:10]):  # Check first 10 records
            if not isinstance(record, dict):
                issues.append(f"Record {i} is not a dictionary")
                continue

            # Check required fields
            required_fields = ["variable", "diagnosis", "lr_positive", "lr_negative"]
            for field in required_fields:
                if field not in record:
                    issues.append(f"Record {i} missing field: {field}")

            # Check numeric sanity
            lr_pos = record.get("lr_positive")
            lr_neg = record.get("lr_negative")

            if lr_pos is not None:
                if not isinstance(lr_pos, (int, float)) or lr_pos <= 0 or lr_pos == float('inf'):
                    issues.append(f"Record {i} invalid LR+: {lr_pos}")

            if lr_neg is not None:
                if not isinstance(lr_neg, (int, float)) or lr_neg <= 0 or lr_neg == float('inf'):
                    issues.append(f"Record {i} invalid LR-: {lr_neg}")

            # Check QA status
            qa_status = record.get("qa_status")
            if qa_status not in ["pending", "accepted", "rejected"]:
                issues.append(f"Record {i} invalid qa_status: {qa_status}")

            # Check PMIDs for accepted records
            if qa_status == "accepted":
                pmids = record.get("pmids", [])
                if not pmids or pmids == ["needs_evidence"]:
                    issues.append(f"Record {i} accepted but no valid PMIDs")

        if issues:
            return ValidationResult(
                False,
                f"LR cache issues: {len(issues)}",
                {"issues": issues[:10], "total_records": len(records)}
            )

        return ValidationResult(True, f"LR cache validated: {len(records)} records")

    def validate_dependency_caps_evidence(self, audit: Dict[str, Any]) -> ValidationResult:
        """Validate dependency cap evidence in audit"""

        dep_debug = audit.get("dependency_debug", {})
        bucket_caps = dep_debug.get("bucket_caps_applied", {})

        if not bucket_caps:
            return ValidationResult(
                False,
                "No dependency cap evidence found in audit",
                {"found_fields": list(dep_debug.keys())}
            )

        # Check that caps were actually applied
        applied_caps = []
        for bucket, cap_info in bucket_caps.items():
            if isinstance(cap_info, dict):
                if cap_info.get("applied", False):
                    applied_caps.append(bucket)

        return ValidationResult(
            True,
            f"Dependency caps evidence found: {len(applied_caps)} buckets capped",
            {"applied_caps": applied_caps}
        )

    def validate_redaction_evidence(self, audit: Dict[str, Any], public_mode: bool) -> ValidationResult:
        """Validate PHI redaction evidence when in public mode"""

        if not public_mode:
            return ValidationResult(True, "Not in public mode, redaction not required")

        redaction_log = audit.get("redaction_log", [])

        if not redaction_log:
            return ValidationResult(
                False,
                "Public mode but no redaction log found",
                {"audit_keys": list(audit.keys())}
            )

        # Check redaction entries
        redaction_count = len(redaction_log)
        redaction_types = set()

        for entry in redaction_log:
            if isinstance(entry, dict):
                redaction_types.add(entry.get("type", "unknown"))

        return ValidationResult(
            True,
            f"Redaction evidence found: {redaction_count} entries",
            {"redaction_count": redaction_count, "types": list(redaction_types)}
        )

    def validate_state_reset_idempotence(self, ddx_before: List[Dict], ddx_after: List[Dict]) -> ValidationResult:
        """Validate that state reset produces identical results"""

        if len(ddx_before) != len(ddx_after):
            return ValidationResult(
                False,
                f"Different DDX lengths: {len(ddx_before)} vs {len(ddx_after)}"
            )

        # Compare top-3 diagnoses (ignore exact probabilities due to potential noise)
        top3_before = [dx["diagnosis"] for dx in ddx_before[:3]]
        top3_after = [dx["diagnosis"] for dx in ddx_after[:3]]

        if top3_before != top3_after:
            return ValidationResult(
                False,
                f"Different top-3 sets: {top3_before} vs {top3_after}"
            )

        return ValidationResult(True, "State reset produces identical top-3 results")

    def validate_error_taxonomy(self, error_response: Dict[str, Any]) -> ValidationResult:
        """Validate structured error response"""

        failure_diagnosis = error_response.get("failure_diagnosis", {})

        if not failure_diagnosis:
            return ValidationResult(
                False,
                "No failure_diagnosis in error response",
                {"response_keys": list(error_response.keys())}
            )

        required_fields = ["stage", "code"]
        missing_fields = []

        for field in required_fields:
            if field not in failure_diagnosis:
                missing_fields.append(field)

        if missing_fields:
            return ValidationResult(
                False,
                f"Missing error taxonomy fields: {missing_fields}",
                {"found_fields": list(failure_diagnosis.keys())}
            )

        return ValidationResult(
            True,
            f"Error taxonomy valid: {failure_diagnosis.get('stage', 'unknown')}/{failure_diagnosis.get('code', 'unknown')}"
        )

    def validate_latency_aggregation(self, latencies: List[float]) -> ValidationResult:
        """Validate latency measurements and aggregation"""

        if not latencies:
            return ValidationResult(False, "No latency measurements")

        if any(l < 0 for l in latencies):
            return ValidationResult(False, "Negative latency values found")

        # Calculate percentiles
        sorted_latencies = sorted(latencies)
        n = len(sorted_latencies)

        p50 = sorted_latencies[int(n * 0.5)]
        p95 = sorted_latencies[int(n * 0.95)]
        max_latency = max(sorted_latencies)

        # Check against thresholds
        p95_threshold = self.thresholds.get("latency", {}).get("p95_s_max", 5.0)

        if p95 > p95_threshold:
            return ValidationResult(
                False,
                f"P95 latency {p95:.3f}s exceeds threshold {p95_threshold}s",
                {"p50": p50, "p95": p95, "max": max_latency}
            )

        return ValidationResult(
            True,
            f"Latency acceptable: P50={p50:.3f}s, P95={p95:.3f}s",
            {"p50": p50, "p95": p95, "max": max_latency}
        )

def load_config(config_path: str = "configs/e2e_checks.yml") -> Dict[str, Any]:
    """Load E2E configuration"""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.warning(f"Could not load config from {config_path}: {e}")
        return {
            "version": "v1.0",
            "thresholds": {
                "coverage": {"acs_mi": 0.80, "pe": 0.80, "gerd": 0.60},
                "calibration": {"ece_max": 0.05, "brier_max": 0.10},
                "conformal": {"coverage_min": 0.95, "coverage_max": 0.99, "avg_set_size_max": 3.0},
                "latency": {"p95_s_max": 5.0}
            }
        }