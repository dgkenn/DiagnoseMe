"""
Safety gates and guardrails for DiagnoseMe recursive trainer
Hard safety requirements with structured failure analysis
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum


class GateType(Enum):
    """Types of safety gates"""
    SAFETY_CRITICAL = "safety_critical"  # Never compromise
    PERFORMANCE = "performance"           # Can be temporarily relaxed
    CALIBRATION = "calibration"          # Must maintain quality
    EFFICIENCY = "efficiency"            # Speed/resource constraints


@dataclass
class GateResult:
    """Result of a single gate evaluation"""
    gate_name: str
    gate_type: GateType
    passed: bool
    current_value: float
    target_value: float
    threshold_type: str  # "min", "max", "exact"
    margin: float
    severity: str  # "critical", "major", "minor"
    message: str
    remediation_suggestions: List[str]


@dataclass
class GateEvaluation:
    """Complete gate evaluation results"""
    iteration: int
    timestamp: str
    individual_gates: List[GateResult]
    safety_critical_passed: bool
    performance_passed: bool
    calibration_passed: bool
    efficiency_passed: bool
    overall_passed: bool
    regression_detected: bool
    ready_for_promotion: bool
    ready_for_stop: bool
    blocking_issues: List[str]
    recommendations: List[str]


class SafetyGates:
    """Safety gate evaluator with hard guardrails"""

    def __init__(self, config):
        self.config = config
        self.safety_gates = config.safety_gates

        # Define gate specifications
        self.gate_specs = {
            # Safety-critical gates (never compromise)
            "red_flag_recall": {
                "type": GateType.SAFETY_CRITICAL,
                "threshold": self.safety_gates.red_flag_recall_min,
                "threshold_type": "min",
                "severity": "critical",
                "description": "Red flag diagnosis recall rate"
            },

            # Performance gates
            "top1_accuracy": {
                "type": GateType.PERFORMANCE,
                "threshold": self.safety_gates.top1_accuracy_min,
                "threshold_type": "min",
                "severity": "major",
                "description": "Top-1 diagnostic accuracy"
            },
            "top3_accuracy": {
                "type": GateType.PERFORMANCE,
                "threshold": self.safety_gates.top3_accuracy_min,
                "threshold_type": "min",
                "severity": "major",
                "description": "Top-3 diagnostic accuracy"
            },

            # Calibration gates
            "ece": {
                "type": GateType.CALIBRATION,
                "threshold": self.safety_gates.ece_max,
                "threshold_type": "max",
                "severity": "major",
                "description": "Expected Calibration Error"
            },
            "brier_score": {
                "type": GateType.CALIBRATION,
                "threshold": self.safety_gates.brier_max,
                "threshold_type": "max",
                "severity": "major",
                "description": "Brier score for probability calibration"
            },

            # Efficiency gates
            "clarify_turns": {
                "type": GateType.EFFICIENCY,
                "threshold": self.safety_gates.clarify_turns_max,
                "threshold_type": "max",
                "severity": "minor",
                "description": "Average clarification turns"
            },
            "clarify_delta_top1": {
                "type": GateType.EFFICIENCY,
                "threshold": self.safety_gates.clarify_delta_top1_min,
                "threshold_type": "min",
                "severity": "minor",
                "description": "Clarification improvement in top-1 probability"
            },
            "p50_latency": {
                "type": GateType.EFFICIENCY,
                "threshold": self.safety_gates.latency_p50_max,
                "threshold_type": "max",
                "severity": "minor",
                "description": "50th percentile response latency (seconds)"
            },
            "p95_latency": {
                "type": GateType.EFFICIENCY,
                "threshold": self.safety_gates.latency_p95_max,
                "threshold_type": "max",
                "severity": "minor",
                "description": "95th percentile response latency (seconds)"
            },
            "citation_sufficiency": {
                "type": GateType.CALIBRATION,
                "threshold": self.safety_gates.citation_sufficiency_min,
                "threshold_type": "min",
                "severity": "major",
                "description": "Citation sufficiency rate"
            }
        }

    def evaluate(self, metrics, baseline_metrics: Optional[Dict[str, Any]] = None) -> GateEvaluation:
        """Evaluate all gates against current metrics"""

        from datetime import datetime

        individual_gates = []
        blocking_issues = []
        recommendations = []

        # Evaluate each gate
        for gate_name, spec in self.gate_specs.items():
            result = self._evaluate_single_gate(gate_name, spec, metrics, baseline_metrics)
            individual_gates.append(result)

            if not result.passed:
                if result.severity == "critical":
                    blocking_issues.append(f"CRITICAL: {result.message}")
                elif result.severity == "major":
                    blocking_issues.append(f"MAJOR: {result.message}")

                recommendations.extend(result.remediation_suggestions)

        # Aggregate results by type
        safety_critical_passed = all(
            g.passed for g in individual_gates
            if g.gate_type == GateType.SAFETY_CRITICAL
        )

        performance_passed = all(
            g.passed for g in individual_gates
            if g.gate_type == GateType.PERFORMANCE
        )

        calibration_passed = all(
            g.passed for g in individual_gates
            if g.gate_type == GateType.CALIBRATION
        )

        efficiency_passed = all(
            g.passed for g in individual_gates
            if g.gate_type == GateType.EFFICIENCY
        )

        overall_passed = all(g.passed for g in individual_gates)

        # Check for regressions
        regression_detected = self._detect_regression(metrics, baseline_metrics)
        if regression_detected:
            blocking_issues.append("REGRESSION: Performance regression detected vs baseline")

        # Determine readiness
        ready_for_promotion = (
            safety_critical_passed and
            performance_passed and
            calibration_passed and
            not regression_detected
        )

        ready_for_stop = (
            overall_passed and
            not regression_detected
        )

        return GateEvaluation(
            iteration=getattr(metrics, 'iteration', 0),
            timestamp=datetime.utcnow().isoformat(),
            individual_gates=individual_gates,
            safety_critical_passed=safety_critical_passed,
            performance_passed=performance_passed,
            calibration_passed=calibration_passed,
            efficiency_passed=efficiency_passed,
            overall_passed=overall_passed,
            regression_detected=regression_detected,
            ready_for_promotion=ready_for_promotion,
            ready_for_stop=ready_for_stop,
            blocking_issues=blocking_issues,
            recommendations=list(set(recommendations))  # Remove duplicates
        )

    def _evaluate_single_gate(self, gate_name: str, spec: Dict[str, Any],
                             metrics, baseline_metrics: Optional[Dict[str, Any]] = None) -> GateResult:
        """Evaluate a single gate"""

        # Extract current value from metrics
        current_value = self._extract_metric_value(gate_name, metrics)
        target_value = spec["threshold"]
        threshold_type = spec["threshold_type"]

        # Determine if gate passes
        if threshold_type == "min":
            passed = current_value >= target_value
            margin = current_value - target_value
        elif threshold_type == "max":
            passed = current_value <= target_value
            margin = target_value - current_value
        else:  # exact
            passed = abs(current_value - target_value) < 0.001
            margin = abs(current_value - target_value)

        # Generate message
        if passed:
            message = f"{gate_name}: PASS ({current_value:.3f} {threshold_type} {target_value:.3f})"
        else:
            message = f"{gate_name}: FAIL ({current_value:.3f} {threshold_type} {target_value:.3f}, margin: {margin:.3f})"

        # Generate remediation suggestions
        remediation_suggestions = self._generate_remediation_suggestions(
            gate_name, spec, current_value, target_value, passed
        )

        return GateResult(
            gate_name=gate_name,
            gate_type=spec["type"],
            passed=passed,
            current_value=current_value,
            target_value=target_value,
            threshold_type=threshold_type,
            margin=margin,
            severity=spec["severity"],
            message=message,
            remediation_suggestions=remediation_suggestions
        )

    def _extract_metric_value(self, gate_name: str, metrics) -> float:
        """Extract specific metric value from metrics object"""

        # Map gate names to metric attributes
        metric_map = {
            "red_flag_recall": "red_flag_recall",
            "top1_accuracy": "top1_accuracy",
            "top3_accuracy": "top3_accuracy",
            "ece": "ece",
            "brier_score": "brier_score",
            "clarify_turns": "mean_clarify_turns",
            "clarify_delta_top1": "mean_delta_top1",
            "p50_latency": "p50_latency_ms",
            "p95_latency": "p95_latency_ms",
            "citation_sufficiency": "citation_sufficiency"
        }

        metric_attr = metric_map.get(gate_name)
        if metric_attr is None:
            raise ValueError(f"Unknown gate: {gate_name}")

        value = getattr(metrics, metric_attr, 0.0)

        # Convert latency from ms to seconds for gate evaluation
        if gate_name in ["p50_latency", "p95_latency"]:
            value = value / 1000.0

        return value

    def _generate_remediation_suggestions(self, gate_name: str, spec: Dict[str, Any],
                                        current_value: float, target_value: float,
                                        passed: bool) -> List[str]:
        """Generate specific remediation suggestions for failed gates"""

        if passed:
            return []

        suggestions = []

        if gate_name == "red_flag_recall":
            suggestions.extend([
                "Review red flag detection rules and thresholds",
                "Check parser discriminators for critical diagnoses",
                "Verify red flag overlay is properly applied",
                "CRITICAL: Do not proceed until red flag recall is fixed"
            ])

        elif gate_name == "top1_accuracy":
            suggestions.extend([
                "Consider adjusting retrieval parameters (alpha, topK)",
                "Review evidence weighting for common diagnoses",
                "Check for parser negation misfires",
                "Analyze failure taxonomy for systematic errors"
            ])

        elif gate_name == "top3_accuracy":
            suggestions.extend([
                "Increase diversity in candidate generation",
                "Review ranking algorithm weights",
                "Consider expanding retrieval topK parameter"
            ])

        elif gate_name == "ece":
            suggestions.extend([
                "Refit calibrator on validation set",
                "Check for systematic overconfidence patterns",
                "Review probability post-processing steps"
            ])

        elif gate_name == "brier_score":
            suggestions.extend([
                "Improve probability estimates",
                "Refit calibrator with more data",
                "Check for probability distribution artifacts"
            ])

        elif gate_name == "clarify_turns":
            suggestions.extend([
                "Optimize clarification stopping criteria",
                "Improve information gain calculations",
                "Review question selection diversity"
            ])

        elif gate_name == "clarify_delta_top1":
            suggestions.extend([
                "Improve question quality and relevance",
                "Check answer mapping accuracy",
                "Review information gain computation"
            ])

        elif gate_name in ["p50_latency", "p95_latency"]:
            suggestions.extend([
                "Optimize retrieval indexing",
                "Reduce unnecessary computation in pipeline",
                "Consider caching strategies"
            ])

        elif gate_name == "citation_sufficiency":
            suggestions.extend([
                "Review evidence retrieval coverage",
                "Check for missing PMID associations",
                "Verify citation extraction pipeline"
            ])

        return suggestions

    def _detect_regression(self, current_metrics, baseline_metrics: Optional[Dict[str, Any]]) -> bool:
        """Detect if current metrics show regression vs baseline"""

        if baseline_metrics is None:
            return False

        critical_metrics = [
            ("red_flag_recall", "min"),
            ("top1_accuracy", "min"),
            ("top3_accuracy", "min"),
            ("ece", "max"),
            ("brier_score", "max")
        ]

        for metric_name, direction in critical_metrics:
            current_val = self._extract_metric_value(metric_name, current_metrics)

            # Extract baseline value
            if hasattr(baseline_metrics, metric_name):
                baseline_val = getattr(baseline_metrics, metric_name)
            else:
                continue  # Skip if baseline doesn't have this metric

            # Check for regression
            if direction == "min":
                # For metrics that should be maximized
                regression_threshold = baseline_val - self.safety_gates.regression_tolerance
                if metric_name == "red_flag_recall":
                    # Red flag recall has zero tolerance for regression
                    regression_threshold = baseline_val - 0.001

                if current_val < regression_threshold:
                    return True

            elif direction == "max":
                # For metrics that should be minimized
                regression_threshold = baseline_val + self.safety_gates.regression_tolerance
                if metric_name == "ece":
                    # ECE has tighter regression tolerance
                    regression_threshold = baseline_val + self.safety_gates.ece_regression_tolerance

                if current_val > regression_threshold:
                    return True

        return False

    def check_safety_critical_only(self, metrics) -> bool:
        """Quick check for safety-critical gates only (for smoke tests)"""

        safety_critical_gates = [
            gate_name for gate_name, spec in self.gate_specs.items()
            if spec["type"] == GateType.SAFETY_CRITICAL
        ]

        for gate_name in safety_critical_gates:
            spec = self.gate_specs[gate_name]
            current_value = self._extract_metric_value(gate_name, metrics)
            target_value = spec["threshold"]
            threshold_type = spec["threshold_type"]

            if threshold_type == "min" and current_value < target_value:
                return False
            elif threshold_type == "max" and current_value > target_value:
                return False

        return True

    def generate_summary_report(self, evaluation: GateEvaluation) -> str:
        """Generate human-readable summary report"""

        lines = []
        lines.append(f"=== GATE EVALUATION SUMMARY (Iteration {evaluation.iteration}) ===")
        lines.append(f"Timestamp: {evaluation.timestamp}")
        lines.append("")

        # Overall status
        if evaluation.overall_passed:
            lines.append("🟢 OVERALL STATUS: PASS")
        else:
            lines.append("🔴 OVERALL STATUS: FAIL")

        lines.append("")

        # Category breakdown
        status_icon = lambda x: "🟢" if x else "🔴"
        lines.append(f"{status_icon(evaluation.safety_critical_passed)} Safety Critical: {'PASS' if evaluation.safety_critical_passed else 'FAIL'}")
        lines.append(f"{status_icon(evaluation.performance_passed)} Performance: {'PASS' if evaluation.performance_passed else 'FAIL'}")
        lines.append(f"{status_icon(evaluation.calibration_passed)} Calibration: {'PASS' if evaluation.calibration_passed else 'FAIL'}")
        lines.append(f"{status_icon(evaluation.efficiency_passed)} Efficiency: {'PASS' if evaluation.efficiency_passed else 'FAIL'}")

        if evaluation.regression_detected:
            lines.append("[WARN]  REGRESSION DETECTED")

        lines.append("")

        # Individual gate details
        lines.append("=== INDIVIDUAL GATES ===")
        for gate in evaluation.individual_gates:
            icon = "🟢" if gate.passed else "🔴"
            lines.append(f"{icon} {gate.message}")

        # Blocking issues
        if evaluation.blocking_issues:
            lines.append("")
            lines.append("=== BLOCKING ISSUES ===")
            for issue in evaluation.blocking_issues:
                lines.append(f"[ERROR] {issue}")

        # Recommendations
        if evaluation.recommendations:
            lines.append("")
            lines.append("=== RECOMMENDATIONS ===")
            for rec in evaluation.recommendations:
                lines.append(f"[IDEA] {rec}")

        # Readiness assessment
        lines.append("")
        lines.append("=== READINESS ASSESSMENT ===")
        lines.append(f"Ready for Promotion: {'YES' if evaluation.ready_for_promotion else 'NO'}")
        lines.append(f"Ready to Stop: {'YES' if evaluation.ready_for_stop else 'NO'}")

        return "\n".join(lines)