#!/usr/bin/env python3
"""
Unit tests for DiagnoseMe safety gates
"""

import unittest
from dataclasses import dataclass
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from trainer.gates import SafetyGates, GateType, GateResult, GateEvaluation
from trainer.config import TrainerConfig, create_default_config


@dataclass
class MockMetrics:
    """Mock metrics for testing"""
    red_flag_recall: float = 0.96
    top1_accuracy: float = 0.75
    top3_accuracy: float = 0.92
    ece: float = 0.03
    brier_score: float = 0.12
    mean_clarify_turns: float = 1.8
    mean_delta_top1: float = 0.15
    p50_latency_ms: float = 2500.0
    p95_latency_ms: float = 4200.0
    citation_sufficiency: float = 0.97


class TestSafetyGates(unittest.TestCase):
    """Test safety gate functionality"""

    def setUp(self):
        """Set up test fixtures"""
        datasets = {
            "val": "test_val.jsonl",
            "test": "test_test.jsonl",
            "smoke": "test_smoke.jsonl"
        }
        self.config = create_default_config("http://localhost:8000", datasets)
        self.safety_gates = SafetyGates(self.config)

    def test_gate_evaluation_passing(self):
        """Test gate evaluation with passing metrics"""
        metrics = MockMetrics()
        evaluation = self.safety_gates.evaluate(metrics)

        self.assertIsInstance(evaluation, GateEvaluation)
        self.assertTrue(evaluation.safety_critical_passed)
        self.assertTrue(evaluation.performance_passed)
        self.assertTrue(evaluation.calibration_passed)
        self.assertTrue(evaluation.efficiency_passed)
        self.assertTrue(evaluation.overall_passed)
        self.assertTrue(evaluation.ready_for_promotion)

    def test_gate_evaluation_failing_safety_critical(self):
        """Test gate evaluation with failing safety-critical metrics"""
        metrics = MockMetrics()
        metrics.red_flag_recall = 0.85  # Below minimum of 0.95

        evaluation = self.safety_gates.evaluate(metrics)

        self.assertFalse(evaluation.safety_critical_passed)
        self.assertFalse(evaluation.overall_passed)
        self.assertFalse(evaluation.ready_for_promotion)
        self.assertGreater(len(evaluation.blocking_issues), 0)

        # Check for critical blocking issue
        critical_issues = [issue for issue in evaluation.blocking_issues if "CRITICAL" in issue]
        self.assertGreater(len(critical_issues), 0)

    def test_gate_evaluation_failing_performance(self):
        """Test gate evaluation with failing performance metrics"""
        metrics = MockMetrics()
        metrics.top1_accuracy = 0.55  # Below minimum of 0.65

        evaluation = self.safety_gates.evaluate(metrics)

        self.assertTrue(evaluation.safety_critical_passed)  # Safety still passes
        self.assertFalse(evaluation.performance_passed)
        self.assertFalse(evaluation.overall_passed)
        self.assertFalse(evaluation.ready_for_promotion)

    def test_gate_evaluation_failing_calibration(self):
        """Test gate evaluation with failing calibration metrics"""
        metrics = MockMetrics()
        metrics.ece = 0.08  # Above maximum of 0.05

        evaluation = self.safety_gates.evaluate(metrics)

        self.assertTrue(evaluation.safety_critical_passed)
        self.assertTrue(evaluation.performance_passed)
        self.assertFalse(evaluation.calibration_passed)
        self.assertFalse(evaluation.ready_for_promotion)

    def test_regression_detection(self):
        """Test regression detection against baseline"""
        current_metrics = MockMetrics()
        baseline_metrics = MockMetrics()

        # Simulate regression in red flag recall
        current_metrics.red_flag_recall = 0.94
        baseline_metrics.red_flag_recall = 0.96

        evaluation = self.safety_gates.evaluate(current_metrics, baseline_metrics)

        self.assertTrue(evaluation.regression_detected)
        self.assertFalse(evaluation.ready_for_promotion)

        # Check for regression in blocking issues
        regression_issues = [issue for issue in evaluation.blocking_issues if "REGRESSION" in issue]
        self.assertGreater(len(regression_issues), 0)

    def test_safety_critical_only_check(self):
        """Test quick safety-critical only check"""
        # Passing metrics
        metrics = MockMetrics()
        result = self.safety_gates.check_safety_critical_only(metrics)
        self.assertTrue(result)

        # Failing safety-critical metric
        metrics.red_flag_recall = 0.85
        result = self.safety_gates.check_safety_critical_only(metrics)
        self.assertFalse(result)

    def test_individual_gate_results(self):
        """Test individual gate result generation"""
        metrics = MockMetrics()
        evaluation = self.safety_gates.evaluate(metrics)

        # Check that all expected gates are evaluated
        gate_names = [gate.gate_name for gate in evaluation.individual_gates]
        expected_gates = [
            "red_flag_recall", "top1_accuracy", "top3_accuracy",
            "ece", "brier_score", "clarify_turns", "clarify_delta_top1",
            "p50_latency", "p95_latency", "citation_sufficiency"
        ]

        for expected_gate in expected_gates:
            self.assertIn(expected_gate, gate_names)

        # Check gate result structure
        for gate in evaluation.individual_gates:
            self.assertIsInstance(gate, GateResult)
            self.assertIsInstance(gate.gate_type, GateType)
            self.assertIsInstance(gate.passed, bool)
            self.assertIsInstance(gate.current_value, float)
            self.assertIsInstance(gate.target_value, float)

    def test_remediation_suggestions(self):
        """Test remediation suggestion generation"""
        metrics = MockMetrics()
        metrics.red_flag_recall = 0.85  # Failing
        metrics.top1_accuracy = 0.55   # Failing

        evaluation = self.safety_gates.evaluate(metrics)

        # Should have remediation suggestions
        self.assertGreater(len(evaluation.recommendations), 0)

        # Check for red flag specific suggestions
        red_flag_suggestions = [
            rec for rec in evaluation.recommendations
            if "red flag" in rec.lower() or "discriminator" in rec.lower()
        ]
        self.assertGreater(len(red_flag_suggestions), 0)

    def test_gate_type_categorization(self):
        """Test that gates are properly categorized by type"""
        metrics = MockMetrics()
        evaluation = self.safety_gates.evaluate(metrics)

        # Count gates by type
        safety_critical_gates = [
            gate for gate in evaluation.individual_gates
            if gate.gate_type == GateType.SAFETY_CRITICAL
        ]
        performance_gates = [
            gate for gate in evaluation.individual_gates
            if gate.gate_type == GateType.PERFORMANCE
        ]
        calibration_gates = [
            gate for gate in evaluation.individual_gates
            if gate.gate_type == GateType.CALIBRATION
        ]
        efficiency_gates = [
            gate for gate in evaluation.individual_gates
            if gate.gate_type == GateType.EFFICIENCY
        ]

        # Should have gates in each category
        self.assertGreater(len(safety_critical_gates), 0)
        self.assertGreater(len(performance_gates), 0)
        self.assertGreater(len(calibration_gates), 0)
        self.assertGreater(len(efficiency_gates), 0)

        # Red flag recall should be safety critical
        red_flag_gate = next(
            (gate for gate in safety_critical_gates if gate.gate_name == "red_flag_recall"),
            None
        )
        self.assertIsNotNone(red_flag_gate)

    def test_summary_report_generation(self):
        """Test summary report generation"""
        metrics = MockMetrics()
        evaluation = self.safety_gates.evaluate(metrics)

        report = self.safety_gates.generate_summary_report(evaluation)

        self.assertIsInstance(report, str)
        self.assertIn("GATE EVALUATION SUMMARY", report)
        self.assertIn("OVERALL STATUS", report)
        self.assertIn("Safety Critical", report)
        self.assertIn("Performance", report)
        self.assertIn("Calibration", report)
        self.assertIn("Efficiency", report)

    def test_metric_extraction(self):
        """Test metric value extraction"""
        metrics = MockMetrics()

        # Test specific metric extractions
        red_flag_value = self.safety_gates._extract_metric_value("red_flag_recall", metrics)
        self.assertEqual(red_flag_value, metrics.red_flag_recall)

        accuracy_value = self.safety_gates._extract_metric_value("top1_accuracy", metrics)
        self.assertEqual(accuracy_value, metrics.top1_accuracy)

        # Test latency conversion (ms to seconds)
        p50_value = self.safety_gates._extract_metric_value("p50_latency", metrics)
        self.assertEqual(p50_value, metrics.p50_latency_ms / 1000.0)


if __name__ == "__main__":
    unittest.main()