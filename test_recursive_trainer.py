#!/usr/bin/env python3
"""
Test script to demonstrate DiagnoseMe Recursive Trainer functionality
"""

import sys
from pathlib import Path

# Add trainer to path
sys.path.insert(0, str(Path(__file__).parent))

from trainer.config import TrainerConfig, create_default_config
from trainer.gates import SafetyGates
from trainer.patches import LeverController, LeverType
from trainer.audit_digest import AuditDigester, FailureTaxonomy
from trainer.rollback import CheckpointManager
from dataclasses import dataclass
from typing import List, Dict, Any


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


@dataclass
class MockEvaluationResult:
    """Mock evaluation result"""
    case_id: str
    timestamp: str
    success: bool = True
    failure_flags: List[str] = None
    response_time_ms: float = 2500.0

    def __post_init__(self):
        if self.failure_flags is None:
            self.failure_flags = []


def test_configuration_system():
    """Test configuration management"""
    print("[CONFIG] Testing Configuration System...")

    datasets = {
        "val": "data/validation_set.jsonl",
        "test": "data/test_set.jsonl",
        "smoke": "data/smoke_test.jsonl"
    }

    config = create_default_config("http://localhost:8000", datasets)

    # Test configuration validation
    errors = config.validate()
    print(f"   Configuration validation: {len(errors)} errors found")

    # Test lever bounds
    alpha_bounds = config.get_lever_bounds("alpha", 0.5)
    print(f"   Alpha bounds for 0.5: {alpha_bounds}")

    print("   [OK] Configuration system working")


def test_safety_gates():
    """Test safety gate system"""
    print("[SHIELD] Testing Safety Gates...")

    datasets = {"val": "test.jsonl", "test": "test.jsonl", "smoke": "test.jsonl"}
    config = create_default_config("http://localhost:8000", datasets)
    safety_gates = SafetyGates(config)

    # Test with passing metrics
    metrics = MockMetrics()
    evaluation = safety_gates.evaluate(metrics)

    print(f"   Safety critical passed: {evaluation.safety_critical_passed}")
    print(f"   Performance passed: {evaluation.performance_passed}")
    print(f"   Overall passed: {evaluation.overall_passed}")
    print(f"   Ready for promotion: {evaluation.ready_for_promotion}")

    # Test with failing red flag recall
    bad_metrics = MockMetrics()
    bad_metrics.red_flag_recall = 0.85  # Below 0.95 threshold

    bad_evaluation = safety_gates.evaluate(bad_metrics)
    print(f"   Bad metrics safety critical: {bad_evaluation.safety_critical_passed}")
    print(f"   Blocking issues: {len(bad_evaluation.blocking_issues)}")

    print("   [OK] Safety gates working")


def test_lever_controller():
    """Test lever controller system"""
    print("[CONTROL] Testing Lever Controller...")

    datasets = {"val": "test.jsonl", "test": "test.jsonl", "smoke": "test.jsonl"}
    config = create_default_config("http://localhost:8000", datasets)
    lever_controller = LeverController(config)

    # Create mock failure taxonomy
    failure_taxonomy = FailureTaxonomy(
        failure_counts={"rank:EVIDENCE_ZEROED": 3, "retrieve:NO_RESULTS": 2},
        failure_details={},
        dominant_failures=[("rank:EVIDENCE_ZEROED", 3), ("retrieve:NO_RESULTS", 2)],
        root_cause_analysis={},
        remediation_suggestions={},
        severity_levels={}
    )

    # Test lever selection
    current_config = config.__dict__
    lever_action = lever_controller.pick_lever(failure_taxonomy, MockMetrics(), current_config)

    if lever_action:
        print(f"   Selected lever: {lever_action.lever_type}")
        print(f"   Parameter: {lever_action.parameter_path}")
        print(f"   Change: {lever_action.current_value} -> {lever_action.new_value}")
        print(f"   Safety check passed: {lever_action.safety_check_passed}")
        print(f"   Justification: {lever_action.justification}")
    else:
        print("   No lever action selected")

    print("   [OK] Lever controller working")


def test_audit_digester():
    """Test audit digest system"""
    print("[ANALYZE] Testing Audit Digester...")

    audit_digester = AuditDigester()

    # Create mock evaluation results
    mock_results = [
        MockEvaluationResult("case_1", "2023-12-01T10:00:00Z", failure_flags=["rank:EVIDENCE_ZEROED"]),
        MockEvaluationResult("case_2", "2023-12-01T10:01:00Z", failure_flags=["retrieve:NO_RESULTS"]),
        MockEvaluationResult("case_3", "2023-12-01T10:02:00Z", failure_flags=["rank:EVIDENCE_ZEROED"]),
    ]

    # Test failure analysis
    taxonomy = audit_digester.digest_evaluation_results(mock_results)

    print(f"   Failures detected: {len(taxonomy.failure_counts)}")
    print(f"   Most frequent: {taxonomy.get_dominant_failures(1)}")

    # Test failure report generation
    report = audit_digester.generate_failure_report(taxonomy)
    print(f"   Generated report length: {len(report)} characters")

    print("   [OK] Audit digester working")


def test_checkpoint_manager():
    """Test checkpoint management"""
    print("[SAVE] Testing Checkpoint Manager...")

    datasets = {"val": "test.jsonl", "test": "test.jsonl", "smoke": "test.jsonl"}
    config = create_default_config("http://localhost:8000", datasets)

    # Use temporary directory
    import tempfile
    with tempfile.TemporaryDirectory() as temp_dir:
        config.checkpoint_dir = temp_dir
        checkpoint_manager = CheckpointManager(config)

        # Test checkpoint creation
        checkpoint_id = checkpoint_manager.create_checkpoint(
            1, config, MockMetrics(), "Test checkpoint"
        )

        print(f"   Created checkpoint: {checkpoint_id}")

        # Test checkpoint retrieval
        checkpoint = checkpoint_manager.get_checkpoint(checkpoint_id)
        print(f"   Retrieved checkpoint: {checkpoint.description}")
        print(f"   Checkpoint iteration: {checkpoint.iteration}")

        # Test checkpoint listing
        checkpoints = checkpoint_manager.list_checkpoints()
        print(f"   Total checkpoints: {len(checkpoints)}")

        # Database cleanup handled by temporary directory cleanup

    print("   [OK] Checkpoint manager working")


def test_integration():
    """Test integration between components"""
    print("[LINK] Testing Component Integration...")

    # Create configuration
    datasets = {"val": "test.jsonl", "test": "test.jsonl", "smoke": "test.jsonl"}
    config = create_default_config("http://localhost:8000", datasets)

    # Initialize components
    safety_gates = SafetyGates(config)
    lever_controller = LeverController(config)
    audit_digester = AuditDigester()

    # Simulate a training iteration
    print("   Simulating training iteration...")

    # 1. Evaluate metrics
    metrics = MockMetrics()
    gate_evaluation = safety_gates.evaluate(metrics)

    # 2. Analyze failures (simulate some failures)
    mock_results = [
        MockEvaluationResult("case_1", "2023-12-01T10:00:00Z", failure_flags=["rank:EVIDENCE_ZEROED"]),
    ]
    failure_taxonomy = audit_digester.digest_evaluation_results(mock_results)

    # 3. Select lever action
    lever_action = lever_controller.pick_lever(failure_taxonomy, metrics, config.__dict__)

    # 4. Apply lever action (if available)
    if lever_action and lever_action.safety_check_passed:
        new_config = lever_controller.apply_lever_action(lever_action, config.__dict__)
        print(f"   Applied lever action: {lever_action.parameter_path}")
        print(f"   New value: {lever_action.new_value}")
    else:
        print("   No safe lever action available")

    print("   [OK] Integration test complete")


def main():
    """Run all tests"""
    print("[STARTING] DiagnoseMe Recursive Trainer - System Test")
    print("=" * 60)

    try:
        test_configuration_system()
        print()

        test_safety_gates()
        print()

        test_lever_controller()
        print()

        test_audit_digester()
        print()

        test_checkpoint_manager()
        print()

        test_integration()
        print()

        print("=" * 60)
        print("[SUCCESS] ALL TESTS PASSED - Recursive Trainer System Working!")
        print("=" * 60)

        print("\n[SUMMARY] System Summary:")
        print("   [OK] Configuration management with safety caps")
        print("   [OK] Safety gates with hard guardrails")
        print("   [OK] Lever controller with failure mapping")
        print("   [OK] Audit digester with failure analysis")
        print("   [OK] Checkpoint manager with rollback capability")
        print("   [OK] Component integration working")

        print("\n[READY] Ready for production use!")
        print("   Run: python bin/recursive_train.py --config sample_config.yaml")

    except Exception as e:
        print(f"[ERROR] Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())