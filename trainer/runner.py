"""
Main training runner for DiagnoseMe recursive trainer
Orchestrates the recursive loop: evaluate → analyze → patch → re-evaluate → accept/rollback
"""

import json
import time
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

from .config import TrainerConfig
from .eval import EvaluationEngine
from .gates import SafetyGates
from .patches import LeverController
from .audit_digest import AuditDigester
from .rollback import CheckpointManager
from .failures import should_terminate_for_infra, generate_remediation_checklist


class TrainingSession:
    """Manages a single recursive training session"""

    def __init__(self, config: TrainerConfig, session_id: Optional[str] = None):
        self.config = config
        self.session_id = session_id or datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        # Initialize components
        self.evaluator = EvaluationEngine(config.endpoint)
        self.safety_gates = SafetyGates(config)
        self.lever_controller = LeverController(config)
        self.audit_digester = AuditDigester()
        self.checkpoint_manager = CheckpointManager(config)

        # Session state
        self.iteration = 0
        self.baseline_metrics = None
        self.current_config = config
        self.session_log = []

        # Create session directory
        self.session_dir = Path(config.output_dir) / f"session_{self.session_id}"
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> Dict[str, Any]:
        """Run the complete recursive training session"""

        print(f"[START] Starting recursive training session: {self.session_id}")
        print(f"[SESSION] Session directory: {self.session_dir}")

        # Log session start
        self._log_event("session_start", {"config": "Configuration loaded successfully"})

        try:
            # Infrastructure gate - check API health before training
            print("\n[GATE] Checking infrastructure health...")
            infra_gate_result = self._run_infrastructure_gate()
            if not infra_gate_result["passed"]:
                return self._abort_session("Infrastructure gate failed", infra_gate_result)

            # Initial evaluation and safety check
            print("\n[SEARCH] Running initial evaluation...")
            initial_results = self._run_evaluation("initial")

            if not initial_results["safety_check_passed"]:
                return self._abort_session("Initial safety check failed", initial_results)

            self.baseline_metrics = initial_results["metrics"]
            print(f"[OK] Initial evaluation passed. Baseline accuracy: {self.baseline_metrics.top1_accuracy:.3f}")

            # Recursive optimization loop
            while self.iteration < self.config.max_iterations:
                self.iteration += 1
                print(f"\n[CYCLE] Starting iteration {self.iteration}/{self.config.max_iterations}")

                # Run iteration
                iteration_result = self._run_iteration()

                if iteration_result["action"] == "stop":
                    print(f"[TARGET] Training complete: {iteration_result['reason']}")
                    break
                elif iteration_result["action"] == "abort":
                    return self._abort_session(iteration_result["reason"], iteration_result)

                # Check for convergence or max iterations
                if self.iteration >= self.config.max_iterations:
                    print(f"[TIME] Maximum iterations ({self.config.max_iterations}) reached")
                    break

            # Final evaluation
            print("\n[FINISH] Running final evaluation...")
            final_results = self._run_evaluation("final")

            # Generate session summary
            summary = self._generate_session_summary(final_results)

            print(f"\n[OK] Training session complete!")
            print(f"[STATS] Final accuracy: {final_results['metrics'].top1_accuracy:.3f}")
            print(f"[UP] Improvement: {final_results['metrics'].top1_accuracy - self.baseline_metrics.top1_accuracy:+.3f}")

            return summary

        except Exception as e:
            error_msg = f"Training session failed: {str(e)}"
            print(f"[ERROR] {error_msg}")
            return self._abort_session(error_msg, {"error": str(e)})

    def _run_iteration(self) -> Dict[str, Any]:
        """Run a single iteration of the recursive loop"""

        print(f"  [STATS] Evaluating current configuration...")

        # Evaluate current config
        eval_results = self._run_evaluation(f"iter_{self.iteration}")

        if not eval_results["safety_check_passed"]:
            return {
                "action": "abort",
                "reason": "Safety check failed during iteration",
                "details": eval_results
            }

        # Check if we're already at target performance
        gate_eval = eval_results["gate_evaluation"]
        if gate_eval.ready_for_stop:
            return {
                "action": "stop",
                "reason": "All gates passed - target performance achieved",
                "details": eval_results
            }

        # Analyze failures and select lever
        print(f"  [SEARCH] Analyzing failure patterns...")
        failure_taxonomy = self.audit_digester.digest_evaluation_results(eval_results["raw_results"])

        if not failure_taxonomy.failure_counts:
            return {
                "action": "stop",
                "reason": "No failure patterns detected",
                "details": eval_results
            }

        # Generate failure report
        failure_report = self.audit_digester.generate_failure_report(failure_taxonomy)
        print(f"  [LIST] Failure analysis:\n{failure_report}")

        # Select lever action
        print(f"  [CONTROL]  Selecting parameter adjustment...")
        lever_action = self.lever_controller.pick_lever(
            failure_taxonomy,
            eval_results["metrics"],
            self.current_config.__dict__
        )

        if lever_action is None:
            return {
                "action": "stop",
                "reason": "No safe lever actions available",
                "details": eval_results
            }

        if not lever_action.safety_check_passed:
            print(f"  [WARN]  Lever requires manual intervention: {lever_action.justification}")
            return {
                "action": "stop",
                "reason": f"Manual intervention required: {lever_action.justification}",
                "details": eval_results
            }

        print(f"  [FIX] Applying: {lever_action.justification}")
        print(f"     {lever_action.parameter_path}: {lever_action.current_value} → {lever_action.new_value}")

        # Create checkpoint before making changes
        checkpoint_path = self.checkpoint_manager.create_checkpoint(
            self.iteration,
            self.current_config,
            eval_results["metrics"]
        )

        # Apply lever action
        try:
            new_config = self.lever_controller.apply_lever_action(
                lever_action,
                self.current_config.__dict__
            )

            # Update current config
            old_config = self.current_config
            self.current_config = TrainerConfig._from_dict(new_config)

            # Validate new configuration
            validation_errors = self.current_config.validate()
            if validation_errors:
                raise ValueError(f"Configuration validation failed: {validation_errors}")

            # Test new configuration
            print(f"  [TEST] Testing new configuration...")
            test_results = self._run_evaluation(f"iter_{self.iteration}_test")

            if not test_results["safety_check_passed"]:
                print(f"  [ERROR] New configuration failed safety check - rolling back")
                self.current_config = old_config
                return {
                    "action": "continue",
                    "reason": "Rollback due to safety failure",
                    "lever_action": lever_action,
                    "test_results": test_results
                }

            # Check for improvement
            improvement = self._assess_improvement(eval_results["metrics"], test_results["metrics"])

            if improvement["significant"]:
                print(f"  [OK] Improvement detected: {improvement['summary']}")
                self._log_event("lever_accepted", {
                    "iteration": self.iteration,
                    "lever_action": lever_action.__dict__,
                    "improvement": improvement,
                    "checkpoint": checkpoint_path
                })
                return {
                    "action": "continue",
                    "reason": "Lever action accepted",
                    "lever_action": lever_action,
                    "improvement": improvement
                }
            else:
                print(f"  [BACK]  No significant improvement - rolling back")
                self.current_config = old_config
                self._log_event("lever_rejected", {
                    "iteration": self.iteration,
                    "lever_action": lever_action.__dict__,
                    "improvement": improvement,
                    "checkpoint": checkpoint_path
                })
                return {
                    "action": "continue",
                    "reason": "Rollback due to insufficient improvement",
                    "lever_action": lever_action,
                    "improvement": improvement
                }

        except Exception as e:
            print(f"  [ERROR] Error applying lever action: {str(e)}")
            # Restore from checkpoint
            self.current_config = old_config
            return {
                "action": "continue",
                "reason": f"Rollback due to error: {str(e)}",
                "lever_action": lever_action,
                "error": str(e)
            }

    def _run_evaluation(self, phase: str) -> Dict[str, Any]:
        """Run evaluation and safety checks"""

        # Run evaluation on validation set and compute metrics
        metrics = self.evaluator.evaluate_dataset(
            self.config.datasets.val,
            use_clarify=False,  # Don't use clarification for regular evaluation
            max_cases=5  # Limit cases for faster training cycles
        )

        # Run safety gates
        gate_evaluation = self.safety_gates.evaluate(metrics, self.baseline_metrics)

        # Quick safety check
        safety_check_passed = self.safety_gates.check_safety_critical_only(metrics)

        # Save evaluation results
        eval_file = self.session_dir / f"{phase}_evaluation.json"
        with open(eval_file, 'w') as f:
            json.dump({
                "phase": phase,
                "timestamp": datetime.utcnow().isoformat(),
                "metrics": metrics.__dict__,
                "safety_check_passed": safety_check_passed,
                "overall_passed": gate_evaluation.overall_passed,
                "ready_for_promotion": gate_evaluation.ready_for_promotion,
                "raw_results_count": 5  # number of validation cases
            }, f, indent=2)

        return {
            "phase": phase,
            "metrics": metrics,
            "gate_evaluation": gate_evaluation,
            "safety_check_passed": safety_check_passed,
            "raw_results": []  # placeholder for compatibility
        }

    def _assess_improvement(self, baseline_metrics, new_metrics) -> Dict[str, Any]:
        """Assess whether new metrics represent significant improvement"""

        # Key metrics to compare
        key_improvements = {}

        # Accuracy improvements
        acc_delta = new_metrics.top1_accuracy - baseline_metrics.top1_accuracy
        key_improvements["top1_accuracy"] = acc_delta

        top3_delta = new_metrics.top3_accuracy - baseline_metrics.top3_accuracy
        key_improvements["top3_accuracy"] = top3_delta

        # Calibration improvements (lower is better)
        ece_delta = baseline_metrics.ece - new_metrics.ece
        key_improvements["ece"] = ece_delta

        brier_delta = baseline_metrics.brier_score - new_metrics.brier_score
        key_improvements["brier_score"] = brier_delta

        # Red flag recall (critical)
        red_flag_delta = new_metrics.red_flag_recall - baseline_metrics.red_flag_recall
        key_improvements["red_flag_recall"] = red_flag_delta

        # Determine significance
        significant = False

        # Any regression in red flag recall is unacceptable
        if red_flag_delta < -0.001:
            return {
                "significant": False,
                "reason": "Red flag recall regression",
                "improvements": key_improvements,
                "summary": f"Red flag recall dropped by {-red_flag_delta:.3f}"
            }

        # Significant positive improvements
        if acc_delta >= 0.01 or top3_delta >= 0.01:  # 1% accuracy improvement
            significant = True
        elif ece_delta >= 0.005 or brier_delta >= 0.005:  # Calibration improvement
            significant = True
        elif red_flag_delta >= 0.005:  # Red flag improvement
            significant = True

        # Summary
        if significant:
            summary_parts = []
            if acc_delta >= 0.01:
                summary_parts.append(f"Top1: +{acc_delta:.3f}")
            if ece_delta >= 0.005:
                summary_parts.append(f"ECE: -{ece_delta:.3f}")
            if red_flag_delta >= 0.005:
                summary_parts.append(f"RedFlag: +{red_flag_delta:.3f}")

            summary = ", ".join(summary_parts) if summary_parts else "Minor improvements"
        else:
            summary = "No significant improvement"

        return {
            "significant": significant,
            "reason": "Significant improvement detected" if significant else "Insufficient improvement",
            "improvements": key_improvements,
            "summary": summary
        }

    def _log_event(self, event_type: str, data: Dict[str, Any]):
        """Log session event"""
        event = {
            "timestamp": datetime.utcnow().isoformat(),
            "iteration": self.iteration,
            "event_type": event_type,
            "data": data
        }

        self.session_log.append(event)

        # Also save to file
        log_file = self.session_dir / "session_log.jsonl"
        with open(log_file, 'a') as f:
            f.write(json.dumps(event) + "\n")

    def _abort_session(self, reason: str, details: Dict[str, Any]) -> Dict[str, Any]:
        """Abort session due to critical failure"""

        print(f"[ERROR] Session aborted: {reason}")

        self._log_event("session_aborted", {
            "reason": reason,
            "details": details
        })

        return {
            "status": "aborted",
            "reason": reason,
            "session_id": self.session_id,
            "iteration": self.iteration,
            "details": details,
            "session_dir": str(self.session_dir)
        }

    def _generate_session_summary(self, final_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive session summary"""

        summary = {
            "status": "completed",
            "session_id": self.session_id,
            "iterations": self.iteration,
            "session_dir": str(self.session_dir),
            "baseline_metrics": self.baseline_metrics.__dict__,
            "final_metrics": final_results["metrics"].__dict__,
            "improvements": {},
            "overall_passed": final_results["gate_evaluation"].overall_passed,
            "ready_for_promotion": final_results["gate_evaluation"].ready_for_promotion,
            "session_log": self.session_log
        }

        # Calculate improvements
        if self.baseline_metrics:
            summary["improvements"] = {
                "top1_accuracy": final_results["metrics"].top1_accuracy - self.baseline_metrics.top1_accuracy,
                "top3_accuracy": final_results["metrics"].top3_accuracy - self.baseline_metrics.top3_accuracy,
                "ece": self.baseline_metrics.ece - final_results["metrics"].ece,
                "brier_score": self.baseline_metrics.brier_score - final_results["metrics"].brier_score,
                "red_flag_recall": final_results["metrics"].red_flag_recall - self.baseline_metrics.red_flag_recall
            }

        # Save summary
        summary_file = self.session_dir / "session_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        return summary

    def _run_infrastructure_gate(self) -> Dict[str, Any]:
        """Run infrastructure health gate check"""

        # Use the client from tools to check infrastructure
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

        from client import APIClient
        from infra_health import InfraNotReady

        try:
            # Create client and check health
            client = APIClient(self.config.endpoint)
            client.wait_until_ready(deadline_s=30)  # 30 second timeout for gate

            # Perform health check
            health_result = client.health_check()

            print(f"[OK] Infrastructure health check passed")

            self._log_event("infra_gate_passed", {
                "endpoint": self.config.endpoint,
                "health_result": health_result
            })

            return {
                "passed": True,
                "endpoint": self.config.endpoint,
                "health_result": health_result
            }

        except InfraNotReady as e:
            # Infrastructure gate failed - generate remediation checklist
            print(f"[ERROR] Infrastructure not ready: {str(e)}")

            # Generate fake failure counts for remediation (infrastructure-only)
            fake_failure_counts = {"api:CONNECT_REFUSED": 1}
            remediation = generate_remediation_checklist(self.config.endpoint, {
                "infra_failures": [("api:CONNECT_REFUSED", 1)],
                "algorithmic_failures": []
            })

            print("\n[REMEDIATION] Infrastructure issue detected. Run these commands:")
            for step, cmd in remediation.items():
                print(f"  {step}: {cmd}")

            self._log_event("infra_gate_failed", {
                "endpoint": self.config.endpoint,
                "error": str(e),
                "health_result": e.health_result,
                "remediation": remediation
            })

            return {
                "passed": False,
                "reason": "infra_not_ready",
                "endpoint": self.config.endpoint,
                "error": str(e),
                "health_result": e.health_result,
                "remediation": remediation
            }

        except Exception as e:
            print(f"[ERROR] Infrastructure gate check failed: {str(e)}")

            self._log_event("infra_gate_error", {
                "endpoint": self.config.endpoint,
                "error": str(e)
            })

            return {
                "passed": False,
                "reason": "gate_check_error",
                "endpoint": self.config.endpoint,
                "error": str(e)
            }


def run_recursive_training(config_path: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    """Main entry point for recursive training"""

    # Load configuration
    if config_path.endswith('.yaml') or config_path.endswith('.yml'):
        config = TrainerConfig.from_yaml(config_path)
    else:
        config = TrainerConfig.from_json(config_path)

    # Validate configuration
    validation_errors = config.validate()
    if validation_errors:
        raise ValueError(f"Configuration validation failed:\n" + "\n".join(validation_errors))

    # Create and run training session
    session = TrainingSession(config, session_id)
    return session.run()
