"""
DiagnoseMe Recursive Trainer Package

A safety-first autonomous training system that uses the model's HTTP API
plus a self-patching loop to iteratively improve diagnostic performance.

Safety-first priority order: SAFETY → EVIDENCE → CALIBRATION → SPEED → UX
"""

from .config import TrainerConfig, LeverCaps, SafetyGates, DatasetPaths
from .eval import EvaluationEngine, EvaluationMetrics
from .gates import SafetyGates as GateEvaluator, GateResult, GateEvaluation
from .patches import LeverController, LeverAction, LeverType
from .audit_digest import AuditDigester, FailureTaxonomy
from .runner import TrainingSession, run_recursive_training
from .rollback import CheckpointManager, Checkpoint
from .clarify_harness import ClarificationHarness, ClarificationSession, ClarificationTurn

__version__ = "1.0.0"
__author__ = "DiagnoseMe Training Team"

__all__ = [
    "TrainerConfig",
    "LeverCaps",
    "SafetyGates",
    "DatasetPaths",
    "EvaluationEngine",
    "EvaluationMetrics",
    "GateEvaluator",
    "GateResult",
    "GateEvaluation",
    "LeverController",
    "LeverAction",
    "LeverType",
    "AuditDigester",
    "FailureTaxonomy",
    "TrainingSession",
    "run_recursive_training",
    "CheckpointManager",
    "Checkpoint",
    "ClarificationHarness",
    "ClarificationSession",
    "ClarificationTurn",
]