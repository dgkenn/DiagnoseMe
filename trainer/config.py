"""
Configuration management for DiagnoseMe recursive trainer
YAML/JSON config loader with validation and safety caps
"""

import yaml
import json
import pathlib
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class LeverCaps:
    """Safety caps for allowed parameter adjustments"""
    alpha_min: float = 0.2
    alpha_max: float = 0.8
    alpha_delta: float = 0.05

    nprobe_max: int = 64
    nprobe_delta: int = 4

    topk_min: int = 100
    topk_max: int = 400
    topk_delta: int = 50

    prior_delta_max: float = 0.02
    evidence_weight_delta_max: float = 0.05


@dataclass
class SafetyGates:
    """Hard safety requirements - never compromise"""
    red_flag_recall_min: float = 0.95
    top1_accuracy_min: float = 0.65
    top3_accuracy_min: float = 0.90
    ece_max: float = 0.05
    brier_max: float = 0.15
    clarify_turns_max: float = 2.0
    clarify_delta_top1_min: float = 0.10
    clarify_entropy_reduction_min: float = 0.30
    latency_p50_max: float = 3.0
    latency_p95_max: float = 5.0
    citation_sufficiency_min: float = 0.95
    regression_tolerance: float = 0.02
    ece_regression_tolerance: float = 0.01


@dataclass
class DatasetPaths:
    """Dataset file paths"""
    val: str
    test: str
    smoke: str


@dataclass
class TrainerConfig:
    """Main training configuration"""

    # API Configuration
    endpoint: str
    datasets: DatasetPaths
    safety_gates: SafetyGates
    lever_caps: LeverCaps

    # Optional parameters with defaults
    timeout: float = 30.0
    max_retries: int = 3
    max_iterations: int = 12
    parallel_limit: int = 4
    rate_limit_delay: float = 0.1
    output_dir: str = "reports"
    checkpoint_dir: str = "checkpoints"
    model_config: Dict[str, Any] = None
    calibration_method: str = "isotonic"  # or "platt"

    def __post_init__(self):
        if self.model_config is None:
            self.model_config = {
                "retrieval": {
                    "alpha": 0.5,
                    "nprobe": 32,
                    "topk": 200
                },
                "scoring": {
                    "prior_weights": {},
                    "evidence_weights": {}
                },
                "parser": {
                    "discriminators": {},
                    "negation_rules": {}
                }
            }

    @classmethod
    def from_yaml(cls, config_path: str) -> "TrainerConfig":
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)

        return cls._from_dict(data)

    @classmethod
    def from_json(cls, config_path: str) -> "TrainerConfig":
        """Load configuration from JSON file"""
        with open(config_path, 'r') as f:
            data = json.load(f)

        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "TrainerConfig":
        """Create config from dictionary"""

        # Extract nested structures
        datasets = DatasetPaths(**data.get("datasets", {}))
        safety_gates = SafetyGates(**data.get("safety_gates", {}))
        lever_caps = LeverCaps(**data.get("lever_caps", {}))

        # Remove nested structures from main data
        main_data = {k: v for k, v in data.items()
                    if k not in ["datasets", "safety_gates", "lever_caps"]}

        return cls(
            datasets=datasets,
            safety_gates=safety_gates,
            lever_caps=lever_caps,
            **main_data
        )

    def to_yaml(self, config_path: str):
        """Save configuration to YAML file"""
        data = asdict(self)

        # Ensure directory exists
        pathlib.Path(config_path).parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def to_json(self, config_path: str):
        """Save configuration to JSON file"""
        data = asdict(self)

        # Ensure directory exists
        pathlib.Path(config_path).parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            json.dump(data, f, indent=2)

    def validate(self) -> List[str]:
        """Validate configuration and return list of errors"""
        errors = []

        # Validate safety gates
        if self.safety_gates.red_flag_recall_min < 0.9:
            errors.append("red_flag_recall_min must be >= 0.9 for safety")

        if self.safety_gates.top1_accuracy_min < 0.5:
            errors.append("top1_accuracy_min must be >= 0.5")

        if self.safety_gates.ece_max > 0.1:
            errors.append("ece_max should be <= 0.1 for well-calibrated model")

        # Validate lever caps
        if self.lever_caps.alpha_min >= self.lever_caps.alpha_max:
            errors.append("alpha_min must be < alpha_max")

        if self.lever_caps.topk_min >= self.lever_caps.topk_max:
            errors.append("topk_min must be < topk_max")

        # Validate dataset paths
        for name, path in [
            ("val", self.datasets.val),
            ("test", self.datasets.test),
            ("smoke", self.datasets.smoke)
        ]:
            if not pathlib.Path(path).exists():
                errors.append(f"Dataset file not found: {name} -> {path}")

        return errors

    def create_checkpoint(self, iteration: int, metrics: Dict[str, Any]) -> str:
        """Create a checkpoint with timestamp and metrics"""
        checkpoint_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "iteration": iteration,
            "config": asdict(self),
            "metrics": metrics
        }

        checkpoint_dir = pathlib.Path(self.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoint_dir / f"iter_{iteration:03d}_checkpoint.json"

        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)

        return str(checkpoint_path)

    def get_lever_bounds(self, lever_type: str, current_value: Any) -> tuple:
        """Get the allowed bounds for a specific lever adjustment"""

        if lever_type == "alpha":
            min_val = max(self.lever_caps.alpha_min,
                         current_value - self.lever_caps.alpha_delta)
            max_val = min(self.lever_caps.alpha_max,
                         current_value + self.lever_caps.alpha_delta)
            return (min_val, max_val)

        elif lever_type == "nprobe":
            min_val = max(4, current_value - self.lever_caps.nprobe_delta)
            max_val = min(self.lever_caps.nprobe_max,
                         current_value + self.lever_caps.nprobe_delta)
            return (min_val, max_val)

        elif lever_type == "topk":
            min_val = max(self.lever_caps.topk_min,
                         current_value - self.lever_caps.topk_delta)
            max_val = min(self.lever_caps.topk_max,
                         current_value + self.lever_caps.topk_delta)
            return (min_val, max_val)

        else:
            raise ValueError(f"Unknown lever type: {lever_type}")


def create_default_config(endpoint: str, datasets: Dict[str, str]) -> TrainerConfig:
    """Create a default configuration with safety-first settings"""

    return TrainerConfig(
        endpoint=endpoint,
        datasets=DatasetPaths(**datasets),
        safety_gates=SafetyGates(),
        lever_caps=LeverCaps(),
        max_iterations=12,
        output_dir="reports",
        checkpoint_dir="checkpoints"
    )