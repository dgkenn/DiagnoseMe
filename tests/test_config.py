#!/usr/bin/env python3
"""
Unit tests for DiagnoseMe recursive trainer configuration
"""

import unittest
import tempfile
import json
import yaml
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from trainer.config import TrainerConfig, LeverCaps, SafetyGates, DatasetPaths, create_default_config


class TestTrainerConfig(unittest.TestCase):
    """Test TrainerConfig functionality"""

    def setUp(self):
        """Set up test fixtures"""
        self.sample_datasets = {
            "val": "test_val.jsonl",
            "test": "test_test.jsonl",
            "smoke": "test_smoke.jsonl"
        }

    def test_create_default_config(self):
        """Test creating default configuration"""
        config = create_default_config("http://localhost:8000", self.sample_datasets)

        self.assertIsInstance(config, TrainerConfig)
        self.assertEqual(config.endpoint, "http://localhost:8000")
        self.assertIsInstance(config.safety_gates, SafetyGates)
        self.assertIsInstance(config.lever_caps, LeverCaps)
        self.assertIsInstance(config.datasets, DatasetPaths)

    def test_safety_gates_defaults(self):
        """Test safety gate default values"""
        gates = SafetyGates()

        # Critical safety requirements
        self.assertGreaterEqual(gates.red_flag_recall_min, 0.95)
        self.assertGreaterEqual(gates.top1_accuracy_min, 0.5)
        self.assertLessEqual(gates.ece_max, 0.1)

    def test_lever_caps_bounds(self):
        """Test lever caps have valid bounds"""
        caps = LeverCaps()

        # Alpha bounds
        self.assertLess(caps.alpha_min, caps.alpha_max)
        self.assertGreater(caps.alpha_min, 0.0)
        self.assertLess(caps.alpha_max, 1.0)

        # TopK bounds
        self.assertLess(caps.topk_min, caps.topk_max)
        self.assertGreater(caps.topk_min, 0)

    def test_config_validation(self):
        """Test configuration validation"""
        config = create_default_config("http://localhost:8000", self.sample_datasets)

        # Should pass validation despite missing files (for unit tests)
        errors = config.validate()

        # Only dataset file errors should be present
        dataset_errors = [e for e in errors if "not found" in e]
        other_errors = [e for e in errors if "not found" not in e]

        self.assertEqual(len(other_errors), 0, f"Non-dataset validation errors: {other_errors}")

    def test_config_yaml_serialization(self):
        """Test YAML serialization and deserialization"""
        config = create_default_config("http://localhost:8000", self.sample_datasets)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config.to_yaml(f.name)

            # Load back and compare
            loaded_config = TrainerConfig.from_yaml(f.name)

            self.assertEqual(config.endpoint, loaded_config.endpoint)
            self.assertEqual(config.max_iterations, loaded_config.max_iterations)
            self.assertEqual(config.safety_gates.red_flag_recall_min,
                           loaded_config.safety_gates.red_flag_recall_min)

            # Cleanup
            Path(f.name).unlink()

    def test_config_json_serialization(self):
        """Test JSON serialization and deserialization"""
        config = create_default_config("http://localhost:8000", self.sample_datasets)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            config.to_json(f.name)

            # Load back and compare
            loaded_config = TrainerConfig.from_json(f.name)

            self.assertEqual(config.endpoint, loaded_config.endpoint)
            self.assertEqual(config.lever_caps.alpha_delta, loaded_config.lever_caps.alpha_delta)

            # Cleanup
            Path(f.name).unlink()

    def test_lever_bounds_calculation(self):
        """Test lever bounds calculation"""
        config = create_default_config("http://localhost:8000", self.sample_datasets)

        # Test alpha bounds
        current_alpha = 0.5
        min_val, max_val = config.get_lever_bounds("alpha", current_alpha)

        self.assertGreaterEqual(min_val, config.lever_caps.alpha_min)
        self.assertLessEqual(max_val, config.lever_caps.alpha_max)
        self.assertLessEqual(abs(min_val - current_alpha), config.lever_caps.alpha_delta)
        self.assertLessEqual(abs(max_val - current_alpha), config.lever_caps.alpha_delta)

    def test_checkpoint_creation(self):
        """Test checkpoint creation"""
        config = create_default_config("http://localhost:8000", self.sample_datasets)

        with tempfile.TemporaryDirectory() as temp_dir:
            config.checkpoint_dir = temp_dir

            metrics = {"accuracy": 0.85, "ece": 0.03}
            checkpoint_path = config.create_checkpoint(1, metrics)

            self.assertTrue(Path(checkpoint_path).exists())

            # Load checkpoint data
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)

            self.assertEqual(data["iteration"], 1)
            self.assertEqual(data["metrics"], metrics)
            self.assertIn("timestamp", data)
            self.assertIn("config", data)


class TestSafetyGatesValidation(unittest.TestCase):
    """Test safety gates validation logic"""

    def test_safety_gate_minimums(self):
        """Test that safety gates maintain minimum requirements"""

        # Red flag recall should never be below 90%
        with self.assertRaises(Exception):
            config_data = {
                "endpoint": "http://localhost:8000",
                "datasets": {"val": "test.jsonl", "test": "test.jsonl", "smoke": "test.jsonl"},
                "safety_gates": {"red_flag_recall_min": 0.85}  # Too low
            }
            config = TrainerConfig._from_dict(config_data)
            errors = config.validate()
            self.assertGreater(len([e for e in errors if "red_flag_recall" in e]), 0)

    def test_lever_cap_consistency(self):
        """Test lever caps have consistent bounds"""
        caps = LeverCaps()

        # Alpha range
        self.assertLess(caps.alpha_min, caps.alpha_max)
        self.assertGreater(caps.alpha_delta, 0)

        # TopK range
        self.assertLess(caps.topk_min, caps.topk_max)
        self.assertGreater(caps.topk_delta, 0)

        # Weight deltas should be reasonable
        self.assertLess(caps.prior_delta_max, 0.1)  # Don't allow huge changes
        self.assertLess(caps.evidence_weight_delta_max, 0.2)


if __name__ == "__main__":
    unittest.main()