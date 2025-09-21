#!/usr/bin/env python3
"""
CLI entrypoint for DiagnoseMe Recursive Trainer

Usage:
    python bin/recursive_train.py --config config.yaml
    python bin/recursive_train.py --config config.json --session-id my_session
    python bin/recursive_train.py --create-default-config config.yaml --endpoint http://localhost:8000
"""

import argparse
import sys
import json
from pathlib import Path
from typing import Optional

# Add parent directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from trainer import run_recursive_training, TrainerConfig
from trainer.config import create_default_config


def create_sample_config(config_path: str, endpoint: str):
    """Create a sample configuration file"""

    # Sample dataset paths (user will need to update these)
    datasets = {
        "val": "data/validation_set.jsonl",
        "test": "data/test_set.jsonl",
        "smoke": "data/smoke_test.jsonl"
    }

    config = create_default_config(endpoint, datasets)

    # Save configuration
    if config_path.endswith('.yaml') or config_path.endswith('.yml'):
        config.to_yaml(config_path)
    else:
        config.to_json(config_path)

    print(f"[SUCCESS] Created sample configuration: {config_path}")
    print(f"[WARNING] Please update dataset paths in the configuration file")

def validate_config_file(config_path: str) -> bool:
    """Validate that configuration file exists and is readable"""

    path = Path(config_path)
    if not path.exists():
        print(f"[ERROR] Configuration file not found: {config_path}")
        return False

    try:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            config = TrainerConfig.from_yaml(config_path)
        else:
            config = TrainerConfig.from_json(config_path)

        # Validate configuration
        validation_errors = config.validate()
        if validation_errors:
            print(f"[ERROR] Configuration validation failed:")
            for error in validation_errors:
                print(f"   - {error}")
            return False

        print(f"[SUCCESS] Configuration file valid: {config_path}")
        return True

    except Exception as e:
        print(f"[ERROR] Error loading configuration: {str(e)}")
        return False

def main():
    parser = argparse.ArgumentParser(
        description="DiagnoseMe Recursive Trainer - Autonomous safety-first optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run training with configuration file
  python bin/recursive_train.py --config training_config.yaml

  # Create a default configuration
  python bin/recursive_train.py --create-default-config config.yaml --endpoint http://localhost:8000

  # Run with custom session ID
  python bin/recursive_train.py --config config.yaml --session-id experiment_1

  # Validate configuration without running
  python bin/recursive_train.py --config config.yaml --validate-only

Safety Notes:
  • The trainer follows safety-first principles: SAFETY -> EVIDENCE -> CALIBRATION -> SPEED -> UX
  • Red flag recall must maintain >=95% at all times
  • All parameter changes are reversible with automatic rollback
  • Comprehensive audit trail is maintained for all changes
        """
    )

    # Main arguments
    parser.add_argument(
        "--config",
        type=str,
        help="Path to training configuration file (YAML or JSON)"
    )

    parser.add_argument(
        "--session-id",
        type=str,
        help="Custom session ID for this training run"
    )

    # Configuration management
    parser.add_argument(
        "--create-default-config",
        type=str,
        metavar="CONFIG_PATH",
        help="Create a default configuration file at specified path"
    )

    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://localhost:8000",
        help="DiagnoseMe API endpoint (default: http://localhost:8000)"
    )

    # Validation
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate configuration file without running training"
    )

    # Utility functions
    parser.add_argument(
        "--version",
        action="version",
        version="DiagnoseMe Recursive Trainer 1.0.0"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    args = parser.parse_args()

    # Handle create default config
    if args.create_default_config:
        try:
            create_sample_config(args.create_default_config, args.endpoint)
            return 0
        except Exception as e:
            print(f"[ERROR] Failed to create configuration: {str(e)}")
            return 1

    # Require config file for other operations
    if not args.config:
        print("[ERROR] Configuration file required. Use --config CONFIG_PATH")
        print("   Use --create-default-config to create a sample configuration")
        return 1

    # Validate configuration
    if not validate_config_file(args.config):
        return 1

    # Handle validate-only
    if args.validate_only:
        print("[SUCCESS] Configuration validation successful")
        return 0

    # Load and run training
    try:
        print("[STARTING] DiagnoseMe Recursive Trainer")
        print(f"[CONFIG] Configuration: {args.config}")

        if args.session_id:
            print(f"[INFO] Session ID: {args.session_id}")

        print("=" * 60)

        # Run training
        result = run_recursive_training(args.config, args.session_id)

        # Print results summary
        print("\n" + "=" * 60)
        print("[COMPLETE] TRAINING COMPLETE")
        print("=" * 60)

        print(f"Status: {result['status']}")
        print(f"Session ID: {result['session_id']}")
        print(f"Iterations: {result.get('iterations', 0)}")

        if result['status'] == 'completed':
            improvements = result.get('improvements', {})
            print(f"[IMPROVEMENT] Top-1 Accuracy: {improvements.get('top1_accuracy', 0):+.3f}")
            print(f"[IMPROVEMENT] Top-3 Accuracy: {improvements.get('top3_accuracy', 0):+.3f}")
            print(f"[IMPROVEMENT] ECE Improvement: {improvements.get('ece', 0):+.3f}")
            print(f"[IMPROVEMENT] Red Flag Recall: {improvements.get('red_flag_recall', 0):+.3f}")

            gate_eval = result.get('gate_evaluation', {})
            if gate_eval.get('ready_for_promotion', False):
                print("[SUCCESS] Model ready for promotion!")
            elif gate_eval.get('ready_for_stop', False):
                print("[SUCCESS] Training objectives achieved")

        print(f"[INFO] Session directory: {result.get('session_dir', 'N/A')}")

        # Return appropriate exit code
        if result['status'] == 'completed':
            return 0
        elif result['status'] == 'aborted':
            print(f"[ERROR] Training aborted: {result.get('reason', 'Unknown')}")
            return 1
        else:
            return 2

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Training interrupted by user")
        return 130
    except Exception as e:
        print(f"\n[ERROR] Training failed: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())