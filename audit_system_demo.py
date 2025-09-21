#!/usr/bin/env python3
"""
Demonstration of the comprehensive audit system capabilities
Shows privacy-safe logging, bias detection, and auto-tuning features
"""

import json
import requests
from pathlib import Path
from typing import Dict, Any

from src.audit import AuditLogger, BiasDetector, AutoTuner
from src.data_models import LearningEvent


def demo_audit_system():
    """Demonstrate the comprehensive audit system"""
    print("=" * 70)
    print("DIAGNOSEME COMPREHENSIVE AUDIT SYSTEM DEMONSTRATION")
    print("=" * 70)

    # Initialize audit components
    audit_logger = AuditLogger()
    bias_detector = BiasDetector()
    auto_tuner = AutoTuner()

    print("\n1. AUDIT SYSTEM COMPONENTS INITIALIZED")
    print(f"   - Audit Logger: {type(audit_logger).__name__}")
    print(f"   - Bias Detector: {type(bias_detector).__name__}")
    print(f"   - Auto Tuner: {type(auto_tuner).__name__}")

    # Test API with audit logging
    print("\n2. TESTING API WITH AUDIT LOGGING")
    test_cases = [
        {
            "text": "22-year-old anxious female with palpitations, chest tightness, normal troponin",
            "expected": "Anxiety/Panic",
            "description": "Young female with anxiety symptoms"
        },
        {
            "text": "65-year-old male with crushing chest pain, diaphoresis, ST elevation",
            "expected": "Acute Coronary Syndrome / MI",
            "description": "Older male with classic MI"
        }
    ]

    for i, case in enumerate(test_cases):
        print(f"\n   Test Case {i+1}: {case['description']}")

        try:
            # Create session ID for tracking
            session_id = audit_logger.create_session_id()

            # Make request
            response = requests.post(
                "http://localhost:8001/ddx",
                json={"text": case["text"], "include_reasoning": True},
                timeout=10
            )

            if response.status_code == 200:
                result = response.json()
                top_dx = result["ddx"][0]["dx"] if result.get("ddx") else "No diagnosis"

                print(f"   → Top Diagnosis: {top_dx}")
                print(f"   → Expected: {case['expected']}")
                print(f"   → Match: {'✓' if top_dx == case['expected'] else '✗'}")

                # Log this inference
                audit_logger.log_inference(
                    session_id=session_id,
                    component="demo",
                    action="test_diagnosis",
                    context={
                        "input_anonymized": audit_logger.redactor.redact_text(case["text"]),
                        "expected_dx": case["expected"],
                        "actual_dx": top_dx,
                        "match": top_dx == case["expected"]
                    },
                    outcome="success" if top_dx == case["expected"] else "precision_failure"
                )

                # If it's a failure, create learning event
                if top_dx != case["expected"]:
                    learning_event = LearningEvent(
                        event_type="precision_failure",
                        diagnosis_affected=case["expected"],
                        case_features={
                            "case_type": case["description"],
                            "input_length": len(case["text"]),
                            "expected_dx": case["expected"],
                            "actual_dx": top_dx
                        },
                        failure_mode="expected_diagnosis_not_top",
                        suggested_fix=f"boost_scoring_for_{case['expected'].lower().replace(' ', '_')}",
                        confidence_in_fix=0.8,
                        safety_assessment="safe"
                    )
                    audit_logger.log_learning_event(learning_event)
                    print(f"   → Learning event logged for improvement")

            else:
                print(f"   → API Error: {response.status_code}")

        except Exception as e:
            print(f"   → Error: {e}")

    # Demonstrate bias detection
    print("\n3. BIAS DETECTION CAPABILITIES")
    bias_summary = bias_detector.get_bias_summary()

    if bias_summary.get("insufficient_data"):
        print("   → Insufficient data for bias analysis (need more cases)")
    else:
        print(f"   → Cases analyzed: {bias_summary.get('total_cases_analyzed', 0)}")
        print("   → Potential bias flags:")
        for flag in bias_summary.get("potential_bias_flags", []):
            print(f"     - {flag}")

    # Demonstrate auto-tuning capabilities
    print("\n4. AUTO-TUNING SYSTEM STATUS")
    tuning_status = auto_tuner.get_tuning_status()
    print(f"   → Active rules: {tuning_status['active_rules']}")
    print(f"   → Rules at max applications: {tuning_status['rules_at_max_applications']}")

    recent_apps = tuning_status.get("recent_applications", [])
    if recent_apps:
        print("   → Recent rule applications:")
        for app in recent_apps:
            print(f"     - {app['rule_id']}: {app['applications_count']} applications")
    else:
        print("   → No recent rule applications")

    # Show audit log analysis
    print("\n5. AUDIT LOG ANALYSIS")
    try:
        patterns = audit_logger.analyze_patterns(hours=1)
        print(f"   → Total inferences logged: {patterns['total_inferences']}")
        print(f"   → Safety flags raised: {patterns['safety_flags']}")
        print(f"   → Learning events captured: {patterns['learning_events']}")

        if patterns["common_failures"]:
            print("   → Common failure modes:")
            for mode, count in patterns["common_failures"].items():
                print(f"     - {mode}: {count} occurrences")

    except Exception as e:
        print(f"   → Error analyzing patterns: {e}")

    # Demonstrate privacy protection
    print("\n6. PRIVACY PROTECTION DEMONSTRATION")
    sample_text = "John Doe, 45-year-old male, DOB 1/15/1979, MRN 123456, chest pain"
    redacted = audit_logger.redactor.redact_text(sample_text)
    print(f"   → Original: {sample_text}")
    print(f"   → Redacted: {redacted}")

    # Show configuration and backup capabilities
    print("\n7. CONFIGURATION MANAGEMENT")
    config_backups = list(Path("config/backups").glob("*.backup")) if Path("config/backups").exists() else []
    print(f"   → Configuration backups available: {len(config_backups)}")
    if config_backups:
        latest = max(config_backups, key=lambda p: p.stat().st_mtime)
        print(f"   → Latest backup: {latest.name}")

    print("\n" + "=" * 70)
    print("AUDIT SYSTEM DEMONSTRATION COMPLETE")
    print("=" * 70)
    print("\nKEY FEATURES DEMONSTRATED:")
    print("✓ Privacy-safe logging with PHI redaction")
    print("✓ Bias detection and monitoring")
    print("✓ Learning event capture for recursive improvement")
    print("✓ Auto-tuning with safe configuration management")
    print("✓ Comprehensive audit trails for transparency")
    print("✓ Performance monitoring and analysis")
    print("\nThe system is ready for recursive learning improvements!")


if __name__ == "__main__":
    demo_audit_system()