#!/usr/bin/env python3
"""
Test Enhanced Learning System with Evidence Weighting
Demonstrates failure learning with policy-compliant evidence hierarchy
"""

import json
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from knowledge.failure_learning import FailureLearningSystem, FailureCase

def test_enhanced_learning_system():
    """Test the enhanced learning system with evidence weighting"""

    print("=== Enhanced Learning System with Evidence Weighting ===")
    print()

    learning_system = FailureLearningSystem()

    # Test cases representing common failure patterns
    test_failure_cases = [
        # Safety-critical failure (MI missed)
        FailureCase(
            case_id="safety_mi_missed",
            text="65 year old male with crushing chest pain radiating to left arm. Elevated troponin. ST elevation in leads II, III, aVF.",
            expected_diagnosis="Acute Coronary Syndrome / MI",
            actual_diagnosis="GERD",
            expected_score=3.0,
            actual_score=0.5,
            missing_patterns=["crushing pain", "st elevation", "troponin"],
            failure_type="safety_critical"
        ),

        # Specific pattern failure (Pericarditis)
        FailureCase(
            case_id="pericarditis_pattern",
            text="30 year old with sharp chest pain worse lying flat, better sitting forward. Pericardial friction rub on exam.",
            expected_diagnosis="Pericarditis/Myopericarditis",
            actual_diagnosis="Anxiety/Panic",
            expected_score=2.5,
            actual_score=0.3,
            missing_patterns=["sitting forward", "friction rub", "worse supine"],
            failure_type="missed_specific_pattern"
        ),

        # Drug-induced failure (Cocaine)
        FailureCase(
            case_id="cocaine_ischemia",
            text="28 year old with severe chest pain 2 hours after cocaine use. Severe hypertension and tachycardia.",
            expected_diagnosis="Cocaine/Amphetamine Ischemia",
            actual_diagnosis="Anxiety/Panic",
            expected_score=2.8,
            actual_score=0.4,
            missing_patterns=["after cocaine", "severe hypertension"],
            failure_type="substance_induced"
        ),

        # Anti-bias case (MSK should win over ACS)
        FailureCase(
            case_id="msk_vs_acs_bias",
            text="22 year old athlete with reproducible chest wall tenderness after workout. Normal ECG and troponin.",
            expected_diagnosis="Costochondritis/MSK",
            actual_diagnosis="Acute Coronary Syndrome / MI",
            expected_score=2.0,
            actual_score=0.8,
            missing_patterns=["reproducible tenderness", "normal troponin"],
            failure_type="bias_override"
        )
    ]

    # Analyze each failure case
    all_suggestions = []

    for case in test_failure_cases:
        print(f"Analyzing failure: {case.case_id}")
        print(f"Expected: {case.expected_diagnosis}")
        print(f"Actual: {case.actual_diagnosis}")
        print(f"Text: {case.text}")
        print()

        suggestions = learning_system.analyze_failure(case)

        print(f"Generated {len(suggestions)} pattern suggestions:")
        for i, suggestion in enumerate(suggestions, 1):
            print(f"  {i}. Pattern: {suggestion.new_pattern}")
            print(f"     Type: {suggestion.pattern_type}")
            print(f"     Evidence Tier: {suggestion.evidence_tier}")
            print(f"     Evidence Weight: {suggestion.evidence_weight:.3f}")
            print(f"     Confidence: {suggestion.confidence:.3f}")
            print(f"     Rationale: {suggestion.rationale}")
            print()

        all_suggestions.extend(suggestions)
        print("-" * 60)
        print()

    # Generate pattern improvements
    improvements = learning_system.generate_pattern_improvements(all_suggestions)

    print(f"=== PATTERN IMPROVEMENTS BY DIAGNOSIS ===")
    for diagnosis, patterns in improvements.items():
        print(f"\n{diagnosis}:")
        for pattern in patterns:
            weight_str = f"{pattern.get('evidence_weight', 0):.3f}" if isinstance(pattern.get('evidence_weight'), (int, float)) else "N/A"
            print(f"  - {pattern['pattern']} (weight: {weight_str})")
            print(f"    Confidence: {pattern['confidence']:.3f}")
            print(f"    Rationale: {pattern['rationale']}")

    # Save learning results
    learning_data = learning_system.save_learning_results(
        all_suggestions,
        "enhanced_learning_results.json"
    )

    print(f"\n=== EVIDENCE TIER SUMMARY ===")
    tier_counts = {}
    tier_weights = {}

    for suggestion in all_suggestions:
        tier = suggestion.evidence_tier
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if tier not in tier_weights:
            tier_weights[tier] = []
        tier_weights[tier].append(suggestion.evidence_weight)

    tier_names = {
        0: "Safety Overlay",
        1: "PubMed/Clinical Evidence",
        2: "Curated Profiles",
        3: "Learning Patterns"
    }

    for tier in sorted(tier_counts.keys()):
        avg_weight = sum(tier_weights[tier]) / len(tier_weights[tier])
        print(f"Tier {tier} ({tier_names[tier]}): {tier_counts[tier]} patterns, avg weight: {avg_weight:.3f}")

    print(f"\nTotal suggestions: {len(all_suggestions)}")
    print(f"Results saved to: enhanced_learning_results.json")

    # Validate safety constraints
    safety_violations = []
    for suggestion in all_suggestions:
        diagnosis_lower = suggestion.diagnosis.lower()
        is_safety_dx = any(safety_dx in diagnosis_lower for safety_dx in learning_system.safety_diagnoses)

        if is_safety_dx and suggestion.evidence_tier != 0 and suggestion.evidence_weight > 0.5:
            safety_violations.append(f"Safety violation: {suggestion.diagnosis} non-safety pattern weight {suggestion.evidence_weight:.3f} > 0.5")

    if safety_violations:
        print(f"\nWARNING: SAFETY CONSTRAINT VIOLATIONS:")
        for violation in safety_violations:
            print(f"  - {violation}")
    else:
        print(f"\nSUCCESS: All safety constraints satisfied")

    return learning_data

if __name__ == "__main__":
    test_enhanced_learning_system()