#!/usr/bin/env python3
"""
Apply Failure Learning to Comprehensive Test Results
Analyzes test failures and applies learning suggestions with evidence weighting
"""

import json
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from knowledge.failure_learning import FailureLearningSystem, FailureCase

def load_test_results():
    """Load comprehensive test results if available"""

    try:
        with open("comprehensive_enhanced_scoring_results.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print("No comprehensive test results found. Run test_comprehensive_enhanced_scoring.py first.")
        return None

def convert_test_failures_to_failure_cases(test_results):
    """Convert test failures to FailureCase objects for learning"""

    failure_cases = []

    # Process direct test results
    for test_id, result in test_results.get("direct_results", {}).get("direct_tests", {}).items():
        if not result.get("passed", True):
            # Map test ID back to original test case text
            case_texts = {
                "acs_typical": "65 year old male with crushing substernal chest pain radiating to left arm and jaw. Exertional pattern with diaphoresis and nausea. Positive troponin.",
                "acs_risk_factors": "70 year old diabetic smoker with chest pressure during exertion. Relief with rest. History of hyperlipidemia and family history of MI.",
                "vasospastic_typical": "45 year old female with nocturnal chest pain at rest. Transient ST elevation during pain episode. Prompt response to nitroglycerin. History of migraine.",
                "cocaine_ischemia": "28 year old male with severe chest pain 2 hours after cocaine use. Severe hypertension and tachycardia. Anxiety and agitation. Young without traditional CAD risks.",
                "pericarditis_classic": "30 year old male with sharp pleuritic chest pain worse when lying flat, better sitting forward. Recent viral illness. Pericardial friction rub on exam.",
                "myocarditis_viral": "25 year old athlete with chest pain after recent viral prodrome. Elevated troponin with non-ischemic ECG changes. Reduced EF on echo.",
                "takotsubo_stress": "58 year old post-menopausal woman with acute chest pain after emotional stress of family death. Modest troponin rise. Apical ballooning on echo.",
                "aortic_stenosis": "72 year old male with exertional chest pain and presyncope. Harsh systolic murmur at RUSB radiating to carotids. LVH on ECG.",
                "pneumothorax_spontaneous": "22 year old tall thin male with acute unilateral pleuritic chest pain and dyspnea. Decreased breath sounds on right side with hyperresonance.",
                "pneumonia_typical": "45 year old with fever, productive cough, and pleuritic chest pain. Focal crackles on right lower lobe. Focal infiltrate on chest X-ray.",
                "panic_attack": "28 year old female with sudden chest tightness, palpitations, paresthesias, and fear of dying. Normal ECG and troponin. Improves with reassurance."
            }

            case_text = case_texts.get(test_id, "")
            if case_text:
                failure_case = FailureCase(
                    case_id=test_id,
                    text=case_text,
                    expected_diagnosis=result.get("expected", ""),
                    actual_diagnosis=result.get("actual_top", ""),
                    expected_score=3.0,  # Assumed high score for expected
                    actual_score=result.get("actual_score", 0.0),
                    missing_patterns=[],
                    failure_type="scoring_failure"
                )
                failure_cases.append(failure_case)

    return failure_cases

def apply_learning_to_enhanced_scoring(suggestions):
    """Apply learning suggestions to enhanced scoring system"""

    print("\n=== APPLYING LEARNING TO ENHANCED SCORING ===")

    # Group suggestions by diagnosis and evidence tier
    tier_groups = {}
    for suggestion in suggestions:
        key = (suggestion.diagnosis, suggestion.evidence_tier)
        if key not in tier_groups:
            tier_groups[key] = []
        tier_groups[key].append(suggestion)

    # Apply changes based on policy constraints
    applied_changes = []

    for (diagnosis, tier), group_suggestions in tier_groups.items():
        print(f"\nProcessing {diagnosis} (Tier {tier}):")

        # Safety constraint checks
        learning_system = FailureLearningSystem()
        is_safety_dx = any(safety_dx in diagnosis.lower() for safety_dx in learning_system.safety_diagnoses)

        for suggestion in group_suggestions:
            # Apply policy constraints
            if tier == 0:  # Safety overlay - always apply
                print(f"  APPLY (Safety): {suggestion.new_pattern} (weight: {suggestion.evidence_weight:.3f})")
                applied_changes.append(suggestion)

            elif tier == 1:  # PubMed evidence - apply with full weight
                print(f"  APPLY (Evidence): {suggestion.new_pattern} (weight: {suggestion.evidence_weight:.3f})")
                applied_changes.append(suggestion)

            elif tier == 2:  # Curated profiles - apply with reduced weight
                if suggestion.evidence_weight <= 0.7:  # Policy cap
                    print(f"  APPLY (Curated): {suggestion.new_pattern} (weight: {suggestion.evidence_weight:.3f})")
                    applied_changes.append(suggestion)
                else:
                    print(f"  SKIP (Curated weight too high): {suggestion.new_pattern}")

            elif tier == 3:  # Learning patterns - apply with caps
                if suggestion.evidence_weight <= 0.08:  # Policy cap for learning
                    if not is_safety_dx or suggestion.evidence_weight <= 0.5:  # Safety constraint
                        print(f"  APPLY (Learning): {suggestion.new_pattern} (weight: {suggestion.evidence_weight:.3f})")
                        applied_changes.append(suggestion)
                    else:
                        print(f"  SKIP (Safety constraint): {suggestion.new_pattern}")
                else:
                    print(f"  SKIP (Learning weight too high): {suggestion.new_pattern}")

    return applied_changes

def main():
    """Main function to apply failure learning"""

    print("=== FAILURE LEARNING APPLICATION ===")
    print()

    # Load test results
    test_results = load_test_results()
    if not test_results:
        return

    # Convert failures to learning cases
    failure_cases = convert_test_failures_to_failure_cases(test_results)

    print(f"Found {len(failure_cases)} failure cases to analyze:")
    for case in failure_cases:
        print(f"  - {case.case_id}: {case.expected_diagnosis} (expected) vs {case.actual_diagnosis} (actual)")

    if not failure_cases:
        print("No failures to learn from. System is performing well!")
        return

    # Initialize learning system
    learning_system = FailureLearningSystem()

    # Analyze all failures
    all_suggestions = []
    for case in failure_cases:
        suggestions = learning_system.analyze_failure(case)
        all_suggestions.extend(suggestions)
        print(f"\nCase {case.case_id}: Generated {len(suggestions)} suggestions")

    print(f"\nTotal suggestions generated: {len(all_suggestions)}")

    # Apply learning with policy constraints
    applied_changes = apply_learning_to_enhanced_scoring(all_suggestions)

    # Save all learning data
    learning_data = learning_system.save_learning_results(
        all_suggestions,
        "comprehensive_failure_learning.json"
    )

    # Save applied changes separately
    applied_data = {
        "timestamp": "2025-09-18T00:00:00Z",
        "total_suggestions": len(all_suggestions),
        "applied_changes": len(applied_changes),
        "applied_suggestions": [
            {
                "diagnosis": s.diagnosis,
                "pattern": s.new_pattern,
                "evidence_tier": s.evidence_tier,
                "evidence_weight": s.evidence_weight,
                "confidence": s.confidence,
                "rationale": s.rationale
            }
            for s in applied_changes
        ]
    }

    with open("applied_learning_changes.json", "w") as f:
        json.dump(applied_data, f, indent=2)

    print(f"\n=== LEARNING SUMMARY ===")
    print(f"Total failure cases analyzed: {len(failure_cases)}")
    print(f"Total pattern suggestions: {len(all_suggestions)}")
    print(f"Applied changes (policy compliant): {len(applied_changes)}")
    application_rate = (len(applied_changes)/len(all_suggestions)*100) if len(all_suggestions) > 0 else 0
    print(f"Application rate: {application_rate:.1f}%")

    # Evidence tier breakdown
    tier_breakdown = {}
    for suggestion in applied_changes:
        tier = suggestion.evidence_tier
        tier_breakdown[tier] = tier_breakdown.get(tier, 0) + 1

    tier_names = {
        0: "Safety Overlay",
        1: "PubMed/Clinical Evidence",
        2: "Curated Profiles",
        3: "Learning Patterns"
    }

    print(f"\nApplied changes by evidence tier:")
    for tier in sorted(tier_breakdown.keys()):
        print(f"  Tier {tier} ({tier_names[tier]}): {tier_breakdown[tier]} changes")

    print(f"\nResults saved to:")
    print(f"  - comprehensive_failure_learning.json (all suggestions)")
    print(f"  - applied_learning_changes.json (policy-compliant changes)")

if __name__ == "__main__":
    main()