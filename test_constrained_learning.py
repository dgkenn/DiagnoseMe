#!/usr/bin/env python3
"""Test the constrained learning system on current evaluation results"""

import json
from src.audit.constrained_tuner import get_constrained_tuner

def test_constrained_learning():
    print("=== Testing Constrained Learning System ===")

    # Load the evaluation results
    with open("cp1_100_evaluation_results_20250918_185029.json", "r") as f:
        eval_data = json.load(f)

    current_precision = eval_data["summary"]["final_precision"]
    iteration_history = eval_data["iteration_history"]

    # Extract failure details from the detailed_failures
    failed_cases = iteration_history[0]["detailed_failures"]

    print(f"Current Precision: {current_precision:.1%}")
    print(f"Total Failures: {len(failed_cases)}")

    # Initialize constrained tuner
    tuner = get_constrained_tuner()

    # Convert evaluation format to expected format
    evaluation_results = []
    for case in failed_cases:
        evaluation_results.append({
            "case_id": case["case_id"],
            "expected": case["expected"],
            "predicted_top3": case["predicted_top3"],
            "correct_in_top3": case["correct_in_top3"],
            "confidence_scores": case["confidence_scores"],
            "raw_result": case["raw_result"]
        })

    print(f"\nAnalyzing {len(evaluation_results)} failed cases...")

    # Run constrained tuning iteration
    success, message, report_file = tuner.tune_iteration(evaluation_results, current_precision)

    print(f"\nTuning Result:")
    print(f"Success: {success}")
    print(f"Message: {message}")
    if report_file:
        print(f"Report: {report_file}")

    # Show the analysis details
    analysis = tuner.analyze_failure_patterns(evaluation_results)

    print(f"\n=== Failure Analysis ===")
    print(f"Total failures: {analysis['total_failures']}")
    print(f"Retrieval quality issues: {len(analysis['retrieval_quality_issues'])}")

    print(f"\nFailures by diagnosis:")
    for dx, count in sorted(analysis["failures_by_dx"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {dx}: {count}")

    # Show suggestions
    param_suggestions = tuner.suggest_parameter_tuning(analysis)
    diagnosis_suggestions = tuner.suggest_diagnosis_adjustments(analysis)
    parser_suggestions = tuner.suggest_parser_patterns(analysis)

    print(f"\n=== Tuning Suggestions ===")

    if param_suggestions:
        print("Parameter tuning (PRIORITY 1):")
        for suggestion in param_suggestions:
            print(f"  {suggestion['type']}: {suggestion['current']} -> {suggestion['new']}")
            print(f"    Reason: {suggestion['reason']}")

    if diagnosis_suggestions:
        print("Diagnosis adjustments (PRIORITY 2):")
        for suggestion in diagnosis_suggestions:
            if suggestion['type'] == 'diagnosis_adjustment':
                dx = suggestion['diagnosis']
                print(f"  {dx}:")
                print(f"    Prior: {suggestion['current_prior']:.3f} -> {suggestion['new_prior']:.3f}")
                print(f"    Evidence: {suggestion['current_evidence']:.3f} -> {suggestion['new_evidence']:.3f}")
                print(f"    Failures: {suggestion['failure_count']:.2f}")

    if parser_suggestions:
        print("Parser patterns (PRIORITY 3):")
        for suggestion in parser_suggestions:
            if suggestion['type'] == 'nlp_pattern':
                print(f"  {suggestion['target']}: {suggestion['pattern']}")
                print(f"    Reason: {suggestion['reason']}")

    # Show retrieval quality issues
    if analysis['retrieval_quality_issues']:
        print(f"\n=== Retrieval Quality Issues ===")
        print(f"Cases with generic 'Pattern aligns' responses:")
        for issue in analysis['retrieval_quality_issues'][:5]:  # Show first 5
            print(f"  {issue['case_id']}: Expected {issue['expected']}")

if __name__ == "__main__":
    test_constrained_learning()