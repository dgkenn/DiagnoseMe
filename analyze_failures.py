#!/usr/bin/env python3
"""Analyze failure patterns and show constrained learning approach"""

import json

def analyze_failure_patterns():
    print("=== Constrained Learning Analysis ===")

    # Load the evaluation results
    with open("cp1_100_evaluation_results_20250918_185029.json", "r") as f:
        eval_data = json.load(f)

    current_precision = eval_data["summary"]["final_precision"]
    failures_by_dx = eval_data["iteration_history"][0]["failures_by_diagnosis"]
    failed_cases = eval_data["iteration_history"][0]["detailed_failures"]

    print(f"Current Precision: {current_precision:.1%} (Target: >=60%)")
    print(f"Status: {'PASS' if current_precision >= 0.60 else 'FAIL'}")

    print(f"\n=== Failure Analysis ===")
    print(f"Total Failures: {sum(failures_by_dx.values())}")

    # Count generic "Pattern aligns" responses
    generic_responses = 0
    anxiety_dominance = 0

    for case in failed_cases:
        raw_result = case.get("raw_result", {})
        ddx_list = raw_result.get("ddx", [])

        # Check for generic responses
        generic_count = 0
        for dx_result in ddx_list[:3]:
            why_reasons = dx_result.get("why", [])
            if any("Pattern aligns with known presentations" in reason for reason in why_reasons):
                generic_count += 1

        if generic_count >= 2:
            generic_responses += 1

        # Check for Anxiety/Panic dominance
        if ddx_list and ddx_list[0].get("dx") == "Anxiety/Panic":
            anxiety_dominance += 1

    print(f"\nRetrieval Quality Issues:")
    print(f"  Cases with generic responses: {generic_responses}/{len(failed_cases)} ({generic_responses/len(failed_cases)*100:.0f}%)")
    print(f"  Anxiety/Panic dominance: {anxiety_dominance}/{len(failed_cases)} ({anxiety_dominance/len(failed_cases)*100:.0f}%)")

    print(f"\nFailures by diagnosis:")
    for dx, count in sorted(failures_by_dx.items(), key=lambda x: x[1], reverse=True):
        print(f"  {dx}: {count}")

    # Determine learning approach per your constraints
    print(f"\n=== Constrained Learning Approach ===")

    # Rule 1: Prefer parameter tuning first
    if generic_responses / len(failed_cases) > 0.4:  # >40% generic responses
        print("PRIORITY 1: Parameter Tuning")
        print("  Issue: Poor retrieval quality (generic responses)")
        current_alpha = 0.5  # Assumed current
        if current_alpha < 0.6:
            new_alpha = min(current_alpha + 0.1, 0.8)
            print(f"  Suggested: BM25 alpha: {current_alpha} -> {new_alpha}")
            print(f"  Reason: Increase semantic weight to improve retrieval specificity")

        print(f"  Also consider:")
        print(f"    FAISS nprobe: 16 -> 32 (increase search breadth)")
        print(f"    FAISS topK: 200 -> 300 (larger candidate pool)")

    # Rule 2: Diagnosis adjustments (if same Dx fails ≥2 times)
    print(f"\nPRIORITY 2: Diagnosis Adjustments (if Dx fails >=2 times)")
    for dx, count in failures_by_dx.items():
        if count >= 2:
            print(f"  {dx} ({count} failures):")
            print(f"    Prior adjustment: Cap delta <=0.02/iter, bounds [0.005,0.25]")
            print(f"    Evidence adjustment: Cap delta <=0.05/iter, bounds [0.3,1.0]")

            # Red flag protection
            red_flags = {"Acute Coronary Syndrome / MI", "Aortic Dissection",
                        "Pulmonary Embolism", "Tension Pneumothorax",
                        "Pericardial Tamponade", "Esophageal Rupture (Boerhaave)"}
            if dx in red_flags:
                print(f"    RED FLAG: Never decrease priors/evidence")

    # Rule 3: Parser patterns (at most 2 per iteration)
    print(f"\nPRIORITY 3: Parser Patterns (max 2/iteration)")

    # Analyze specific failure patterns
    gerd_failures = failures_by_dx.get("GERD/Esophagitis", 0)
    pericarditis_failures = failures_by_dx.get("Pericarditis/Myopericarditis", 0)

    if gerd_failures >= 2:
        print(f"  GERD Pattern (missing antacid response):")
        print(f"    Pattern: r'(?:responds to|improves with|relieved by)\\s+(?:antacids?|ppi)'")
        print(f"    Test: 'chest pain responds to antacids'")

    if pericarditis_failures >= 2:
        print(f"  Pericarditis Pattern (missing positional relief):")
        print(f"    Pattern: r'(?:better|improved|relieved)\\s+(?:when\\s+)?(?:leaning|sitting)\\s+forward'")
        print(f"    Test: 'pain relieved when leaning forward'")

    # Rule 4: Rollback conditions
    print(f"\nPRIORITY 4: Safety Checks")
    print(f"  Auto-rollback if overall P@20 worsens by >=5 pts vs best")
    print(f"  Current best: {current_precision:.1%}")
    print(f"  Rollback threshold: {max(0, current_precision - 0.05):.1%}")

    # Rule 5: Documentation
    print(f"\nPRIORITY 5: Documentation")
    print(f"  Create eval/history/changeset_iterN.md with:")
    print(f"    - Performance metrics and changes")
    print(f"    - Failure analysis and audit themes")
    print(f"    - System parameters and recommendations")
    print(f"    - Promote to production only if overall improves and red-flag recall maintained")

    print(f"\n=== Immediate Action Plan ===")
    if current_precision < 0.60:
        print(f"STEP 1: Implement parameter tuning (BM25 alpha adjustment)")
        print(f"STEP 2: Re-run cp1_eval with new parameters")
        print(f"STEP 3: If still failing, apply constrained diagnosis adjustments")
        print(f"STEP 4: Add targeted parser patterns for GERD/Pericarditis")
        print(f"STEP 5: Monitor rollback conditions and document changes")

if __name__ == "__main__":
    analyze_failure_patterns()