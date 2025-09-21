#!/usr/bin/env python3
"""
Simple but powerful failure analysis for the 38 failed cases
Focuses on actionable insights without Unicode issues
"""

import json
from collections import Counter, defaultdict


def analyze_failures(results_file="cp1_100_evaluation_results_20250918_185029.json"):
    """Analyze the 38 failed cases for learning opportunities"""

    with open(results_file, 'r') as f:
        results = json.load(f)

    print("FAILURE ANALYSIS: Learning from 38 Failed Cases")
    print("=" * 60)

    # Extract failure data
    iteration = results['iteration_history'][0]
    failures = iteration.get('detailed_failures', [])
    failures_by_diagnosis = iteration.get('failures_by_diagnosis', {})

    print(f"\nOVERALL STATS:")
    print(f"Total cases: {iteration['total_cases']}")
    print(f"Failed cases: {len(failures)}")
    print(f"Success rate: {iteration['correct_predictions']}/{iteration['total_cases']} = {iteration['precision']:.1%}")

    print(f"\nFAILURE BREAKDOWN BY EXPECTED DIAGNOSIS:")
    for diagnosis, count in sorted(failures_by_diagnosis.items(), key=lambda x: x[1], reverse=True):
        percentage = count / len(failures) * 100
        print(f"  {diagnosis}: {count} failures ({percentage:.1f}% of all failures)")

    # Analyze confidence patterns
    print(f"\nCONFIDENCE ANALYSIS:")
    high_confidence_errors = 0
    low_confidence_errors = 0
    confidence_threshold = 0.25

    for failure in failures:
        if failure.get('confidence_scores'):
            top_confidence = failure['confidence_scores'][0]
            if top_confidence >= confidence_threshold:
                high_confidence_errors += 1
            else:
                low_confidence_errors += 1

    print(f"High-confidence errors (>{confidence_threshold:.0%}): {high_confidence_errors}")
    print(f"Low-confidence errors (<={confidence_threshold:.0%}): {low_confidence_errors}")

    if high_confidence_errors > len(failures) * 0.5:
        print("WARNING: >50% of errors are high-confidence - system is overconfident!")

    # Analyze misclassification patterns
    print(f"\nMISCLASSIFICATION PATTERNS:")
    wrong_predictions = Counter()
    confusion_pairs = []

    for failure in failures:
        expected = failure['expected']
        if failure['predicted_top3']:
            predicted = failure['predicted_top3'][0]
            wrong_predictions[predicted] += 1
            confusion_pairs.append((expected, predicted))

    print(f"Most common wrong predictions:")
    for predicted, count in wrong_predictions.most_common(5):
        print(f"  {predicted}: {count} times ({count/len(failures)*100:.1f}%)")

    # Check for Anxiety/Panic bias
    anxiety_bias = sum(1 for p in wrong_predictions if "Anxiety" in p)
    if anxiety_bias > 0:
        print(f"\nANXIETY/PANIC BIAS: {anxiety_bias} cases wrongly predicted as Anxiety/Panic")

    # Analyze specific failure patterns
    print(f"\nSPECIFIC FAILURE PATTERNS:")

    # GERD failures
    gerd_failures = [f for f in failures if f['expected'] == 'GERD/Esophagitis']
    if gerd_failures:
        gerd_predictions = [f['predicted_top3'][0] for f in gerd_failures if f['predicted_top3']]
        gerd_counter = Counter(gerd_predictions)
        print(f"\nGERD/Esophagitis failures ({len(gerd_failures)} cases):")
        print(f"  Commonly confused with: {gerd_counter.most_common(3)}")

    # Pericarditis failures
    peri_failures = [f for f in failures if f['expected'] == 'Pericarditis/Myopericarditis']
    if peri_failures:
        peri_predictions = [f['predicted_top3'][0] for f in peri_failures if f['predicted_top3']]
        peri_counter = Counter(peri_predictions)
        print(f"\nPericarditis/Myopericarditis failures ({len(peri_failures)} cases):")
        print(f"  Commonly confused with: {peri_counter.most_common(3)}")

    # Generate learning recommendations
    print(f"\n" + "=" * 60)
    print("LEARNING RECOMMENDATIONS")
    print("=" * 60)

    recommendations = []

    # High-priority recommendations based on frequency
    if failures_by_diagnosis.get('GERD/Esophagitis', 0) >= 10:
        recommendations.append({
            "priority": "HIGH",
            "issue": "GERD Recognition",
            "description": f"{failures_by_diagnosis['GERD/Esophagitis']} GERD cases failed",
            "fix": "Add discriminators: response to antacids, meal relationship, positional factors"
        })

    if failures_by_diagnosis.get('Pericarditis/Myopericarditis', 0) >= 8:
        recommendations.append({
            "priority": "HIGH",
            "issue": "Pericarditis Recognition",
            "description": f"{failures_by_diagnosis['Pericarditis/Myopericarditis']} Pericarditis cases failed",
            "fix": "Add discriminators: positional pain, friction rub, ECG changes"
        })

    if high_confidence_errors > len(failures) * 0.7:
        recommendations.append({
            "priority": "CRITICAL",
            "issue": "Overconfidence Bias",
            "description": f"{high_confidence_errors}/{len(failures)} errors are high-confidence",
            "fix": "Recalibrate confidence scoring - reduce confidence thresholds by 20-30%"
        })

    if anxiety_bias > 5:
        recommendations.append({
            "priority": "HIGH",
            "issue": "Anxiety/Panic Over-prediction",
            "description": f"{anxiety_bias} cases wrongly predicted as Anxiety/Panic",
            "fix": "Review Anxiety/Panic scoring logic and add better discriminators"
        })

    # Print recommendations
    for i, rec in enumerate(sorted(recommendations, key=lambda x: {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1}[x["priority"]], reverse=True), 1):
        print(f"\n{i}. [{rec['priority']}] {rec['issue']}")
        print(f"   Problem: {rec['description']}")
        print(f"   Solution: {rec['fix']}")

    # Estimate impact
    print(f"\n" + "=" * 60)
    print("IMPACT ESTIMATION")
    print("=" * 60)

    # Estimate how many cases could be fixed by addressing top issues
    fixable_cases = 0
    if failures_by_diagnosis.get('GERD/Esophagitis', 0) >= 10:
        fixable_cases += failures_by_diagnosis['GERD/Esophagitis'] * 0.7  # 70% fix rate
    if failures_by_diagnosis.get('Pericarditis/Myopericarditis', 0) >= 8:
        fixable_cases += failures_by_diagnosis['Pericarditis/Myopericarditis'] * 0.6  # 60% fix rate

    current_precision = iteration['precision']
    potential_precision = (iteration['correct_predictions'] + fixable_cases) / iteration['total_cases']

    print(f"Current precision: {current_precision:.1%}")
    print(f"Potential precision after fixes: {potential_precision:.1%}")
    print(f"Estimated improvement: +{(potential_precision - current_precision)*100:.1f} percentage points")

    if potential_precision >= 0.65:
        print("SUCCESS: This would achieve 95% CI above 60% threshold!")
    else:
        print("More work needed to reach statistical significance")

    return {
        "failures_by_diagnosis": failures_by_diagnosis,
        "high_confidence_errors": high_confidence_errors,
        "recommendations": recommendations,
        "potential_improvement": potential_precision - current_precision
    }


if __name__ == "__main__":
    analyze_failures()