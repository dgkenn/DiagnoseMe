#!/usr/bin/env python3
"""
Statistical Graduation Framework for DiagnoseME
Ensures 95% confidence intervals don't overlap with pass thresholds
"""

import math
from scipy import stats
from typing import Tuple, Dict
import subprocess
import json
import os


def wilson_ci(n_correct: int, n_total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculate Wilson score confidence interval"""
    if n_total == 0:
        return 0.0, 0.0

    p = n_correct / n_total
    z = stats.norm.ppf((1 + confidence) / 2)

    denominator = 1 + z**2 / n_total
    center = (p + z**2 / (2 * n_total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n_total)) / n_total) / denominator

    return max(0, center - margin), min(1, center + margin)


def meets_statistical_requirements(n_correct: int, n_total: int, threshold: float,
                                 min_margin: float = 0.02) -> Dict:
    """Check if results meet statistical graduation requirements"""

    precision = n_correct / n_total
    ci_lower, ci_upper = wilson_ci(n_correct, n_total)

    # Check if CI doesn't overlap with threshold
    no_overlap = ci_lower > threshold
    margin_above = ci_lower - threshold if ci_lower > threshold else 0
    meets_margin = margin_above >= min_margin

    return {
        "precision": precision,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "threshold": threshold,
        "no_overlap": no_overlap,
        "margin_above_threshold": margin_above,
        "meets_minimum_margin": meets_margin,
        "passes_statistical_test": no_overlap and meets_margin,
        "sample_size": n_total,
        "correct_cases": n_correct
    }


def calculate_required_improvement(current_precision: float, threshold: float,
                                 sample_size: int, target_margin: float = 0.02) -> Dict:
    """Calculate required performance improvement for statistical significance"""

    # Target precision needed for CI lower bound to exceed threshold + margin
    target_precision_needed = threshold + target_margin + 0.03  # Additional buffer for CI width

    improvement_needed = max(0, target_precision_needed - current_precision)
    additional_correct_cases = math.ceil(improvement_needed * sample_size)

    return {
        "current_precision": current_precision,
        "target_precision_needed": target_precision_needed,
        "improvement_needed": improvement_needed,
        "additional_correct_cases": additional_correct_cases,
        "feasible": improvement_needed <= 0.15  # Realistic improvement threshold
    }


def recommend_graduation_strategy(n_correct: int, n_total: int, threshold: float) -> Dict:
    """Recommend strategy for achieving statistical graduation requirements"""

    current_analysis = meets_statistical_requirements(n_correct, n_total, threshold)

    if current_analysis["passes_statistical_test"]:
        return {
            "status": "READY_FOR_GRADUATION",
            "recommendation": "Current results meet statistical requirements",
            "action": "Proceed to next phase",
            "analysis": current_analysis
        }

    precision = n_correct / n_total

    # Strategy 1: Improve performance with current sample size
    improvement_analysis = calculate_required_improvement(precision, threshold, n_total)

    # Strategy 2: Increase sample size scenarios
    sample_scenarios = []
    for target_n in [200, 300, 500, 1000]:
        if target_n <= n_total:
            continue

        # Project performance at larger sample size
        projected_correct = int(precision * target_n)
        projected_analysis = meets_statistical_requirements(projected_correct, target_n, threshold)

        sample_scenarios.append({
            "sample_size": target_n,
            "projected_correct": projected_correct,
            "would_pass": projected_analysis["passes_statistical_test"],
            "projected_ci": (projected_analysis["ci_lower"], projected_analysis["ci_upper"])
        })

    # Strategy 3: Hybrid approach - modest improvement + larger sample
    hybrid_scenarios = []
    for perf_boost in [0.03, 0.05, 0.08]:  # 3%, 5%, 8% improvement
        improved_precision = precision + perf_boost
        if improved_precision > 0.95:
            continue

        for target_n in [200, 300]:
            if target_n <= n_total:
                continue

            projected_correct = int(improved_precision * target_n)
            projected_analysis = meets_statistical_requirements(projected_correct, target_n, threshold)

            hybrid_scenarios.append({
                "precision_improvement": perf_boost,
                "sample_size": target_n,
                "improved_precision": improved_precision,
                "projected_correct": projected_correct,
                "would_pass": projected_analysis["passes_statistical_test"],
                "projected_ci": (projected_analysis["ci_lower"], projected_analysis["ci_upper"])
            })

    # Find best feasible strategies
    feasible_samples = [s for s in sample_scenarios if s["would_pass"]]
    feasible_hybrids = [h for h in hybrid_scenarios if h["would_pass"]]

    recommendations = []

    if improvement_analysis["feasible"] and improvement_analysis["additional_correct_cases"] <= 20:
        recommendations.append({
            "strategy": "IMPROVE_PERFORMANCE",
            "description": f"Improve performance by {improvement_analysis['improvement_needed']:.1%}",
            "details": f"Need {improvement_analysis['additional_correct_cases']} more correct cases out of {n_total}",
            "effort": "Medium",
            "timeline": "1-2 weeks"
        })

    if feasible_samples:
        best_sample = min(feasible_samples, key=lambda x: x["sample_size"])
        recommendations.append({
            "strategy": "INCREASE_SAMPLE_SIZE",
            "description": f"Evaluate {best_sample['sample_size']} cases at current performance",
            "details": f"Would achieve CI: [{best_sample['projected_ci'][0]:.1%}, {best_sample['projected_ci'][1]:.1%}]",
            "effort": "High",
            "timeline": "2-4 weeks"
        })

    if feasible_hybrids:
        best_hybrid = min(feasible_hybrids,
                         key=lambda x: x["precision_improvement"] + x["sample_size"]/1000)
        recommendations.append({
            "strategy": "HYBRID_APPROACH",
            "description": f"Improve performance by {best_hybrid['precision_improvement']:.1%} + evaluate {best_hybrid['sample_size']} cases",
            "details": f"Target precision: {best_hybrid['improved_precision']:.1%}, CI: [{best_hybrid['projected_ci'][0]:.1%}, {best_hybrid['projected_ci'][1]:.1%}]",
            "effort": "Medium-High",
            "timeline": "2-3 weeks"
        })

    if not recommendations:
        recommendations.append({
            "strategy": "MAJOR_IMPROVEMENT_NEEDED",
            "description": "Current performance requires significant improvement",
            "details": f"Need to achieve ~70%+ precision for statistical confidence",
            "effort": "Very High",
            "timeline": "4+ weeks"
        })

    return {
        "status": "REQUIRES_IMPROVEMENT",
        "current_analysis": current_analysis,
        "improvement_analysis": improvement_analysis,
        "sample_scenarios": sample_scenarios,
        "hybrid_scenarios": hybrid_scenarios,
        "recommendations": recommendations,
        "best_recommendation": recommendations[0] if recommendations else None
    }


def evaluate_cp_graduation_readiness():
    """Evaluate current CP-1 and CP-2 readiness for graduation"""

    print("DiagnoseME Statistical Graduation Analysis")
    print("=" * 60)

    # Current CP-1 results (from recent evaluation)
    cp1_correct = 62
    cp1_total = 100
    cp1_threshold = 0.60

    print(f"\nCP-1 ANALYSIS:")
    print(f"Current Results: {cp1_correct}/{cp1_total} = {cp1_correct/cp1_total:.1%}")

    cp1_strategy = recommend_graduation_strategy(cp1_correct, cp1_total, cp1_threshold)

    print(f"Status: {cp1_strategy['status']}")
    if cp1_strategy['status'] == 'READY_FOR_GRADUATION':
        print("✓ CP-1 meets statistical requirements for graduation")
    else:
        print(f"Current 95% CI: [{cp1_strategy['current_analysis']['ci_lower']:.1%}, {cp1_strategy['current_analysis']['ci_upper']:.1%}]")
        print(f"Overlaps with {cp1_threshold:.0%} threshold: {not cp1_strategy['current_analysis']['no_overlap']}")

        print(f"\nRECOMMENDED STRATEGY: {cp1_strategy['best_recommendation']['strategy']}")
        print(f"Description: {cp1_strategy['best_recommendation']['description']}")
        print(f"Details: {cp1_strategy['best_recommendation']['details']}")
        print(f"Effort: {cp1_strategy['best_recommendation']['effort']}")
        print(f"Timeline: {cp1_strategy['best_recommendation']['timeline']}")

    # CP-2 analysis (currently limited data)
    print(f"\nCP-2 ANALYSIS:")
    print(f"Current sample size: 4 test cases (insufficient for statistical analysis)")
    print(f"Required: Minimum 100 cases for meaningful confidence intervals")
    print(f"Recommendation: Run CP-2 evaluation on full 100-case test set")

    # Phase CP-4 requirements
    print(f"\nPHASE CP-4 GRADUATION CHECK #1:")
    print(f"Threshold: 70% precision on 300-case gold standard")
    print(f"Sample size: 300 cases (adequate for CI analysis)")
    print(f"Required CI: Lower bound > 70% for confident graduation")

    # For 70% threshold with 300 cases, need ~75% performance for non-overlapping CI
    required_correct_cp4 = int(0.75 * 300)  # 225 correct
    cp4_analysis = meets_statistical_requirements(required_correct_cp4, 300, 0.70)
    print(f"Target performance: 75% (225/300) for CI: [{cp4_analysis['ci_lower']:.1%}, {cp4_analysis['ci_upper']:.1%}]")

    return {
        "cp1": cp1_strategy,
        "cp2_status": "insufficient_data",
        "cp4_requirements": cp4_analysis
    }


def main():
    """Run comprehensive graduation readiness analysis"""
    results = evaluate_cp_graduation_readiness()

    print(f"\n" + "=" * 60)
    print("SUMMARY RECOMMENDATIONS")
    print("=" * 60)

    print(f"\n1. CP-1: {results['cp1']['status']}")
    if results['cp1']['status'] != 'READY_FOR_GRADUATION':
        rec = results['cp1']['best_recommendation']
        print(f"   Action: {rec['description']}")
        print(f"   Timeline: {rec['timeline']}")

    print(f"\n2. CP-2: Run full evaluation on 100+ cases")
    print(f"   Action: Execute CP-2 evaluation with statistical power")
    print(f"   Timeline: 1 week")

    print(f"\n3. Statistical Requirements for Future Phases:")
    print(f"   - CP-4 (300 cases): Need 75%+ performance for 95% CI > 70%")
    print(f"   - CP-5 (100 cases): Need 77%+ performance for 95% CI > 70%")

    print(f"\nNEXT STEPS:")
    print(f"1. Address CP-1 statistical requirements first")
    print(f"2. Run comprehensive CP-2 evaluation")
    print(f"3. Only proceed to CP-3/CP-4 after achieving statistical confidence")


if __name__ == "__main__":
    main()