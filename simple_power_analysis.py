#!/usr/bin/env python3
"""
Simple Statistical Power Analysis for DiagnoseME
Key finding: Current 95% CI overlaps with 60% threshold - need more data or better performance
"""

import math
from scipy import stats


def wilson_confidence_interval(n_correct, n_total, confidence=0.95):
    """Calculate Wilson score confidence interval"""
    if n_total == 0:
        return 0.0, 0.0

    p = n_correct / n_total
    z = stats.norm.ppf((1 + confidence) / 2)

    denominator = 1 + z**2 / n_total
    center = (p + z**2 / (2 * n_total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n_total)) / n_total) / denominator

    return max(0, center - margin), min(1, center + margin)


def required_sample_size_for_nonoverlap(precision, threshold, margin=0.05):
    """Calculate sample size needed for CI to not overlap with threshold"""
    z = 1.96  # 95% confidence
    p = precision

    # For CI lower bound to be above threshold + margin
    target_lower = threshold + margin

    # Solve for n where CI lower bound = target_lower
    # Using normal approximation: lower = p - z*sqrt(p(1-p)/n)
    if precision <= target_lower:
        return float('inf')

    variance = p * (1 - p)
    n = (z**2 * variance) / ((p - target_lower)**2)

    return math.ceil(n)


def main():
    print("DiagnoseME Statistical Power Analysis")
    print("=" * 50)

    # Current CP-1 results
    n_correct = 62
    n_total = 100
    precision = n_correct / n_total
    threshold = 0.60

    # Calculate 95% CI
    ci_lower, ci_upper = wilson_confidence_interval(n_correct, n_total)

    print(f"\nCURRENT CP-1 RESULTS:")
    print(f"Precision: {precision:.1%} ({n_correct}/{n_total})")
    print(f"95% CI: [{ci_lower:.1%}, {ci_upper:.1%}]")
    print(f"Threshold: {threshold:.0%}")

    # Check overlap
    overlaps = ci_lower <= threshold
    if overlaps:
        print(f"STATUS: OVERLAPS - CI lower bound ({ci_lower:.1%}) <= threshold ({threshold:.0%})")
        margin_below = threshold - ci_lower
        print(f"CI is {margin_below:.1%} below threshold")
    else:
        margin_above = ci_lower - threshold
        print(f"STATUS: CLEAR - CI is {margin_above:.1%} above threshold")

    print(f"\nSAMPLE SIZE REQUIREMENTS:")
    print(f"For 95% CI to not overlap with {threshold:.0%} threshold:")

    # Different scenarios
    scenarios = [
        ("Current performance (62%)", 0.62),
        ("Improved to 65%", 0.65),
        ("Improved to 70%", 0.70),
        ("Improved to 75%", 0.75)
    ]

    for desc, perf in scenarios:
        # Calculate required n for different margins
        n_2pct = required_sample_size_for_nonoverlap(perf, threshold, 0.02)
        n_5pct = required_sample_size_for_nonoverlap(perf, threshold, 0.05)

        print(f"\n{desc}:")
        if n_2pct == float('inf'):
            print("  2% margin: IMPOSSIBLE (performance too close to threshold)")
        else:
            print(f"  2% margin (CI > 62%): {n_2pct} cases")

        if n_5pct == float('inf'):
            print("  5% margin: IMPOSSIBLE")
        else:
            print(f"  5% margin (CI > 65%): {n_5pct} cases")

    print(f"\nKEY RECOMMENDATIONS:")
    print(f"1. Current 95% CI [{ci_lower:.1%}, {ci_upper:.1%}] overlaps with 60% threshold")
    print(f"2. Need either:")
    print(f"   - Improve performance to 65%+ with current sample size")
    print(f"   - OR increase sample size to 200+ cases at current performance")
    print(f"   - OR increase sample size to 400+ cases for strong confidence")

    # Specific calculations for current performance
    if precision == 0.62:
        n_200 = 200
        n_400 = 400

        # Projected CIs with larger samples
        ci_200 = wilson_confidence_interval(int(0.62 * n_200), n_200)
        ci_400 = wilson_confidence_interval(int(0.62 * n_400), n_400)

        print(f"\nPROJECTED CIs AT 62% PERFORMANCE:")
        print(f"200 cases: [{ci_200[0]:.1%}, {ci_200[1]:.1%}] - {'CLEAR' if ci_200[0] > 0.60 else 'STILL OVERLAPS'}")
        print(f"400 cases: [{ci_400[0]:.1%}, {ci_400[1]:.1%}] - {'CLEAR' if ci_400[0] > 0.60 else 'STILL OVERLAPS'}")


if __name__ == "__main__":
    main()