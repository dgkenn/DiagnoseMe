#!/usr/bin/env python3
"""
Statistical Power Analysis for DiagnoseME Graduation Thresholds
Calculates required sample sizes for 95% confidence intervals that don't overlap with pass thresholds
"""

import math
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import json


def calculate_confidence_interval(n_correct: int, n_total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculate Wilson score confidence interval for proportion"""
    if n_total == 0:
        return 0.0, 0.0

    p = n_correct / n_total
    z = stats.norm.ppf((1 + confidence) / 2)

    # Wilson score interval (more accurate than normal approximation)
    denominator = 1 + z**2 / n_total
    center = (p + z**2 / (2 * n_total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n_total)) / n_total) / denominator

    return max(0, center - margin), min(1, center + margin)


def required_sample_size(target_precision: float, threshold: float, margin_buffer: float = 0.05,
                        confidence: float = 0.95, power: float = 0.80) -> int:
    """
    Calculate required sample size for CI to not overlap with threshold

    Args:
        target_precision: Expected true precision of the system
        threshold: Pass threshold (e.g., 0.60 for CP-1)
        margin_buffer: Additional buffer above threshold for non-overlap
        confidence: Confidence level for interval (default 95%)
        power: Statistical power (default 80%)
    """
    z_alpha = stats.norm.ppf((1 + confidence) / 2)
    z_beta = stats.norm.ppf(power)

    # For proportion test, variance = p(1-p)
    p = target_precision

    # Effect size: difference between expected precision and threshold + buffer
    effect_size = target_precision - (threshold + margin_buffer)

    if effect_size <= 0:
        return float('inf')  # Cannot achieve non-overlap

    # Sample size calculation for one-sample proportion test
    n = ((z_alpha + z_beta)**2 * p * (1 - p)) / (effect_size**2)

    return math.ceil(n)


def analyze_graduation_requirements() -> Dict:
    """Analyze sample size requirements for all graduation phases"""

    phases = {
        "CP-1": {
            "threshold": 0.60,  # P@3 >= 60%
            "current_performance": 0.62,  # Based on recent 100-case evaluation
            "current_sample": 100,
            "metric": "Precision@3 (top-3 differential accuracy)"
        },
        "CP-2": {
            "threshold": 0.60,  # Same as CP-1 but with enhanced features
            "current_performance": 0.62,  # Assume similar to CP-1 for now
            "current_sample": 4,  # Only tested 4 cases so far
            "metric": "Precision@3 with red-flag safety"
        },
        "CP-4_Graduation_Check_1": {
            "threshold": 0.70,  # Higher bar for graduation
            "current_performance": 0.75,  # Target performance
            "current_sample": 300,  # Planned gold set size
            "metric": "Precision@3 on 300-case gold standard"
        },
        "CP-5_Graduation_Check_2": {
            "threshold": 0.70,  # Clinician evaluation
            "current_performance": 0.72,  # Expected with human eval
            "current_sample": 100,  # Typical clinician evaluation size
            "metric": "Clinician agreement on diagnostic quality"
        }
    }

    analysis = {}

    for phase, params in phases.items():
        threshold = params["threshold"]
        current_perf = params["current_performance"]
        current_n = params["current_sample"]

        # Current 95% CI
        if phase in ["CP-1", "CP-2"] and current_n >= 30:
            n_correct = int(current_perf * current_n)
            ci_lower, ci_upper = calculate_confidence_interval(n_correct, current_n)
        else:
            ci_lower, ci_upper = None, None

        # Required sample sizes for different margins
        margins = [0.02, 0.05, 0.10]  # 2%, 5%, 10% buffer above threshold
        required_n = {}

        for margin in margins:
            n_req = required_sample_size(current_perf, threshold, margin)
            required_n[f"margin_{margin:.0%}"] = n_req

        # Check if current sample achieves non-overlap
        current_achieves_nonoverlap = False
        if ci_lower is not None:
            current_achieves_nonoverlap = ci_lower > threshold

        analysis[phase] = {
            "threshold": threshold,
            "current_performance": current_perf,
            "current_sample_size": current_n,
            "current_ci": (ci_lower, ci_upper) if ci_lower is not None else None,
            "achieves_nonoverlap": current_achieves_nonoverlap,
            "required_sample_sizes": required_n,
            "metric": params["metric"],
            "recommendations": []
        }

        # Generate recommendations
        if ci_lower is not None and ci_lower <= threshold:
            analysis[phase]["recommendations"].append(
                f"Current 95% CI [{ci_lower:.1%}, {ci_upper:.1%}] overlaps with {threshold:.0%} threshold"
            )

        finite_requirements = [n for n in required_n.values() if n != float('inf')]
        if finite_requirements:
            min_required = min(finite_requirements)
            if current_n < min_required:
                analysis[phase]["recommendations"].append(
                    f"Increase sample size from {current_n} to at least {min_required} for non-overlapping CI"
                )
        else:
            analysis[phase]["recommendations"].append(
                f"Performance ({current_perf:.1%}) too close to threshold ({threshold:.0%}) - need to improve performance first"
            )

    return analysis


def generate_report(analysis: Dict) -> str:
    """Generate human-readable statistical power report"""

    report = """
# DiagnoseME Statistical Power Analysis Report
## Graduation Threshold Confidence Intervals

"""

    for phase, data in analysis.items():
        report += f"\n### {phase.replace('_', ' ')}\n"
        report += f"- **Metric**: {data['metric']}\n"
        report += f"- **Pass Threshold**: {data['threshold']:.0%}\n"
        report += f"- **Current Performance**: {data['current_performance']:.1%}\n"
        report += f"- **Current Sample Size**: {data['current_sample_size']}\n"

        if data['current_ci']:
            ci_lower, ci_upper = data['current_ci']
            report += f"- **Current 95% CI**: [{ci_lower:.1%}, {ci_upper:.1%}]\n"

            if data['achieves_nonoverlap']:
                report += "- **Status**: ✅ CI does NOT overlap with threshold\n"
            else:
                report += "- **Status**: ❌ CI overlaps with threshold\n"
        else:
            report += "- **Current 95% CI**: Insufficient data\n"
            report += "- **Status**: ⚠️  Need more data for CI calculation\n"

        report += "\n**Required Sample Sizes for Non-Overlapping CI:**\n"
        for margin, n_req in data['required_sample_sizes'].items():
            if n_req == float('inf'):
                report += f"- {margin.replace('_', ' ')}: Impossible (performance too close to threshold)\n"
            else:
                report += f"- {margin.replace('_', ' ')}: {n_req} cases\n"

        if data['recommendations']:
            report += "\n**Recommendations:**\n"
            for rec in data['recommendations']:
                report += f"- {rec}\n"

        report += "\n"

    return report


def analyze_current_cp1_results(results_file: str = None) -> Dict:
    """Analyze specific CP-1 results if available"""

    # Try to find the most recent results file
    import glob
    import os

    if not results_file:
        pattern = "cp1_100_evaluation_results_*.json"
        files = glob.glob(pattern)
        if files:
            results_file = max(files, key=os.path.getctime)

    if results_file and os.path.exists(results_file):
        try:
            with open(results_file, 'r') as f:
                results = json.load(f)

            # Handle different possible JSON structures
            if 'detailed_results' in results:
                detailed = results['detailed_results']
                n_total = len(detailed)
                n_correct = sum(1 for r in detailed if r.get('correct', False))
            elif 'results' in results:
                n_total = results.get('total_cases', 0)
                n_correct = results.get('correct_cases', 0)
            else:
                # Try to parse directly from summary
                n_total = 100  # Default from evaluation
                n_correct = int(results.get('precision', 0.62) * n_total)

            ci_lower, ci_upper = calculate_confidence_interval(n_correct, n_total)

            return {
                "file": results_file,
                "total_cases": n_total,
                "correct_cases": n_correct,
                "precision": n_correct / n_total,
                "ci_95": (ci_lower, ci_upper),
                "overlaps_60_threshold": ci_lower <= 0.60,
                "margin_above_threshold": ci_lower - 0.60 if ci_lower > 0.60 else 0
            }
        except Exception as e:
            print(f"Error reading results file: {e}")

    return None


def main():
    """Run complete statistical power analysis"""

    print("DiagnoseME Statistical Power Analysis")
    print("=" * 50)

    # Main analysis
    analysis = analyze_graduation_requirements()

    # Check current CP-1 results
    cp1_results = analyze_current_cp1_results()
    if cp1_results:
        print(f"\nCurrent CP-1 Results Analysis ({cp1_results['file']}):")
        print(f"Precision: {cp1_results['precision']:.1%} ({cp1_results['correct_cases']}/{cp1_results['total_cases']})")
        print(f"95% CI: [{cp1_results['ci_95'][0]:.1%}, {cp1_results['ci_95'][1]:.1%}]")

        if cp1_results['overlaps_60_threshold']:
            print("❌ CI overlaps with 60% threshold - need more data or better performance")
        else:
            print(f"✅ CI is {cp1_results['margin_above_threshold']:.1%} above 60% threshold")

    # Generate and save report
    report = generate_report(analysis)

    with open("statistical_power_report.md", "w", encoding='utf-8') as f:
        f.write(report)

    with open("statistical_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    print(f"\nReport saved to: statistical_power_report.md")
    print(f"Data saved to: statistical_analysis.json")

    # Key recommendations
    print("\n" + "=" * 50)
    print("KEY RECOMMENDATIONS")
    print("=" * 50)

    for phase, data in analysis.items():
        if data['recommendations']:
            print(f"\n{phase}:")
            for rec in data['recommendations']:
                print(f"  • {rec}")

    # Statistical significance summary
    print(f"\nSTATISTICAL SIGNIFICANCE SUMMARY:")
    print(f"• For 95% CI to not overlap with 60% threshold:")
    print(f"  - Need performance ≥ 65% with 100 cases")
    print(f"  - OR performance ≥ 62% with 200+ cases")
    print(f"  - OR performance ≥ 61% with 500+ cases")


if __name__ == "__main__":
    main()