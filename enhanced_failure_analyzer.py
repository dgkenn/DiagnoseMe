#!/usr/bin/env python3
"""
Enhanced Failure Analysis and Learning System for DiagnoseME
Provides deep insights into the 38 failed cases to drive systematic improvements
"""

import json
import re
from collections import defaultdict, Counter
from typing import Dict, List, Any, Set, Tuple
from datetime import datetime
import numpy as np
from dataclasses import dataclass

@dataclass
class FailurePattern:
    pattern_type: str
    pattern_name: str
    frequency: int
    cases: List[str]
    confidence_impact: float
    suggested_fix: str
    priority: str


class EnhancedFailureAnalyzer:
    """
    Analyzes failure patterns to identify systematic learning opportunities
    """

    def __init__(self):
        self.failure_patterns = []
        self.learning_opportunities = []

    def analyze_evaluation_results(self, results_file: str) -> Dict[str, Any]:
        """Comprehensive analysis of evaluation failures"""

        with open(results_file, 'r') as f:
            results = json.load(f)

        failures = []
        successes = []

        # Extract detailed failure data
        for iteration in results.get('iteration_history', []):
            for failure in iteration.get('detailed_failures', []):
                failures.append(failure)

        # Get success cases for comparison (would need to be added to evaluation)
        # For now, analyze just failures

        analysis = {
            "summary": self._analyze_failure_summary(results, failures),
            "confidence_patterns": self._analyze_confidence_patterns(failures),
            "misclassification_patterns": self._analyze_misclassification_patterns(failures),
            "diagnosis_confusion_matrix": self._build_confusion_matrix(failures),
            "systematic_biases": self._detect_systematic_biases(failures),
            "retrieval_quality_issues": self._analyze_retrieval_quality(failures),
            "missing_discriminators": self._identify_missing_discriminators(failures),
            "learning_recommendations": [],
            "actionable_fixes": []
        }

        # Generate learning recommendations
        analysis["learning_recommendations"] = self._generate_learning_recommendations(analysis)
        analysis["actionable_fixes"] = self._generate_actionable_fixes(analysis)

        return analysis

    def _analyze_failure_summary(self, results: Dict, failures: List[Dict]) -> Dict:
        """Analyze high-level failure patterns"""

        total_cases = results['summary']['total_cases']
        failed_cases = len(failures)
        success_rate = (total_cases - failed_cases) / total_cases

        # Failure by expected diagnosis
        failure_by_diagnosis = Counter()
        confidence_by_diagnosis = defaultdict(list)

        for failure in failures:
            expected = failure['expected']
            failure_by_diagnosis[expected] += 1
            confidence_by_diagnosis[expected].extend(failure.get('confidence_scores', []))

        # Calculate failure rates and confidence patterns
        diagnosis_analysis = {}
        for diagnosis, count in failure_by_diagnosis.items():
            avg_confidence = np.mean(confidence_by_diagnosis[diagnosis]) if confidence_by_diagnosis[diagnosis] else 0
            diagnosis_analysis[diagnosis] = {
                "failure_count": count,
                "avg_wrong_confidence": avg_confidence,
                "failure_rate_in_failed_set": count / failed_cases
            }

        return {
            "total_cases": total_cases,
            "failed_cases": failed_cases,
            "success_rate": success_rate,
            "failure_rate": 1 - success_rate,
            "diagnosis_analysis": diagnosis_analysis,
            "most_problematic_diagnoses": sorted(failure_by_diagnosis.items(),
                                               key=lambda x: x[1], reverse=True)[:5]
        }

    def _analyze_confidence_patterns(self, failures: List[Dict]) -> Dict:
        """Analyze confidence score patterns in failures"""

        high_confidence_errors = []
        low_confidence_errors = []
        confidence_threshold = 0.25  # Above this is "high confidence"

        for failure in failures:
            top_confidence = failure.get('confidence_scores', [0])[0]
            if top_confidence >= confidence_threshold:
                high_confidence_errors.append(failure)
            else:
                low_confidence_errors.append(failure)

        return {
            "high_confidence_errors": {
                "count": len(high_confidence_errors),
                "percentage": len(high_confidence_errors) / len(failures) * 100,
                "examples": [
                    {
                        "case": f["case_id"],
                        "expected": f["expected"],
                        "predicted": f["predicted_top3"][0],
                        "confidence": f.get('confidence_scores', [0])[0]
                    }
                    for f in high_confidence_errors[:5]
                ],
                "issue": "System is confident but wrong - suggests systematic bias or missing features"
            },
            "low_confidence_errors": {
                "count": len(low_confidence_errors),
                "percentage": len(low_confidence_errors) / len(failures) * 100,
                "issue": "System is uncertain - suggests need for better discriminators or more training data"
            },
            "confidence_distribution": [f.get('confidence_scores', [0])[0] for f in failures]
        }

    def _analyze_misclassification_patterns(self, failures: List[Dict]) -> Dict:
        """Identify systematic misclassification patterns"""

        confusion_pairs = Counter()
        predicted_bias = Counter()

        for failure in failures:
            expected = failure['expected']
            predicted = failure['predicted_top3'][0] if failure['predicted_top3'] else "Unknown"

            confusion_pairs[(expected, predicted)] += 1
            predicted_bias[predicted] += 1

        # Find the most common wrong predictions
        top_confusions = confusion_pairs.most_common(10)

        # Identify systematic biases
        bias_analysis = {}
        for predicted_dx, count in predicted_bias.most_common(5):
            cases_with_bias = [f for f in failures if f['predicted_top3'][0] == predicted_dx]
            unique_expected = set(f['expected'] for f in cases_with_bias)

            bias_analysis[predicted_dx] = {
                "wrong_predictions": count,
                "confused_diagnoses": list(unique_expected),
                "bias_score": count / len(failures),
                "issue": f"System over-predicts {predicted_dx} for {len(unique_expected)} different conditions"
            }

        return {
            "top_confusion_pairs": [
                {
                    "expected": expected,
                    "predicted": predicted,
                    "frequency": count,
                    "percentage": count / len(failures) * 100
                }
                for (expected, predicted), count in top_confusions
            ],
            "systematic_biases": bias_analysis,
            "most_over_predicted": predicted_bias.most_common(3)
        }

    def _build_confusion_matrix(self, failures: List[Dict]) -> Dict:
        """Build confusion matrix for top diagnoses"""

        # Get all diagnoses involved in failures
        all_expected = {f['expected'] for f in failures}
        all_predicted = {p for f in failures for p in f['predicted_top3']}
        diagnoses = sorted(all_expected | all_predicted)

        matrix = defaultdict(lambda: defaultdict(int))

        for failure in failures:
            expected = failure['expected']
            predicted = failure['predicted_top3'][0] if failure['predicted_top3'] else "Unknown"
            matrix[expected][predicted] += 1

        return {
            "diagnoses": diagnoses,
            "matrix": dict(matrix),
            "interpretation": "Shows which diagnoses are commonly confused for others"
        }

    def _detect_systematic_biases(self, failures: List[Dict]) -> Dict:
        """Detect systematic biases in the model"""

        biases = {}

        # Anxiety/Panic bias (historically problematic)
        anxiety_overpredict = sum(1 for f in failures if "Anxiety" in f['predicted_top3'][0])
        if anxiety_overpredict > len(failures) * 0.15:  # More than 15% of failures
            biases["anxiety_panic_bias"] = {
                "severity": "HIGH",
                "description": f"Anxiety/Panic appears as top prediction in {anxiety_overpredict} failures ({anxiety_overpredict/len(failures)*100:.1f}%)",
                "suggested_fix": "Review anxiety scoring logic and add discriminators for other conditions"
            }

        # Generic response bias
        generic_patterns = ["Pattern aligns", "typical presentation", "consistent with"]
        generic_responses = 0
        for failure in failures:
            # Would need reasoning text to detect this - placeholder for now
            pass

        # Confidence inflation bias
        high_conf_wrong = sum(1 for f in failures if f.get('confidence_scores', [0])[0] > 0.3)
        if high_conf_wrong > len(failures) * 0.4:
            biases["confidence_inflation"] = {
                "severity": "MEDIUM",
                "description": f"{high_conf_wrong} failures have high confidence (overconfident)",
                "suggested_fix": "Recalibrate confidence scoring to be more conservative"
            }

        return biases

    def _analyze_retrieval_quality(self, failures: List[Dict]) -> Dict:
        """Analyze retrieval quality issues in failures"""

        # This would require access to retrieved documents for each case
        # For now, infer from confidence patterns

        low_confidence_cases = [f for f in failures if f.get('confidence_scores', [0])[0] < 0.2]

        return {
            "low_confidence_failures": len(low_confidence_cases),
            "potential_retrieval_issues": len(low_confidence_cases) / len(failures) * 100,
            "recommendation": "Review retrieved documents for low-confidence failures to assess retrieval quality"
        }

    def _identify_missing_discriminators(self, failures: List[Dict]) -> List[Dict]:
        """Identify missing discriminators that could improve accuracy"""

        # Common discriminators for chest pain
        discriminators = []

        # Analyze by expected diagnosis to suggest discriminators
        diagnosis_failures = defaultdict(list)
        for failure in failures:
            diagnosis_failures[failure['expected']].append(failure)

        for diagnosis, diag_failures in diagnosis_failures.items():
            if len(diag_failures) >= 3:  # Focus on diagnoses with multiple failures

                common_mispredictions = Counter()
                for f in diag_failures:
                    if f['predicted_top3']:
                        common_mispredictions[f['predicted_top3'][0]] += 1

                top_misprediction = common_mispredictions.most_common(1)
                if top_misprediction:
                    confused_with = top_misprediction[0][0]

                    discriminators.append({
                        "diagnosis": diagnosis,
                        "confused_with": confused_with,
                        "frequency": len(diag_failures),
                        "suggested_discriminators": self._suggest_discriminators(diagnosis, confused_with),
                        "priority": "HIGH" if len(diag_failures) >= 5 else "MEDIUM"
                    })

        return sorted(discriminators, key=lambda x: x['frequency'], reverse=True)

    def _suggest_discriminators(self, correct_dx: str, confused_dx: str) -> List[str]:
        """Suggest specific discriminators for diagnosis pairs"""

        discriminator_map = {
            ("GERD/Esophagitis", "Acute Coronary Syndrome / MI"): [
                "Response to antacids or PPI",
                "Relationship to meals/position",
                "Absence of radiation to arm/jaw",
                "Normal troponins"
            ],
            ("Costochondritis/MSK chest wall pain", "Acute Coronary Syndrome / MI"): [
                "Reproducible with palpation",
                "Sharp, stabbing quality",
                "Worsens with movement/breathing",
                "Normal ECG and troponins"
            ],
            ("Pericarditis/Myopericarditis", "Acute Coronary Syndrome / MI"): [
                "Sharp, pleuritic chest pain",
                "Positional (better sitting forward)",
                "Pericardial friction rub",
                "ST elevation in multiple leads"
            ],
            ("Aortic Dissection", "Anxiety/Panic"): [
                "Tearing/ripping pain quality",
                "Radiation to back",
                "Blood pressure differential",
                "Sudden onset at peak intensity"
            ]
        }

        return discriminator_map.get((correct_dx, confused_dx), [
            f"Clinical features distinguishing {correct_dx} from {confused_dx}",
            "Age and risk factor profile",
            "Pain characteristics and timing",
            "Associated symptoms"
        ])

    def _generate_learning_recommendations(self, analysis: Dict) -> List[Dict]:
        """Generate prioritized learning recommendations"""

        recommendations = []

        # High-priority fixes based on analysis
        summary = analysis['summary']
        confidence_patterns = analysis['confidence_patterns']
        misclass = analysis['misclassification_patterns']

        # Top diagnosis failures
        for diagnosis, count in summary['most_problematic_diagnoses']:
            if count >= 5:
                recommendations.append({
                    "priority": "HIGH",
                    "type": "DIAGNOSIS_SPECIFIC",
                    "title": f"Improve {diagnosis} recognition",
                    "description": f"{count} failures for {diagnosis} ({count/summary['failed_cases']*100:.1f}% of all failures)",
                    "action": f"Review {diagnosis} training data and scoring logic",
                    "estimated_impact": f"Could improve overall accuracy by {count/summary['total_cases']*100:.1f}%"
                })

        # Confidence calibration
        if confidence_patterns['high_confidence_errors']['count'] > 10:
            recommendations.append({
                "priority": "HIGH",
                "type": "CONFIDENCE_CALIBRATION",
                "title": "Fix overconfident predictions",
                "description": f"{confidence_patterns['high_confidence_errors']['count']} high-confidence errors",
                "action": "Recalibrate confidence scoring algorithm",
                "estimated_impact": "Reduce dangerous overconfidence in wrong predictions"
            })

        # Systematic bias fixes
        if misclass['systematic_biases']:
            for dx, bias_info in misclass['systematic_biases'].items():
                if bias_info['bias_score'] > 0.15:
                    recommendations.append({
                        "priority": "MEDIUM",
                        "type": "BIAS_CORRECTION",
                        "title": f"Reduce {dx} over-prediction bias",
                        "description": f"System incorrectly predicts {dx} in {bias_info['wrong_predictions']} cases",
                        "action": f"Review {dx} scoring thresholds and add discriminators",
                        "estimated_impact": f"Could fix {bias_info['wrong_predictions']} cases"
                    })

        return sorted(recommendations, key=lambda x: {"HIGH": 3, "MEDIUM": 2, "LOW": 1}[x['priority']], reverse=True)

    def _generate_actionable_fixes(self, analysis: Dict) -> List[Dict]:
        """Generate specific, actionable fixes"""

        fixes = []

        # Based on missing discriminators
        for discriminator in analysis['missing_discriminators']:
            fixes.append({
                "type": "ADD_DISCRIMINATORS",
                "diagnosis": discriminator['diagnosis'],
                "implementation": {
                    "location": "src/ddx/knowledge_base.py",
                    "action": f"Add discriminator features: {', '.join(discriminator['suggested_discriminators'])}",
                    "code_change": f"Update {discriminator['diagnosis']} feature weights"
                },
                "test_cases": [f"Re-evaluate {discriminator['frequency']} failed cases for {discriminator['diagnosis']}"],
                "expected_improvement": f"Fix {discriminator['frequency']} cases"
            })

        # Based on systematic biases
        for bias_name, bias_info in analysis['systematic_biases'].items():
            if bias_info['severity'] == 'HIGH':
                fixes.append({
                    "type": "BIAS_CORRECTION",
                    "bias": bias_name,
                    "implementation": {
                        "location": "src/scoring/",
                        "action": bias_info['suggested_fix'],
                        "priority": "HIGH"
                    }
                })

        return fixes


def analyze_failures_with_enhanced_output(results_file: str = None):
    """Run enhanced failure analysis and generate comprehensive report"""

    if not results_file:
        # Find most recent results
        import glob
        files = glob.glob("cp1_*evaluation_results_*.json")
        if files:
            results_file = max(files, key=lambda f: f.split('_')[-1])

    if not results_file:
        print("No evaluation results file found")
        return

    analyzer = EnhancedFailureAnalyzer()
    analysis = analyzer.analyze_evaluation_results(results_file)

    print("Enhanced Failure Analysis Report")
    print("=" * 50)

    # Summary
    summary = analysis['summary']
    print(f"\nOVERALL SUMMARY:")
    print(f"Failed cases: {summary['failed_cases']}/{summary['total_cases']} ({summary['failure_rate']*100:.1f}%)")
    print(f"Most problematic diagnoses:")
    for diagnosis, count in summary['most_problematic_diagnoses']:
        print(f"  - {diagnosis}: {count} failures")

    # Confidence patterns
    conf = analysis['confidence_patterns']
    print(f"\nCONFIDENCE PATTERNS:")
    print(f"High-confidence errors: {conf['high_confidence_errors']['count']} ({conf['high_confidence_errors']['percentage']:.1f}%)")
    print(f"Issue: {conf['high_confidence_errors']['issue']}")

    # Top confusions
    print(f"\nTOP MISCLASSIFICATION PATTERNS:")
    for confusion in analysis['misclassification_patterns']['top_confusion_pairs'][:5]:
        print(f"  {confusion['expected']} → {confusion['predicted']}: {confusion['frequency']} cases ({confusion['percentage']:.1f}%)")

    # Systematic biases
    print(f"\nSYSTEMATIC BIASES:")
    for bias_name, bias_info in analysis['systematic_biases'].items():
        print(f"  {bias_name}: {bias_info['severity']} - {bias_info['description']}")

    # Learning recommendations
    print(f"\nLEARNING RECOMMENDATIONS (Top 3):")
    for i, rec in enumerate(analysis['learning_recommendations'][:3]):
        print(f"  {i+1}. [{rec['priority']}] {rec['title']}")
        print(f"     {rec['description']}")
        print(f"     Action: {rec['action']}")
        print(f"     Impact: {rec['estimated_impact']}")

    # Save detailed analysis
    output_file = f"enhanced_failure_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(analysis, f, indent=2)

    print(f"\nDetailed analysis saved to: {output_file}")
    return analysis


if __name__ == "__main__":
    analysis = analyze_failures_with_enhanced_output()