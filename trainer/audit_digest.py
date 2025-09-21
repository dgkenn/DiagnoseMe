"""
Audit digest aggregator for DiagnoseMe recursive trainer
Analyzes failure patterns and generates remediation suggestions
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict, Counter
import json


@dataclass
class FailureTaxonomy:
    """Aggregated failure analysis"""
    failure_counts: Dict[str, int]
    failure_details: Dict[str, List[Dict[str, Any]]]
    dominant_failures: List[Tuple[str, int]]
    root_cause_analysis: Dict[str, str]
    remediation_suggestions: Dict[str, List[str]]
    severity_levels: Dict[str, str]

    def get_dominant_failures(self, top_k: int = 5) -> List[Tuple[str, int]]:
        """Get top K most frequent failures"""
        return self.dominant_failures[:top_k]

    def get_critical_failures(self) -> List[str]:
        """Get failures marked as critical severity"""
        return [
            failure for failure, severity in self.severity_levels.items()
            if severity == "critical"
        ]


class AuditDigester:
    """Processes audit data to extract failure patterns and insights"""

    def __init__(self):
        # Define failure code mappings and severity levels
        self.failure_severity_map = {
            # Critical safety failures
            "overlay:EXPECTED_FLAG_MISSED": "critical",
            "overlay:FLOOR_NOT_APPLIED": "critical",

            # Major functionality failures
            "clarify:NO_QUESTIONS": "major",
            "rank:EVIDENCE_ZEROED": "major",
            "parse:EMPTY_FEATURES": "major",

            # Minor optimization opportunities
            "clarify:DELTA_TOO_SMALL": "minor",
            "retrieve:QUERY_TOO_NARROW": "minor",
            "calibrate:CALIBRATOR_STALE": "minor",
        }

        # Root cause analysis mapping
        self.root_cause_map = {
            "overlay:EXPECTED_FLAG_MISSED": "Red flag detection discriminators need adjustment",
            "overlay:FLOOR_NOT_APPLIED": "Safety floor thresholds not properly configured",
            "clarify:NO_QUESTIONS": "Insufficient question candidates or poor IG calculations",
            "clarify:DELTA_TOO_SMALL": "Questions not discriminative enough or poor answer mapping",
            "clarify:ANSWER_NOT_MAPPED": "Answer processing pipeline has gaps",
            "rank:EVIDENCE_ZEROED": "Evidence weights too low or retrieval failing",
            "rank:PRIORS_DOMINATE": "Prior weights too high relative to evidence",
            "retrieve:NO_RESULTS": "Query construction or index coverage issues",
            "retrieve:QUERY_TOO_NARROW": "Retrieval alpha too restrictive",
            "retrieve:RETRACTED_DOMINATED": "Need higher topK for edge cases",
            "parse:NEGATION_MISFIRE": "Negation detection rules need refinement",
            "parse:EMPTY_FEATURES": "Feature extraction pipeline failing",
            "calibrate:CALIBRATOR_STALE": "Calibrator needs retraining on current data",
            "calibrate:S_OUT_OF_RANGE": "Probability outputs outside calibrator range",
        }

        # Remediation suggestions mapping
        self.remediation_map = {
            "overlay:EXPECTED_FLAG_MISSED": [
                "Review red flag diagnosis patterns in failed cases",
                "Adjust discriminator thresholds for critical diagnoses",
                "Add missing red flag indicators to parser rules",
                "STOP: Fix red flag detection before other optimizations"
            ],
            "overlay:FLOOR_NOT_APPLIED": [
                "Verify safety floor configuration",
                "Check red flag overlay application logic",
                "Ensure critical diagnoses have minimum probability floors",
                "STOP: Fix safety floors before other optimizations"
            ],
            "clarify:NO_QUESTIONS": [
                "Increase retrieval topK to expand question candidate pool",
                "Review information gain calculation methodology",
                "Check question bank coverage for common diagnosis pairs",
                "Consider relaxing bucket collision constraints"
            ],
            "clarify:DELTA_TOO_SMALL": [
                "Improve question discriminative power",
                "Review likelihood ratio mappings for questions",
                "Increase evidence weight relative to priors",
                "Check answer processing accuracy"
            ],
            "rank:EVIDENCE_ZEROED": [
                "Increase evidence weights in scoring function",
                "Improve retrieval quality (lower alpha or higher topK)",
                "Review evidence extraction and processing pipeline"
            ],
            "rank:PRIORS_DOMINATE": [
                "Reduce prior weights in scoring function",
                "Increase evidence weights to balance influence",
                "Review prior probability assignments"
            ],
            "retrieve:NO_RESULTS": [
                "Increase retrieval alpha for broader matching",
                "Increase topK parameter",
                "Review query construction and indexing"
            ],
            "parse:NEGATION_MISFIRE": [
                "Add unit tests for negation detection",
                "Review negation rule coverage",
                "Check for context-dependent negation patterns"
            ],
            "parse:EMPTY_FEATURES": [
                "Review feature extraction pipeline",
                "Check for input preprocessing issues",
                "Verify parser discriminator coverage"
            ]
        }

    def digest_evaluation_results(self, evaluation_results: List[Any]) -> FailureTaxonomy:
        """Process evaluation results to extract failure taxonomy"""

        failure_counts = Counter()
        failure_details = defaultdict(list)

        # Process each case result
        for result in evaluation_results:
            if hasattr(result, 'failure_flags'):
                for flag in result.failure_flags:
                    failure_counts[flag] += 1
                    failure_details[flag].append({
                        "case_id": result.case_id,
                        "timestamp": result.timestamp,
                        "additional_context": self._extract_failure_context(result, flag)
                    })

            # Extract audit-based failures
            if hasattr(result, 'audit') and result.audit:
                audit_failures = self._extract_audit_failures(result.audit)
                for failure_code in audit_failures:
                    failure_counts[failure_code] += 1
                    failure_details[failure_code].append({
                        "case_id": result.case_id,
                        "timestamp": result.timestamp,
                        "audit_context": audit_failures[failure_code]
                    })

        # Sort failures by frequency
        dominant_failures = failure_counts.most_common()

        # Generate severity levels
        severity_levels = {}
        for failure_code, _ in dominant_failures:
            severity_levels[failure_code] = self.failure_severity_map.get(failure_code, "minor")

        # Generate root cause analysis
        root_cause_analysis = {}
        for failure_code, _ in dominant_failures:
            root_cause_analysis[failure_code] = self.root_cause_map.get(
                failure_code, "Unknown failure pattern - requires investigation"
            )

        # Generate remediation suggestions
        remediation_suggestions = {}
        for failure_code, _ in dominant_failures:
            remediation_suggestions[failure_code] = self.remediation_map.get(
                failure_code, ["Manual investigation required"]
            )

        return FailureTaxonomy(
            failure_counts=dict(failure_counts),
            failure_details=dict(failure_details),
            dominant_failures=dominant_failures,
            root_cause_analysis=root_cause_analysis,
            remediation_suggestions=remediation_suggestions,
            severity_levels=severity_levels
        )

    def _extract_failure_context(self, result, failure_flag: str) -> Dict[str, Any]:
        """Extract additional context for a failure"""
        context = {}

        if failure_flag.startswith("clarify:"):
            context["clarify_turns"] = getattr(result, 'clarify_turns', 0)
            context["delta_top1"] = getattr(result, 'delta_top1', 0.0)
            context["questions_asked"] = len(getattr(result, 'clarify_questions', []))

        elif failure_flag.startswith("rank:"):
            if hasattr(result, 'diagnoses') and result.diagnoses:
                context["top1_probability"] = result.diagnoses[0].get("p", 0.0)
                context["probability_spread"] = self._calculate_probability_spread(result.diagnoses)

        elif failure_flag.startswith("parse:"):
            context["success"] = result.success
            context["response_time"] = result.response_time_ms

        return context

    def _extract_audit_failures(self, audit_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Extract failure codes from audit data"""
        failures = {}

        # Check red flag overlay
        red_flag_overlay = audit_data.get("red_flag_overlay", {})
        if not red_flag_overlay.get("applied", False):
            expected_flags = red_flag_overlay.get("expected_flags", [])
            if expected_flags:
                failures["overlay:FLOOR_NOT_APPLIED"] = {
                    "expected_flags": expected_flags,
                    "applied": False
                }

        # Check clarification loop
        clarify_loop = audit_data.get("clarify_loop", {})
        if clarify_loop:
            questions_selected = clarify_loop.get("questions_selected", 0)
            if questions_selected == 0:
                failures["clarify:NO_QUESTIONS"] = {
                    "candidates_tested": clarify_loop.get("candidates_tested", 0),
                    "rejections": clarify_loop.get("rejections", {})
                }

            delta_top1 = clarify_loop.get("delta_top1", 0.0)
            if delta_top1 < 0.05:  # Very small improvement
                failures["clarify:DELTA_TOO_SMALL"] = {
                    "delta_top1": delta_top1,
                    "questions_selected": questions_selected
                }

        # Check scoring breakdown
        scoring_breakdown = audit_data.get("scoring_breakdown", {})
        if scoring_breakdown:
            evidence_count = scoring_breakdown.get("evidence_pieces_used", 0)
            if evidence_count == 0:
                failures["rank:EVIDENCE_ZEROED"] = {
                    "evidence_pieces_used": evidence_count,
                    "retrieval_results": scoring_breakdown.get("retrieval_results", 0)
                }

        # Check parsing summary
        parsing_summary = audit_data.get("parsing_summary", {})
        if parsing_summary:
            features_extracted = parsing_summary.get("features_extracted", 0)
            if features_extracted == 0:
                failures["parse:EMPTY_FEATURES"] = {
                    "input_length": parsing_summary.get("input_length", 0),
                    "discriminators_fired": parsing_summary.get("discriminators_fired", 0)
                }

        return failures

    def _calculate_probability_spread(self, diagnoses: List[Dict[str, Any]]) -> float:
        """Calculate spread in diagnosis probabilities"""
        if len(diagnoses) < 2:
            return 0.0

        probs = [d.get("p", 0.0) for d in diagnoses[:3]]  # Top 3
        return max(probs) - min(probs)

    def generate_failure_report(self, taxonomy: FailureTaxonomy) -> str:
        """Generate human-readable failure analysis report"""

        lines = []
        lines.append("=== FAILURE ANALYSIS REPORT ===")
        lines.append("")

        if not taxonomy.failure_counts:
            lines.append("[OK] No failures detected")
            return "\n".join(lines)

        # Critical failures first
        critical_failures = taxonomy.get_critical_failures()
        if critical_failures:
            lines.append("[CRITICAL] CRITICAL FAILURES (MUST FIX FIRST):")
            for failure in critical_failures:
                count = taxonomy.failure_counts[failure]
                lines.append(f"  [ERROR] {failure}: {count} cases")
                lines.append(f"     Root Cause: {taxonomy.root_cause_analysis[failure]}")
                for suggestion in taxonomy.remediation_suggestions[failure]:
                    lines.append(f"     [IDEA] {suggestion}")
                lines.append("")

        # Top 5 most frequent failures
        lines.append("[STATS] MOST FREQUENT FAILURES:")
        for failure_code, count in taxonomy.get_dominant_failures(5):
            severity = taxonomy.severity_levels[failure_code]
            severity_icon = {"critical": "[CRITICAL]", "major": "[WARN]", "minor": "[INFO]"}[severity]

            lines.append(f"  {severity_icon} {failure_code}: {count} cases ({severity})")
            lines.append(f"     {taxonomy.root_cause_analysis[failure_code]}")

        lines.append("")

        # Remediation priorities
        lines.append("[TARGET] RECOMMENDED ACTIONS (Priority Order):")
        remediation_priority = ["critical", "major", "minor"]

        for severity in remediation_priority:
            severity_failures = [
                (code, count) for code, count in taxonomy.dominant_failures
                if taxonomy.severity_levels[code] == severity
            ]

            if severity_failures:
                lines.append(f"  {severity.upper()} Priority:")
                for code, count in severity_failures[:3]:  # Top 3 per severity
                    lines.append(f"    - {code} ({count} cases)")
                    for suggestion in taxonomy.remediation_suggestions[code][:2]:  # Top 2 suggestions
                        lines.append(f"      - {suggestion}")

        return "\n".join(lines)

    def extract_clarify_insights(self, evaluation_results: List[Any]) -> Dict[str, Any]:
        """Extract specific insights about clarification performance"""

        clarify_cases = [r for r in evaluation_results if hasattr(r, 'clarify_turns') and r.clarify_turns > 0]

        if not clarify_cases:
            return {"message": "No clarification cases found"}

        # Aggregate clarification metrics
        total_turns = sum(r.clarify_turns for r in clarify_cases)
        total_delta_top1 = sum(r.delta_top1 for r in clarify_cases)
        total_questions = sum(len(r.clarify_questions) for r in clarify_cases)

        insights = {
            "clarify_coverage": len(clarify_cases) / len(evaluation_results),
            "avg_turns": total_turns / len(clarify_cases),
            "avg_delta_top1": total_delta_top1 / len(clarify_cases),
            "avg_questions_per_case": total_questions / len(clarify_cases),
            "high_impact_cases": len([r for r in clarify_cases if r.delta_top1 >= 0.15]),
            "low_impact_cases": len([r for r in clarify_cases if r.delta_top1 < 0.05]),
        }

        # Extract question effectiveness patterns
        all_questions = []
        for result in clarify_cases:
            for q in result.clarify_questions:
                all_questions.append(q)

        if all_questions:
            # Count question types/buckets
            bucket_counts = Counter()
            for q in all_questions:
                bucket = q.get("bucket", "unknown")
                bucket_counts[bucket] += 1

            insights["most_common_buckets"] = dict(bucket_counts.most_common(5))

        return insights