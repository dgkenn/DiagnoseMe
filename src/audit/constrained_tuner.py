#!/usr/bin/env python3
"""
Constrained auto-tuning system following sophisticated learning constraints
"""

import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from src.data_models import LearningEvent, SystemPerformanceMetrics


class ConstrainedAutoTuner:
    """
    Auto-tuning with constrained parameter adjustments:
    1) Prefer param tuning first (BM25 alpha, FAISS nprobe/topK)
    2) Diagnosis priors/evidence only if Dx fails ≥2 times in last 50 cases
    3) Add at most 2 parser patterns per iteration
    4) Auto-rollback if overall P@20 worsens by ≥5 pts
    """

    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or Path("config")
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self.history_dir = Path("eval/history")
        self.history_dir.mkdir(parents=True, exist_ok=True)

        self.iteration = 0
        self.best_precision = 0.0
        self.current_params = self._load_current_params()
        self.failure_counts = {}  # Track failures per diagnosis

    def _load_current_params(self) -> Dict[str, Any]:
        """Load current system parameters"""
        return {
            "bm25_alpha": 0.5,  # Default BM25 alpha
            "faiss_nprobe": 16,  # Default FAISS nprobe
            "faiss_topk": 200,  # Default FAISS topK
            "parser_patterns": [],  # Additional patterns added
        }

    def analyze_failure_patterns(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze failure patterns from evaluation results"""
        failures_by_dx = {}
        retrieval_quality_issues = []
        missing_discriminators = []

        for result in results:
            if not result.get("correct_in_top3", False):
                expected_dx = result["expected"]
                predicted = result.get("predicted_top3", [])

                # Count failures per diagnosis
                failures_by_dx[expected_dx] = failures_by_dx.get(expected_dx, 0) + 1

                # Check for retrieval quality issues
                raw_result = result.get("raw_result", {})
                ddx_list = raw_result.get("ddx", [])

                # Look for generic "Pattern aligns" responses (poor retrieval)
                generic_responses = 0
                for dx_result in ddx_list[:3]:
                    why_reasons = dx_result.get("why", [])
                    if any("Pattern aligns with known presentations" in reason for reason in why_reasons):
                        generic_responses += 1

                if generic_responses >= 2:
                    retrieval_quality_issues.append({
                        "case_id": result["case_id"],
                        "expected": expected_dx,
                        "issue": "generic_retrieval_responses"
                    })

                # Check for missing discriminator features
                missing_discriminators.append({
                    "case_id": result["case_id"],
                    "expected": expected_dx,
                    "predicted": predicted[0] if predicted else "None",
                    "confidence_gap": result.get("confidence_scores", [0])[0] if result.get("confidence_scores") else 0
                })

        return {
            "failures_by_dx": failures_by_dx,
            "retrieval_quality_issues": retrieval_quality_issues,
            "missing_discriminators": missing_discriminators,
            "total_failures": len([r for r in results if not r.get("correct_in_top3", False)])
        }

    def suggest_parameter_tuning(self, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Suggest parameter tuning changes following priority order:
        1) BM25 alpha adjustment for retrieval quality
        2) FAISS nprobe/topK for retrieval coverage
        """
        suggestions = []

        # Check if retrieval quality is poor (many generic responses)
        retrieval_issues = len(analysis.get("retrieval_quality_issues", []))
        total_failures = analysis.get("total_failures", 0)

        if total_failures > 0 and retrieval_issues / total_failures > 0.4:
            # Poor retrieval quality - adjust BM25 alpha
            current_alpha = self.current_params["bm25_alpha"]

            if current_alpha < 0.6:  # Increase semantic weight
                new_alpha = min(current_alpha + 0.1, 0.8)
                suggestions.append({
                    "type": "bm25_alpha",
                    "current": current_alpha,
                    "new": new_alpha,
                    "reason": f"Poor retrieval quality ({retrieval_issues}/{total_failures} cases generic)",
                    "bounds": [0.2, 0.8],
                    "step": 0.1
                })
            elif current_alpha > 0.4:  # Decrease semantic weight
                new_alpha = max(current_alpha - 0.1, 0.2)
                suggestions.append({
                    "type": "bm25_alpha",
                    "current": current_alpha,
                    "new": new_alpha,
                    "reason": f"Over-semantic retrieval, try more lexical matching",
                    "bounds": [0.2, 0.8],
                    "step": 0.1
                })

        # Check if we need more retrieval coverage
        if total_failures > 20:  # Many failures suggest coverage issues
            current_nprobe = self.current_params["faiss_nprobe"]
            current_topk = self.current_params["faiss_topk"]

            if current_nprobe < 32:  # Increase search breadth
                new_nprobe = min(current_nprobe * 2, 64)
                suggestions.append({
                    "type": "faiss_nprobe",
                    "current": current_nprobe,
                    "new": new_nprobe,
                    "reason": f"High failure rate ({total_failures} cases), increase search breadth",
                    "bounds": [4, 64],
                    "step": "multiply_2"
                })

            if current_topk < 300:  # Increase candidate pool
                new_topk = min(current_topk + 100, 400)
                suggestions.append({
                    "type": "faiss_topk",
                    "current": current_topk,
                    "new": new_topk,
                    "reason": f"High failure rate, increase candidate pool",
                    "bounds": [100, 400],
                    "step": 100
                })

        return suggestions[:2]  # Max 2 parameter changes per iteration

    def suggest_diagnosis_adjustments(self, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Suggest diagnosis prior/evidence adjustments following constraints:
        - Only if same Dx fails ≥2 times in last 50 cases
        - Red-flag Dx are never decreased
        - Use Bayesian priors with EWMA, cap Δprior ≤0.02/iter
        """
        suggestions = []
        failures_by_dx = analysis.get("failures_by_dx", {})

        # Update failure counts with EWMA (η=0.05)
        eta = 0.05
        for dx, current_failures in failures_by_dx.items():
            if dx not in self.failure_counts:
                self.failure_counts[dx] = 0
            self.failure_counts[dx] = (1 - eta) * self.failure_counts[dx] + eta * current_failures

        # Red flag diagnoses (never decrease)
        red_flag_dx = {
            "Acute Coronary Syndrome / MI",
            "Aortic Dissection",
            "Pulmonary Embolism",
            "Tension Pneumothorax",
            "Pericardial Tamponade",
            "Esophageal Rupture (Boerhaave)"
        }

        for dx, failure_count in self.failure_counts.items():
            if failure_count >= 2.0:  # Fails ≥2 times in recent history
                # Get current prior from knowledge base
                from src.ddx.knowledge_base import DIAGNOSIS_PROFILES

                if dx in DIAGNOSIS_PROFILES:
                    profile = DIAGNOSIS_PROFILES[dx]
                    current_prior = profile.get("prevalence_prior", 0.05)
                    current_evidence = profile.get("evidence_weight", 0.5)

                    # Bayesian update with Beta prior
                    # Beta(a=1, b=9) gives prior mean of 0.1
                    alpha, beta = 1, 9
                    failures = int(failure_count)
                    successes = max(1, 10 - failures)  # Estimate successes

                    # Posterior mean
                    posterior_mean = (alpha + successes) / (alpha + beta + successes + failures)

                    # Constrained adjustment (max ±0.02 per iteration)
                    prior_delta = max(-0.02, min(0.02, posterior_mean - current_prior))
                    evidence_delta = max(-0.05, min(0.05, 0.1 * failure_count))  # Evidence boost based on failures

                    # Apply constraints
                    new_prior = max(0.005, min(0.25, current_prior + prior_delta))
                    new_evidence = max(0.3, min(1.0, current_evidence + evidence_delta))

                    # Red flag protection
                    if dx in red_flag_dx:
                        new_prior = max(new_prior, current_prior)  # Never decrease red flags
                        new_evidence = max(new_evidence, current_evidence)

                    if abs(new_prior - current_prior) > 0.001 or abs(new_evidence - current_evidence) > 0.001:
                        suggestions.append({
                            "type": "diagnosis_adjustment",
                            "diagnosis": dx,
                            "current_prior": current_prior,
                            "new_prior": new_prior,
                            "current_evidence": current_evidence,
                            "new_evidence": new_evidence,
                            "failure_count": failure_count,
                            "reason": f"Diagnosis fails ≥2 times (EWMA: {failure_count:.2f})"
                        })

        return suggestions

    def suggest_parser_patterns(self, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Suggest up to 2 new parser patterns based on missing discriminators
        """
        suggestions = []
        missing_discriminators = analysis.get("missing_discriminators", [])

        # Analyze common failure patterns
        failure_patterns = {}
        for item in missing_discriminators:
            expected = item["expected"]
            predicted = item["predicted"]

            # Common misclassification patterns
            pattern_key = f"{expected}->{predicted}"
            if pattern_key not in failure_patterns:
                failure_patterns[pattern_key] = []
            failure_patterns[pattern_key].append(item)

        # Suggest patterns for most common failure modes
        pattern_suggestions = []

        # GERD misclassified as Anxiety/Panic - add postprandial/antacid patterns
        if "GERD/Esophagitis->Anxiety/Panic" in failure_patterns:
            pattern_suggestions.append({
                "type": "nlp_pattern",
                "target": "GERD/Esophagitis",
                "pattern": r"(?:responds to|improves with|relieved by)\\s+(?:antacids?|ppi|proton pump)",
                "reason": "GERD cases missing antacid response detection",
                "test_case": "chest pain responds to antacids"
            })

        # Pericarditis misclassified - add positional patterns
        if "Pericarditis/Myopericarditis->Anxiety/Panic" in failure_patterns:
            pattern_suggestions.append({
                "type": "nlp_pattern",
                "target": "Pericarditis/Myopericarditis",
                "pattern": r"(?:better|improved|relieved)\\s+(?:when\\s+)?(?:leaning|sitting)\\s+forward",
                "reason": "Pericarditis cases missing positional relief detection",
                "test_case": "pain relieved when leaning forward"
            })

        return pattern_suggestions[:2]  # Max 2 patterns per iteration

    def apply_parameter_changes(self, suggestions: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Apply parameter tuning changes"""
        if not suggestions:
            return False, "No parameter suggestions"

        changes_made = []

        for suggestion in suggestions:
            param_type = suggestion["type"]
            new_value = suggestion["new"]

            if param_type == "bm25_alpha":
                # Update BM25 alpha parameter
                self.current_params["bm25_alpha"] = new_value
                changes_made.append(f"BM25 alpha: {suggestion['current']:.2f} -> {new_value:.2f}")

                # TODO: Apply to actual search system
                # from src.index.search import update_bm25_alpha
                # update_bm25_alpha(new_value)

            elif param_type == "faiss_nprobe":
                self.current_params["faiss_nprobe"] = new_value
                changes_made.append(f"FAISS nprobe: {suggestion['current']} -> {new_value}")

                # TODO: Apply to actual FAISS index
                # from src.index.search import update_faiss_nprobe
                # update_faiss_nprobe(new_value)

            elif param_type == "faiss_topk":
                self.current_params["faiss_topk"] = new_value
                changes_made.append(f"FAISS topK: {suggestion['current']} -> {new_value}")

                # TODO: Apply to actual search system
                # from src.index.search import update_faiss_topk
                # update_faiss_topk(new_value)

        if changes_made:
            return True, f"Parameter updates: {'; '.join(changes_made)}"
        else:
            return False, "No parameter changes applied"

    def apply_diagnosis_adjustments(self, suggestions: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Apply diagnosis prior/evidence adjustments"""
        if not suggestions:
            return False, "No diagnosis suggestions"

        from src.ddx.knowledge_base import DIAGNOSIS_PROFILES
        changes_made = []

        for suggestion in suggestions:
            if suggestion["type"] == "diagnosis_adjustment":
                dx = suggestion["diagnosis"]
                if dx in DIAGNOSIS_PROFILES:
                    profile = DIAGNOSIS_PROFILES[dx]

                    old_prior = profile.get("prevalence_prior", 0.05)
                    old_evidence = profile.get("evidence_weight", 0.5)

                    profile["prevalence_prior"] = suggestion["new_prior"]
                    profile["evidence_weight"] = suggestion["new_evidence"]

                    changes_made.append(
                        f"{dx}: prior {old_prior:.3f}->{suggestion['new_prior']:.3f}, "
                        f"evidence {old_evidence:.3f}->{suggestion['new_evidence']:.3f}"
                    )

        if changes_made:
            return True, f"Diagnosis adjustments: {'; '.join(changes_made)}"
        else:
            return False, "No diagnosis changes applied"

    def apply_parser_patterns(self, suggestions: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Apply new NLP parser patterns"""
        if not suggestions:
            return False, "No parser suggestions"

        # TODO: Implement actual pattern addition to NLP system
        # This would require modifying the parse_input.py patterns

        patterns_added = []
        for suggestion in suggestions:
            if suggestion["type"] == "nlp_pattern":
                pattern = suggestion["pattern"]
                target = suggestion["target"]
                patterns_added.append(f"{target}: {pattern}")

                # Add to current params tracking
                self.current_params["parser_patterns"].append({
                    "target": target,
                    "pattern": pattern,
                    "reason": suggestion["reason"]
                })

        if patterns_added:
            return True, f"Parser patterns added: {'; '.join(patterns_added)}"
        else:
            return False, "No parser patterns added"

    def check_rollback_condition(self, new_precision: float) -> bool:
        """Check if we should rollback due to ≥5pt precision drop"""
        if self.best_precision > 0:
            precision_drop = self.best_precision - new_precision
            return precision_drop >= 0.05  # 5 percentage points
        return False

    def create_changeset_report(self,
                               iteration: int,
                               changes_applied: List[str],
                               old_precision: float,
                               new_precision: float,
                               analysis: Dict[str, Any]) -> str:
        """Create detailed changeset report"""

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.history_dir / f"changeset_iter{iteration}_{timestamp}.md"

        report_content = f"""# Changeset Report - Iteration {iteration}

## Performance Metrics
- **Previous Precision**: {old_precision:.1%}
- **New Precision**: {new_precision:.1%}
- **Change**: {(new_precision - old_precision):+.1%}
- **Best Precision**: {self.best_precision:.1%}

## Changes Applied
"""

        for change in changes_applied:
            report_content += f"- {change}\n"

        report_content += f"""
## Failure Analysis
- **Total Failures**: {analysis.get('total_failures', 0)}
- **Retrieval Quality Issues**: {len(analysis.get('retrieval_quality_issues', []))}

### Failures by Diagnosis:
"""

        failures_by_dx = analysis.get('failures_by_dx', {})
        for dx, count in sorted(failures_by_dx.items(), key=lambda x: x[1], reverse=True):
            report_content += f"- **{dx}**: {count} failures\n"

        report_content += f"""
### Top Audit Themes:
"""

        # Analyze top failure patterns
        missing_discriminators = analysis.get('missing_discriminators', [])
        if missing_discriminators:
            # Count misclassification patterns
            misclass_patterns = {}
            for item in missing_discriminators:
                pattern = f"{item['expected']} -> {item['predicted']}"
                misclass_patterns[pattern] = misclass_patterns.get(pattern, 0) + 1

            for pattern, count in sorted(misclass_patterns.items(), key=lambda x: x[1], reverse=True)[:5]:
                report_content += f"- **{pattern}**: {count} cases\n"

        report_content += f"""
## System Parameters
- **BM25 Alpha**: {self.current_params['bm25_alpha']}
- **FAISS nprobe**: {self.current_params['faiss_nprobe']}
- **FAISS topK**: {self.current_params['faiss_topk']}
- **Parser Patterns Added**: {len(self.current_params['parser_patterns'])}

## Recommendation
"""

        if new_precision > old_precision:
            report_content += "✅ **PROMOTE TO PRODUCTION** - Performance improved\n"
        elif self.check_rollback_condition(new_precision):
            report_content += "❌ **ROLLBACK REQUIRED** - Performance degraded by ≥5 pts\n"
        else:
            report_content += "⚠️ **HOLD** - Monitor next iteration before promoting\n"

        # Write report
        with open(report_file, 'w') as f:
            f.write(report_content)

        return str(report_file)

    def tune_iteration(self,
                      evaluation_results: List[Dict],
                      current_precision: float) -> Tuple[bool, str, Optional[str]]:
        """
        Execute one constrained tuning iteration following the specified priority:
        1) Parameter tuning first
        2) Diagnosis adjustments if conditions met
        3) Parser patterns if needed
        4) Auto-rollback check
        """

        self.iteration += 1
        old_precision = self.best_precision

        # Analyze failure patterns
        analysis = self.analyze_failure_patterns(evaluation_results)

        # Get suggestions in priority order
        param_suggestions = self.suggest_parameter_tuning(analysis)
        diagnosis_suggestions = self.suggest_diagnosis_adjustments(analysis)
        parser_suggestions = self.suggest_parser_patterns(analysis)

        # Apply changes in priority order
        changes_applied = []

        # 1) Parameter tuning first (preferred)
        if param_suggestions:
            success, msg = self.apply_parameter_changes(param_suggestions)
            if success:
                changes_applied.append(f"Parameters: {msg}")

        # 2) Diagnosis adjustments (if conditions met)
        elif diagnosis_suggestions:
            success, msg = self.apply_diagnosis_adjustments(diagnosis_suggestions)
            if success:
                changes_applied.append(f"Diagnoses: {msg}")

        # 3) Parser patterns (fallback)
        elif parser_suggestions:
            success, msg = self.apply_parser_patterns(parser_suggestions)
            if success:
                changes_applied.append(f"Patterns: {msg}")

        # Check for rollback condition
        should_rollback = self.check_rollback_condition(current_precision)

        # Update best precision if improved
        if current_precision > self.best_precision:
            self.best_precision = current_precision

        # Create changeset report
        report_file = self.create_changeset_report(
            self.iteration, changes_applied, old_precision, current_precision, analysis
        )

        if should_rollback:
            return False, f"ROLLBACK: Precision dropped ≥5pts ({old_precision:.1%} -> {current_precision:.1%})", report_file
        elif changes_applied:
            return True, f"Applied: {'; '.join(changes_applied)}", report_file
        else:
            return False, "No applicable changes for current failure patterns", report_file


def get_constrained_tuner() -> ConstrainedAutoTuner:
    """Get the constrained auto-tuner instance"""
    return ConstrainedAutoTuner()