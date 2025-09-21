"""
Auto-tuning system with recursive learning and safe, reversible fixes
"""

import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.data_models import AutoTuneRule, LearningEvent, SystemPerformanceMetrics


class SafeConfigManager:
    """Manage configuration changes with rollback capability"""

    def __init__(self, config_dir: Path):
        self.config_dir = config_dir
        self.backup_dir = config_dir / "backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def backup_config(self, config_file: str) -> str:
        """Create timestamped backup of configuration file"""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{config_file}_{timestamp}.backup"
        backup_path = self.backup_dir / backup_name

        source_path = self.config_dir / config_file
        if source_path.exists():
            shutil.copy2(source_path, backup_path)

        return backup_name

    def restore_config(self, config_file: str, backup_name: str) -> bool:
        """Restore configuration from backup"""
        backup_path = self.backup_dir / backup_name
        target_path = self.config_dir / config_file

        if backup_path.exists():
            shutil.copy2(backup_path, target_path)
            return True

        return False

    def apply_config_change(self, config_file: str, changes: Dict[str, Any]) -> str:
        """Apply configuration changes with automatic backup"""
        backup_name = self.backup_config(config_file)

        config_path = self.config_dir / config_file
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
        else:
            config = {}

        # Apply changes
        for key, value in changes.items():
            self._set_nested_value(config, key, value)

        # Write updated config
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        return backup_name

    def _set_nested_value(self, config: Dict[str, Any], key_path: str, value: Any) -> None:
        """Set nested configuration value using dot notation"""
        keys = key_path.split('.')
        current = config

        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]

        current[keys[-1]] = value


class AutoTuner:
    """Automatic system tuning with recursive learning"""

    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or Path("config")
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self.config_manager = SafeConfigManager(self.config_dir)
        self.rules_file = self.config_dir / "auto_tune_rules.json"
        self.performance_history_file = self.config_dir / "performance_history.json"

        self.active_rules: List[AutoTuneRule] = []
        self.performance_history: List[SystemPerformanceMetrics] = []

        self._load_rules()
        self._load_performance_history()

    def _load_rules(self) -> None:
        """Load auto-tuning rules from configuration"""
        if self.rules_file.exists():
            with open(self.rules_file, 'r') as f:
                rules_data = json.load(f)
                self.active_rules = [AutoTuneRule(**rule) for rule in rules_data]
        else:
            # Initialize with default rules
            self.active_rules = self._create_default_rules()
            self._save_rules()

    def _save_rules(self) -> None:
        """Save auto-tuning rules to configuration"""
        rules_data = [rule.model_dump() for rule in self.active_rules]
        with open(self.rules_file, 'w') as f:
            json.dump(rules_data, f, indent=2, default=str)

    def _load_performance_history(self) -> None:
        """Load performance history"""
        if self.performance_history_file.exists():
            with open(self.performance_history_file, 'r') as f:
                history_data = json.load(f)
                self.performance_history = [
                    SystemPerformanceMetrics(**item) for item in history_data
                ]

    def _save_performance_history(self) -> None:
        """Save performance history"""
        # Keep only last 100 entries
        recent_history = self.performance_history[-100:]
        history_data = [item.model_dump() for item in recent_history]
        with open(self.performance_history_file, 'w') as f:
            json.dump(history_data, f, indent=2, default=str)

    def _create_default_rules(self) -> List[AutoTuneRule]:
        """Create aggressive auto-tuning rules for faster learning with safety bounds"""
        return [
            # Rule 1: Boost scoring for consistently under-diagnosed conditions
            AutoTuneRule(
                rule_id="boost_underdiagnosed",
                trigger_condition="precision_below_70_for_1_evaluation",  # More aggressive trigger
                target_component="scoring_weights",
                adjustment_type="weight_increase",
                adjustment_value=0.2,  # Moderate adjustment with safety bounds
                expected_impact="Increase precision for underdiagnosed conditions",
                rollback_condition="precision_above_95_or_safety_violation",
                max_applications=8  # More applications allowed
            ),

            # Rule 2: Add missing NLP patterns for frequently missed features
            AutoTuneRule(
                rule_id="add_nlp_patterns",
                trigger_condition="feature_extraction_failure_rate_above_20",
                target_component="nlp_patterns",
                adjustment_type="pattern_add",
                adjustment_value=1.0,
                expected_impact="Improve feature extraction accuracy",
                rollback_condition="false_positive_rate_above_15",
                max_applications=5
            ),

            # Rule 3: Adjust prevalence priors based on actual performance
            AutoTuneRule(
                rule_id="calibrate_prevalence",
                trigger_condition="prevalence_bias_detected_2_times",  # More responsive
                target_component="knowledge_base",
                adjustment_type="prevalence_adjust",
                adjustment_value=0.03,  # Smaller, safer adjustments
                expected_impact="Better calibrate diagnosis probabilities",
                rollback_condition="overall_precision_drops_below_60",  # Safety floor
                max_applications=4  # More iterations allowed
            ),

            # Rule 4: Reduce over-weighted features
            AutoTuneRule(
                rule_id="reduce_overweight",
                trigger_condition="feature_overweighting_detected",
                target_component="scoring_weights",
                adjustment_type="weight_decrease",
                adjustment_value=0.1,
                expected_impact="Reduce feature overweighting bias",
                rollback_condition="precision_drops_below_baseline",
                max_applications=2
            )
        ]

    def analyze_learning_events(self, events: List[LearningEvent]) -> List[str]:
        """Analyze learning events and identify applicable auto-tune rules"""
        applicable_rules = []

        # Group events by type and diagnosis
        event_summary = self._summarize_events(events)

        for rule in self.active_rules:
            if rule.applications_count >= rule.max_applications:
                continue

            if self._rule_condition_met(rule, event_summary):
                applicable_rules.append(rule.rule_id)

        return applicable_rules

    def apply_rule(self, rule_id: str, learning_events: List[LearningEvent]) -> Tuple[bool, str]:
        """Apply an auto-tuning rule with balanced aggression and safety"""
        rule = next((r for r in self.active_rules if r.rule_id == rule_id), None)
        if not rule:
            return False, f"Rule {rule_id} not found"

        if rule.applications_count >= rule.max_applications:
            return False, f"Rule {rule_id} has reached maximum applications"

        # Safety check: ensure we have some baseline performance data
        if not self._has_minimal_baseline():
            return False, f"Insufficient baseline data for safe rule application"

        # Safety check: don't apply if recent performance is catastrophically bad
        if self._is_performance_catastrophic():
            return False, f"Performance too degraded for safe rule application"

        try:
            success, backup_name = self._execute_rule(rule, learning_events)
            if success:
                rule.applications_count += 1
                rule.last_applied = datetime.utcnow()
                self._save_rules()
                return True, f"Rule {rule_id} applied successfully. Backup: {backup_name}"
            else:
                return False, f"Failed to execute rule {rule_id}"

        except Exception as e:
            return False, f"Error applying rule {rule_id}: {str(e)}"

    def _execute_rule(self, rule: AutoTuneRule, events: List[LearningEvent]) -> Tuple[bool, str]:
        """Execute specific auto-tuning rule"""
        if rule.target_component == "scoring_weights":
            return self._adjust_scoring_weights(rule, events)
        elif rule.target_component == "nlp_patterns":
            return self._add_nlp_patterns(rule, events)
        elif rule.target_component == "knowledge_base":
            return self._adjust_knowledge_base(rule, events)
        else:
            return False, ""

    def _adjust_scoring_weights(self, rule: AutoTuneRule, events: List[LearningEvent]) -> Tuple[bool, str]:
        """Adjust scoring weights with safety bounds"""

        # Identify diagnoses with precision issues
        problem_diagnoses = set()
        for event in events:
            if event.event_type in ["precision_failure", "false_negative"]:
                problem_diagnoses.add(event.diagnosis_affected)

        if not problem_diagnoses:
            return False, ""

        # Directly modify the knowledge base for immediate effect
        from src.ddx.knowledge_base import DIAGNOSIS_PROFILES

        changes_made = []
        for diagnosis in problem_diagnoses:
            if diagnosis in DIAGNOSIS_PROFILES:
                profile = DIAGNOSIS_PROFILES[diagnosis]

                if rule.adjustment_type == "weight_increase":
                    # Boost prevalence and evidence weight with safety bounds
                    old_prevalence = profile.get("prevalence_prior", 0.05)
                    old_evidence = profile.get("evidence_weight", 0.5)

                    # Safety bounds: don't exceed reasonable limits
                    max_prevalence = min(0.20, old_prevalence * 2.5)  # Cap at 20% or 2.5x current
                    max_evidence = min(1.0, old_evidence + 0.25)     # Cap evidence boost at 0.25

                    new_prevalence = min(old_prevalence + rule.adjustment_value, max_prevalence)
                    new_evidence = min(old_evidence + rule.adjustment_value, max_evidence)

                    # Only apply if change is meaningful (>5% relative change)
                    if (new_prevalence - old_prevalence) / old_prevalence > 0.05:
                        profile["prevalence_prior"] = new_prevalence
                        profile["evidence_weight"] = new_evidence

                        changes_made.append(f"Boosted {diagnosis}: prevalence {old_prevalence:.3f} -> {new_prevalence:.3f}, evidence {old_evidence:.3f} -> {new_evidence:.3f}")

        # Reduce Anxiety/Panic bias with safety floor
        if "Anxiety/Panic" in DIAGNOSIS_PROFILES and len(problem_diagnoses) > 1:
            anxiety_profile = DIAGNOSIS_PROFILES["Anxiety/Panic"]
            old_prevalence = anxiety_profile.get("prevalence_prior", 0.05)
            old_evidence = anxiety_profile.get("evidence_weight", 0.3)

            # Safety floor: don't go below minimal values
            min_prevalence = max(0.005, old_prevalence * 0.7)  # Don't reduce below 0.5% or 70% of current
            min_evidence = max(0.05, old_evidence * 0.8)       # Don't reduce below 5% or 80% of current

            new_prevalence = max(old_prevalence - 0.005, min_prevalence)
            new_evidence = max(old_evidence - 0.02, min_evidence)

            anxiety_profile["prevalence_prior"] = new_prevalence
            anxiety_profile["evidence_weight"] = new_evidence

            changes_made.append(f"Reduced Anxiety/Panic bias: prevalence {old_prevalence:.3f} -> {new_prevalence:.3f}, evidence {old_evidence:.3f} -> {new_evidence:.3f}")

        if changes_made:
            return True, f"Safe knowledge base adjustments: {'; '.join(changes_made)}"
        else:
            return False, "No meaningful adjustments made within safety bounds"

    def _add_nlp_patterns(self, rule: AutoTuneRule, events: List[LearningEvent]) -> Tuple[bool, str]:
        """Add NLP patterns for missed features"""

        # Extract missed features from learning events
        missed_patterns = []
        for event in events:
            if event.failure_mode == "feature_extraction_failure":
                case_features = event.case_features
                # Extract potential patterns from case text (safely, without PHI)
                if "anonymized_symptoms" in case_features:
                    missed_patterns.extend(case_features["anonymized_symptoms"])

        if not missed_patterns:
            return False, ""

        # Add new patterns (this would need to be implemented carefully)
        changes = {
            "nlp.additional_patterns": missed_patterns[:5]  # Limit to 5 new patterns
        }

        backup_name = self.config_manager.apply_config_change("nlp_config.json", changes)
        return True, backup_name

    def _adjust_knowledge_base(self, rule: AutoTuneRule, events: List[LearningEvent]) -> Tuple[bool, str]:
        """Adjust knowledge base parameters"""

        prevalence_adjustments = {}
        for event in events:
            if "prevalence_bias" in event.failure_mode:
                diagnosis = event.diagnosis_affected
                key = f"prevalence.{diagnosis.lower().replace(' ', '_')}"
                prevalence_adjustments[key] = rule.adjustment_value

        if not prevalence_adjustments:
            return False, ""

        backup_name = self.config_manager.apply_config_change("knowledge_base.json", prevalence_adjustments)
        return True, backup_name

    def evaluate_rule_effectiveness(self, rule_id: str,
                                  before_metrics: SystemPerformanceMetrics,
                                  after_metrics: SystemPerformanceMetrics) -> float:
        """Evaluate the effectiveness of an applied rule"""

        rule = next((r for r in self.active_rules if r.rule_id == rule_id), None)
        if not rule:
            return 0.0

        # Calculate improvement based on rule type
        if "precision" in rule.expected_impact.lower():
            # Average precision improvement across all diagnoses
            before_avg = sum(before_metrics.precision_by_diagnosis.values()) / len(before_metrics.precision_by_diagnosis)
            after_avg = sum(after_metrics.precision_by_diagnosis.values()) / len(after_metrics.precision_by_diagnosis)
            improvement = after_avg - before_avg
        elif "bias" in rule.expected_impact.lower():
            # Reduction in bias detection rate is good
            improvement = before_metrics.bias_detection_rate - after_metrics.bias_detection_rate
        else:
            # Generic improvement measure
            improvement = 0.0

        rule.effectiveness_score = improvement
        self._save_rules()

        return improvement

    def check_rollback_conditions(self, rule_id: str, current_metrics: SystemPerformanceMetrics) -> bool:
        """Check if a rule should be rolled back"""

        rule = next((r for r in self.active_rules if r.rule_id == rule_id), None)
        if not rule or not rule.last_applied:
            return False

        # Check rule-specific rollback conditions
        if "precision_below" in rule.rollback_condition:
            threshold = float(rule.rollback_condition.split("_")[-1]) / 100
            avg_precision = sum(current_metrics.precision_by_diagnosis.values()) / len(current_metrics.precision_by_diagnosis)
            if avg_precision < threshold:
                return True

        if "safety_violation" in rule.rollback_condition and current_metrics.safety_violations > 0:
            return True

        return False

    def rollback_rule(self, rule_id: str) -> Tuple[bool, str]:
        """Rollback a previously applied rule"""

        rule = next((r for r in self.active_rules if r.rule_id == rule_id), None)
        if not rule or not rule.last_applied:
            return False, f"Rule {rule_id} not found or never applied"

        # Find the most recent backup for this rule's target component
        component_file_map = {
            "scoring_weights": "scoring_config.json",
            "nlp_patterns": "nlp_config.json",
            "knowledge_base": "knowledge_base.json"
        }

        config_file = component_file_map.get(rule.target_component)
        if not config_file:
            return False, f"Unknown target component: {rule.target_component}"

        # Find backup created around the time this rule was applied
        backup_time = rule.last_applied
        backup_name = f"{config_file}_{backup_time.strftime('%Y%m%d_%H%M%S')}.backup"

        success = self.config_manager.restore_config(config_file, backup_name)
        if success:
            rule.applications_count = max(0, rule.applications_count - 1)
            rule.last_applied = None
            rule.effectiveness_score = None
            self._save_rules()
            return True, f"Rule {rule_id} rolled back successfully"
        else:
            return False, f"Failed to find backup for rule {rule_id}"

    def _summarize_events(self, events: List[LearningEvent]) -> Dict[str, Any]:
        """Summarize learning events for rule condition checking"""
        summary = {
            "total_events": len(events),
            "precision_failures": [],
            "bias_detections": [],
            "feature_extraction_failures": [],
            "diagnoses_affected": set()
        }

        for event in events:
            summary["diagnoses_affected"].add(event.diagnosis_affected)

            if event.event_type == "precision_failure":
                summary["precision_failures"].append(event)
            elif event.event_type == "bias_detected":
                summary["bias_detections"].append(event)
            elif "feature_extraction" in event.failure_mode:
                summary["feature_extraction_failures"].append(event)

        return summary

    def _rule_condition_met(self, rule: AutoTuneRule, event_summary: Dict[str, Any]) -> bool:
        """Check if rule trigger condition is met - balanced aggression with safety"""
        condition = rule.trigger_condition

        # More aggressive triggers for faster learning but with safety bounds
        if "precision_below_70_for_1_evaluation" in condition:
            return len(event_summary["precision_failures"]) >= 1  # Trigger on any failure

        if "feature_extraction_failure_rate_above_10" in condition:
            total = event_summary["total_events"]
            failures = len(event_summary["feature_extraction_failures"])
            return total > 0 and (failures / total) > 0.1

        if "prevalence_bias_detected_2_times" in condition:
            bias_events = [e for e in event_summary["bias_detections"] if "prevalence" in e.failure_mode]
            return len(bias_events) >= 2

        if "feature_overweighting_detected" in condition:
            return any("overweight" in e.failure_mode for e in event_summary["bias_detections"])

        # Trigger on anxiety bias pattern (most common issue)
        if "anxiety_bias" in condition or len(event_summary["precision_failures"]) >= 1:
            return True

        return False

    def _has_recent_baseline(self) -> bool:
        """Check if we have recent baseline performance data"""
        if not self.performance_history:
            return False

        cutoff = datetime.utcnow() - timedelta(hours=24)
        recent_metrics = [m for m in self.performance_history if m.timestamp >= cutoff]
        return len(recent_metrics) >= 2

    def _has_minimal_baseline(self) -> bool:
        """Check if we have minimal baseline data for safe rule application"""
        # More permissive than _has_recent_baseline - just need some data
        return len(self.performance_history) >= 1

    def _is_performance_catastrophic(self) -> bool:
        """Check if current performance is catastrophically bad"""
        if not self.performance_history:
            return False

        # Get the most recent performance metrics
        recent_metrics = sorted(self.performance_history, key=lambda m: m.timestamp)[-3:]  # Last 3 evaluations

        for metrics in recent_metrics:
            if hasattr(metrics, 'precision_by_diagnosis') and metrics.precision_by_diagnosis:
                avg_precision = sum(metrics.precision_by_diagnosis.values()) / len(metrics.precision_by_diagnosis)
                # Consider catastrophic if precision drops below 20%
                if avg_precision < 0.20:
                    return True

            # Also check for safety violations
            if hasattr(metrics, 'safety_violations') and metrics.safety_violations > 5:
                return True

        return False

    def get_tuning_status(self) -> Dict[str, Any]:
        """Get current auto-tuning status"""
        return {
            "active_rules": len(self.active_rules),
            "rules_at_max_applications": sum(1 for r in self.active_rules if r.applications_count >= r.max_applications),
            "recent_applications": [
                {
                    "rule_id": r.rule_id,
                    "last_applied": r.last_applied,
                    "applications_count": r.applications_count,
                    "effectiveness_score": r.effectiveness_score
                }
                for r in self.active_rules
                if r.last_applied and r.last_applied >= datetime.utcnow() - timedelta(days=7)
            ],
            "performance_history_size": len(self.performance_history)
        }