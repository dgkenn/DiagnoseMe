"""
Bias detection system for identifying systematic diagnostic biases
"""

import statistics
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from src.data_models import BiasDetection, FeatureScore, ParsedInput


class BiasDetector:
    """Detect potential biases in diagnostic reasoning"""

    def __init__(self):
        self.prevalence_expectations = {
            "Acute Coronary Syndrome / MI": 0.24,
            "Anxiety/Panic": 0.05,
            "Pulmonary Embolism": 0.08,
            "Aortic Dissection": 0.05,
            "Pericarditis/Myopericarditis": 0.06,
            "GERD/Esophagitis": 0.08,
        }

        # Track patterns over time for bias detection
        self.diagnosis_history: List[Tuple[str, float]] = []  # (diagnosis, probability)
        self.feature_bias_tracking: Dict[str, List[float]] = defaultdict(list)

    def detect_biases(self, parsed_input: ParsedInput, feature_scores: List[FeatureScore],
                     top_diagnosis: str, top_probability: float) -> List[BiasDetection]:
        """Detect potential biases in the current diagnostic reasoning"""

        biases = []

        # Update tracking
        self.diagnosis_history.append((top_diagnosis, top_probability))
        for score in feature_scores:
            self.feature_bias_tracking[score.feature_name].append(score.contribution)

        # 1. Prevalence bias detection
        prevalence_bias = self._detect_prevalence_bias(top_diagnosis, top_probability)
        if prevalence_bias:
            biases.append(prevalence_bias)

        # 2. Anchoring bias detection
        anchoring_bias = self._detect_anchoring_bias(feature_scores)
        if anchoring_bias:
            biases.append(anchoring_bias)

        # 3. Availability bias detection
        availability_bias = self._detect_availability_bias(top_diagnosis)
        if availability_bias:
            biases.append(availability_bias)

        # 4. Feature overweighting bias
        overweight_bias = self._detect_feature_overweighting(feature_scores)
        if overweight_bias:
            biases.append(overweight_bias)

        # 5. Demographic bias detection
        demographic_bias = self._detect_demographic_bias(parsed_input, top_diagnosis)
        if demographic_bias:
            biases.append(demographic_bias)

        return biases

    def _detect_prevalence_bias(self, diagnosis: str, probability: float) -> Optional[BiasDetection]:
        """Detect if diagnosis probability significantly deviates from expected prevalence"""

        expected_prevalence = self.prevalence_expectations.get(diagnosis)
        if not expected_prevalence:
            return None

        # Check if probability is much higher than expected prevalence
        deviation_ratio = probability / expected_prevalence

        if deviation_ratio > 3.0:  # More than 3x expected prevalence
            return BiasDetection(
                bias_type="prevalence_bias",
                severity=min((deviation_ratio - 1.0) / 4.0, 1.0),
                description=f"Diagnosis '{diagnosis}' assigned probability {probability:.2f} "
                           f"vs expected prevalence {expected_prevalence:.2f} (ratio: {deviation_ratio:.1f}x)",
                affected_features=[diagnosis],
                mitigation_applied="prevalence_calibration_recommended"
            )

        return None

    def _detect_anchoring_bias(self, feature_scores: List[FeatureScore]) -> Optional[BiasDetection]:
        """Detect anchoring on first strong feature match"""

        if len(feature_scores) < 3:
            return None

        # Sort by contribution to see if first feature dominates
        sorted_scores = sorted(feature_scores, key=lambda x: x.contribution, reverse=True)

        top_contribution = sorted_scores[0].contribution
        second_contribution = sorted_scores[1].contribution if len(sorted_scores) > 1 else 0

        # If top feature contributes >70% of total score, potential anchoring
        total_contribution = sum(abs(score.contribution) for score in feature_scores)
        if total_contribution > 0 and (top_contribution / total_contribution) > 0.7:
            return BiasDetection(
                bias_type="anchoring",
                severity=(top_contribution / total_contribution - 0.5) / 0.5,
                description=f"Single feature '{sorted_scores[0].feature_name}' dominates scoring "
                           f"({top_contribution:.2f}/{total_contribution:.2f} = "
                           f"{100*top_contribution/total_contribution:.1f}%)",
                affected_features=[sorted_scores[0].feature_name]
            )

        return None

    def _detect_availability_bias(self, diagnosis: str) -> Optional[BiasDetection]:
        """Detect if certain diagnoses are being chosen too frequently (availability bias)"""

        if len(self.diagnosis_history) < 10:
            return None

        # Look at recent history
        recent_diagnoses = [dx for dx, _ in self.diagnosis_history[-20:]]
        diagnosis_counts = defaultdict(int)
        for dx in recent_diagnoses:
            diagnosis_counts[dx] += 1

        total_recent = len(recent_diagnoses)
        diagnosis_frequency = diagnosis_counts[diagnosis] / total_recent
        expected_frequency = self.prevalence_expectations.get(diagnosis, 0.1)

        # If diagnosis appears much more frequently than expected
        if diagnosis_frequency > expected_frequency * 2.5:
            return BiasDetection(
                bias_type="availability",
                severity=min((diagnosis_frequency / expected_frequency - 1.0) / 3.0, 1.0),
                description=f"Diagnosis '{diagnosis}' selected {diagnosis_frequency:.2f} "
                           f"of recent cases vs expected {expected_frequency:.2f} "
                           f"(ratio: {diagnosis_frequency/expected_frequency:.1f}x)",
                affected_features=[diagnosis]
            )

        return None

    def _detect_feature_overweighting(self, feature_scores: List[FeatureScore]) -> Optional[BiasDetection]:
        """Detect if certain features are consistently over-weighted"""

        problematic_features = []

        for score in feature_scores:
            feature_name = score.feature_name
            historical_contributions = self.feature_bias_tracking.get(feature_name, [])

            if len(historical_contributions) >= 5:
                # Check if this feature consistently contributes more than expected
                avg_contribution = statistics.mean(historical_contributions)
                current_contribution = score.contribution

                # If current contribution is much higher than historical average
                if current_contribution > avg_contribution * 2.0 and current_contribution > 0.3:
                    problematic_features.append(feature_name)

        if problematic_features:
            return BiasDetection(
                bias_type="feature_overweighting",
                severity=len(problematic_features) / len(feature_scores),
                description=f"Features {problematic_features} may be over-weighted in current scoring",
                affected_features=problematic_features
            )

        return None

    def _detect_demographic_bias(self, parsed_input: ParsedInput, diagnosis: str) -> Optional[BiasDetection]:
        """Detect potential demographic biases"""

        # Check for age/sex bias patterns
        age = parsed_input.demographics.age
        sex = parsed_input.demographics.sex

        bias_patterns = {
            "Anxiety/Panic": {
                "young_female_bias": lambda a, s: s == "female" and a and a < 40,
                "description": "Young female patients may be disproportionately diagnosed with anxiety"
            },
            "Acute Coronary Syndrome / MI": {
                "older_male_bias": lambda a, s: s == "male" and a and a > 50,
                "description": "May be over-diagnosing ACS in older males"
            }
        }

        pattern_info = bias_patterns.get(diagnosis)
        if not pattern_info:
            return None

        for bias_name, pattern_func in pattern_info.items():
            if bias_name == "description":
                continue

            if pattern_func(age, sex):
                return BiasDetection(
                    bias_type="demographic_bias",
                    severity=0.6,  # Moderate severity for demographic patterns
                    description=pattern_info["description"],
                    affected_features=["age", "sex", "diagnosis"]
                )

        return None

    def get_bias_summary(self) -> Dict[str, any]:
        """Get summary of detected bias patterns over time"""

        if len(self.diagnosis_history) < 5:
            return {"insufficient_data": True}

        # Diagnosis frequency analysis
        recent_diagnoses = [dx for dx, _ in self.diagnosis_history[-50:]]
        diagnosis_counts = defaultdict(int)
        for dx in recent_diagnoses:
            diagnosis_counts[dx] += 1

        frequency_analysis = {}
        for dx, count in diagnosis_counts.items():
            observed_freq = count / len(recent_diagnoses)
            expected_freq = self.prevalence_expectations.get(dx, 0.1)
            frequency_analysis[dx] = {
                "observed": observed_freq,
                "expected": expected_freq,
                "ratio": observed_freq / expected_freq if expected_freq > 0 else float('inf')
            }

        # Feature contribution analysis
        feature_analysis = {}
        for feature, contributions in self.feature_bias_tracking.items():
            if len(contributions) >= 3:
                feature_analysis[feature] = {
                    "avg_contribution": statistics.mean(contributions),
                    "max_contribution": max(contributions),
                    "variability": statistics.stdev(contributions) if len(contributions) > 1 else 0
                }

        return {
            "total_cases_analyzed": len(self.diagnosis_history),
            "diagnosis_frequency_analysis": frequency_analysis,
            "feature_contribution_analysis": feature_analysis,
            "potential_bias_flags": [
                dx for dx, info in frequency_analysis.items()
                if info["ratio"] > 2.0
            ]
        }