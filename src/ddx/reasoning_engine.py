#!/usr/bin/env python3
"""
Enhanced Reasoning Engine for DiagnoseME
Provides detailed step-by-step diagnostic reasoning for transparency and audit
"""

from typing import List, Dict, Any, Optional
import math

from src.data_models import (
    ParsedInput, DiagnosticReasoning, FeatureMatch, ScoringBreakdown,
    SystemReasoning, DiagnosisResult
)
from src.ddx.rank import DiagnosisScore


class DiagnosticReasoningEngine:
    """Generates detailed reasoning trails for diagnostic decisions"""

    def __init__(self):
        self.diagnosis_patterns = self._load_diagnosis_patterns()
        self.feature_weights = self._load_feature_weights()

    def _load_diagnosis_patterns(self) -> Dict[str, Dict[str, Any]]:
        """Load typical patterns for each diagnosis"""
        return {
            "Acute Coronary Syndrome / MI": {
                "typical_features": {
                    "pain_character": ["crushing", "pressure"],
                    "radiation": ["left_arm", "jaw"],
                    "associated": ["diaphoresis", "nausea"],
                    "risk_factors": ["diabetes", "hypertension", "smoking"],
                    "tests": {"ecg": ["ST elevation", "T wave inversion"], "troponin": "elevated"}
                },
                "red_flags": ["ST elevation", "elevated troponin", "hemodynamic instability"],
                "common_mimics": ["Anxiety/Panic", "GERD/Esophagitis", "Costochondritis/MSK chest wall pain"]
            },
            "Aortic Dissection": {
                "typical_features": {
                    "pain_character": ["tearing", "sharp"],
                    "radiation": ["back", "interscapular"],
                    "onset": ["sudden"],
                    "imaging": ["mediastinal widening", "intimal flap"]
                },
                "red_flags": ["sudden tearing pain", "pulse differential", "mediastinal widening"],
                "common_mimics": ["Acute Coronary Syndrome / MI", "Anxiety/Panic"]
            },
            "Pulmonary Embolism": {
                "typical_features": {
                    "pain_character": ["pleuritic", "sharp"],
                    "associated": ["dyspnea"],
                    "risk_factors": ["recent_surgery", "immobilization", "cancer"],
                    "tests": {"d_dimer": "elevated", "imaging": "filling defects"}
                },
                "red_flags": ["hemodynamic instability", "massive PE", "right heart strain"],
                "common_mimics": ["Pneumonia", "Anxiety/Panic"]
            },
            "GERD/Esophagitis": {
                "typical_features": {
                    "pain_character": ["burning"],
                    "triggers": ["meals", "lying down"],
                    "relief": ["antacids", "sitting up"]
                },
                "red_flags": [],
                "common_mimics": ["Acute Coronary Syndrome / MI", "Anxiety/Panic"]
            },
            "Anxiety/Panic": {
                "typical_features": {
                    "associated": ["palpitations", "diaphoresis"],
                    "triggers": ["stress", "situational"],
                    "demographics": ["young", "female"]
                },
                "red_flags": [],
                "common_mimics": ["Acute Coronary Syndrome / MI", "Pulmonary Embolism"]
            }
        }

    def _load_feature_weights(self) -> Dict[str, float]:
        """Load feature importance weights for scoring"""
        return {
            "pain_character_crushing": 2.5,
            "pain_character_tearing": 3.0,
            "pain_character_pleuritic": 2.0,
            "radiation_left_arm": 2.2,
            "radiation_back": 2.0,
            "associated_diaphoresis": 2.0,
            "associated_dyspnea": 1.8,
            "st_elevation": 4.0,
            "troponin_elevated": 3.5,
            "sudden_onset": 2.5,
            "risk_factor_diabetes": 1.8,
            "risk_factor_smoking": 2.0
        }

    def generate_diagnostic_reasoning(
        self,
        dx: str,
        score: DiagnosisScore,
        parsed: ParsedInput,
        all_scores: List[DiagnosisScore]
    ) -> DiagnosticReasoning:
        """Generate detailed step-by-step reasoning for a diagnosis"""

        # Step 1: Pattern Recognition
        step1 = self._analyze_pattern_recognition(dx, parsed)

        # Step 2: Feature Analysis
        step2 = self._analyze_feature_matches(dx, parsed)

        # Step 3: Scoring Breakdown
        step3 = self._analyze_scoring_breakdown(dx, score, parsed)

        # Step 4: Differential Ranking
        step4 = self._analyze_differential_ranking(dx, score, all_scores)

        # Step 5: Uncertainty Analysis
        step5 = self._analyze_uncertainty(dx, score, parsed)

        # Key Decision Points
        decision_points = self._identify_key_decision_points(dx, parsed, score)

        # Potential Biases
        biases = self._identify_potential_biases(dx, parsed)

        # Recommended Next Steps
        next_steps = self._recommend_next_steps(dx, parsed, score)

        return DiagnosticReasoning(
            step1_pattern_recognition=step1,
            step2_feature_analysis=step2,
            step3_scoring_breakdown=step3,
            step4_differential_ranking=step4,
            step5_uncertainty_analysis=step5,
            key_decision_points=decision_points,
            potential_biases=biases,
            recommended_next_steps=next_steps
        )

    def _analyze_pattern_recognition(self, dx: str, parsed: ParsedInput) -> str:
        """Analyze how the system recognized this diagnostic pattern"""
        if dx not in self.diagnosis_patterns:
            return f"Pattern recognition for {dx}: Limited specific patterns available."

        pattern = self.diagnosis_patterns[dx]
        recognized_elements = []

        # Analyze pain characteristics
        if parsed.pain.character:
            typical_chars = pattern["typical_features"].get("pain_character", [])
            matching_chars = set(parsed.pain.character) & set(typical_chars)
            if matching_chars:
                recognized_elements.append(f"Pain character matches typical pattern: {list(matching_chars)}")

        # Analyze radiation
        if parsed.pain.radiation:
            typical_rad = pattern["typical_features"].get("radiation", [])
            matching_rad = set(parsed.pain.radiation) & set(typical_rad)
            if matching_rad:
                recognized_elements.append(f"Pain radiation supports diagnosis: {list(matching_rad)}")

        # Analyze onset
        if parsed.pain.onset:
            typical_onset = pattern["typical_features"].get("onset", [])
            if parsed.pain.onset in typical_onset:
                recognized_elements.append(f"Onset pattern matches: {parsed.pain.onset}")

        if not recognized_elements:
            return f"Pattern recognition for {dx}: No classic patterns strongly identified. Decision based on differential scoring."

        return f"Pattern recognition for {dx}: " + "; ".join(recognized_elements)

    def _analyze_feature_matches(self, dx: str, parsed: ParsedInput) -> List[FeatureMatch]:
        """Analyze individual feature matches for this diagnosis"""
        matches = []

        if dx not in self.diagnosis_patterns:
            return [FeatureMatch(
                feature="Pattern Data",
                reasoning="Limited pattern data available for detailed feature analysis",
                match_strength=0.5
            )]

        pattern = self.diagnosis_patterns[dx]["typical_features"]

        # Analyze pain character
        if "pain_character" in pattern:
            expected_chars = pattern["pain_character"]
            patient_chars = parsed.pain.character or []

            for expected in expected_chars:
                match_strength = 1.0 if expected in patient_chars else 0.0
                matches.append(FeatureMatch(
                    feature=f"Pain character: {expected}",
                    patient_value=str(patient_chars) if patient_chars else "Not specified",
                    expected_for_dx=expected,
                    match_strength=match_strength,
                    reasoning=f"{'Present' if match_strength > 0 else 'Absent'} - {expected} pain is {'typical' if match_strength > 0 else 'expected but not reported'} for {dx}"
                ))

        # Analyze radiation
        if "radiation" in pattern:
            expected_rad = pattern["radiation"]
            patient_rad = parsed.pain.radiation or []

            for expected in expected_rad:
                match_strength = 1.0 if expected in patient_rad else 0.0
                matches.append(FeatureMatch(
                    feature=f"Pain radiation: {expected}",
                    patient_value=str(patient_rad) if patient_rad else "Not specified",
                    expected_for_dx=expected,
                    match_strength=match_strength,
                    reasoning=f"{'Present' if match_strength > 0 else 'Absent'} - radiation to {expected} is {'supportive' if match_strength > 0 else 'expected but missing'} for {dx}"
                ))

        # Analyze associated symptoms
        if "associated" in pattern:
            expected_assoc = pattern["associated"]
            for expected in expected_assoc:
                patient_has = False
                if expected == "diaphoresis":
                    patient_has = parsed.associated.diaphoresis or False
                elif expected == "dyspnea":
                    patient_has = parsed.associated.dyspnea or False
                elif expected in ["nausea", "vomiting"]:
                    patient_has = expected in (parsed.associated.gi or [])

                match_strength = 1.0 if patient_has else 0.0
                matches.append(FeatureMatch(
                    feature=f"Associated symptom: {expected}",
                    patient_value="Present" if patient_has else "Absent",
                    expected_for_dx="Present",
                    match_strength=match_strength,
                    reasoning=f"{'Supports' if patient_has else 'Does not support'} {dx} - {expected} is {'reported' if patient_has else 'not reported'}"
                ))

        return matches

    def _analyze_scoring_breakdown(self, dx: str, score: DiagnosisScore, parsed: ParsedInput) -> ScoringBreakdown:
        """Provide detailed breakdown of probability calculation"""

        # Extract components from score if available
        components = getattr(score, 'components', {})

        base_prevalence = components.get('prevalence', 0.1)
        symptom_score = components.get('symptom_match', 0.0)
        risk_factor_score = components.get('risk_factors', 0.0)
        test_alignment = components.get('test_alignment', 0.0)
        red_flag_bonus = components.get('red_flag_bonus', 0.0)

        # Calculate final scores
        final_raw = getattr(score, 'raw_score', score.probability)
        calibrated_prob = score.probability

        confidence_adjustments = []
        if calibrated_prob != final_raw:
            confidence_adjustments.append(f"Calibration adjusted raw score from {final_raw:.3f} to {calibrated_prob:.3f}")

        return ScoringBreakdown(
            base_prevalence=base_prevalence,
            symptom_score=symptom_score,
            risk_factor_score=risk_factor_score,
            test_alignment_score=test_alignment,
            red_flag_bonus=red_flag_bonus,
            final_raw_score=final_raw,
            calibrated_probability=calibrated_prob,
            confidence_adjustments=confidence_adjustments
        )

    def _analyze_differential_ranking(self, dx: str, score: DiagnosisScore, all_scores: List[DiagnosisScore]) -> str:
        """Analyze how this diagnosis ranks against alternatives"""
        rank = next((i for i, s in enumerate(all_scores) if s.dx == dx), -1) + 1

        if rank == 1:
            if len(all_scores) > 1:
                margin = score.probability - all_scores[1].probability
                return f"Ranked #1 with {score.probability:.1%} confidence, {margin:.1%} margin over next diagnosis ({all_scores[1].dx})"
            else:
                return f"Ranked #1 with {score.probability:.1%} confidence (only diagnosis considered)"
        else:
            top_dx = all_scores[0].dx
            deficit = all_scores[0].probability - score.probability
            return f"Ranked #{rank} with {score.probability:.1%} confidence, {deficit:.1%} behind top diagnosis ({top_dx})"

    def _analyze_uncertainty(self, dx: str, score: DiagnosisScore, parsed: ParsedInput) -> str:
        """Analyze sources of uncertainty in the diagnosis"""
        uncertainty_sources = []

        # Check for missing key features
        if dx in self.diagnosis_patterns:
            pattern = self.diagnosis_patterns[dx]["typical_features"]

            if "pain_character" in pattern and not parsed.pain.character:
                uncertainty_sources.append("Pain character not specified")

            if "tests" in pattern:
                if "ecg" in pattern["tests"] and not parsed.tests.ecg:
                    uncertainty_sources.append("ECG findings not provided")
                if "troponin" in pattern["tests"] and not parsed.tests.labs.troponin:
                    uncertainty_sources.append("Troponin level not available")

        # Check probability confidence
        if score.probability < 0.7:
            uncertainty_sources.append(f"Moderate confidence ({score.probability:.1%}) suggests diagnostic uncertainty")

        if not uncertainty_sources:
            return f"Confidence in {dx} is relatively high with available information"

        return f"Uncertainty in {dx} due to: " + "; ".join(uncertainty_sources)

    def _identify_key_decision_points(self, dx: str, parsed: ParsedInput, score: DiagnosisScore) -> List[str]:
        """Identify critical decision points that influenced the diagnosis"""
        decision_points = []

        # High-impact features
        if parsed.pain.character and "crushing" in parsed.pain.character:
            decision_points.append("Crushing chest pain strongly suggests cardiac etiology")

        if parsed.tests.ecg and "ST elevation" in parsed.tests.ecg.lower():
            decision_points.append("ST elevation on ECG is diagnostic for STEMI")

        if parsed.tests.labs.troponin:
            decision_points.append(f"Troponin level ({parsed.tests.labs.troponin}) influences cardiac diagnosis likelihood")

        if parsed.pain.onset == "sudden":
            decision_points.append("Sudden onset narrows differential to acute conditions")

        # Red flag considerations
        if dx in ["Acute Coronary Syndrome / MI", "Aortic Dissection", "Pulmonary Embolism"]:
            decision_points.append(f"Life-threatening nature of {dx} lowers threshold for consideration")

        return decision_points

    def _identify_potential_biases(self, dx: str, parsed: ParsedInput) -> List[str]:
        """Identify potential cognitive biases that might affect diagnosis"""
        biases = []

        # Anchoring bias
        if parsed.pain.character and len(parsed.pain.character) == 1:
            biases.append(f"Anchoring bias: Heavy weight on single pain descriptor ({parsed.pain.character[0]})")

        # Availability bias
        if dx in ["Acute Coronary Syndrome / MI"]:
            biases.append("Availability bias: MI commonly considered due to high-stakes nature")

        # Age/sex bias
        if parsed.demographics.age and parsed.demographics.age < 35:
            biases.append("Age bias: Young age may reduce consideration of cardiac causes")

        if parsed.demographics.sex == "female":
            biases.append("Sex bias: Atypical presentations more common in women")

        return biases

    def _recommend_next_steps(self, dx: str, parsed: ParsedInput, score: DiagnosisScore) -> List[str]:
        """Recommend next steps for improving diagnostic accuracy"""
        recommendations = []

        # Missing key information
        if not parsed.tests.ecg:
            recommendations.append("Obtain 12-lead ECG for cardiac evaluation")

        if not parsed.tests.labs.troponin and dx == "Acute Coronary Syndrome / MI":
            recommendations.append("Check troponin levels for myocardial injury")

        if not parsed.vitals.heart_rate:
            recommendations.append("Obtain complete vital signs")

        # Specific recommendations by diagnosis
        if dx == "Pulmonary Embolism" and not parsed.tests.labs.d_dimer:
            recommendations.append("Consider D-dimer and CT-PA for PE evaluation")

        if dx == "Aortic Dissection" and not any("CT" in img.modality for img in parsed.tests.imaging):
            recommendations.append("Consider CT angiography for aortic dissection")

        # Confidence-based recommendations
        if score.probability < 0.6:
            recommendations.append("Consider additional history and targeted questioning")

        return recommendations

    def generate_system_reasoning(
        self,
        parsed: ParsedInput,
        all_scores: List[DiagnosisScore],
        search_stats: Dict[str, Any] = None
    ) -> SystemReasoning:
        """Generate system-level reasoning about the overall diagnostic process"""

        # Parsing summary
        parsing_summary = self._summarize_parsing(parsed)

        # Search strategy
        search_strategy = self._describe_search_strategy(search_stats or {})

        # Ranking methodology
        ranking_methodology = self._describe_ranking_methodology()

        # Confidence calculation
        confidence_calculation = self._describe_confidence_calculation(all_scores)

        # Red flag triggers
        red_flag_triggers = self._identify_red_flag_triggers(parsed)

        # Limitations
        limitations = self._identify_system_limitations(parsed)

        # Alternative approaches
        alternatives = self._suggest_alternative_approaches(parsed, all_scores)

        # Data quality assessment
        data_quality = self._assess_data_quality(parsed)

        return SystemReasoning(
            parsing_summary=parsing_summary,
            search_strategy=search_strategy,
            ranking_methodology=ranking_methodology,
            confidence_calculation=confidence_calculation,
            red_flag_triggers=red_flag_triggers,
            limitation_notes=limitations,
            data_quality_assessment=data_quality,
            alternative_approaches=alternatives
        )

    def _summarize_parsing(self, parsed: ParsedInput) -> str:
        """Summarize what was extracted from the input"""
        elements = []

        if parsed.demographics.age:
            elements.append(f"age {parsed.demographics.age}")
        if parsed.demographics.sex:
            elements.append(f"sex {parsed.demographics.sex}")
        if parsed.pain.character:
            elements.append(f"pain character: {', '.join(parsed.pain.character)}")
        if parsed.recognized_features:
            elements.append(f"{len(parsed.recognized_features)} clinical features")

        return f"Successfully parsed: {'; '.join(elements)}"

    def _describe_search_strategy(self, search_stats: Dict[str, Any]) -> str:
        """Describe the literature search strategy used"""
        retrieved = search_stats.get('documents_retrieved', 'unknown')
        method = search_stats.get('method', 'hybrid semantic + keyword search')

        return f"Used {method} to retrieve {retrieved} relevant medical literature documents"

    def _describe_ranking_methodology(self) -> str:
        """Describe how diagnoses were ranked"""
        return "Composite scoring: symptom matching + risk factors + test alignment + prevalence priors + red-flag overlays, calibrated to probabilities"

    def _describe_confidence_calculation(self, all_scores: List[DiagnosisScore]) -> str:
        """Describe confidence calculation methodology"""
        if len(all_scores) < 2:
            return "Single diagnosis considered - confidence based on absolute probability"

        top2_delta = all_scores[0].probability - all_scores[1].probability
        return f"Confidence based on top diagnosis probability ({all_scores[0].probability:.1%}) and margin over second choice ({top2_delta:.1%})"

    def _identify_red_flag_triggers(self, parsed: ParsedInput) -> List[str]:
        """Identify what triggered red flag warnings"""
        triggers = []

        if parsed.tests.ecg and "ST elevation" in parsed.tests.ecg.lower():
            triggers.append("ST elevation on ECG")

        if parsed.tests.labs.troponin:
            triggers.append(f"Troponin level: {parsed.tests.labs.troponin}")

        if parsed.pain.onset == "sudden":
            triggers.append("Sudden onset chest pain")

        return triggers

    def _identify_system_limitations(self, parsed: ParsedInput) -> List[str]:
        """Identify limitations of the current analysis"""
        limitations = []

        limitations.append("Analysis based on text parsing - may miss nuanced clinical context")

        if not parsed.tests.ecg:
            limitations.append("No ECG data available for analysis")

        if not parsed.vitals.heart_rate:
            limitations.append("Vital signs not provided")

        limitations.append("Recommendations are for educational purposes only")

        return limitations

    def _suggest_alternative_approaches(self, parsed: ParsedInput, all_scores: List[DiagnosisScore]) -> List[str]:
        """Suggest alternative diagnostic approaches"""
        alternatives = []

        if len(all_scores) > 1 and all_scores[0].probability - all_scores[1].probability < 0.2:
            alternatives.append("Consider systematic review of top 2-3 diagnoses due to close probabilities")

        alternatives.append("Clinical decision rules (HEART score, Wells score) may provide additional structure")
        alternatives.append("Point-of-care ultrasound could provide rapid additional data")

        return alternatives

    def _assess_data_quality(self, parsed: ParsedInput) -> str:
        """Assess the quality and completeness of input data"""
        completeness_score = 0
        total_possible = 5

        if parsed.demographics.age:
            completeness_score += 1
        if parsed.pain.character:
            completeness_score += 1
        if parsed.tests.ecg:
            completeness_score += 1
        if parsed.tests.labs.troponin:
            completeness_score += 1
        if parsed.vitals.heart_rate:
            completeness_score += 1

        percentage = (completeness_score / total_possible) * 100
        return f"Data completeness: {percentage:.0f}% ({completeness_score}/{total_possible} key elements present)"