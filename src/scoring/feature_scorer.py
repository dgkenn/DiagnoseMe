#!/usr/bin/env python3
"""
Feature-based confidence scorer for CP-2
Replaces generic "Pattern aligns" with specific confidence based on clinical features
"""

import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from src.data_models import ParsedInput
from src.ddx.knowledge_base import DIAGNOSIS_PROFILES, RED_FLAG_DIAGNOSES
from src.index.search import RetrievedDocument


@dataclass
class FeatureMatch:
    """Detailed feature matching for confidence scoring"""
    feature_type: str  # "symptom", "risk_factor", "test_positive", "test_negative"
    feature_name: str
    expected: bool
    found: bool
    weight: float
    contribution: float


@dataclass
class ConfidenceScore:
    """Detailed confidence breakdown"""
    overall_confidence: float
    feature_matches: List[FeatureMatch]
    evidence_quality: float
    red_flag_boost: float
    reasoning: List[str]
    uncertainty_factors: List[str]


class FeatureBasedScorer:
    """
    Feature-based confidence scorer that provides detailed reasoning
    instead of generic "Pattern aligns" responses
    """

    def __init__(self):
        self.symptom_weights = {
            "critical": 0.25,    # crushing pain, tearing pain, sudden onset
            "major": 0.15,       # radiation patterns, diaphoresis, dyspnea
            "moderate": 0.10,    # positional changes, exertional
            "minor": 0.05        # associated symptoms
        }

        self.risk_factor_weights = {
            "high": 0.20,        # known CAD, recent surgery, cancer
            "moderate": 0.10,    # hypertension, diabetes, smoking
            "low": 0.05          # family history, age factors
        }

        self.test_weights = {
            "definitive": 0.30,  # STEMI, dissection on imaging, PE on CTPA
            "strong": 0.20,      # elevated troponin, D-dimer positive
            "moderate": 0.15,    # ECG changes, BNP elevated
            "supportive": 0.10   # CRP elevated, WBC elevated
        }

    def calculate_confidence(self,
                           diagnosis: str,
                           parsed: ParsedInput,
                           documents: List[RetrievedDocument]) -> ConfidenceScore:
        """
        Calculate detailed confidence score for a diagnosis based on clinical features
        """

        if diagnosis not in DIAGNOSIS_PROFILES:
            return self._create_fallback_confidence(diagnosis)

        profile = DIAGNOSIS_PROFILES[diagnosis]
        feature_matches = []
        reasoning = []
        uncertainty_factors = []

        # Extract patient signature
        patient_signature = self._extract_patient_signature(parsed)

        # Score symptom matches
        symptom_score, symptom_matches = self._score_symptoms(
            profile, patient_signature, diagnosis
        )
        feature_matches.extend(symptom_matches)

        # Score risk factor matches
        risk_score, risk_matches = self._score_risk_factors(
            profile, patient_signature, diagnosis
        )
        feature_matches.extend(risk_matches)

        # Score test/lab matches
        test_score, test_matches = self._score_tests(
            profile, patient_signature, diagnosis
        )
        feature_matches.extend(test_matches)

        # Calculate evidence quality from documents
        evidence_quality = self._calculate_evidence_quality(documents)

        # Apply red-flag boost for life-threatening conditions
        red_flag_boost = 0.0
        if diagnosis in RED_FLAG_DIAGNOSES:
            red_flag_boost = 0.1 * max(symptom_score, test_score)  # Boost based on strongest evidence

        # Combine scores with weights
        base_score = (
            0.4 * symptom_score +
            0.3 * test_score +
            0.2 * risk_score +
            0.1 * evidence_quality
        )

        overall_confidence = min(0.95, base_score + red_flag_boost)

        # Generate reasoning
        reasoning = self._generate_reasoning(feature_matches, diagnosis, overall_confidence)
        uncertainty_factors = self._identify_uncertainty_factors(feature_matches, diagnosis)

        return ConfidenceScore(
            overall_confidence=overall_confidence,
            feature_matches=feature_matches,
            evidence_quality=evidence_quality,
            red_flag_boost=red_flag_boost,
            reasoning=reasoning,
            uncertainty_factors=uncertainty_factors
        )

    def _extract_patient_signature(self, parsed: ParsedInput) -> Dict[str, set]:
        """Extract patient clinical signature for matching"""
        signature = {
            "symptoms": set(),
            "risk_factors": set(),
            "tests_positive": set(),
            "tests_negative": set()
        }

        # Pain characteristics
        if parsed.pain:
            signature["symptoms"].update(parsed.pain.character or [])
            if parsed.pain.onset:
                signature["symptoms"].add(parsed.pain.onset)
            signature["symptoms"].update(parsed.pain.radiation or [])
            if parsed.pain.exertional:
                signature["symptoms"].add("exertional")
            if parsed.pain.positional:
                signature["symptoms"].add(parsed.pain.positional)
            if parsed.pain.reproducible:
                signature["symptoms"].add("reproducible")

        # Associated symptoms
        if parsed.associated:
            for attr, value in parsed.associated.model_dump().items():
                if value and attr != "gi":
                    signature["symptoms"].add(attr)
                elif attr == "gi" and value:
                    signature["symptoms"].update(value)

        # Risk factors
        if parsed.risk_factors:
            for attr, value in parsed.risk_factors.model_dump().items():
                if value:
                    signature["risk_factors"].add(attr)

        # Tests and labs
        if parsed.tests:
            if parsed.tests.labs:
                labs = parsed.tests.labs.model_dump()
                for lab, result in labs.items():
                    if result and result not in {"normal", "negative"}:
                        signature["tests_positive"].add(f"{lab}_positive")
                    elif result in {"normal", "negative"}:
                        signature["tests_negative"].add(f"{lab}_positive")

            # ECG findings
            if parsed.tests.ecg:
                ecg_text = parsed.tests.ecg.lower()
                if "st elevation" in ecg_text or "stemi" in ecg_text:
                    signature["tests_positive"].add("ecg_ste")
                if "st depression" in ecg_text:
                    signature["tests_positive"].add("ecg_std")
                if "t" in ecg_text and "inversion" in ecg_text:
                    signature["tests_positive"].add("ecg_twi")

            # Imaging findings
            if parsed.tests.imaging:
                for finding in parsed.tests.imaging:
                    if finding.impression:
                        # Convert impression to standardized test codes
                        impression = finding.impression.lower().replace(" ", "_")
                        signature["tests_positive"].add(f"imaging_{impression}")

        return signature

    def _score_symptoms(self, profile: Dict, signature: Dict, diagnosis: str) -> Tuple[float, List[FeatureMatch]]:
        """Score symptom matches with detailed breakdown"""
        expected_symptoms = set(profile.get("symptoms", set()))
        patient_symptoms = signature["symptoms"]

        matches = []
        total_weight = 0
        matched_weight = 0

        for symptom in expected_symptoms:
            # Determine symptom importance
            weight = self._get_symptom_weight(symptom, diagnosis)
            total_weight += weight

            found = symptom in patient_symptoms
            if found:
                matched_weight += weight

            matches.append(FeatureMatch(
                feature_type="symptom",
                feature_name=symptom,
                expected=True,
                found=found,
                weight=weight,
                contribution=weight if found else 0
            ))

        # Check for contradictory symptoms (penalty)
        contradiction_penalty = 0
        for symptom in patient_symptoms:
            if symptom not in expected_symptoms and symptom in {"reproducible", "relief_with_nitro"}:
                contradiction_penalty += 0.05

        score = max(0, (matched_weight / max(total_weight, 0.1)) - contradiction_penalty)
        return score, matches

    def _score_risk_factors(self, profile: Dict, signature: Dict, diagnosis: str) -> Tuple[float, List[FeatureMatch]]:
        """Score risk factor matches"""
        expected_risks = set(profile.get("risk_factors", set()))
        patient_risks = signature["risk_factors"]

        matches = []
        total_weight = 0
        matched_weight = 0

        for risk in expected_risks:
            weight = self._get_risk_factor_weight(risk, diagnosis)
            total_weight += weight

            found = risk in patient_risks
            if found:
                matched_weight += weight

            matches.append(FeatureMatch(
                feature_type="risk_factor",
                feature_name=risk,
                expected=True,
                found=found,
                weight=weight,
                contribution=weight if found else 0
            ))

        score = matched_weight / max(total_weight, 0.1) if total_weight > 0 else 0.5
        return score, matches

    def _score_tests(self, profile: Dict, signature: Dict, diagnosis: str) -> Tuple[float, List[FeatureMatch]]:
        """Score test/lab matches including positive and negative findings"""
        expected_positive = set(profile.get("tests_positive", set()))
        expected_negative = set(profile.get("tests_negative", set()))
        patient_positive = signature["tests_positive"]
        patient_negative = signature["tests_negative"]

        matches = []
        total_weight = 0
        matched_weight = 0

        # Score expected positive tests
        for test in expected_positive:
            weight = self._get_test_weight(test, diagnosis)
            total_weight += weight

            found = test in patient_positive
            if found:
                matched_weight += weight

            matches.append(FeatureMatch(
                feature_type="test_positive",
                feature_name=test,
                expected=True,
                found=found,
                weight=weight,
                contribution=weight if found else 0
            ))

        # Score expected negative tests (important for ruling in)
        for test in expected_negative:
            weight = self._get_test_weight(test, diagnosis) * 0.5  # Negative findings worth less
            total_weight += weight

            found = test in patient_negative or test not in patient_positive
            if found:
                matched_weight += weight

            matches.append(FeatureMatch(
                feature_type="test_negative",
                feature_name=test,
                expected=False,
                found=found,
                weight=weight,
                contribution=weight if found else 0
            ))

        score = matched_weight / max(total_weight, 0.1) if total_weight > 0 else 0.3
        return score, matches

    def _get_symptom_weight(self, symptom: str, diagnosis: str) -> float:
        """Get weight for specific symptom based on its discriminative value"""

        # Critical discriminating symptoms
        critical_symptoms = {
            "crushing": ["Acute Coronary Syndrome / MI"],
            "tearing": ["Aortic Dissection"],
            "sudden": ["Aortic Dissection", "Pulmonary Embolism", "Tension Pneumothorax"],
            "pleuritic": ["Pulmonary Embolism", "Pericarditis/Myopericarditis", "Tension Pneumothorax"],
            "reproducible": ["Costochondritis/MSK chest wall pain"],
            "worse_supine": ["Pericarditis/Myopericarditis"],
            "better_forward": ["Pericarditis/Myopericarditis"]
        }

        if symptom in critical_symptoms and diagnosis in critical_symptoms[symptom]:
            return self.symptom_weights["critical"]

        # Major symptoms
        major_symptoms = ["radiation_arm", "radiation_jaw", "radiation_back", "diaphoresis", "dyspnea"]
        if symptom in major_symptoms:
            return self.symptom_weights["major"]

        # Moderate symptoms
        moderate_symptoms = ["exertional", "pressure", "sharp", "burning"]
        if symptom in moderate_symptoms:
            return self.symptom_weights["moderate"]

        return self.symptom_weights["minor"]

    def _get_risk_factor_weight(self, risk: str, diagnosis: str) -> float:
        """Get weight for risk factor based on its importance for the diagnosis"""

        high_risk = {
            "cad_history": ["Acute Coronary Syndrome / MI", "Unstable Angina"],
            "recent_surgery": ["Pulmonary Embolism"],
            "cancer": ["Pulmonary Embolism"],
            "connective_tissue": ["Aortic Dissection"]
        }

        if risk in high_risk and diagnosis in high_risk.get(risk, []):
            return self.risk_factor_weights["high"]

        moderate_risk = ["hypertension", "diabetes", "smoking", "hyperlipidemia"]
        if risk in moderate_risk:
            return self.risk_factor_weights["moderate"]

        return self.risk_factor_weights["low"]

    def _get_test_weight(self, test: str, diagnosis: str) -> float:
        """Get weight for test based on its diagnostic value"""

        definitive_tests = {
            "ecg_ste": ["Acute Coronary Syndrome / MI"],
            "imaging_intimal_flap": ["Aortic Dissection"],
            "imaging_ctpa_pe": ["Pulmonary Embolism"],
            "imaging_pneumothorax": ["Tension Pneumothorax"]
        }

        if test in definitive_tests and diagnosis in definitive_tests.get(test, []):
            return self.test_weights["definitive"]

        strong_tests = ["troponin_positive", "d_dimer_positive", "ecg_std", "ecg_twi"]
        if test in strong_tests:
            return self.test_weights["strong"]

        moderate_tests = ["bnp_positive", "ecg_diffuse_ste", "ecg_pr_depression"]
        if test in moderate_tests:
            return self.test_weights["moderate"]

        return self.test_weights["supportive"]

    def _calculate_evidence_quality(self, documents: List[RetrievedDocument]) -> float:
        """Calculate evidence quality score from retrieved documents"""
        if not documents:
            return 0.3  # Low confidence without evidence

        # Weight by publication type
        type_weights = {
            "Guideline": 1.0,
            "Practice Guideline": 1.0,
            "Randomized Controlled Trial": 0.95,
            "Clinical Trial": 0.9,
            "Meta-Analysis": 0.85,
            "Review": 0.8,
            "Case Series": 0.5,
            "Case Report": 0.4
        }

        total_weight = 0
        for doc in documents:
            doc_weight = max([type_weights.get(pt, 0.6) for pt in doc.publication_types] or [0.6])
            total_weight += doc_weight

        return min(1.0, total_weight / len(documents))

    def _generate_reasoning(self, matches: List[FeatureMatch], diagnosis: str, confidence: float) -> List[str]:
        """Generate detailed reasoning based on feature matches"""
        reasoning = []

        # Group matches by type
        positive_symptoms = [m for m in matches if m.feature_type == "symptom" and m.found and m.expected]
        missing_symptoms = [m for m in matches if m.feature_type == "symptom" and not m.found and m.expected]
        positive_risks = [m for m in matches if m.feature_type == "risk_factor" and m.found]
        positive_tests = [m for m in matches if m.feature_type.startswith("test") and m.found and m.expected]

        # Strong positive evidence
        if positive_symptoms:
            strong_symptoms = [m.feature_name.replace("_", " ") for m in positive_symptoms if m.weight >= 0.15]
            if strong_symptoms:
                reasoning.append(f"Strong clinical features: {', '.join(strong_symptoms)}")

        # Supporting evidence
        if positive_risks:
            risk_names = [m.feature_name.replace("_", " ") for m in positive_risks]
            reasoning.append(f"Supporting risk factors: {', '.join(risk_names)}")

        if positive_tests:
            test_names = [m.feature_name.replace("_", " ").replace("positive", "abnormal") for m in positive_tests]
            reasoning.append(f"Diagnostic tests support: {', '.join(test_names)}")

        # Missing key features (why_not)
        if missing_symptoms:
            key_missing = [m.feature_name.replace("_", " ") for m in missing_symptoms if m.weight >= 0.15]
            if key_missing:
                reasoning.append(f"Missing key features: {', '.join(key_missing)}")

        if not reasoning:
            if confidence > 0.6:
                reasoning.append("Clinical pattern consistent with known presentations")
            else:
                reasoning.append("Limited supporting evidence for this diagnosis")

        return reasoning

    def _identify_uncertainty_factors(self, matches: List[FeatureMatch], diagnosis: str) -> List[str]:
        """Identify factors that increase diagnostic uncertainty"""
        uncertainty = []

        # Count missing critical features
        critical_missing = [m for m in matches
                          if m.feature_type == "symptom" and not m.found and m.weight >= 0.2]

        if len(critical_missing) >= 2:
            uncertainty.append("Multiple critical features absent")

        # Check for conflicting evidence
        conflicting_symptoms = [m for m in matches
                              if m.feature_type == "symptom" and m.found and not m.expected]

        if conflicting_symptoms:
            uncertainty.append("Conflicting clinical features present")

        # Red flag diagnoses should have strong evidence
        if diagnosis in RED_FLAG_DIAGNOSES:
            strong_evidence = any(m.weight >= 0.2 and m.found for m in matches)
            if not strong_evidence:
                uncertainty.append("High-risk diagnosis requires stronger evidence")

        return uncertainty

    def _create_fallback_confidence(self, diagnosis: str) -> ConfidenceScore:
        """Create fallback confidence for unknown diagnoses"""
        return ConfidenceScore(
            overall_confidence=0.3,
            feature_matches=[],
            evidence_quality=0.3,
            red_flag_boost=0.0,
            reasoning=["Diagnosis not in knowledge base - limited confidence"],
            uncertainty_factors=["Unknown diagnosis profile"]
        )


def get_feature_scorer() -> FeatureBasedScorer:
    """Get the feature-based scorer instance"""
    return FeatureBasedScorer()