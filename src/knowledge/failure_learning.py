#!/usr/bin/env python3
"""
Failure Learning System for Enhanced Scoring
Automatically learns from test failures and suggests pattern improvements
"""

import json
import re
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class FailureCase:
    case_id: str
    text: str
    expected_diagnosis: str
    actual_diagnosis: str
    expected_score: float
    actual_score: float
    missing_patterns: List[str]
    failure_type: str


@dataclass
class PatternSuggestion:
    diagnosis: str
    pattern_type: str  # "strong_signals", "moderate_signals", "weak_signals"
    new_pattern: str
    rationale: str
    confidence: float
    evidence_tier: int  # 0=Safety, 1=PubMed, 2=Curated, 3=Learning
    evidence_weight: float  # Based on tier and source quality


class FailureLearningSystem:
    """Learns from diagnostic failures to improve pattern recognition"""

    def __init__(self):
        self.failure_history = []
        self.pattern_suggestions = []
        self.learned_patterns = defaultdict(list)

        # Evidence hierarchy weights per policy
        self.evidence_weights = {
            0: 1.0,    # Tier 0: Safety overlay (monotonic)
            1: 1.0,    # Tier 1: PubMed/PMC evidence
            2: 0.7,    # Tier 2: Curated profiles (teaching repo)
            3: 0.5     # Tier 3: Learning patterns (caps apply)
        }

        # Safety diagnoses that must maintain floor scores
        self.safety_diagnoses = {
            "acute coronary syndrome", "mi", "myocardial infarction",
            "aortic dissection", "pulmonary embolism", "pneumothorax",
            "cardiac tamponade", "boerhaave syndrome"
        }

    def analyze_failure(self, case: FailureCase) -> List[PatternSuggestion]:
        """Analyze a failure case and suggest pattern improvements"""

        suggestions = []
        text_lower = case.text.lower()

        # Extract key phrases that might indicate the expected diagnosis
        key_phrases = self._extract_key_phrases(text_lower, case.expected_diagnosis)

        for phrase in key_phrases:
            if self._is_diagnostic_phrase(phrase, case.expected_diagnosis):
                evidence_tier = self._determine_evidence_tier(phrase, case.expected_diagnosis)
                evidence_weight = self._calculate_evidence_weight(phrase, case.expected_diagnosis, evidence_tier)

                suggestion = PatternSuggestion(
                    diagnosis=case.expected_diagnosis,
                    pattern_type=self._determine_pattern_strength(phrase, case.expected_diagnosis),
                    new_pattern=self._convert_to_regex(phrase),
                    rationale=f"Extracted from failed case: {case.case_id}",
                    confidence=self._calculate_confidence(phrase, case.expected_diagnosis),
                    evidence_tier=evidence_tier,
                    evidence_weight=evidence_weight
                )
                suggestions.append(suggestion)

        return suggestions

    def _extract_key_phrases(self, text: str, expected_diagnosis: str) -> List[str]:
        """Extract potentially diagnostic phrases from failed case text"""

        # Medical phrase patterns
        medical_patterns = [
            r'\b(\w+)\s+(pain|chest|discomfort)\b',
            r'\b(after|following|during)\s+(\w+)\b',
            r'\b(\w+)\s+(relief|response|improvement)\b',
            r'\b(worse|better)\s+(with|when|after)\s+(\w+(?:\s+\w+)?)\b',
            r'\b(tender|tenderness)\s+(\w+(?:\s+\w+)?)\b',
            r'\b(\w+)\s+(history|risk|factor)\b',
            r'\b(normal|abnormal|elevated|positive|negative)\s+(\w+)\b'
        ]

        phrases = []
        for pattern in medical_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                phrases.append(match.group())

        # Add context-specific phrases based on expected diagnosis
        diagnosis_contexts = {
            "stimulant_ischemia": [r'(\d+)\s+hours?\s+after\s+(cocaine|amphetamine)'],
            "costochondritis": [r'(young\s+athlete|reproducible|workout|tenderness)'],
            "gerd": [r'(antacid|burning|spicy\s+meal|lying\s+down)'],
            "anxiety": [r'(panic|fear\s+of\s+dying|normal\s+ecg|reassurance)']
        }

        for diagnosis, patterns in diagnosis_contexts.items():
            if diagnosis in expected_diagnosis.lower():
                for pattern in patterns:
                    matches = re.finditer(pattern, text, re.IGNORECASE)
                    for match in matches:
                        phrases.append(match.group())

        return list(set(phrases))  # Remove duplicates

    def _is_diagnostic_phrase(self, phrase: str, expected_diagnosis: str) -> bool:
        """Determine if a phrase is likely diagnostic for the expected condition"""

        phrase_lower = phrase.lower()
        diagnosis_lower = expected_diagnosis.lower()

        # Diagnosis-specific diagnostic phrases
        diagnostic_indicators = {
            "stimulant": ["cocaine", "amphetamine", "hours after", "severe hypertension", "severe tachycardia"],
            "costochondritis": ["reproducible", "tender", "workout", "athlete", "chest wall", "no exertional"],
            "gerd": ["antacid", "burning", "spicy", "lying down", "meal", "heartburn"],
            "anxiety": ["panic", "fear", "normal ecg", "normal troponin", "reassurance"],
            "pericarditis": ["sitting forward", "worse supine", "friction rub", "viral illness"],
            "pneumonia": ["fever", "cough", "focal", "infiltrate", "crackles"]
        }

        for diagnosis_key, indicators in diagnostic_indicators.items():
            if diagnosis_key in diagnosis_lower:
                for indicator in indicators:
                    if indicator in phrase_lower:
                        return True

        return False

    def _determine_pattern_strength(self, phrase: str, expected_diagnosis: str) -> str:
        """Determine the appropriate strength category for a new pattern"""

        phrase_lower = phrase.lower()

        # Strong signal indicators
        strong_indicators = [
            "after cocaine", "after amphetamine", "antacid relief", "reproducible",
            "friction rub", "sitting forward", "fever", "normal ecg and troponin"
        ]

        for indicator in strong_indicators:
            if indicator in phrase_lower:
                return "strong_signals"

        # Moderate signal indicators
        moderate_indicators = [
            "workout", "athlete", "burning", "spicy meal", "viral illness", "young"
        ]

        for indicator in moderate_indicators:
            if indicator in phrase_lower:
                return "moderate_signals"

        return "weak_signals"

    def _convert_to_regex(self, phrase: str) -> str:
        """Convert a natural language phrase to a regex pattern"""

        # Basic phrase to regex conversion
        phrase_lower = phrase.lower().strip()

        # Replace common words with flexible patterns
        phrase_regex = phrase_lower
        phrase_regex = re.sub(r'\bafter\b', r'(after|following)', phrase_regex)
        phrase_regex = re.sub(r'\bworse\b', r'(worse|worsened|worsen)', phrase_regex)
        phrase_regex = re.sub(r'\bbetter\b', r'(better|improved|improve)', phrase_regex)
        phrase_regex = re.sub(r'\bpain\b', r'(pain|discomfort|ache)', phrase_regex)
        phrase_regex = re.sub(r'\bchest\b', r'chest', phrase_regex)

        # Add word boundaries and make spaces flexible
        phrase_regex = r'\b' + phrase_regex.replace(' ', r'\s+') + r'\b'

        return phrase_regex

    def _calculate_confidence(self, phrase: str, expected_diagnosis: str) -> float:
        """Calculate confidence score for a suggested pattern"""

        phrase_lower = phrase.lower()

        # High confidence for specific medical terms
        high_confidence_terms = [
            "antacid relief", "friction rub", "cocaine", "amphetamine",
            "reproducible", "troponin", "ecg"
        ]

        for term in high_confidence_terms:
            if term in phrase_lower:
                return 0.9

        # Medium confidence for clinical descriptors
        medium_confidence_terms = [
            "burning", "tender", "worse", "better", "after", "normal"
        ]

        for term in medium_confidence_terms:
            if term in phrase_lower:
                return 0.7

        return 0.5

    def _determine_evidence_tier(self, phrase: str, expected_diagnosis: str) -> int:
        """Classify evidence into tiers per policy hierarchy"""

        phrase_lower = phrase.lower()
        diagnosis_lower = expected_diagnosis.lower()

        # Tier 0: Safety overlay patterns (life-threatening diagnoses)
        if any(safety_dx in diagnosis_lower for safety_dx in self.safety_diagnoses):
            safety_patterns = [
                "crushing", "tearing", "ripping", "worse lying", "friction rub",
                "st elevation", "reciprocal changes", "troponin", "positive d-dimer",
                "decreased breath sounds", "hyperresonance"
            ]
            if any(pattern in phrase_lower for pattern in safety_patterns):
                return 0

        # Tier 1: PubMed/clinical evidence patterns
        clinical_evidence_patterns = [
            "after cocaine", "after amphetamine", "sitting forward", "worse supine",
            "exertional", "relieved by rest", "antacid relief", "reproducible tenderness",
            "fever", "productive cough", "focal infiltrate"
        ]
        if any(pattern in phrase_lower for pattern in clinical_evidence_patterns):
            return 1

        # Tier 2: Curated/profile patterns (discriminators)
        profile_patterns = [
            "young athlete", "tall thin", "viral prodrome", "emotional stress",
            "spicy meal", "lying down", "normal ecg", "normal troponin"
        ]
        if any(pattern in phrase_lower for pattern in profile_patterns):
            return 2

        # Tier 3: Learning patterns (everything else)
        return 3

    def _calculate_evidence_weight(self, phrase: str, expected_diagnosis: str, evidence_tier: int) -> float:
        """Calculate evidence weight based on tier and phrase specificity"""

        base_weight = self.evidence_weights[evidence_tier]

        # Safety diagnoses get additional protection
        diagnosis_lower = expected_diagnosis.lower()
        if any(safety_dx in diagnosis_lower for safety_dx in self.safety_diagnoses):
            if evidence_tier == 0:
                return base_weight  # Never decrease safety patterns
            else:
                return min(base_weight, 0.5)  # Cap non-safety evidence for safety Dx

        # Apply specificity modifier
        phrase_lower = phrase.lower()
        specificity_modifiers = {
            # High specificity terms get boosted
            "troponin": 1.2,
            "friction rub": 1.2,
            "st elevation": 1.2,
            "antacid relief": 1.2,
            "reproducible tenderness": 1.2,

            # Generic terms get reduced
            "pain": 0.8,
            "chest": 0.8,
            "discomfort": 0.8
        }

        modifier = 1.0
        for term, mod in specificity_modifiers.items():
            if term in phrase_lower:
                modifier *= mod

        # Apply bounds per policy
        final_weight = base_weight * modifier

        # Tier 3 (learning) patterns have caps
        if evidence_tier == 3:
            final_weight = min(final_weight, 0.08)  # +0.08 absolute cap per policy

        return max(0.1, min(1.5, final_weight))  # Policy bounds [0.1, 1.5]

    def learn_from_test_results(self, test_results: Dict[str, Any]) -> List[PatternSuggestion]:
        """Learn from comprehensive test results and suggest improvements"""

        all_suggestions = []

        # Analyze failed test cases
        for test_id, result in test_results.get("direct_tests", {}).items():
            if not result.get("passed", True):
                failure_case = FailureCase(
                    case_id=test_id,
                    text="",  # Would need to be passed from test
                    expected_diagnosis=result.get("expected", ""),
                    actual_diagnosis=result.get("actual_top", ""),
                    expected_score=0.0,
                    actual_score=result.get("actual_score", 0.0),
                    missing_patterns=[],
                    failure_type="wrong_diagnosis"
                )

                suggestions = self.analyze_failure(failure_case)
                all_suggestions.extend(suggestions)

        return all_suggestions

    def generate_pattern_improvements(self, suggestions: List[PatternSuggestion]) -> Dict[str, List[Dict]]:
        """Generate code improvements based on pattern suggestions"""

        improvements = defaultdict(list)

        for suggestion in suggestions:
            improvement = {
                "pattern": suggestion.new_pattern,
                "id": f"learned_{suggestion.diagnosis.lower().replace(' ', '_')}_{len(improvements[suggestion.diagnosis])}",
                "rationale": suggestion.rationale,
                "confidence": suggestion.confidence,
                "evidence_tier": suggestion.evidence_tier,
                "evidence_weight": suggestion.evidence_weight
            }

            improvements[suggestion.diagnosis].append(improvement)

        return dict(improvements)

    def save_learning_results(self, suggestions: List[PatternSuggestion], filename: str = "learning_results.json"):
        """Save learning results for review and implementation"""

        learning_data = {
            "timestamp": "2025-09-18T00:00:00Z",
            "suggestions_count": len(suggestions),
            "suggestions": [
                {
                    "diagnosis": s.diagnosis,
                    "pattern_type": s.pattern_type,
                    "new_pattern": s.new_pattern,
                    "rationale": s.rationale,
                    "confidence": s.confidence,
                    "evidence_tier": s.evidence_tier,
                    "evidence_weight": s.evidence_weight
                }
                for s in suggestions
            ],
            "pattern_improvements": self.generate_pattern_improvements(suggestions)
        }

        with open(filename, 'w') as f:
            json.dump(learning_data, f, indent=2)

        return learning_data


# Global learning system instance
FAILURE_LEARNING_SYSTEM = FailureLearningSystem()