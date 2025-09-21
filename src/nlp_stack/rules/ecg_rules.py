#!/usr/bin/env python3
"""
ECG Pattern Recognition Rules for Clinical NLP
Implements high-precision deterministic patterns for ECG findings
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

class ECGLead(Enum):
    """Standard 12-lead ECG lead names"""
    I = "I"
    II = "II"
    III = "III"
    AVR = "aVR"
    AVL = "aVL"
    AVF = "aVF"
    V1 = "V1"
    V2 = "V2"
    V3 = "V3"
    V4 = "V4"
    V5 = "V5"
    V6 = "V6"

@dataclass
class ECGFinding:
    """Structured ECG finding with confidence and metadata"""
    feature_id: str
    text_span: str
    start_char: int
    end_char: int
    confidence: float
    leads: List[ECGLead]
    reciprocal_leads: Optional[List[ECGLead]] = None
    measurement: Optional[Dict] = None

class ECGPatternMatcher:
    """High-precision ECG pattern recognition engine"""

    def __init__(self):
        self.patterns = self._load_patterns()
        self.lead_groups = {
            "anterior": [ECGLead.V1, ECGLead.V2, ECGLead.V3, ECGLead.V4, ECGLead.V5, ECGLead.V6],
            "inferior": [ECGLead.II, ECGLead.III, ECGLead.AVF],
            "lateral": [ECGLead.I, ECGLead.AVL, ECGLead.V5, ECGLead.V6],
            "septal": [ECGLead.V1, ECGLead.V2],
            "posterior": [ECGLead.V7, ECGLead.V8, ECGLead.V9]  # if mentioned
        }

    def _load_patterns(self) -> Dict:
        """Load ECG pattern definitions"""
        return {
            "stemi_anterior": {
                "pattern": r"(?i)\bST\s+(?:segment\s+)?elevation\b.*\b(?:V[1-6]|anterior|front)\b",
                "reciprocal_pattern": r"(?i)\b(?:reciprocal|ST\s+depression)\b.*\b(?:II|III|aVF|inferior)\b",
                "leads": ["V1", "V2", "V3", "V4", "V5", "V6"],
                "reciprocal_leads": ["II", "III", "aVF"],
                "feature_id": "acs.ecg.ST_elevation_anterior",
                "confidence": 0.95
            },
            "stemi_inferior": {
                "pattern": r"(?i)\bST\s+(?:segment\s+)?elevation\b.*\b(?:II|III|aVF|inferior)\b",
                "reciprocal_pattern": r"(?i)\b(?:reciprocal|ST\s+depression)\b.*\b(?:I|aVL|V[1-6]|anterior|lateral)\b",
                "leads": ["II", "III", "aVF"],
                "reciprocal_leads": ["I", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"],
                "feature_id": "acs.ecg.ST_elevation_inferior",
                "confidence": 0.95
            },
            "stemi_lateral": {
                "pattern": r"(?i)\bST\s+(?:segment\s+)?elevation\b.*\b(?:I|aVL|V[5-6]|lateral)\b",
                "reciprocal_pattern": r"(?i)\b(?:reciprocal|ST\s+depression)\b.*\b(?:II|III|aVF|inferior)\b",
                "leads": ["I", "aVL", "V5", "V6"],
                "reciprocal_leads": ["II", "III", "aVF"],
                "feature_id": "acs.ecg.ST_elevation_lateral",
                "confidence": 0.95
            },
            "st_depression": {
                "pattern": r"(?i)\bST\s+(?:segment\s+)?depression\b",
                "leads": [],  # Can be any leads
                "feature_id": "acs.ecg.ST_depression",
                "confidence": 0.90
            },
            "t_wave_inversion": {
                "pattern": r"(?i)\bT\s+wave\s+inversion\b|\binverted\s+T\s+waves?\b",
                "leads": [],
                "feature_id": "acs.ecg.T_wave_inversion",
                "confidence": 0.85
            },
            "new_lbbb": {
                "pattern": r"(?i)\b(?:new|acute)\s+(?:left\s+bundle\s+branch\s+block|LBBB)\b",
                "leads": [],
                "feature_id": "acs.ecg.new_LBBB",
                "confidence": 0.92
            },
            "hyperacute_t_waves": {
                "pattern": r"(?i)\bhyperacute\s+T\s+waves?\b|\btall\s+peaked\s+T\s+waves?\b",
                "leads": [],
                "feature_id": "acs.ecg.hyperacute_T_waves",
                "confidence": 0.88
            },
            "q_waves": {
                "pattern": r"(?i)\b(?:pathological?\s+)?Q\s+waves?\b|\bQ\s+wave\s+(?:formation|development)\b",
                "leads": [],
                "feature_id": "acs.ecg.pathological_Q_waves",
                "confidence": 0.87
            }
        }

    def extract_leads(self, text: str) -> List[ECGLead]:
        """Extract ECG lead names from text"""
        leads = []

        # Pattern for individual leads
        lead_patterns = {
            r"\bI\b(?!\s*(?:II|V))": ECGLead.I,
            r"\bII\b": ECGLead.II,
            r"\bIII\b": ECGLead.III,
            r"\baVR\b": ECGLead.AVR,
            r"\baVL\b": ECGLead.AVL,
            r"\baVF\b": ECGLead.AVF,
            r"\bV1\b": ECGLead.V1,
            r"\bV2\b": ECGLead.V2,
            r"\bV3\b": ECGLead.V3,
            r"\bV4\b": ECGLead.V4,
            r"\bV5\b": ECGLead.V5,
            r"\bV6\b": ECGLead.V6
        }

        for pattern, lead in lead_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                leads.append(lead)

        # Pattern for lead ranges (e.g., "V1-V6", "II, III, aVF")
        v_range_match = re.search(r"\bV([1-6])-V([1-6])\b", text, re.IGNORECASE)
        if v_range_match:
            start_num = int(v_range_match.group(1))
            end_num = int(v_range_match.group(2))
            for i in range(start_num, end_num + 1):
                lead = ECGLead(f"V{i}")
                if lead not in leads:
                    leads.append(lead)

        return leads

    def find_ecg_patterns(self, text: str) -> List[ECGFinding]:
        """Find all ECG patterns in text"""
        findings = []

        for pattern_name, pattern_def in self.patterns.items():
            matches = list(re.finditer(pattern_def["pattern"], text))

            for match in matches:
                # Check for negation
                if self._is_negated(text, match.start(), match.end()):
                    continue

                # Extract leads from the matched text and surrounding context
                context_start = max(0, match.start() - 50)
                context_end = min(len(text), match.end() + 50)
                context = text[context_start:context_end]

                leads = self.extract_leads(context)
                if not leads and "leads" in pattern_def:
                    # Use default leads if none found in context
                    leads = [ECGLead(lead) for lead in pattern_def["leads"]]

                # Check for reciprocal changes if this is a STEMI pattern
                reciprocal_leads = None
                confidence = pattern_def["confidence"]

                if "reciprocal_pattern" in pattern_def:
                    reciprocal_match = re.search(pattern_def["reciprocal_pattern"], text, re.IGNORECASE)
                    if reciprocal_match:
                        reciprocal_leads = [ECGLead(lead) for lead in pattern_def["reciprocal_leads"]]
                        confidence = min(0.98, confidence + 0.05)  # Boost confidence for reciprocal changes
                        # Create additional finding for reciprocal changes
                        findings.append(ECGFinding(
                            feature_id="acs.ecg.ST_elevation_with_reciprocal",
                            text_span=f"{match.group()} with {reciprocal_match.group()}",
                            start_char=match.start(),
                            end_char=reciprocal_match.end(),
                            confidence=0.98,
                            leads=leads,
                            reciprocal_leads=reciprocal_leads
                        ))

                finding = ECGFinding(
                    feature_id=pattern_def["feature_id"],
                    text_span=match.group(),
                    start_char=match.start(),
                    end_char=match.end(),
                    confidence=confidence,
                    leads=leads,
                    reciprocal_leads=reciprocal_leads
                )

                findings.append(finding)

        return findings

    def _is_negated(self, text: str, start: int, end: int) -> bool:
        """Check if the matched text is negated"""
        # Look for negation in 20 characters before the match
        preceding_text = text[max(0, start - 20):start].lower()

        negation_patterns = [
            r"\bno\b", r"\bnot\b", r"\babsent\b", r"\bnegative\b",
            r"\bnormal\b", r"\bunremarkable\b", r"\bdenies\b",
            r"\bwithout\b", r"\brule?d?\s+out\b"
        ]

        for pattern in negation_patterns:
            if re.search(pattern, preceding_text):
                return True

        return False

# Unit test patterns for validation
ECG_TEST_CASES = {
    "positive_cases": [
        {
            "text": "ST elevation in leads II, III, aVF with reciprocal depression in I, aVL",
            "expected_features": ["acs.ecg.ST_elevation_inferior", "acs.ecg.ST_elevation_with_reciprocal"],
            "expected_leads": ["II", "III", "aVF"]
        },
        {
            "text": "Anterior STEMI with ST elevation V1-V6",
            "expected_features": ["acs.ecg.ST_elevation_anterior"],
            "expected_leads": ["V1", "V2", "V3", "V4", "V5", "V6"]
        },
        {
            "text": "New left bundle branch block",
            "expected_features": ["acs.ecg.new_LBBB"],
            "expected_leads": []
        },
        {
            "text": "Hyperacute T waves in the anterior leads",
            "expected_features": ["acs.ecg.hyperacute_T_waves"],
            "expected_leads": []
        }
    ],
    "negative_cases": [
        {
            "text": "No ST elevation seen",
            "expected_features": [],
            "reason": "negated"
        },
        {
            "text": "Normal ECG",
            "expected_features": [],
            "reason": "normal_finding"
        },
        {
            "text": "ST depression, not elevation",
            "expected_features": ["acs.ecg.ST_depression"],
            "reason": "different_finding"
        }
    ]
}

def run_ecg_tests():
    """Run unit tests for ECG pattern matching"""
    matcher = ECGPatternMatcher()

    print("Running ECG Pattern Tests...")

    # Test positive cases
    for i, test_case in enumerate(ECG_TEST_CASES["positive_cases"]):
        findings = matcher.find_ecg_patterns(test_case["text"])
        found_features = [f.feature_id for f in findings]

        print(f"\nTest {i+1}: {test_case['text']}")
        print(f"Expected: {test_case['expected_features']}")
        print(f"Found: {found_features}")

        success = all(feature in found_features for feature in test_case["expected_features"])
        print(f"Result: {'PASS' if success else 'FAIL'}")

        if findings and test_case["expected_leads"]:
            found_leads = [lead.value for lead in findings[0].leads]
            print(f"Expected leads: {test_case['expected_leads']}")
            print(f"Found leads: {found_leads}")

    # Test negative cases
    print("\nTesting negative cases...")
    for i, test_case in enumerate(ECG_TEST_CASES["negative_cases"]):
        findings = matcher.find_ecg_patterns(test_case["text"])
        found_features = [f.feature_id for f in findings]

        print(f"\nNegative Test {i+1}: {test_case['text']}")
        print(f"Expected: {test_case['expected_features']}")
        print(f"Found: {found_features}")

        success = found_features == test_case["expected_features"]
        print(f"Result: {'PASS' if success else 'FAIL'}")

if __name__ == "__main__":
    run_ecg_tests()