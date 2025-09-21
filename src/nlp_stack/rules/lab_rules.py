#!/usr/bin/env python3
"""
Laboratory Value Extraction Rules for Clinical NLP
Handles troponin, D-dimer, and other cardiac markers with unit normalization
"""

import re
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import quantulum3

@dataclass
class LabValue:
    """Structured laboratory value with metadata"""
    feature_id: str
    text_span: str
    start_char: int
    end_char: int
    value: float
    unit: str
    canonical_unit: str
    canonical_value: float
    timepoint: Optional[str] = None
    confidence: float = 0.90
    assertion: str = "present"

@dataclass
class LabDelta:
    """Laboratory value delta calculation"""
    feature_id: str
    text_span: str
    start_char: int
    end_char: int
    t0_value: float
    t1_value: float
    unit: str
    delta_absolute: float
    delta_relative: float
    time_window: str
    confidence: float = 0.90

class LabValueExtractor:
    """High-precision laboratory value extraction and normalization"""

    def __init__(self):
        self.unit_conversions = self._load_unit_conversions()
        self.reference_ranges = self._load_reference_ranges()
        self.patterns = self._load_patterns()

    def _load_unit_conversions(self) -> Dict:
        """Unit conversion tables for laboratory values"""
        return {
            "troponin": {
                "ng/mL": {"to_ng_L": 1000},
                "ng/L": {"to_ng_L": 1},
                "μg/L": {"to_ng_L": 1000},
                "mcg/L": {"to_ng_L": 1000},
                "pg/mL": {"to_ng_L": 1}
            },
            "d_dimer": {
                "mg/L": {"to_ug_L_FEU": 1000},
                "μg/L": {"to_ug_L_FEU": 1},
                "mcg/L": {"to_ug_L_FEU": 1},
                "ng/mL": {"to_ug_L_FEU": 1},
                "μg/mL": {"to_ug_L_FEU": 1000},
                "FEU": {"to_ug_L_FEU": 1},
                "DDU": {"to_ug_L_FEU": 2}  # Approximate conversion
            },
            "crp": {
                "mg/L": {"to_mg_L": 1},
                "mg/dL": {"to_mg_L": 10},
                "μg/mL": {"to_mg_L": 1}
            }
        }

    def _load_reference_ranges(self) -> Dict:
        """Reference ranges and thresholds for laboratory values"""
        return {
            "troponin": {
                "normal_threshold_ng_L": 14,  # 99th percentile for hs-troponin
                "conventional_threshold_ng_mL": 0.04,
                "delta_threshold_absolute": 14,  # ng/L
                "delta_threshold_relative": 0.20  # 20%
            },
            "d_dimer": {
                "standard_threshold_ug_L": 500,
                "age_adjusted_formula": "age * 10"  # for age ≥ 50
            },
            "crp": {
                "normal_threshold_mg_L": 3.0,
                "high_threshold_mg_L": 10.0
            }
        }

    def _load_patterns(self) -> Dict:
        """Load laboratory value extraction patterns"""
        return {
            "troponin": {
                "value_pattern": r"(?i)\b(?:hs[-\s]?)?troponin[-\s]?[IT]?\b.*?(\d+(?:\.\d+)?)\s*(?:ng/[mL|L]|μg/L|mcg/L|pg/mL)",
                "negative_pattern": r"(?i)\btroponin.*?(?:negative|normal|WNL|undetectable|<\s*\d)",
                "serial_pattern": r"(?i)\btroponin.*?(\d+)h?:\s*([0-9.]+)\s*(ng/[mL|L]|μg/L)",
                "delta_pattern": r"(?i)\btroponin.*?(?:delta|rise|increase|kinetics)",
                "trending_pattern": r"(?i)\btrending\s+troponin\b|\btroponin\s+levels?\b"
            },
            "d_dimer": {
                "value_pattern": r"(?i)\bD[-\s]?dimer\b.*?(\d+(?:\.\d+)?)\s*(μg/L|mcg/L|ng/mL|mg/L|FEU|DDU)",
                "negative_pattern": r"(?i)\bD[-\s]?dimer.*?(?:negative|normal|WNL|<\s*\d)",
                "age_adjusted_pattern": r"(?i)\bD[-\s]?dimer.*?age[-\s]?adjusted"
            },
            "crp": {
                "value_pattern": r"(?i)\bC[-\s]?reactive\s+protein|CRP\b.*?(\d+(?:\.\d+)?)\s*(mg/[dL|L]|μg/mL)",
                "negative_pattern": r"(?i)\bCRP.*?(?:negative|normal|WNL|<\s*\d)"
            },
            "bnp": {
                "value_pattern": r"(?i)\b(?:BNP|pro[-\s]?BNP|NT[-\s]?pro[-\s]?BNP)\b.*?(\d+(?:\.\d+)?)\s*(pg/mL|ng/L)",
                "negative_pattern": r"(?i)\b(?:BNP|pro[-\s]?BNP).*?(?:negative|normal|WNL)"
            }
        }

    def normalize_unit(self, value: float, unit: str, lab_type: str) -> Tuple[float, str]:
        """Convert lab value to canonical unit"""
        if lab_type not in self.unit_conversions:
            return value, unit

        conversions = self.unit_conversions[lab_type]
        unit_clean = unit.strip().replace(" ", "")

        # Find matching conversion
        for source_unit, conversion in conversions.items():
            if unit_clean.lower() == source_unit.lower():
                target_unit = list(conversion.keys())[0]
                factor = conversion[target_unit]
                return value * factor, target_unit.replace("to_", "").replace("_", "/")

        return value, unit

    def extract_troponin_values(self, text: str) -> List[Union[LabValue, LabDelta]]:
        """Extract troponin values and calculate deltas"""
        findings = []

        # Check for negative troponin first
        if re.search(self.patterns["troponin"]["negative_pattern"], text):
            findings.append(LabValue(
                feature_id="acs.lab.troponin_negative",
                text_span="negative troponin",
                start_char=0,
                end_char=len(text),
                value=0.0,
                unit="ng/L",
                canonical_unit="ng/L",
                canonical_value=0.0,
                assertion="absent",
                confidence=0.95
            ))
            return findings

        # Extract individual troponin values
        value_matches = list(re.finditer(self.patterns["troponin"]["value_pattern"], text))

        for match in value_matches:
            if self._is_negated(text, match.start(), match.end()):
                continue

            try:
                value = float(match.group(1))
                unit = match.group(2) if len(match.groups()) > 1 else "ng/L"

                canonical_value, canonical_unit = self.normalize_unit(value, unit, "troponin")

                # Determine if positive based on threshold
                threshold = self.reference_ranges["troponin"]["normal_threshold_ng_L"]
                feature_id = "acs.lab.troponin_positive" if canonical_value > threshold else "acs.lab.troponin_normal"

                findings.append(LabValue(
                    feature_id=feature_id,
                    text_span=match.group(),
                    start_char=match.start(),
                    end_char=match.end(),
                    value=value,
                    unit=unit,
                    canonical_unit=canonical_unit,
                    canonical_value=canonical_value,
                    confidence=0.92
                ))

            except (ValueError, IndexError):
                continue

        # Check for serial troponin values and calculate deltas
        serial_matches = list(re.finditer(self.patterns["troponin"]["serial_pattern"], text))

        if len(serial_matches) >= 2:
            # Extract time-value pairs
            time_values = []
            for match in serial_matches:
                try:
                    timepoint = match.group(1)
                    value = float(match.group(2))
                    unit = match.group(3)
                    canonical_value, canonical_unit = self.normalize_unit(value, unit, "troponin")
                    time_values.append((int(timepoint), canonical_value, canonical_unit))
                except (ValueError, IndexError):
                    continue

            # Calculate deltas for common time windows
            time_values.sort()  # Sort by time

            for i in range(len(time_values) - 1):
                t0_time, t0_value, unit = time_values[i]
                t1_time, t1_value, _ = time_values[i + 1]

                delta_abs = t1_value - t0_value
                delta_rel = (delta_abs / t0_value) * 100 if t0_value > 0 else 0
                time_window = f"{t0_time}-{t1_time}h"

                # Check if delta meets criteria for positivity
                abs_threshold = self.reference_ranges["troponin"]["delta_threshold_absolute"]
                rel_threshold = self.reference_ranges["troponin"]["delta_threshold_relative"] * 100

                if delta_abs > abs_threshold and delta_rel > rel_threshold:
                    feature_id = f"acs.lab.troponin_delta_positive_{t0_time}_{t1_time}h"

                    findings.append(LabDelta(
                        feature_id=feature_id,
                        text_span=f"troponin {t0_time}h: {t0_value}, {t1_time}h: {t1_value}",
                        start_char=serial_matches[0].start(),
                        end_char=serial_matches[-1].end(),
                        t0_value=t0_value,
                        t1_value=t1_value,
                        unit=unit,
                        delta_absolute=delta_abs,
                        delta_relative=delta_rel,
                        time_window=time_window,
                        confidence=0.94
                    ))

        return findings

    def extract_d_dimer_values(self, text: str) -> List[LabValue]:
        """Extract D-dimer values with age adjustment"""
        findings = []

        # Check for negative D-dimer
        if re.search(self.patterns["d_dimer"]["negative_pattern"], text):
            findings.append(LabValue(
                feature_id="pe.lab.d_dimer_negative",
                text_span="negative D-dimer",
                start_char=0,
                end_char=len(text),
                value=0.0,
                unit="μg/L",
                canonical_unit="μg/L_FEU",
                canonical_value=0.0,
                assertion="absent",
                confidence=0.95
            ))
            return findings

        # Extract D-dimer values
        value_matches = list(re.finditer(self.patterns["d_dimer"]["value_pattern"], text))

        for match in value_matches:
            if self._is_negated(text, match.start(), match.end()):
                continue

            try:
                value = float(match.group(1))
                unit = match.group(2) if len(match.groups()) > 1 else "μg/L"

                canonical_value, canonical_unit = self.normalize_unit(value, unit, "d_dimer")

                # Extract age if mentioned for age-adjusted interpretation
                age_match = re.search(r"(\d+)[-\s]?(?:year|yo|y\.?o\.?)", text, re.IGNORECASE)
                age = int(age_match.group(1)) if age_match else None

                # Determine threshold
                if age and age >= 50:
                    threshold = age * 10  # Age-adjusted threshold
                    feature_id = "pe.lab.d_dimer_age_adjusted_positive" if canonical_value > threshold else "pe.lab.d_dimer_age_adjusted_normal"
                else:
                    threshold = self.reference_ranges["d_dimer"]["standard_threshold_ug_L"]
                    feature_id = "pe.lab.d_dimer_positive" if canonical_value > threshold else "pe.lab.d_dimer_normal"

                findings.append(LabValue(
                    feature_id=feature_id,
                    text_span=match.group(),
                    start_char=match.start(),
                    end_char=match.end(),
                    value=value,
                    unit=unit,
                    canonical_unit=canonical_unit,
                    canonical_value=canonical_value,
                    confidence=0.91
                ))

            except (ValueError, IndexError):
                continue

        return findings

    def extract_all_lab_values(self, text: str) -> List[Union[LabValue, LabDelta]]:
        """Extract all laboratory values from text"""
        findings = []

        findings.extend(self.extract_troponin_values(text))
        findings.extend(self.extract_d_dimer_values(text))

        return findings

    def _is_negated(self, text: str, start: int, end: int) -> bool:
        """Check if the matched text is negated"""
        preceding_text = text[max(0, start - 30):start].lower()

        negation_patterns = [
            r"\bno\b", r"\bnot\b", r"\babsent\b", r"\bnegative\b",
            r"\bnormal\b", r"\bWNL\b", r"\bundetectable\b",
            r"\bwithin\s+normal\s+limits\b", r"\b<\b"
        ]

        for pattern in negation_patterns:
            if re.search(pattern, preceding_text):
                return True

        return False

# Unit test cases
LAB_TEST_CASES = {
    "troponin_positive": [
        {
            "text": "hs-troponin I: 0.05 ng/mL",
            "expected_feature": "acs.lab.troponin_positive",
            "expected_value": 50.0,
            "expected_unit": "ng/L"
        },
        {
            "text": "troponin 0h: 12 ng/L, 1h: 86 ng/L",
            "expected_feature": "acs.lab.troponin_delta_positive_0_1h",
            "expected_delta_abs": 74.0,
            "expected_delta_rel": 616.7
        }
    ],
    "d_dimer_positive": [
        {
            "text": "D-dimer 800 μg/L in 65-year-old patient",
            "expected_feature": "pe.lab.d_dimer_age_adjusted_positive",
            "expected_value": 800.0,
            "expected_unit": "μg/L_FEU"
        }
    ],
    "negative_cases": [
        {
            "text": "troponin negative",
            "expected_feature": "acs.lab.troponin_negative"
        },
        {
            "text": "D-dimer normal",
            "expected_feature": "pe.lab.d_dimer_negative"
        }
    ]
}

def run_lab_tests():
    """Run unit tests for laboratory value extraction"""
    extractor = LabValueExtractor()

    print("Running Laboratory Value Tests...")

    for category, test_cases in LAB_TEST_CASES.items():
        print(f"\n--- {category.upper()} ---")

        for i, test_case in enumerate(test_cases):
            findings = extractor.extract_all_lab_values(test_case["text"])

            print(f"\nTest {i+1}: {test_case['text']}")
            print(f"Expected: {test_case['expected_feature']}")

            if findings:
                found_features = [f.feature_id for f in findings]
                print(f"Found: {found_features}")

                success = test_case["expected_feature"] in found_features
                print(f"Result: {'PASS' if success else 'FAIL'}")

                # Check specific values if expected
                if "expected_value" in test_case:
                    for finding in findings:
                        if hasattr(finding, 'canonical_value'):
                            print(f"Expected value: {test_case['expected_value']}")
                            print(f"Found value: {finding.canonical_value}")
                            break

            else:
                print("Found: []")
                print("Result: FAIL")

if __name__ == "__main__":
    run_lab_tests()