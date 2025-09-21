#!/usr/bin/env python3
"""
Advanced Medical NLP Parser for DiagnoseME Chest Pain
Adapted from codex-v2 with chest pain specific rules and patterns
"""

import re
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from src.data_models import (
    Demographics, PainFeatures, AssociatedSymptoms, RiskFactors,
    Vitals, Labs, ImagingFinding, Tests, ParsedInput
)

logger = logging.getLogger(__name__)

class ConfidenceLevel(Enum):
    """Confidence levels for NLP extractions"""
    HIGH = "high"        # 0.8-1.0
    MEDIUM = "medium"    # 0.5-0.8
    LOW = "low"          # 0.2-0.5
    VERY_LOW = "very_low"  # 0.0-0.2

class TemporalContext(Enum):
    """Temporal context for clinical events"""
    ACUTE = "acute"           # <24 hours
    SUBACUTE = "subacute"     # 24h - 7 days
    CHRONIC = "chronic"       # >7 days
    HISTORICAL = "historical" # Past medical history
    UNKNOWN = "unknown"

@dataclass
class ClinicalEntity:
    """Enhanced clinical entity with context"""
    raw_text: str
    normalized_term: str
    category: str
    confidence: float
    negated: bool = False
    uncertain: bool = False
    temporality: Optional[TemporalContext] = None
    start_char: int = 0
    end_char: int = 0

class AdvancedChestPainParser:
    """Advanced NLP parser specifically tuned for chest pain diagnosis"""

    def __init__(self):
        self.chest_pain_rules = self._load_chest_pain_rules()
        self.negation_patterns = self._load_negation_patterns()
        self.temporal_patterns = self._load_temporal_patterns()

    def _load_chest_pain_rules(self) -> Dict[str, Any]:
        """Load chest pain specific rules and patterns"""
        return {
            # Pain character patterns with confidence scores
            "pain_character": {
                "crushing": {
                    "patterns": [r"crush(?:ing|ed)", r"heavy", r"weight", r"pressure"],
                    "confidence": 0.9,
                    "cardiac_likelihood": 0.8
                },
                "tearing": {
                    "patterns": [r"tear(?:ing|)", r"ripp(?:ing|ed)", r"sharp and tearing"],
                    "confidence": 0.95,
                    "dissection_likelihood": 0.9
                },
                "sharp": {
                    "patterns": [r"sharp", r"stabbing", r"knife-like"],
                    "confidence": 0.8,
                    "pleuritic_likelihood": 0.7
                },
                "pleuritic": {
                    "patterns": [r"pleuritic", r"worse with(?:\s+deep)?\s+breath(?:ing)?",
                                r"worse with inspiration", r"breath-related"],
                    "confidence": 0.9,
                    "pulmonary_likelihood": 0.8
                },
                "burning": {
                    "patterns": [r"burn(?:ing|)", r"acid", r"heartburn"],
                    "confidence": 0.8,
                    "gerd_likelihood": 0.7
                },
                "pressure": {
                    "patterns": [r"pressure", r"tight(?:ness)?", r"squeezing", r"band-like"],
                    "confidence": 0.85,
                    "cardiac_likelihood": 0.7
                }
            },

            # Pain radiation with anatomical specificity
            "pain_radiation": {
                "left_arm": {
                    "patterns": [r"(?:radiat(?:es?|ing)|travels?|shoots?)\s+(?:to\s+)?(?:the\s+)?left\s+arm",
                                r"left\s+arm\s+pain", r"down\s+(?:the\s+)?left\s+arm"],
                    "confidence": 0.9,
                    "cardiac_likelihood": 0.8
                },
                "jaw": {
                    "patterns": [r"(?:radiat(?:es?|ing)|travels?)\s+(?:to\s+)?(?:the\s+)?jaw",
                                r"jaw\s+pain"],
                    "confidence": 0.85,
                    "cardiac_likelihood": 0.7
                },
                "back": {
                    "patterns": [r"(?:radiat(?:es?|ing)|travels?)\s+(?:to\s+)?(?:the\s+)?back",
                                r"between\s+(?:the\s+)?shoulder\s+blades", r"interscapular"],
                    "confidence": 0.8,
                    "dissection_likelihood": 0.7
                },
                "right_arm": {
                    "patterns": [r"(?:radiat(?:es?|ing)|travels?)\s+(?:to\s+)?(?:the\s+)?right\s+arm"],
                    "confidence": 0.7,
                    "cardiac_likelihood": 0.4
                }
            },

            # Onset patterns with temporal precision
            "onset": {
                "sudden": {
                    "patterns": [r"sudden(?:ly)?", r"abrupt(?:ly)?", r"immediate(?:ly)?",
                                r"all at once", r"like a switch"],
                    "confidence": 0.9,
                    "critical_likelihood": 0.8
                },
                "gradual": {
                    "patterns": [r"gradual(?:ly)?", r"slow(?:ly)?", r"over\s+(?:hours?|days?)",
                                r"progressive(?:ly)?"],
                    "confidence": 0.8,
                    "critical_likelihood": 0.2
                }
            },

            # Associated symptoms with diagnostic weight
            "associated_symptoms": {
                "diaphoresis": {
                    "patterns": [r"diaphor(?:esis|etic)", r"sweat(?:ing|y)", r"profuse\s+sweat",
                                r"clammy"],
                    "confidence": 0.85,
                    "cardiac_likelihood": 0.7
                },
                "dyspnea": {
                    "patterns": [r"dyspn(?:ea|eic)", r"short(?:ness)?\s+of\s+breath", r"SOB",
                                r"difficulty\s+breath(?:ing)?", r"can't\s+catch\s+breath"],
                    "confidence": 0.8,
                    "cardiopulmonary_likelihood": 0.6
                },
                "nausea": {
                    "patterns": [r"nause(?:a|ated|ous)", r"feel(?:ing)?\s+sick", r"queasy"],
                    "confidence": 0.8,
                    "cardiac_likelihood": 0.5
                },
                "vomiting": {
                    "patterns": [r"vom(?:it(?:ing|ed)|ited)", r"threw\s+up", r"emesis"],
                    "confidence": 0.9,
                    "gi_likelihood": 0.6
                },
                "syncope": {
                    "patterns": [r"syncop(?:e|al)", r"pass(?:ed)?\s+out", r"faint(?:ed|ing)?",
                                r"lost\s+consciousness"],
                    "confidence": 0.95,
                    "critical_likelihood": 0.8
                }
            },

            # Risk factors with weighted importance
            "risk_factors": {
                "diabetes": {
                    "patterns": [r"diabet(?:ic|es)", r"DM", r"insulin", r"metformin", r"A1C"],
                    "confidence": 0.9,
                    "cardiac_weight": 2.0
                },
                "hypertension": {
                    "patterns": [r"hypertens(?:ion|ive)", r"HTN", r"high\s+blood\s+pressure",
                                r"BP", r"amlodipine", r"lisinopril"],
                    "confidence": 0.85,
                    "cardiac_weight": 1.5
                },
                "smoking": {
                    "patterns": [r"smok(?:ing|er|ed)", r"cigarette", r"tobacco", r"pack\s+(?:per\s+)?day",
                                r"pack-year"],
                    "confidence": 0.9,
                    "cardiac_weight": 2.0
                },
                "family_history_cad": {
                    "patterns": [r"family\s+history.*(?:heart|cardiac|CAD|MI)",
                                r"father.*(?:heart\s+attack|MI)", r"mother.*(?:heart\s+attack|MI)"],
                    "confidence": 0.8,
                    "cardiac_weight": 1.5
                }
            },

            # ECG findings with diagnostic significance
            "ecg_findings": {
                "st_elevation": {
                    "patterns": [r"ST\s+elevation", r"STE", r"elevated\s+ST", r"STEMI"],
                    "confidence": 0.95,
                    "mi_likelihood": 0.95
                },
                "st_depression": {
                    "patterns": [r"ST\s+depression", r"depressed\s+ST", r"ST\s+depressions?"],
                    "confidence": 0.9,
                    "ischemia_likelihood": 0.8
                },
                "t_wave_inversion": {
                    "patterns": [r"T\s+wave\s+inversion", r"inverted\s+T", r"TWI"],
                    "confidence": 0.8,
                    "ischemia_likelihood": 0.6
                },
                "diffuse_st_elevation": {
                    "patterns": [r"diffuse\s+ST\s+elevation", r"widespread\s+ST\s+elevation"],
                    "confidence": 0.9,
                    "pericarditis_likelihood": 0.8
                }
            }
        }

    def _load_negation_patterns(self) -> List[str]:
        """Load comprehensive negation patterns"""
        return [
            r"no\s+", r"not\s+", r"denies\s+", r"negative\s+for\s+", r"without\s+",
            r"absence\s+of\s+", r"free\s+of\s+", r"clear\s+of\s+", r"ruled\s+out\s+",
            r"r/o\s+", r"cannot\s+exclude\s+", r"unlikely\s+", r"doubtful\s+"
        ]

    def _load_temporal_patterns(self) -> Dict[str, List[str]]:
        """Load temporal context patterns"""
        return {
            "acute": [r"acute(?:ly)?", r"sudden(?:ly)?", r"new\s+onset", r"just\s+started"],
            "chronic": [r"chronic(?:ally)?", r"long-standing", r"ongoing", r"persistent"],
            "recent": [r"recent(?:ly)?", r"past\s+few\s+days", r"last\s+week"],
            "historical": [r"history\s+of", r"past\s+", r"previous(?:ly)?", r"prior\s+"]
        }

    def _extract_entities_with_context(self, text: str, patterns: Dict[str, Any]) -> List[ClinicalEntity]:
        """Extract clinical entities with confidence and context"""
        entities = []
        text_lower = text.lower()

        for category, category_patterns in patterns.items():
            for entity_type, entity_info in category_patterns.items():
                for pattern in entity_info["patterns"]:
                    matches = list(re.finditer(pattern, text_lower, re.IGNORECASE))

                    for match in matches:
                        # Check for negation in surrounding context
                        start_context = max(0, match.start() - 50)
                        context = text_lower[start_context:match.end() + 20]

                        negated = any(re.search(neg_pattern, context)
                                    for neg_pattern in self.negation_patterns)

                        # Extract temporal context
                        temporality = self._extract_temporality(context)

                        entity = ClinicalEntity(
                            raw_text=match.group(),
                            normalized_term=entity_type,
                            category=category,
                            confidence=entity_info["confidence"],
                            negated=negated,
                            temporality=temporality,
                            start_char=match.start(),
                            end_char=match.end()
                        )

                        entities.append(entity)

        return entities

    def _extract_temporality(self, context: str) -> Optional[TemporalContext]:
        """Extract temporal context from surrounding text"""
        for temporal_type, patterns in self.temporal_patterns.items():
            if any(re.search(pattern, context, re.IGNORECASE) for pattern in patterns):
                return TemporalContext(temporal_type)
        return TemporalContext.UNKNOWN

    def _extract_demographics(self, text: str) -> Demographics:
        """Extract demographic information with enhanced patterns"""
        demographics = Demographics()

        # Age extraction with multiple patterns
        age_patterns = [
            r"(\d{1,3})\s*(?:year|yr|y)?\s*old",
            r"age\s*:?\s*(\d{1,3})",
            r"(\d{1,3})\s*(?:year|yr|y)\s*old\s*(?:male|female|man|woman)",
            r"(?:male|female|man|woman)\s*,?\s*(\d{1,3})\s*(?:year|yr|y)?"
        ]

        for pattern in age_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                age = int(match.group(1))
                if 0 <= age <= 120:  # Validate reasonable age
                    demographics.age = age
                    break

        # Sex extraction with comprehensive patterns
        sex_patterns = [
            (r"(?:^|\s)(male|man|gentleman)(?:\s|,|$)", "male"),
            (r"(?:^|\s)(female|woman|lady)(?:\s|,|$)", "female"),
            (r"sex\s*:?\s*(male|female|m|f)", lambda m: "male" if m.group(1).lower() in ['male', 'm'] else "female")
        ]

        for pattern, sex_value in sex_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if callable(sex_value):
                    demographics.sex = sex_value(match)
                else:
                    demographics.sex = sex_value
                break

        return demographics

    def parse(self, text: str, ecg_summary: Optional[str] = None,
              labs_text: Optional[str] = None, imaging_text: Optional[str] = None) -> ParsedInput:
        """Parse clinical text into structured chest pain features"""

        # Combine all text for comprehensive analysis
        full_text = text
        if ecg_summary:
            full_text += f" ECG: {ecg_summary}"
        if labs_text:
            full_text += f" Labs: {labs_text}"
        if imaging_text:
            full_text += f" Imaging: {imaging_text}"

        # Extract all clinical entities
        entities = self._extract_entities_with_context(full_text, self.chest_pain_rules)

        # Initialize parsed components
        demographics = self._extract_demographics(full_text)
        pain = PainFeatures()
        associated = AssociatedSymptoms()
        risk_factors = RiskFactors()
        vitals = Vitals()
        tests = Tests()

        # Process entities into structured format
        recognized_features = []
        negated_features = []

        for entity in entities:
            feature_name = f"{entity.category}:{entity.normalized_term}"

            if entity.negated:
                negated_features.append(feature_name)
                continue

            recognized_features.append(feature_name)

            # Map entities to structured fields
            if entity.category == "pain_character":
                if not pain.character:
                    pain.character = []
                pain.character.append(entity.normalized_term)

            elif entity.category == "pain_radiation":
                if not pain.radiation:
                    pain.radiation = []
                pain.radiation.append(entity.normalized_term)

            elif entity.category == "onset":
                pain.onset = entity.normalized_term

            elif entity.category == "associated_symptoms":
                if entity.normalized_term == "diaphoresis":
                    associated.diaphoresis = True
                elif entity.normalized_term == "dyspnea":
                    associated.dyspnea = True
                elif entity.normalized_term in ["nausea", "vomiting"]:
                    if not associated.gi:
                        associated.gi = []
                    associated.gi.append(entity.normalized_term)
                elif entity.normalized_term == "syncope":
                    associated.syncope = True

            elif entity.category == "risk_factors":
                if entity.normalized_term == "diabetes":
                    risk_factors.diabetes = True
                elif entity.normalized_term == "hypertension":
                    risk_factors.hypertension = True
                elif entity.normalized_term == "smoking":
                    risk_factors.smoking = True
                elif entity.normalized_term == "family_history_cad":
                    risk_factors.cad_history = True

        # Process specific sections
        if ecg_summary:
            tests.ecg = ecg_summary

        if labs_text:
            tests.labs = self._parse_labs(labs_text)

        if imaging_text:
            tests.imaging = self._parse_imaging(imaging_text)

        return ParsedInput(
            demographics=demographics,
            pain=pain,
            associated=associated,
            risk_factors=risk_factors,
            vitals=vitals,
            tests=tests,
            recognized_features=recognized_features,
            negated_features=negated_features
        )

    def _parse_labs(self, labs_text: str) -> Labs:
        """Parse laboratory values with enhanced patterns"""
        labs = Labs()

        # Troponin patterns
        troponin_patterns = [
            r"troponin\s*(?:I|T)?\s*:?\s*([0-9.]+)",
            r"trop\s*:?\s*([0-9.]+)",
            r"troponin\s*(?:I|T)?\s*(?:is\s+)?([0-9.]+)"
        ]

        for pattern in troponin_patterns:
            match = re.search(pattern, labs_text, re.IGNORECASE)
            if match:
                labs.troponin = match.group(1)
                break

        # D-dimer patterns
        ddimer_patterns = [
            r"d[-\s]?dimer\s*:?\s*([0-9.]+)",
            r"d-dimer\s*(?:is\s+)?([0-9.]+)"
        ]

        for pattern in ddimer_patterns:
            match = re.search(pattern, labs_text, re.IGNORECASE)
            if match:
                labs.d_dimer = match.group(1)
                break

        return labs

    def _parse_imaging(self, imaging_text: str) -> List[ImagingFinding]:
        """Parse imaging findings with modality detection"""
        findings = []

        # Detect modality and extract impression
        modality_patterns = {
            "CXR": r"(?:chest\s+)?(?:x-ray|xray|CXR)",
            "CT": r"CT(?:\s+chest)?",
            "CTA": r"CTA(?:\s+chest)?",
            "Echo": r"echo(?:cardiogram)?",
            "CTPA": r"CTPA|CT\s+(?:pulmonary\s+)?angiogram"
        }

        detected_modality = "Unknown"
        for modality, pattern in modality_patterns.items():
            if re.search(pattern, imaging_text, re.IGNORECASE):
                detected_modality = modality
                break

        findings.append(ImagingFinding(
            modality=detected_modality,
            impression=imaging_text.strip()
        ))

        return findings