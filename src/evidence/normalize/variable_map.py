#!/usr/bin/env python3
"""
Variable Mapping for Evidence Normalization
Maps synonyms to canonical variables for adult chest pain
"""

import logging
from typing import Dict, List, Set, Optional
import re

logger = logging.getLogger(__name__)

class VariableMapper:
    """Maps variable synonyms to canonical forms"""

    def __init__(self):
        self.synonym_map = self._build_synonym_map()
        self.canonical_variables = set(self.synonym_map.values())

    def _build_synonym_map(self) -> Dict[str, str]:
        """Build mapping from synonyms to canonical variables"""

        # Canonical variable definitions for adult chest pain
        mappings = {
            # Pain Character
            "crushing_pain": ["crushing", "pressure", "squeezing", "heavy", "weight"],
            "sharp_pain": ["sharp", "stabbing", "knife-like", "piercing"],
            "burning_pain": ["burning", "acid", "heartburn", "indigestion"],
            "tearing_pain": ["tearing", "ripping", "shearing"],

            # Radiation Patterns
            "radiation_arm": ["radiates arm", "arm pain", "left arm", "both arms"],
            "radiation_jaw": ["radiates jaw", "jaw pain", "mandible"],
            "radiation_back": ["radiates back", "back pain", "interscapular"],

            # Timing and Triggers
            "exertional_trigger": ["with exertion", "exercise", "activity", "climbing stairs"],
            "rest_pain": ["at rest", "resting", "while sitting"],
            "sudden_onset": ["sudden", "acute", "abrupt", "immediate"],
            "gradual_onset": ["gradual", "progressive", "slowly", "over time"],

            # Associated Symptoms
            "diaphoresis": ["sweating", "diaphoresis", "perspiration", "clammy"],
            "nausea": ["nausea", "nauseous", "sick to stomach"],
            "vomiting": ["vomiting", "emesis", "throwing up"],
            "dyspnea": ["shortness of breath", "dyspnea", "breathless", "SOB"],

            # Positional Factors
            "better_leaning_forward": ["better leaning forward", "sitting up helps", "leaning relieves"],
            "worse_supine": ["worse lying down", "worse flat", "worse supine"],
            "orthopnea": ["cannot lie flat", "need pillows", "orthopnea"],

            # Treatment Response
            "antacid_relief": ["antacid helps", "tums relief", "mylanta helps", "better with antacids"],
            "nitroglycerin_response": ["nitro helps", "nitroglycerin relief", "sublingual nitro"],

            # Physical Exam
            "reproducible_tenderness": ["tender to touch", "reproducible pain", "chest wall tenderness"],
            "friction_rub": ["friction rub", "pericardial rub", "scratchy sound"],

            # ECG Findings
            "st_elevation": ["ST elevation", "STEMI", "elevated ST"],
            "st_depression": ["ST depression", "depressed ST"],
            "t_wave_inversion": ["T wave inversion", "inverted T", "negative T"],
            "new_q_waves": ["new Q waves", "Q wave", "pathologic Q"],

            # Laboratory
            "troponin_elevated": ["elevated troponin", "positive troponin", "troponin high"],
            "d_dimer_elevated": ["elevated D-dimer", "positive D-dimer", "high D-dimer"],

            # Risk Factors
            "smoking_history": ["smoker", "tobacco", "cigarettes", "smoking"],
            "diabetes": ["diabetes", "diabetic", "DM", "glucose"],
            "hypertension": ["hypertension", "high blood pressure", "HTN"],
            "hyperlipidemia": ["high cholesterol", "hyperlipidemia", "dyslipidemia"],

            # Demographics
            "male_sex": ["male", "man", "masculine"],
            "female_sex": ["female", "woman", "feminine"],
            "elderly": ["elderly", "old", "senior", "aged"],
            "young_adult": ["young", "young adult", "youthful"]
        }

        # Create reverse mapping
        synonym_map = {}
        for canonical, synonyms in mappings.items():
            # Add the canonical term itself
            synonym_map[canonical] = canonical

            # Add all synonyms
            for synonym in synonyms:
                synonym_map[synonym.lower()] = canonical

        return synonym_map

    def map_variable(self, variable_text: str) -> Optional[str]:
        """Map a variable text to canonical form"""

        # Normalize text
        text_lower = variable_text.lower().strip()

        # Direct mapping
        if text_lower in self.synonym_map:
            return self.synonym_map[text_lower]

        # Fuzzy matching for partial matches
        for synonym, canonical in self.synonym_map.items():
            if synonym in text_lower or text_lower in synonym:
                return canonical

        # No mapping found
        return None

    def get_canonical_variables(self) -> Set[str]:
        """Get set of all canonical variables"""
        return self.canonical_variables.copy()

    def get_synonyms(self, canonical_variable: str) -> List[str]:
        """Get all synonyms for a canonical variable"""

        synonyms = []
        for synonym, canonical in self.synonym_map.items():
            if canonical == canonical_variable and synonym != canonical:
                synonyms.append(synonym)

        return synonyms

    def normalize_text(self, text: str) -> str:
        """Normalize text by replacing synonyms with canonical forms"""

        normalized = text
        for synonym, canonical in self.synonym_map.items():
            if synonym != canonical:
                # Use word boundaries for better matching
                pattern = r'\b' + re.escape(synonym) + r'\b'
                normalized = re.sub(pattern, canonical, normalized, flags=re.IGNORECASE)

        return normalized