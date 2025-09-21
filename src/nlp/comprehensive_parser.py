#!/usr/bin/env python3
"""
Comprehensive Clinical Feature Parser for All Chest Pain Diseases
Covers discriminating features for all major chest pain conditions
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

# Import existing patterns from parse_input
from src.nlp.parse_input import (
    NEGATION_TERMS, PAIN_CHARACTER_PATTERNS, PAIN_ONSET_PATTERNS,
    PAIN_RADIATION_PATTERNS, PAIN_POSITIONS, ASSOCIATED_SYMPTOMS,
    RISK_FACTOR_PATTERNS, VITAL_PATTERNS, ECG_PATTERNS, IMAGING_PATTERNS,
    LAB_PATTERNS, _is_negated, _extract_pattern_map
)


class FeatureCategory(Enum):
    PAIN_CHARACTER = "pain_character"
    PAIN_LOCATION = "pain_location"
    PAIN_TIMING = "pain_timing"
    PAIN_TRIGGERS = "pain_triggers"
    PAIN_RELIEF = "pain_relief"
    ASSOCIATED_SYMPTOMS = "associated_symptoms"
    PHYSICAL_EXAM = "physical_exam"
    RISK_FACTORS = "risk_factors"
    INVESTIGATIONS = "investigations"
    RED_FLAGS = "red_flags"
    DEMOGRAPHICS = "demographics"


@dataclass
class ClinicalFeature:
    category: FeatureCategory
    feature_name: str
    value: Optional[str] = None
    confidence: float = 1.0
    text_span: Optional[str] = None
    diagnosis_relevance: List[str] = field(default_factory=list)


# COMPREHENSIVE CHEST PAIN DISEASE FEATURES

# Acute Coronary Syndrome / Myocardial Infarction
ACS_MI_FEATURES = {
    "pain_character": [
        r"crushing", r"squeezing", r"pressure", r"tight(?:ness)?", r"heavy",
        r"elephant on chest", r"vise-like", r"band-like"
    ],
    "pain_location": [
        r"substernal", r"retrosternal", r"central chest", r"precordial",
        r"left chest", r"epigastric"
    ],
    "pain_radiation": [
        r"radiat(?:es|ing)? to (?:the )?left arm", r"radiat(?:es|ing)? to (?:the )?jaw",
        r"radiat(?:es|ing)? to (?:the )?neck", r"radiat(?:es|ing)? to (?:the )?shoulder",
        r"arm pain", r"jaw pain", r"neck pain"
    ],
    "associated_symptoms": [
        r"diaphoresis", r"sweating", r"nausea", r"vomiting", r"dyspnea",
        r"shortness of breath", r"lightheaded(?:ness)?", r"weakness"
    ],
    "triggers": [
        r"exertion", r"exercise", r"stress", r"emotional stress", r"physical activity"
    ],
    "relief": [
        r"rest", r"nitroglycerin", r"nitro", r"sublingual nitro"
    ],
    "risk_factors": [
        r"diabetes", r"hypertension", r"smoking", r"hyperlipidemia",
        r"family history", r"male", r"postmenopausal", r"age >45"
    ]
}

# GERD / Esophagitis
GERD_FEATURES = {
    "pain_character": [
        r"burning", r"heartburn", r"acidic", r"sour", r"reflux"
    ],
    "pain_location": [
        r"epigastric", r"substernal", r"retrosternal", r"lower chest"
    ],
    "triggers": [
        r"after eating", r"postprandial", r"after meals", r"spicy food",
        r"acidic food", r"coffee", r"alcohol", r"lying flat", r"bending over"
    ],
    "relief": [
        r"antacids", r"proton pump inhibitor", r"ppi", r"h2 blocker",
        r"sitting up", r"upright position"
    ],
    "associated_symptoms": [
        r"regurgitation", r"sour taste", r"water brash", r"dysphagia",
        r"odynophagia", r"chronic cough", r"hoarseness"
    ],
    "timing": [
        r"nocturnal", r"nighttime", r"worse at night", r"after eating"
    ]
}

# Pericarditis / Myopericarditis
PERICARDITIS_FEATURES = {
    "pain_character": [
        r"sharp", r"stabbing", r"pleuritic", r"knife-like"
    ],
    "pain_location": [
        r"precordial", r"left chest", r"retrosternal"
    ],
    "positional": [
        r"worse (?:when|while) lying flat", r"worse supine",
        r"relieved (?:by|when) leaning forward", r"improved leaning forward",
        r"sitting forward", r"tripod position"
    ],
    "respiratory": [
        r"worse with (?:deep )?breath(?:ing)?", r"pleuritic",
        r"worse with inspiration", r"inspiratory"
    ],
    "physical_exam": [
        r"pericardial friction rub", r"friction rub", r"three-component rub",
        r"pericardial knock"
    ],
    "associated_symptoms": [
        r"fever", r"malaise", r"fatigue"
    ],
    "ecg_findings": [
        r"diffuse st elevation", r"pr depression", r"spodick",
        r"saddle-shaped st elevation"
    ]
}

# Aortic Dissection
AORTIC_DISSECTION_FEATURES = {
    "pain_character": [
        r"tearing", r"ripping", r"sharp", r"severe", r"excruciating",
        r"worst pain of life"
    ],
    "pain_location": [
        r"chest", r"back", r"interscapular", r"between shoulder blades"
    ],
    "pain_radiation": [
        r"radiat(?:es|ing)? to (?:the )?back", r"back pain",
        r"between the shoulder blades", r"interscapular"
    ],
    "onset": [
        r"sudden", r"abrupt", r"instantaneous", r"maximal at onset"
    ],
    "associated_symptoms": [
        r"syncope", r"neurologic deficit", r"limb ischemia",
        r"blood pressure differential", r"pulse differential"
    ],
    "risk_factors": [
        r"hypertension", r"marfan", r"ehlers-danlos", r"connective tissue",
        r"bicuspid aortic valve", r"cocaine use"
    ],
    "physical_exam": [
        r"blood pressure differential", r"pulse differential",
        r"aortic regurgitation murmur", r"neurologic deficit"
    ]
}

# Pulmonary Embolism
PE_FEATURES = {
    "pain_character": [
        r"pleuritic", r"sharp", r"stabbing"
    ],
    "associated_symptoms": [
        r"dyspnea", r"shortness of breath", r"tachypnea",
        r"hemoptysis", r"cough(?:ing)? up blood", r"bloody sputum"
    ],
    "risk_factors": [
        r"recent surgery", r"immobilization", r"prolonged travel",
        r"long flight", r"cancer", r"malignancy", r"oral contraceptive",
        r"estrogen therapy", r"prior (?:dvt|pe)", r"pregnancy"
    ],
    "physical_exam": [
        r"tachycardia", r"tachypnea", r"hypoxia", r"low oxygen",
        r"leg swelling", r"calf tenderness", r"homan"
    ],
    "vitals": [
        r"tachycardia", r"tachypnea", r"hypoxia", r"desaturation"
    ]
}

# Pneumothorax
PNEUMOTHORAX_FEATURES = {
    "pain_character": [
        r"sharp", r"sudden", r"stabbing"
    ],
    "onset": [
        r"sudden", r"abrupt", r"instantaneous"
    ],
    "associated_symptoms": [
        r"dyspnea", r"shortness of breath"
    ],
    "physical_exam": [
        r"absent breath sounds", r"decreased breath sounds",
        r"hyperresonant", r"tracheal deviation", r"subcutaneous emphysema"
    ],
    "risk_factors": [
        r"tall", r"thin", r"young male", r"smoking", r"copd", r"asthma"
    ]
}

# Costochondritis / MSK
COSTOCHONDRITIS_FEATURES = {
    "pain_character": [
        r"sharp", r"stabbing", r"aching"
    ],
    "triggers": [
        r"movement", r"cough", r"deep breath", r"palpation", r"pressure"
    ],
    "physical_exam": [
        r"reproducible", r"tender to palpation", r"costochondral tenderness",
        r"chest wall tenderness"
    ],
    "relief": [
        r"nsaids", r"ibuprofen", r"rest", r"heat", r"ice"
    ]
}

# Anxiety / Panic Attack
ANXIETY_FEATURES = {
    "pain_character": [
        r"sharp", r"stabbing", r"fleeting", r"atypical"
    ],
    "associated_symptoms": [
        r"palpitations", r"heart racing", r"sweating", r"trembling",
        r"feeling of doom", r"derealization", r"tingling", r"numbness",
        r"hyperventilation"
    ],
    "triggers": [
        r"stress", r"emotional", r"panic", r"anxiety"
    ],
    "demographics": [
        r"young", r"female", r"history of anxiety", r"psychiatric history"
    ]
}

# Pneumonia
PNEUMONIA_FEATURES = {
    "associated_symptoms": [
        r"fever", r"cough", r"sputum", r"dyspnea", r"chills", r"rigors"
    ],
    "physical_exam": [
        r"crackles", r"rales", r"bronchial breath sounds",
        r"dullness to percussion", r"tactile fremitus"
    ],
    "investigations": [
        r"infiltrate", r"consolidation", r"elevated wbc", r"leucocytosis"
    ]
}

# All disease patterns combined
ALL_DISEASE_PATTERNS = {
    "acs_mi": ACS_MI_FEATURES,
    "gerd": GERD_FEATURES,
    "pericarditis": PERICARDITIS_FEATURES,
    "aortic_dissection": AORTIC_DISSECTION_FEATURES,
    "pe": PE_FEATURES,
    "pneumothorax": PNEUMOTHORAX_FEATURES,
    "costochondritis": COSTOCHONDRITIS_FEATURES,
    "anxiety": ANXIETY_FEATURES,
    "pneumonia": PNEUMONIA_FEATURES
}

# COMPREHENSIVE FEATURE PATTERNS
COMPREHENSIVE_PAIN_CHARACTER = {
    "crushing": [r"crushing", r"elephant on chest", r"vise-like"],
    "pressure": [r"pressure", r"tight(?:ness)?", r"heavy", r"band-like", r"squeezing"],
    "burning": [r"burning", r"heartburn", r"acidic", r"sour"],
    "sharp": [r"sharp", r"stabbing", r"knife-like"],
    "tearing": [r"tearing", r"ripping"],
    "pleuritic": [r"pleuritic", r"worse with (?:deep )?breath(?:ing)?", r"inspiratory"],
    "aching": [r"aching", r"dull"],
    "atypical": [r"atypical", r"unusual", r"hard to describe", r"vague"]
}

COMPREHENSIVE_PAIN_LOCATION = {
    "substernal": [r"substernal", r"retrosternal", r"behind breast bone"],
    "precordial": [r"precordial", r"over heart"],
    "left_chest": [r"left chest", r"left side"],
    "right_chest": [r"right chest", r"right side"],
    "central_chest": [r"central chest", r"middle of chest"],
    "epigastric": [r"epigastric", r"upper abdomen", r"stomach area"],
    "back": [r"back", r"interscapular", r"between shoulder blades"],
    "widespread": [r"all over chest", r"entire chest", r"diffuse"]
}

COMPREHENSIVE_TRIGGERS = {
    "exertion": [r"exertion", r"exercise", r"physical activity", r"walking", r"stairs"],
    "rest": [r"at rest", r"while resting", r"doing nothing"],
    "emotional": [r"stress", r"emotional", r"anxiety", r"upset"],
    "eating": [r"after eating", r"postprandial", r"after meals", r"food"],
    "position": [r"lying flat", r"bending over", r"position"],
    "breathing": [r"deep breath", r"breathing", r"inspiration", r"cough"],
    "movement": [r"movement", r"turning", r"arm movement"],
    "cold": [r"cold weather", r"cold air"],
    "none": [r"no trigger", r"spontaneous", r"out of nowhere"]
}

COMPREHENSIVE_RELIEF = {
    "rest": [r"rest", r"stopping activity", r"sitting down"],
    "nitro": [r"nitroglycerin", r"nitro", r"sublingual nitro"],
    "antacids": [r"antacids", r"tums", r"mylanta"],
    "position": [r"sitting up", r"leaning forward", r"upright"],
    "nsaids": [r"ibuprofen", r"nsaids", r"advil", r"motrin"],
    "heat": [r"heat", r"warm compress", r"heating pad"],
    "nothing": [r"nothing helps", r"no relief", r"unrelieved"]
}

COMPREHENSIVE_ASSOCIATED_SYMPTOMS = {
    # Cardiovascular
    "diaphoresis": [r"diaphoresis", r"sweating", r"sweaty", r"clammy"],
    "palpitations": [r"palpitations", r"heart racing", r"heart pounding"],
    "syncope": [r"syncope", r"passed out", r"fainted", r"lost consciousness"],
    "presyncope": [r"lightheaded", r"dizzy", r"near fainting"],

    # Respiratory
    "dyspnea": [r"shortness of breath", r"dyspnea", r"difficulty breathing", r"sob"],
    "orthopnea": [r"orthopnea", r"can't lie flat", r"pillow dyspnea"],
    "pnd": [r"paroxysmal nocturnal dyspnea", r"pnd", r"wake up breathless"],
    "cough": [r"cough", r"coughing"],
    "hemoptysis": [r"hemoptysis", r"cough(?:ing)? up blood", r"bloody sputum"],

    # Gastrointestinal
    "nausea": [r"nausea", r"nauseated", r"sick to stomach"],
    "vomiting": [r"vomiting", r"threw up", r"emesis"],
    "regurgitation": [r"regurgitation", r"food coming up"],
    "dysphagia": [r"dysphagia", r"difficulty swallowing", r"trouble swallowing"],

    # Neurological
    "weakness": [r"weakness", r"fatigue", r"tired"],
    "numbness": [r"numbness", r"tingling", r"pins and needles"],
    "confusion": [r"confusion", r"altered mental status"],

    # Constitutional
    "fever": [r"fever", r"febrile", r"temperature", r"chills"],
    "weight_loss": [r"weight loss", r"lost weight"],

    # Anxiety-related
    "feeling_of_doom": [r"feeling of (?:impending )?doom", r"sense of doom"],
    "derealization": [r"derealization", r"unreal", r"detached"],
    "hyperventilation": [r"hyperventilation", r"rapid breathing", r"overbreathing"]
}

COMPREHENSIVE_PHYSICAL_EXAM = {
    # Cardiovascular
    "friction_rub": [r"pericardial friction rub", r"friction rub", r"three-component rub"],
    "murmur": [r"murmur", r"heart murmur", r"aortic regurgitation"],
    "s3_gallop": [r"s3 gallop", r"third heart sound"],
    "jvd": [r"jugular venous distension", r"jvd", r"elevated jvp"],

    # Respiratory
    "crackles": [r"crackles", r"rales", r"fine crackles", r"coarse crackles"],
    "wheeze": [r"wheeze", r"wheezing", r"expiratory wheeze"],
    "absent_breath_sounds": [r"absent breath sounds", r"decreased breath sounds"],
    "dullness": [r"dullness to percussion", r"dull percussion"],
    "hyperresonant": [r"hyperresonant", r"increased resonance"],

    # Chest wall
    "chest_wall_tenderness": [r"chest wall tenderness", r"tender to palpation"],
    "costochondral_tenderness": [r"costochondral tenderness"],
    "reproducible": [r"reproducible", r"reproducible with palpation"],

    # Vascular
    "pulse_deficit": [r"pulse deficit", r"pulse differential"],
    "bp_differential": [r"blood pressure differential", r"bp differential"],

    # Extremities
    "leg_swelling": [r"leg swelling", r"peripheral edema", r"ankle swelling"],
    "calf_tenderness": [r"calf tenderness", r"homan", r"dorsiflex pain"]
}

COMPREHENSIVE_RED_FLAGS = {
    "unstable_vitals": [r"hypotension", r"shock", r"unstable", r"tachycardia >120"],
    "severe_symptoms": [r"worst pain of life", r"severe", r"excruciating", r"10/10"],
    "neurologic": [r"syncope", r"neurologic deficit", r"altered mental status"],
    "hemodynamic": [r"shock", r"hypotension", r"poor perfusion"],
    "respiratory_failure": [r"respiratory distress", r"hypoxia", r"cyanosis"],
    "high_risk_features": [r"new murmur", r"friction rub", r"widened mediastinum"]
}


class ComprehensiveClinicalParser:
    """Enhanced parser that extracts all relevant clinical features for chest pain diseases"""

    def __init__(self):
        self.all_patterns = {
            FeatureCategory.PAIN_CHARACTER: COMPREHENSIVE_PAIN_CHARACTER,
            FeatureCategory.PAIN_LOCATION: COMPREHENSIVE_PAIN_LOCATION,
            FeatureCategory.PAIN_TRIGGERS: COMPREHENSIVE_TRIGGERS,
            FeatureCategory.PAIN_RELIEF: COMPREHENSIVE_RELIEF,
            FeatureCategory.ASSOCIATED_SYMPTOMS: COMPREHENSIVE_ASSOCIATED_SYMPTOMS,
            FeatureCategory.PHYSICAL_EXAM: COMPREHENSIVE_PHYSICAL_EXAM,
            FeatureCategory.RED_FLAGS: COMPREHENSIVE_RED_FLAGS
        }

        # Map features to relevant diagnoses
        self.feature_diagnosis_map = self._build_feature_diagnosis_map()

    def _build_feature_diagnosis_map(self) -> Dict[str, List[str]]:
        """Map each feature to the diagnoses it's most relevant for"""
        mapping = {}

        # Pain character mappings
        mapping.update({
            "crushing": ["acs_mi"],
            "pressure": ["acs_mi"],
            "burning": ["gerd"],
            "sharp": ["pericarditis", "pneumothorax", "costochondritis", "anxiety"],
            "tearing": ["aortic_dissection"],
            "pleuritic": ["pericarditis", "pe", "pneumothorax"]
        })

        # Symptom mappings
        mapping.update({
            "diaphoresis": ["acs_mi"],
            "regurgitation": ["gerd"],
            "dyspnea": ["acs_mi", "pe", "pneumothorax", "pneumonia"],
            "hemoptysis": ["pe"],
            "palpitations": ["anxiety", "acs_mi"],
            "feeling_of_doom": ["anxiety"],
            "fever": ["pneumonia", "pericarditis"]
        })

        # Physical exam mappings
        mapping.update({
            "friction_rub": ["pericarditis"],
            "chest_wall_tenderness": ["costochondritis"],
            "absent_breath_sounds": ["pneumothorax"],
            "crackles": ["pneumonia"]
        })

        return mapping

    def parse_comprehensive_features(self, text: str) -> List[ClinicalFeature]:
        """Extract all comprehensive clinical features from text"""
        normalized_text = text.lower()
        features = []

        for category, patterns in self.all_patterns.items():
            category_features = self._extract_category_features(
                normalized_text, category, patterns
            )
            features.extend(category_features)

        # Add diagnosis relevance to each feature
        for feature in features:
            feature.diagnosis_relevance = self.feature_diagnosis_map.get(
                feature.feature_name, []
            )

        return features

    def _extract_category_features(
        self, text: str, category: FeatureCategory, patterns: Dict[str, List[str]]
    ) -> List[ClinicalFeature]:
        """Extract features for a specific category"""
        features = []

        for feature_name, pattern_list in patterns.items():
            for pattern in pattern_list:
                matches = list(re.finditer(pattern, text, re.IGNORECASE))
                for match in matches:
                    if _is_negated(text, match.start()):
                        continue

                    feature = ClinicalFeature(
                        category=category,
                        feature_name=feature_name,
                        text_span=match.group(0),
                        confidence=0.9  # Default high confidence for pattern matches
                    )
                    features.append(feature)

        return features

    def generate_missing_discriminators(
        self, extracted_features: List[ClinicalFeature],
        suspected_diagnoses: List[str]
    ) -> List[str]:
        """Identify missing discriminators that would help distinguish between diagnoses"""
        missing = []

        for diagnosis in suspected_diagnoses:
            if diagnosis in ALL_DISEASE_PATTERNS:
                disease_features = ALL_DISEASE_PATTERNS[diagnosis]

                # Check for missing key features
                for category, expected_features in disease_features.items():
                    found_features = [
                        f.feature_name for f in extracted_features
                        if f.category.value == category or category in f.category.value
                    ]

                    if not found_features:
                        if category == "pain_character":
                            missing.append(f"Pain character description for {diagnosis}")
                        elif category == "triggers":
                            missing.append(f"Pain triggers for {diagnosis}")
                        elif category == "relief":
                            missing.append(f"Pain relief factors for {diagnosis}")
                        elif category == "physical_exam":
                            missing.append(f"Physical examination findings for {diagnosis}")

        return list(set(missing))

    def assess_diagnostic_confidence(
        self, extracted_features: List[ClinicalFeature], diagnosis: str
    ) -> float:
        """Assess confidence for a specific diagnosis based on extracted features"""
        if diagnosis not in ALL_DISEASE_PATTERNS:
            return 0.0

        disease_features = ALL_DISEASE_PATTERNS[diagnosis]
        total_possible = sum(len(patterns) for patterns in disease_features.values())

        if total_possible == 0:
            return 0.0

        matching_features = [
            f for f in extracted_features
            if diagnosis in f.diagnosis_relevance
        ]

        confidence = len(matching_features) / min(total_possible, 10)  # Cap at 10 for normalization
        return min(confidence, 1.0)


def parse_comprehensive_case(input_text: str) -> Dict[str, Any]:
    """
    Parse a case using the comprehensive parser and return structured output
    compatible with the auditable output contract
    """
    parser = ComprehensiveClinicalParser()
    features = parser.parse_comprehensive_features(input_text)

    # Group features by category
    grouped_features = {}
    for category in FeatureCategory:
        grouped_features[category.value] = [
            {
                "feature": f.feature_name,
                "value": f.value,
                "confidence": f.confidence,
                "text_span": f.text_span,
                "diagnosis_relevance": f.diagnosis_relevance
            }
            for f in features if f.category == category
        ]

    # Generate suspected diagnoses based on features
    diagnosis_scores = {}
    all_diagnoses = list(ALL_DISEASE_PATTERNS.keys())

    for diagnosis in all_diagnoses:
        score = parser.assess_diagnostic_confidence(features, diagnosis)
        if score > 0.1:  # Only include if some evidence
            diagnosis_scores[diagnosis] = score

    # Generate missing discriminators
    top_diagnoses = sorted(diagnosis_scores.keys(),
                          key=lambda x: diagnosis_scores[x],
                          reverse=True)[:3]

    missing_discriminators = parser.generate_missing_discriminators(
        features, top_diagnoses
    )

    return {
        "parsed_features": grouped_features,
        "suspected_diagnoses": diagnosis_scores,
        "missing_discriminators": missing_discriminators,
        "total_features_found": len(features),
        "feature_coverage": len(features) / 50  # Rough estimate of comprehensive coverage
    }