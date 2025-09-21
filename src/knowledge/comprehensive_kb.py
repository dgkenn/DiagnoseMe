#!/usr/bin/env python3
"""
Comprehensive Knowledge Base Integration
Incorporates the structured feature catalog and diagnosis profiles for chest pain
"""

import re
from typing import Dict, List, Set, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class FeatureMatch:
    feature_id: str
    category: str
    matched_values: List[str]
    confidence: float
    text_spans: List[str]
    diagnosis_relevance: List[str]


@dataclass
class DiagnosisProfile:
    dx_name: str
    synonyms: List[str]
    red_flag: bool
    hallmark_features: List[Dict]
    discriminators: List[Dict]
    supportive_positive: List[Dict]
    supportive_negative: List[Dict]
    key_tests: List[str]
    common_mimics: List[str]


class ComprehensiveKnowledgeBase:
    """
    Structured knowledge base for adult chest pain diagnosis
    Based on implementation-ready catalog with normalized features
    """

    def __init__(self):
        self.feature_patterns = self._build_feature_patterns()
        self.diagnosis_profiles = self._build_diagnosis_profiles()
        self.feature_id_map = self._build_feature_id_mapping()

    def _build_feature_patterns(self) -> Dict[str, Dict]:
        """Build comprehensive pattern matching for all features"""

        patterns = {
            # HPI Core Features
            "hpi.onset": {
                "sudden_seconds": [r"sudden(?:ly)?", r"instantaneous", r"immediately", r"all at once"],
                "sudden_minutes": [r"sudden onset", r"acute onset", r"came on suddenly"],
                "acute_hours": [r"developed over hours", r"over the past few hours", r"gradual over hours"],
                "subacute_days": [r"over (?:the past )?(?:few )?days", r"gradual over days"],
                "chronic_weeks": [r"weeks?", r"for weeks", r"chronic"],
                "chronic_months": [r"months?", r"for months", r"long.?standing"],
                "intermittent": [r"comes and goes", r"on and off", r"intermittent"]
            },

            "hpi.timing_pattern": {
                "constant": [r"constant", r"continuous", r"persistent", r"doesn't go away"],
                "intermittent": [r"intermittent", r"comes and goes", r"episodic"],
                "crescendo": [r"getting worse", r"increasing", r"crescendo"],
                "waxing_waning": [r"waxing and waning", r"varies", r"fluctuates"],
                "nocturnal": [r"at night", r"nighttime", r"nocturnal", r"wakes from sleep"],
                "morning": [r"in the morning", r"upon waking"],
                "exertional_timing": [r"with exertion", r"during exercise", r"when active"],
                "postprandial": [r"after eating", r"after meals", r"postprandial"],
                "rest_only": [r"at rest", r"while resting", r"when sitting"],
                "awakening_from_sleep": [r"woke up with", r"awakened by"]
            },

            "hpi.location": {
                "retrosternal": [r"retrosternal", r"behind (?:the )?breast ?bone", r"behind sternum"],
                "left_chest": [r"left chest", r"left side", r"left.?sided"],
                "right_chest": [r"right chest", r"right side", r"right.?sided"],
                "substernal": [r"substernal", r"under (?:the )?breast ?bone"],
                "epigastric": [r"epigastric", r"upper abdomen", r"stomach area", r"pit of stomach"],
                "diffuse": [r"all over", r"diffuse", r"entire chest", r"widespread"],
                "inframammary": [r"under (?:the )?breast", r"inframammary"],
                "back_interscapular": [r"between (?:the )?shoulder blades", r"interscapular", r"mid.?back"],
                "jaw": [r"jaw", r"mandible"],
                "throat": [r"throat", r"neck"]
            },

            "hpi.radiation": {
                "left_arm": [r"(?:radiat(?:es|ing)|goes) to (?:the )?left arm", r"left arm pain"],
                "right_arm": [r"(?:radiat(?:es|ing)|goes) to (?:the )?right arm", r"right arm pain"],
                "bilateral_arms": [r"both arms", r"bilateral arms"],
                "jaw": [r"(?:radiat(?:es|ing)|goes) to (?:the )?jaw", r"jaw pain"],
                "neck": [r"(?:radiat(?:es|ing)|goes) to (?:the )?neck", r"neck pain"],
                "back": [r"(?:radiat(?:es|ing)|goes) to (?:the )?back", r"back pain"],
                "between_scapulae": [r"between (?:the )?shoulder blades", r"interscapular"],
                "shoulder_left": [r"left shoulder"],
                "shoulder_right": [r"right shoulder"],
                "epigastrium": [r"(?:radiat(?:es|ing)|goes) to (?:the )?(?:upper )?abdomen"],
                "none": [r"no radiation", r"doesn't radiate", r"localized"]
            },

            "hpi.character": {
                "pressure": [r"pressure", r"pressing", r"heavy pressure"],
                "tightness": [r"tight(?:ness)?", r"tight feeling", r"constricting"],
                "squeezing": [r"squeezing", r"being squeezed"],
                "heaviness": [r"heavy", r"heaviness", r"weight on chest"],
                "burning": [r"burning", r"burn(?:s|ing)"],
                "stabbing": [r"stabbing", r"stabbed", r"knife.?like"],
                "sharp": [r"sharp", r"cutting"],
                "tearing": [r"tearing", r"ripping", r"being torn"],
                "pleuritic": [r"pleuritic", r"worse with (?:deep )?breath", r"with inspiration"],
                "aching": [r"aching", r"dull ache"],
                "cramping": [r"cramping", r"cramp.?like"],
                "fullness": [r"fullness", r"full feeling"],
                "indigestion_like": [r"like indigestion", r"heartburn.?like"],
                "reproducible_tenderness": [r"reproducible", r"tender to touch", r"with palpation"],
                "positional": [r"positional", r"position.?related", r"depends on position"],
                "explosive": [r"explosive", r"worst pain", r"excruciating"]
            },

            "hpi.triggers": {
                "exertion": [r"exertion", r"exercise", r"physical activity", r"walking", r"stairs"],
                "cold_weather": [r"cold weather", r"cold air", r"in the cold"],
                "emotional_stress": [r"stress", r"emotional", r"anxiety", r"upset"],
                "heavy_meal": [r"after eating", r"heavy meal", r"large meal"],
                "alcohol": [r"alcohol", r"drinking", r"after drinks"],
                "recumbency": [r"lying down", r"lying flat", r"when supine"],
                "inspiration": [r"deep breath", r"breathing in", r"inspiration"],
                "coughing": [r"cough", r"when coughing"],
                "swallowing": [r"swallowing", r"when swallowing"],
                "vomiting": [r"vomiting", r"throwing up", r"after vomiting"],
                "movement_torso": [r"movement", r"turning", r"twisting"],
                "palpation": [r"touch", r"pressing", r"palpation"],
                "cocaine_use": [r"cocaine", r"stimulant", r"drug use"],
                "recent_surgery": [r"recent surgery", r"after surgery"],
                "immobilization": [r"immobilized", r"bed rest", r"prolonged sitting"],
                "long_travel": [r"long flight", r"travel", r"sitting for hours"]
            },

            "hpi.relieving": {
                "rest": [r"rest", r"resting", r"stopping activity"],
                "nitroglycerin": [r"nitroglycerin", r"nitro", r"sublingual nitro"],
                "antacids": [r"antacids", r"tums", r"mylanta", r"maalox"],
                "antacid_relief": [r"improved.{0,20}antacid", r"better.{0,20}antacid", r"antacid.{0,20}improve", r"antacid.{0,20}better", r"antacid.{0,20}relief"],
                "leaning_forward": [r"leaning forward", r"sitting forward", r"bending forward"],
                "sitting_up": [r"sitting up", r"upright", r"sitting"],
                "heat": [r"heat", r"warm compress", r"heating pad"],
                "nsaids": [r"ibuprofen", r"advil", r"nsaids", r"anti.?inflammatory"],
                "no_relief": [r"nothing helps", r"no relief", r"unrelieved"]
            },

            "hpi.associated": {
                "diaphoresis": [r"diaphoresis", r"sweating", r"sweaty", r"perspiring"],
                "dyspnea": [r"shortness of breath", r"dyspnea", r"difficulty breathing", r"sob"],
                "orthopnea": [r"orthopnea", r"can't lie flat", r"need pillows"],
                "pnd": [r"paroxysmal nocturnal dyspnea", r"pnd", r"wake up breathless"],
                "palpitations": [r"palpitations", r"heart racing", r"heart pounding"],
                "syncope": [r"syncope", r"passed out", r"fainted", r"lost consciousness"],
                "presyncope": [r"lightheaded", r"dizzy", r"near fainting"],
                "cough": [r"cough", r"coughing"],
                "hemoptysis": [r"hemoptysis", r"cough(?:ing)? up blood", r"bloody sputum"],
                "fever": [r"fever", r"febrile", r"temperature"],
                "chills": [r"chills", r"shaking", r"rigors"],
                "nausea": [r"nausea", r"nauseated", r"sick to stomach"],
                "vomiting": [r"vomiting", r"threw up", r"emesis"],
                "regurgitation": [r"regurgitation", r"food coming up"],
                "heartburn": [r"heartburn", r"acid reflux"],
                "anxiety": [r"anxiety", r"anxious", r"worried"],
                "sense_of_doom": [r"sense of (?:impending )?doom", r"feeling of doom"],
                "fatigue": [r"fatigue", r"tired", r"weakness"]
            },

            # Risk factors
            "risk.cv": {
                "htn": [r"hypertension", r"high blood pressure", r"htn"],
                "hld": [r"hyperlipidemia", r"high cholesterol", r"hld"],
                "dm": [r"diabetes", r"diabetic", r"dm"],
                "tobacco_current": [r"smoker", r"smoking", r"tobacco"],
                "tobacco_former": [r"former smoker", r"ex.?smoker", r"quit smoking"],
                "fh_premature_cad": [r"family history.+(?:heart attack|cad)", r"premature cad"],
                "obesity": [r"obese", r"obesity", r"overweight"],
                "known_cad": [r"coronary artery disease", r"cad", r"heart disease"]
            },

            "risk.vte": {
                "surgery_30d": [r"recent surgery", r"surgery", r"operation"],
                "immobilization_3d": [r"immobilized", r"bed rest", r"immobile"],
                "estrogen": [r"birth control", r"estrogen", r"oral contraceptive"],
                "pregnancy_postpartum": [r"pregnant", r"pregnancy", r"postpartum"],
                "prior_vte": [r"prior (?:dvt|pe)", r"blood clot", r"previous clot"],
                "long_flight": [r"long flight", r"airplane", r"travel"],
                "active_cancer": [r"cancer", r"malignancy", r"chemotherapy"]
            },

            # Physical exam findings
            "exam.chest_wall": {
                "tender_reproducible": [r"tender", r"reproducible", r"tender to palpation"],
                "crepitus_subq_emphysema": [r"crepitus", r"subcutaneous emphysema"],
                "rash_vesicular_dermatomal": [r"rash", r"vesicular", r"shingles", r"zoster"]
            },

            "exam.heart": {
                "pericardial_rub": [r"pericardial friction rub", r"friction rub", r"rub"],
                "new_murmur_mr": [r"new murmur", r"mitral regurgitation", r"mr"],
                "aortic_regurg_diastolic": [r"aortic regurgitation", r"diastolic murmur"],
                "s3": [r"s3", r"third heart sound", r"gallop"],
                "s4": [r"s4", r"fourth heart sound"]
            },

            "exam.lungs": {
                "decreased_breath_sounds_unilateral": [r"decreased breath sounds", r"absent breath sounds"],
                "wheeze": [r"wheeze", r"wheezing"],
                "crackles": [r"crackles", r"rales"],
                "dullness_to_percussion": [r"dull", r"dullness to percussion"]
            },

            # ECG findings
            "ecg.ste_leads": {
                "II": [r"lead II", r"inferior leads"],
                "III": [r"lead III", r"inferior leads"],
                "aVF": [r"lead aVF", r"inferior leads"],
                "V1": [r"lead V1", r"anterior leads"],
                "V2": [r"lead V2", r"anterior leads"],
                "V3": [r"lead V3", r"anterior leads"],
                "V4": [r"lead V4", r"anterior leads"],
                "V5": [r"lead V5", r"lateral leads"],
                "V6": [r"lead V6", r"lateral leads"]
            }
        }

        return patterns

    def _build_diagnosis_profiles(self) -> List[DiagnosisProfile]:
        """Build structured diagnosis profiles from the knowledge base"""

        profiles = [
            DiagnosisProfile(
                dx_name="Acute Coronary Syndrome / MI",
                synonyms=["MI", "myocardial_infarction", "ACS", "heart_attack", "STEMI", "NSTEMI"],
                red_flag=True,
                hallmark_features=[
                    {"id": "hpi.character", "expect_any": ["pressure", "tightness", "squeezing", "heaviness"]},
                    {"id": "hpi.triggers", "expect_any": ["exertion", "emotional_stress"]},
                    {"id": "hpi.radiation", "expect_any": ["left_arm", "jaw", "neck"]},
                    {"id": "labs.trop_delta_pos", "expect": True}
                ],
                discriminators=[
                    {"id": "ecg.ste_leads", "expect_any": ["II", "III", "aVF"], "note": "inferior STEMI"},
                    {"id": "ecg.ste_leads", "expect_any": ["V1", "V2", "V3", "V4"], "note": "anterior STEMI"},
                    {"id": "hpi.relieving", "expect": "rest", "note": "partial relief with rest"}
                ],
                supportive_positive=[
                    {"id": "risk.cv", "expect_any": ["htn", "hld", "dm", "tobacco_current", "known_cad"]},
                    {"id": "exam.heart", "expect_any": ["new_murmur_mr", "s4"]}
                ],
                supportive_negative=[
                    {"id": "hpi.character", "avoid_any": ["pleuritic", "sharp", "tearing", "reproducible_tenderness"]},
                    {"id": "hpi.relieving", "avoid": "leaning_forward"}
                ],
                key_tests=["ecg", "serial_troponins", "echo_for_rwma"],
                common_mimics=["Pericarditis", "GERD", "Anxiety", "Costochondritis"]
            ),

            DiagnosisProfile(
                dx_name="Aortic Dissection",
                synonyms=["dissection", "acute_aortic_syndrome"],
                red_flag=True,
                hallmark_features=[
                    {"id": "hpi.character", "expect_any": ["tearing", "ripping", "explosive"]},
                    {"id": "hpi.location", "expect_any": ["retrosternal", "back_interscapular"]},
                    {"id": "hpi.onset", "expect_any": ["sudden_seconds", "sudden_minutes"]}
                ],
                discriminators=[
                    {"id": "exam.heart", "expect_any": ["aortic_regurg_diastolic"]},
                    {"id": "img.cta_aorta", "expect_any": ["intimal_flap", "intramural_hematoma"]}
                ],
                supportive_positive=[
                    {"id": "risk.aorta", "expect_any": ["marfan", "severe_htn", "cocaine_use"]}
                ],
                supportive_negative=[
                    {"id": "hpi.character", "avoid_any": ["reproducible_tenderness"]}
                ],
                key_tests=["cta_aorta", "tee_if_unstable"],
                common_mimics=["MI", "PE", "MSK", "GERD"]
            ),

            DiagnosisProfile(
                dx_name="Pulmonary Embolism",
                synonyms=["PE", "thromboembolism"],
                red_flag=True,
                hallmark_features=[
                    {"id": "hpi.character", "expect_any": ["pleuritic"]},
                    {"id": "hpi.associated", "expect_any": ["dyspnea", "hemoptysis"]}
                ],
                discriminators=[
                    {"id": "risk.vte", "expect_any": ["surgery_30d", "immobilization_3d", "prior_vte", "active_cancer"]},
                    {"id": "exam.ext", "expect_any": ["unilateral_leg_swelling"]}
                ],
                supportive_positive=[
                    {"id": "labs.ddimer", "expect_high": True},
                    {"id": "vitals.spo2", "expect_low": True}
                ],
                supportive_negative=[
                    {"id": "hpi.character", "avoid_any": ["reproducible_tenderness"]}
                ],
                key_tests=["wells_score", "d_dimer", "ctpa"],
                common_mimics=["Pleurisy", "Pneumonia", "Pneumothorax", "MI"]
            ),

            DiagnosisProfile(
                dx_name="Pericarditis/Myopericarditis",
                synonyms=["pericarditis", "myopericarditis"],
                red_flag=True,
                hallmark_features=[
                    {"id": "hpi.character", "expect_any": ["pleuritic", "positional"]},
                    {"id": "hpi.relieving", "expect": "leaning_forward"}
                ],
                discriminators=[
                    {"id": "ecg.diffuse_ste", "expect": True},
                    {"id": "ecg.pr_depression", "expect": True},
                    {"id": "exam.heart", "expect_any": ["pericardial_rub"]}
                ],
                supportive_positive=[
                    {"id": "hpi.context", "expect_any": ["viral_illness", "recent_covid"]}
                ],
                supportive_negative=[
                    {"id": "ecg.reciprocal", "avoid": True}
                ],
                key_tests=["ecg", "crp_esr", "echo"],
                common_mimics=["MI", "Pleurisy", "Pneumonia"]
            ),

            DiagnosisProfile(
                dx_name="GERD/Esophagitis",
                synonyms=["gerd", "reflux", "heartburn"],
                red_flag=False,
                hallmark_features=[
                    {"id": "hpi.character", "expect_any": ["burning", "indigestion_like"]},
                    {"id": "hpi.triggers", "expect_any": ["postprandial", "recumbency"]},
                    {"id": "hpi.relieving", "expect_any": ["antacids", "antacid_relief"]}
                ],
                discriminators=[
                    {"id": "hpi.radiation", "expect_any": ["throat", "epigastrium"]},
                    {"id": "associated.symptoms", "expect_any": ["heartburn", "regurgitation"]}
                ],
                supportive_positive=[
                    {"id": "risk.gi", "expect_any": ["gerd_history"]}
                ],
                supportive_negative=[
                    {"id": "hpi.character", "avoid_any": ["tearing", "pleuritic"]},
                    {"id": "labs.trop_delta_pos", "avoid": True}
                ],
                key_tests=["ppi_trial", "consider_endoscopy_if_alarm"],
                common_mimics=["MI", "Esophageal_spasm", "Anxiety"]
            ),

            DiagnosisProfile(
                dx_name="Costochondritis/MSK chest wall pain",
                synonyms=["costochondritis", "chest_wall_pain", "msk_pain"],
                red_flag=False,
                hallmark_features=[
                    {"id": "exam.chest_wall", "expect_any": ["tender_reproducible"]},
                    {"id": "hpi.triggers", "expect_any": ["movement_torso", "palpation"]}
                ],
                discriminators=[
                    {"id": "hpi.character", "expect_any": ["sharp", "reproducible_tenderness"]}
                ],
                supportive_positive=[
                    {"id": "risk.msk", "expect_any": ["recent_weightlifting", "trauma"]}
                ],
                supportive_negative=[
                    {"id": "labs.trop_delta_pos", "avoid": True},
                    {"id": "ecg.ste_leads", "avoid_any": ["I", "II", "III"]}
                ],
                key_tests=["none_required", "nsaids_trial"],
                common_mimics=["MI", "Pericarditis", "Pneumonia"]
            ),

            DiagnosisProfile(
                dx_name="Anxiety/Panic",
                synonyms=["panic_disorder", "anxiety"],
                red_flag=False,
                hallmark_features=[
                    {"id": "hpi.associated", "expect_any": ["sense_of_doom", "palpitations"]},
                    {"id": "hpi.timing_pattern", "expect_any": ["intermittent", "sudden_minutes"]}
                ],
                discriminators=[
                    {"id": "risk.psych", "expect_any": ["panic_disorder", "anxiety_disorder"]}
                ],
                supportive_positive=[
                    {"id": "hpi.triggers", "expect_any": ["emotional_stress"]}
                ],
                supportive_negative=[
                    {"id": "labs.trop_delta_pos", "avoid": True},
                    {"id": "ecg.ste_leads", "avoid_any": ["I", "II", "III"]}
                ],
                key_tests=["screening_tools", "rule_out_organic_first"],
                common_mimics=["MI", "PE", "Arrhythmia"]
            )
        ]

        return profiles

    def _build_feature_id_mapping(self) -> Dict[str, str]:
        """Map feature IDs to human-readable names"""
        return {
            "hpi.onset": "Pain Onset",
            "hpi.timing_pattern": "Timing Pattern",
            "hpi.location": "Pain Location",
            "hpi.radiation": "Pain Radiation",
            "hpi.character": "Pain Character",
            "hpi.triggers": "Pain Triggers",
            "hpi.relieving": "Relieving Factors",
            "hpi.associated": "Associated Symptoms",
            "risk.cv": "Cardiovascular Risk Factors",
            "risk.vte": "VTE Risk Factors",
            "exam.chest_wall": "Chest Wall Exam",
            "exam.heart": "Cardiac Exam",
            "exam.lungs": "Pulmonary Exam",
            "ecg.ste_leads": "ECG ST Elevation"
        }

    def extract_features(self, text: str) -> List[FeatureMatch]:
        """Extract structured features from clinical text"""
        normalized_text = text.lower()
        features = []

        for feature_id, value_patterns in self.feature_patterns.items():
            category = feature_id.split('.')[0]

            for value, patterns in value_patterns.items():
                for pattern in patterns:
                    matches = list(re.finditer(pattern, normalized_text, re.IGNORECASE))

                    if matches:
                        # Check for negation
                        negated = self._is_negated(normalized_text, matches[0].start())

                        if not negated:
                            text_spans = [match.group(0) for match in matches]

                            # Get diagnosis relevance
                            diagnosis_relevance = self._get_diagnosis_relevance(feature_id, value)

                            feature = FeatureMatch(
                                feature_id=feature_id,
                                category=category,
                                matched_values=[value],
                                confidence=0.9,  # High confidence for pattern matches
                                text_spans=text_spans,
                                diagnosis_relevance=diagnosis_relevance
                            )
                            features.append(feature)

        return features

    def _is_negated(self, text: str, match_start: int) -> bool:
        """Check if a feature match is negated"""
        negation_terms = ["no", "not", "denies", "denied", "without", "negative", "absence of"]

        # Look in a window before the match
        window_start = max(0, match_start - 50)
        window = text[window_start:match_start]

        return any(term in window for term in negation_terms)

    def _get_diagnosis_relevance(self, feature_id: str, value: str) -> List[str]:
        """Get which diagnoses are relevant for a specific feature-value pair"""
        relevant_diagnoses = []

        for profile in self.diagnosis_profiles:
            # Check hallmark features
            for feature in profile.hallmark_features:
                if feature.get("id") == feature_id:
                    if "expect_any" in feature and value in feature["expect_any"]:
                        relevant_diagnoses.append(profile.dx_name)
                    elif feature.get("expect") == value:
                        relevant_diagnoses.append(profile.dx_name)

            # Check discriminators
            for feature in profile.discriminators:
                if feature.get("id") == feature_id:
                    if "expect_any" in feature and value in feature["expect_any"]:
                        relevant_diagnoses.append(profile.dx_name)
                    elif feature.get("expect") == value:
                        relevant_diagnoses.append(profile.dx_name)

        return relevant_diagnoses

    def get_diagnosis_profile(self, diagnosis_name: str) -> Optional[DiagnosisProfile]:
        """Get diagnosis profile by name or synonym"""
        for profile in self.diagnosis_profiles:
            if (diagnosis_name.lower() == profile.dx_name.lower() or
                any(syn.lower() == diagnosis_name.lower() for syn in profile.synonyms)):
                return profile
        return None

    def assess_diagnosis_fit(self, features: List[FeatureMatch], diagnosis_name: str) -> Dict[str, Any]:
        """Assess how well extracted features fit a diagnosis"""
        profile = self.get_diagnosis_profile(diagnosis_name)
        if not profile:
            return {"fit_score": 0.0, "missing_hallmarks": [], "present_discriminators": []}

        # Check hallmark features
        hallmark_score = 0
        missing_hallmarks = []
        for hallmark in profile.hallmark_features:
            feature_id = hallmark["id"]
            found = any(f.feature_id == feature_id for f in features)
            if found:
                hallmark_score += 1
            else:
                missing_hallmarks.append(self.feature_id_map.get(feature_id, feature_id))

        # Check discriminators
        discriminator_score = 0
        present_discriminators = []
        for discriminator in profile.discriminators:
            feature_id = discriminator["id"]
            found = any(f.feature_id == feature_id for f in features)
            if found:
                discriminator_score += 1
                present_discriminators.append(self.feature_id_map.get(feature_id, feature_id))

        # Calculate overall fit score
        total_hallmarks = len(profile.hallmark_features)
        total_discriminators = len(profile.discriminators)

        hallmark_weight = 0.7
        discriminator_weight = 0.3

        hallmark_ratio = hallmark_score / total_hallmarks if total_hallmarks > 0 else 0
        discriminator_ratio = discriminator_score / total_discriminators if total_discriminators > 0 else 0

        fit_score = (hallmark_weight * hallmark_ratio + discriminator_weight * discriminator_ratio)

        return {
            "fit_score": fit_score,
            "hallmark_score": f"{hallmark_score}/{total_hallmarks}",
            "discriminator_score": f"{discriminator_score}/{total_discriminators}",
            "missing_hallmarks": missing_hallmarks,
            "present_discriminators": present_discriminators,
            "red_flag": profile.red_flag
        }

    def get_missing_discriminators(self, features: List[FeatureMatch],
                                 top_diagnoses: List[str]) -> List[str]:
        """Get missing discriminators for top differential diagnoses"""
        missing = []

        for diagnosis in top_diagnoses:
            profile = self.get_diagnosis_profile(diagnosis)
            if not profile:
                continue

            for discriminator in profile.discriminators:
                feature_id = discriminator["id"]
                found = any(f.feature_id == feature_id for f in features)

                if not found:
                    feature_name = self.feature_id_map.get(feature_id, feature_id)
                    missing_item = f"{feature_name} for {diagnosis}"
                    if missing_item not in missing:
                        missing.append(missing_item)

        return missing[:10]  # Limit to top 10 missing discriminators