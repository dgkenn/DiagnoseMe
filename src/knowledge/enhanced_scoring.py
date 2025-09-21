#!/usr/bin/env python3
"""
Enhanced Scoring System for Chest Pain Differential Diagnosis
Implements specific scoring rules for GERD, PE, Costochondritis, and Aortic Dissection
"""

import re
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum


class FeatureStrength(Enum):
    PATHOGNOMONIC = 1.5
    STRONG = 1.0
    MODERATE = 0.6
    WEAK = 0.3
    CONTRADICTION = -1.0


@dataclass
class FeatureMatch:
    feature_id: str
    matched_text: str
    strength: FeatureStrength
    diagnosis: str
    rationale: str


@dataclass
class DiagnosisAudit:
    diagnosis: str
    total_score: float
    features_matched: List[FeatureMatch]
    contradictions: List[FeatureMatch]
    final_rationale: str


class EnhancedScorer:
    """Enhanced scoring system with specific rules for problematic diagnoses"""

    def __init__(self):
        self.scoring_patterns = self._build_scoring_patterns()

    def _build_scoring_patterns(self) -> Dict[str, Dict]:
        """Build enhanced scoring patterns for each diagnosis"""

        return {
            "gerd": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic features
                    {"pattern": r"(improves|better).*with.*antacid", "id": "antacid_response", "rationale": "Pathognomonic - antacid response confirms GERD"},
                    {"pattern": r"(relieved?|improved?|better)\s+(by|with)\s+(antacid|tums|maalox)", "id": "antacid_relief", "rationale": "Pathognomonic - relief with antacids"},
                    {"pattern": r"relief\s+with\s+(antacid|tums|maalox)", "id": "antacid_relief_simple", "rationale": "Pathognomonic - relief with antacids"}
                ],
                "strong_signals": [
                    # +1.0 each
                    {"pattern": r"heartburn", "id": "heartburn", "rationale": "Classic GERD symptom"},
                    {"pattern": r"burning.*pain", "id": "burning_pain", "rationale": "Burning pain characteristic of GERD"},
                    {"pattern": r"retrosternal.*pain", "id": "retrosternal_pain", "rationale": "Retrosternal pain pattern"},
                    {"pattern": r"burning\s+chest\s+pain", "id": "burning_chest", "rationale": "Characteristic burning chest pain"},
                    {"pattern": r"retrosternal\s+burning", "id": "retrosternal_burn", "rationale": "Retrosternal burning pattern"},
                    {"pattern": r"acid\s+taste", "id": "acid_taste", "rationale": "Acid regurgitation"},
                    {"pattern": r"regurgitation", "id": "regurgitation", "rationale": "Gastric content regurgitation"},
                    {"pattern": r"water\s+brash", "id": "water_brash", "rationale": "Water brash (sudden salivation)"},
                    {"pattern": r"(improves|better)\s+on\s+(omeprazole|famotidine|ppi)", "id": "ppi_relief", "rationale": "Response to acid suppression"},
                    # Positional/meal triggers
                    {"pattern": r"after.*meal", "id": "after_meal", "rationale": "Post-meal symptoms typical of GERD"},
                    {"pattern": r"(post.?prandial|after\s+(eating|meals?))", "id": "postprandial", "rationale": "Post-meal symptoms typical of GERD"},
                    {"pattern": r"worse\s+(at\s+night|when\s+(lying|supine))", "id": "positional", "rationale": "Worse when recumbent"}
                ],
                "moderate_signals": [
                    # +0.6 each
                    {"pattern": r"(recurrent|chronic|history\s+of)\s+(heartburn|reflux|gerd)", "id": "gerd_history", "rationale": "Established GERD history"},
                    {"pattern": r"(bitter|sour)\s+taste", "id": "taste_symptoms", "rationale": "Acid reflux taste symptoms"},
                    {"pattern": r"nocturnal\s+cough", "id": "nocturnal_cough", "rationale": "Reflux-induced cough"},
                    {"pattern": r"hoarseness", "id": "hoarseness", "rationale": "Laryngeal reflux symptom"}
                ],
                "contradictions": [
                    # -1.0 each
                    {"pattern": r"exertional.+(better|relieved)\s+with\s+rest", "id": "exertional_pattern", "rationale": "Exertional pattern suggests ACS"},
                    {"pattern": r"diaphoresis", "id": "diaphoresis", "rationale": "Diaphoresis suggests ACS"},
                    {"pattern": r"radiat(es?|ing)\s+to\s+(arm|jaw)", "id": "radiation", "rationale": "Radiation to arm/jaw suggests ACS"},
                    {"pattern": r"troponin\s+(positive|elevated)", "id": "troponin", "rationale": "Elevated troponin indicates myocardial injury"},
                    {"pattern": r"ecg.+(changes|st.+(elevation|depression))", "id": "ecg_changes", "rationale": "ECG changes suggest ACS"}
                ]
            },

            "pe": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic combinations
                    {"pattern": r"(?=.*dyspnea)(?=.*leg\s+swelling)(?=.*(flight|travel))", "id": "triad_dyspnea_leg_travel", "rationale": "Pathognomonic - dyspnea + leg swelling + travel"},
                    {"pattern": r"(?=.*sudden.*dyspnea)(?=.*unilateral.*leg)", "id": "sudden_dyspnea_unilateral_leg", "rationale": "Pathognomonic - sudden dyspnea with unilateral leg findings"},
                    {"pattern": r"sudden.*severe.*dyspnea.*(leg|dvt|travel)", "id": "severe_dyspnea_vte_context", "rationale": "Pathognomonic - severe dyspnea in VTE context"}
                ],
                "strong_signals": [
                    # +1.0 each
                    {"pattern": r"unilateral\s+leg\s+swelling", "id": "unilateral_leg_swelling", "rationale": "Unilateral leg swelling suggests DVT/PE"},
                    {"pattern": r"pleuritic.+(pain|chest)", "id": "pleuritic", "rationale": "Pleuritic chest pain characteristic of PE"},
                    {"pattern": r"(worse|sharp)\s+with\s+(deep\s+breath|inspiration)", "id": "pleuritic_breath", "rationale": "Pain with inspiration suggests pleural irritation"},
                    {"pattern": r"hr\s+\d*1\d\d|heart\s+rate\s+\d*1\d\d|tachycardia", "id": "tachycardia", "rationale": "Tachycardia >100 suggests PE"},
                    {"pattern": r"(hypoxemia|spo2\s+\d{1,2}|oxygen\s+sat.*9[0-4])", "id": "hypoxemia", "rationale": "Hypoxemia suggests respiratory compromise"},
                    {"pattern": r"(sudden|unexplained)\s+dyspnea", "id": "sudden_dyspnea", "rationale": "Sudden dyspnea classic for PE"},
                    {"pattern": r"severe.*dyspnea", "id": "severe_dyspnea", "rationale": "Severe dyspnea suggests significant PE"},
                    {"pattern": r"hemoptysis", "id": "hemoptysis", "rationale": "Hemoptysis is specific for PE"}
                ],
                "risk_factors": [
                    # +0.6 each
                    {"pattern": r"(recent\s+surgery|post.?op|postoperative)", "id": "surgery", "rationale": "Recent surgery major PE risk factor"},
                    {"pattern": r"(immobilization|casting|bed\s+rest)", "id": "immobilization", "rationale": "Immobilization promotes venous stasis"},
                    {"pattern": r"(long.haul|flight|travel)", "id": "travel", "rationale": "Long travel increases VTE risk"},
                    {"pattern": r"(cancer|chemotherapy|malignancy)", "id": "cancer", "rationale": "Cancer is major PE risk factor"},
                    {"pattern": r"(pregnancy|postpartum)", "id": "pregnancy", "rationale": "Pregnancy increases clotting risk"},
                    {"pattern": r"(estrogen|ocp|oral\s+contraceptive)", "id": "estrogen", "rationale": "Estrogen increases clotting risk"},
                    {"pattern": r"(prior|history).+(dvt|pe|clot)", "id": "prior_vte", "rationale": "Prior VTE is strong risk factor"},
                    {"pattern": r"thrombophilia", "id": "thrombophilia", "rationale": "Inherited clotting disorder"}
                ],
                "contradictions": [
                    {"pattern": r"obvious\s+pneumonia", "id": "pneumonia", "rationale": "Clear alternative explains symptoms"},
                    {"pattern": r"complete\s+antacid\s+response", "id": "gerd_response", "rationale": "GERD response excludes PE"}
                ]
            },

            "costochondritis": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for costochondritis/MSK
                    {"pattern": r"(reproduced|triggered)\s+with\s+palpation", "id": "reproduced_palpation", "rationale": "Pathognomonic - reproducible with palpation"},
                    {"pattern": r"tender\s+over\s+(costochondral|parasternal)", "id": "tender_costochondral", "rationale": "Pathognomonic - costochondral junction tenderness"},
                    {"pattern": r"pain\s+reproducible\s+with\s+(palpation|pressure|pressing)", "id": "pain_reproducible", "rationale": "Pathognomonic - reproducible chest wall pain"},
                    {"pattern": r"(pressing|pressure|palpation).+(reproduces|recreates).+(exact\s+)?pain", "id": "pressure_reproduces_pain", "rationale": "Pathognomonic - pressure reproduces exact pain"}
                ],
                "strong_signals": [
                    # +1.0 each
                    {"pattern": r"reproducible\s+(with\s+(palpation|pressure)|chest\s+wall\s+tenderness)", "id": "reproducible_palpation", "rationale": "Reproducible chest wall pain"},
                    {"pattern": r"(pressing|pushing)\s+on.+area\s+hurts", "id": "pressing_hurts", "rationale": "Chest wall tenderness"},
                    {"pattern": r"tender\s+to\s+touch", "id": "tender_touch", "rationale": "Localized chest wall tenderness"},
                    {"pattern": r"chest\s+wall\s+tenderness", "id": "chest_wall_tenderness", "rationale": "Direct chest wall tenderness"},
                    {"pattern": r"(hurts|pain)\s+(to\s+)?(twist|lift|reach)", "id": "movement_pain", "rationale": "Pain with movement suggests MSK"},
                    {"pattern": r"pain\s+with\s+(arm\s+movement|deep\s+stretch)", "id": "arm_movement", "rationale": "Pain with arm movement indicates MSK"},
                    {"pattern": r"(tender|pain).+(costochondral|sternal\s+border)", "id": "costochondral", "rationale": "Costochondral junction tenderness"},
                    # Movement triggers
                    {"pattern": r"worse\s+with\s+(push.ups|lifting|coughing|sneezing)", "id": "specific_movements", "rationale": "Specific movement triggers indicate MSK"},
                    {"pattern": r"workout.*tenderness|tenderness.*workout", "id": "workout_tenderness", "rationale": "Post-workout chest wall tenderness"},
                    {"pattern": r"young\s+athlete.*reproducible", "id": "young_athlete_reproducible", "rationale": "Young athlete with reproducible pain"},
                    {"pattern": r"no\s+exertional\s+component", "id": "no_exertional", "rationale": "Absence of exertional pattern favors MSK"}
                ],
                "moderate_signals": [
                    # +0.6 each
                    {"pattern": r"worse\s+with.+(position|postur)", "id": "positional_msk", "rationale": "Positional MSK pain"},
                    {"pattern": r"(desk\s+work|workout|exercise|athletic|lifting)", "id": "activity_trigger", "rationale": "Activity-related onset"},
                    {"pattern": r"(chronic|waxing|waning).+chest\s+wall", "id": "chronic_pattern", "rationale": "Chronic chest wall pain pattern"},
                    {"pattern": r"normal\s+(ecg|troponin)", "id": "normal_cardiac_workup", "rationale": "Normal cardiac workup supports MSK"}
                ],
                "contradictions": [
                    {"pattern": r"exertional\s+(pressure|pain).+relieved\s+by\s+rest", "id": "ischemic", "rationale": "Ischemic pattern contradicts MSK"},
                    {"pattern": r"abnormal\s+(ecg|troponin)", "id": "cardiac_markers", "rationale": "Abnormal cardiac markers exclude MSK"},
                    {"pattern": r"tearing.+migrating\s+pain", "id": "dissection_pattern", "rationale": "Dissection pattern excludes MSK"}
                ]
            },

            "aortic_dissection": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for dissection
                    {"pattern": r"(tearing|ripping).*pain", "id": "tearing_pain", "rationale": "Pathognomonic - tearing pain classic for dissection"},
                    {"pattern": r"(sudden|abrupt).+(severe|worst\s+ever).*(chest.*back|back.*chest)", "id": "sudden_severe_chest_back_pain", "rationale": "Pathognomonic - sudden severe chest AND back pain"}
                ],
                "strong_signals": [
                    # +1.0 each - ALL REQUIRE BOTH CHEST AND BACK INVOLVEMENT
                    {"pattern": r"(knife.like|stabbing|sharp).*chest.*back", "id": "sharp_chest_to_back", "rationale": "Sharp pain from chest to back (dissection path)"},
                    {"pattern": r"(knife.like|stabbing|sharp).*back.*chest", "id": "sharp_back_to_chest", "rationale": "Sharp pain from back to chest (dissection path)"},
                    {"pattern": r"(migrating|radiating).*(chest.*back|back.*chest|back.*abdomen)", "id": "migrating_pain", "rationale": "Migrating pain follows dissection path"},
                    {"pattern": r"(bp\s+differential|pulse\s+deficit|unequal\s+pulse)", "id": "vascular_signs", "rationale": "Vascular asymmetry indicates dissection"},
                    {"pattern": r"aortic\s+regurgitation", "id": "ar_murmur", "rationale": "New AR suggests aortic root involvement"},
                    {"pattern": r"(neurologic\s+deficit|stroke).+chest.*pain", "id": "neuro_deficit", "rationale": "Neurologic deficits suggest vessel involvement"}
                ],
                "risk_factors": [
                    # +0.6 each
                    {"pattern": r"(long.standing|uncontrolled)\s+hypertension", "id": "hypertension", "rationale": "Hypertension is major dissection risk"},
                    {"pattern": r"(marfan|ehlers.danlos|connective\s+tissue)", "id": "connective_tissue", "rationale": "Connective tissue disorders predispose to dissection"},
                    {"pattern": r"(aortic\s+aneurysm|dilated\s+aorta)", "id": "aneurysm", "rationale": "Aortic aneurysm predisposes to dissection"},
                    {"pattern": r"(weightlifting|cocaine|amphetamine)", "id": "triggers", "rationale": "High-intensity activities or drugs trigger dissection"},
                    {"pattern": r"bicuspid\s+aortic", "id": "bicuspid", "rationale": "Bicuspid valve associated with aortopathy"}
                ],
                "contradictions": [
                    # MASSIVE PENALTY for MSK features - completely blocks dissection
                    {"pattern": r"(reproduced|triggered|reproducible).*with.*(palpation|pressure|pressing)", "id": "palpation_reproducible", "rationale": "EXCLUSION: Reproducible with palpation completely excludes dissection", "penalty": -10.0},
                    {"pattern": r"(pressing|pushing).*on.*(area|chest).*hurts", "id": "pressing_hurts", "rationale": "EXCLUSION: Chest wall tenderness excludes dissection", "penalty": -10.0},
                    {"pattern": r"tender.*over.*(costochondral|chest\s+wall|parasternal)", "id": "chest_wall_tender", "rationale": "EXCLUSION: Chest wall tenderness excludes dissection", "penalty": -10.0},
                    {"pattern": r"no.*(back\s+pain|radiation.*back|back.*involvement)", "id": "no_back_radiation", "rationale": "EXCLUSION: No back involvement excludes dissection", "penalty": -5.0},
                    {"pattern": r"chest.*pain.*only", "id": "chest_only", "rationale": "EXCLUSION: Chest pain only without back excludes dissection", "penalty": -5.0}
                ]
            },

            # Enhanced ACS/MI scoring
            "acs": {
                "strong_signals": [
                    # +1.0 each
                    {"pattern": r"(exertional|effort.related).+(pressure|heaviness|tightness)", "id": "exertional_pressure", "rationale": "Typical exertional pressure pattern"},
                    {"pattern": r"radiat(es?|ing)\s+to\s+(left\s+arm|jaw)", "id": "classic_radiation", "rationale": "Classic radiation to left arm/jaw"},
                    {"pattern": r"diaphoresis|sweating", "id": "diaphoresis", "rationale": "Diaphoresis with chest pain suggests ACS"},
                    {"pattern": r"nausea.*vomiting|vomiting.*nausea", "id": "nausea_vomiting", "rationale": "Nausea/vomiting with chest pain suggests ACS"},
                    {"pattern": r"(st\s+(elevation|depression)|t.wave\s+inversion)", "id": "dynamic_ecg", "rationale": "Dynamic ECG changes indicate ischemia"},
                    {"pattern": r"(positive|elevated|rising).+troponin|troponin.+(positive|elevated|rising)", "id": "troponin_positive", "rationale": "Positive troponin indicates myocardial injury"}
                ],
                "moderate_signals": [
                    # +0.6 each - Risk anchors
                    {"pattern": r"diabetes|diabetic", "id": "diabetes", "rationale": "Diabetes major CAD risk factor"},
                    {"pattern": r"smoking|smoker", "id": "smoking", "rationale": "Smoking major CAD risk factor"},
                    {"pattern": r"hyperlipidemia|cholesterol", "id": "hyperlipidemia", "rationale": "Hyperlipidemia CAD risk factor"},
                    {"pattern": r"family\s+history.+(cad|heart\s+attack|mi)", "id": "family_history", "rationale": "Family history premature CAD"},
                    {"pattern": r"known\s+cad|prior\s+mi", "id": "known_cad", "rationale": "Known CAD increases ACS risk"},
                    {"pattern": r"ckd|renal\s+disease", "id": "ckd", "rationale": "CKD increases cardiovascular risk"},
                    {"pattern": r"age.*[6-9]\d|[6-9]\d.*year", "id": "age_over_60", "rationale": "Age >60 increases ACS risk"},
                    {"pattern": r"cocaine|amphetamine.*24.*hour", "id": "recent_stimulant", "rationale": "Recent stimulant use"},
                    {"pattern": r"(relief|better)\s+with\s+(rest|nitroglycerin)", "id": "nitro_relief", "rationale": "Relief with rest/nitro supports ischemia"}
                ],
                "weak_signals": [
                    # +0.3 each - Atypical equivalents
                    {"pattern": r"(dyspnea|shortness.*breath).*elderly", "id": "atypical_dyspnea", "rationale": "Dyspnea equivalent in elderly"},
                    {"pattern": r"epigastric\s+pressure.*women", "id": "atypical_women", "rationale": "Epigastric pressure in women"},
                    {"pattern": r"fatigue.*diabetic", "id": "atypical_diabetic", "rationale": "Fatigue equivalent in diabetics"}
                ],
                "contradictions": [
                    # MAJOR EXCLUSIONS - these patterns strongly exclude ACS
                    {"pattern": r"reproducible.*chest\s+wall.*tenderness", "id": "reproducible_msk", "rationale": "Reproducible MSK pain excludes ACS"},
                    {"pattern": r"pleuritic.*hypoxemia.*pneumonia", "id": "pneumonia_pattern", "rationale": "Clear pneumonia pattern excludes ACS"},
                    {"pattern": r"positional.*pericarditis", "id": "pericarditis_pattern", "rationale": "Clear pericarditis pattern excludes ACS"},
                    # ANXIETY EXCLUSIONS - strong penalty when anxiety/panic clearly present
                    {"pattern": r"(chest.*pain|palpitations).*(job\s+interview|presentation|stress|anxiety|panic)", "id": "stress_context", "rationale": "EXCLUSION: Chest pain/palpitations in clear stress context excludes ACS", "penalty": -8.0},
                    {"pattern": r"(racing\s+heart|palpitations).*(sweating|trembling).*(anxiety|panic|fear)", "id": "anxiety_triad_pattern", "rationale": "EXCLUSION: Racing heart + sweating + anxiety excludes ACS", "penalty": -8.0},
                    {"pattern": r"(chest.*symptoms|pain).*(resolved.*after|ended.*when).*(interview|presentation|stress)", "id": "symptoms_resolve_stress", "rationale": "EXCLUSION: Symptoms resolving after stress excludes ACS", "penalty": -8.0},
                    {"pattern": r"normal.*(cardiac.*exam|ecg|troponin).*(anxiety|panic|stress)", "id": "normal_workup_anxiety_context", "rationale": "EXCLUSION: Normal cardiac workup with anxiety context excludes ACS", "penalty": -6.0}
                ]
            },

            # Vasospastic (Prinzmetal) Angina
            "vasospastic_angina": {
                "strong_signals": [
                    {"pattern": r"(rest\s+pain|nocturnal\s+pain|early\s+morning)", "id": "rest_pain", "rationale": "Rest pain, especially nocturnal/early morning"},
                    {"pattern": r"transient\s+st\s+elevation", "id": "transient_st", "rationale": "Transient ST elevation during pain"},
                    {"pattern": r"prompt.+(nitro|nitroglycerin)\s+response", "id": "nitro_response", "rationale": "Prompt nitroglycerin response"}
                ],
                "moderate_signals": [
                    {"pattern": r"young.*few\s+risk\s+factors", "id": "young_low_risk", "rationale": "Younger patients with few risk factors"},
                    {"pattern": r"cocaine|amphetamine|triptan", "id": "vasospastic_drugs", "rationale": "Vasospastic drug triggers"},
                    {"pattern": r"raynaud|migraine", "id": "vasospastic_history", "rationale": "History of vasospastic conditions"}
                ],
                "weak_signals": [
                    {"pattern": r"clustering.*night", "id": "nocturnal_clustering", "rationale": "Episodes clustering at night"},
                    {"pattern": r"hyperventilation|emotional\s+stress", "id": "stress_triggers", "rationale": "Stress triggers"}
                ],
                "contradictions": [
                    {"pattern": r"purely\s+exertional.*without\s+rest", "id": "purely_exertional", "rationale": "Purely exertional pattern contradicts vasospastic"},
                    {"pattern": r"fixed.*obstructive.*positive\s+troponin", "id": "fixed_obstruction", "rationale": "Fixed CAD with troponin trend"}
                ]
            },

            # Cocaine/Amphetamine-Induced Ischemia
            "stimulant_ischemia": {
                "pathognomonic_signals": [
                    {"pattern": r"(chest\s+pain|severe.*pain).*(after|following).*(cocaine|amphetamine)", "id": "pain_after_stimulant", "rationale": "Chest pain after stimulant use - pathognomonic"},
                    {"pattern": r"cocaine.*(chest\s+pain|severe.*pain)", "id": "cocaine_chest_pain", "rationale": "Chest pain associated with cocaine - pathognomonic"},
                ],
                "strong_signals": [
                    {"pattern": r"(2|two)\s+hours?\s+after\s+(cocaine|amphetamine)", "id": "recent_stimulant_timeline", "rationale": "Recent stimulant use timeline"},
                    {"pattern": r"severe\s+(hypertension|tachycardia).*(stimulant|cocaine|amphetamine)", "id": "severe_vitals_stimulant", "rationale": "Severe vitals with stimulant context"},
                    {"pattern": r"(anxiety|agitation).*(diaphoresis|sweating)", "id": "stimulant_syndrome", "rationale": "Classic stimulant toxidrome"}
                ],
                "moderate_signals": [
                    {"pattern": r"anxiety.*agitation.*diaphoresis", "id": "stimulant_symptoms", "rationale": "Anxiety/agitation/diaphoresis pattern"},
                    {"pattern": r"benzodiazepine.*response", "id": "benzo_response", "rationale": "Response to benzodiazepines"},
                    {"pattern": r"young.*without.*traditional.*risk", "id": "young_no_risks", "rationale": "Young without traditional CAD risks"}
                ],
                "contradictions": [
                    {"pattern": r"clear\s+alternative.*negative\s+tox", "id": "clear_alternative", "rationale": "Clear alternative with negative exposure"}
                ]
            },

            # Enhanced Pericarditis
            "pericarditis": {
                "pathognomonic_signals": [
                    {"pattern": r"better.*sitting\s+forward", "id": "sitting_forward_relief", "rationale": "Pathognomonic - pain relief sitting forward"},
                    {"pattern": r"pericardial\s+friction\s+rub", "id": "friction_rub", "rationale": "Pathognomonic - pericardial friction rub"},
                    {"pattern": r"sharp.*pain.*better.*sitting.*forward", "id": "positional_sharp", "rationale": "Pathognomonic - sharp pain better with forward positioning"}
                ],
                "strong_signals": [
                    {"pattern": r"worse\s+supine", "id": "worse_supine", "rationale": "Worse when supine"},
                    {"pattern": r"diffuse.*concave\s+st\s+elevation", "id": "diffuse_st", "rationale": "Diffuse concave ST elevation"},
                    {"pattern": r"pr\s+depression", "id": "pr_depression", "rationale": "PR depression characteristic of pericarditis"}
                ],
                "moderate_signals": [
                    {"pattern": r"recent\s+viral\s+illness", "id": "viral_prodrome", "rationale": "Recent viral illness"},
                    {"pattern": r"post.mi.*dressler", "id": "dressler", "rationale": "Post-MI (Dressler syndrome)"},
                    {"pattern": r"autoimmune\s+disease", "id": "autoimmune", "rationale": "Autoimmune disease predisposition"},
                    {"pattern": r"uremia", "id": "uremia", "rationale": "Uremic pericarditis"}
                ],
                "weak_signals": [
                    {"pattern": r"low.grade\s+fever", "id": "low_fever", "rationale": "Low-grade fever"},
                    {"pattern": r"mild\s+troponin.*myopericarditis", "id": "mild_troponin", "rationale": "Mild troponin elevation (myopericarditis)"}
                ],
                "contradictions": [
                    {"pattern": r"pure\s+exertional.*focal\s+st", "id": "ischemic_pattern", "rationale": "Pure exertional with focal ST changes"},
                    {"pattern": r"no\s+positional.*normal\s+exam", "id": "no_positional", "rationale": "No positional component and normal exam"}
                ]
            },

            # Myocarditis
            "myocarditis": {
                "strong_signals": [
                    {"pattern": r"chest\s+pain.*viral\s+prodrome.*troponin", "id": "viral_troponin", "rationale": "Chest pain with viral prodrome plus elevated troponin"},
                    {"pattern": r"non.ischemic\s+ecg.*elevated\s+troponin", "id": "non_ischemic_troponin", "rationale": "Non-ischemic ECG with troponin elevation"},
                    {"pattern": r"reduced\s+ef.*(echo|cmr)", "id": "reduced_ef", "rationale": "Reduced EF on echo/CMR"}
                ],
                "moderate_signals": [
                    {"pattern": r"palpitations", "id": "palpitations", "rationale": "Palpitations"},
                    {"pattern": r"new\s+heart\s+failure", "id": "new_hf", "rationale": "New heart failure symptoms"},
                    {"pattern": r"arrhythmias", "id": "arrhythmias", "rationale": "Arrhythmias"}
                ],
                "weak_signals": [
                    {"pattern": r"young\s+adult.*without\s+cad", "id": "young_no_cad", "rationale": "Young adult without CAD risks"},
                    {"pattern": r"mild\s+fever.*myalgias", "id": "viral_symptoms", "rationale": "Mild fever/myalgias"}
                ],
                "contradictions": [
                    {"pattern": r"regional\s+wall.*single\s+coronary", "id": "regional_ischemia", "rationale": "Regional wall motion abnormality matching coronary territory"}
                ]
            },

            # Takotsubo (Stress) Cardiomyopathy
            "takotsubo": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for Takotsubo
                    {"pattern": r"(emotional|physical)\s+stress.*(apical\s+ballooning|ballooning)", "id": "stress_ballooning_combo", "rationale": "Pathognomonic - emotional/physical stress with apical ballooning"},
                    {"pattern": r"(stress|emotional).*(normal\s+coronaries|clean\s+coronaries)", "id": "stress_normal_coronaries", "rationale": "Pathognomonic - stress trigger with normal coronaries"},
                    {"pattern": r"apical\s+ballooning.*(normal\s+coronaries|clean\s+coronaries)", "id": "ballooning_normal_coronaries", "rationale": "Pathognomonic - apical ballooning with normal coronaries"}
                ],
                "strong_signals": [
                    {"pattern": r"acute.*stress.*troponin.*apical\s+ballooning", "id": "stress_troponin_ballooning", "rationale": "Stress trigger with troponin rise and apical ballooning"},
                    {"pattern": r"emotional.*physical\s+stress.*chest\s+pain", "id": "stress_trigger", "rationale": "Intense stress trigger with chest pain"},
                    {"pattern": r"clean\s+coronaries.*lv\s+dysfunction", "id": "clean_coronaries", "rationale": "Clean coronaries with LV dysfunction"}
                ],
                "moderate_signals": [
                    {"pattern": r"post.menopausal\s+woman", "id": "postmenopausal", "rationale": "Post-menopausal women most affected"},
                    {"pattern": r"transient.*recovering.*weeks", "id": "transient_recovery", "rationale": "Transient dysfunction recovering within weeks"}
                ],
                "contradictions": [
                    {"pattern": r"culprit\s+coronary\s+occlusion", "id": "coronary_occlusion", "rationale": "Culprit coronary occlusion confirmed"},
                    {"pattern": r"no\s+stressor.*myocarditis", "id": "no_stressor", "rationale": "No stressor and findings fit myocarditis"}
                ]
            },

            # Outflow Obstruction (Aortic Stenosis / HOCM)
            "outflow_obstruction": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for Aortic Stenosis
                    {"pattern": r"chest\s+pain.*(dyspnea|sob).*syncope.*exertion", "id": "as_triad_complete", "rationale": "Pathognomonic - classic AS triad: chest pain + dyspnea + syncope on exertion"},
                    {"pattern": r"exertional.*(chest\s+pain|dyspnea).*syncope", "id": "as_triad_exertional", "rationale": "Pathognomonic - exertional triad of AS"},
                    {"pattern": r"systolic\s+murmur.*exertional\s+syncope.*dyspnea", "id": "as_murmur_triad", "rationale": "Pathognomonic - systolic murmur with exertional syncope and dyspnea"}
                ],
                "strong_signals": [
                    {"pattern": r"exertional.*syncope.*presyncope", "id": "exertional_syncope", "rationale": "Exertional syncope/presyncope"},
                    {"pattern": r"harsh\s+systolic\s+murmur", "id": "harsh_murmur", "rationale": "Harsh systolic murmur"},
                    {"pattern": r"rusb.*radiating.*carotids", "id": "as_murmur", "rationale": "AS murmur: RUSB radiating to carotids"},
                    {"pattern": r"increases.*valsalva", "id": "hocm_murmur", "rationale": "HOCM murmur increases with Valsalva"}
                ],
                "moderate_signals": [
                    {"pattern": r"longstanding\s+murmur", "id": "longstanding_murmur", "rationale": "Longstanding murmur"},
                    {"pattern": r"lvh.*ecg", "id": "lvh_ecg", "rationale": "LVH on ECG"},
                    {"pattern": r"family\s+history.*sudden\s+death", "id": "family_sudden_death", "rationale": "Family history sudden death (HOCM)"}
                ],
                "contradictions": [
                    {"pattern": r"pain.*unrelated.*exertion.*normal.*echo", "id": "non_exertional", "rationale": "Pain unrelated to exertion with normal exam/echo"}
                ]
            },

            # Pneumothorax
            "pneumothorax": {
                "pathognomonic_signals": [
                    {"pattern": r"(tall|thin|slender).*sudden.*pleuritic", "id": "spontaneous_ptx_classic", "rationale": "Pathognomonic - tall/thin/slender patient with sudden pleuritic pain"},
                    {"pattern": r"sudden.*pleuritic.*(tall|thin|slender)", "id": "spontaneous_ptx_classic_alt", "rationale": "Pathognomonic - sudden pleuritic pain in tall/thin/slender patient"},
                    {"pattern": r"(?=.*(tall|thin|slender))(?=.*sudden.*pleuritic)", "id": "spontaneous_ptx_combined", "rationale": "Pathognomonic - combined features of spontaneous pneumothorax"},
                    {"pattern": r"(sudden|acute).*(sharp|stabbing).*chest\s+pain.*(unilateral|one\s+side|right-sided|left-sided)", "id": "sudden_sharp_unilateral", "rationale": "Pathognomonic - sudden sharp unilateral chest pain"},
                    {"pattern": r"(young|tall|\d{2}-year-old|\b[1-4]\d\b).*sudden.*(dyspnea|shortness\s+of\s+breath).*sharp", "id": "young_sudden_dyspnea_sharp", "rationale": "Pathognomonic - young patient with sudden dyspnea and sharp pain"},
                    {"pattern": r"(sudden|acute).*(pleuritic|sharp).*chest.*(young|\d{2}-year-old|\b[1-4]\d\b|healthy|no\s+history)", "id": "sudden_pleuritic_young", "rationale": "Pathognomonic - sudden pleuritic pain in young healthy patient"},
                    {"pattern": r"(slender|thin).*(20|young).*(sudden|acute).*(sharp|pleuritic)", "id": "young_slender_sudden", "rationale": "Pathognomonic - young slender patient with sudden sharp pain"},
                    {"pattern": r"(20|young).*(slender|thin).*(right-sided|left-sided|unilateral)", "id": "young_thin_lateral", "rationale": "Pathognomonic - young thin patient with lateral chest pain"}
                ],
                "strong_signals": [
                    {"pattern": r"acute\s+unilateral\s+pleuritic", "id": "unilateral_pleuritic", "rationale": "Acute unilateral pleuritic pain"},
                    {"pattern": r"decreased\s+breath\s+sounds.*one\s+side", "id": "decreased_breath_sounds", "rationale": "Decreased breath sounds on one side"},
                    {"pattern": r"hyperresonance", "id": "hyperresonance", "rationale": "Hyperresonance on percussion"},
                    {"pattern": r"tension.*hypotension.*tracheal\s+deviation", "id": "tension_ptx", "rationale": "Tension pneumothorax signs"}
                ],
                "moderate_signals": [
                    {"pattern": r"tall\s+thin", "id": "body_habitus", "rationale": "Tall thin body habitus predisposes to spontaneous PTX"},
                    {"pattern": r"young.*pleuritic", "id": "young_pleuritic", "rationale": "Young patient with pleuritic pain"},
                    {"pattern": r"copd", "id": "copd", "rationale": "COPD predisposes to PTX"},
                    {"pattern": r"trauma", "id": "trauma", "rationale": "Trauma can cause PTX"},
                    {"pattern": r"mechanical\s+ventilation", "id": "mechanical_vent", "rationale": "Mechanical ventilation risk"}
                ],
                "contradictions": [
                    {"pattern": r"bilateral\s+crackles.*fever.*infiltrate", "id": "pneumonia_bilateral", "rationale": "Bilateral findings suggest pneumonia"}
                ]
            },

            # Pneumonia
            "pneumonia": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for pneumonia
                    {"pattern": r"(fever|febrile).*(productive\s+cough|cough.*sputum).*chest\s+pain", "id": "pneumonia_triad", "rationale": "Pathognomonic - fever + productive cough + chest pain"},
                    {"pattern": r"chest\s+pain.*(fever|febrile).*(productive\s+cough|cough.*sputum)", "id": "pneumonia_triad_alt", "rationale": "Pathognomonic - chest pain + fever + productive cough"},
                    {"pattern": r"(productive\s+cough|cough.*sputum).*chest\s+pain.*(fever|febrile)", "id": "pneumonia_triad_alt2", "rationale": "Pathognomonic - productive cough + chest pain + fever"}
                ],
                "strong_signals": [
                    {"pattern": r"fever.*productive\s+cough", "id": "fever_cough", "rationale": "Fever with productive cough"},
                    {"pattern": r"focal.*(egophony|crackles)", "id": "focal_findings", "rationale": "Focal exam findings"},
                    {"pattern": r"focal\s+infiltrate.*(cxr|ct)", "id": "focal_infiltrate", "rationale": "Focal infiltrate on imaging"}
                ],
                "moderate_signals": [
                    {"pattern": r"pleuritic\s+chest\s+pain", "id": "pleuritic_pneumonia", "rationale": "Pleuritic chest pain"},
                    {"pattern": r"dyspnea.*tachypnea", "id": "respiratory_symptoms", "rationale": "Dyspnea and tachypnea"}
                ],
                "weak_signals": [
                    {"pattern": r"uri\s+symptoms", "id": "uri", "rationale": "URI symptoms"},
                    {"pattern": r"exposure\s+history", "id": "exposure", "rationale": "Exposure history"}
                ],
                "contradictions": [
                    {"pattern": r"normal\s+imaging.*no\s+respiratory", "id": "normal_imaging", "rationale": "Normal imaging and no respiratory symptoms"},
                    {"pattern": r"classic\s+exertional\s+ischemia", "id": "ischemic_pattern", "rationale": "Classic exertional ischemia"}
                ]
            },

            # Additional diagnoses continue with same pattern...
            "pericarditis": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for pericarditis
                    {"pattern": r"(pleuritic|sharp).*chest\s+pain.*(worse\s+(lying|supine)|better\s+(sitting|leaning)\s+forward)", "id": "positional_pleuritic", "rationale": "Pathognomonic - pleuritic chest pain with classic positional change"},
                    {"pattern": r"chest\s+pain.*(sitting\s+forward|leaning\s+forward).*(relief|better|improves)", "id": "sitting_forward_relief", "rationale": "Pathognomonic - chest pain relieved by sitting forward"},
                    {"pattern": r"(pericarditis\s+pattern|pericardial\s+friction\s+rub|three\s+component\s+rub)", "id": "pericarditis_findings", "rationale": "Pathognomonic - classic pericarditis findings"},
                    {"pattern": r"(recent\s+viral|upper\s+respiratory\s+infection|uri).*(days?|weeks?).*(chest\s+pain|pericardial)", "id": "post_viral_pericarditis", "rationale": "Pathognomonic - post-viral pericarditis pattern"}
                ],
                "strong_signals": [
                    {"pattern": r"worse\s+(lying|supine)", "id": "worse_supine", "rationale": "Worse when lying down"},
                    {"pattern": r"better\s+(sitting|upright)", "id": "better_sitting", "rationale": "Better when sitting up"},
                    {"pattern": r"pleuritic\s+pain", "id": "pleuritic", "rationale": "Pleuritic chest pain"},
                    {"pattern": r"sharp.*stabbing", "id": "sharp_pain", "rationale": "Sharp stabbing pain"}
                ],
                "moderate_signals": [
                    {"pattern": r"viral\s+(illness|syndrome)", "id": "recent_viral", "rationale": "Recent viral illness"},
                    {"pattern": r"friction\s+rub", "id": "friction_rub", "rationale": "Pericardial friction rub"}
                ],
                "contradictions": [
                    {"pattern": r"classic\s+anginal", "id": "anginal_pain", "rationale": "Classic anginal presentation"},
                    {"pattern": r"exertional\s+symptoms", "id": "exertional", "rationale": "Exertional symptom pattern"}
                ]
            },

            "anxiety": {
                "pathognomonic_signals": [
                    # +1.5 each - pathognomonic for anxiety/panic
                    {"pattern": r"(racing\s+heart|palpitations).*(sweating|trembling).*(impending\s+doom|anxiety|panic)", "id": "anxiety_triad", "rationale": "Pathognomonic - racing heart + sweating/trembling + feeling of doom"},
                    {"pattern": r"(chest\s+(tightness|pain)).*(racing\s+heart|palpitations).*(job\s+interview|stress|anxiety)", "id": "stress_induced_anxiety", "rationale": "Pathognomonic - chest symptoms + palpitations during stress/interview"},
                    {"pattern": r"(chest\s+(tightness|discomfort|pain)).*(sweating|trembling|fear).*(job\s+interview|presentation|stress)", "id": "chest_anxiety_interview", "rationale": "Pathognomonic - chest symptoms with anxiety features during stress context"},
                    {"pattern": r"(chest\s+(discomfort|pain)).*(sweating|racing\s+heart).*(traffic\s+jam|stress\s+situation)", "id": "chest_stress_traffic", "rationale": "Pathognomonic - chest discomfort with autonomic symptoms during traffic/stress"},
                    {"pattern": r"(trembling|sweating|racing\s+heart).*(impending\s+doom|panic)", "id": "autonomic_doom", "rationale": "Pathognomonic - autonomic symptoms with feeling of doom"},
                    {"pattern": r"(anxiety|panic\s+attack).*(chest\s+pain|palpitations|racing\s+heart)", "id": "panic_with_chest", "rationale": "Pathognomonic - explicit panic/anxiety with cardiac symptoms"},
                    {"pattern": r"normal\s+(cardiac\s+exam|ecg|troponin).*(anxiety|panic|stress)", "id": "normal_workup_anxiety", "rationale": "Pathognomonic - normal cardiac workup with anxiety context"},
                    {"pattern": r"chest\s+pain.*(palpitations|panic).*normal\s+vitals", "id": "chest_pain_panic_normal_vitals", "rationale": "Pathognomonic - chest pain with panic/palpitations and normal vitals"}
                ],
                "strong_signals": [
                    {"pattern": r"sudden.*panic.*paresthesias", "id": "panic_paresthesias", "rationale": "Sudden panic with paresthesias"},
                    {"pattern": r"fear\s+of\s+dying", "id": "fear_dying", "rationale": "Fear of dying characteristic of panic"},
                    {"pattern": r"normal.*ecg.*troponin.*improves.*reassurance", "id": "normal_workup_reassurance", "rationale": "Normal workup with reassurance response"},
                    {"pattern": r"benzodiazepine.*improvement", "id": "benzo_improvement", "rationale": "Improvement with benzodiazepine"}
                ],
                "moderate_signals": [
                    {"pattern": r"recurrent\s+episodes.*psychosocial", "id": "recurrent_psychosocial", "rationale": "Recurrent episodes with stressors"},
                    {"pattern": r"hypocapnia", "id": "hypocapnia", "rationale": "Hypocapnia from hyperventilation"},
                    {"pattern": r"normal\s+vitals.*exam", "id": "normal_vitals", "rationale": "Normal vitals and exam"}
                ],
                "contradictions": [
                    {"pattern": r"objective.*cardiopulmonary.*abnormalities", "id": "objective_abnormalities", "rationale": "Objective cardiopulmonary abnormalities"},
                    {"pattern": r"hypoxemia.*tachyarrhythmia.*ischemic", "id": "objective_findings", "rationale": "Hypoxemia, arrhythmias, or ischemic changes"}
                ]
            }
        }

    def score_diagnosis(self, text: str, diagnosis: str) -> DiagnosisAudit:
        """Score a specific diagnosis with detailed audit"""

        normalized_text = text.lower()
        patterns = self.scoring_patterns.get(diagnosis, {})

        features_matched = []
        contradictions = []
        total_score = 0.0

        # Check pathognomonic signals (highest weight)
        for signal in patterns.get("pathognomonic_signals", []):
            matches = re.finditer(signal["pattern"], normalized_text, re.IGNORECASE)
            for match in matches:
                feature = FeatureMatch(
                    feature_id=signal["id"],
                    matched_text=match.group(),
                    strength=FeatureStrength.PATHOGNOMONIC,
                    diagnosis=diagnosis,
                    rationale=signal["rationale"]
                )
                features_matched.append(feature)
                total_score += FeatureStrength.PATHOGNOMONIC.value

        # Check strong signals
        for signal in patterns.get("strong_signals", []):
            matches = re.finditer(signal["pattern"], normalized_text, re.IGNORECASE)
            for match in matches:
                feature = FeatureMatch(
                    feature_id=signal["id"],
                    matched_text=match.group(),
                    strength=FeatureStrength.STRONG,
                    diagnosis=diagnosis,
                    rationale=signal["rationale"]
                )
                features_matched.append(feature)
                total_score += FeatureStrength.STRONG.value

        # Check moderate signals
        for signal in patterns.get("moderate_signals", []):
            matches = re.finditer(signal["pattern"], normalized_text, re.IGNORECASE)
            for match in matches:
                feature = FeatureMatch(
                    feature_id=signal["id"],
                    matched_text=match.group(),
                    strength=FeatureStrength.MODERATE,
                    diagnosis=diagnosis,
                    rationale=signal["rationale"]
                )
                features_matched.append(feature)
                total_score += FeatureStrength.MODERATE.value

        # Check weak signals
        for signal in patterns.get("weak_signals", []):
            matches = re.finditer(signal["pattern"], normalized_text, re.IGNORECASE)
            for match in matches:
                feature = FeatureMatch(
                    feature_id=signal["id"],
                    matched_text=match.group(),
                    strength=FeatureStrength.WEAK,
                    diagnosis=diagnosis,
                    rationale=signal["rationale"]
                )
                features_matched.append(feature)
                total_score += FeatureStrength.WEAK.value

        # Check risk factors (for PE and dissection)
        for risk_factor in patterns.get("risk_factors", []):
            matches = re.finditer(risk_factor["pattern"], normalized_text, re.IGNORECASE)
            for match in matches:
                feature = FeatureMatch(
                    feature_id=risk_factor["id"],
                    matched_text=match.group(),
                    strength=FeatureStrength.MODERATE,
                    diagnosis=diagnosis,
                    rationale=risk_factor["rationale"]
                )
                features_matched.append(feature)
                total_score += FeatureStrength.MODERATE.value

        # Check contradictions
        for contradiction in patterns.get("contradictions", []):
            matches = re.finditer(contradiction["pattern"], normalized_text, re.IGNORECASE)
            for match in matches:
                feature = FeatureMatch(
                    feature_id=contradiction["id"],
                    matched_text=match.group(),
                    strength=FeatureStrength.CONTRADICTION,
                    diagnosis=diagnosis,
                    rationale=contradiction["rationale"]
                )
                contradictions.append(feature)
                # Use specific penalty if provided, otherwise default CONTRADICTION value
                penalty = contradiction.get("penalty", FeatureStrength.CONTRADICTION.value)
                total_score += penalty

        # Generate final rationale
        final_rationale = self._generate_rationale(diagnosis, features_matched, contradictions, total_score)

        return DiagnosisAudit(
            diagnosis=diagnosis,
            total_score=total_score,
            features_matched=features_matched,
            contradictions=contradictions,
            final_rationale=final_rationale
        )

    def _generate_rationale(self, diagnosis: str, features: List[FeatureMatch],
                          contradictions: List[FeatureMatch], score: float) -> str:
        """Generate human-readable rationale for diagnosis score"""

        strong_features = [f for f in features if f.strength == FeatureStrength.STRONG]
        moderate_features = [f for f in features if f.strength == FeatureStrength.MODERATE]
        weak_features = [f for f in features if f.strength == FeatureStrength.WEAK]

        if not features and not contradictions:
            return f"No specific {diagnosis} features identified in the presentation."

        rationale_parts = []

        if strong_features:
            strong_ids = [f.feature_id for f in strong_features]
            rationale_parts.append(f"Strong evidence: {', '.join(strong_ids)}")

        if moderate_features:
            moderate_ids = [f.feature_id for f in moderate_features]
            rationale_parts.append(f"Supporting evidence: {', '.join(moderate_ids)}")

        if weak_features:
            weak_ids = [f.feature_id for f in weak_features]
            rationale_parts.append(f"Weak evidence: {', '.join(weak_ids)}")

        if contradictions:
            contra_ids = [f.feature_id for f in contradictions]
            rationale_parts.append(f"Contradictory evidence: {', '.join(contra_ids)}")

        if score >= 2.0:
            confidence = "High"
        elif score >= 1.0:
            confidence = "Moderate"
        elif score >= 0.3:
            confidence = "Low"
        else:
            confidence = "Minimal"

        final_rationale = f"{confidence} confidence for {diagnosis}. " + "; ".join(rationale_parts)

        return final_rationale

    def apply_anti_bias_rules(self, audits: List[DiagnosisAudit], text: str) -> List[DiagnosisAudit]:
        """Apply anti-bias rules to prevent ACS over-diagnosis"""

        acs_audit = next((a for a in audits if "acs" in a.diagnosis.lower() or "mi" in a.diagnosis.lower()), None)
        gerd_audit = next((a for a in audits if "gerd" in a.diagnosis.lower()), None)
        msk_audit = next((a for a in audits if "costochondritis" in a.diagnosis.lower() or "msk" in a.diagnosis.lower()), None)

        # GERD anti-bias rule
        if acs_audit and gerd_audit:
            gerd_strong = [f for f in gerd_audit.features_matched if f.strength == FeatureStrength.STRONG]
            acs_strong = [f for f in acs_audit.features_matched if f.strength == FeatureStrength.STRONG]

            # Check if GERD has strong features
            has_antacid_relief = any("antacid" in f.feature_id for f in gerd_strong)
            has_burning = any("burning" in f.feature_id for f in gerd_strong)

            # Check if ACS lacks objective evidence
            acs_has_objective = any("exertional" in f.feature_id or "troponin" in f.feature_id or "ecg" in f.feature_id
                                  for f in acs_strong)

            if (has_antacid_relief or has_burning) and not acs_has_objective:
                # Boost GERD score significantly
                gerd_audit.total_score += 1.5
                gerd_audit.final_rationale += " Anti-bias rule: Strong GERD features outweigh non-specific chest pain."

        # MSK anti-bias rule
        if acs_audit and msk_audit:
            msk_strong = [f for f in msk_audit.features_matched if f.strength == FeatureStrength.STRONG]
            acs_strong = [f for f in acs_audit.features_matched if f.strength == FeatureStrength.STRONG]

            # Check if MSK has reproducible tenderness or young athlete pattern
            has_reproducible = any("reproducible" in f.feature_id or "tender" in f.feature_id or "workout" in f.feature_id
                                 for f in msk_strong)
            has_no_exertional = any("no_exertional" in f.feature_id for f in msk_strong)

            # Check if ACS lacks objective evidence
            acs_has_objective = any("exertional" in f.feature_id or "troponin" in f.feature_id or "ecg" in f.feature_id
                                  for f in acs_strong)

            if (has_reproducible or has_no_exertional) and not acs_has_objective:
                # Boost MSK score
                msk_audit.total_score += 1.5
                msk_audit.final_rationale += " Anti-bias rule: MSK features with normal cardiac workup outweigh non-specific chest pain."

        return audits

    def score_all_diagnoses(self, text: str) -> List[DiagnosisAudit]:
        """Score all diagnoses and return ranked list with audits"""
        print(f"ENHANCED_SCORER DEBUG: Processing text: {text[:100]}...")
        print(f"ENHANCED_SCORER DEBUG: Module loaded from: {__file__}")

        # All adult chest pain diagnoses with proper display names
        diagnoses_mapping = {
            "acs": "Acute Coronary Syndrome / MI",
            "gerd": "GERD/Esophagitis",
            "pe": "Pulmonary Embolism",
            "costochondritis": "Costochondritis/MSK chest wall pain",
            "aortic_dissection": "Aortic Dissection",
            "vasospastic_angina": "Vasospastic (Prinzmetal) Angina",
            "stimulant_ischemia": "Cocaine/Amphetamine Ischemia",
            "pericarditis": "Pericarditis/Myopericarditis",
            "myocarditis": "Myocarditis",
            "takotsubo": "Takotsubo Cardiomyopathy",
            "outflow_obstruction": "Aortic Stenosis / HOCM",
            "pneumothorax": "Pneumothorax",
            "pneumonia": "Pneumonia",
            "anxiety": "Anxiety/Panic"
        }

        audits = []

        for diagnosis_key, display_name in diagnoses_mapping.items():
            audit = self.score_diagnosis(text, diagnosis_key)
            # Update display name for better user experience
            audit.diagnosis = display_name
            audits.append(audit)

        # Apply anti-bias rules
        audits = self.apply_anti_bias_rules(audits, text)

        # Sort by score (highest first)
        audits.sort(key=lambda x: x.total_score, reverse=True)

        return audits


# Global enhanced scorer instance
ENHANCED_SCORER = EnhancedScorer()