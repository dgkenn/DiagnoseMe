from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

from src.data_models import (
    AssociatedSymptoms,
    Demographics,
    ImagingFinding,
    Labs,
    PainFeatures,
    ParsedInput,
    RiskFactors,
    Tests,
    Vitals,
)

NEGATION_TERMS = {"no", "not", "denies", "denied", "without", "negative for", "free of", "lack"}

PAIN_CHARACTER_PATTERNS: Dict[str, Iterable[str]] = {
    "pressure": [r"pressure", r"tight(?:ness)?", r"heavy"],
    "crushing": [r"crushing"],
    "tearing": [r"tearing", r"ripping"],
    "pleuritic": [r"pleuritic", r"worse with inspiration", r"with deep breath"],
    "burning": [r"burning"],
    "sharp": [r"sharp"],
}

PAIN_ONSET_PATTERNS = {"sudden": [r"sudden", r"abrupt"], "gradual": [r"gradual", r"insidious"]}
PAIN_RADIATION_PATTERNS = {
    "radiation_arm": [r"radiat(?:es|ing)? to (?:the )?left arm", r"arm pain"],
    "radiation_jaw": [r"radiat(?:es|ing)? to (?:the )?jaw"],
    "radiation_back": [r"radiat(?:es|ing)? to (?:the )?back", r"between the shoulder blades"],
}

PAIN_POSITIONS = {
    "worse_supine": [r"worse (?:when|while) lying flat", r"worse supine"],
    "better_forward": [r"relieved (?:by|when) leaning forward", r"improved leaning forward"],
    "worse_position": [r"worse with position", r"position(?:al)? change", r"positional"],
}

ASSOCIATED_SYMPTOMS = {
    "dyspnea": [r"shortness of breath", r"dyspnea", r"difficulty breathing", r"sob"],
    "diaphoresis": [r"diaphoretic", r"diaphoresis", r"sweating", r"sweaty"],
    "syncope": [r"syncope", r"passed out", r"fainted", r"lost consciousness"],
    "palpitations": [r"palpitations", r"heart racing", r"heart pounding", r"rapid heart"],
    "cough": [r"cough"],
    "fever": [r"fever", r"temperature (?:of|to)", r"febrile"],
    "hemoptysis": [r"hemoptysis", r"cough(?:ing)? up blood", r"bloody sputum"],
    "gi": [r"nausea", r"vomiting", r"regurgitation", r"heartburn", r"after meals", r"postprandial", r"after eating"],
}

RISK_FACTOR_PATTERNS = {
    "hypertension": [r"hypertension", r"htn"],
    "diabetes": [r"diabetes", r"dm"],
    "hyperlipidemia": [r"hyperlipidemia", r"high cholesterol"],
    "smoking": [r"smoker", r"smoking"],
    "cad_history": [r"history of (?:mi|myocardial infarction|cad)", r"known cad"],
    "recent_surgery": [r"recent surgery", r"postoperative"],
    "immobilization": [r"immobilization", r"prolonged travel", r"long flight"],
    "cancer": [r"cancer", r"malignancy"],
    "ocp_use": [r"oral contraceptive", r"estrogen therapy"],
    "connective_tissue": [r"marfan", r"ehlers-danlos", r"connective tissue"],
    "dvt_pe_history": [r"prior (?:dvt|pe)", r"history of pulmonary embolism", r"previous deep vein thrombosis"],
}

VITAL_PATTERNS = {
    "heart_rate": r"hr[:\s]*([0-9]{2,3})",
    "systolic_bp": r"bp[:\s]*([0-9]{2,3})/([0-9]{2,3})",
    "respiratory_rate": r"rr[:\s]*([0-9]{2,3})",
    "spo2": r"s(?:p)?o2[:\s]*([0-9]{2,3})",
    "temperature_c": r"temp(?:erature)?[:\s]*([0-9]{2}(?:\.[0-9])?)",
}

ECG_PATTERNS = {
    "stemi": [r"st elevation", r"stemi"],
    "st_depression": [r"st depression"],
    "pr_depression": [r"pr depression"],
    "diffuse_ste": [r"diffuse st elevation"],
    "twi": [r"t-wave inversion", r"twi"],
    "arrhythmia": [r"arrhythmia", r"atrial fibrillation"],
    "pericarditis": [r"spodick", r"diffuse st elevation with pr depression"],
}

IMAGING_PATTERNS = {
    "CXR": {
        "imaging_infiltrate": [r"infiltrate", r"consolidation"],
        "imaging_pneumothorax": [r"pneumothorax", r"absent lung markings"],
        "imaging_widened_mediastinum": [r"widened mediastinum"],
        "imaging_pulmonary_edema": [r"pulmonary edema", r"vascular congestion"],
    },
    "CTA": {
        "imaging_intimal_flap": [r"intimal flap", r"dissection"],
        "imaging_ctpa_pe": [r"filling defect", r"pulmonary embol"],
    },
    "CT": {
        "imaging_ctpa_pe": [r"pulmonary embol"],
        "imaging_mediastinal_air": [r"mediastinal air", r"esophageal perforation"],
    },
    "Echo": {
        "imaging_pericardial_effusion": [r"pericardial effusion"],
        "echo_right_heart_collapse": [r"right atrial collapse", r"tamponade"],
    },
}

LAB_PATTERNS = {
    "troponin": r"troponin(?:\s+level)?[\s:]*([0-9\.]+|negative|normal|elevated|positive)",
    "d_dimer": r"d-?dimer[\s:]*([0-9\.]+|negative|normal|elevated|positive)",
    "bnp": r"bnp[\s:]*([0-9\.]+|elevated|high|normal)",
    "crp": r"c-?reactive protein|crp",
    "wbc": r"wbc(?: count)?[\s:]*([0-9\.]+\s*(?:k|x10\^3)?|elevated|normal)",
    # Special patterns for prefix descriptors
    "elevated_troponin": r"elevated\s+troponin",
    "elevated_d_dimer": r"elevated\s+d-?dimer",
    "elevated_bnp": r"elevated\s+bnp",
}


def _normalize_text(text: Optional[str]) -> str:
    return (text or "").lower()


def _is_negated(text: str, start_index: int) -> bool:
    window = text[max(0, start_index - 40) : start_index]
    return any(term in window for term in NEGATION_TERMS)


def _extract_pattern_map(text: str, patterns: Dict[str, Iterable[str]]) -> Tuple[List[str], List[str]]:
    positives: List[str] = []
    negatives: List[str] = []
    for feature, regex_list in patterns.items():
        for pattern in regex_list:
            for match in re.finditer(pattern, text):
                if _is_negated(text, match.start()):
                    negatives.append(feature)
                else:
                    positives.append(feature)
    return positives, negatives


def _extract_single_pattern(text: str, patterns: Dict[str, Iterable[str]]) -> Tuple[Optional[str], List[str]]:
    positives, negatives = _extract_pattern_map(text, patterns)
    return positives[0] if positives else None, negatives


def _extract_age(text: str) -> Optional[int]:
    for pattern in [r"(\d{2,3})\s*(?:yo|y/o)", r"(\d{2,3})-year-old", r"age\s*(\d{2,3})"]:
        match = re.search(pattern, text)
        if match:
            age = int(match.group(1))
            if age >= 18:
                return age
    return None


def _extract_sex(text: str) -> Optional[str]:
    if re.search(r"\b(female|woman)\b", text):
        return "female"
    if re.search(r"\b(male|man)\b", text):
        return "male"
    return None


def _extract_vitals(text: str) -> Vitals:
    vitals = Vitals()
    for field, pattern in VITAL_PATTERNS.items():
        match = re.search(pattern, text)
        if not match:
            continue
        if field == "systolic_bp":
            setattr(vitals, "systolic_bp", float(match.group(1)))
            setattr(vitals, "diastolic_bp", float(match.group(2)))
        else:
            try:
                setattr(vitals, field, float(match.group(1)))
            except ValueError:
                continue
    return vitals


def _interpret_lab_textual(value: str) -> str:
    value = value.strip().lower()
    if value in {"positive", "elevated", "high"}:
        return "positive"
    if value in {"negative", "normal"}:
        return "negative"
    return value


def _extract_labs(text: str, labs: Labs, recognized: List[str], negated: List[str]) -> None:
    for lab, pattern in LAB_PATTERNS.items():
        if lab == "crp":
            if re.search(pattern, text):
                labs.crp = "elevated"
                recognized.append(f"lab:{lab}_present")
            continue
        match = re.search(pattern, text)
        if not match:
            continue
        try:
            raw_val = match.group(1)
            if not raw_val:  # If captured group is empty, check if prefix suggests elevated
                if f"elevated {lab.replace('_', '-')}" in text or f"elevated {lab.replace('_', ' ')}" in text:
                    raw_val = "elevated"
                else:
                    continue
        except IndexError:
            # If no capture group, check if prefix suggests elevated
            if f"elevated {lab.replace('_', '-')}" in text or f"elevated {lab.replace('_', ' ')}" in text:
                raw_val = "elevated"
            else:
                continue
        interpreted = _interpret_lab_textual(raw_val)
        # Numeric thresholds for common labs when numeric values are provided
        if interpreted == raw_val:
            try:
                numeric = float(re.sub(r"[^0-9.]+", "", raw_val))
            except ValueError:
                numeric = None
            if numeric is not None:
                if lab == "troponin":
                    interpreted = "positive" if numeric >= 0.04 else "negative"
                elif lab == "d_dimer":
                    interpreted = "positive" if numeric >= 0.5 else "negative"
                elif lab == "bnp":
                    interpreted = "positive" if numeric >= 100 else "negative"
                elif lab == "wbc":
                    # If provided as absolute count in K, consider > 11 as elevated
                    interpreted = "elevated" if numeric > 11 else "normal"
        setattr(labs, lab, interpreted)
        bucket = recognized if interpreted not in {"negative", "normal"} else negated
        bucket.append(f"lab:{lab}_positive")


def _extract_imaging(text: str, recognized: List[str], negated: List[str]) -> List[ImagingFinding]:
    findings: List[ImagingFinding] = []
    for modality, finding_map in IMAGING_PATTERNS.items():
        for feature, patterns in finding_map.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text):
                    impression = feature.replace("_", " ")
                    if _is_negated(text, match.start()):
                        negated.append(f"imaging:{feature}")
                        continue
                    findings.append(ImagingFinding(modality=modality, impression=impression))
                    recognized.append(f"imaging:{feature}")
    return findings


def _extract_ecg(input_text: str, ecg_summary: Optional[str], recognized: List[str], negated: List[str]) -> Optional[str]:
    aggregate = "".join(filter(None, [ecg_summary, input_text]))
    text = aggregate.lower()
    matches, neg_matches = _extract_pattern_map(text, ECG_PATTERNS)
    for feature in matches:
        recognized.append(f"ecg:{feature}")
    for feature in neg_matches:
        negated.append(f"ecg:{feature}")
    if ecg_summary:
        return ecg_summary
    return ", ".join(sorted(set(matches))) or None


def parse_case(input_text: str, ecg_summary: Optional[str] = None, labs_text: Optional[str] = None, imaging_text: Optional[str] = None) -> ParsedInput:
    combined_hpi = _normalize_text(input_text)
    labs_section = _normalize_text(labs_text)
    imaging_section = _normalize_text(imaging_text)
    full_text = " ".join(part for part in [combined_hpi, labs_section, imaging_section] if part)

    recognized: List[str] = []
    negated: List[str] = []

    demographics = Demographics(age=_extract_age(full_text), sex=_extract_sex(full_text))

    pain = PainFeatures()
    onset, onset_neg = _extract_single_pattern(full_text, PAIN_ONSET_PATTERNS)
    if onset:
        pain.onset = onset
        recognized.append(f"pain_onset:{onset}")
    negated.extend(f"pain_onset:{item}" for item in onset_neg)

    characters, char_neg = _extract_pattern_map(full_text, PAIN_CHARACTER_PATTERNS)
    pain.character = list(dict.fromkeys(characters))
    recognized.extend(f"pain_character:{item}" for item in characters)
    negated.extend(f"pain_character:{item}" for item in char_neg)

    radiation, rad_neg = _extract_pattern_map(full_text, PAIN_RADIATION_PATTERNS)
    pain.radiation = list(dict.fromkeys(radiation))
    recognized.extend(f"pain_radiation:{item}" for item in radiation)
    negated.extend(f"pain_radiation:{item}" for item in rad_neg)

    positional_matches, positional_neg = _extract_pattern_map(full_text, PAIN_POSITIONS)
    if positional_matches:
        pain.positional = positional_matches[0]
        recognized.append(f"pain_positional:{pain.positional}")
    negated.extend(f"pain_positional:{item}" for item in positional_neg)

    if "exertion" in full_text or "exertional" in full_text:
        if "non-exertional" in full_text or "not exertional" in full_text:
            pain.exertional = False
            negated.append("pain_exertional")
        else:
            pain.exertional = True
            recognized.append("pain_exertional")

    if "reproducible" in full_text or "palpation" in full_text:
        pain.reproducible = not any(term in full_text for term in ["not reproducible", "nonreproducible"])
        target = recognized if pain.reproducible else negated
        target.append("pain_reproducible")

    if "nitro" in full_text or "nitroglycerin" in full_text:
        if "relief" in full_text or "improved" in full_text:
            pain.relief_with_nitro = True
            recognized.append("pain_relief_nitro")
        elif "no relief" in full_text:
            pain.relief_with_nitro = False
            negated.append("pain_relief_nitro")

    if "antacid" in full_text and any(term in full_text for term in ["relief", "improved", "better", "responds"]):
        recognized.append("symptom_relief_antacid")

    associated = AssociatedSymptoms()
    for field, patterns in ASSOCIATED_SYMPTOMS.items():
        matches, neg_matches = _extract_pattern_map(full_text, {field: patterns})
        if matches:
            if field == "gi":
                associated.gi = list(dict.fromkeys(matches))
                recognized.extend(f"symptom_gi:{item}" for item in associated.gi)
            else:
                setattr(associated, field, True)
                recognized.append(f"symptom:{field}")
        if neg_matches:
            if field == "gi":
                negated.extend(f"symptom_gi:{item}" for item in neg_matches)
            else:
                negated.extend(f"symptom:{field}" for _ in neg_matches)

    if "orthopnea" in full_text:
        recognized.append("symptom:orthopnea")

    risk_factors = RiskFactors()
    for field, patterns in RISK_FACTOR_PATTERNS.items():
        matches, neg_matches = _extract_pattern_map(full_text, {field: patterns})
        if matches:
            setattr(risk_factors, field, True)
            recognized.append(f"risk:{field}")
        if neg_matches:
            setattr(risk_factors, field, False)
            negated.append(f"risk:{field}")

    vitals = _extract_vitals(full_text)
    labs = Labs()
    _extract_labs(" ".join([full_text, labs_section]), labs, recognized, negated)
    imaging = _extract_imaging(imaging_section or full_text, recognized, negated)

    ecg = _extract_ecg(full_text, ecg_summary, recognized, negated)
    tests = Tests(ecg=ecg, labs=labs, imaging=imaging)

    parsed = ParsedInput(
        demographics=demographics,
        pain=pain,
        associated=associated,
        risk_factors=risk_factors,
        vitals=vitals,
        tests=tests,
        recognized_features=sorted(set(recognized)),
        negated_features=sorted(set(negated)),
    )
    return parsed
