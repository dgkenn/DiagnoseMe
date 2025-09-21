#!/usr/bin/env python3
"""Generate 100 diverse test cases for faster learning"""

import json
import random
from typing import Dict, List

# Enhanced test case templates for each diagnosis
TEST_CASE_TEMPLATES = {
    "Acute Coronary Syndrome / MI": [
        {
            "text": "{age}-year-old {sex} with {onset} {character} chest pain {radiation}, associated with {symptoms}. History of {risk_factors}. {vitals} {labs} {ecg}",
            "variables": {
                "age": [45, 55, 65, 72, 58, 68, 75],
                "sex": ["male", "female"],
                "onset": ["sudden", "gradual"],
                "character": ["crushing", "pressure", "tight"],
                "radiation": ["radiating to left arm", "radiating to jaw", "radiating to neck", "no radiation"],
                "symptoms": ["diaphoresis", "nausea and diaphoresis", "shortness of breath", "no associated symptoms"],
                "risk_factors": ["diabetes and hypertension", "smoking history", "known CAD", "hyperlipidemia", "family history of MI"],
                "vitals": ["HR 95, BP 145/90", "HR 110, BP 160/95", "stable vitals", "HR 88, BP 130/80"],
                "labs": ["elevated troponin", "troponin 0.08", "positive troponin", "troponin level elevated"],
                "ecg": ["ST elevation in leads II, III, aVF", "ST depression in V4-V6", "T-wave inversions", "normal ECG"]
            }
        },
        {
            "text": "{age}yo {sex} presents with {duration} of {character} chest discomfort {radiation_detail}. {associated_detail} {risk_detail} Labs show {lab_detail}. ECG: {ecg_detail}",
            "variables": {
                "age": [52, 61, 69, 74, 56, 43, 67],
                "sex": ["M", "F"],
                "duration": ["2 hours", "30 minutes", "1 hour", "4 hours", "overnight"],
                "character": ["pressure-like", "crushing", "heavy", "squeezing"],
                "radiation_detail": ["to left arm and jaw", "to back", "to both arms", "without radiation"],
                "associated_detail": ["With diaphoresis and nausea.", "Accompanied by shortness of breath.", "With mild nausea.", "No associated symptoms."],
                "risk_detail": ["Known diabetes and HTN.", "History of smoking.", "Previous MI 5 years ago.", "Hyperlipidemia on statin."],
                "lab_detail": ["troponin 0.12 (elevated)", "troponin positive", "cardiac enzymes elevated", "troponin 0.06"],
                "ecg_detail": ["acute ST elevation in inferior leads", "ST depression V1-V4", "new T-wave inversions", "subtle ST changes"]
            }
        }
    ],

    "Pulmonary Embolism": [
        {
            "text": "{age}-year-old {sex} with {onset} {character} chest pain and {breathing}. Recent {risk_factor}. {vitals} {labs} {imaging}",
            "variables": {
                "age": [35, 42, 28, 65, 51, 38, 59],
                "sex": ["male", "female"],
                "onset": ["sudden", "acute"],
                "character": ["pleuritic", "sharp", "stabbing"],
                "breathing": ["shortness of breath", "dyspnea", "difficulty breathing", "dyspnea on exertion"],
                "risk_factor": ["surgery 2 weeks ago", "long flight from Europe", "prolonged bed rest", "oral contraceptive use", "recent hospitalization"],
                "vitals": ["HR 120, O2 sat 92%", "tachycardic, hypoxic", "HR 115, RR 24", "stable vitals"],
                "labs": ["elevated D-dimer", "D-dimer positive", "D-dimer 2.5", "D-dimer elevated"],
                "imaging": ["CTPA shows filling defect", "CXR normal", "CT chest shows PE", "imaging pending"]
            }
        },
        {
            "text": "{age}yo {sex} sudden onset {pain_type} chest pain with {resp_symptoms}. {risk_detail} Vitals: {vital_detail} D-dimer: {ddimer} {imaging_detail}",
            "variables": {
                "age": [29, 47, 33, 56, 44, 39, 62],
                "sex": ["M", "F"],
                "pain_type": ["pleuritic", "sharp", "stabbing"],
                "resp_symptoms": ["dyspnea and tachypnea", "shortness of breath", "chest tightness", "difficulty breathing"],
                "risk_detail": ["Recent orthopedic surgery.", "History of DVT.", "Active malignancy.", "Prolonged immobilization."],
                "vital_detail": ["HR 118, RR 28, O2 sat 89%", "tachycardic and hypoxic", "HR 125, normotensive", "HR 110, RR 24"],
                "ddimer": ["elevated (3.2)", "positive", "significantly elevated", "2.8 mg/L"],
                "imaging_detail": ["CT angiogram positive for PE.", "CXR shows no acute findings.", "CTPA demonstrates bilateral PE.", "Echo shows RV strain."]
            }
        }
    ],

    "Pericarditis/Myopericarditis": [
        {
            "text": "{age}-year-old {sex} with {onset} {character} chest pain {positional}. {associated} {exam} {ecg} {labs}",
            "variables": {
                "age": [25, 32, 28, 45, 38, 22, 41],
                "sex": ["male", "female"],
                "onset": ["gradual", "subacute", "acute"],
                "character": ["sharp", "pleuritic", "stabbing"],
                "positional": ["worse when lying flat", "improved leaning forward", "worse with position change", "positional component"],
                "associated": ["With fever.", "No fever.", "Mild constitutional symptoms.", "Recent viral illness."],
                "exam": ["Friction rub present.", "Normal cardiac exam.", "Distant heart sounds.", "Pericardial friction rub heard."],
                "ecg": ["diffuse ST elevation with PR depression", "widespread ST elevation", "ECG shows pericarditis pattern", "diffuse concave ST elevation"],
                "labs": ["elevated CRP", "normal troponin", "mildly elevated troponin", "inflammatory markers elevated"]
            }
        }
    ],

    "GERD/Esophagitis": [
        {
            "text": "{age}-year-old {sex} with {timing} {character} chest discomfort. {triggers} {relief} {associated} {response}",
            "variables": {
                "age": [35, 42, 28, 51, 45, 38, 55],
                "sex": ["male", "female"],
                "timing": ["postprandial", "nighttime", "intermittent", "chronic"],
                "character": ["burning", "aching", "substernal burning", "heartburn-like"],
                "triggers": ["Worse after meals.", "Triggered by spicy food.", "Occurs after eating.", "Associated with large meals."],
                "relief": ["Improves with antacids.", "Relieved by sitting up.", "Better with proton pump inhibitors.", "Responds to antacid therapy."],
                "associated": ["With regurgitation.", "Accompanied by acid taste.", "With bloating.", "No other symptoms."],
                "response": ["Trial of PPI was effective.", "Antacids provide relief.", "GI cocktail helped.", "Responds to acid suppression."]
            }
        }
    ],

    "Anxiety/Panic": [
        {
            "text": "{age}-year-old {sex} with {onset} chest {character} associated with {symptoms}. {triggers} {duration} {vitals} {workup}",
            "variables": {
                "age": [25, 32, 28, 35, 42, 38, 29],
                "sex": ["male", "female"],
                "onset": ["sudden", "acute"],
                "character": ["tightness", "pressure", "discomfort", "pain"],
                "symptoms": ["palpitations", "shortness of breath", "dizziness", "feeling of doom", "trembling"],
                "triggers": ["During stressful situation.", "No clear trigger.", "At work presentation.", "In crowded place."],
                "duration": ["Episode lasted 10 minutes.", "Symptoms resolved in 15 minutes.", "Brief episode.", "Self-limited."],
                "vitals": ["stable vitals", "mild tachycardia", "HR 105, otherwise normal", "normal vital signs"],
                "workup": ["ECG normal", "troponin negative", "normal cardiac workup", "all tests normal"]
            }
        }
    ],

    "Aortic Dissection": [
        {
            "text": "{age}-year-old {sex} with {onset} {character} chest pain {radiation}. {risk} {vitals} {imaging}",
            "variables": {
                "age": [55, 65, 72, 68, 75, 58, 62],
                "sex": ["male", "female"],
                "onset": ["sudden", "acute", "abrupt"],
                "character": ["tearing", "ripping", "severe", "sharp"],
                "radiation": ["radiating to back", "between shoulder blades", "to interscapular area", "migrating pain"],
                "risk": ["History of hypertension.", "Known HTN, poorly controlled.", "Marfan syndrome.", "Bicuspid aortic valve."],
                "vitals": ["hypertensive crisis", "BP differential between arms", "severe hypertension", "unstable vitals"],
                "imaging": ["CT shows aortic dissection", "widened mediastinum on CXR", "CTA positive for dissection", "echo shows aortic pathology"]
            }
        }
    ],

    "Pneumonia": [
        {
            "text": "{age}-year-old {sex} with {duration} of {chest_sx} and {resp_sx}. {fever} {exam} {imaging} {labs}",
            "variables": {
                "age": [45, 52, 68, 75, 38, 41, 59],
                "sex": ["male", "female"],
                "duration": ["3 days", "1 week", "5 days", "4 days"],
                "chest_sx": ["chest pain", "pleuritic chest pain", "chest discomfort"],
                "resp_sx": ["productive cough", "shortness of breath", "cough with sputum"],
                "fever": ["Fever to 101.5F.", "Low-grade fever.", "Febrile.", "Temperature 102.1F."],
                "exam": ["Crackles on exam.", "Decreased breath sounds.", "Dullness to percussion.", "Bronchial breath sounds."],
                "imaging": ["CXR shows consolidation", "infiltrate on chest X-ray", "right lower lobe opacity", "bilateral infiltrates"],
                "labs": ["elevated WBC", "leukocytosis", "WBC 14.5", "elevated inflammatory markers"]
            }
        }
    ],

    "Costochondritis/MSK chest wall pain": [
        {
            "text": "{age}-year-old {sex} with {duration} of {character} chest pain. {repro} {triggers} {exam} {workup}",
            "variables": {
                "age": [25, 32, 28, 45, 38, 35, 41],
                "sex": ["male", "female"],
                "duration": ["intermittent", "chronic", "recurrent", "several days"],
                "character": ["sharp", "aching", "localized", "stabbing"],
                "repro": ["Reproducible with palpation.", "Tender to touch.", "Pain with chest wall pressure.", "Costochondral tenderness."],
                "triggers": ["Worse with movement.", "Triggered by coughing.", "Worse with deep inspiration.", "Aggravated by position."],
                "exam": ["Point tenderness over ribs.", "Chest wall tenderness.", "Reproducible pain.", "Musculoskeletal exam positive."],
                "workup": ["ECG normal", "normal cardiac enzymes", "negative workup", "no cardiac abnormalities"]
            }
        }
    ]
}

def generate_case(diagnosis: str, template_idx: int = None) -> Dict:
    """Generate a single test case for a diagnosis"""
    templates = TEST_CASE_TEMPLATES.get(diagnosis, [])
    if not templates:
        return None

    template = templates[template_idx % len(templates)] if template_idx is not None else random.choice(templates)

    # Fill in variables
    filled_text = template["text"]
    used_vars = {}

    for var_name, options in template["variables"].items():
        if f"{{{var_name}}}" in filled_text:
            selected = random.choice(options)
            used_vars[var_name] = selected
            filled_text = filled_text.replace(f"{{{var_name}}}", str(selected))

    return {
        "diagnosis": diagnosis,
        "text": filled_text,
        "variables_used": used_vars,
        "template_idx": template_idx
    }

def generate_100_test_cases() -> List[Dict]:
    """Generate 100 diverse test cases across all diagnoses"""
    diagnoses = list(TEST_CASE_TEMPLATES.keys())

    # Calculate distribution - focus more on problematic diagnoses
    distribution = {
        "Acute Coronary Syndrome / MI": 15,
        "Pulmonary Embolism": 15,
        "Pericarditis/Myopericarditis": 15,
        "GERD/Esophagitis": 15,
        "Anxiety/Panic": 10,  # Reduce anxiety cases since it's over-diagnosed
        "Aortic Dissection": 10,
        "Pneumonia": 10,
        "Costochondritis/MSK chest wall pain": 10
    }

    test_cases = []
    case_id = 1

    for diagnosis, count in distribution.items():
        for i in range(count):
            case = generate_case(diagnosis, i)
            if case:
                case["case_id"] = f"TC{case_id:03d}"
                case["expected_diagnosis"] = diagnosis
                test_cases.append(case)
                case_id += 1

    # Shuffle to randomize order
    random.shuffle(test_cases)

    return test_cases

def save_test_cases(filename: str = "100_test_cases.json"):
    """Generate and save 100 test cases"""
    cases = generate_100_test_cases()

    with open(filename, 'w') as f:
        json.dump(cases, f, indent=2)

    print(f"Generated {len(cases)} test cases saved to {filename}")

    # Print summary
    diagnosis_counts = {}
    for case in cases:
        dx = case["expected_diagnosis"]
        diagnosis_counts[dx] = diagnosis_counts.get(dx, 0) + 1

    print("\nDistribution:")
    for dx, count in sorted(diagnosis_counts.items()):
        print(f"  {dx}: {count}")

    return cases

if __name__ == "__main__":
    save_test_cases()