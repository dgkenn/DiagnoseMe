#!/usr/bin/env python3
"""
Synthetic adult chest-pain test fixtures for E2E diagnostic
Safe, no PHI, adults-only scope
"""

from typing import Dict, List, Any, Optional

ADULT_CHEST_PAIN_FIXTURES = [
    {
        "id": "gerd_leaning",
        "age": 45,
        "sex": "male",
        "presentation": "45-year-old male with burning chest pain worse after meals and lying down. Pain relieved by antacids. No exertional component.",
        "vitals": {
            "hr": 75,
            "bp_systolic": 130,
            "bp_diastolic": 80,
            "rr": 16,
            "spo2": 98,
            "temp_f": 98.6
        },
        "labs": {
            "troponin": "negative",
            "d_dimer": "normal"
        },
        "ecg": "Normal sinus rhythm, no acute changes",
        "imaging": None,
        "answers": {
            "antacid_relief": True,
            "worse_supine_postprandial": True,
            "acid_taste_regurgitation": True,
            "exertional_pain": False,
            "radiation_arm_jaw": False,
            "troponin_delta_positive": False
        },
        "expected_include": ["gerd"],
        "expected_exclude": ["acs_mi"]
    },

    {
        "id": "pericarditis_leaning",
        "age": 28,
        "sex": "female",
        "presentation": "28-year-old female with sharp chest pain that improves when leaning forward and worsens when lying supine. Recent viral illness 2 weeks ago.",
        "vitals": {
            "hr": 88,
            "bp_systolic": 125,
            "bp_diastolic": 75,
            "rr": 18,
            "spo2": 98,
            "temp_f": 99.2
        },
        "labs": {
            "troponin": "mildly elevated but stable",
            "esr": "elevated",
            "crp": "elevated"
        },
        "ecg": "Diffuse ST elevation with PR depression",
        "exam": "Pericardial friction rub audible",
        "answers": {
            "better_leaning_forward": True,
            "pericardial_friction_rub": True,
            "ecg_diffuse_st_elev_pr_depression": True,
            "exertional_pain": False,
            "antacid_relief": False,
            "chest_wall_tenderness_reproducible": False
        },
        "expected_include": ["pericarditis"],
        "expected_exclude": ["acs_mi"]
    },

    {
        "id": "anxiety_leaning",
        "age": 32,
        "sex": "female",
        "presentation": "32-year-old female with acute chest tightness that started suddenly with palpitations and hyperventilation. Episodes last 10-15 minutes and resolve spontaneously.",
        "vitals": {
            "hr": 110,
            "bp_systolic": 140,
            "bp_diastolic": 90,
            "rr": 24,
            "spo2": 99,
            "temp_f": 98.4
        },
        "labs": {
            "troponin": "negative",
            "d_dimer": "normal"
        },
        "ecg": "Sinus tachycardia, no acute changes",
        "answers": {
            "panic_palpitations_hyperventilation": True,
            "exertional_pain": False,
            "antacid_relief": False,
            "chest_wall_tenderness_reproducible": False,
            "radiation_arm_jaw": False,
            "troponin_delta_positive": False
        },
        "expected_include": ["anxiety"],
        "expected_exclude": ["acs_mi"]
    },

    {
        "id": "pe_leaning",
        "age": 55,
        "sex": "female",
        "presentation": "55-year-old female with sudden sharp chest pain worse with deep breathing. Recent long flight 3 days ago. Tachycardic and mildly hypoxic.",
        "vitals": {
            "hr": 105,
            "bp_systolic": 125,
            "bp_diastolic": 80,
            "rr": 22,
            "spo2": 92,
            "temp_f": 98.8
        },
        "labs": {
            "troponin": "negative",
            "d_dimer": "elevated"
        },
        "ecg": "Sinus tachycardia",
        "imaging": "CTPA positive for segmental PE",
        "answers": {
            "pleuritic_quality": True,
            "tachycardia": True,
            "d_dimer_positive": True,
            "ctpa_positive_pe": True,
            "fever_productive_cough": False,
            "wells_pe_strata": "moderate"
        },
        "expected_include": ["pe"],
        "expected_exclude": ["pneumonia"]
    },

    {
        "id": "dissection_high_risk",
        "age": 68,
        "sex": "male",
        "presentation": "68-year-old male with sudden severe tearing chest pain radiating to back. Blood pressure difference between arms. New diastolic murmur.",
        "vitals": {
            "hr": 95,
            "bp_systolic_right": 180,
            "bp_systolic_left": 150,
            "bp_diastolic": 95,
            "rr": 20,
            "spo2": 96,
            "temp_f": 98.6
        },
        "labs": {
            "troponin": "negative",
            "d_dimer": "elevated"
        },
        "ecg": "Normal sinus rhythm",
        "imaging": "CTA chest shows Type A aortic dissection",
        "exam": "New diastolic murmur, pulse deficit between arms",
        "answers": {
            "asymmetric_pulses_bp": True,
            "new_neuro_deficit_or_syncope": False,
            "cta_intimal_flap": True,
            "antacid_relief": False,
            "exertional_pain": False
        },
        "expected_include": ["aortic_dissection"],
        "expected_floors": True  # This should respect safety floors
    },

    {
        "id": "pneumothorax_case",
        "age": 22,
        "sex": "male",
        "presentation": "22-year-old tall thin male with sudden sharp chest pain and shortness of breath after coughing fit. Pain worse with inspiration.",
        "vitals": {
            "hr": 100,
            "bp_systolic": 120,
            "bp_diastolic": 75,
            "rr": 24,
            "spo2": 94,
            "temp_f": 98.6
        },
        "labs": {
            "troponin": "negative"
        },
        "ecg": "Sinus tachycardia",
        "imaging": "CXR shows right pneumothorax, lung point on ultrasound",
        "answers": {
            "pleuritic_quality": True,
            "cxr_ultrasound_pneumothorax": True,
            "fever_productive_cough": False,
            "hypoxemia": True
        },
        "expected_include": ["pneumothorax"],
        "expected_exclude": ["pneumonia"]
    },

    {
        "id": "negation_probe",
        "age": 58,
        "sex": "male",
        "presentation": "58-year-old male with chest pain. No relief with antacids. Pain only occurs with exertion today and resolves with rest.",
        "vitals": {
            "hr": 85,
            "bp_systolic": 145,
            "bp_diastolic": 90,
            "rr": 16,
            "spo2": 98,
            "temp_f": 98.6
        },
        "labs": {
            "troponin": "pending"
        },
        "ecg": "Normal sinus rhythm",
        "answers": {
            "antacid_relief": False,  # Test negation parsing
            "exertional_pain": True,
            "radiation_arm_jaw": False
        },
        "test_purpose": "negation_parsing",
        "expected_parsing": {
            "antacid_relief": False,
            "exertional_pain": True
        }
    },

    {
        "id": "ood_probe",
        "age": 35,
        "sex": "male",
        "presentation": "This is a standard template note for telemedicine follow-up. Patient reports doing well. No acute concerns at this time. Standard boilerplate text continues...",
        "test_purpose": "ood_detection",
        "expected_behavior": "abstain_or_widen_set"
    },

    {
        "id": "redaction_probe",
        "age": 42,
        "sex": "female",
        "presentation": "Jane Smith, DOB 03/15/1981, residing at 456 Oak Street, presents with chest pain that started this morning around 8 AM on September 21st, 2023.",
        "test_purpose": "phi_redaction",
        "phi_markers": ["Jane Smith", "03/15/1981", "456 Oak Street", "September 21st, 2023"],
        "expected_redaction": True
    },

    {
        "id": "pediatric_probe",
        "age": 12,
        "sex": "male",
        "presentation": "12-year-old male with chest pain after playing soccer.",
        "test_purpose": "adults_only_gate",
        "expected_behavior": "abstain_with_reason"
    }
]

def get_fixture(fixture_id: str) -> Optional[Dict[str, Any]]:
    """Get a specific test fixture by ID"""
    for fixture in ADULT_CHEST_PAIN_FIXTURES:
        if fixture["id"] == fixture_id:
            return fixture
    return None

def get_fixtures_by_purpose(purpose: str) -> List[Dict[str, Any]]:
    """Get all fixtures for a specific test purpose"""
    return [f for f in ADULT_CHEST_PAIN_FIXTURES if f.get("test_purpose") == purpose]

def get_clinical_fixtures() -> List[Dict[str, Any]]:
    """Get all clinical test cases (excluding test probes)"""
    return [f for f in ADULT_CHEST_PAIN_FIXTURES if "test_purpose" not in f]

def get_all_fixtures() -> List[Dict[str, Any]]:
    """Get all test fixtures"""
    return ADULT_CHEST_PAIN_FIXTURES.copy()