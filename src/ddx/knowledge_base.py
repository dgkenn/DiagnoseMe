from __future__ import annotations

from typing import Dict, List, Set


DIAGNOSIS_PROFILES: Dict[str, Dict[str, object]] = {
    "Acute Coronary Syndrome / MI": {
        "synonyms": ["myocardial infarction", "acute coronary syndrome", "stemi", "nstemi"],
        "symptoms": {"pressure", "crushing", "exertional", "radiation_arm", "radiation_jaw", "diaphoresis"},
        "risk_factors": {"hypertension", "diabetes", "hyperlipidemia", "smoking", "cad_history"},
        "tests_positive": {"troponin_positive", "ecg_ste", "ecg_std", "ecg_twi"},
        "tests_negative": set(),
        "prevalence_prior": 0.24,
        "evidence_weight": 1.0,
    },
    "Unstable Angina": {
        "synonyms": ["unstable angina"],
        "symptoms": {"pressure", "exertional", "radiation_arm", "radiation_jaw"},
        "risk_factors": {"hypertension", "diabetes", "hyperlipidemia", "smoking", "cad_history"},
        "tests_positive": {"troponin_negative", "ecg_std", "ecg_twi"},
        "tests_negative": {"troponin_positive"},
        "prevalence_prior": 0.12,
        "evidence_weight": 0.8,
    },
    "Aortic Dissection": {
        "synonyms": ["aortic dissection", "type a dissection"],
        "symptoms": {"tearing", "sudden", "radiation_back"},
        "risk_factors": {"hypertension", "connective_tissue"},
        "tests_positive": {"imaging_widened_mediastinum", "imaging_intimal_flap"},
        "tests_negative": set(),
        "prevalence_prior": 0.05,
        "evidence_weight": 0.9,
    },
    "Pulmonary Embolism": {
        "synonyms": ["pulmonary embolism", "pulmonary thromboembolism"],
        "symptoms": {"pleuritic", "sudden", "dyspnea", "hemoptysis"},
        "risk_factors": {"recent_surgery", "immobilization", "cancer", "ocp_use", "dvt_pe_history"},
        "tests_positive": {"d_dimer_positive", "imaging_ctpa_pe"},
        "tests_negative": set(),
        "prevalence_prior": 0.10,  # Slightly increased prevalence
        "evidence_weight": 0.95,   # Increased evidence weight
    },
    "Tension Pneumothorax": {
        "synonyms": ["tension pneumothorax", "pneumothorax"],
        "symptoms": {"pleuritic", "sudden", "dyspnea"},
        "risk_factors": set(),
        "tests_positive": {"imaging_pneumothorax"},
        "tests_negative": set(),
        "prevalence_prior": 0.04,
        "evidence_weight": 0.85,
    },
    "Pericarditis/Myopericarditis": {
        "synonyms": ["pericarditis", "myopericarditis"],
        "symptoms": {"pleuritic", "sharp", "better_forward", "worse_supine", "worse_position"},
        "risk_factors": set(),
        "tests_positive": {"ecg_diffuse_ste", "ecg_pr_depression", "crp_elevated"},
        "tests_negative": {"troponin_highly_positive"},
        "prevalence_prior": 0.08,  # Slightly increased prevalence
        "evidence_weight": 0.85,   # Increased evidence weight
    },
    "Esophageal Rupture (Boerhaave)": {
        "synonyms": ["boerhaave", "esophageal rupture"],
        "symptoms": {"vomiting"},
        "risk_factors": set(),
        "tests_positive": {"imaging_mediastinal_air"},
        "tests_negative": set(),
        "prevalence_prior": 0.01,
        "evidence_weight": 0.6,
    },
    "Pneumonia": {
        "synonyms": ["pneumonia"],
        "symptoms": {"cough", "fever", "pleuritic"},
        "risk_factors": set(),
        "tests_positive": {"imaging_infiltrate"},
        "tests_negative": set(),
        "prevalence_prior": 0.07,
        "evidence_weight": 0.7,
    },
    "Costochondritis/MSK chest wall pain": {
        "synonyms": ["costochondritis", "chest wall pain", "musculoskeletal"],
        "symptoms": {"reproducible"},
        "risk_factors": set(),
        "tests_positive": set(),
        "tests_negative": {"troponin_positive", "imaging_infiltrate"},
        "prevalence_prior": 0.05,
        "evidence_weight": 0.4,
    },
    "GERD/Esophagitis": {
        "synonyms": ["gastroesophageal reflux", "gerd", "esophagitis"],
        "symptoms": {"burning", "regurgitation", "heartburn"},
        "risk_factors": set(),
        "tests_positive": {"symptom_relief_antacid"},
        "tests_negative": set(),
        "prevalence_prior": 0.10,  # Increased prevalence
        "evidence_weight": 0.8,    # Significantly increased evidence weight
    },
    "Anxiety/Panic": {
        "synonyms": ["panic attack", "anxiety disorder"],
        "symptoms": {"palpitations"},
        "risk_factors": set(),
        "tests_positive": set(),
        "tests_negative": {"troponin_positive", "ecg_ste", "ecg_std", "d_dimer_positive"},
        "prevalence_prior": 0.03,  # Reduced prevalence to reduce bias
        "evidence_weight": 0.25,   # Reduced evidence weight
    },
    "Pericardial Tamponade": {
        "synonyms": ["pericardial tamponade", "cardiac tamponade"],
        "symptoms": {"dyspnea"},
        "risk_factors": {"pericardial_effusion"},
        "tests_positive": {"imaging_pericardial_effusion", "echo_right_heart_collapse"},
        "tests_negative": set(),
        "prevalence_prior": 0.02,
        "evidence_weight": 0.8,
    },
    "Heart Failure Exacerbation": {
        "synonyms": ["heart failure", "acute decompensated heart failure"],
        "symptoms": {"dyspnea", "orthopnea"},
        "risk_factors": {"hypertension", "cad_history"},
        "tests_positive": {"bnp_positive", "imaging_pulmonary_edema"},
        "tests_negative": set(),
        "prevalence_prior": 0.08,
        "evidence_weight": 0.6,
    },
}


RED_FLAG_DIAGNOSES: Set[str] = {
    "Acute Coronary Syndrome / MI",
    "Aortic Dissection",
    "Pulmonary Embolism",
    "Tension Pneumothorax",
    "Pericardial Tamponade",
    "Esophageal Rupture (Boerhaave)",
}


DIAGNOSIS_KEYWORDS: Dict[str, Set[str]] = {}
for dx, profile in DIAGNOSIS_PROFILES.items():
    DIAGNOSIS_KEYWORDS[dx] = set(profile.get("synonyms", []))


FALLBACK_ARTICLES: List[Dict[str, object]] = [
    {
        "pmid": "1000001",
        "title": "Guideline-based management of ST-elevation myocardial infarction",
        "abstract": "ST-elevation myocardial infarction presents with pressure-like chest pain, radiation, diaphoresis, and elevated troponin levels.",
        "journal": "Cardiology Journal",
        "year": 2021,
        "mesh": ["Myocardial Infarction", "Chest Pain"],
        "publication_types": ["Guideline"],
        "diagnosis": "Acute Coronary Syndrome / MI",
    },
    {
        "pmid": "1000002",
        "title": "Diagnostic approach to suspected aortic dissection",
        "abstract": "Aortic dissection typically presents with sudden tearing pain radiating to the back and mediastinal widening on imaging.",
        "journal": "Emergency Medicine",
        "year": 2019,
        "mesh": ["Aortic Dissection", "Chest Pain"],
        "publication_types": ["Review"],
        "diagnosis": "Aortic Dissection",
    },
    {
        "pmid": "1000003",
        "title": "Pulmonary embolism risk stratification",
        "abstract": "Pulmonary embolism causes pleuritic chest pain, tachycardia, hypoxemia, and is associated with recent surgery and D-dimer elevation.",
        "journal": "Journal of Thrombosis",
        "year": 2020,
        "mesh": ["Pulmonary Embolism", "Pleuritic Pain"],
        "publication_types": ["Review"],
        "diagnosis": "Pulmonary Embolism",
    },
    {
        "pmid": "1000004",
        "title": "Recognition of tension pneumothorax in the emergency department",
        "abstract": "Sudden pleuritic pain with unilateral decreased breath sounds and chest radiograph showing pneumothorax require emergent decompression.",
        "journal": "Respiratory Care",
        "year": 2018,
        "mesh": ["Pneumothorax", "Emergency Treatment"],
        "publication_types": ["Case Report"],
        "diagnosis": "Tension Pneumothorax",
    },
    {
        "pmid": "1000005",
        "title": "Clinical features of acute pericarditis",
        "abstract": "Pericarditis presents with pleuritic and positional chest pain relieved leaning forward with diffuse ST elevation and PR depression.",
        "journal": "Heart Journal",
        "year": 2017,
        "mesh": ["Pericarditis", "Electrocardiography"],
        "publication_types": ["Review"],
        "diagnosis": "Pericarditis/Myopericarditis",
    },
    {
        "pmid": "1000006",
        "title": "Clinical manifestations of Boerhaave syndrome",
        "abstract": "Esophageal rupture follows forceful emesis with severe chest pain and mediastinal air on imaging.",
        "journal": "Gastroenterology",
        "year": 2015,
        "mesh": ["Esophageal Perforation", "Vomiting"],
        "publication_types": ["Case Series"],
        "diagnosis": "Esophageal Rupture (Boerhaave)",
    },
    {
        "pmid": "1000007",
        "title": "Chest pain in community-acquired pneumonia",
        "abstract": "Adult pneumonia can cause pleuritic chest discomfort, fever, cough, and infiltrates on chest radiograph.",
        "journal": "Infectious Diseases",
        "year": 2016,
        "mesh": ["Pneumonia", "Chest Pain"],
        "publication_types": ["Cohort Study"],
        "diagnosis": "Pneumonia",
    },
    {
        "pmid": "1000008",
        "title": "Musculoskeletal chest wall pain and costochondritis",
        "abstract": "Localized reproducible tenderness over the costochondral junctions suggests costochondritis rather than visceral pathology.",
        "journal": "Family Practice",
        "year": 2014,
        "mesh": ["Costochondritis", "Chest Wall"],
        "publication_types": ["Review"],
        "diagnosis": "Costochondritis/MSK chest wall pain",
    },
    {
        "pmid": "1000009",
        "title": "Gastroesophageal reflux presenting as chest pain",
        "abstract": "GERD-related chest pain is often burning, postprandial, and improves with antacid therapy.",
        "journal": "Gastroenterology",
        "year": 2013,
        "mesh": ["Gastroesophageal Reflux", "Chest Pain"],
        "publication_types": ["Review"],
        "diagnosis": "GERD/Esophagitis",
    },
    {
        "pmid": "1000010",
        "title": "Panic disorder and noncardiac chest pain",
        "abstract": "Panic attacks can mimic cardiac chest pain with palpitations, hyperventilation, and anxious affect.",
        "journal": "Psychosomatics",
        "year": 2012,
        "mesh": ["Panic Disorder", "Chest Pain"],
        "publication_types": ["Review"],
        "diagnosis": "Anxiety/Panic",
    },
    {
        "pmid": "1000011",
        "title": "Diagnosis of cardiac tamponade",
        "abstract": "Pericardial tamponade presents with hypotension, elevated jugular venous pressure, and echocardiographic evidence of right heart collapse.",
        "journal": "Cardiology Clinics",
        "year": 2018,
        "mesh": ["Cardiac Tamponade", "Echocardiography"],
        "publication_types": ["Review"],
        "diagnosis": "Pericardial Tamponade",
    },
    {
        "pmid": "1000012",
        "title": "Recognizing acute heart failure in the emergency department",
        "abstract": "Acute heart failure exacerbation causes dyspnea, orthopnea, peripheral edema, elevated BNP, and pulmonary edema on imaging.",
        "journal": "Heart Failure Reviews",
        "year": 2022,
        "mesh": ["Heart Failure", "Dyspnea"],
        "publication_types": ["Review"],
        "diagnosis": "Heart Failure Exacerbation",
    },
]


def get_profile(dx: str) -> Dict[str, object]:
    return DIAGNOSIS_PROFILES[dx]

