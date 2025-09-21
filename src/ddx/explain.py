from __future__ import annotations

from typing import Dict, List

from src.data_models import Citation, DiagnosisResult, ParsedInput
from src.ddx.knowledge_base import DIAGNOSIS_PROFILES
from src.ddx.rank import DiagnosisScore, DifferentialRanker
from src.index.search import RetrievedDocument

FEATURE_TEXT = {
    "pressure": "pressure-like chest pain",
    "crushing": "crushing quality",
    "tearing": "sudden tearing pain",
    "pleuritic": "pleuritic chest discomfort",
    "burning": "burning substernal pain",
    "radiation_arm": "radiation to the arm",
    "radiation_jaw": "radiation to the jaw",
    "radiation_back": "radiation to the back",
    "exertional": "provoked by exertion",
    "better_forward": "relief leaning forward",
    "worse_supine": "worse when supine",
    "reproducible": "reproducible with palpation",
    "dyspnea": "associated dyspnea",
    "diaphoresis": "associated diaphoresis",
    "syncope": "associated syncope",
    "cough": "concurrent cough",
    "fever": "fever",
    "hemoptysis": "hemoptysis",
    "vomiting": "post-emetic onset",
    "regurgitation": "regurgitation symptoms",
    "risk:hypertension": "history of hypertension",
    "risk:diabetes": "history of diabetes",
    "risk:hyperlipidemia": "hyperlipidemia present",
    "risk:smoking": "active or prior smoking",
    "risk:recent_surgery": "recent surgery",
    "risk:immobilization": "recent immobilization",
    "risk:cancer": "active cancer",
    "risk:dvt_pe_history": "prior DVT/PE",
    "troponin_positive": "elevated troponin",
    "d_dimer_positive": "elevated D-dimer",
    "bnp_positive": "elevated BNP",
    "crp_elevated": "elevated inflammatory markers",
    "imaging_pneumothorax": "imaging-confirmed pneumothorax",
    "imaging_infiltrate": "infiltrate on imaging",
    "imaging_widened_mediastinum": "widened mediastinum",
    "imaging_intimal_flap": "intimal flap on CTA",
    "imaging_ctpa_pe": "PE confirmed on CTPA",
    "ecg_ste": "ST elevation",
    "ecg_std": "ST depression",
    "ecg_diffuse_ste": "diffuse ST elevation",
    "ecg_pr_depression": "PR depression",
    "ecg_twi": "T-wave inversion",
}


def _feature_to_text(feature: str) -> str:
    return FEATURE_TEXT.get(feature, feature.replace("_", " "))


def _collect_citations(documents: List[RetrievedDocument], limit: int = 3) -> List[Citation]:
    citations: List[Citation] = []
    for doc in documents[:limit]:
        abstract = doc.abstract or ""
        snippet = abstract.split(".")[0].strip()
        citations.append(
            Citation(
                pmid=doc.pmid,
                title=doc.title,
                year=doc.year,
                snippet=snippet,
                journal=doc.journal,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{doc.pmid}/",
            )
        )
    return citations


def build_explanation(parsed: ParsedInput, score: DiagnosisScore) -> DiagnosisResult:
    profile = DIAGNOSIS_PROFILES[score.dx]
    patient_signature = DifferentialRanker._patient_signature(parsed)

    matched_symptoms = sorted(profile.get("symptoms", set()) & patient_signature["symptoms"])
    matched_risk = sorted(profile.get("risk_factors", set()) & patient_signature["risk"])
    matched_tests = sorted(profile.get("tests_positive", set()) & patient_signature["tests_pos"])

    why: List[str] = []
    if matched_symptoms:
        why.append("Symptoms: " + ", ".join(_feature_to_text(item) for item in matched_symptoms))
    if matched_risk:
        why.append("Risk factors: " + ", ".join(_feature_to_text(f"risk:{item}") for item in matched_risk))
    if matched_tests:
        why.append("Testing: " + ", ".join(_feature_to_text(item) for item in matched_tests))
    if not why:
        why.append("Pattern aligns with known presentations in retrieved evidence.")

    missing_symptoms = sorted(profile.get("symptoms", set()) - patient_signature["symptoms"])
    why_not: List[str] = []
    if missing_symptoms:
        why_not.append("Missing features: " + ", ".join(_feature_to_text(item) for item in missing_symptoms[:3]))
    if profile.get("tests_negative"):
        conflicting = sorted(set(profile.get("tests_negative", set())) & patient_signature["tests_pos"])
        if conflicting:
            why_not.append("Conflicting tests: " + ", ".join(_feature_to_text(item) for item in conflicting))

    citations = _collect_citations(score.documents)
    return DiagnosisResult(
        dx=score.dx,
        prob=round(score.probability, 3),
        why=why,
        why_not=why_not[:2],
        citations=citations,
    )
