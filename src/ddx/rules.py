from __future__ import annotations

from typing import Dict, List, Tuple

from src.config import get_settings
from src.data_models import ParsedInput
from src.ddx.knowledge_base import RED_FLAG_DIAGNOSES


def detect_red_flags(parsed: ParsedInput) -> Dict[str, str]:
    flags: Dict[str, str] = {}
    features = set(parsed.recognized_features)
    labs = parsed.tests.labs
    imaging = {finding.impression.lower() for finding in parsed.tests.imaging}

    if (
        "lab:troponin_positive" in features
        or "ecg:stemi" in features
        or "ecg:st_depression" in features
        or ("pain_character:pressure" in features and parsed.pain.exertional)
    ):
        flags["Acute Coronary Syndrome / MI"] = "Possible myocardial infarction — activate emergency cardiac evaluation."

    if (
        "pain_character:tearing" in features
        or "pain_radiation:radiation_back" in features
        or "pain_onset:sudden" in features
        or any("mediastinum" in item for item in imaging)
    ):
        flags["Aortic Dissection"] = "Features concerning for aortic dissection — emergent imaging warranted."

    if (
        "pain_character:pleuritic" in features
        and (
            "risk:recent_surgery" in features
            or "risk:immobilization" in features
            or "risk:cancer" in features
            or labs.d_dimer == "positive"
        )
    ):
        flags["Pulmonary Embolism"] = "Consider pulmonary embolism — assess hemodynamics and anticoagulation."

    if "imaging:imaging_pneumothorax" in features or any("pneumothorax" in item for item in imaging):
        flags["Tension Pneumothorax"] = "Possible pneumothorax — ensure airway/pleural decompression readiness."

    if (
        "imaging:imaging_pericardial_effusion" in features
        or "echo_right_heart_collapse" in features
        or ("symptom:dyspnea" in features and parsed.vitals.systolic_bp and parsed.vitals.systolic_bp < 90)
    ):
        flags["Pericardial Tamponade"] = "Signs of pericardial tamponade — prepare for urgent pericardiocentesis."

    if (
        ("symptom_gi:vomiting" in features or "symptom_gi:regurgitation" in features)
        and any("mediastinal air" in item for item in imaging)
    ):
        flags["Esophageal Rupture (Boerhaave)"] = "Concern for Boerhaave syndrome — emergent surgical consultation."

    return flags


def apply_red_flags(
    parsed: ParsedInput,
    ddx_probs: Dict[str, float],
    floor: float | None = None,
) -> Tuple[Dict[str, float], List[str]]:
    settings = get_settings()
    floor = floor or settings.red_flag_floor

    red_flags = detect_red_flags(parsed)
    advisory_messages: List[str] = []
    for dx, message in red_flags.items():
        current = ddx_probs.get(dx, 0.0)
        ddx_probs[dx] = max(current, floor)
        advisory_messages.append(message)

    for dx in RED_FLAG_DIAGNOSES:
        if dx not in ddx_probs:
            ddx_probs[dx] = min(floor / 2, 0.2)
    return ddx_probs, advisory_messages
