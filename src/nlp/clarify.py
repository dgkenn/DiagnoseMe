from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from src.config import get_settings
from src.data_models import (
    ClarifyQuestion,
    ClarifyResponse,
    ParsedInput,
    RerankAnswer,
)

QUESTION_BANK: Dict[str, Dict[str, object]] = {
    "pain_tearing_back": {
        "text": "Is the chest pain sudden and tearing to the back?",
        "feature_positive": ["pain_onset:sudden", "pain_character:tearing", "pain_radiation:radiation_back"],
        "feature_negative": ["pain_character:tearing", "pain_radiation:radiation_back"],
        "targets": ["Aortic Dissection"],
    },
    "leg_swelling": {
        "text": "Any leg swelling or recent surgery/immobilization?",
        "feature_positive": ["risk:recent_surgery", "risk:immobilization"],
        "targets": ["Pulmonary Embolism"],
    },
    "ecg_diffuse_ste": {
        "text": "Does the ECG show diffuse ST elevation or PR depression?",
        "feature_positive": ["ecg:diffuse_ste", "ecg:pr_depression"],
        "feature_negative": ["ecg:diffuse_ste"],
        "targets": ["Pericarditis/Myopericarditis"],
    },
    "pain_reproducible": {
        "text": "Is the chest pain reproducible with palpation?",
        "feature_positive": ["pain_reproducible"],
        "feature_negative": ["pain_reproducible"],
        "targets": ["Costochondritis/MSK chest wall pain"],
    },
    "cxr_mediastinum": {
        "text": "Does chest imaging show a widened mediastinum?",
        "feature_positive": ["imaging:imaging_widened_mediastinum"],
        "targets": ["Aortic Dissection"],
    },
    "d_dimer": {
        "text": "Is a D-dimer available?",
        "feature_positive": ["lab:d_dimer_positive"],
        "feature_negative": ["lab:d_dimer_positive"],
        "targets": ["Pulmonary Embolism"],
    },
    "troponin": {
        "text": "Is the troponin elevated?",
        "feature_positive": ["lab:troponin_positive"],
        "feature_negative": ["lab:troponin_positive"],
        "targets": ["Acute Coronary Syndrome / MI", "Unstable Angina"],
    },
    "pain_burning": {
        "text": "Is the pain burning and related to meals?",
        "feature_positive": ["pain_character:burning", "symptom_gi:postprandial"],
        "targets": ["GERD/Esophagitis"],
    },
}


@dataclass
class Clarifier:
    confidence_floor: float
    delta_floor: float

    def should_clarify(self, top1: float, delta12: float) -> bool:
        return top1 < self.confidence_floor or delta12 < self.delta_floor

    def next_questions(
        self,
        parsed: ParsedInput,
        ddx: List[str],
        already_asked: Optional[List[str]] = None,
        limit: int = 3,
    ) -> List[ClarifyQuestion]:
        asked = set(already_asked or [])
        recognized = set(parsed.recognized_features)
        questions: List[ClarifyQuestion] = []
        for dx in ddx[:3]:
            for qid, payload in QUESTION_BANK.items():
                if qid in asked:
                    continue
                targets = payload.get("targets", [])
                if dx not in targets:
                    continue
                features = set(payload.get("feature_positive", []))
                if features & recognized:
                    continue
                question = ClarifyQuestion(
                    id=qid,
                    text=payload["text"],
                    options=["Yes", "No", "Not available"],
                    rationale=f"Helps discriminate {', '.join(targets)}",
                )
                questions.append(question)
                if len(questions) >= limit:
                    return questions
        return questions


def get_clarifier() -> Clarifier:
    settings = get_settings()
    return Clarifier(
        confidence_floor=settings.clarification_confidence_floor,
        delta_floor=settings.clarification_delta_floor,
    )


def apply_answers(parsed: ParsedInput, answers: List[RerankAnswer]) -> ParsedInput:
    recognized = set(parsed.recognized_features)
    negated = set(parsed.negated_features)

    for answer in answers:
        details = QUESTION_BANK.get(answer.question_id)
        if not details:
            continue
        positive_features = set(details.get("feature_positive", []))
        negative_features = set(details.get("feature_negative", []))
        if answer.answer.lower().startswith("y"):
            recognized.update(positive_features)
            negated.difference_update(positive_features)
        elif answer.answer.lower().startswith("n"):
            if negative_features:
                negated.update(negative_features)
                recognized.difference_update(negative_features)
            else:
                negated.update(positive_features)
                recognized.difference_update(positive_features)
        # Update parsed object directly for key signals
        if answer.question_id == "troponin":
            parsed.tests.labs.troponin = "positive" if answer.answer.lower().startswith("y") else "negative"
        if answer.question_id == "d_dimer":
            parsed.tests.labs.d_dimer = "positive" if answer.answer.lower().startswith("y") else "negative"
        if answer.question_id == "pain_tearing_back" and answer.answer.lower().startswith("y"):
            parsed.pain.onset = "sudden"
            if "radiation_back" not in parsed.pain.radiation:
                parsed.pain.radiation.append("radiation_back")
        if answer.question_id == "pain_reproducible":
            parsed.pain.reproducible = answer.answer.lower().startswith("y")
        if answer.question_id == "ecg_diffuse_ste":
            parsed.tests.ecg = "diffuse st elevation" if answer.answer.lower().startswith("y") else parsed.tests.ecg
    parsed.recognized_features = sorted(recognized)
    parsed.negated_features = sorted(negated)
    return parsed


def build_clarify_response(parsed: ParsedInput, ddx_labels: List[str], asked: Optional[List[str]], reason: str) -> ClarifyResponse:
    clarifier = get_clarifier()
    questions = clarifier.next_questions(parsed, ddx_labels, already_asked=asked)
    return ClarifyResponse(questions=questions, reason=reason)
