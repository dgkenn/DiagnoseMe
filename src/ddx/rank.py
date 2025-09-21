from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set

from src.config import get_settings
from src.data_models import ParsedInput
from src.ddx.knowledge_base import DIAGNOSIS_PROFILES
from src.index.search import RetrievedDocument

PUBTYPE_WEIGHTS = {
    "Guideline": 1.0,
    "Practice Guideline": 1.0,
    "Clinical Trial": 0.9,
    "Randomized Controlled Trial": 0.95,
    "Review": 0.8,
    "Meta-Analysis": 0.85,
    "Case Report": 0.4,
    "Case Series": 0.5,
}


@dataclass
class DiagnosisScore:
    dx: str
    probability: float
    raw_score: float
    components: Dict[str, object]
    documents: List[RetrievedDocument]


class DifferentialRanker:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.profiles = DIAGNOSIS_PROFILES

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    @staticmethod
    def _patient_signature(parsed: ParsedInput) -> Dict[str, Set[str]]:
        symptoms: Set[str] = set()
        risk: Set[str] = set()
        tests_pos: Set[str] = set()
        tests_neg: Set[str] = set()

        pain = parsed.pain
        symptoms.update(pain.character)
        if pain.onset:
            symptoms.add(pain.onset)
        symptoms.update(pain.radiation)
        if pain.exertional:
            symptoms.add("exertional")
        if pain.positional:
            symptoms.add(pain.positional)
        if pain.reproducible:
            symptoms.add("reproducible")
        if parsed.associated.dyspnea:
            symptoms.add("dyspnea")
        if parsed.associated.diaphoresis:
            symptoms.add("diaphoresis")
        if parsed.associated.syncope:
            symptoms.add("syncope")
        if parsed.associated.palpitations:
            symptoms.add("palpitations")
        if parsed.associated.cough:
            symptoms.add("cough")
        if parsed.associated.fever:
            symptoms.add("fever")
        if parsed.associated.hemoptysis:
            symptoms.add("hemoptysis")
        for gi in parsed.associated.gi:
            symptoms.add(gi)

        risk_factors = parsed.risk_factors.model_dump()
        for key, present in risk_factors.items():
            if present:
                risk.add(key)

        labs = parsed.tests.labs
        if labs.troponin:
            if labs.troponin in {"positive", "elevated", "high"}:
                tests_pos.add("troponin_positive")
            else:
                tests_neg.add("troponin_positive")
        if labs.d_dimer:
            if labs.d_dimer in {"positive", "elevated", "high"}:
                tests_pos.add("d_dimer_positive")
            else:
                tests_neg.add("d_dimer_positive")
        if labs.bnp:
            if labs.bnp in {"positive", "elevated", "high"}:
                tests_pos.add("bnp_positive")
        if labs.crp:
            tests_pos.add("crp_elevated")
        if labs.wbc:
            if labs.wbc not in {"normal"}:
                tests_pos.add("wbc_elevated")

        ecg = (parsed.tests.ecg or "").lower()
        if "stemi" in ecg or "st elevation" in ecg:
            tests_pos.add("ecg_ste")
        if "st depression" in ecg:
            tests_pos.add("ecg_std")
        if "t" in ecg and "inversion" in ecg:
            tests_pos.add("ecg_twi")
        if "diffuse st" in ecg:
            tests_pos.add("ecg_diffuse_ste")
        if "pr depression" in ecg:
            tests_pos.add("ecg_pr_depression")

        for finding in parsed.tests.imaging:
            token = finding.impression.replace(" ", "_")
            tests_pos.add(token)

        for feature in parsed.recognized_features:
            if feature.startswith("symptom_gi:"):
                symptoms.add(feature.split(":", 1)[1])
            elif feature.startswith("symptom:"):
                symptoms.add(feature.split(":", 1)[1])
            elif feature == "symptom_relief_antacid":
                symptoms.add("symptom_relief_antacid")
            elif feature.startswith("pain_positional:"):
                symptoms.add(feature.split(":", 1)[1])
            elif feature.startswith("lab:"):
                tests_pos.add(feature.split(":", 1)[1])
            elif feature.startswith("imaging:"):
                tests_pos.add(feature.split(":", 1)[1])
            elif feature.startswith("risk:"):
                risk.add(feature.split(":", 1)[1])

        for neg in parsed.negated_features:
            if neg.startswith("lab:"):
                tests_neg.add(neg.split(":", 1)[1])
            if neg.startswith("imaging:"):
                tests_neg.add(neg.split(":", 1)[1])

        return {
            "symptoms": symptoms,
            "risk": risk,
            "tests_pos": tests_pos,
            "tests_neg": tests_neg,
        }

    @staticmethod
    def _evidence_score(documents: List[RetrievedDocument]) -> float:
        if not documents:
            return 0.3
        weights = []
        for doc in documents:
            doc_weights = [PUBTYPE_WEIGHTS.get(pt, 0.5) for pt in doc.publication_types]
            weights.append(max(doc_weights) if doc_weights else 0.5)
        return sum(weights) / len(weights)

    @staticmethod
    def _recency_score(documents: List[RetrievedDocument]) -> float:
        years = [doc.year for doc in documents if doc.year]
        if not years:
            return 0.4
        avg_year = sum(years) / len(years)
        return min(max((avg_year - 2000) / 25.0, 0.0), 1.0)

    def _test_alignment(self, profile: Dict[str, object], signature: Dict[str, Set[str]]) -> float:
        positive = set(profile.get("tests_positive", set()))
        negative = set(profile.get("tests_negative", set()))
        pos_hits = len(positive & signature["tests_pos"])
        neg_hits = len(positive - signature["tests_pos"])
        contra_hits = len(negative & signature["tests_pos"])
        total = max(len(positive) + len(negative), 1)
        score = (pos_hits - contra_hits - 0.5 * neg_hits) / total
        return score

    def _symptom_match(self, profile: Dict[str, object], signature: Dict[str, Set[str]]) -> float:
        target = set(profile.get("symptoms", set()))
        if not target:
            return 0.5
        hits = len(target & signature["symptoms"])
        return hits / len(target)

    def _risk_match(self, profile: Dict[str, object], signature: Dict[str, Set[str]]) -> float:
        target = set(profile.get("risk_factors", set()))
        if not target:
            return 0.3
        hits = len(target & signature["risk"])
        return hits / len(target)

    def _prior_logit(self, prior: float) -> float:
        prior = min(max(prior, 1e-3), 1 - 1e-3)
        return math.log(prior / (1 - prior))

    def _gather_documents(self, dx: str, documents: Iterable[RetrievedDocument]) -> List[RetrievedDocument]:
        matched = [doc for doc in documents if doc.diagnosis == dx]
        if matched:
            return matched
        return [doc for doc in documents if doc.diagnosis is None]

    def rank(self, parsed: ParsedInput, documents: List[RetrievedDocument], max_results: int = 5) -> List[DiagnosisScore]:
        signature = self._patient_signature(parsed)
        scores: List[DiagnosisScore] = []
        for dx, profile in self.profiles.items():
            matched_docs = self._gather_documents(dx, documents)
            symptom_match = self._symptom_match(profile, signature)
            risk_match = self._risk_match(profile, signature)
            test_alignment = self._test_alignment(profile, signature)
            evidence = self._evidence_score(matched_docs)
            recency = self._recency_score(matched_docs)
            prior = profile.get("prevalence_prior", 0.05)
            logit_prior = self._prior_logit(prior)

            raw_score = (
                2.6 * symptom_match
                + 1.4 * risk_match
                + 1.8 * test_alignment
                + 0.7 * evidence
                + 0.5 * recency
                + logit_prior
            )
            probability = self._sigmoid(raw_score)

            component_detail = {
                "symptom_match": round(symptom_match, 3),
                "risk_match": round(risk_match, 3),
                "test_alignment": round(test_alignment, 3),
                "evidence": round(evidence, 3),
                "recency": round(recency, 3),
                "prior": round(prior, 3),
            }
            scores.append(
                DiagnosisScore(
                    dx=dx,
                    probability=probability,
                    raw_score=raw_score,
                    components=component_detail,
                    documents=matched_docs,
                )
            )
        scores.sort(key=lambda item: item.probability, reverse=True)
        return scores[:max_results]


def get_ranker() -> DifferentialRanker:
    return DifferentialRanker()
