from __future__ import annotations

from typing import List, Tuple, Optional

from src.config import get_settings
from src.data_models import ConfidenceSummary, DdxResponse, ParsedInput, SystemReasoning
from src.ddx.explain import build_explanation
from src.ddx.rank import DiagnosisScore, DifferentialRanker, get_ranker
from src.ddx.rules import apply_red_flags
from src.ddx.reasoning_engine import DiagnosticReasoningEngine
from src.index.search import HybridSearcher, RetrievedDocument, get_searcher


class DdxPipeline:
    def __init__(self, searcher: HybridSearcher | None = None, ranker: DifferentialRanker | None = None) -> None:
        self.searcher = searcher or get_searcher()
        self.ranker = ranker or get_ranker()
        self.reasoning_engine = DiagnosticReasoningEngine()
        self.settings = get_settings()

    def evaluate(self, parsed: ParsedInput, max_results: int) -> Tuple[List[DiagnosisScore], List[str], List[RetrievedDocument]]:
        documents = self.searcher.search(parsed, top_k=self.settings.retrieval_top_k)
        scores = self.ranker.rank(parsed, documents, max_results=max_results)
        prob_map = {score.dx: score.probability for score in scores}
        prob_map, red_flags = apply_red_flags(parsed, prob_map)

        seen = {score.dx for score in scores}
        for dx, prob in prob_map.items():
            if dx not in seen:
                scores.append(
                    DiagnosisScore(dx=dx, probability=prob, raw_score=0.0, components={}, documents=[])
                )
        for score in scores:
            score.probability = prob_map.get(score.dx, score.probability)
        scores.sort(key=lambda s: s.probability, reverse=True)
        return scores[:max_results], red_flags, documents

    def run(self, parsed: ParsedInput, max_results: int | None = None, include_reasoning: bool = False) -> DdxResponse:
        max_results = max_results or self.settings.return_top_n
        scores, red_flags, documents = self.evaluate(parsed, max_results)

        # Build basic explanations
        ddx_payload = [build_explanation(parsed, score) for score in scores]

        # Add detailed reasoning if requested
        if include_reasoning:
            for i, result in enumerate(ddx_payload):
                result.reasoning = self.reasoning_engine.generate_diagnostic_reasoning(
                    result.dx, scores[i], parsed, scores
                )

        # Calculate confidence
        top1 = scores[0].probability if scores else 0.0
        top2 = scores[1].probability if len(scores) > 1 else 0.0
        confidence = ConfidenceSummary(top1=round(top1, 3), delta12=round(top1 - top2, 3))

        # Add system-level reasoning if requested
        system_reasoning = None
        if include_reasoning:
            search_stats = {
                'documents_retrieved': len(documents),
                'method': 'hybrid semantic + lexical search'
            }
            system_reasoning = self.reasoning_engine.generate_system_reasoning(
                parsed, scores, search_stats
            )

        return DdxResponse(
            ddx=ddx_payload,
            confidence_summary=confidence,
            red_flags=red_flags,
            system_reasoning=system_reasoning
        )
