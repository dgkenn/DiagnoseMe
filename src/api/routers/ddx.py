from fastapi import APIRouter, Depends, HTTPException, Request
from typing import Dict, Any, List

from src.data_models import DdxRequest, DdxResponse, ExplainRequest, ExplainResponse
from src.ddx.pipeline import DdxPipeline
from src.nlp.parse_input import parse_case
from src.knowledge.enhanced_scoring import ENHANCED_SCORER

router = APIRouter(tags=["ddx"])


def get_pipeline(request: Request) -> DdxPipeline:
    pipeline = getattr(request.app.state, "ddx_pipeline", None)
    if pipeline is None:
        raise RuntimeError("DDx pipeline not initialized")
    return pipeline


@router.post("/ddx", response_model=DdxResponse, summary="Run differential diagnosis")
def ddx_endpoint(payload: DdxRequest, pipeline: DdxPipeline = Depends(get_pipeline)) -> DdxResponse:
    """
    Enhanced differential diagnosis endpoint using ENHANCED_SCORER
    This ensures consistency with model improvements across all API endpoints
    """
    # If we have text input, use enhanced scorer directly for best performance
    if payload.text:
        print(f"DDX: Using enhanced scorer for text input: {payload.text[:50]}...")

        # Use enhanced scorer directly
        audits = ENHANCED_SCORER.score_all_diagnoses(payload.text)

        if audits:
            # Convert enhanced scorer results to DDX format
            ddx_results = []
            for audit in audits[:payload.max_results or 5]:
                # Map score to probability (preserve rankings)
                normalized_prob = 0.1 + min(0.85, (audit.total_score / 3.0) * 0.85)

                ddx_results.append({
                    "dx": audit.diagnosis,
                    "prob": normalized_prob,
                    "why": [audit.final_rationale],
                    "why_not": [],
                    "score": audit.total_score,
                    "citations": []
                })

            print(f"DDX: Enhanced scorer result: {ddx_results[0]['dx']} (prob: {ddx_results[0]['prob']:.3f})")

            # Create simplified response matching DdxResponse format
            return DdxResponse(
                ddx=ddx_results,
                confidence_summary={"top1": ddx_results[0]["prob"], "delta12": ddx_results[0]["prob"] - (ddx_results[1]["prob"] if len(ddx_results) > 1 else 0)},
                red_flags=[],
                system_reasoning=None
            )

    # Fallback to old pipeline for parsed input or if enhanced scorer fails
    parsed = payload.parsed
    if parsed is None:
        if not payload.text:
            raise HTTPException(status_code=422, detail='Either parsed payload or text is required')
        parsed = parse_case(
            input_text=payload.text,
            ecg_summary=payload.ecg_summary,
            labs_text=payload.labs_text,
            imaging_text=payload.imaging_text,
        )
    return pipeline.run(parsed, max_results=payload.max_results, include_reasoning=payload.include_reasoning)


@router.post("/explain", response_model=ExplainResponse, summary="Explain a specific diagnosis")
def explain_endpoint(payload: ExplainRequest, pipeline: DdxPipeline = Depends(get_pipeline)) -> ExplainResponse:
    response = pipeline.run(payload.parsed, max_results=10)
    for item in response.ddx:
        if item.dx == payload.dx:
            return ExplainResponse(dx=payload.dx, detail=item)
    raise HTTPException(status_code=404, detail="Diagnosis not found in differential")

