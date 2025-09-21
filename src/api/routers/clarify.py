from fastapi import APIRouter, Depends, Request

from src.data_models import ClarifyRequest, ClarifyResponse, DdxResponse, RerankRequest
from src.ddx.pipeline import DdxPipeline
from src.nlp.clarify import apply_answers, get_clarifier

router = APIRouter(tags=["clarify"])


def get_pipeline(request: Request) -> DdxPipeline:
    pipeline = getattr(request.app.state, "ddx_pipeline", None)
    if pipeline is None:
        raise RuntimeError("DDx pipeline not initialized")
    return pipeline


def get_clarifier_dep():
    return get_clarifier()


@router.post("/clarify", response_model=ClarifyResponse, summary="Request follow-up questions")
def clarify_endpoint(payload: ClarifyRequest, clarifier=Depends(get_clarifier_dep)) -> ClarifyResponse:
    top1 = payload.state.ddx.confidence_summary.top1
    delta = payload.state.ddx.confidence_summary.delta12
    if not clarifier.should_clarify(top1, delta):
        return ClarifyResponse(questions=[], reason="Model confidence adequate")
    questions = clarifier.next_questions(
        parsed=payload.state.parsed,
        ddx=[item.dx for item in payload.state.ddx.ddx],
        already_asked=payload.state.asked,
    )
    if not questions:
        return ClarifyResponse(questions=[], reason="No high-yield clarifications identified")
    return ClarifyResponse(questions=questions, reason="Confidence below threshold")


@router.post("/rerank", response_model=DdxResponse, summary="Re-run DDx with clarification answers")
def rerank_endpoint(
    payload: RerankRequest,
    pipeline: DdxPipeline = Depends(get_pipeline),
) -> DdxResponse:
    updated_parsed = apply_answers(payload.state.parsed, payload.answers)
    return pipeline.run(updated_parsed, max_results=len(payload.state.ddx.ddx) or pipeline.settings.return_top_n)
