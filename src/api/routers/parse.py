from fastapi import APIRouter

from src.data_models import ParseRequest, ParseResponse
from src.nlp.parse_input import parse_case

router = APIRouter(prefix="/parse", tags=["parse"])


@router.post("", response_model=ParseResponse, summary="Parse chest pain narrative")
def parse_endpoint(payload: ParseRequest) -> ParseResponse:
    parsed = parse_case(
        input_text=payload.input_text,
        ecg_summary=payload.ecg_summary,
        labs_text=payload.labs_text,
        imaging_text=payload.imaging_text,
    )
    return ParseResponse(parsed=parsed)
