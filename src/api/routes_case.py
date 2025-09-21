# app/routes_case.py
from fastapi import APIRouter
from pydantic import BaseModel
from .state import CASE_STORE, TTL_MINUTES

router = APIRouter(tags=["case"])

class ResetReq(BaseModel):
    case_id: str

@router.post("/case/reset")
def reset_case(req: ResetReq):
    CASE_STORE.clear(req.case_id)
    return {"ok": True,
            "cleared": ["features","answers","embeddings","rank_state"],
            "ttl_minutes": TTL_MINUTES}