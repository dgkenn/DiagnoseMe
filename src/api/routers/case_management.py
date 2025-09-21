#!/usr/bin/env python3
"""
Case Management Router
Handles case state reset and management endpoints
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List

from src.api.state_manager import state_manager

router = APIRouter(prefix="/case", tags=["Case Management"])

class CaseResetRequest(BaseModel):
    case_id: str

class CaseResetResponse(BaseModel):
    ok: bool
    case_id: str
    cleared: List[str]
    timestamp: str

class StateStatusResponse(BaseModel):
    total_cases: int
    ttl_minutes: int
    cases: List[Dict[str, Any]]

@router.post("/reset", response_model=CaseResetResponse)
async def reset_case_state(request: CaseResetRequest):
    """
    Reset all transient state for a case_id

    Purges: cached parsed features, clarify history, partial answers,
    embeddings, interim ranks. Keeps global evidence caches.
    """
    try:
        reset_info = state_manager.reset_case(request.case_id)

        return CaseResetResponse(
            ok=True,
            case_id=reset_info["case_id"],
            cleared=reset_info["cleared"],
            timestamp=reset_info["timestamp"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")

@router.get("/status", response_model=StateStatusResponse)
async def get_state_status():
    """Get summary of all managed case states"""
    try:
        summary = state_manager.get_state_summary()

        return StateStatusResponse(
            total_cases=summary["total_cases"],
            ttl_minutes=summary["ttl_minutes"],
            cases=summary["cases"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Status check failed: {str(e)}")

@router.delete("/cleanup")
async def force_cleanup():
    """Force cleanup of expired states"""
    try:
        state_manager._cleanup_expired_states()
        return {"ok": True, "message": "Cleanup completed"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")