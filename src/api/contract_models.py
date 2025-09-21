from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class RequestMeta(BaseModel):
    request_id: str
    model_version: str
    processing_time_ms: int

class Citation(BaseModel):
    pmid: str

class DDxItem(BaseModel):
    diagnosis: str
    prob: float
    why: Optional[str] = None
    why_not: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)

class FinalOutput(BaseModel):
    ddx: List[DDxItem] = Field(default_factory=list)
    conformal_set: List[str] = Field(default_factory=list)

class CalibrationDebug(BaseModel):
    calibrator: Optional[str] = None
    ece: Optional[float] = None
    brier: Optional[float] = None

class ConformalUncertainty(BaseModel):
    alpha: float = 0.05
    set_size: Optional[int] = None
    coverage_actual: Optional[float] = None

class RedFlagOverlay(BaseModel):
    applied: bool = False
    floors: Dict[str, float] = {"acs_mi":0.25,"pe":0.25,"aortic_dissection":0.25,"pneumothorax":0.25}

class Audit(BaseModel):
    parsing_summary: Dict = Field(default_factory=dict)
    retrieval_debug: Dict = Field(default_factory=dict)
    candidate_generation: Dict = Field(default_factory=dict)
    scoring_breakdown: Dict = Field(default_factory=dict)
    calibration_debug: CalibrationDebug = CalibrationDebug()
    red_flag_overlay: RedFlagOverlay = RedFlagOverlay()
    clarify_loop: Dict = Field(default_factory=dict)
    conformal_uncertainty: ConformalUncertainty = ConformalUncertainty()
    ood_detection: Dict = Field(default_factory=dict)
    evidence_cache_debug: Dict = Field(default_factory=lambda: {"cache_version": None, "coverage_by_dx": {}, "conflicts": []})
    timings_ms: Dict = Field(default_factory=dict)
    redaction_log: List = Field(default_factory=list)

class FailureDiagnosis(BaseModel):
    stage: str = ""
    code: str = ""
    evidence: str = ""
    top_remediations: List[str] = Field(default_factory=list)
    is_transient: bool = False

class DdxBundle(BaseModel):
    request_meta: RequestMeta
    final_output: FinalOutput
    audit: Audit
    failure_diagnosis: FailureDiagnosis