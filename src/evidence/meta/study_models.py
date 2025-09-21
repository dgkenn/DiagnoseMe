#!/usr/bin/env python3
"""
Study Models for Evidence Engine
Pydantic schemas for StudyRow, MetaEstimate, LRRecord
"""

from typing import List, Dict, Any, Optional, Tuple, Literal
from pydantic import BaseModel, Field
from datetime import datetime

class StudyRow(BaseModel):
    """Individual study data extracted from literature"""
    pmid: str
    diagnosis: str
    variable: str
    directionality: Literal["present", "absent", "higher_is_risk", "lower_is_risk", "abnormal_is_risk"]
    setting: Literal["ED", "inpatient", "outpatient", "unknown"] = "unknown"
    subgroup: Optional[str] = None
    n_case: int
    n_ctrl: int
    tp: int  # true positives
    fp: int  # false positives
    fn: int  # false negatives
    tn: int  # true negatives
    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    year: Optional[int] = None
    publication_types: List[str] = Field(default_factory=list)
    risk_of_bias: Optional[str] = None
    retracted: bool = False
    source: Literal["pubmed", "pmc", "gtd_seed", "manual"]
    provenance_url: Optional[str] = None

class MetaEstimate(BaseModel):
    """Meta-analysis result for a single variable-diagnosis pair"""
    dx_code: str
    variable: str
    directionality: str
    setting: str
    subgroup: Optional[str] = None
    method: Literal["REML", "DL"] = "REML"
    lr_pos: float  # positive likelihood ratio
    lr_neg: float  # negative likelihood ratio
    ci95_lr_pos: Tuple[float, float]
    ci95_lr_neg: Tuple[float, float]
    n_studies: int
    n_total: int
    tau2: float  # between-study variance
    i2: float    # heterogeneity percentage
    quality_grade: Literal["guideline", "systematic_review", "meta_analysis", "rct", "cohort", "case_control", "case_report", "other"]
    doc_type_weight: float
    qa_status: Literal["accepted", "pending", "rejected"] = "pending"
    notes: Optional[str] = None

class LRRecord(BaseModel):
    """Tier-1a likelihood ratio cache record"""
    dx_code: str
    variable_canonical: str
    variable_type: Literal["history", "exam", "vital", "lab", "ecg", "imaging", "risk_score", "time_window", "composite_model"]
    directionality: str
    performance: List[Dict[str, Any]]
    setting: str
    subgroup: Optional[str] = None
    pmids: List[str]
    quality_grade: str
    cache_version: str
    source: Literal["meta", "single_study", "gtd_seed", "manual"]
    qa_status: Literal["accepted", "pending", "rejected"]
    correlation_bucket: str

class PairDiscriminator(BaseModel):
    """Pairwise discriminator for CP-3 clarification"""
    pair: Tuple[str, str]  # e.g., ("acs_mi", "gerd")
    discriminators: List[Dict[str, Any]]  # {"variable": "antacid_relief", "direction": "present", "cLLR": +1.2, ...}
    cp3_questions: List[str]
    version: str

class EvidenceConflict(BaseModel):
    """Record of conflicting evidence"""
    dx_code: str
    variable: str
    conflict_type: Literal["retraction", "overlap", "contradictory"]
    studies_involved: List[str]  # PMIDs
    resolution: str
    timestamp: datetime
    notes: Optional[str] = None