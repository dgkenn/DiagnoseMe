from typing import Dict, Any, List
from .contract_models import *

def _round_probs(ddx: List[Dict[str, Any]]) -> None:
    for item in ddx or []:
        if "prob" in item and item["prob"] is not None:
            item["prob"] = float(f"{float(item['prob']):.3f}")

def _normalize_citations(ddx: List[Dict[str, Any]]) -> None:
    for item in ddx or []:
        cits = item.get("citations") or []
        norm = []
        for c in cits:
            pmid = str(c.get("pmid","")).strip()
            if pmid:
                norm.append({"pmid": pmid})
        item["citations"] = norm or [{"pmid":"pending"}]

def build_success_bundle(req_meta: Dict[str, Any], ddx: List[Dict[str, Any]], conformal: List[str], audit: Dict[str, Any]) -> DdxBundle:
    _round_probs(ddx); _normalize_citations(ddx)
    return DdxBundle(
        request_meta=RequestMeta(**req_meta),
        final_output=FinalOutput(ddx=[DDxItem(**d) for d in ddx], conformal_set=conformal or []),
        audit=Audit(**audit),
        failure_diagnosis=FailureDiagnosis()
    )

def build_error_bundle(req_meta: Dict[str, Any], stage: str, code: str, evidence: str, is_transient: bool, audit: Dict[str, Any] | None) -> DdxBundle:
    return DdxBundle(
        request_meta=RequestMeta(**req_meta),
        final_output=FinalOutput(),  # empty but well-formed
        audit=Audit(**(audit or {})),
        failure_diagnosis=FailureDiagnosis(stage=stage, code=code, evidence=evidence, is_transient=is_transient)
    )