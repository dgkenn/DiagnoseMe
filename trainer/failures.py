"""
Failure classification and infrastructure-aware decision logic
Distinguishes between infrastructure issues and algorithmic problems
"""

from typing import Dict, List, Any, Tuple
from collections import Counter


# Infrastructure failure codes
INFRA_FAILURE_CODES = {
    "api:CONNECT_REFUSED",
    "api:TIMEOUT",
    "api:HEALTH_NOT_200",
    "api:BAD_JSON",
    "api:DDX_FAILED",
    "api:CLARIFY_FAILED",
    "api:RERANK_FAILED",
    "api:ENDPOINT_NOT_FOUND",
    "api:SERVER_ERROR"
}

# Algorithmic failure codes that can be tuned
ALGORITHMIC_FAILURE_CODES = {
    "overlay:EXPECTED_FLAG_MISSED",
    "overlay:FLOOR_NOT_APPLIED",
    "clarify:NO_QUESTIONS",
    "clarify:DELTA_TOO_SMALL",
    "clarify:ANSWER_NOT_MAPPED",
    "rank:EVIDENCE_ZEROED",
    "rank:PRIORS_DOMINATE",
    "retrieve:NO_RESULTS",
    "retrieve:QUERY_TOO_NARROW",
    "retrieve:RETRACTED_DOMINATED",
    "parse:NEGATION_MISFIRE",
    "parse:EMPTY_FEATURES",
    "calibrate:CALIBRATOR_STALE",
    "calibrate:S_OUT_OF_RANGE"
}


def classify_failure_code(failure_code: str) -> str:
    """
    Classify a failure code as 'infra' or 'algorithmic'

    Args:
        failure_code: The failure code to classify

    Returns:
        'infra' or 'algorithmic'
    """
    if failure_code in INFRA_FAILURE_CODES:
        return "infra"
    elif failure_code in ALGORITHMIC_FAILURE_CODES:
        return "algorithmic"
    else:
        # Unknown codes default to algorithmic for safety
        return "algorithmic"


def analyze_failure_taxonomy(failure_counts: Dict[str, int]) -> Dict[str, Any]:
    """
    Analyze failure taxonomy to determine if infrastructure is dominant

    Args:
        failure_counts: Dictionary mapping failure codes to counts

    Returns:
        Analysis dict with classification results
    """
    if not failure_counts:
        return {
            "is_infra_dominant": False,
            "infra_failures": [],
            "algorithmic_failures": [],
            "total_failures": 0,
            "infra_percentage": 0.0,
            "dominant_family": None
        }

    infra_failures = []
    algorithmic_failures = []

    total_count = sum(failure_counts.values())
    infra_count = 0

    for code, count in failure_counts.items():
        classification = classify_failure_code(code)
        if classification == "infra":
            infra_failures.append((code, count))
            infra_count += count
        else:
            algorithmic_failures.append((code, count))

    infra_percentage = (infra_count / total_count) * 100 if total_count > 0 else 0.0

    # Infrastructure is dominant if it represents >50% of failures
    # or if the top 3 failure codes are all infrastructure
    is_infra_dominant = False

    if infra_percentage > 50.0:
        is_infra_dominant = True
        dominant_family = "infra"
    else:
        # Check top 3 codes
        sorted_failures = sorted(failure_counts.items(), key=lambda x: x[1], reverse=True)
        top_3_codes = [code for code, _ in sorted_failures[:3]]
        top_3_infra = [code for code in top_3_codes if classify_failure_code(code) == "infra"]

        if len(top_3_infra) >= 2:  # At least 2 of top 3 are infra
            is_infra_dominant = True
            dominant_family = "infra"
        else:
            dominant_family = "algorithmic"

    return {
        "is_infra_dominant": is_infra_dominant,
        "infra_failures": sorted(infra_failures, key=lambda x: x[1], reverse=True),
        "algorithmic_failures": sorted(algorithmic_failures, key=lambda x: x[1], reverse=True),
        "total_failures": total_count,
        "infra_count": infra_count,
        "infra_percentage": round(infra_percentage, 1),
        "dominant_family": dominant_family
    }


def should_terminate_for_infra(failure_counts: Dict[str, int]) -> Tuple[bool, Dict[str, Any]]:
    """
    Determine if training should terminate due to infrastructure issues

    Args:
        failure_counts: Dictionary mapping failure codes to counts

    Returns:
        (should_terminate, decision_info)
    """
    analysis = analyze_failure_taxonomy(failure_counts)

    if analysis["is_infra_dominant"]:
        # Extract dominant infra codes for reporting
        dominant_codes = [code for code, _ in analysis["infra_failures"][:3]]

        decision = {
            "decision": "early_exit",
            "reason": "infra_failure",
            "dominant_codes": dominant_codes,
            "action": "do_not_tune",
            "analysis": analysis
        }
        return True, decision

    return False, {"decision": "continue", "reason": "algorithmic_failures_detected"}


def map_http_error_to_failure_code(status_code: int, error_type: str, endpoint: str) -> str:
    """
    Map HTTP/network errors to failure codes

    Args:
        status_code: HTTP status code (or 0 for network errors)
        error_type: Type of error ('connection', 'timeout', 'http', 'json')
        endpoint: Which endpoint failed

    Returns:
        Appropriate failure code
    """
    if error_type == "connection":
        return "api:CONNECT_REFUSED"
    elif error_type == "timeout":
        return "api:TIMEOUT"
    elif error_type == "json":
        return "api:BAD_JSON"
    elif status_code >= 500:
        return "api:SERVER_ERROR"
    elif status_code == 404:
        return "api:ENDPOINT_NOT_FOUND"
    elif status_code != 200 and endpoint == "/health":
        return "api:HEALTH_NOT_200"
    elif endpoint == "/ddx":
        return "api:DDX_FAILED"
    elif endpoint == "/clarify":
        return "api:CLARIFY_FAILED"
    elif endpoint == "/rerank":
        return "api:RERANK_FAILED"
    else:
        return "api:SERVER_ERROR"


def generate_remediation_checklist(endpoint: str, analysis: Dict[str, Any]) -> Dict[str, str]:
    """
    Generate actionable remediation checklist for infrastructure failures

    Args:
        endpoint: The failing endpoint
        analysis: Failure analysis from analyze_failure_taxonomy

    Returns:
        Dictionary of remediation steps
    """
    # Extract port from endpoint
    port = "8000"  # default
    try:
        if "://" in endpoint:
            parts = endpoint.split("://")[1].split(":")
            if len(parts) > 1:
                port = parts[1].split("/")[0]
    except:
        pass

    remediation = {
        "start_launcher": "python tools/launch_api.py",
        "verify_endpoint": "type .api_endpoint" if os.name == 'nt' else "cat .api_endpoint",
        "probe_health": f"curl -sS {endpoint}/health",
        "kill_port_windows": f"Get-NetTCPConnection -LocalPort {port} | Select OwningProcess; Stop-Process -Id PID -Force",
        "kill_port_unix": f"lsof -ti:{port} | xargs kill -9",
        "no_reloader": "uvicorn ... --workers 1",
        "firewall": "whitelist python/uvicorn for loopback",
        "use_ipv4": f"http://127.0.0.1:{port}",
        "client_retries": "enabled (3 attempts, exp backoff)"
    }

    # Add specific steps based on detected failures
    infra_codes = [code for code, _ in analysis.get("infra_failures", [])]

    if any("CONNECT_REFUSED" in code for code in infra_codes):
        remediation["check_process"] = f"ps aux | grep uvicorn || Get-Process | Where-Object ProcessName -eq python"

    if any("TIMEOUT" in code for code in infra_codes):
        remediation["check_load"] = "monitor CPU/memory usage during startup"
        remediation["increase_timeout"] = "consider longer startup timeout in launcher"

    if any("HEALTH_NOT_200" in code for code in infra_codes):
        remediation["check_logs"] = "examine uvicorn logs for startup errors"

    return remediation


import os