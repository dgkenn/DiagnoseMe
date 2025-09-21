#!/usr/bin/env python3
"""
Thin API client for DiagnoseME E2E testing
Non-disruptive wrappers with timeouts and error capture
"""

import requests
import time
import logging
from typing import Dict, Any, Optional, Tuple
import json

logger = logging.getLogger(__name__)

class DiagnoseMEApiClient:
    """Thin client for DiagnoseME API endpoints"""

    def __init__(self, base_url: str, token: Optional[str] = None, timeout_s: int = 60):
        self.base_url = base_url.rstrip('/')
        self.token = token
        self.timeout = timeout_s
        self.session = requests.Session()

        if token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})

        self.session.headers.update({
            "Content-Type": "application/json",
            "User-Agent": "DiagnoseME-E2E-Client/1.0"
        })

    def _request(self, method: str, endpoint: str, **kwargs) -> Tuple[Dict[str, Any], int, float]:
        """
        Make HTTP request and return (response_json, status_code, latency_ms)
        Captures raw bodies on errors
        """
        url = f"{self.base_url}{endpoint}"
        start_time = time.time()

        try:
            kwargs.setdefault('timeout', self.timeout)
            response = self.session.request(method, url, **kwargs)
            latency_ms = (time.time() - start_time) * 1000

            try:
                response_json = response.json()
            except ValueError:
                response_json = {"error": "Invalid JSON response", "raw_text": response.text[:500]}

            return response_json, response.status_code, latency_ms

        except requests.exceptions.RequestException as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.error(f"Request failed for {method} {url}: {e}")
            return {"error": str(e)}, 0, latency_ms

    def health(self) -> Tuple[Dict[str, Any], int, float]:
        """GET /health"""
        return self._request("GET", "/health")

    def reset_case(self, case_id: str) -> Tuple[Dict[str, Any], int, float]:
        """POST /case/reset"""
        payload = {"case_id": case_id}
        return self._request("POST", "/case/reset", json=payload)

    def ddx(self, case_id: str, presentation: str, reset: bool = False, **modal_texts) -> Tuple[Dict[str, Any], int, float]:
        """POST /ddx"""
        payload = {
            "case_id": case_id,
            "presentation": presentation,
            "reset": reset
        }

        # Add optional modal inputs
        if modal_texts:
            payload.update(modal_texts)

        return self._request("POST", "/ddx", json=payload)

    def clarify(self, case_id: str, top2: Optional[list] = None) -> Tuple[Dict[str, Any], int, float]:
        """POST /clarify"""
        payload = {"case_id": case_id}
        if top2:
            payload["top2"] = top2

        return self._request("POST", "/clarify", json=payload)

    def rerank(self, case_id: str, answers: list) -> Tuple[Dict[str, Any], int, float]:
        """POST /rerank"""
        payload = {
            "case_id": case_id,
            "answers": answers
        }

        return self._request("POST", "/rerank", json=payload)

    def test_bad_payload(self) -> Tuple[Dict[str, Any], int, float]:
        """Send intentionally bad payload to test error handling"""
        bad_payload = {"invalid": "structure", "missing": "required_fields"}
        return self._request("POST", "/ddx", json=bad_payload)

    def get_latency_stats(self, latencies: list) -> Dict[str, float]:
        """Calculate latency statistics from a list of latency measurements"""
        if not latencies:
            return {"p50": 0, "p95": 0, "max": 0}

        sorted_latencies = sorted(latencies)
        n = len(sorted_latencies)

        return {
            "p50": sorted_latencies[int(n * 0.5)],
            "p95": sorted_latencies[int(n * 0.95)],
            "max": max(sorted_latencies)
        }

class MockApiClient(DiagnoseMEApiClient):
    """Mock client for testing when server is not available"""

    def __init__(self, base_url: str = "http://localhost:8000", token: Optional[str] = None, timeout_s: int = 60):
        # Don't call super().__init__ to avoid session setup
        self.base_url = base_url
        self.token = token
        self.timeout = timeout_s

    def health(self) -> Tuple[Dict[str, Any], int, float]:
        return {"status": "ok", "version": "mock_v1.0"}, 200, 10.0

    def reset_case(self, case_id: str) -> Tuple[Dict[str, Any], int, float]:
        return {"case_id": case_id, "cleared": ["features", "clarify_history"], "timestamp": "2025-09-21T12:00:00Z"}, 200, 15.0

    def ddx(self, case_id: str, presentation: str, reset: bool = False, **modal_texts) -> Tuple[Dict[str, Any], int, float]:
        mock_response = {
            "request_meta": {"case_id": case_id, "timestamp": "2025-09-21T12:00:00Z"},
            "final_output": {
                "ddx": [
                    {"diagnosis": "gerd", "probability": 0.350, "pmids": ["12345678", "23456789"]},
                    {"diagnosis": "acs_mi", "probability": 0.250, "pmids": ["34567890", "45678901"]},
                    {"diagnosis": "anxiety", "probability": 0.200, "pmids": ["56789012"]}
                ],
                "conformal_set": ["gerd", "acs_mi", "anxiety"]
            },
            "audit": {
                "parsing_summary": {"variables_extracted": 3, "negations_found": 1},
                "evidence_cache_debug": {"cache_version": "v1.0", "coverage_by_dx": {"gerd": 0.75}},
                "calibration_debug": {"ece": 0.045, "brier": 0.092},
                "conformal_uncertainty": {"set_size": 3, "coverage_target": 0.95},
                "red_flag_overlay": {"floors": {"acs_mi": 0.05}},
                "timings_ms": {"total": 120, "parsing": 20, "evidence": 40, "scoring": 30, "calibration": 30}
            }
        }
        return mock_response, 200, 120.0

    def clarify(self, case_id: str, top2: Optional[list] = None) -> Tuple[Dict[str, Any], int, float]:
        mock_response = {
            "case_id": case_id,
            "questions": [
                {"variable": "antacid_relief", "question": "Did antacids relieve the pain?"},
                {"variable": "exertional_pain", "question": "Is the pain brought on by exertion?"}
            ]
        }
        return mock_response, 200, 25.0

    def rerank(self, case_id: str, answers: list) -> Tuple[Dict[str, Any], int, float]:
        # Simulate reranking with answers
        mock_response = {
            "request_meta": {"case_id": case_id, "timestamp": "2025-09-21T12:01:00Z"},
            "final_output": {
                "ddx": [
                    {"diagnosis": "gerd", "probability": 0.450, "pmids": ["12345678", "23456789"]},
                    {"diagnosis": "acs_mi", "probability": 0.150, "pmids": ["34567890", "45678901"]},
                    {"diagnosis": "anxiety", "probability": 0.200, "pmids": ["56789012"]}
                ],
                "conformal_set": ["gerd", "acs_mi"]
            },
            "audit": {
                "calibration_debug": {"ece": 0.041, "brier": 0.089},
                "conformal_uncertainty": {"set_size": 2, "coverage_target": 0.95},
                "red_flag_overlay": {"floors": {"acs_mi": 0.05}},
                "clarify_loop": {"turns": 1, "entropy_drop": 0.35, "top1_lift": 0.10}
            }
        }
        return mock_response, 200, 95.0

    def test_bad_payload(self) -> Tuple[Dict[str, Any], int, float]:
        mock_error = {
            "failure_diagnosis": {
                "stage": "input_validation",
                "code": "MISSING_REQUIRED_FIELD",
                "message": "Missing required field: presentation"
            }
        }
        return mock_error, 400, 5.0