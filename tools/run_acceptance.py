#!/usr/bin/env python3
"""
Acceptance test runner using live endpoint from .api_endpoint file
"""

import json
import pathlib
import sys
import time
import urllib.request
import urllib.parse
import urllib.error

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENDPOINT_FILE = ROOT / ".api_endpoint"

def read_endpoint():
    """Read the API endpoint from .api_endpoint file"""
    if not ENDPOINT_FILE.exists():
        raise FileNotFoundError(f"Endpoint file not found: {ENDPOINT_FILE}")

    endpoint = ENDPOINT_FILE.read_text().strip()
    if not endpoint:
        raise ValueError("Endpoint file is empty")

    print(f"Using endpoint: {endpoint}")
    return endpoint

def request_with_retry(method, url, data=None, headers=None, max_retries=6):
    """Make HTTP request with retry logic for connection failures"""
    if headers is None:
        headers = {}

    backoff = 0.2
    for attempt in range(max_retries):
        try:
            if method.upper() == "GET":
                req = urllib.request.Request(url, headers=headers)
            else:
                req = urllib.request.Request(url, data=data, headers=headers)
                req.get_method = lambda: method.upper()

            with urllib.request.urlopen(req, timeout=10) as response:
                body = response.read().decode("utf-8")
                return response.status, body

        except urllib.error.URLError as e:
            if "Connection refused" in str(e) or "ECONNREFUSED" in str(e):
                if attempt < max_retries - 1:
                    print(f"Connection refused, retrying in {backoff:.1f}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 2.0)
                    continue
                else:
                    raise RuntimeError(f"Failed to connect after {max_retries} attempts: {e}")
            else:
                raise
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Request failed, retrying in {backoff:.1f}s: {e}")
                time.sleep(backoff)
                backoff = min(backoff * 2, 2.0)
                continue
            else:
                raise

def get(endpoint, path):
    """Make GET request"""
    url = endpoint.rstrip('/') + '/' + path.lstrip('/')
    return request_with_retry("GET", url)

def post(endpoint, path, payload: dict):
    """Make POST request"""
    url = endpoint.rstrip('/') + '/' + path.lstrip('/')
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    return request_with_retry("POST", url, data=data, headers=headers)

def run_smoke_tests(endpoint):
    """Run basic smoke tests"""
    print("Running smoke tests...")

    # Health check
    print("Testing /health endpoint...")
    code, body = get(endpoint, "/health")
    assert code == 200, f"Health check failed: {code} {body}"
    print(f"[OK] Health check passed: {body}")

    # Test /auditable/ddx endpoint
    print("Testing /auditable/ddx endpoint...")
    ddx_payload = {
        "hpi_text": "sudden pleuritic chest pain and dyspnea",
        "include_reasoning": False
    }
    code, body = post(endpoint, "/auditable/ddx", ddx_payload)
    assert code == 200, f"DDX request failed: {code} {body}"

    # Parse and validate response
    try:
        ddx_response = json.loads(body)
        assert "diagnoses" in ddx_response, "DDX response missing 'diagnoses' field"
        assert isinstance(ddx_response["diagnoses"], list), "DDX diagnoses should be a list"
        assert len(ddx_response["diagnoses"]) > 0, "DDX should return at least one diagnosis"
        print(f"[OK] DDX endpoint passed: {len(ddx_response['diagnoses'])} diagnoses returned")
    except json.JSONDecodeError as e:
        raise AssertionError(f"DDX response is not valid JSON: {e}")

    # Test /clarify endpoint
    print("Testing /clarify endpoint...")
    clarify_payload = {
        "case_id": "smoke_test_case",
        "include_reasoning": True,
        "hpi_text": "chest pain with dyspnea",
        "state": {
            "turn": 1,
            "candidates": [
                {"diagnosis": "acs", "probability": 0.45},
                {"diagnosis": "pe", "probability": 0.35},
                {"diagnosis": "costochondritis", "probability": 0.20}
            ],
            "asked_qids": [],
            "rng_seed": 12345
        }
    }
    code, body = post(endpoint, "/clarify", clarify_payload)
    assert code == 200, f"Clarify request failed: {code} {body}"

    try:
        clarify_response = json.loads(body)
        assert "questions" in clarify_response, "Clarify response missing 'questions' field"
        assert isinstance(clarify_response["questions"], list), "Clarify questions should be a list"
        print(f"[OK] Clarify endpoint passed: {len(clarify_response['questions'])} questions returned")
    except json.JSONDecodeError as e:
        raise AssertionError(f"Clarify response is not valid JSON: {e}")

    # Test /rerank endpoint
    print("Testing /rerank endpoint...")
    rerank_payload = {
        "case_id": "smoke_test_case",
        "answers": [
            {"question_id": "Q:acs|pe:exertional_pain:v1", "answer": "Yes"}
        ]
    }
    code, body = post(endpoint, "/rerank", rerank_payload)
    assert code == 200, f"Rerank request failed: {code} {body}"

    try:
        rerank_response = json.loads(body)
        assert "ddx" in rerank_response, "Rerank response missing 'ddx' field"
        assert isinstance(rerank_response["ddx"], list), "Rerank ddx should be a list"
        print(f"[OK] Rerank endpoint passed: {len(rerank_response['ddx'])} diagnoses returned")
    except json.JSONDecodeError as e:
        raise AssertionError(f"Rerank response is not valid JSON: {e}")

def run_adaptive_behavior_tests(endpoint):
    """Run tests to verify adaptive behavior"""
    print("\nTesting adaptive behavior...")

    # Test 1: ACS vs PE vs Costochondritis
    state1 = {
        "turn": 1,
        "candidates": [
            {"diagnosis": "acs", "probability": 0.41},
            {"diagnosis": "pe", "probability": 0.33},
            {"diagnosis": "costochondritis", "probability": 0.14},
            {"diagnosis": "gerd", "probability": 0.12}
        ],
        "asked_qids": [],
        "rng_seed": 12345
    }

    clarify_payload1 = {
        "case_id": "adaptive_test_1",
        "include_reasoning": True,
        "hpi_text": "chest pain with dyspnea",
        "state": state1
    }

    code, body = post(endpoint, "/clarify", clarify_payload1)
    assert code == 200, f"Adaptive test 1 failed: {code} {body}"

    response1 = json.loads(body)
    qids1 = [q["qid"] for q in response1["questions"]]

    # Test 2: Dissection vs ACS
    state2 = {
        "turn": 1,
        "candidates": [
            {"diagnosis": "dissection", "probability": 0.38},
            {"diagnosis": "acs", "probability": 0.31},
            {"diagnosis": "costochondritis", "probability": 0.11},
            {"diagnosis": "gerd", "probability": 0.20}
        ],
        "asked_qids": [],
        "rng_seed": 12345
    }

    clarify_payload2 = {
        "case_id": "adaptive_test_2",
        "include_reasoning": True,
        "hpi_text": "sudden severe chest pain to back",
        "state": state2
    }

    code, body = post(endpoint, "/clarify", clarify_payload2)
    assert code == 200, f"Adaptive test 2 failed: {code} {body}"

    response2 = json.loads(body)
    qids2 = [q["qid"] for q in response2["questions"]]

    # Verify questions changed
    assert qids1 != qids2, f"Questions should be different for different diagnosis sets: {qids1} vs {qids2}"
    print(f"[OK] Adaptive behavior confirmed: different questions for different diagnoses")

def main():
    """Main test runner"""
    try:
        endpoint = read_endpoint()

        print("=" * 60)
        print("ACCEPTANCE TESTING - Adaptive CP-3 Clarification API")
        print("=" * 60)

        # Run smoke tests
        run_smoke_tests(endpoint)

        # Run adaptive behavior tests
        run_adaptive_behavior_tests(endpoint)

        print("\n" + "=" * 60)
        print("[SUCCESS] ALL ACCEPTANCE TESTS PASSED")
        print("=" * 60)

        return 0

    except Exception as e:
        print(f"\n[FAILED] ACCEPTANCE TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())