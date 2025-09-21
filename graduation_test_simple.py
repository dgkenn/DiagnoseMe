#!/usr/bin/env python3
"""
Simple DiagnoseME API Response Capture Test
Captures comprehensive output from all API endpoints
"""

import requests
import json
import time
import pathlib
from datetime import datetime, timezone

def read_api_endpoint():
    """Read the API endpoint from .api_endpoint file"""
    endpoint_file = pathlib.Path(".api_endpoint")
    if endpoint_file.exists():
        return endpoint_file.read_text().strip()
    else:
        return "http://127.0.0.1:8008"

API_BASE = read_api_endpoint()

def capture_all_api_responses():
    """Capture comprehensive responses from all API endpoints"""

    results = {
        "schema_version": "1.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "api_base": API_BASE,
        "api_responses": {
            "health": [],
            "auditable_ddx": [],
            "clarify": [],
            "rerank": []
        },
        "endpoint_summary": {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "average_response_time_ms": 0
        }
    }

    all_response_times = []

    print("Capturing API Responses from All Endpoints")
    print("=" * 50)

    # Test /health endpoint
    try:
        print("Testing /health...")
        start_time = time.time()
        response = requests.get(f"{API_BASE}/health", timeout=5)
        response_time = (time.time() - start_time) * 1000
        all_response_times.append(response_time)

        health_capture = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/health",
            "method": "GET",
            "status_code": response.status_code,
            "response_time_ms": response_time,
            "request_payload": None,
            "response_payload": response.text,
            "success": response.status_code == 200
        }

        results["api_responses"]["health"].append(health_capture)
        results["endpoint_summary"]["total_calls"] += 1
        if response.status_code == 200:
            results["endpoint_summary"]["successful_calls"] += 1
        else:
            results["endpoint_summary"]["failed_calls"] += 1

        print(f"  Status: {response.status_code}, Time: {response_time:.1f}ms")
    except Exception as e:
        print(f"  Error: {e}")

    # Test /auditable/ddx with multiple cases
    test_cases = [
        "65-year-old male with crushing substernal chest pain radiating to left arm",
        "30-year-old female with sharp chest pain that worsens with movement",
        "55-year-old male with burning chest pain after large meal",
        "28-year-old female with sudden onset sharp chest pain and dyspnea after long flight"
    ]

    for i, case_text in enumerate(test_cases):
        try:
            print(f"Testing /auditable/ddx case {i+1}...")
            payload = {"hpi_text": case_text, "include_reasoning": False}

            start_time = time.time()
            response = requests.post(f"{API_BASE}/auditable/ddx", json=payload, timeout=10)
            response_time = (time.time() - start_time) * 1000
            all_response_times.append(response_time)

            ddx_capture = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "endpoint": "/auditable/ddx",
                "method": "POST",
                "case_number": i + 1,
                "status_code": response.status_code,
                "response_time_ms": response_time,
                "request_payload": payload,
                "response_payload": response.json() if response.status_code == 200 else {"error": response.text},
                "success": response.status_code == 200
            }

            results["api_responses"]["auditable_ddx"].append(ddx_capture)
            results["endpoint_summary"]["total_calls"] += 1
            if response.status_code == 200:
                results["endpoint_summary"]["successful_calls"] += 1
            else:
                results["endpoint_summary"]["failed_calls"] += 1

            print(f"  Status: {response.status_code}, Time: {response_time:.1f}ms")
        except Exception as e:
            print(f"  Error: {e}")

    # Test /clarify endpoint
    try:
        print("Testing /clarify...")
        clarify_payload = {
            "case_id": "test_clarify",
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

        start_time = time.time()
        response = requests.post(f"{API_BASE}/clarify", json=clarify_payload, timeout=10)
        response_time = (time.time() - start_time) * 1000
        all_response_times.append(response_time)

        clarify_capture = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/clarify",
            "method": "POST",
            "status_code": response.status_code,
            "response_time_ms": response_time,
            "request_payload": clarify_payload,
            "response_payload": response.json() if response.status_code == 200 else {"error": response.text},
            "success": response.status_code == 200
        }

        results["api_responses"]["clarify"].append(clarify_capture)
        results["endpoint_summary"]["total_calls"] += 1
        if response.status_code == 200:
            results["endpoint_summary"]["successful_calls"] += 1
        else:
            results["endpoint_summary"]["failed_calls"] += 1

        print(f"  Status: {response.status_code}, Time: {response_time:.1f}ms")
    except Exception as e:
        print(f"  Error: {e}")

    # Test /rerank endpoint
    try:
        print("Testing /rerank...")
        rerank_payload = {
            "case_id": "test_rerank",
            "answers": [
                {"question_id": "Q:acs|pe:exertional_pain:v1", "answer": "Yes"}
            ]
        }

        start_time = time.time()
        response = requests.post(f"{API_BASE}/rerank", json=rerank_payload, timeout=10)
        response_time = (time.time() - start_time) * 1000
        all_response_times.append(response_time)

        rerank_capture = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/rerank",
            "method": "POST",
            "status_code": response.status_code,
            "response_time_ms": response_time,
            "request_payload": rerank_payload,
            "response_payload": response.json() if response.status_code == 200 else {"error": response.text},
            "success": response.status_code == 200
        }

        results["api_responses"]["rerank"].append(rerank_capture)
        results["endpoint_summary"]["total_calls"] += 1
        if response.status_code == 200:
            results["endpoint_summary"]["successful_calls"] += 1
        else:
            results["endpoint_summary"]["failed_calls"] += 1

        print(f"  Status: {response.status_code}, Time: {response_time:.1f}ms")
    except Exception as e:
        print(f"  Error: {e}")

    # Calculate summary statistics
    if all_response_times:
        results["endpoint_summary"]["average_response_time_ms"] = sum(all_response_times) / len(all_response_times)

    results["endpoint_summary"]["success_rate"] = (
        results["endpoint_summary"]["successful_calls"] / results["endpoint_summary"]["total_calls"]
        if results["endpoint_summary"]["total_calls"] > 0 else 0
    )

    # Generate detailed endpoint statistics
    results["detailed_statistics"] = {}
    for endpoint, responses in results["api_responses"].items():
        if responses:
            success_count = sum(1 for r in responses if r["success"])
            avg_time = sum(r["response_time_ms"] for r in responses) / len(responses)

            results["detailed_statistics"][endpoint] = {
                "total_calls": len(responses),
                "successful_calls": success_count,
                "failure_rate": (len(responses) - success_count) / len(responses),
                "average_response_time_ms": avg_time,
                "min_response_time_ms": min(r["response_time_ms"] for r in responses),
                "max_response_time_ms": max(r["response_time_ms"] for r in responses)
            }

    print("\n" + "=" * 50)
    print("COMPLETE API RESPONSE CAPTURE")
    print("=" * 50)
    print(f"Total API calls: {results['endpoint_summary']['total_calls']}")
    print(f"Successful calls: {results['endpoint_summary']['successful_calls']}")
    print(f"Failed calls: {results['endpoint_summary']['failed_calls']}")
    print(f"Success rate: {results['endpoint_summary']['success_rate']:.1%}")
    print(f"Average response time: {results['endpoint_summary']['average_response_time_ms']:.1f}ms")

    for endpoint, stats in results["detailed_statistics"].items():
        print(f"\n{endpoint}:")
        print(f"  Calls: {stats['total_calls']}, Success: {stats['successful_calls']}")
        print(f"  Avg time: {stats['average_response_time_ms']:.1f}ms")

    return results

if __name__ == "__main__":
    # Capture all API responses
    api_results = capture_all_api_responses()

    # Save comprehensive results
    with open("api_responses_complete.json", "w") as f:
        json.dump(api_results, f, indent=2)

    print(f"\nComplete API response data saved to api_responses_complete.json")
    print(f"Total response objects captured: {sum(len(responses) for responses in api_results['api_responses'].values())}")