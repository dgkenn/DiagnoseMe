"""
Infrastructure health checking for DiagnoseMe API
Provides early detection of connectivity and service health issues
"""

import time
import random
import requests
from typing import Dict, Optional, Any
import json


def check_endpoint(endpoint: str, timeout: float = 5.0) -> Dict[str, Any]:
    """
    Check endpoint health with a single GET /health request

    Args:
        endpoint: Base URL (e.g., "http://127.0.0.1:8000")
        timeout: Request timeout in seconds

    Returns:
        dict with keys: ok, status, latency_ms, error
    """
    start_time = time.time()
    result = {
        "ok": False,
        "status": None,
        "latency_ms": None,
        "error": None
    }

    try:
        health_url = f"{endpoint.rstrip('/')}/health"
        response = requests.get(health_url, timeout=timeout)

        latency_ms = (time.time() - start_time) * 1000
        result["latency_ms"] = round(latency_ms, 2)
        result["status"] = response.status_code

        if response.status_code == 200:
            result["ok"] = True
        else:
            result["error"] = f"HTTP {response.status_code}"

    except requests.exceptions.ConnectionError as e:
        result["error"] = "ECONNREFUSED"
        result["latency_ms"] = round((time.time() - start_time) * 1000, 2)
    except requests.exceptions.Timeout:
        result["error"] = "TIMEOUT"
        result["latency_ms"] = round((time.time() - start_time) * 1000, 2)
    except Exception as e:
        result["error"] = str(e)
        result["latency_ms"] = round((time.time() - start_time) * 1000, 2)

    return result


def ensure_ready(endpoint: str, deadline_s: int = 60) -> Dict[str, Any]:
    """
    Poll endpoint until healthy or deadline exceeded

    Args:
        endpoint: Base URL to check
        deadline_s: Maximum time to wait in seconds

    Returns:
        dict with final health check result
    """
    start_time = time.time()
    backoff = 0.4  # Start with 400ms
    max_backoff = 10.0  # Cap at 10 seconds

    last_result = None

    while time.time() - start_time < deadline_s:
        result = check_endpoint(endpoint)
        last_result = result

        if result["ok"]:
            return result

        # Exponential backoff with jitter
        jitter = random.uniform(0.8, 1.2)
        sleep_time = min(backoff * jitter, max_backoff)
        time.sleep(sleep_time)
        backoff = min(backoff * 1.5, max_backoff)

    # Deadline exceeded
    if last_result is None:
        last_result = {
            "ok": False,
            "status": None,
            "latency_ms": None,
            "error": "DEADLINE_EXCEEDED"
        }

    return last_result


def diagnostics(endpoint: str) -> Dict[str, Any]:
    """
    Comprehensive endpoint diagnostics

    Args:
        endpoint: Base URL to diagnose

    Returns:
        dict with diagnostic information
    """
    diag = {
        "endpoint": endpoint,
        "health_check": None,
        "root_check": None,
        "connection_errors": [],
        "dns_issues": [],
        "port_binding": None
    }

    # Check /health
    diag["health_check"] = check_endpoint(endpoint)

    # Check root path
    try:
        root_url = endpoint.rstrip('/')
        response = requests.get(root_url, timeout=5.0)
        diag["root_check"] = {
            "status": response.status_code,
            "reachable": True
        }
    except Exception as e:
        diag["root_check"] = {
            "status": None,
            "reachable": False,
            "error": str(e)
        }

    # Analyze connection errors
    if diag["health_check"]["error"]:
        error = diag["health_check"]["error"]
        if "ECONNREFUSED" in error:
            diag["connection_errors"].append("Port not listening")
        elif "TIMEOUT" in error:
            diag["connection_errors"].append("Service not responding")
        elif "DNS" in error.upper():
            diag["dns_issues"].append("DNS resolution failed")

    # Extract port for binding check
    try:
        if "://" in endpoint:
            parts = endpoint.split("://")[1].split(":")
            if len(parts) > 1:
                port = int(parts[1].split("/")[0])
                diag["port_binding"] = port
    except:
        pass

    return diag


def emit_infra_gate_failure(endpoint: str, health_result: Dict[str, Any]) -> None:
    """
    Emit machine-readable JSON line for infra gate failure

    Args:
        endpoint: The endpoint that failed
        health_result: Result from ensure_ready()
    """
    gate_result = {
        "stage": "infra_gate",
        "pass": False,
        "reason": "api_not_ready",
        "details": {
            "endpoint": endpoint,
            "error": health_result.get("error"),
            "last_status": health_result.get("status")
        }
    }

    print(json.dumps(gate_result))


class InfraNotReady(Exception):
    """Exception raised when infrastructure is not ready"""

    def __init__(self, health_result: Dict[str, Any]):
        self.health_result = health_result
        super().__init__(f"Infrastructure not ready: {health_result.get('error')}")