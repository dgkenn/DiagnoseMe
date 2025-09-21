"""
Client helper with first-class ECONNREFUSED/timeout handling
Provides retry logic and infrastructure-aware error handling
"""

import time
import requests
from typing import Dict, Any, Optional
import json

from infra_health import ensure_ready, InfraNotReady


class APIClient:
    """API client with infrastructure-aware error handling"""

    def __init__(self, base_url: str, timeout: float = 10.0, max_retries: int = 3):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.max_retries = max_retries

    def wait_until_ready(self, deadline_s: int = 60) -> None:
        """
        Wait until API is ready, raises InfraNotReady on failure

        Args:
            deadline_s: Maximum time to wait

        Raises:
            InfraNotReady: If infrastructure is not ready within deadline
        """
        result = ensure_ready(self.base_url, deadline_s)
        if not result["ok"]:
            raise InfraNotReady(result)

    def _should_retry(self, response: Optional[requests.Response], exception: Optional[Exception]) -> bool:
        """Determine if request should be retried"""
        if exception:
            # Retry on connection errors and timeouts
            if isinstance(exception, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
                return True
            return False

        if response:
            # Retry on 502/503 from load balancer or /ready endpoint
            if response.status_code in (502, 503):
                return True
            # Don't retry on other HTTP errors
            return False

        return False

    def _make_request(self, method: str, endpoint: str, **kwargs) -> requests.Response:
        """
        Make HTTP request with retry logic

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint (e.g., '/health', '/ddx')
            **kwargs: Additional arguments for requests

        Returns:
            Response object

        Raises:
            requests.exceptions.RequestException: On final failure
        """
        url = f"{self.base_url}{endpoint}"
        kwargs.setdefault('timeout', self.timeout)

        last_exception = None
        last_response = None

        for attempt in range(self.max_retries):
            try:
                response = requests.request(method, url, **kwargs)
                last_response = response

                # Check if we should retry
                if self._should_retry(response, None) and attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    time.sleep(wait_time)
                    continue

                return response

            except Exception as e:
                last_exception = e

                # Check if we should retry
                if self._should_retry(None, e) and attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    time.sleep(wait_time)
                    continue

                # Don't retry, re-raise
                raise

        # All retries exhausted
        if last_exception:
            raise last_exception
        elif last_response:
            return last_response
        else:
            raise RuntimeError("Unexpected state: no response or exception")

    def get(self, endpoint: str, **kwargs) -> requests.Response:
        """Make GET request with retries"""
        return self._make_request('GET', endpoint, **kwargs)

    def post(self, endpoint: str, **kwargs) -> requests.Response:
        """Make POST request with retries"""
        return self._make_request('POST', endpoint, **kwargs)

    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check

        Returns:
            Health check result dict

        Raises:
            InfraNotReady: If health check fails
        """
        try:
            response = self.get('/health')
            if response.status_code == 200:
                try:
                    return response.json()
                except json.JSONDecodeError:
                    return {"status": "ok", "text": response.text}
            else:
                raise InfraNotReady({
                    "ok": False,
                    "status": response.status_code,
                    "error": f"HTTP {response.status_code}",
                    "latency_ms": None
                })
        except requests.exceptions.RequestException as e:
            raise InfraNotReady({
                "ok": False,
                "status": None,
                "error": str(e),
                "latency_ms": None
            })

    def ddx(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Call /ddx endpoint

        Args:
            case_data: Case data for diagnosis

        Returns:
            DDX response dict

        Raises:
            requests.exceptions.RequestException: On API error
        """
        response = self.post('/ddx', json=case_data)
        response.raise_for_status()
        return response.json()

    def clarify(self, clarify_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Call /clarify endpoint

        Args:
            clarify_data: Clarification request data

        Returns:
            Clarify response dict

        Raises:
            requests.exceptions.RequestException: On API error
        """
        response = self.post('/clarify', json=clarify_data)
        response.raise_for_status()
        return response.json()

    def rerank(self, rerank_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Call /rerank endpoint

        Args:
            rerank_data: Rerank request data

        Returns:
            Rerank response dict

        Raises:
            requests.exceptions.RequestException: On API error
        """
        response = self.post('/rerank', json=rerank_data)
        response.raise_for_status()
        return response.json()


def create_client_from_endpoint_file() -> Optional[APIClient]:
    """
    Create API client from .api_endpoint file

    Returns:
        APIClient instance or None if file doesn't exist
    """
    try:
        with open('.api_endpoint', 'r') as f:
            endpoint = f.read().strip()
            return APIClient(endpoint)
    except:
        return None


def get_endpoint_from_env_or_file() -> Optional[str]:
    """
    Get endpoint from environment variable or file

    Returns:
        Endpoint URL or None
    """
    import os

    # Try environment first
    endpoint = os.environ.get('API_ENDPOINT')
    if endpoint:
        return endpoint

    # Try file
    try:
        with open('.api_endpoint', 'r') as f:
            return f.read().strip()
    except:
        return None